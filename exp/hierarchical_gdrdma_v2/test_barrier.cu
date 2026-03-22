// Hierarchical Barrier: Zero-CTA intra-node + GPUDirect RDMA inter-node
//
// Key difference from host-memory RDMA version:
//   - Barrier flags in GPU memory (not host)
//   - NIC writes directly to peer's GPU memory via GPUDirect RDMA
//   - GPU polls local GPU memory (fast, ~1 us) instead of host memory (~5 us)
//   - CPU still calls ibv_post_send (unavoidable), but no data bounce
//
// Expected latency:
//   Phase 1: ~11 us (cuStreamBatchMemOp intra-node)
//   Phase 2: ~8 us  (GPU signal CPU + ibv_post_send + NIC→GPU direct write)
//   Phase 3: ~5 us  (cuStreamBatchMemOp release)
//   Overlap Phase 1 wait + Phase 2 RDMA → total ~25-30 us

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <math.h>
#include <sys/stat.h>

#define MAX_GPUS 16
#define IB_DEVICE "mlx5_0"
#define IB_PORT 1
#define IB_GID_INDEX 3

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA %s:%d: %s\n", g_rank, __FILE__, __LINE__, \
                cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s; cuGetErrorString(e, &s); \
        fprintf(stderr, "R%d CU %s:%d: %s\n", g_rank, __FILE__, __LINE__, s?s:"?"); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

static int g_rank = 0;

void file_barrier(int node_id, int num_nodes, const char* dir, const char* tag) {
    char p[512];
    snprintf(p, sizeof(p), "%s/.gdr_%s_n%d", dir, tag, node_id);
    FILE* f = fopen(p, "w"); fprintf(f, "1"); fclose(f);
    for (int n = 0; n < num_nodes; n++) {
        snprintf(p, sizeof(p), "%s/.gdr_%s_n%d", dir, tag, n);
        while (access(p, F_OK) != 0) usleep(1000);
    }
    usleep(50000);
}
void file_cleanup(int nid, int nn, const char* dir, const char* tag) {
    if (nid == 0) { char p[512]; for (int n = 0; n < nn; n++) {
        snprintf(p, sizeof(p), "%s/.gdr_%s_n%d", dir, tag, n); unlink(p); } }
}

// ============================================================
// GPUDirect RDMA Barrier
// ============================================================
struct QPInfo {
    uint32_t qpn, psn, rkey;
    uint64_t addr;  // GPU memory address
    union ibv_gid gid;
};

struct GDRBarrier {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr;       // MR for GPU memory (GPUDirect RDMA)

    uint32_t* d_flag;        // GPU memory: peer writes here via RDMA
    CUdeviceptr d_flag_cu;   // same pointer as CUdeviceptr
    uint32_t seq;

    // Local staging buffer for inline send (must be host memory)
    uint32_t* h_send_val;

    // Peer info
    uint32_t peer_rkey;
    uint64_t peer_addr;
};

int gdr_init(GDRBarrier* b, int node_id, int num_nodes, const char* shared_dir, int gpu_dev) {
    // Open IB device
    int num_devs;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    struct ibv_device* ib_dev = NULL;
    for (int i = 0; i < num_devs; i++)
        if (strcmp(ibv_get_device_name(dev_list[i]), IB_DEVICE) == 0) { ib_dev = dev_list[i]; break; }
    if (!ib_dev) { fprintf(stderr, "IB device not found\n"); return -1; }
    b->ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);

    b->pd = ibv_alloc_pd(b->ctx);
    b->cq = ibv_create_cq(b->ctx, 16, NULL, NULL, 0);

    // Allocate GPU memory for RDMA flag
    CHECK_CUDA(cudaMalloc(&b->d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(b->d_flag, 0, sizeof(uint32_t)));
    b->d_flag_cu = (CUdeviceptr)b->d_flag;
    b->seq = 0;

    // Register GPU memory with ibverbs (GPUDirect RDMA!)
    b->mr = ibv_reg_mr(b->pd, b->d_flag, sizeof(uint32_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!b->mr) { fprintf(stderr, "ibv_reg_mr GPU memory failed!\n"); return -1; }

    // Host buffer for inline send value
    b->h_send_val = (uint32_t*)malloc(sizeof(uint32_t));

    // Create QP
    struct ibv_qp_init_attr qp_attr = {};
    qp_attr.send_cq = b->cq;
    qp_attr.recv_cq = b->cq;
    qp_attr.qp_type = IBV_QPT_RC;
    qp_attr.cap.max_send_wr = 16;
    qp_attr.cap.max_recv_wr = 16;
    qp_attr.cap.max_send_sge = 1;
    qp_attr.cap.max_recv_sge = 1;
    qp_attr.cap.max_inline_data = 64;
    b->qp = ibv_create_qp(b->pd, &qp_attr);
    if (!b->qp) { fprintf(stderr, "ibv_create_qp failed\n"); return -1; }

    // Get GID
    union ibv_gid local_gid;
    ibv_query_gid(b->ctx, IB_PORT, IB_GID_INDEX, &local_gid);

    // Build info
    QPInfo my_info;
    my_info.qpn = b->qp->qp_num;
    my_info.psn = rand() & 0xFFFFFF;
    my_info.rkey = b->mr->rkey;
    my_info.addr = (uint64_t)b->d_flag;  // GPU address!
    my_info.gid = local_gid;

    // Exchange via shared file
    char path[512];
    snprintf(path, sizeof(path), "%s/.gdr_qpdata_n%d", shared_dir, node_id);
    FILE* f = fopen(path, "wb");
    fwrite(&my_info, sizeof(my_info), 1, f);
    fflush(f); fsync(fileno(f)); fclose(f);

    file_barrier(node_id, num_nodes, shared_dir, "qpxchg");

    int peer_id = 1 - node_id;
    QPInfo peer_info;
    snprintf(path, sizeof(path), "%s/.gdr_qpdata_n%d", shared_dir, peer_id);
    for (int retry = 0; retry < 100; retry++) {
        f = fopen(path, "rb");
        if (f && (fseek(f, 0, SEEK_END), ftell(f)) >= (long)sizeof(QPInfo)) {
            fseek(f, 0, SEEK_SET);
            fread(&peer_info, sizeof(peer_info), 1, f);
            fclose(f); break;
        }
        if (f) fclose(f);
        usleep(100000);
    }
    b->peer_rkey = peer_info.rkey;
    b->peer_addr = peer_info.addr;  // peer's GPU address!

    // QP transitions: RESET → INIT → RTR → RTS
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_INIT; a.pkey_index = 0;
      a.port_num = IB_PORT; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096;
      a.dest_qp_num = peer_info.qpn; a.rq_psn = peer_info.psn;
      a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
      a.ah_attr.dlid = 0; a.ah_attr.sl = 0; a.ah_attr.port_num = IB_PORT;
      a.ah_attr.is_global = 1; a.ah_attr.grh.dgid = peer_info.gid;
      a.ah_attr.grh.sgid_index = IB_GID_INDEX; a.ah_attr.grh.hop_limit = 64;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|
        IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14;
      a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = my_info.psn; a.max_rd_atomic = 1;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|
        IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC); }

    file_barrier(node_id, num_nodes, shared_dir, "rts");

    if (node_id == 0) {
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.gdr_qpdata_n%d", shared_dir, n); unlink(path);
        }
        file_cleanup(0, num_nodes, shared_dir, "qpxchg");
        file_cleanup(0, num_nodes, shared_dir, "rts");
    }
    return 0;
}

// RDMA write to peer's GPU memory, wait for peer's write to our GPU memory
void gdr_barrier_exec(GDRBarrier* b) {
    b->seq++;
    *b->h_send_val = b->seq;

    // RDMA write our seq to peer's GPU flag (NIC → peer GPU, no host bounce)
    struct ibv_sge sge = {};
    sge.addr = (uint64_t)b->h_send_val;
    sge.length = sizeof(uint32_t);
    sge.lkey = 0;  // inline

    struct ibv_send_wr wr = {};
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = b->peer_addr;  // peer's GPU address
    wr.wr.rdma.rkey = b->peer_rkey;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    struct ibv_send_wr* bad_wr;
    ibv_post_send(b->qp, &wr, &bad_wr);

    // Poll CQ for send completion
    struct ibv_wc wc;
    while (ibv_poll_cq(b->cq, 1, &wc) < 1) {}
}

void gdr_destroy(GDRBarrier* b) {
    if (b->qp) ibv_destroy_qp(b->qp);
    if (b->mr) ibv_dereg_mr(b->mr);
    if (b->cq) ibv_destroy_cq(b->cq);
    if (b->pd) ibv_dealloc_pd(b->pd);
    if (b->ctx) ibv_close_device(b->ctx);
    if (b->d_flag) cudaFree(b->d_flag);
    free(b->h_send_val);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);
    int local_rank, local_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    if (argc > 1) num_iters = atoi(argv[1]);

    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared    = getenv("SHARED_DIR");
    int node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";

    int global_rank = node_id * local_size + local_rank;
    int world_size  = num_nodes * local_size;
    g_rank = global_rank;

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    int is_rep = (local_rank == 0);

    if (global_rank == 0) {
        printf("Hierarchical Barrier (Zero-CTA + GPUDirect RDMA)\n"
               "World: %d (nodes=%d x local=%d), Iters: %d\n",
               world_size, num_nodes, local_size, num_iters);
        // Clean up any leftover files from previous crashed runs
        char cp[512];
        const char* tags[] = {"qpxchg", "qp", "rts", "ready", "warmup", "pre", "stats", NULL};
        for (int t = 0; tags[t]; t++)
            for (int n = 0; n < num_nodes; n++) {
                snprintf(cp, sizeof(cp), "%s/.gdr_%s_n%d", shared_dir, tags[t], n); unlink(cp);
            }
        for (int n = 0; n < num_nodes; n++) {
            snprintf(cp, sizeof(cp), "%s/.gdr_qpdata_n%d", shared_dir, n); unlink(cp);
        }
        for (int r = 0; r < world_size; r++) {
            snprintf(cp, sizeof(cp), "%s/.gdr_stat_r%d", shared_dir, r); unlink(cp);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "cleanup");
    MPI_Barrier(MPI_COMM_WORLD);

    // ===== IPC flags for intra-node =====
    int* d_arrival_flag;
    int* d_release_flag;
    CHECK_CUDA(cudaMalloc(&d_arrival_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_release_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));

    cudaIpcMemHandle_t arr_h, rel_h;
    CHECK_CUDA(cudaIpcGetMemHandle(&arr_h, d_arrival_flag));
    CHECK_CUDA(cudaIpcGetMemHandle(&rel_h, d_release_flag));
    cudaIpcMemHandle_t all_arr[MAX_GPUS], all_rel[MAX_GPUS];
    MPI_Allgather(&arr_h, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_arr, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgather(&rel_h, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_rel, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    CUdeviceptr peer_arr[MAX_GPUS], peer_rel[MAX_GPUS];
    for (int i = 0; i < local_size; i++) {
        if (i == local_rank) {
            peer_arr[i] = (CUdeviceptr)d_arrival_flag;
            peer_rel[i] = (CUdeviceptr)d_release_flag;
        } else {
            void *pa, *pr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&pa, all_arr[i], cudaIpcMemLazyEnablePeerAccess));
            CHECK_CUDA(cudaIpcOpenMemHandle(&pr, all_rel[i], cudaIpcMemLazyEnablePeerAccess));
            peer_arr[i] = (CUdeviceptr)pa;
            peer_rel[i] = (CUdeviceptr)pr;
        }
    }

    // Phase 1 for representative: split into write + wait
    CUstreamBatchMemOpParams p1_write[1];
    int p1_write_n = 0;
    CUstreamBatchMemOpParams p1_wait[MAX_GPUS];
    int p1_wait_n = 0;
    // Phase 1 for non-representative: combined
    CUstreamBatchMemOpParams p1_all[MAX_GPUS + 1];
    int p1_all_n = 0;

    if (is_rep && num_nodes > 1) {
        p1_write[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p1_write[0].writeValue.address = peer_arr[local_rank];
        p1_write[0].writeValue.value = 0;
        p1_write[0].writeValue.flags = 0;
        p1_write_n = 1;
        for (int r = 0; r < local_size; r++) {
            if (r == local_rank) continue;
            p1_wait[p1_wait_n].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            p1_wait[p1_wait_n].waitValue.address = peer_arr[r];
            p1_wait[p1_wait_n].waitValue.value = 0;
            p1_wait[p1_wait_n].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            p1_wait_n++;
        }
    }
    // All ranks (used for single-node, or non-rep multi-node)
    p1_all[p1_all_n].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    p1_all[p1_all_n].writeValue.address = peer_arr[local_rank];
    p1_all[p1_all_n].writeValue.value = 0;
    p1_all[p1_all_n].writeValue.flags = 0;
    p1_all_n++;
    for (int r = 0; r < local_size; r++) {
        if (r == local_rank) continue;
        p1_all[p1_all_n].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p1_all[p1_all_n].waitValue.address = peer_arr[r];
        p1_all[p1_all_n].waitValue.value = 0;
        p1_all[p1_all_n].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p1_all_n++;
    }

    // Phase 3: Tree-based release (binary tree fan-out)
    // Instead of rep writing to all 8 ranks (8 serial NVLink writes = ~12us),
    // use binary tree: rep → 2 children → 4 children → 8 total (2 rounds = ~6us)
    //
    // Binary tree: parent(i) = (i-1)/2, left(i) = 2i+1, right(i) = 2i+2
    // Each rank: wait for parent's release, then write to children's release flags

    int tree_parent = (local_rank == 0) ? -1 : (local_rank - 1) / 2;
    int tree_left  = 2 * local_rank + 1;
    int tree_right = 2 * local_rank + 2;
    int has_left   = (tree_left < local_size);
    int has_right  = (tree_right < local_size);

    // Phase 3 step A: wait for release from parent (skip for root/rep)
    CUstreamBatchMemOpParams p3_wait[1];
    int p3_wait_n = 0;
    if (tree_parent >= 0) {
        p3_wait[0].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p3_wait[0].waitValue.address = peer_rel[local_rank];
        p3_wait[0].waitValue.value = 0;
        p3_wait[0].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p3_wait_n = 1;
    }

    // Phase 3 step B: write release to children
    CUstreamBatchMemOpParams p3_write[2];
    int p3_write_n = 0;
    if (has_left) {
        p3_write[p3_write_n].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p3_write[p3_write_n].writeValue.address = peer_rel[tree_left];
        p3_write[p3_write_n].writeValue.value = 0;
        p3_write[p3_write_n].writeValue.flags = 0;
        p3_write_n++;
    }
    if (has_right) {
        p3_write[p3_write_n].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p3_write[p3_write_n].writeValue.address = peer_rel[tree_right];
        p3_write[p3_write_n].writeValue.value = 0;
        p3_write[p3_write_n].writeValue.flags = 0;
        p3_write_n++;
    }

    // ===== GPUDirect RDMA setup =====
    GDRBarrier rdma = {};
    MPI_Barrier(MPI_COMM_WORLD);
    if (is_rep && num_nodes > 1) {
        if (gdr_init(&rdma, node_id, num_nodes, shared_dir, dev) != 0) {
            fprintf(stderr, "GDR init failed on node %d\n", node_id);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (global_rank == 0) printf("GPUDirect RDMA initialized (flags in GPU memory)\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "ready");
    MPI_Barrier(MPI_COMM_WORLD);

    // Host-mapped flag for GPU→CPU signal
    volatile uint32_t* h_gpu_done = NULL;
    CUdeviceptr d_gpu_done = 0;
    if (is_rep && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void**)&h_gpu_done, sizeof(uint32_t),
                   cudaHostAllocMapped | cudaHostAllocWriteCombined));
        *h_gpu_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void**)&d_gpu_done, (void*)h_gpu_done, 0));
    }

    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // ===== Warmup (simple sequential, no overlap — reliability over speed) =====
    uint32_t intra_seq = 0, inter_seq = 0, gpu_done_seq = 0;
    for (int w = 0; w < warmup; w++) {
        intra_seq++;
        // Phase 1: all ranks do intra-node barrier
        p1_all[0].writeValue.value = intra_seq;
        for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
        CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

        // Phase 2: representatives do RDMA (sequential, with cudaStreamSync)
        if (num_nodes > 1 && is_rep) {
            gdr_barrier_exec(&rdma);
            CHECK_CU(cuStreamWaitValue32(stream, rdma.d_flag_cu, rdma.seq,
                     CU_STREAM_WAIT_VALUE_GEQ));
            CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        }

        // Phase 3: tree release
        if (num_nodes > 1) {
            inter_seq++;
            // Wait for parent (non-root only)
            if (p3_wait_n > 0) {
                p3_wait[0].waitValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_wait_n, p3_wait, 0));
            }
            // Write to children
            if (p3_write_n > 0) {
                for (int i = 0; i < p3_write_n; i++) p3_write[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_write_n, p3_write, 0));
            }
            CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        }

        // Cross-node sync every iteration (ensures no node races ahead)
        MPI_Barrier(MPI_COMM_WORLD);
        if (num_nodes > 1 && local_rank == 0)
            file_barrier(node_id, num_nodes, shared_dir, "warmup");
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // Reset (safe because all nodes are synced via file_barrier above)
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    intra_seq = 0; inter_seq = 0; gpu_done_seq = 0;
    if (is_rep && num_nodes > 1) {
        rdma.seq = 0;
        CHECK_CUDA(cudaMemset(rdma.d_flag, 0, sizeof(uint32_t)));
        *h_gpu_done = 0;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "pre");
    MPI_Barrier(MPI_COMM_WORLD);

    // ===== Main test =====
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            // OVERLAPPED: write flag → signal CPU → wait peers (parallel with RDMA)
            p1_write[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_n, p1_write, 0));
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
            for (int i = 0; i < p1_wait_n; i++) p1_wait[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_n, p1_wait, 0));

            // CPU: spin for GPU signal, then RDMA
            while (*h_gpu_done < gpu_done_seq) {}
            gdr_barrier_exec(&rdma);  // NIC writes directly to peer's GPU memory

            // GPU: wait for peer's RDMA to arrive in local GPU memory
            CHECK_CU(cuStreamWaitValue32(stream, rdma.d_flag_cu, rdma.seq, CU_STREAM_WAIT_VALUE_GEQ));

            // Phase 3: tree release (rep is root, writes to children only)
            inter_seq++;
            if (p3_write_n > 0) {
                for (int i = 0; i < p3_write_n; i++) p3_write[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_write_n, p3_write, 0));
            }
        } else if (num_nodes > 1) {
            // Non-representative: Phase 1, then tree Phase 3 (wait parent + write children)
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
            inter_seq++;
            if (p3_wait_n > 0) {
                p3_wait[0].waitValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_wait_n, p3_wait, 0));
            }
            if (p3_write_n > 0) {
                for (int i = 0; i < p3_write_n; i++) p3_write[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_write_n, p3_write, 0));
            }
        } else {
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
        }

        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    // ===== Stats =====
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us; sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double avg = sum / num_iters, p50 = lats[num_iters/2], p99 = lats[(int)(num_iters*0.99)];

    printf("Rank %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           global_rank, node_id, dev, avg, mn, p50, p99);

    // Global stats
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/.gdr_stat_r%d", shared_dir, global_rank);
        FILE* f = fopen(sp, "w"); fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99); fclose(f);
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga=0,gm=1e9,gp=0,gq=0;
            for (int r = 0; r < world_size; r++) {
                snprintf(sp, sizeof(sp), "%s/.gdr_stat_r%d", shared_dir, r);
                FILE* sf = fopen(sp, "r"); double a,m,p,q;
                if (sf) { fscanf(sf, "%lf %lf %lf %lf", &a,&m,&p,&q); fclose(sf); unlink(sp);
                ga+=a; if(m<gm)gm=m; gp+=p; gq+=q; }
            }
            ga/=world_size; gp/=world_size; gq/=world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + GPUDirect RDMA)\n");
            printf("World: %d (nodes=%d x gpus=%d)\n", world_size, num_nodes, local_size);
            printf("Phase 1: cuStreamBatchMemOp intra-node\n");
            printf("Phase 2: ibverbs RDMA to GPU memory (GPUDirect)\n");
            printf("Phase 3: cuStreamBatchMemOp release\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", ga);
            printf("Global min:   %.2f us\n", gm);
            printf("Global p50:   %.2f us\n", gp);
            printf("Global p99:   %.2f us\n", gq);
            printf("========================================\n");
            file_cleanup(0, num_nodes, shared_dir, "ready");
            file_cleanup(0, num_nodes, shared_dir, "pre");
            file_cleanup(0, num_nodes, shared_dir, "stats");
        }
    } else {
        double* all_a = NULL;
        if (global_rank == 0) all_a = (double*)malloc(world_size*sizeof(double));
        MPI_Gather(&avg, 1, MPI_DOUBLE, all_a, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga=0; for (int i=0;i<world_size;i++) ga+=all_a[i]; ga/=world_size;
            printf("========================================\n");
            printf("Hierarchical (Zero-CTA + GPUDirect RDMA)\nSingle-node avg: %.2f us\n", ga);
            printf("========================================\n");
            free(all_a);
        }
    }

    free(lats); free(ev_start); free(ev_end);
    for (int i = 0; i < local_size; i++) if (i != local_rank) {
        cudaIpcCloseMemHandle((void*)peer_arr[i]); cudaIpcCloseMemHandle((void*)peer_rel[i]);
    }
    cudaFree(d_arrival_flag); cudaFree(d_release_flag);
    if (h_gpu_done) cudaFreeHost((void*)h_gpu_done);
    cudaStreamDestroy(cuda_stream);
    if (is_rep && num_nodes > 1) gdr_destroy(&rdma);
    MPI_Finalize();
    return 0;
}
