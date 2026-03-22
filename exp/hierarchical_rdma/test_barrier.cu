// Hierarchical Barrier: Zero-CTA intra-node + ibverbs RDMA inter-node
//
// Phase 1: cuStreamBatchMemOp intra-node barrier (~11 us)
// Phase 2: ibverbs RDMA write between representative GPUs (~6 us)
// Phase 3: cuStreamBatchMemOp intra-node release (~5 us)
//
// No NCCL needed for inter-node. Direct ibverbs on mlx5_0 (brainpf7).
// QP info exchanged via shared filesystem.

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

// ============================================================
// File-based barrier (for setup coordination only)
// ============================================================
void file_barrier(int node_id, int num_nodes, const char* dir, const char* tag) {
    char p[512];
    snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, node_id);
    FILE* f = fopen(p, "w"); fprintf(f, "1"); fclose(f);
    for (int n = 0; n < num_nodes; n++) {
        snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, n);
        while (access(p, F_OK) != 0) usleep(1000);
    }
    usleep(50000);  // 50ms NFS settle
}
void file_cleanup(int node_id, int num_nodes, const char* dir, const char* tag) {
    if (node_id == 0) {
        char p[512];
        for (int n = 0; n < num_nodes; n++) {
            snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, n);
            unlink(p);
        }
    }
}

// ============================================================
// ibverbs RDMA barrier state (for inter-node Phase 2)
// ============================================================
struct QPInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t addr;
    union ibv_gid gid;
};

struct RDMABarrier {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr;

    volatile uint32_t* local_flag;  // host memory, RDMA target
    uint32_t seq;

    // Peer info
    uint32_t peer_qpn;
    uint32_t peer_rkey;
    uint64_t peer_addr;
};

int rdma_init(RDMABarrier* b, int node_id, int num_nodes, const char* shared_dir) {
    // Open IB device
    int num_devs;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    struct ibv_device* ib_dev = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(ibv_get_device_name(dev_list[i]), IB_DEVICE) == 0) {
            ib_dev = dev_list[i];
            break;
        }
    }
    if (!ib_dev) { fprintf(stderr, "IB device %s not found\n", IB_DEVICE); return -1; }

    b->ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);
    if (!b->ctx) { fprintf(stderr, "ibv_open_device failed\n"); return -1; }

    b->pd = ibv_alloc_pd(b->ctx);
    b->cq = ibv_create_cq(b->ctx, 16, NULL, NULL, 0);

    // Allocate host flag (RDMA target)
    posix_memalign((void**)&b->local_flag, 64, sizeof(uint32_t));
    *b->local_flag = 0;
    b->seq = 0;

    // Register memory
    b->mr = ibv_reg_mr(b->pd, (void*)b->local_flag, sizeof(uint32_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                       IBV_ACCESS_REMOTE_READ);
    if (!b->mr) { fprintf(stderr, "ibv_reg_mr failed\n"); return -1; }

    // Create QP (RC)
    struct ibv_qp_init_attr qp_attr = {};
    qp_attr.send_cq = b->cq;
    qp_attr.recv_cq = b->cq;
    qp_attr.qp_type = IBV_QPT_RC;
    qp_attr.cap.max_send_wr = 16;
    qp_attr.cap.max_recv_wr = 16;
    qp_attr.cap.max_send_sge = 1;
    qp_attr.cap.max_recv_sge = 1;
    qp_attr.cap.max_inline_data = 64;
    qp_attr.sq_sig_all = 0;
    b->qp = ibv_create_qp(b->pd, &qp_attr);
    if (!b->qp) { fprintf(stderr, "ibv_create_qp failed\n"); return -1; }

    // Get local GID
    union ibv_gid local_gid;
    ibv_query_gid(b->ctx, IB_PORT, IB_GID_INDEX, &local_gid);

    // Build local QP info
    QPInfo my_info;
    my_info.qpn = b->qp->qp_num;
    my_info.psn = rand() & 0xFFFFFF;
    my_info.rkey = b->mr->rkey;
    my_info.addr = (uint64_t)b->local_flag;
    my_info.gid = local_gid;

    // Exchange QP info via shared file
    char path[512];
    snprintf(path, sizeof(path), "%s/.rdma_qpinfo_n%d", shared_dir, node_id);
    FILE* f = fopen(path, "wb");
    fwrite(&my_info, sizeof(my_info), 1, f);
    fflush(f); fsync(fileno(f));
    fclose(f);

    // Wait for peer
    file_barrier(node_id, num_nodes, shared_dir, "qp");

    int peer_id = 1 - node_id;  // 2-node assumption
    QPInfo peer_info;
    snprintf(path, sizeof(path), "%s/.rdma_qpinfo_n%d", shared_dir, peer_id);

    // Retry read (NFS cache)
    for (int retry = 0; retry < 100; retry++) {
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            if (ftell(f) >= (long)sizeof(QPInfo)) {
                fseek(f, 0, SEEK_SET);
                fread(&peer_info, sizeof(peer_info), 1, f);
                fclose(f);
                break;
            }
            fclose(f);
        }
        usleep(100000);
    }

    b->peer_qpn = peer_info.qpn;
    b->peer_rkey = peer_info.rkey;
    b->peer_addr = peer_info.addr;

    // Transition QP: RESET → INIT
    {
        struct ibv_qp_attr attr = {};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = IB_PORT;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        ibv_modify_qp(b->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    }
    // INIT → RTR
    {
        struct ibv_qp_attr attr = {};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_4096;
        attr.dest_qp_num = peer_info.qpn;
        attr.rq_psn = peer_info.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.dlid = 0;
        attr.ah_attr.sl = 0;
        attr.ah_attr.src_path_bits = 0;
        attr.ah_attr.port_num = IB_PORT;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.dgid = peer_info.gid;
        attr.ah_attr.grh.sgid_index = IB_GID_INDEX;
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = 0;
        ibv_modify_qp(b->qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    }
    // RTR → RTS
    {
        struct ibv_qp_attr attr = {};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = my_info.psn;
        attr.max_rd_atomic = 1;
        ibv_modify_qp(b->qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    }

    file_barrier(node_id, num_nodes, shared_dir, "rts");

    // Cleanup QP info files
    if (node_id == 0) {
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.rdma_qpinfo_n%d", shared_dir, n);
            unlink(path);
        }
        file_cleanup(0, num_nodes, shared_dir, "qp");
        file_cleanup(0, num_nodes, shared_dir, "rts");
    }

    return 0;
}

// RDMA barrier: write my seq to peer's flag, spin-wait on local flag
void rdma_barrier_exec(RDMABarrier* b) {
    b->seq++;
    uint32_t seq = b->seq;

    // RDMA write my seq to peer's flag
    struct ibv_sge sge = {};
    sge.addr = (uint64_t)&seq;
    sge.length = sizeof(uint32_t);
    sge.lkey = 0;  // inline data, no lkey needed

    struct ibv_send_wr wr = {};
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = b->peer_addr;
    wr.wr.rdma.rkey = b->peer_rkey;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    struct ibv_send_wr* bad_wr;
    ibv_post_send(b->qp, &wr, &bad_wr);

    // Poll CQ for send completion
    struct ibv_wc wc;
    while (ibv_poll_cq(b->cq, 1, &wc) < 1) {}

    // Spin-wait on local flag for peer's write
    while (*b->local_flag < seq) {}
}

void rdma_destroy(RDMABarrier* b) {
    if (b->qp) ibv_destroy_qp(b->qp);
    if (b->mr) ibv_dereg_mr(b->mr);
    if (b->cq) ibv_destroy_cq(b->cq);
    if (b->pd) ibv_dealloc_pd(b->pd);
    if (b->ctx) ibv_close_device(b->ctx);
    free((void*)b->local_flag);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 50;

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

    if (global_rank == 0)
        printf("Hierarchical Barrier (Zero-CTA + ibverbs RDMA)\n"
               "World: %d (nodes=%d x local=%d), Iters: %d\n",
               world_size, num_nodes, local_size, num_iters);

    // ===== Setup intra-node IPC flags =====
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

    // Build Phase 1 params (intra-node arrival)
    CUstreamBatchMemOpParams p1_params[MAX_GPUS + 1];
    int p1_ops = 0;
    p1_params[p1_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    p1_params[p1_ops].writeValue.address = peer_arr[local_rank];
    p1_params[p1_ops].writeValue.value = 0;
    p1_params[p1_ops].writeValue.flags = 0;
    p1_ops++;
    for (int r = 0; r < local_size; r++) {
        if (r == local_rank) continue;
        p1_params[p1_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p1_params[p1_ops].waitValue.address = peer_arr[r];
        p1_params[p1_ops].waitValue.value = 0;
        p1_params[p1_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p1_ops++;
    }

    // Build Phase 3 params (intra-node release)
    CUstreamBatchMemOpParams p3_params[MAX_GPUS + 1];
    int p3_ops = 0;
    int is_rep = (local_rank == 0);
    if (is_rep) {
        for (int r = 0; r < local_size; r++) {
            p3_params[p3_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            p3_params[p3_ops].writeValue.address = peer_rel[r];
            p3_params[p3_ops].writeValue.value = 0;
            p3_params[p3_ops].writeValue.flags = 0;
            p3_ops++;
        }
    } else {
        p3_params[p3_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p3_params[p3_ops].waitValue.address = peer_rel[local_rank];
        p3_params[p3_ops].waitValue.value = 0;
        p3_params[p3_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p3_ops++;
    }

    // ===== Setup RDMA (representatives only) =====
    RDMABarrier rdma = {};
    MPI_Barrier(MPI_COMM_WORLD);  // all ranks sync before RDMA setup
    if (is_rep && num_nodes > 1) {
        if (rdma_init(&rdma, node_id, num_nodes, shared_dir) != 0) {
            fprintf(stderr, "RDMA init failed on node %d\n", node_id);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (global_rank == 0) printf("RDMA initialized (mlx5_0, GID index %d)\n", IB_GID_INDEX);
    }
    MPI_Barrier(MPI_COMM_WORLD);  // all ranks wait for RDMA setup to finish
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "ready");
    MPI_Barrier(MPI_COMM_WORLD);

    // Host-mapped flag for GPU→CPU signaling (avoids cudaStreamSynchronize)
    volatile uint32_t* h_gpu_done = NULL;   // host pointer (CPU reads)
    CUdeviceptr d_gpu_done = 0;             // device pointer (GPU writes)
    if (is_rep && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void**)&h_gpu_done, sizeof(uint32_t),
                   cudaHostAllocMapped | cudaHostAllocWriteCombined));
        *h_gpu_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void**)&d_gpu_done, (void*)h_gpu_done, 0));
    }

    // Host-mapped RDMA-done flag: CPU writes after RDMA, GPU waits before Phase 3
    volatile uint32_t* h_rdma_done = NULL;
    CUdeviceptr d_rdma_done = 0;
    if (is_rep && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void**)&h_rdma_done, sizeof(uint32_t),
                   cudaHostAllocMapped));
        *h_rdma_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void**)&d_rdma_done, (void*)h_rdma_done, 0));
    }

    // For representative: split Phase 1 into "write" (1 op) and "wait" (N-1 ops)
    // so CPU can start RDMA after write, while GPU waits for peers in parallel
    CUstreamBatchMemOpParams p1_write_params[2];  // write arrival flag
    int p1_write_ops = 0;
    CUstreamBatchMemOpParams p1_wait_params[MAX_GPUS];  // wait for peers
    int p1_wait_ops = 0;
    if (is_rep && num_nodes > 1) {
        // Write own arrival flag only
        p1_write_params[p1_write_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p1_write_params[p1_write_ops].writeValue.address = peer_arr[local_rank];
        p1_write_params[p1_write_ops].writeValue.value = 0;
        p1_write_params[p1_write_ops].writeValue.flags = 0;
        p1_write_ops++;
        // Wait for all peers (separate batch, runs in parallel with RDMA)
        for (int r = 0; r < local_size; r++) {
            if (r == local_rank) continue;
            p1_wait_params[p1_wait_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            p1_wait_params[p1_wait_ops].waitValue.address = peer_arr[r];
            p1_wait_params[p1_wait_ops].waitValue.value = 0;
            p1_wait_params[p1_wait_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            p1_wait_ops++;
        }
    }

    // Stream
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // Warmup
    uint32_t intra_seq = 0, inter_seq = 0;
    uint32_t gpu_done_seq = 0;
    uint32_t warmup_rdma_done = 0;
    for (int w = 0; w < warmup; w++) {
        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            // Overlapped warmup
            p1_write_params[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_ops, p1_write_params, 0));
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
            for (int i = 0; i < p1_wait_ops; i++) p1_wait_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_ops, p1_wait_params, 0));
            while (*h_gpu_done < gpu_done_seq) {}
            rdma_barrier_exec(&rdma);
            warmup_rdma_done++;
            *h_rdma_done = warmup_rdma_done;
            CHECK_CU(cuStreamWaitValue32(stream, d_rdma_done, warmup_rdma_done,
                     CU_STREAM_WAIT_VALUE_GEQ));
            inter_seq++;
            for (int i = 0; i < p3_ops; i++) p3_params[i].writeValue.value = inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else {
            p1_params[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1_params, 0));
            if (num_nodes > 1) {
                inter_seq++;
                p3_params[0].waitValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // Reset
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    intra_seq = 0; inter_seq = 0; gpu_done_seq = 0;
    if (is_rep && num_nodes > 1) {
        rdma.seq = 0; *rdma.local_flag = 0; *h_gpu_done = 0; *h_rdma_done = 0;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "pretest");
    MPI_Barrier(MPI_COMM_WORLD);

    // Precise cross-node sync using RDMA before main test (eliminates startup skew)
    if (num_nodes > 1 && is_rep) {
        for (int s = 0; s < 10; s++) {
            rdma.seq++;
            // RDMA write to peer
            uint32_t sv = rdma.seq;
            struct ibv_sge ssge = {}; ssge.addr = (uint64_t)&sv; ssge.length = 4; ssge.lkey = 0;
            struct ibv_send_wr swr = {}; swr.opcode = IBV_WR_RDMA_WRITE;
            swr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
            swr.wr.rdma.remote_addr = rdma.peer_addr; swr.wr.rdma.rkey = rdma.peer_rkey;
            swr.sg_list = &ssge; swr.num_sge = 1;
            struct ibv_send_wr* bwr; ibv_post_send(rdma.qp, &swr, &bwr);
            struct ibv_wc wc; while (ibv_poll_cq(rdma.cq, 1, &wc) < 1) {}
            while (*rdma.local_flag < rdma.seq) {}
        }
        // Reset RDMA state for main test
        rdma.seq = 0; *rdma.local_flag = 0;
    }
    MPI_Barrier(MPI_COMM_WORLD);  // all local ranks wait for rep sync

    // ===== Main test =====
    uint32_t rdma_done_seq = 0;
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));

        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            // OVERLAPPED approach for representative:
            // 1. Write own arrival flag (fast, local)
            p1_write_params[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_ops, p1_write_params, 0));

            // 2. Signal CPU that arrival flag is written
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));

            // 3. Enqueue wait for all local peers (runs on GPU in parallel with RDMA)
            for (int i = 0; i < p1_wait_ops; i++)
                p1_wait_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_ops, p1_wait_params, 0));

            // 4. CPU: spin until GPU wrote arrival flag, then do RDMA
            while (*h_gpu_done < gpu_done_seq) {}
            rdma_barrier_exec(&rdma);

            // 5. CPU signals GPU that RDMA is done (write to host-mapped memory)
            rdma_done_seq++;
            *h_rdma_done = rdma_done_seq;

            // 6. GPU: wait for RDMA done before Phase 3
            CHECK_CU(cuStreamWaitValue32(stream, d_rdma_done, rdma_done_seq,
                     CU_STREAM_WAIT_VALUE_GEQ));

            // Phase 3: release all local ranks
            inter_seq++;
            for (int i = 0; i < p3_ops; i++) p3_params[i].writeValue.value = inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else if (num_nodes > 1) {
            // Non-representative: standard Phase 1 + Phase 3 wait
            p1_params[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1_params, 0));
            inter_seq++;
            p3_params[0].waitValue.value = inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else {
            // Single-node: just Phase 1
            p1_params[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1_params, 0));
        }

        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
    }
    // One final sync after all iterations
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    // ===== Stats =====
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us;
        sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    double avg = sum / num_iters;
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];

    printf("Rank %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           global_rank, node_id, dev, avg, mn, p50, p99);

    // Global stats
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/.rdma_stat_r%d", shared_dir, global_rank);
        FILE* f = fopen(sp, "w"); fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99); fclose(f);
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga = 0, gm = 1e9, gp = 0, gq = 0;
            for (int r = 0; r < world_size; r++) {
                snprintf(sp, sizeof(sp), "%s/.rdma_stat_r%d", shared_dir, r);
                FILE* sf = fopen(sp, "r"); double a,m,p,q;
                fscanf(sf, "%lf %lf %lf %lf", &a, &m, &p, &q); fclose(sf); unlink(sp);
                ga += a; if (m < gm) gm = m; gp += p; gq += q;
            }
            ga /= world_size; gp /= world_size; gq /= world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + RDMA)\n");
            printf("World: %d (nodes=%d x gpus=%d)\n", world_size, num_nodes, local_size);
            printf("Phase 1: cuStreamBatchMemOp intra-node\n");
            printf("Phase 2: ibverbs RDMA write (mlx5_0)\n");
            printf("Phase 3: cuStreamBatchMemOp release\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", ga);
            printf("Global min:   %.2f us\n", gm);
            printf("Global p50:   %.2f us\n", gp);
            printf("Global p99:   %.2f us\n", gq);
            printf("========================================\n");
            file_cleanup(0, num_nodes, shared_dir, "ready");
            file_cleanup(0, num_nodes, shared_dir, "pretest");
            file_cleanup(0, num_nodes, shared_dir, "stats");
        }
    } else {
        double* all_a = NULL;
        if (global_rank == 0) all_a = (double*)malloc(world_size * sizeof(double));
        MPI_Gather(&avg, 1, MPI_DOUBLE, all_a, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga = 0;
            for (int i = 0; i < world_size; i++) ga += all_a[i];
            ga /= world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + RDMA)\n");
            printf("Single-node, Global avg: %.2f us\n", ga);
            printf("========================================\n");
            free(all_a);
        }
    }

    // Cleanup
    free(lats); free(ev_start); free(ev_end);
    for (int i = 0; i < local_size; i++) {
        if (i != local_rank) {
            cudaIpcCloseMemHandle((void*)peer_arr[i]);
            cudaIpcCloseMemHandle((void*)peer_rel[i]);
        }
    }
    cudaFree(d_arrival_flag); cudaFree(d_release_flag);
    cudaStreamDestroy(cuda_stream);
    if (is_rep && num_nodes > 1) rdma_destroy(&rdma);
    MPI_Finalize();
    return 0;
}
