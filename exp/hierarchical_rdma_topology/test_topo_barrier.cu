// test_topo_barrier.cu — Topology-aware hierarchical barrier test
//
// Extends hierarchical_rdma/test_barrier.cu with:
//   • Topology detection at startup (GPU + IB inventory)
//   • Shared-FS publishing so all nodes see each other's capabilities
//   • Background TopoMonitor watching for IB port flaps and node failures
//   • Topology change callback that logs events with timestamps
//   • Topology-aware barrier: if the peer node is known-dead the
//     representative skips Phase 2 (RDMA) and proceeds locally
//
// Barrier phases (unchanged from hierarchical_rdma):
//   Phase 1  cuStreamBatchMemOp  intra-node arrival  (~11 µs)
//   Phase 2  ibverbs RDMA write  inter-node sync      (~6 µs)
//   Phase 3  cuStreamBatchMemOp  intra-node release   (~5 µs)
//
// Environment variables (same as hierarchical_rdma):
//   NODE_ID    — this node's integer ID (0-based)
//   NUM_NODES  — total number of nodes
//   SHARED_DIR — NFS path visible to all nodes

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
#include <pthread.h>

#include "topology.h"

// ====================================================================
// Config
// ====================================================================
#define MAX_GPUS     16
#define IB_DEVICE    "mlx5_0"
#define IB_PORT      1
#define IB_GID_INDEX 3

// ====================================================================
// Error macros
// ====================================================================
static int g_rank = 0;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA %s:%d: %s\n", g_rank, __FILE__, __LINE__, \
                cudaGetErrorString(_e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult _e = (call); \
    if (_e != CUDA_SUCCESS) { \
        const char *_s; cuGetErrorString(_e, &_s); \
        fprintf(stderr, "R%d CU %s:%d: %s\n", g_rank, __FILE__, __LINE__, \
                _s ? _s : "?"); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// ====================================================================
// File-based barrier (setup coordination via NFS, unchanged)
// ====================================================================
static void file_barrier(int node_id, int num_nodes,
                         const char *dir, const char *tag) {
    char p[512];
    snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, node_id);
    FILE *f = fopen(p, "w"); fprintf(f, "1"); fclose(f);
    for (int n = 0; n < num_nodes; n++) {
        snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, n);
        while (access(p, F_OK) != 0) usleep(1000);
    }
    usleep(50000);
}
static void file_cleanup(int node_id, int num_nodes,
                         const char *dir, const char *tag) {
    if (node_id != 0) return;
    char p[512];
    for (int n = 0; n < num_nodes; n++) {
        snprintf(p, sizeof(p), "%s/.rdma_%s_n%d", dir, tag, n);
        unlink(p);
    }
}

// ====================================================================
// ibverbs RDMA barrier state
// ====================================================================
struct QPInfo {
    uint32_t      qpn, psn, rkey;
    uint64_t      addr;
    union ibv_gid gid;
};

struct RDMABarrier {
    struct ibv_context *ctx;
    struct ibv_pd      *pd;
    struct ibv_cq      *cq;
    struct ibv_qp      *qp;
    struct ibv_mr      *mr;
    volatile uint32_t  *local_flag;
    uint32_t            seq;
    uint32_t            peer_qpn, peer_rkey;
    uint64_t            peer_addr;
};

static int rdma_init(RDMABarrier *b, int node_id, int num_nodes,
                     const char *shared_dir) {
    int num_devs;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    struct ibv_device  *ib_dev  = NULL;
    for (int i = 0; i < num_devs; i++)
        if (strcmp(ibv_get_device_name(dev_list[i]), IB_DEVICE) == 0)
            { ib_dev = dev_list[i]; break; }
    if (!ib_dev) {
        fprintf(stderr, "IB device %s not found\n", IB_DEVICE);
        ibv_free_device_list(dev_list);
        return -1;
    }

    b->ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);
    if (!b->ctx) return -1;

    b->pd = ibv_alloc_pd(b->ctx);
    b->cq = ibv_create_cq(b->ctx, 16, NULL, NULL, 0);
    if (posix_memalign((void **)&b->local_flag, 64, sizeof(uint32_t)) != 0) {
        fprintf(stderr, "posix_memalign failed\n"); return -1;
    }
    *b->local_flag = 0;  b->seq = 0;

    b->mr = ibv_reg_mr(b->pd, (void *)b->local_flag, sizeof(uint32_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                       IBV_ACCESS_REMOTE_READ);
    if (!b->mr) return -1;

    struct ibv_qp_init_attr qa = {};
    qa.send_cq = b->cq; qa.recv_cq = b->cq;
    qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = 16; qa.cap.max_recv_wr = 16;
    qa.cap.max_send_sge = qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 64;
    b->qp = ibv_create_qp(b->pd, &qa);
    if (!b->qp) return -1;

    union ibv_gid local_gid;
    ibv_query_gid(b->ctx, IB_PORT, IB_GID_INDEX, &local_gid);

    QPInfo my_info = { b->qp->qp_num, (uint32_t)(rand() & 0xFFFFFF),
                       b->mr->rkey, (uint64_t)b->local_flag, local_gid };
    char path[512];
    snprintf(path, sizeof(path), "%s/.rdma_qpinfo_n%d", shared_dir, node_id);
    FILE *f = fopen(path, "wb");
    fwrite(&my_info, sizeof(my_info), 1, f);
    fflush(f); fsync(fileno(f)); fclose(f);

    file_barrier(node_id, num_nodes, shared_dir, "qp");

    QPInfo peer_info = {};
    int peer_id = 1 - node_id;
    snprintf(path, sizeof(path), "%s/.rdma_qpinfo_n%d", shared_dir, peer_id);
    for (int retry = 0; retry < 100; retry++) {
        f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            if (ftell(f) >= (long)sizeof(QPInfo)) {
                fseek(f, 0, SEEK_SET);
                if (fread(&peer_info, sizeof(peer_info), 1, f) == 1) {
                    fclose(f); break;
                }
                fclose(f);
            }
            fclose(f);
        }
        usleep(100000);
    }
    b->peer_qpn = peer_info.qpn;
    b->peer_rkey = peer_info.rkey;
    b->peer_addr = peer_info.addr;

    // QP state machine: RESET → INIT → RTR → RTS
    { struct ibv_qp_attr a = {};
      a.qp_state = IBV_QPS_INIT; a.pkey_index = 0;
      a.port_num = IB_PORT;
      a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                          IBV_ACCESS_LOCAL_WRITE;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                    IBV_QP_PORT | IBV_QP_ACCESS_FLAGS); }
    { struct ibv_qp_attr a = {};
      a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096;
      a.dest_qp_num = peer_info.qpn; a.rq_psn = peer_info.psn;
      a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
      a.ah_attr.port_num = IB_PORT; a.ah_attr.is_global = 1;
      a.ah_attr.grh.dgid = peer_info.gid;
      a.ah_attr.grh.sgid_index = IB_GID_INDEX; a.ah_attr.grh.hop_limit = 64;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                    IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                    IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER); }
    { struct ibv_qp_attr a = {};
      a.qp_state = IBV_QPS_RTS; a.timeout = 14;
      a.retry_cnt = 7; a.rnr_retry = 7;
      a.sq_psn = my_info.psn; a.max_rd_atomic = 1;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT |
                    IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                    IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC); }

    file_barrier(node_id, num_nodes, shared_dir, "rts");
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

static void rdma_exec(RDMABarrier *b) {
    b->seq++;
    uint32_t seq = b->seq;
    struct ibv_sge sge = { (uint64_t)&seq, sizeof(uint32_t), 0 };
    struct ibv_send_wr wr = {};
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = b->peer_addr;
    wr.wr.rdma.rkey = b->peer_rkey;
    wr.sg_list = &sge; wr.num_sge = 1;
    struct ibv_send_wr *bad;
    ibv_post_send(b->qp, &wr, &bad);
    struct ibv_wc wc;
    while (ibv_poll_cq(b->cq, 1, &wc) < 1) {}
    while (*b->local_flag < seq) {}
}

static void rdma_destroy(RDMABarrier *b) {
    if (b->qp) ibv_destroy_qp(b->qp);
    if (b->mr) ibv_dereg_mr(b->mr);
    if (b->cq) ibv_destroy_cq(b->cq);
    if (b->pd) ibv_dealloc_pd(b->pd);
    if (b->ctx) ibv_close_device(b->ctx);
    free((void *)b->local_flag);
}

// ====================================================================
// Topology change callback
// ====================================================================
static void on_topo_change(const TopoEvent *ev, void *user_data) {
    int *global_rank_ptr = (int *)user_data;
    printf("[TOPO] R%d  t=%llu µs  %-14s  node=%d  %s\n",
           *global_rank_ptr,
           (unsigned long long)ev->timestamp_us,
           topo_event_type_str(ev->type),
           ev->node_id,
           ev->description);
    fflush(stdout);
}

// ====================================================================
// Main
// ====================================================================
int main(int argc, char *argv[]) {
    int num_iters = 100;
    int warmup    = 50;

    MPI_Init(&argc, &argv);
    int local_rank, local_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    if (argc > 1) num_iters = atoi(argv[1]);

    char *env_node_id   = getenv("NODE_ID");
    char *env_num_nodes = getenv("NUM_NODES");
    char *env_shared    = getenv("SHARED_DIR");
    int   node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int   num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char *shared_dir = env_shared ? env_shared : "/tmp";

    int global_rank = node_id * local_size + local_rank;
    int world_size  = num_nodes * local_size;
    g_rank = global_rank;

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (global_rank == 0)
        printf("Topology-Aware Hierarchical Barrier (Zero-CTA + ibverbs RDMA)\n"
               "World: %d (nodes=%d × local=%d), Iters: %d\n",
               world_size, num_nodes, local_size, num_iters);

    // ==================================================================
    // TOPOLOGY INIT (only representative rank on each node coordinates)
    // ==================================================================
    TopologySnapshot topo_snapshot = {};
    pthread_rwlock_init(&topo_snapshot.lock, NULL);

    // Detect and publish local node info (all ranks detect, rep publishes)
    NodeInfo local_node_info = {};
    topo_detect_local_node(node_id, &local_node_info);

    if (local_rank == 0) {
        // Representative publishes this node's topology to shared FS
        if (topo_publish_local(shared_dir, &local_node_info) == 0) {
            if (global_rank == 0)
                printf("[TOPO] Node %d published topology to %s\n",
                       node_id, shared_dir);
        } else {
            fprintf(stderr, "[TOPO] Node %d: failed to publish topology\n",
                    node_id);
        }
        // Write initial heartbeat immediately
        topo_write_heartbeat(shared_dir, node_id);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Wait until all nodes have published
    if (local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "topo_pub");
    MPI_Barrier(MPI_COMM_WORLD);

    // Load all nodes' info into the snapshot
    pthread_rwlock_wrlock(&topo_snapshot.lock);
    topo_snapshot.num_nodes = num_nodes;
    // Local node
    memcpy(&topo_snapshot.nodes[node_id], &local_node_info,
           sizeof(local_node_info));
    // Remote nodes
    for (int n = 0; n < num_nodes; n++) {
        if (n == node_id) continue;
        if (topo_load_remote(shared_dir, n, &topo_snapshot.nodes[n]) != 0) {
            fprintf(stderr, "[TOPO] R%d: failed to load node %d info\n",
                    global_rank, n);
            topo_snapshot.nodes[n].node_id = n;
            topo_snapshot.nodes[n].alive   = 0;
        }
    }
    topo_snapshot.version = 1;
    pthread_rwlock_unlock(&topo_snapshot.lock);

    // Print initial topology (rank 0 only)
    if (global_rank == 0) {
        printf("\n[TOPO] Initial topology snapshot:\n");
        topo_snapshot_rlock(&topo_snapshot);
        topo_print_snapshot(&topo_snapshot);
        topo_snapshot_runlock(&topo_snapshot);
        printf("\n");
    }

    // Start the background monitor (representative only to avoid FS hammering)
    TopoMonitor *monitor = NULL;
    if (local_rank == 0) {
        monitor = topo_monitor_create(shared_dir, node_id, num_nodes,
                                      &topo_snapshot);
        if (monitor) {
            topo_monitor_register_callback(monitor, on_topo_change,
                                           &global_rank);
            if (topo_monitor_start(monitor) == 0) {
                if (global_rank == 0)
                    printf("[TOPO] Monitor started (poll=%llu ms, "
                           "hb_interval=%llu ms, dead_timeout=%llu ms)\n\n",
                           (unsigned long long)(TOPO_POLL_INTERVAL_US / 1000),
                           (unsigned long long)(TOPO_HEARTBEAT_INTERVAL_US / 1000),
                           (unsigned long long)(TOPO_DEAD_TIMEOUT_US / 1000));
            }
        }
    }

    // ==================================================================
    // BARRIER SETUP (identical to hierarchical_rdma/test_barrier.cu)
    // ==================================================================
    int *d_arr, *d_rel;
    CHECK_CUDA(cudaMalloc(&d_arr, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_rel, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arr, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_rel, 0, sizeof(uint32_t)));

    cudaIpcMemHandle_t arr_h, rel_h;
    CHECK_CUDA(cudaIpcGetMemHandle(&arr_h, d_arr));
    CHECK_CUDA(cudaIpcGetMemHandle(&rel_h, d_rel));

    cudaIpcMemHandle_t all_arr[MAX_GPUS], all_rel[MAX_GPUS];
    MPI_Allgather(&arr_h, sizeof(arr_h), MPI_BYTE,
                  all_arr, sizeof(arr_h), MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgather(&rel_h, sizeof(rel_h), MPI_BYTE,
                  all_rel, sizeof(rel_h), MPI_BYTE, MPI_COMM_WORLD);

    CUdeviceptr peer_arr[MAX_GPUS], peer_rel[MAX_GPUS];
    for (int i = 0; i < local_size; i++) {
        if (i == local_rank) {
            peer_arr[i] = (CUdeviceptr)d_arr;
            peer_rel[i] = (CUdeviceptr)d_rel;
        } else {
            void *pa, *pr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&pa, all_arr[i],
                       cudaIpcMemLazyEnablePeerAccess));
            CHECK_CUDA(cudaIpcOpenMemHandle(&pr, all_rel[i],
                       cudaIpcMemLazyEnablePeerAccess));
            peer_arr[i] = (CUdeviceptr)pa;
            peer_rel[i] = (CUdeviceptr)pr;
        }
    }

    // Phase 1: full intra-node batch (for non-rep ranks)
    CUstreamBatchMemOpParams p1[MAX_GPUS + 1];
    int p1_ops = 0;
    
    // Write operation
    p1[p1_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    p1[p1_ops].writeValue.address = peer_arr[local_rank];
    p1[p1_ops].writeValue.value = 0;
    p1[p1_ops].writeValue.flags = 0;
    p1_ops++;
    
    for (int r = 0; r < local_size; r++) {
        if (r == local_rank) continue;
        // Wait operation
        p1[p1_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p1[p1_ops].waitValue.address = peer_arr[r];
        p1[p1_ops].waitValue.value = 0;
        p1[p1_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p1_ops++;
    }

    // Phase 3: rep writes all release flags; non-rep waits on own
    CUstreamBatchMemOpParams p3[MAX_GPUS + 1];
    int p3_ops = 0;
    int is_rep = (local_rank == 0);
    if (is_rep) {
        for (int r = 0; r < local_size; r++) {
            p3[p3_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            p3[p3_ops].writeValue.address = peer_rel[r];
            p3[p3_ops].writeValue.value   = 0;
            p3[p3_ops].writeValue.flags   = 0;
            p3_ops++;
        }
    } else {
        p3[0].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p3[0].waitValue.address = peer_rel[local_rank];
        p3[0].waitValue.value   = 0;
        p3[0].waitValue.flags   = CU_STREAM_WAIT_VALUE_GEQ;
        p3_ops = 1;
    }

    // Rep-only overlapped Phase 1 split (write / wait)
    CUstreamBatchMemOpParams p1w[2], p1wt[MAX_GPUS];
    int p1w_ops = 0, p1wt_ops = 0;
    if (is_rep && num_nodes > 1) {
        p1w[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p1w[0].writeValue.address = peer_arr[local_rank];
        p1w[0].writeValue.value   = 0;
        p1w[0].writeValue.flags   = 0;
        p1w_ops = 1;
        for (int r = 0; r < local_size; r++) {
            if (r == local_rank) continue;
            p1wt[p1wt_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            p1wt[p1wt_ops].waitValue.address = peer_arr[r];
            p1wt[p1wt_ops].waitValue.value   = 0;
            p1wt[p1wt_ops].waitValue.flags   = CU_STREAM_WAIT_VALUE_GEQ;
            p1wt_ops++;
        }
    }

    // RDMA barrier (representatives only)
    RDMABarrier rdma = {};
    MPI_Barrier(MPI_COMM_WORLD);
    if (is_rep && num_nodes > 1) {
        if (rdma_init(&rdma, node_id, num_nodes, shared_dir) != 0) {
            fprintf(stderr, "RDMA init failed on node %d\n", node_id);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (global_rank == 0)
            printf("RDMA QP ready (mlx5_0, GID idx %d)\n", IB_GID_INDEX);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "ready");
    MPI_Barrier(MPI_COMM_WORLD);

    // Host-mapped flags for GPU↔CPU signaling
    volatile uint32_t *h_gpu_done = NULL;
    volatile uint32_t *h_rdma_done = NULL;
    CUdeviceptr d_gpu_done = 0, d_rdma_done = 0;
    if (is_rep && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void **)&h_gpu_done, sizeof(uint32_t),
                   cudaHostAllocMapped | cudaHostAllocWriteCombined));
        *h_gpu_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void **)&d_gpu_done,
                   (void *)h_gpu_done, 0));
        CHECK_CUDA(cudaHostAlloc((void **)&h_rdma_done, sizeof(uint32_t),
                   cudaHostAllocMapped));
        *h_rdma_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void **)&d_rdma_done,
                   (void *)h_rdma_done, 0));
    }

    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    // ==================================================================
    // Warmup
    // ==================================================================
    uint32_t intra_seq = 0, inter_seq = 0, gpu_done_seq = 0;
    uint32_t warmup_rdma_done = 0;

    for (int w = 0; w < warmup; w++) {
        intra_seq++;
        if (num_nodes > 1 && is_rep) {
            p1w[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1w_ops, p1w, 0));
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
            for (int i = 0; i < p1wt_ops; i++)
                p1wt[i].waitValue.value = intra_seq;
            if (p1wt_ops > 0)
                CHECK_CU(cuStreamBatchMemOp(stream, p1wt_ops, p1wt, 0));
            while (*h_gpu_done < gpu_done_seq) {}
            rdma_exec(&rdma);
            warmup_rdma_done++;
            *h_rdma_done = warmup_rdma_done;
            CHECK_CU(cuStreamWaitValue32(stream, d_rdma_done, warmup_rdma_done,
                     CU_STREAM_WAIT_VALUE_GEQ));
            inter_seq++;
            for (int i = 0; i < p3_ops; i++) p3[i].writeValue.value = inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3, 0));
        } else {
            p1[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1, 0));
            if (num_nodes > 1) {
                inter_seq++;
                p3[0].waitValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3, 0));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // Reset sequences
    CHECK_CUDA(cudaMemset(d_arr, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_rel, 0, sizeof(uint32_t)));
    intra_seq = inter_seq = gpu_done_seq = 0;
    if (is_rep && num_nodes > 1) {
        rdma.seq = 0; *rdma.local_flag = 0;
        *h_gpu_done = 0; *h_rdma_done = 0;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "pretest");
    MPI_Barrier(MPI_COMM_WORLD);

    // ==================================================================
    // Main test loop (with topology-awareness check before each barrier)
    // ==================================================================
    cudaEvent_t *ev_start = (cudaEvent_t *)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t *ev_end   = (cudaEvent_t *)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    uint32_t rdma_done_seq = 0;
    int topo_version_prev  = topo_snapshot.version;

    for (int iter = 0; iter < num_iters; iter++) {
        // ---- Topology-aware gate ----
        // Before each barrier, check whether the inter-node path is healthy.
        // If the peer node or its IB port is down, we log a warning and fall
        // back to intra-node-only mode for this iteration so local ranks are
        // not stalled indefinitely.
        int peer_alive  = 1;
        int ib_reachable = 1;
        if (num_nodes > 1 && is_rep) {
            topo_snapshot_rlock(&topo_snapshot);
            int peer_node = 1 - node_id;
            peer_alive   = (peer_node < topo_snapshot.num_nodes) &&
                            topo_snapshot.nodes[peer_node].alive;
            ib_reachable = topo_snapshot_ib_active(&topo_snapshot,
                                                    node_id, IB_DEVICE, IB_PORT);
            // Report topology changes detected since last iteration
            if (topo_snapshot.version != topo_version_prev) {
                topo_version_prev = topo_snapshot.version;
                if (global_rank == 0)
                    printf("[TOPO] iter=%d: snapshot version → %d  "
                           "peer_alive=%d  ib_reachable=%d\n",
                           iter, topo_snapshot.version,
                           peer_alive, ib_reachable);
            }
            topo_snapshot_runlock(&topo_snapshot);
        }

        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            if (peer_alive && ib_reachable) {
                // --- Normal overlapped path ---
                p1w[0].writeValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1w_ops, p1w, 0));
                gpu_done_seq++;
                CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done,
                         gpu_done_seq, 0));
                for (int i = 0; i < p1wt_ops; i++)
                    p1wt[i].waitValue.value = intra_seq;
                if (p1wt_ops > 0)
                    CHECK_CU(cuStreamBatchMemOp(stream, p1wt_ops, p1wt, 0));
                while (*h_gpu_done < gpu_done_seq) {}
                rdma_exec(&rdma);
                rdma_done_seq++;
                *h_rdma_done = rdma_done_seq;
                CHECK_CU(cuStreamWaitValue32(stream, d_rdma_done,
                         rdma_done_seq, CU_STREAM_WAIT_VALUE_GEQ));
                inter_seq++;
                for (int i = 0; i < p3_ops; i++)
                    p3[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3, 0));
            } else {
                // --- Degraded path: peer unreachable, intra-node only ---
                if (global_rank == 0 && iter % 10 == 0)
                    fprintf(stderr,
                            "[TOPO] iter=%d: peer unreachable "
                            "(peer_alive=%d ib=%d), intra-only barrier\n",
                            iter, peer_alive, ib_reachable);
                p1[0].writeValue.value = intra_seq;
                for (int i = 1; i < p1_ops; i++)
                    p1[i].waitValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1, 0));
                // Must still release non-rep ranks: they always wait on inter_seq
                inter_seq++;
                for (int i = 0; i < p3_ops; i++)
                    p3[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3, 0));
            }
        } else if (num_nodes > 1) {
            // Non-representative multi-node
            p1[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1, 0));
            inter_seq++;
            p3[0].waitValue.value = inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3, 0));
        } else {
            // Single-node
            p1[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_ops; i++) p1[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_ops, p1, 0));
        }

        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    // ==================================================================
    // Statistics (same as hierarchical_rdma)
    // ==================================================================
    double sum = 0, mn = 1e9, mx = 0;
    double *lats = (double *)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    double avg = sum / num_iters;
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) {
                double t = lats[i]; lats[i] = lats[j]; lats[j] = t;
            }
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];
    printf("Rank %d (node%d:gpu%d): avg=%.2f us  min=%.2f us  "
           "p50=%.2f us  p99=%.2f us\n",
           global_rank, node_id, dev, avg, mn, p50, p99);
    free(lats);

    // Global stats via shared FS (multi-node) or MPI_Gather (single-node)
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/.rdma_stat_r%d", shared_dir, global_rank);
        FILE *sf = fopen(sp, "w");
        fprintf(sf, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99);
        fclose(sf);
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga = 0, gm = 1e9, gp = 0, gq = 0;
            for (int r = 0; r < world_size; r++) {
                snprintf(sp, sizeof(sp), "%s/.rdma_stat_r%d", shared_dir, r);
                FILE *f = fopen(sp, "r"); double a, m, p, q;
                if (fscanf(f, "%lf %lf %lf %lf", &a, &m, &p, &q) != 4)
                    a = m = p = q = 0.0;
                fclose(f); unlink(sp);
                ga += a; if (m < gm) gm = m; gp += p; gq += q;
            }
            ga /= world_size; gp /= world_size; gq /= world_size;
            printf("========================================\n");
            printf("Topology-Aware Hierarchical Barrier\n");
            printf("World: %d (nodes=%d × gpus=%d)\n",
                   world_size, num_nodes, local_size);
            printf("Global avg: %.2f us\n", ga);
            printf("Global min: %.2f us\n", gm);
            printf("Global p50: %.2f us\n", gp);
            printf("Global p99: %.2f us\n", gq);
            printf("========================================\n");

            // Print final topology state
            printf("\n[TOPO] Final topology snapshot (version %d):\n",
                   topo_snapshot.version);
            topo_snapshot_rlock(&topo_snapshot);
            topo_print_snapshot(&topo_snapshot);
            topo_snapshot_runlock(&topo_snapshot);

            file_cleanup(0, num_nodes, shared_dir, "topo_pub");
            file_cleanup(0, num_nodes, shared_dir, "ready");
            file_cleanup(0, num_nodes, shared_dir, "pretest");
            file_cleanup(0, num_nodes, shared_dir, "stats");
        }
    } else {
        double *all_a = NULL;
        if (global_rank == 0)
            all_a = (double *)malloc(world_size * sizeof(double));
        MPI_Gather(&avg, 1, MPI_DOUBLE, all_a, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (global_rank == 0) {
            double ga = 0;
            for (int i = 0; i < world_size; i++) ga += all_a[i];
            ga /= world_size;
            printf("========================================\n");
            printf("Topology-Aware Hierarchical Barrier (single-node)\n");
            printf("Global avg: %.2f us\n", ga);
            printf("========================================\n");
            free(all_a);
        }
    }

    // ==================================================================
    // Cleanup
    // ==================================================================
    if (monitor) topo_monitor_stop(monitor);
    // Clean up topology heartbeat/node files
    if (local_rank == 0) {
        char p[512];
        snprintf(p, sizeof(p), "%s/.topo_hb_%d",   shared_dir, node_id); unlink(p);
        snprintf(p, sizeof(p), "%s/.topo_node_%d",  shared_dir, node_id); unlink(p);
    }

    for (int i = 0; i < local_size; i++) {
        if (i != local_rank) {
            cudaIpcCloseMemHandle((void *)peer_arr[i]);
            cudaIpcCloseMemHandle((void *)peer_rel[i]);
        }
    }
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end);
    cudaFree(d_arr); cudaFree(d_rel);
    cudaStreamDestroy(cuda_stream);
    if (is_rep && num_nodes > 1) {
        cudaFreeHost((void *)h_gpu_done);
        cudaFreeHost((void *)h_rdma_done);
        rdma_destroy(&rdma);
    }
    pthread_rwlock_destroy(&topo_snapshot.lock);
    MPI_Finalize();
    return 0;
}
