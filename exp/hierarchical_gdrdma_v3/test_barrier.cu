// Hierarchical Barrier v3: topology-aware representative + topology-aware release tree
//
// Phase 1: Intra-node arrival via cuStreamBatchMemOp + CUDA IPC
// Phase 2: Inter-node representative barrier via GPUDirect RDMA
// Phase 3: Intra-node release via a topology-aware binary fan-out tree

#include <errno.h>
#include <infiniband/verbs.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "hardware_topology.h"

#define MAX_GPUS HBARRIER_MAX_GPUS
#define MAX_NODES 64

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s = NULL; cuGetErrorString(e, &s); \
        fprintf(stderr, "R%d CU error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                s ? s : "?"); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_IB(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "R%d IB error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, msg); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

static int g_global_rank = 0;
static int g_file_timeout_ms = 60000;

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000LL + (long long)ts.tv_nsec / 1000000LL;
}

static FILE* checked_fopen(const char* path, const char* mode) {
    FILE* f = fopen(path, mode);
    if (!f) {
        fprintf(stderr, "R%d fopen failed for %s (%s): %s\n",
                g_global_rank, path, mode, strerror(errno));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return f;
}

static void wait_for_file(const char* path) {
    long long start = now_ms();
    while (access(path, F_OK) != 0) {
        if (now_ms() - start > g_file_timeout_ms) {
            fprintf(stderr, "R%d timeout waiting for %s after %d ms\n",
                    g_global_rank, path, g_file_timeout_ms);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        usleep(1000);
    }
}

static void file_barrier(int node_id, int num_nodes, const char* dir, const char* tag) {
    char path[512];
    snprintf(path, sizeof(path), "%s/.gdrv3_%s_node%d", dir, tag, node_id);
    FILE* f = checked_fopen(path, "w");
    if (fprintf(f, "1\n") < 0) {
        fprintf(stderr, "R%d failed writing barrier marker %s\n", g_global_rank, path);
        fclose(f);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fclose(f);

    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.gdrv3_%s_node%d", dir, tag, n);
        wait_for_file(path);
    }
    usleep(10000);
}

static void file_barrier_cleanup(int node_id, int num_nodes, const char* dir, const char* tag) {
    if (node_id != 0) return;

    char path[512];
    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.gdrv3_%s_node%d", dir, tag, n);
        unlink(path);
    }
}

static void write_int_file(const char* path, int value) {
    FILE* f = checked_fopen(path, "w");
    if (fprintf(f, "%d\n", value) < 0) {
        fprintf(stderr, "R%d failed writing %s\n", g_global_rank, path);
        fclose(f);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fclose(f);
}

static int read_int_file(const char* path) {
    FILE* f = checked_fopen(path, "r");
    int value = -1;
    if (fscanf(f, "%d", &value) != 1) {
        fprintf(stderr, "R%d failed parsing integer from %s\n", g_global_rank, path);
        fclose(f);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fclose(f);
    return value;
}

static void cleanup_stale_files(int num_nodes, int world_size, const char* shared_dir) {
    char path[512];
    const char* tags[] = {"cleanup", "rep_map", "qpxchg", "rts", "ready", "warmup", "pre", "stats", NULL};

    for (int t = 0; tags[t] != NULL; t++) {
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.gdrv3_%s_node%d", shared_dir, tags[t], n);
            unlink(path);
        }
    }

    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.gdrv3_rep_node%d", shared_dir, n);
        unlink(path);
        snprintf(path, sizeof(path), "%s/.gdrv3_qpdata_node%d", shared_dir, n);
        unlink(path);
    }

    for (int r = 0; r < world_size; r++) {
        snprintf(path, sizeof(path), "%s/.gdrv3_stat_rank%d", shared_dir, r);
        unlink(path);
    }
}

static void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    usleep(0);
#endif
}

static int compare_double(const void* a, const void* b) {
    double av = *(const double*)a;
    double bv = *(const double*)b;
    if (av < bv) return -1;
    if (av > bv) return 1;
    return 0;
}

struct QPInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t addr;
    union ibv_gid gid;
};

struct GDRBarrier {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr;

    uint32_t* d_flag;
    CUdeviceptr d_flag_cu;
    uint32_t seq;
    uint32_t* h_send_val;
    uint32_t peer_rkey;
    uint64_t peer_addr;
};

static int pick_ib_device(const char* ib_device_name,
                          struct ibv_device*** out_list,
                          struct ibv_device** out_dev) {
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list) return -1;

    struct ibv_device* picked = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(ibv_get_device_name(dev_list[i]), ib_device_name) == 0) {
            picked = dev_list[i];
            break;
        }
    }

    if (!picked) {
        ibv_free_device_list(dev_list);
        return -1;
    }

    *out_list = dev_list;
    *out_dev = picked;
    return 0;
}

static void gdr_qp_to_init(struct ibv_qp* qp, int ib_port) {
    struct ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = ib_port;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
    CHECK_IB(ibv_modify_qp(qp, &attr,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
             "ibv_modify_qp INIT failed");
}

static void gdr_qp_to_rtr(struct ibv_qp* qp, const QPInfo* peer_info, int ib_port, int gid_index) {
    struct ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = peer_info->qpn;
    attr.rq_psn = peer_info->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.dlid = 0;
    attr.ah_attr.sl = 0;
    attr.ah_attr.port_num = ib_port;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.grh.dgid = peer_info->gid;
    attr.ah_attr.grh.sgid_index = gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    CHECK_IB(ibv_modify_qp(qp, &attr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
             "ibv_modify_qp RTR failed");
}

static void gdr_qp_to_rts(struct ibv_qp* qp, uint32_t local_psn) {
    struct ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local_psn;
    attr.max_rd_atomic = 1;
    CHECK_IB(ibv_modify_qp(qp, &attr,
                           IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                               IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
             "ibv_modify_qp RTS failed");
}

static int gdr_init(GDRBarrier* b,
                    int node_id,
                    int num_nodes,
                    const char* shared_dir,
                    const char* ib_device_name,
                    int ib_port,
                    int ib_gid_index) {
    if (num_nodes != 2) {
        fprintf(stderr, "R%d GPUDirect RDMA v3 currently supports exactly 2 nodes, got %d\n",
                g_global_rank, num_nodes);
        return -1;
    }

    struct ibv_device** dev_list = NULL;
    struct ibv_device* ib_dev = NULL;
    if (pick_ib_device(ib_device_name, &dev_list, &ib_dev) != 0) {
        fprintf(stderr, "R%d unable to find IB device %s\n", g_global_rank, ib_device_name);
        return -1;
    }

    b->ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);
    if (!b->ctx) {
        fprintf(stderr, "R%d ibv_open_device failed for %s\n", g_global_rank, ib_device_name);
        return -1;
    }

    b->pd = ibv_alloc_pd(b->ctx);
    CHECK_IB(b->pd != NULL, "ibv_alloc_pd failed");
    b->cq = ibv_create_cq(b->ctx, 16, NULL, NULL, 0);
    CHECK_IB(b->cq != NULL, "ibv_create_cq failed");

    CHECK_CUDA(cudaMalloc(&b->d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(b->d_flag, 0, sizeof(uint32_t)));
    b->d_flag_cu = (CUdeviceptr)b->d_flag;
    b->seq = 0;

    b->mr = ibv_reg_mr(b->pd, b->d_flag, sizeof(uint32_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    CHECK_IB(b->mr != NULL, "ibv_reg_mr for GPU memory failed");

    b->h_send_val = (uint32_t*)malloc(sizeof(uint32_t));
    CHECK_IB(b->h_send_val != NULL, "malloc for inline send buffer failed");
    *b->h_send_val = 0;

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
    CHECK_IB(b->qp != NULL, "ibv_create_qp failed");

    union ibv_gid local_gid;
    CHECK_IB(ibv_query_gid(b->ctx, ib_port, ib_gid_index, &local_gid) == 0, "ibv_query_gid failed");

    QPInfo my_info = {};
    my_info.qpn = b->qp->qp_num;
    my_info.psn = (uint32_t)((0x123456 + node_id * 97 + g_global_rank * 13) & 0xFFFFFF);
    my_info.rkey = b->mr->rkey;
    my_info.addr = (uint64_t)b->d_flag;
    my_info.gid = local_gid;

    char path[512];
    snprintf(path, sizeof(path), "%s/.gdrv3_qpdata_node%d", shared_dir, node_id);
    FILE* f = checked_fopen(path, "wb");
    size_t wrote = fwrite(&my_info, sizeof(my_info), 1, f);
    fflush(f);
    fsync(fileno(f));
    fclose(f);
    if (wrote != 1) {
        fprintf(stderr, "R%d failed writing QP info to %s\n", g_global_rank, path);
        return -1;
    }

    file_barrier(node_id, num_nodes, shared_dir, "qpxchg");

    int peer_node_id = 1 - node_id;
    QPInfo peer_info = {};
    snprintf(path, sizeof(path), "%s/.gdrv3_qpdata_node%d", shared_dir, peer_node_id);
    wait_for_file(path);
    f = checked_fopen(path, "rb");
    size_t read_ok = fread(&peer_info, sizeof(peer_info), 1, f);
    fclose(f);
    if (read_ok != 1) {
        fprintf(stderr, "R%d failed reading peer QP info from %s\n", g_global_rank, path);
        return -1;
    }

    b->peer_rkey = peer_info.rkey;
    b->peer_addr = peer_info.addr;

    gdr_qp_to_init(b->qp, ib_port);
    gdr_qp_to_rtr(b->qp, &peer_info, ib_port, ib_gid_index);
    gdr_qp_to_rts(b->qp, my_info.psn);

    file_barrier(node_id, num_nodes, shared_dir, "rts");

    if (node_id == 0) {
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.gdrv3_qpdata_node%d", shared_dir, n);
            unlink(path);
        }
        file_barrier_cleanup(0, num_nodes, shared_dir, "qpxchg");
        file_barrier_cleanup(0, num_nodes, shared_dir, "rts");
    }

    return 0;
}

static void gdr_barrier_exec(GDRBarrier* b) {
    b->seq++;
    *b->h_send_val = b->seq;

    struct ibv_sge sge = {};
    sge.addr = (uint64_t)b->h_send_val;
    sge.length = sizeof(uint32_t);
    sge.lkey = 0;

    struct ibv_send_wr wr = {};
    wr.wr_id = b->seq;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = b->peer_addr;
    wr.wr.rdma.rkey = b->peer_rkey;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    struct ibv_send_wr* bad_wr = NULL;
    CHECK_IB(ibv_post_send(b->qp, &wr, &bad_wr) == 0, "ibv_post_send failed");

    struct ibv_wc wc = {};
    for (;;) {
        int n = ibv_poll_cq(b->cq, 1, &wc);
        CHECK_IB(n >= 0, "ibv_poll_cq failed");
        if (n == 0) continue;
        CHECK_IB(wc.status == IBV_WC_SUCCESS, "work completion error");
        break;
    }
}

static void gdr_destroy(GDRBarrier* b) {
    if (b->qp) ibv_destroy_qp(b->qp);
    if (b->mr) ibv_dereg_mr(b->mr);
    if (b->cq) ibv_destroy_cq(b->cq);
    if (b->pd) ibv_dealloc_pd(b->pd);
    if (b->ctx) ibv_close_device(b->ctx);
    if (b->d_flag) cudaFree(b->d_flag);
    free(b->h_send_val);
}

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);

    int local_rank = 0;
    int local_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    if (argc > 1) num_iters = atoi(argv[1]);

    char* env_node_id = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared = getenv("SHARED_DIR");
    char* env_timeout = getenv("GDR_FILE_TIMEOUT_MS");
    if (!env_timeout) env_timeout = getenv("HBARRIER_FILE_TIMEOUT_MS");
    char* env_rep_override = getenv("GDR_REP_LOCAL_RANK");
    if (!env_rep_override) env_rep_override = getenv("HBARRIER_REP_LOCAL_RANK");
    const char* env_ib_device = getenv("GDR_IB_DEVICE");
    const char* env_ib_port = getenv("GDR_IB_PORT");
    const char* env_ib_gid_index = getenv("GDR_IB_GID_INDEX");

    int node_id = env_node_id ? atoi(env_node_id) : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";
    const char* ib_device_name = env_ib_device ? env_ib_device : "mlx5_0";
    int ib_port = env_ib_port ? atoi(env_ib_port) : 1;
    int ib_gid_index = env_ib_gid_index ? atoi(env_ib_gid_index) : 3;
    if (env_timeout) g_file_timeout_ms = atoi(env_timeout);

    int world_size = num_nodes * local_size;
    int global_rank = node_id * local_size + local_rank;
    g_global_rank = global_rank;

    if (local_size > MAX_GPUS || num_nodes > MAX_NODES) {
        fprintf(stderr, "R%d unsupported size: local_size=%d num_nodes=%d\n",
                g_global_rank, local_size, num_nodes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (num_nodes > 2) {
        fprintf(stderr, "R%d hierarchical_gdrdma_v3 currently supports up to 2 nodes, got %d\n",
                g_global_rank, num_nodes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "R%d no CUDA devices found\n", g_global_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (global_rank == 0) {
        printf("Hierarchical Barrier v3 (Zero-CTA + GPUDirect RDMA)\n");
        printf("World: %d (nodes=%d x local=%d), Iterations: %d\n",
               world_size, num_nodes, local_size, num_iters);
        printf("RDMA device: %s port=%d gid_index=%d\n", ib_device_name, ib_port, ib_gid_index);
        cleanup_stale_files(num_nodes, world_size, shared_dir);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "cleanup");
    MPI_Barrier(MPI_COMM_WORLD);

    DeviceTopologyInfo local_info = {};
    if (hb_discover_local_device_topology(&local_info, local_rank, local_size, dev) != 0) {
        fprintf(stderr, "R%d failed to discover local topology\n", g_global_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    DeviceTopologyInfo all_local_infos[MAX_GPUS];
    MPI_Allgather(&local_info, (int)sizeof(DeviceTopologyInfo), MPI_BYTE,
                  all_local_infos, (int)sizeof(DeviceTopologyInfo), MPI_BYTE, MPI_COMM_WORLD);

    int representative_override = env_rep_override ? atoi(env_rep_override) : -1;
    int representative_local_rank =
        hb_select_representative_rank(all_local_infos, local_size, representative_override);
    int is_representative = (local_rank == representative_local_rank);

    ReleaseTreeNode release_tree[MAX_GPUS];
    hb_build_release_tree(all_local_infos, local_size, representative_local_rank, release_tree);
    const ReleaseTreeNode* my_release_node = &release_tree[local_rank];

    if (local_rank == 0) {
        hb_print_topology_summary(all_local_infos, release_tree, local_size,
                                  representative_local_rank, ib_device_name, node_id);
    }

    int representative_local_ranks[MAX_NODES];
    memset(representative_local_ranks, 0, sizeof(representative_local_ranks));
    representative_local_ranks[node_id] = representative_local_rank;

    if (num_nodes > 1) {
        if (local_rank == 0) {
            char rep_path[512];
            snprintf(rep_path, sizeof(rep_path), "%s/.gdrv3_rep_node%d", shared_dir, node_id);
            write_int_file(rep_path, representative_local_rank);
            file_barrier(node_id, num_nodes, shared_dir, "rep_map");
            for (int n = 0; n < num_nodes; n++) {
                snprintf(rep_path, sizeof(rep_path), "%s/.gdrv3_rep_node%d", shared_dir, n);
                representative_local_ranks[n] = read_int_file(rep_path);
            }
        }
        MPI_Bcast(representative_local_ranks, MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
    }

    int* d_arrival_flag = NULL;
    int* d_release_flag = NULL;
    CHECK_CUDA(cudaMalloc(&d_arrival_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_release_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));

    cudaIpcMemHandle_t my_arr_handle;
    cudaIpcMemHandle_t my_rel_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_arr_handle, d_arrival_flag));
    CHECK_CUDA(cudaIpcGetMemHandle(&my_rel_handle, d_release_flag));

    cudaIpcMemHandle_t all_arr_handles[MAX_GPUS];
    cudaIpcMemHandle_t all_rel_handles[MAX_GPUS];
    MPI_Allgather(&my_arr_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_arr_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgather(&my_rel_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_rel_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    CUdeviceptr peer_arr[MAX_GPUS];
    CUdeviceptr peer_rel[MAX_GPUS];
    for (int i = 0; i < local_size; i++) {
        if (i == local_rank) {
            peer_arr[i] = (CUdeviceptr)d_arrival_flag;
            peer_rel[i] = (CUdeviceptr)d_release_flag;
        } else {
            void* ptr_a = NULL;
            void* ptr_r = NULL;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_a, all_arr_handles[i], cudaIpcMemLazyEnablePeerAccess));
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_r, all_rel_handles[i], cudaIpcMemLazyEnablePeerAccess));
            peer_arr[i] = (CUdeviceptr)ptr_a;
            peer_rel[i] = (CUdeviceptr)ptr_r;
        }
    }

    CUstreamBatchMemOpParams p1_write[1];
    int p1_write_n = 0;
    CUstreamBatchMemOpParams p1_wait[MAX_GPUS];
    int p1_wait_n = 0;
    CUstreamBatchMemOpParams p1_all[MAX_GPUS + 1];
    int p1_all_n = 0;

    if (is_representative && num_nodes > 1) {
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

    CUstreamBatchMemOpParams p3_wait[1];
    int p3_wait_n = 0;
    if (my_release_node->parent_local_rank >= 0) {
        p3_wait[0].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p3_wait[0].waitValue.address = (CUdeviceptr)d_release_flag;
        p3_wait[0].waitValue.value = 0;
        p3_wait[0].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p3_wait_n = 1;
    }

    CUstreamBatchMemOpParams p3_write[2];
    int p3_write_n = 0;
    for (int c = 0; c < my_release_node->num_children; c++) {
        int child_rank = my_release_node->children[c];
        p3_write[p3_write_n].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p3_write[p3_write_n].writeValue.address = peer_rel[child_rank];
        p3_write[p3_write_n].writeValue.value = 0;
        p3_write[p3_write_n].writeValue.flags = 0;
        p3_write_n++;
    }

    GDRBarrier rdma = {};
    MPI_Barrier(MPI_COMM_WORLD);
    if (is_representative && num_nodes > 1) {
        if (gdr_init(&rdma, node_id, num_nodes, shared_dir, ib_device_name, ib_port, ib_gid_index) != 0) {
            fprintf(stderr, "R%d GDR init failed on node %d\n", g_global_rank, node_id);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (global_rank == 0) {
            printf("GPUDirect RDMA initialized on representative ranks only\n");
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "ready");
    MPI_Barrier(MPI_COMM_WORLD);

    volatile uint32_t* h_gpu_done = NULL;
    CUdeviceptr d_gpu_done = 0;
    if (is_representative && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void**)&h_gpu_done, sizeof(uint32_t),
                                 cudaHostAllocMapped | cudaHostAllocWriteCombined));
        *h_gpu_done = 0;
        void* gpu_done_ptr = NULL;
        CHECK_CUDA(cudaHostGetDevicePointer(&gpu_done_ptr, (void*)h_gpu_done, 0));
        d_gpu_done = (CUdeviceptr)gpu_done_ptr;
    }

    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&cuda_stream, cudaStreamNonBlocking));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    if (!ev_start || !ev_end) {
        fprintf(stderr, "R%d failed allocating event arrays\n", g_global_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    uint32_t intra_seq = 0;
    uint32_t inter_seq = 0;
    uint32_t gpu_done_seq = 0;

    for (int w = 0; w < warmup; w++) {
        intra_seq++;
        p1_all[0].writeValue.value = intra_seq;
        for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
        CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

        if (num_nodes > 1 && is_representative) {
            gdr_barrier_exec(&rdma);
            CHECK_CU(cuStreamWaitValue32(stream, rdma.d_flag_cu, rdma.seq, CU_STREAM_WAIT_VALUE_GEQ));
            CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        }

        if (num_nodes > 1) {
            inter_seq++;
            if (p3_wait_n > 0) {
                p3_wait[0].waitValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_wait_n, p3_wait, 0));
            }
            if (p3_write_n > 0) {
                for (int i = 0; i < p3_write_n; i++) p3_write[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_write_n, p3_write, 0));
            }
            CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        }

        MPI_Barrier(MPI_COMM_WORLD);
        if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "warmup");
        MPI_Barrier(MPI_COMM_WORLD);
    }

    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    intra_seq = 0;
    inter_seq = 0;
    gpu_done_seq = 0;
    if (is_representative && num_nodes > 1) {
        rdma.seq = 0;
        CHECK_CUDA(cudaMemset(rdma.d_flag, 0, sizeof(uint32_t)));
        *h_gpu_done = 0;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "pre");
    MPI_Barrier(MPI_COMM_WORLD);

    double* latencies = (double*)malloc(num_iters * sizeof(double));
    if (!latencies) {
        fprintf(stderr, "R%d failed allocating latency array\n", g_global_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        intra_seq++;

        if (num_nodes > 1 && is_representative) {
            p1_write[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_n, p1_write, 0));

            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));

            for (int i = 0; i < p1_wait_n; i++) p1_wait[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_n, p1_wait, 0));

            while (*h_gpu_done < gpu_done_seq) cpu_relax();
            gdr_barrier_exec(&rdma);

            CHECK_CU(cuStreamWaitValue32(stream, rdma.d_flag_cu, rdma.seq, CU_STREAM_WAIT_VALUE_GEQ));

            inter_seq++;
            if (p3_write_n > 0) {
                for (int i = 0; i < p3_write_n; i++) p3_write[i].writeValue.value = inter_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_write_n, p3_write, 0));
            }
        } else if (num_nodes > 1) {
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

    double sum = 0.0;
    double mn = 1e9;
    for (int i = 0; i < num_iters; i++) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        latencies[i] = us;
        sum += us;
        if (us < mn) mn = us;
    }

    qsort(latencies, (size_t)num_iters, sizeof(double), compare_double);
    double avg = sum / num_iters;
    double p50 = latencies[num_iters / 2];
    int p99_index = (int)(0.99 * (double)(num_iters - 1));
    if (p99_index < 0) p99_index = 0;
    if (p99_index >= num_iters) p99_index = num_iters - 1;
    double p99 = latencies[p99_index];

    printf("Rank %d (node%d:gpu%d%s): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           global_rank, node_id, dev, is_representative ? ",rep" : "",
           avg, mn, p50, p99);

    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char stat_path[512];
        snprintf(stat_path, sizeof(stat_path), "%s/.gdrv3_stat_rank%d", shared_dir, global_rank);
        FILE* f = checked_fopen(stat_path, "w");
        if (fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99) < 0) {
            fprintf(stderr, "R%d failed writing stats to %s\n", g_global_rank, stat_path);
            fclose(f);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fclose(f);

        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);

        if (global_rank == 0) {
            double gavg = 0.0;
            double gmin = 1e9;
            double gp50 = 0.0;
            double gp99 = 0.0;
            for (int r = 0; r < world_size; r++) {
                snprintf(stat_path, sizeof(stat_path), "%s/.gdrv3_stat_rank%d", shared_dir, r);
                FILE* sf = checked_fopen(stat_path, "r");
                double a = 0.0, m = 0.0, p = 0.0, q = 0.0;
                if (fscanf(sf, "%lf %lf %lf %lf", &a, &m, &p, &q) != 4) {
                    fprintf(stderr, "R%d failed parsing stats file %s\n", g_global_rank, stat_path);
                    fclose(sf);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                fclose(sf);
                unlink(stat_path);
                gavg += a;
                if (m < gmin) gmin = m;
                gp50 += p;
                gp99 += q;
            }
            gavg /= world_size;
            gp50 /= world_size;
            gp99 /= world_size;

            printf("========================================\n");
            printf("Hierarchical Barrier v3 (Zero-CTA + GPUDirect RDMA)\n");
            printf("World: %d (nodes=%d x local=%d)\n", world_size, num_nodes, local_size);
            printf("Representative map:");
            for (int n = 0; n < num_nodes; n++) {
                printf(" node%d->local%d", n, representative_local_ranks[n]);
            }
            printf("\n");
            printf("Phase 1: topology-aware Zero-CTA intra-node arrival\n");
            printf("Phase 2: GPUDirect RDMA between representative GPUs\n");
            printf("Phase 3: topology-aware binary release tree\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", gavg);
            printf("Global min:   %.2f us\n", gmin);
            printf("Global p50:   %.2f us\n", gp50);
            printf("Global p99:   %.2f us\n", gp99);
            printf("========================================\n");

            file_barrier_cleanup(0, num_nodes, shared_dir, "cleanup");
            file_barrier_cleanup(0, num_nodes, shared_dir, "rep_map");
            file_barrier_cleanup(0, num_nodes, shared_dir, "ready");
            file_barrier_cleanup(0, num_nodes, shared_dir, "warmup");
            file_barrier_cleanup(0, num_nodes, shared_dir, "pre");
            file_barrier_cleanup(0, num_nodes, shared_dir, "stats");
            for (int n = 0; n < num_nodes; n++) {
                char rep_path[512];
                snprintf(rep_path, sizeof(rep_path), "%s/.gdrv3_rep_node%d", shared_dir, n);
                unlink(rep_path);
            }
        }
    } else {
        double* all_avg = NULL;
        double* all_min = NULL;
        double* all_p50 = NULL;
        double* all_p99 = NULL;
        if (global_rank == 0) {
            all_avg = (double*)malloc(world_size * sizeof(double));
            all_min = (double*)malloc(world_size * sizeof(double));
            all_p50 = (double*)malloc(world_size * sizeof(double));
            all_p99 = (double*)malloc(world_size * sizeof(double));
        }

        MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&mn, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p99, 1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (global_rank == 0) {
            double gavg = 0.0;
            double gmin = 1e9;
            double gp50 = 0.0;
            double gp99 = 0.0;
            for (int i = 0; i < world_size; i++) {
                gavg += all_avg[i];
                if (all_min[i] < gmin) gmin = all_min[i];
                gp50 += all_p50[i];
                gp99 += all_p99[i];
            }
            gavg /= world_size;
            gp50 /= world_size;
            gp99 /= world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier v3 (single node)\n");
            printf("Representative local rank: %d\n", representative_local_rank);
            printf("Single-node avg: %.2f us\n", gavg);
            printf("Single-node min: %.2f us\n", gmin);
            printf("Single-node p50: %.2f us\n", gp50);
            printf("Single-node p99: %.2f us\n", gp99);
            printf("========================================\n");
            free(all_avg);
            free(all_min);
            free(all_p50);
            free(all_p99);
        }
    }

    free(latencies);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start);
    free(ev_end);

    for (int i = 0; i < local_size; i++) {
        if (i != local_rank) {
            cudaIpcCloseMemHandle((void*)peer_arr[i]);
            cudaIpcCloseMemHandle((void*)peer_rel[i]);
        }
    }

    cudaFree(d_arrival_flag);
    cudaFree(d_release_flag);
    if (h_gpu_done) cudaFreeHost((void*)h_gpu_done);
    cudaStreamDestroy(cuda_stream);
    if (is_representative && num_nodes > 1) gdr_destroy(&rdma);
    MPI_Finalize();
    return 0;
}
