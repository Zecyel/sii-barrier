// Hierarchical Barrier: Zero-CTA intra-node + NCCL inter-node
//
// 3 phases:
//   Phase 1: Intra-node arrival barrier via cuStreamBatchMemOp + CUDA IPC
//   Phase 2: Inter-node representative barrier via NCCL
//   Phase 3: Intra-node release via cuStreamBatchMemOp + CUDA IPC
//
// This version fixes the multi-node release path so non-representative GPUs
// actually wait for the representative, and adds hardware-aware
// representative selection based on local GPU topology.

#include <errno.h>
#include <math.h>
#include <mpi.h>
#include <nccl.h>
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

#define MAX_GPUS 16
#define MAX_NODES 64

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s = NULL; cuGetErrorString(e, &s); \
        fprintf(stderr, "R%d CU error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, s ? s : "?"); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_NCCL(call) do { \
    ncclResult_t e = (call); if (e != ncclSuccess) { \
        fprintf(stderr, "R%d NCCL error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                ncclGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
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

static void file_barrier(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    char path[512];
    snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, node_id);
    FILE* f = checked_fopen(path, "w");
    if (fprintf(f, "1\n") < 0) {
        fprintf(stderr, "R%d failed writing barrier marker %s\n", g_global_rank, path);
        fclose(f);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fclose(f);

    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, n);
        wait_for_file(path);
    }
    usleep(10000);
}

static void file_barrier_cleanup(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    if (node_id != 0) return;
    char path[512];
    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, n);
        unlink(path);
    }
}

struct HierarchicalBarrier {
    int global_rank;
    int world_size;
    int local_rank;
    int local_size;
    int node_id;
    int num_nodes;
    int representative_local_rank;
    int representative_global_ranks[MAX_NODES];
    int is_representative;
    enum InterNodeAlgo inter_node_algo;

    uint32_t intra_seq;
    uint32_t inter_seq;

    CUdeviceptr my_flag;
    CUdeviceptr my_release_flag;
    CUdeviceptr peer_flags[MAX_GPUS];
    CUdeviceptr peer_release_flags[MAX_GPUS];

    CUstreamBatchMemOpParams phase1_params[MAX_GPUS + 1];
    int phase1_ops;
    CUstreamBatchMemOpParams phase3_params[MAX_GPUS + 1];
    int phase3_ops;

    ncclComm_t nccl_comm;
    cudaStream_t nccl_stream;
    void* nccl_send_buf;
    void* nccl_recv_buf;
    cudaEvent_t phase1_done_event;
    cudaEvent_t phase2_done_event;
};

static void inter_node_barrier_nccl(HierarchicalBarrier* b) {
    if (b->inter_node_algo == INTER_NODE_ALGO_SKIP) return;

    if (b->inter_node_algo == INTER_NODE_ALGO_CENTRALIZED) {
        int root_rank = b->representative_global_ranks[0];

        ncclGroupStart();
        if (b->node_id == 0) {
            for (int n = 1; n < b->num_nodes; n++) {
                ncclRecv(b->nccl_recv_buf, 1, ncclInt8,
                         b->representative_global_ranks[n], b->nccl_comm, b->nccl_stream);
            }
        } else {
            ncclSend(b->nccl_send_buf, 1, ncclInt8, root_rank, b->nccl_comm, b->nccl_stream);
        }
        ncclGroupEnd();

        ncclGroupStart();
        if (b->node_id == 0) {
            for (int n = 1; n < b->num_nodes; n++) {
                ncclSend(b->nccl_send_buf, 1, ncclInt8,
                         b->representative_global_ranks[n], b->nccl_comm, b->nccl_stream);
            }
        } else {
            ncclRecv(b->nccl_recv_buf, 1, ncclInt8, root_rank, b->nccl_comm, b->nccl_stream);
        }
        ncclGroupEnd();
        return;
    }

    int rounds = (int)ceil(log2((double)b->num_nodes));
    for (int r = 0; r < rounds; r++) {
        int dist = 1 << r;
        int dest_node = (b->node_id + dist) % b->num_nodes;
        int src_node = (b->node_id - dist + b->num_nodes) % b->num_nodes;
        int dest_rank = b->representative_global_ranks[dest_node];
        int src_rank = b->representative_global_ranks[src_node];

        ncclGroupStart();
        ncclSend(b->nccl_send_buf, 1, ncclInt8, dest_rank, b->nccl_comm, b->nccl_stream);
        ncclRecv(b->nccl_recv_buf, 1, ncclInt8, src_rank, b->nccl_comm, b->nccl_stream);
        ncclGroupEnd();
    }
}

static void hier_barrier_exec(HierarchicalBarrier* b, CUstream stream) {
    b->intra_seq++;
    b->phase1_params[0].writeValue.value = b->intra_seq;
    for (int i = 1; i < b->phase1_ops; i++) {
        b->phase1_params[i].waitValue.value = b->intra_seq;
    }
    CHECK_CU(cuStreamBatchMemOp(stream, b->phase1_ops, b->phase1_params, 0));

    if (b->num_nodes <= 1) return;

    b->inter_seq++;

    if (b->is_representative) {
        CHECK_CUDA(cudaEventRecord(b->phase1_done_event, (cudaStream_t)stream));
        CHECK_CUDA(cudaStreamWaitEvent(b->nccl_stream, b->phase1_done_event, 0));
        inter_node_barrier_nccl(b);
        CHECK_CUDA(cudaEventRecord(b->phase2_done_event, b->nccl_stream));
        CHECK_CUDA(cudaStreamWaitEvent((cudaStream_t)stream, b->phase2_done_event, 0));

        for (int i = 0; i < b->phase3_ops; i++) {
            b->phase3_params[i].writeValue.value = b->inter_seq;
        }
        CHECK_CU(cuStreamBatchMemOp(stream, b->phase3_ops, b->phase3_params, 0));
    } else {
        b->phase3_params[0].waitValue.value = b->inter_seq;
        CHECK_CU(cuStreamBatchMemOp(stream, b->phase3_ops, b->phase3_params, 0));
    }
}

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);

    int local_rank = 0, local_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    if (argc > 1) num_iters = atoi(argv[1]);

    char* env_node_id = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared = getenv("SHARED_DIR");
    char* env_timeout = getenv("HBARRIER_FILE_TIMEOUT_MS");
    char* env_rep_override = getenv("HBARRIER_REP_LOCAL_RANK");
    const char* env_ib_hca = getenv("NCCL_IB_HCA");

    int node_id = env_node_id ? atoi(env_node_id) : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";
    if (env_timeout) g_file_timeout_ms = atoi(env_timeout);

    int world_size = num_nodes * local_size;
    int global_rank = node_id * local_size + local_rank;
    g_global_rank = global_rank;

    if (local_size > MAX_GPUS || num_nodes > MAX_NODES) {
        fprintf(stderr, "R%d unsupported size: local_size=%d num_nodes=%d\n",
                g_global_rank, local_size, num_nodes);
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
        printf("Hierarchical Barrier: Zero-CTA intra-node + NCCL inter-node\n");
        printf("World: %d (nodes=%d x local=%d), Iterations: %d\n",
               world_size, num_nodes, local_size, num_iters);
    }

    DeviceTopologyInfo local_info = {};
    if (hb_discover_local_device_topology(&local_info, local_rank, local_size, dev) != 0) {
        fprintf(stderr, "R%d failed to discover local device topology\n", g_global_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    DeviceTopologyInfo all_local_infos[MAX_GPUS];
    MPI_Allgather(&local_info, (int)sizeof(DeviceTopologyInfo), MPI_BYTE,
                  all_local_infos, (int)sizeof(DeviceTopologyInfo), MPI_BYTE, MPI_COMM_WORLD);

    int representative_override = env_rep_override ? atoi(env_rep_override) : -1;
    int representative_local_rank = hb_select_representative_rank(
        all_local_infos, local_size, representative_override);
    enum InterNodeAlgo inter_node_algo = hb_select_inter_node_algo(num_nodes);

    if (local_rank == 0) {
        hb_print_topology_summary(all_local_infos, local_size, representative_local_rank,
                                  inter_node_algo, env_ib_hca, node_id);
    }

    int representative_local_ranks[MAX_NODES];
    memset(representative_local_ranks, 0, sizeof(representative_local_ranks));
    representative_local_ranks[node_id] = representative_local_rank;

    if (num_nodes > 1) {
        if (local_rank == 0) {
            char rep_path[512];
            snprintf(rep_path, sizeof(rep_path), "%s/.hrep_node%d", shared_dir, node_id);
            write_int_file(rep_path, representative_local_rank);
            file_barrier(node_id, num_nodes, shared_dir, "rep_map");
            for (int n = 0; n < num_nodes; n++) {
                snprintf(rep_path, sizeof(rep_path), "%s/.hrep_node%d", shared_dir, n);
                representative_local_ranks[n] = read_int_file(rep_path);
            }
        }
        MPI_Bcast(representative_local_ranks, MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
    }

    ncclComm_t nccl_comm;
    ncclUniqueId nccl_id;
    if (num_nodes > 1) {
        char id_path[512];
        snprintf(id_path, sizeof(id_path), "%s/.hier_nccl_id", shared_dir);
        if (global_rank == 0) {
            CHECK_NCCL(ncclGetUniqueId(&nccl_id));
            FILE* f = checked_fopen(id_path, "wb");
            size_t wrote = fwrite(&nccl_id, sizeof(nccl_id), 1, f);
            fclose(f);
            if (wrote != 1) {
                fprintf(stderr, "R%d failed writing NCCL unique id to %s\n", g_global_rank, id_path);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "nccl");
        MPI_Barrier(MPI_COMM_WORLD);
        if (global_rank != 0) {
            wait_for_file(id_path);
            FILE* f = checked_fopen(id_path, "rb");
            size_t read_ok = fread(&nccl_id, sizeof(nccl_id), 1, f);
            fclose(f);
            if (read_ok != 1) {
                fprintf(stderr, "R%d failed reading NCCL unique id from %s\n", g_global_rank, id_path);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    } else {
        if (local_rank == 0) CHECK_NCCL(ncclGetUniqueId(&nccl_id));
        MPI_Bcast(&nccl_id, (int)sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    }
    CHECK_NCCL(ncclCommInitRank(&nccl_comm, world_size, nccl_id, global_rank));

    int* d_arrival_flag = NULL;
    int* d_release_flag = NULL;
    CHECK_CUDA(cudaMalloc(&d_arrival_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_release_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));

    cudaIpcMemHandle_t my_arr_handle, my_rel_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_arr_handle, d_arrival_flag));
    CHECK_CUDA(cudaIpcGetMemHandle(&my_rel_handle, d_release_flag));

    cudaIpcMemHandle_t all_arr_handles[MAX_GPUS], all_rel_handles[MAX_GPUS];
    MPI_Allgather(&my_arr_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_arr_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgather(&my_rel_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_rel_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    HierarchicalBarrier barrier = {};
    barrier.global_rank = global_rank;
    barrier.world_size = world_size;
    barrier.local_rank = local_rank;
    barrier.local_size = local_size;
    barrier.node_id = node_id;
    barrier.num_nodes = num_nodes;
    barrier.representative_local_rank = representative_local_rank;
    barrier.is_representative = (local_rank == representative_local_rank);
    barrier.inter_node_algo = inter_node_algo;
    barrier.my_flag = (CUdeviceptr)d_arrival_flag;
    barrier.my_release_flag = (CUdeviceptr)d_release_flag;
    barrier.nccl_comm = nccl_comm;

    for (int n = 0; n < num_nodes; n++) {
        barrier.representative_global_ranks[n] = n * local_size + representative_local_ranks[n];
    }

    CHECK_CUDA(cudaStreamCreate(&barrier.nccl_stream));
    CHECK_CUDA(cudaMalloc(&barrier.nccl_send_buf, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&barrier.nccl_recv_buf, sizeof(int)));
    CHECK_CUDA(cudaEventCreateWithFlags(&barrier.phase1_done_event, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&barrier.phase2_done_event, cudaEventDisableTiming));

    for (int i = 0; i < local_size; i++) {
        if (i == local_rank) {
            barrier.peer_flags[i] = barrier.my_flag;
            barrier.peer_release_flags[i] = barrier.my_release_flag;
        } else {
            void* ptr_a = NULL;
            void* ptr_r = NULL;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_a, all_arr_handles[i], cudaIpcMemLazyEnablePeerAccess));
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_r, all_rel_handles[i], cudaIpcMemLazyEnablePeerAccess));
            barrier.peer_flags[i] = (CUdeviceptr)ptr_a;
            barrier.peer_release_flags[i] = (CUdeviceptr)ptr_r;
        }
    }

    int op = 0;
    barrier.phase1_params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    barrier.phase1_params[op].writeValue.address = barrier.my_flag;
    barrier.phase1_params[op].writeValue.value = 0;
    barrier.phase1_params[op].writeValue.flags = 0;
    op++;
    for (int r = 0; r < local_size; r++) {
        if (r == local_rank) continue;
        barrier.phase1_params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        barrier.phase1_params[op].waitValue.address = barrier.peer_flags[r];
        barrier.phase1_params[op].waitValue.value = 0;
        barrier.phase1_params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
    }
    barrier.phase1_ops = op;

    if (barrier.is_representative) {
        op = 0;
        for (int r = 0; r < local_size; r++) {
            barrier.phase3_params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            barrier.phase3_params[op].writeValue.address = barrier.peer_release_flags[r];
            barrier.phase3_params[op].writeValue.value = 0;
            barrier.phase3_params[op].writeValue.flags = 0;
            op++;
        }
        barrier.phase3_ops = op;
    } else {
        barrier.phase3_params[0].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        barrier.phase3_params[0].waitValue.address = barrier.my_release_flag;
        barrier.phase3_params[0].waitValue.value = 0;
        barrier.phase3_params[0].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        barrier.phase3_ops = 1;
    }

    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "pre_test");
    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < warmup; i++) {
        hier_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }

    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    barrier.intra_seq = 0;
    barrier.inter_seq = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "post_warmup");
    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < 5; i++) {
        CHECK_NCCL(ncclAllReduce(barrier.nccl_send_buf, barrier.nccl_recv_buf, 1,
                                 ncclInt8, ncclSum, nccl_comm, cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    barrier.intra_seq = 0;
    barrier.inter_seq = 0;
    CHECK_NCCL(ncclAllReduce(barrier.nccl_send_buf, barrier.nccl_recv_buf, 1,
                             ncclInt8, ncclSum, nccl_comm, cuda_stream));
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    double* latencies = (double*)malloc(num_iters * sizeof(double));
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        hier_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    double sum = 0.0, mn = 1e9, mx = 0.0;
    for (int i = 0; i < num_iters; i++) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        latencies[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    double avg = sum / num_iters;

    for (int i = 0; i < num_iters - 1; i++) {
        for (int j = i + 1; j < num_iters; j++) {
            if (latencies[i] > latencies[j]) {
                double t = latencies[i];
                latencies[i] = latencies[j];
                latencies[j] = t;
            }
        }
    }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d (node%d:gpu%d%s): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           global_rank, node_id, dev, barrier.is_representative ? ",rep" : "",
           avg, mn, p50, p99);

    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char stat_path[512];
        snprintf(stat_path, sizeof(stat_path), "%s/.hstats_rank%d", shared_dir, global_rank);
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
            double gavg = 0.0, gmin = 1e9, gp50 = 0.0, gp99 = 0.0;
            for (int r = 0; r < world_size; r++) {
                snprintf(stat_path, sizeof(stat_path), "%s/.hstats_rank%d", shared_dir, r);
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
            printf("Hierarchical Barrier (Zero-CTA + NCCL)\n");
            printf("World: %d (nodes=%d x local=%d)\n", world_size, num_nodes, local_size);
            printf("Representative map:");
            for (int n = 0; n < num_nodes; n++) {
                printf(" node%d->local%d", n, representative_local_ranks[n]);
            }
            printf("\n");
            printf("Phase 1: intra-node Zero-CTA (%d GPUs)\n", local_size);
            printf("Phase 2: inter-node NCCL %s (%d nodes)\n",
                   hb_inter_node_algo_name(inter_node_algo), num_nodes);
            printf("Phase 3: intra-node release (Zero-CTA)\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", gavg);
            printf("Global min:   %.2f us\n", gmin);
            printf("Global p50:   %.2f us\n", gp50);
            printf("Global p99:   %.2f us\n", gp99);
            printf("========================================\n");

            file_barrier_cleanup(0, num_nodes, shared_dir, "nccl");
            file_barrier_cleanup(0, num_nodes, shared_dir, "rep_map");
            file_barrier_cleanup(0, num_nodes, shared_dir, "pre_test");
            file_barrier_cleanup(0, num_nodes, shared_dir, "post_warmup");
            file_barrier_cleanup(0, num_nodes, shared_dir, "stats");

            char id_path[512];
            snprintf(id_path, sizeof(id_path), "%s/.hier_nccl_id", shared_dir);
            unlink(id_path);
            for (int n = 0; n < num_nodes; n++) {
                char rep_path[512];
                snprintf(rep_path, sizeof(rep_path), "%s/.hrep_node%d", shared_dir, n);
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
            double gavg = 0.0, gmin = 1e9, gp50 = 0.0, gp99 = 0.0;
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
            printf("Hierarchical Barrier (Zero-CTA + NCCL)\n");
            printf("World: %d (nodes=%d x local=%d)\n", world_size, num_nodes, local_size);
            printf("Representative map: node0->local%d\n", representative_local_rank);
            printf("Phase 1: intra-node Zero-CTA (%d GPUs)\n", local_size);
            printf("Phase 2: inter-node NCCL %s (%d nodes)\n",
                   hb_inter_node_algo_name(inter_node_algo), num_nodes);
            printf("Phase 3: intra-node release (Zero-CTA)\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", gavg);
            printf("Global min:   %.2f us\n", gmin);
            printf("Global p50:   %.2f us\n", gp50);
            printf("Global p99:   %.2f us\n", gp99);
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
            cudaIpcCloseMemHandle((void*)barrier.peer_flags[i]);
            cudaIpcCloseMemHandle((void*)barrier.peer_release_flags[i]);
        }
    }

    cudaFree(d_arrival_flag);
    cudaFree(d_release_flag);
    cudaFree(barrier.nccl_send_buf);
    cudaFree(barrier.nccl_recv_buf);
    cudaEventDestroy(barrier.phase1_done_event);
    cudaEventDestroy(barrier.phase2_done_event);
    cudaStreamDestroy(cuda_stream);
    cudaStreamDestroy(barrier.nccl_stream);
    ncclCommDestroy(nccl_comm);
    MPI_Finalize();
    return 0;
}
