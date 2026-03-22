// Hierarchical Barrier: Zero-CTA intra-node + NCCL inter-node
//
// 3 phases:
//   Phase 1: Intra-node barrier (cuStreamBatchMemOp, Zero-CTA, ~11 us)
//   Phase 2: Inter-node barrier (NCCL send/recv between representative GPUs, ~15-30 us)
//   Phase 3: Intra-node broadcast (representative writes release flag, ~2 us)
//
// Multi-node: NODE_ID/NUM_NODES env vars + shared filesystem for NCCL init
// Intra-node: MPI + CUDA IPC for flag sharing
//
// Usage:
//   NODE_ID=0 NUM_NODES=2 SHARED_DIR=<path> mpirun -np 8 ./test_barrier [iters]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <nccl.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>
#include <sys/stat.h>

#define MAX_GPUS 16

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s; cuGetErrorString(e, &s); \
        fprintf(stderr, "R%d CU error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, s?s:"?"); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_NCCL(call) do { \
    ncclResult_t e = (call); if (e != ncclSuccess) { \
        fprintf(stderr, "R%d NCCL error %s:%d: %s\n", g_global_rank, __FILE__, __LINE__, \
                ncclGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

static int g_global_rank = 0;

// ============================================================
// File-based cross-node synchronization (reused from multi-node code)
// ============================================================
void file_barrier(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    char path[512];
    snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, node_id);
    FILE* f = fopen(path, "w");
    if (f) { fprintf(f, "1"); fclose(f); }
    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, n);
        while (access(path, F_OK) != 0) usleep(1000);
    }
    usleep(10000);
}

void file_barrier_cleanup(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    if (node_id == 0) {
        char path[512];
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.hbarrier_%s_node%d", shared_dir, tag, n);
            unlink(path);
        }
    }
}

// ============================================================
// Hierarchical Barrier State
// ============================================================
struct HierarchicalBarrier {
    int global_rank;
    int world_size;
    int local_rank;
    int local_size;
    int node_id;
    int num_nodes;
    int is_representative;  // local_rank == 0

    // Phase 1 & 3: Intra-node Zero-CTA barrier (IPC-based)
    uint32_t intra_seq;
    CUdeviceptr my_flag;           // arrival flag (phase 1)
    CUdeviceptr my_release_flag;   // release flag (phase 3)
    CUdeviceptr peer_flags[MAX_GPUS];         // peers' arrival flags (IPC)
    CUdeviceptr peer_release_flags[MAX_GPUS]; // peers' release flags (IPC)

    // Phase 1 batch: write my_flag + wait all peers' flags
    CUstreamBatchMemOpParams phase1_params[MAX_GPUS + 1];
    int phase1_ops;

    // Phase 3 batch (representative): write release to all local peers
    // Phase 3 batch (non-representative): wait for release from representative
    CUstreamBatchMemOpParams phase3_params[MAX_GPUS + 1];
    int phase3_ops;

    // Phase 2: Inter-node NCCL (only representatives)
    ncclComm_t nccl_comm;  // global communicator
    cudaStream_t nccl_stream;
    void* nccl_send_buf;
    void* nccl_recv_buf;

    uint32_t inter_seq;

    // GPU-side event for stream dependency (avoid cudaStreamSynchronize)
    cudaEvent_t phase1_done_event;
    cudaEvent_t phase2_done_event;
};

void hier_barrier_exec(HierarchicalBarrier* b, CUstream stream) {
    // ===== Phase 1: Intra-node barrier (Zero-CTA) =====
    b->intra_seq++;
    b->phase1_params[0].writeValue.value = b->intra_seq;
    for (int i = 1; i < b->phase1_ops; i++)
        b->phase1_params[i].waitValue.value = b->intra_seq;
    CHECK_CU(cuStreamBatchMemOp(stream, b->phase1_ops, b->phase1_params, 0));

    if (b->num_nodes > 1 && b->is_representative) {
        // GPU-side dependency: nccl_stream waits for Phase 1 to complete on barrier stream
        CHECK_CUDA(cudaEventRecord(b->phase1_done_event, (cudaStream_t)stream));
        CHECK_CUDA(cudaStreamWaitEvent(b->nccl_stream, b->phase1_done_event, 0));

        // ===== Phase 2: Inter-node NCCL barrier (only representatives) =====
        int num_nodes = b->num_nodes;
        int rounds = (int)ceil(log2((double)num_nodes));
        int my_node = b->node_id;

        for (int r = 0; r < rounds; r++) {
            int dist = 1 << r;
            int dest_node = (my_node + dist) % num_nodes;
            int src_node  = (my_node - dist + num_nodes) % num_nodes;
            int dest_rank = dest_node * b->local_size;
            int src_rank  = src_node * b->local_size;

            ncclGroupStart();
            ncclSend(b->nccl_send_buf, 1, ncclInt8, dest_rank, b->nccl_comm, b->nccl_stream);
            ncclRecv(b->nccl_recv_buf, 1, ncclInt8, src_rank,  b->nccl_comm, b->nccl_stream);
            ncclGroupEnd();
        }

        // GPU-side dependency: barrier stream waits for Phase 2 to complete on nccl_stream
        CHECK_CUDA(cudaEventRecord(b->phase2_done_event, b->nccl_stream));
        CHECK_CUDA(cudaStreamWaitEvent((cudaStream_t)stream, b->phase2_done_event, 0));

        // ===== Phase 3: Intra-node release (Zero-CTA) =====
        // Only needed for multi-node: notify non-representative GPUs that Phase 2 is done
        if (b->is_representative) {
            b->inter_seq++;
            for (int i = 0; i < b->phase3_ops; i++)
                b->phase3_params[i].writeValue.value = b->inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, b->phase3_ops, b->phase3_params, 0));
        } else {
            b->inter_seq++;
            b->phase3_params[0].waitValue.value = b->inter_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, b->phase3_ops, b->phase3_params, 0));
        }
    }
    // Single-node: Phase 1 alone is a complete barrier, no Phase 3 needed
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

    // Multi-node env vars
    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared    = getenv("SHARED_DIR");
    int node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";

    int global_rank = node_id * local_size + local_rank;
    int world_size  = num_nodes * local_size;
    g_global_rank = global_rank;

    // GPU setup
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (global_rank == 0) {
        printf("Hierarchical Barrier: Zero-CTA intra-node + NCCL inter-node\n");
        printf("World: %d (nodes=%d x local=%d), Iterations: %d\n",
               world_size, num_nodes, local_size, num_iters);
    }

    // ===== NCCL init (global communicator) =====
    ncclComm_t nccl_comm;
    ncclUniqueId nccl_id;

    if (num_nodes > 1) {
        char id_path[512];
        snprintf(id_path, sizeof(id_path), "%s/.hier_nccl_id", shared_dir);
        if (global_rank == 0) {
            ncclGetUniqueId(&nccl_id);
            FILE* f = fopen(id_path, "wb");
            fwrite(&nccl_id, sizeof(nccl_id), 1, f);
            fflush(f);
            fsync(fileno(f));  // force flush to NFS
            fclose(f);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "nccl");
        MPI_Barrier(MPI_COMM_WORLD);
        sleep(2);  // extra NFS propagation delay
        if (global_rank != 0) {
            // Retry read until file has correct size (NFS cache may be stale)
            FILE* f = NULL;
            for (int retry = 0; retry < 50; retry++) {
                f = fopen(id_path, "rb");
                if (f) {
                    fseek(f, 0, SEEK_END);
                    long sz = ftell(f);
                    if (sz >= (long)sizeof(nccl_id)) {
                        fseek(f, 0, SEEK_SET);
                        break;
                    }
                    fclose(f);
                    f = NULL;
                }
                usleep(100000);  // 100ms retry
            }
            if (!f) {
                fprintf(stderr, "R%d: Cannot read %s after retries\n", global_rank, id_path);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            fread(&nccl_id, sizeof(nccl_id), 1, f);
            fclose(f);
        }
        // Broadcast within local MPI to ensure all local ranks have identical ID
        MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    } else {
        if (local_rank == 0) ncclGetUniqueId(&nccl_id);
        MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    }
    CHECK_NCCL(ncclCommInitRank(&nccl_comm, world_size, nccl_id, global_rank));

    // ===== Setup IPC for intra-node flags =====
    // Two sets of flags: arrival (phase 1) and release (phase 3)
    int* d_arrival_flag;
    int* d_release_flag;
    CHECK_CUDA(cudaMalloc(&d_arrival_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_release_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));

    cudaIpcMemHandle_t my_arr_handle, my_rel_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_arr_handle, d_arrival_flag));
    CHECK_CUDA(cudaIpcGetMemHandle(&my_rel_handle, d_release_flag));

    // Exchange within local MPI group
    cudaIpcMemHandle_t all_arr_handles[MAX_GPUS], all_rel_handles[MAX_GPUS];
    MPI_Allgather(&my_arr_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_arr_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgather(&my_rel_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_rel_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    // Build barrier state
    HierarchicalBarrier barrier = {};
    barrier.global_rank = global_rank;
    barrier.world_size = world_size;
    barrier.local_rank = local_rank;
    barrier.local_size = local_size;
    barrier.node_id = node_id;
    barrier.num_nodes = num_nodes;
    barrier.is_representative = (local_rank == 0);
    barrier.my_flag = (CUdeviceptr)d_arrival_flag;
    barrier.my_release_flag = (CUdeviceptr)d_release_flag;
    barrier.nccl_comm = nccl_comm;
    barrier.intra_seq = 0;
    barrier.inter_seq = 0;

    CHECK_CUDA(cudaStreamCreate(&barrier.nccl_stream));
    CHECK_CUDA(cudaMalloc(&barrier.nccl_send_buf, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&barrier.nccl_recv_buf, sizeof(int)));
    CHECK_CUDA(cudaEventCreateWithFlags(&barrier.phase1_done_event, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&barrier.phase2_done_event, cudaEventDisableTiming));

    // Open IPC handles for local peers
    for (int i = 0; i < local_size; i++) {
        if (i == local_rank) {
            barrier.peer_flags[i] = barrier.my_flag;
            barrier.peer_release_flags[i] = barrier.my_release_flag;
        } else {
            void *ptr_a, *ptr_r;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_a, all_arr_handles[i],
                       cudaIpcMemLazyEnablePeerAccess));
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr_r, all_rel_handles[i],
                       cudaIpcMemLazyEnablePeerAccess));
            barrier.peer_flags[i] = (CUdeviceptr)ptr_a;
            barrier.peer_release_flags[i] = (CUdeviceptr)ptr_r;
        }
    }

    // Build Phase 1 params: write my arrival + wait all local peers' arrival
    {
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
    }

    // Build Phase 3 params
    if (barrier.is_representative) {
        // Representative: write release flag to all local peers (including self)
        int op = 0;
        for (int r = 0; r < local_size; r++) {
            barrier.phase3_params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            barrier.phase3_params[op].writeValue.address = barrier.peer_release_flags[r];
            barrier.phase3_params[op].writeValue.value = 0;
            barrier.phase3_params[op].writeValue.flags = 0;
            op++;
        }
        barrier.phase3_ops = op;
    } else {
        // Non-representative: wait for release from representative
        int op = 0;
        barrier.phase3_params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        barrier.phase3_params[op].waitValue.address = barrier.my_release_flag;
        barrier.phase3_params[op].waitValue.value = 0;
        barrier.phase3_params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
        barrier.phase3_ops = op;
    }

    // Create stream and events
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // Sync all ranks
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "pre_test");
    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        hier_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }
    // Reset flags
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    barrier.intra_seq = 0;
    barrier.inter_seq = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1 && local_rank == 0)
        file_barrier(node_id, num_nodes, shared_dir, "post_warmup");
    MPI_Barrier(MPI_COMM_WORLD);

    // Precise cross-node sync using NCCL before timing starts
    // This eliminates startup ordering effects
    for (int i = 0; i < 5; i++) {
        ncclAllReduce(barrier.nccl_send_buf, barrier.nccl_recv_buf, 1,
                      ncclInt8, ncclSum, nccl_comm, cuda_stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    // Reset flags again after sync warmup
    CHECK_CUDA(cudaMemset(d_arrival_flag, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_release_flag, 0, sizeof(uint32_t)));
    barrier.intra_seq = 0;
    barrier.inter_seq = 0;
    // One final NCCL sync to align all ranks precisely
    ncclAllReduce(barrier.nccl_send_buf, barrier.nccl_recv_buf, 1,
                  ncclInt8, ncclSum, nccl_comm, cuda_stream);
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    // ===== Main test =====
    double* latencies = (double*)malloc(num_iters * sizeof(double));
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        hier_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    // Stats
    double sum = 0, mn = 1e9, mx = 0;
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        latencies[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    double avg = sum / num_iters;
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double t = latencies[i]; latencies[i] = latencies[j]; latencies[j] = t;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           global_rank, node_id, dev, avg, mn, p50, p99);

    // Global stats via file (multi-node) or MPI (single-node)
    MPI_Barrier(MPI_COMM_WORLD);
    if (num_nodes > 1) {
        char stat_path[512];
        snprintf(stat_path, sizeof(stat_path), "%s/.hstats_rank%d", shared_dir, global_rank);
        FILE* f = fopen(stat_path, "w");
        fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99);
        fclose(f);
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);
        if (global_rank == 0) {
            double gavg = 0, gmin = 1e9, gp50 = 0, gp99 = 0;
            for (int r = 0; r < world_size; r++) {
                snprintf(stat_path, sizeof(stat_path), "%s/.hstats_rank%d", shared_dir, r);
                FILE* sf = fopen(stat_path, "r");
                double a, m, p, q;
                fscanf(sf, "%lf %lf %lf %lf", &a, &m, &p, &q);
                fclose(sf); unlink(stat_path);
                gavg += a; if (m < gmin) gmin = m; gp50 += p; gp99 += q;
            }
            gavg /= world_size; gp50 /= world_size; gp99 /= world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + NCCL)\n");
            printf("World: %d (nodes=%d x local=%d)\n", world_size, num_nodes, local_size);
            printf("Phase 1: intra-node Zero-CTA (%d GPUs)\n", local_size);
            printf("Phase 2: inter-node NCCL dissemination (%d nodes)\n", num_nodes);
            printf("Phase 3: intra-node release (Zero-CTA)\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", gavg);
            printf("Global min:   %.2f us\n", gmin);
            printf("Global p50:   %.2f us\n", gp50);
            printf("Global p99:   %.2f us\n", gp99);
            printf("========================================\n");
            file_barrier_cleanup(0, num_nodes, shared_dir, "nccl");
            file_barrier_cleanup(0, num_nodes, shared_dir, "pre_test");
            file_barrier_cleanup(0, num_nodes, shared_dir, "post_warmup");
            file_barrier_cleanup(0, num_nodes, shared_dir, "stats");
            char id_path[512];
            snprintf(id_path, sizeof(id_path), "%s/.hier_nccl_id", shared_dir);
            unlink(id_path);
        }
    } else {
        double* all_avg = NULL;
        if (global_rank == 0) all_avg = (double*)malloc(world_size * sizeof(double));
        MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double* all_min = NULL;
        if (global_rank == 0) all_min = (double*)malloc(world_size * sizeof(double));
        MPI_Gather(&mn, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double* all_p50 = NULL;
        if (global_rank == 0) all_p50 = (double*)malloc(world_size * sizeof(double));
        MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (global_rank == 0) {
            double gavg = 0, gmin = 1e9, gp50 = 0;
            for (int i = 0; i < world_size; i++) {
                gavg += all_avg[i]; if (all_min[i] < gmin) gmin = all_min[i]; gp50 += all_p50[i];
            }
            gavg /= world_size; gp50 /= world_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + NCCL)\n");
            printf("World: %d (nodes=%d x local=%d)\n", world_size, num_nodes, local_size);
            printf("Phase 1: intra-node Zero-CTA (%d GPUs)\n", local_size);
            printf("Phase 2: inter-node NCCL (%d nodes, %s)\n", num_nodes,
                   num_nodes > 1 ? "dissemination" : "skip");
            printf("Phase 3: intra-node release (Zero-CTA)\n");
            printf("---\n");
            printf("Global avg:   %.2f us\n", gavg);
            printf("Global min:   %.2f us\n", gmin);
            printf("Global p50:   %.2f us\n", gp50);
            printf("========================================\n");
            free(all_avg); free(all_min); free(all_p50);
        }
    }

    // Cleanup
    free(latencies);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]); cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end);
    for (int i = 0; i < local_size; i++) {
        if (i != local_rank) {
            cudaIpcCloseMemHandle((void*)barrier.peer_flags[i]);
            cudaIpcCloseMemHandle((void*)barrier.peer_release_flags[i]);
        }
    }
    cudaFree(d_arrival_flag); cudaFree(d_release_flag);
    cudaFree(barrier.nccl_send_buf); cudaFree(barrier.nccl_recv_buf);
    cudaStreamDestroy(cuda_stream); cudaStreamDestroy(barrier.nccl_stream);
    ncclCommDestroy(nccl_comm);
    MPI_Finalize();
    return 0;
}
