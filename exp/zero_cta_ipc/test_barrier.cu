// Zero-CTA Barrier using cuStreamBatchMemOp + CUDA IPC
//
// Key idea: Use CUDA Driver API's cuStreamBatchMemOp to batch
// WRITE_VALUE (signal arrival) and WAIT_VALUE (wait for peers)
// operations. The Copy Engine executes these — zero SM occupation.
//
// Each rank:
//   1. WRITE_VALUE to its own flag (local memory, fast)
//   2. WAIT_VALUE on all peers' flags (via IPC-mapped pointers, over NVLink)
// All in a single cuStreamBatchMemOp call.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>          // CUDA Driver API
#include <cuda_runtime.h>  // CUDA Runtime API
#include <math.h>

#define MAX_GPUS 16

// ============================================================
// Helpers
// ============================================================
#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult err = (call); \
    if (err != CUDA_SUCCESS) { \
        const char* errStr; \
        cuGetErrorString(err, &errStr); \
        fprintf(stderr, "CUDA Driver error at %s:%d: %s\n", __FILE__, __LINE__, errStr); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// ============================================================
// Zero-CTA Barrier State
// ============================================================
struct ZeroCTABarrier {
    int rank;
    int nranks;
    uint32_t seq_num;           // monotonically increasing sequence number

    CUdeviceptr my_flag;        // this rank's flag (in local GPU memory)
    CUdeviceptr peer_flags[MAX_GPUS]; // pointers to all ranks' flags (IPC-mapped)

    // Pre-built batch params (reused each barrier, only seq_num changes)
    CUstreamBatchMemOpParams params[MAX_GPUS + 2]; // 1 flush + 1 write + N-1 waits
    int num_ops;
};

// Initialize: allocate flag, exchange IPC handles, build batch params
void zero_cta_barrier_init(ZeroCTABarrier* b, int rank, int nranks) {
    b->rank = rank;
    b->nranks = nranks;
    b->seq_num = 0;

    // Allocate a single uint32 flag in GPU memory for this rank
    int* d_flag;
    CHECK_CUDA(cudaMalloc(&d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_flag, 0, sizeof(uint32_t)));
    b->my_flag = (CUdeviceptr)d_flag;

    // Exchange IPC handles via MPI
    cudaIpcMemHandle_t my_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, d_flag));

    cudaIpcMemHandle_t all_handles[MAX_GPUS];
    MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    // Open IPC handles to get device pointers to all peers' flags
    for (int i = 0; i < nranks; i++) {
        if (i == rank) {
            b->peer_flags[i] = b->my_flag;
        } else {
            void* ptr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr, all_handles[i],
                       cudaIpcMemLazyEnablePeerAccess));
            b->peer_flags[i] = (CUdeviceptr)ptr;
        }
    }

    // Pre-build the batch params structure (seq_num will be updated each call)
    int op = 0;

    // Op 0: Write my arrival flag
    b->params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    b->params[op].writeValue.address = b->my_flag;
    b->params[op].writeValue.value = 0;  // placeholder, updated each barrier
    b->params[op].writeValue.flags = 0;
    op++;

    // Op 1..N-1: Wait for each peer's flag
    for (int r = 0; r < nranks; r++) {
        if (r == rank) continue;
        b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        b->params[op].waitValue.address = b->peer_flags[r];
        b->params[op].waitValue.value = 0;  // placeholder
        b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
    }

    b->num_ops = op;
}

// Execute one barrier: update seq_num in params, issue single batch call
void zero_cta_barrier_exec(ZeroCTABarrier* b, CUstream stream) {
    b->seq_num++;
    uint32_t seq = b->seq_num;

    // Update write value
    b->params[0].writeValue.value = seq;

    // Update all wait values
    for (int i = 1; i < b->num_ops; i++) {
        b->params[i].waitValue.value = seq;
    }

    // Single call — Copy Engine handles write + all waits. Zero SM usage.
    CHECK_CU(cuStreamBatchMemOp(stream, b->num_ops, b->params, 0));
}

// Cleanup
void zero_cta_barrier_destroy(ZeroCTABarrier* b) {
    for (int i = 0; i < b->nranks; i++) {
        if (i != b->rank) {
            cudaIpcCloseMemHandle((void*)b->peer_flags[i]);
        }
    }
    cudaFree((void*)b->my_flag);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) num_iters = atoi(argv[1]);

    // Init CUDA
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));

    // Init CUDA Driver API (needed for cuStreamBatchMemOp)
    CHECK_CU(cuInit(0));

    if (rank == 0)
        printf("Zero-CTA Barrier (cuStreamBatchMemOp + IPC)\n"
               "Ranks: %d, Iterations: %d\n", size, num_iters);

    // Create stream
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    // Initialize barrier
    ZeroCTABarrier barrier;
    zero_cta_barrier_init(&barrier, rank, size);

    // Timing events
    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // Sync before test
    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        zero_cta_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ========== Main test ==========
    double* latencies = (double*)malloc(num_iters * sizeof(double));

    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));

        zero_cta_barrier_exec(&barrier, stream);

        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    // ========== Statistics ==========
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

    // Sort for percentiles
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double t = latencies[i]; latencies[i] = latencies[j]; latencies[j] = t;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
           rank, avg, mn, mx, p50, p99);

    // Global stats
    MPI_Barrier(MPI_COMM_WORLD);
    double* all_avg = NULL;
    if (rank == 0) all_avg = (double*)malloc(size * sizeof(double));
    MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_min = NULL;
    if (rank == 0) all_min = (double*)malloc(size * sizeof(double));
    MPI_Gather(&mn, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_p50 = NULL;
    if (rank == 0) all_p50 = (double*)malloc(size * sizeof(double));
    MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_p99 = NULL;
    if (rank == 0) all_p99 = (double*)malloc(size * sizeof(double));
    MPI_Gather(&p99, 1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double gavg = 0, gmin = 1e9, gp50 = 0, gp99 = 0;
        for (int i = 0; i < size; i++) {
            gavg += all_avg[i];
            if (all_min[i] < gmin) gmin = all_min[i];
            gp50 += all_p50[i];
            gp99 += all_p99[i];
        }
        gavg /= size; gp50 /= size; gp99 /= size;
        printf("========================================\n");
        printf("Zero-CTA Barrier (cuStreamBatchMemOp + IPC)\n");
        printf("Ranks: %d, Iterations: %d\n", size, num_iters);
        printf("Ops per barrier: 1 write + %d waits = %d (single cuStreamBatchMemOp call)\n",
               size - 1, size);
        printf("SM occupation: 0 CTA\n");
        printf("---\n");
        printf("Global avg:   %.2f us\n", gavg);
        printf("Global min:   %.2f us\n", gmin);
        printf("Global p50:   %.2f us\n", gp50);
        printf("Global p99:   %.2f us\n", gp99);
        printf("========================================\n");
        free(all_avg); free(all_min); free(all_p50); free(all_p99);
    }

    // Cleanup
    zero_cta_barrier_destroy(&barrier);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end); free(latencies);
    cudaStreamDestroy(cuda_stream);
    MPI_Finalize();
    return 0;
}
