// Compute-Communication Overlap Experiment
//
// Proves that Zero-CTA barrier (cuStreamBatchMemOp) has zero impact on
// compute throughput, while NCCL kernel-based barrier steals SM resources.
//
// Three scenarios:
//   1. Compute only:      GEMM on stream1, measure time
//   2. Compute + Zero-CTA: GEMM on stream1, barrier on stream2 (different stream)
//   3. Compute + NCCL:     GEMM on stream1, NCCL AllReduce barrier on stream2
//
// If Zero-CTA truly has 0 SM impact:
//   Time(scenario 2) ≈ Time(scenario 1)   ← perfect overlap
//   Time(scenario 3) > Time(scenario 1)   ← SM contention
//
// Single-process multi-GPU with pthread parallel launch.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nccl.h>

#define MAX_GPUS 16
#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } \
} while(0)
#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s; cuGetErrorString(e, &s); \
        fprintf(stderr, "CU error %s:%d: %s\n", __FILE__, __LINE__, s?s:"?"); exit(1); } \
} while(0)
#define CHECK_CUBLAS(call) do { \
    cublasStatus_t e = (call); if (e != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)e); exit(1); } \
} while(0)
#define CHECK_NCCL(call) do { \
    ncclResult_t e = (call); if (e != ncclSuccess) { \
        fprintf(stderr, "NCCL error %s:%d: %s\n", __FILE__, __LINE__, ncclGetErrorString(e)); exit(1); } \
} while(0)

// ============================================================
// Scenario enum
// ============================================================
enum Scenario {
    COMPUTE_ONLY = 0,
    COMPUTE_PLUS_ZERO_CTA,
    COMPUTE_PLUS_NCCL,
    SCENARIO_COUNT
};
const char* scenario_names[] = {
    "compute_only",
    "compute+zero_cta",
    "compute+nccl"
};

// ============================================================
// Per-GPU state
// ============================================================
struct PerGPUState {
    int dev;
    int nranks;
    CUcontext ctx;

    // Compute stream + cuBLAS
    cudaStream_t compute_stream;
    cublasHandle_t cublas;
    float *d_A, *d_B, *d_C;  // GEMM matrices

    // Barrier stream (separate from compute!)
    cudaStream_t barrier_stream;
    CUstream barrier_cu_stream;

    // Zero-CTA barrier state
    CUdeviceptr my_flag;
    CUdeviceptr peer_flags[MAX_GPUS];
    CUstreamBatchMemOpParams batch_params[MAX_GPUS + 1];
    int num_batch_ops;
    uint32_t seq_num;

    // NCCL
    ncclComm_t nccl_comm;
    void* nccl_buf_send;
    void* nccl_buf_recv;

    // Results
    double results[SCENARIO_COUNT];  // avg time in us per scenario
};

// Shared
static pthread_barrier_t g_barrier;
static int g_num_iters;
static int g_warmup;
static int g_gemm_size;  // NxN GEMM
static Scenario g_scenario;

void* gpu_thread_func(void* arg) {
    PerGPUState* g = (PerGPUState*)arg;
    CHECK_CU(cuCtxSetCurrent(g->ctx));

    float alpha = 1.0f, beta = 0.0f;
    int N = g_gemm_size;

    // Warm-up
    for (int w = 0; w < g_warmup; w++) {
        // Compute
        CHECK_CUBLAS(cublasSgemm(g->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                     N, N, N, &alpha, g->d_A, N, g->d_B, N, &beta, g->d_C, N));

        if (g_scenario == COMPUTE_PLUS_ZERO_CTA) {
            g->seq_num++;
            g->batch_params[0].writeValue.value = g->seq_num;
            for (int i = 1; i < g->num_batch_ops; i++)
                g->batch_params[i].waitValue.value = g->seq_num;
            CHECK_CU(cuStreamBatchMemOp(g->barrier_cu_stream,
                     g->num_batch_ops, g->batch_params, 0));
        } else if (g_scenario == COMPUTE_PLUS_NCCL) {
            CHECK_NCCL(ncclAllReduce(g->nccl_buf_send, g->nccl_buf_recv, 1,
                       ncclInt8, ncclSum, g->nccl_comm, g->barrier_stream));
        }

        CHECK_CUDA(cudaStreamSynchronize(g->compute_stream));
        CHECK_CUDA(cudaStreamSynchronize(g->barrier_stream));
        pthread_barrier_wait(&g_barrier);
    }

    // Reset seq for main test
    if (g_scenario == COMPUTE_PLUS_ZERO_CTA)
        g->seq_num = g_warmup;

    pthread_barrier_wait(&g_barrier);

    // Main test: measure total wall time for all iterations
    cudaEvent_t ev_start, ev_end;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_end));

    CHECK_CUDA(cudaEventRecord(ev_start, g->compute_stream));

    for (int iter = 0; iter < g_num_iters; iter++) {
        // Always do compute on compute_stream
        CHECK_CUBLAS(cublasSgemm(g->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                     N, N, N, &alpha, g->d_A, N, g->d_B, N, &beta, g->d_C, N));

        // Optionally do barrier on barrier_stream (overlapped with compute)
        if (g_scenario == COMPUTE_PLUS_ZERO_CTA) {
            g->seq_num++;
            g->batch_params[0].writeValue.value = g->seq_num;
            for (int i = 1; i < g->num_batch_ops; i++)
                g->batch_params[i].waitValue.value = g->seq_num;
            CHECK_CU(cuStreamBatchMemOp(g->barrier_cu_stream,
                     g->num_batch_ops, g->batch_params, 0));
        } else if (g_scenario == COMPUTE_PLUS_NCCL) {
            CHECK_NCCL(ncclAllReduce(g->nccl_buf_send, g->nccl_buf_recv, 1,
                       ncclInt8, ncclSum, g->nccl_comm, g->barrier_stream));
        }
    }

    // Wait for BOTH streams to finish
    CHECK_CUDA(cudaEventRecord(ev_end, g->compute_stream));
    CHECK_CUDA(cudaStreamSynchronize(g->compute_stream));
    CHECK_CUDA(cudaStreamSynchronize(g->barrier_stream));

    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_end));
    g->results[g_scenario] = (double)ms * 1000.0 / g_num_iters;  // avg us per iter

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_end);

    pthread_barrier_wait(&g_barrier);
    return NULL;
}

int main(int argc, char* argv[]) {
    g_num_iters = 50;
    g_warmup = 5;
    g_gemm_size = 2048;  // 2048x2048 SGEMM
    int nranks = 0;

    if (argc > 1) g_num_iters = atoi(argv[1]);
    if (argc > 2) g_gemm_size = atoi(argv[2]);
    if (argc > 3) nranks = atoi(argv[3]);

    CHECK_CU(cuInit(0));
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (nranks <= 0 || nranks > device_count) nranks = device_count;

    printf("Compute-Communication Overlap Test\n");
    printf("GPUs: %d, GEMM: %dx%d, Iterations: %d\n",
           nranks, g_gemm_size, g_gemm_size, g_num_iters);

    // ===== Setup =====
    PerGPUState* gpus = (PerGPUState*)calloc(nranks, sizeof(PerGPUState));

    // NCCL init
    ncclUniqueId nccl_id;
    CHECK_NCCL(ncclGetUniqueId(&nccl_id));
    ncclComm_t nccl_comms[MAX_GPUS];
    CHECK_NCCL(ncclCommInitAll(nccl_comms, nranks, NULL));

    // Per-GPU setup
    for (int d = 0; d < nranks; d++) {
        gpus[d].dev = d;
        gpus[d].nranks = nranks;
        gpus[d].nccl_comm = nccl_comms[d];

        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CU(cuCtxGetCurrent(&gpus[d].ctx));

        CHECK_CUDA(cudaStreamCreate(&gpus[d].compute_stream));
        CHECK_CUDA(cudaStreamCreate(&gpus[d].barrier_stream));
        gpus[d].barrier_cu_stream = (CUstream)gpus[d].barrier_stream;

        CHECK_CUBLAS(cublasCreate(&gpus[d].cublas));
        CHECK_CUBLAS(cublasSetStream(gpus[d].cublas, gpus[d].compute_stream));

        int N = g_gemm_size;
        CHECK_CUDA(cudaMalloc(&gpus[d].d_A, N * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&gpus[d].d_B, N * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&gpus[d].d_C, N * N * sizeof(float)));

        CHECK_CUDA(cudaMalloc(&gpus[d].nccl_buf_send, sizeof(int)));
        CHECK_CUDA(cudaMalloc(&gpus[d].nccl_buf_recv, sizeof(int)));
    }

    // Enable peer access between all GPU pairs
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        for (int p = 0; p < nranks; p++) {
            if (p != d) {
                cudaError_t err = cudaDeviceEnablePeerAccess(p, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    fprintf(stderr, "Warning: cannot enable peer access %d->%d\n", d, p);
                }
            }
        }
    }

    // Allocate Zero-CTA flags (simple device pointers, no IPC needed in single-process)
    int* d_flags[MAX_GPUS];
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CUDA(cudaMalloc(&d_flags[d], sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_flags[d], 0, sizeof(uint32_t)));
        gpus[d].my_flag = (CUdeviceptr)d_flags[d];
    }

    // Set up peer flag pointers and batch params
    for (int d = 0; d < nranks; d++) {
        for (int p = 0; p < nranks; p++) {
            gpus[d].peer_flags[p] = (CUdeviceptr)d_flags[p];  // direct pointer (peer access enabled)
        }

        // Build batch params
        int op = 0;
        gpus[d].batch_params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        gpus[d].batch_params[op].writeValue.address = gpus[d].my_flag;
        gpus[d].batch_params[op].writeValue.value = 0;
        gpus[d].batch_params[op].writeValue.flags = 0;
        op++;
        for (int r = 0; r < nranks; r++) {
            if (r == d) continue;
            gpus[d].batch_params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            gpus[d].batch_params[op].waitValue.address = gpus[d].peer_flags[r];
            gpus[d].batch_params[op].waitValue.value = 0;
            gpus[d].batch_params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            op++;
        }
        gpus[d].num_batch_ops = op;
        gpus[d].seq_num = 0;
    }

    printf("Setup complete.\n\n");

    // ===== Run all three scenarios =====
    pthread_barrier_init(&g_barrier, NULL, nranks);
    pthread_t threads[MAX_GPUS];

    for (int s = 0; s < SCENARIO_COUNT; s++) {
        g_scenario = (Scenario)s;
        printf("Running: %s ...\n", scenario_names[s]);

        // Reset Zero-CTA seq nums and flags
        for (int d = 0; d < nranks; d++) {
            gpus[d].seq_num = 0;
            CHECK_CUDA(cudaSetDevice(d));
            CHECK_CUDA(cudaMemset(d_flags[d], 0, sizeof(uint32_t)));
        }

        for (int d = 0; d < nranks; d++)
            pthread_create(&threads[d], NULL, gpu_thread_func, &gpus[d]);
        for (int d = 0; d < nranks; d++)
            pthread_join(threads[d], NULL);

        // Print per-GPU results
        double gavg = 0;
        for (int d = 0; d < nranks; d++) {
            gavg += gpus[d].results[s];
        }
        gavg /= nranks;
        printf("  Avg per-iter time: %.2f us (across %d GPUs)\n\n", gavg, nranks);
    }

    // ===== Summary =====
    double t_compute = 0, t_zero_cta = 0, t_nccl = 0;
    for (int d = 0; d < nranks; d++) {
        t_compute  += gpus[d].results[COMPUTE_ONLY];
        t_zero_cta += gpus[d].results[COMPUTE_PLUS_ZERO_CTA];
        t_nccl     += gpus[d].results[COMPUTE_PLUS_NCCL];
    }
    t_compute /= nranks; t_zero_cta /= nranks; t_nccl /= nranks;

    double overhead_zcta = ((t_zero_cta - t_compute) / t_compute) * 100.0;
    double overhead_nccl = ((t_nccl - t_compute) / t_compute) * 100.0;

    printf("========================================\n");
    printf("Compute-Communication Overlap Results\n");
    printf("GEMM: %dx%d, GPUs: %d, Iters: %d\n",
           g_gemm_size, g_gemm_size, nranks, g_num_iters);
    printf("---\n");
    printf("Compute only:        %.2f us/iter\n", t_compute);
    printf("Compute + Zero-CTA:  %.2f us/iter  (overhead: %+.1f%%)\n", t_zero_cta, overhead_zcta);
    printf("Compute + NCCL:      %.2f us/iter  (overhead: %+.1f%%)\n", t_nccl, overhead_nccl);
    printf("---\n");
    if (overhead_zcta < 2.0)
        printf("Zero-CTA barrier: PERFECT OVERLAP (< 2%% overhead)\n");
    else
        printf("Zero-CTA barrier: %.1f%% overhead\n", overhead_zcta);
    if (overhead_nccl > 5.0)
        printf("NCCL barrier: SM CONTENTION detected (%.1f%% overhead)\n", overhead_nccl);
    printf("========================================\n");

    // Cleanup
    pthread_barrier_destroy(&g_barrier);
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        cublasDestroy(gpus[d].cublas);
        cudaFree(gpus[d].d_A); cudaFree(gpus[d].d_B); cudaFree(gpus[d].d_C);
        cudaFree(gpus[d].nccl_buf_send); cudaFree(gpus[d].nccl_buf_recv);
        cudaFree(d_flags[d]);
        cudaStreamDestroy(gpus[d].compute_stream);
        cudaStreamDestroy(gpus[d].barrier_stream);
        ncclCommDestroy(gpus[d].nccl_comm);
    }
    free(gpus);
    return 0;
}
