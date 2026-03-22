// NVSHMEM Barrier: single nvshmem_barrier_all() call
// Replaces ALL custom code (IPC, cuStreamBatchMemOp, ibverbs RDMA)
// Works both intra-node (NVLink) and inter-node (RDMA) transparently.
//
// Usage:
//   mpirun -np 8 ./test_barrier 100          (single node, 8 GPUs)
//   mpirun -np 16 --hostfile hf ./test_barrier 100  (multi-node, if MPI works)
//   Or with launch.sh for file-based multi-node

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

// Simple kernel: each PE calls nvshmem_barrier_all inside the kernel
__global__ void barrier_kernel(int num_iters, double* d_latencies) {
    // Only one thread per PE
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    for (int iter = 0; iter < num_iters; iter++) {
        long long start = clock64();

        nvshmem_barrier_all();  // ← ONE LINE. That's it.

        long long end = clock64();
        d_latencies[iter] = (double)(end - start);
    }
}

// Host-side barrier using nvshmemx_barrier_all_on_stream (Zero-CTA version)
void host_barrier_on_stream(cudaStream_t stream) {
    nvshmemx_barrier_all_on_stream(stream);
}

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 20;
    if (argc > 1) num_iters = atoi(argv[1]);

    // Init MPI
    MPI_Init(&argc, &argv);
    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    // Init NVSHMEM with MPI
    nvshmemx_init_attr_t attr;
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    int npes = nvshmem_n_pes();
    int mype = nvshmem_my_pe();

    // Set GPU
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = mype % device_count;
    CHECK_CUDA(cudaSetDevice(dev));

    if (mype == 0)
        printf("NVSHMEM Barrier Test\n"
               "PEs: %d, Iterations: %d, Warmup: %d\n", npes, num_iters, warmup);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // ========== Test 1: Device-side barrier (nvshmem_barrier_all in kernel) ==========
    double* d_latencies;
    CHECK_CUDA(cudaMalloc(&d_latencies, num_iters * sizeof(double)));

    // Warmup
    barrier_kernel<<<1, 1, 0, stream>>>(warmup, d_latencies);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Main test
    barrier_kernel<<<1, 1, 0, stream>>>(num_iters, d_latencies);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    double* h_latencies = (double*)malloc(num_iters * sizeof(double));
    CHECK_CUDA(cudaMemcpy(h_latencies, d_latencies, num_iters * sizeof(double),
               cudaMemcpyDeviceToHost));

    // Get GPU clock rate for conversion
    int clock_khz;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    double clock_mhz = clock_khz / 1000.0;

    double sum1 = 0, mn1 = 1e9, mx1 = 0;
    for (int i = 0; i < num_iters; i++) {
        double us = h_latencies[i] / clock_mhz;  // cycles → us
        h_latencies[i] = us;
        sum1 += us;
        if (us < mn1) mn1 = us;
        if (us > mx1) mx1 = us;
    }
    // Sort for percentiles
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (h_latencies[i] > h_latencies[j]) {
                double t = h_latencies[i]; h_latencies[i] = h_latencies[j]; h_latencies[j] = t;
            }
    double avg1 = sum1 / num_iters;
    double p50_1 = h_latencies[num_iters / 2];
    double p99_1 = h_latencies[(int)(num_iters * 0.99)];

    printf("PE %d [device-side]: avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           mype, avg1, mn1, p50_1, p99_1);

    // ========== Test 2: Host-side on-stream barrier (Zero-CTA) ==========
    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // Warmup
    for (int w = 0; w < warmup; w++) {
        nvshmemx_barrier_all_on_stream(stream);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Main test
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], stream));
        nvshmemx_barrier_all_on_stream(stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    double sum2 = 0, mn2 = 1e9, mx2 = 0;
    double* lats2 = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats2[i] = us;
        sum2 += us; if (us < mn2) mn2 = us; if (us > mx2) mx2 = us;
    }
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats2[i] > lats2[j]) { double t = lats2[i]; lats2[i] = lats2[j]; lats2[j] = t; }
    double avg2 = sum2 / num_iters;
    double p50_2 = lats2[num_iters / 2];
    double p99_2 = lats2[(int)(num_iters * 0.99)];

    printf("PE %d [on-stream]:   avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           mype, avg2, mn2, p50_2, p99_2);

    // Global stats
    nvshmem_barrier_all();  // sync before gather

    double* all_avg1 = NULL, *all_avg2 = NULL;
    if (mype == 0) {
        all_avg1 = (double*)malloc(npes * sizeof(double));
        all_avg2 = (double*)malloc(npes * sizeof(double));
    }
    MPI_Gather(&avg1, 1, MPI_DOUBLE, all_avg1, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&avg2, 1, MPI_DOUBLE, all_avg2, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_p50_1 = NULL, *all_p50_2 = NULL;
    if (mype == 0) {
        all_p50_1 = (double*)malloc(npes * sizeof(double));
        all_p50_2 = (double*)malloc(npes * sizeof(double));
    }
    MPI_Gather(&p50_1, 1, MPI_DOUBLE, all_p50_1, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p50_2, 1, MPI_DOUBLE, all_p50_2, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (mype == 0) {
        double ga1 = 0, ga2 = 0, gp1 = 0, gp2 = 0;
        for (int i = 0; i < npes; i++) {
            ga1 += all_avg1[i]; ga2 += all_avg2[i];
            gp1 += all_p50_1[i]; gp2 += all_p50_2[i];
        }
        ga1 /= npes; ga2 /= npes; gp1 /= npes; gp2 /= npes;
        printf("========================================\n");
        printf("NVSHMEM Barrier Results\n");
        printf("PEs: %d\n", npes);
        printf("---\n");
        printf("Device-side (nvshmem_barrier_all in kernel):\n");
        printf("  Global avg: %.2f us, p50: %.2f us\n", ga1, gp1);
        printf("Host on-stream (nvshmemx_barrier_all_on_stream):\n");
        printf("  Global avg: %.2f us, p50: %.2f us\n", ga2, gp2);
        printf("========================================\n");
        free(all_avg1); free(all_avg2); free(all_p50_1); free(all_p50_2);
    }

    // Cleanup
    free(h_latencies); free(lats2);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]); cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end);
    cudaFree(d_latencies);
    cudaStreamDestroy(stream);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
