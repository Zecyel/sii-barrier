// NVSHMEM Barrier: nvshmem_barrier_all() in kernel
// Matches the original test framework's __device__ gpu_barrier() interface.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

struct KernelStats {
    double enter_clk;
    double exit_clk;
    double wait_clk;
    int iter;
    int rank;
};

__device__ void gpu_barrier(int rank, int nranks, volatile int* sync_flag) {
    nvshmem_barrier_all();
    *sync_flag += 1;
}

__global__ void barrier_test_kernel(int rank, int nranks, int num_iters,
                                    KernelStats* stats, int* sync_flag) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int iter = 0; iter < num_iters; iter++) {
        unsigned long long start = clock64();
        gpu_barrier(rank, nranks, sync_flag);
        unsigned long long end = clock64();
        stats[iter].enter_clk = (double)start;
        stats[iter].exit_clk  = (double)end;
        stats[iter].wait_clk  = (double)(end - start);
        stats[iter].iter = iter;
        stats[iter].rank = rank;
    }
}

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 20;
    if (argc > 1) num_iters = atoi(argv[1]);

    MPI_Init(&argc, &argv);
    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = mpi_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));

    // Init NVSHMEM
    nvshmemx_init_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    int npes = nvshmem_n_pes();
    int mype = nvshmem_my_pe();

    if (mype == 0)
        printf("NVSHMEM Barrier (nvshmem_barrier_all in kernel)\n"
               "PEs: %d, Iters: %d\n", npes, num_iters);

    // Allocate stats and sync_flag
    KernelStats* d_stats;
    int* d_sync_flag;
    CHECK_CUDA(cudaMalloc(&d_stats, num_iters * sizeof(KernelStats)));
    CHECK_CUDA(cudaMalloc(&d_sync_flag, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_sync_flag, 0, sizeof(int)));

    // Get clock rate
    int clock_khz;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    double clock_mhz = clock_khz / 1000.0;

    MPI_Barrier(MPI_COMM_WORLD);

    // Warmup
    barrier_test_kernel<<<1, nvshmemx_getattr_npes_node()>>>(mype, npes, warmup, d_stats, d_sync_flag);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemset(d_sync_flag, 0, sizeof(int)));
    MPI_Barrier(MPI_COMM_WORLD);

    // Main test
    barrier_test_kernel<<<1, nvshmemx_getattr_npes_node()>>>(mype, npes, num_iters, d_stats, d_sync_flag);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Verify sync_flag
    int h_flag = 0;
    CHECK_CUDA(cudaMemcpy(&h_flag, d_sync_flag, sizeof(int), cudaMemcpyDeviceToHost));

    // Copy stats
    KernelStats* h_stats = (KernelStats*)malloc(num_iters * sizeof(KernelStats));
    CHECK_CUDA(cudaMemcpy(h_stats, d_stats, num_iters * sizeof(KernelStats), cudaMemcpyDeviceToHost));

    // Compute latencies
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        double us = h_stats[i].wait_clk / clock_mhz;
        lats[i] = us;
        sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double avg = sum / num_iters;
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];

    printf("PE %d: avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us, sync_flag=%d/%d\n",
           mype, avg, mn, p50, p99, h_flag, num_iters);

    // Global stats
    MPI_Barrier(MPI_COMM_WORLD);
    double* all_avg = NULL, *all_p50 = NULL, *all_min = NULL;
    if (mype == 0) {
        all_avg = (double*)malloc(npes * sizeof(double));
        all_p50 = (double*)malloc(npes * sizeof(double));
        all_min = (double*)malloc(npes * sizeof(double));
    }
    MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&mn,  1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (mype == 0) {
        double ga = 0, gm = 1e9, gp = 0;
        for (int i = 0; i < npes; i++) {
            ga += all_avg[i]; gp += all_p50[i];
            if (all_min[i] < gm) gm = all_min[i];
        }
        ga /= npes; gp /= npes;
        printf("========================================\n");
        printf("NVSHMEM Barrier (device-side)\n");
        printf("PEs: %d\n", npes);
        printf("Global avg: %.2f us\n", ga);
        printf("Global min: %.2f us\n", gm);
        printf("Global p50: %.2f us\n", gp);
        printf("========================================\n");
        free(all_avg); free(all_p50); free(all_min);
    }

    free(h_stats); free(lats);
    cudaFree(d_stats); cudaFree(d_sync_flag);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
