// NVSHMEM Barrier: host on-stream (nvshmemx_barrier_all_on_stream)
// Zero-CTA, one API call replaces all custom code.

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

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 20;
    if (argc > 1) num_iters = atoi(argv[1]);

    MPI_Init(&argc, &argv);
    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    // Set GPU before NVSHMEM init
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = mpi_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));

    // Init NVSHMEM with MPI
    nvshmemx_init_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    int npes = nvshmem_n_pes();
    int mype = nvshmem_my_pe();

    if (mype == 0)
        printf("NVSHMEM Barrier (on-stream, Zero-CTA)\nPEs: %d, Iters: %d\n", npes, num_iters);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // Timing events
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
    MPI_Barrier(MPI_COMM_WORLD);

    // Main test
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], stream));
        nvshmemx_barrier_all_on_stream(stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Stats
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us;
        sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double avg = sum / num_iters;
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];

    printf("PE %d: avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           mype, avg, mn, p50, p99);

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
        printf("NVSHMEM Barrier (nvshmemx_barrier_all_on_stream)\n");
        printf("PEs: %d, Zero-CTA\n", npes);
        printf("---\n");
        printf("Global avg: %.2f us\n", ga);
        printf("Global min: %.2f us\n", gm);
        printf("Global p50: %.2f us\n", gp);
        printf("========================================\n");
        free(all_avg); free(all_p50); free(all_min);
    }

    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]); cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end); free(lats);
    cudaStreamDestroy(stream);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
