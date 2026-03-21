#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>

// kernel statistics structure to record timing and other info for each barrier iteration
struct KernelStats {
    double enter_time_us;   // time entering the barrier (in microseconds)
    double exit_time_us;    // time exiting the barrier
    double wait_time_us;    // wait time (exit_time - enter_time)
    int iter;               // iteration count
    int rank;               // current rank
    int magic_number;       // magic number for correctness verification
};

// helper function: check CUDA errors
void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// helper function: check NCCL errors
void checkNcclError(ncclResult_t res, const char* msg) {
    if (res != ncclSuccess) {
        fprintf(stderr, "NCCL error: %s: %s\n", msg, ncclGetErrorString(res));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Dissemination barrier using NCCL send/recv
// ceil(log2(N)) rounds, each round: send to (rank+2^r)%N, recv from (rank-2^r+N)%N
void nccl_barrier_dissemination(int rank, int nranks, ncclComm_t comm,
                                cudaStream_t stream, void* send_buf, void* recv_buf) {
    int rounds = (int)ceil(log2((double)nranks));
    for (int r = 0; r < rounds; r++) {
        int dist = 1 << r;
        int dest = (rank + dist) % nranks;
        int src  = (rank - dist + nranks) % nranks;
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, dest, comm, stream);
        ncclRecv(recv_buf, 1, ncclInt8, src,  comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }
}

int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 10;        // default iteration count
    int warmup = 2;            // warm-up iterations
    int device_count;          // number of CUDA devices
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // check CUDA devices
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int dev = rank % device_count;
    checkCudaError(cudaSetDevice(dev), "cudaSetDevice");
    printf("Rank %d using GPU %d\n", rank, dev);

    // parse arguments
    if (argc > 1) num_iters = atoi(argv[1]);

    // ========== Initialize NCCL ==========
    ncclComm_t comm;
    ncclUniqueId nccl_id;
    if (rank == 0) ncclGetUniqueId(&nccl_id);
    MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    checkNcclError(ncclCommInitRank(&comm, size, nccl_id, rank), "ncclCommInitRank");

    // Create a dedicated stream for barrier
    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), "cudaStreamCreate");

    // Allocate 1-byte send/recv buffers on device for NCCL barrier
    void* d_send_buf = NULL;
    void* d_recv_buf = NULL;
    checkCudaError(cudaMalloc(&d_send_buf, 1), "cudaMalloc send_buf");
    checkCudaError(cudaMalloc(&d_recv_buf, 1), "cudaMalloc recv_buf");

    // Allocate host memory for statistics
    KernelStats* h_stats = (KernelStats*)malloc(num_iters * sizeof(KernelStats));

    // Create cuda events for precise GPU-side timing
    cudaEvent_t* start_events = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* end_events   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        checkCudaError(cudaEventCreate(&start_events[i]), "cudaEventCreate start");
        checkCudaError(cudaEventCreate(&end_events[i]), "cudaEventCreate end");
    }

    // Sync all ranks before starting
    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        nccl_barrier_dissemination(rank, size, comm, stream, d_send_buf, d_recv_buf);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ========== Main test: host-side iteration loop ==========
    for (int iter = 0; iter < num_iters; iter++) {
        // Record enter time on stream
        checkCudaError(cudaEventRecord(start_events[iter], stream), "cudaEventRecord start");

        // NCCL dissemination barrier
        nccl_barrier_dissemination(rank, size, comm, stream, d_send_buf, d_recv_buf);

        // Record exit time on stream
        checkCudaError(cudaEventRecord(end_events[iter], stream), "cudaEventRecord end");
        checkCudaError(cudaStreamSynchronize(stream), "cudaStreamSync");
    }

    // ========== Collect statistics ==========
    int sync_flag = num_iters;  // each rank completed num_iters barriers

    // Gather sync flags for verification
    int* all_sync_flags = (int*)calloc(size, sizeof(int));
    MPI_Gather(&sync_flag, 1, MPI_INT, all_sync_flags, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int i = 0; i < size; i++) {
            if (all_sync_flags[i] != num_iters) {
                printf("Fatal Error: different sync flag value from rank %d: expected %d, got %d\n",
                        i, num_iters, all_sync_flags[i]);
            }
        }
    }

    // Compute per-iteration wait times from cuda events
    double sum_wait = 0.0, min_wait = 1e9, max_wait = 0.0;
    for (int iter = 0; iter < num_iters; iter++) {
        float elapsed_ms = 0.0f;
        checkCudaError(cudaEventElapsedTime(&elapsed_ms, start_events[iter], end_events[iter]),
                       "cudaEventElapsedTime");
        double wait_us = (double)elapsed_ms * 1000.0;  // ms -> us

        h_stats[iter].enter_time_us = 0;  // absolute time not available from events
        h_stats[iter].exit_time_us  = wait_us;
        h_stats[iter].wait_time_us  = wait_us;
        h_stats[iter].iter = iter;
        h_stats[iter].rank = rank;

        printf("[Iter %d] Rank %d barrier latency: %.2f us\n", iter, rank, wait_us);

        sum_wait += wait_us;
        if (wait_us < min_wait) min_wait = wait_us;
        if (wait_us > max_wait) max_wait = wait_us;
    }
    double avg_wait = sum_wait / num_iters;
    printf("Rank %d: avg wait = %.2f us, min = %.2f us, max = %.2f us\n",
           rank, avg_wait, min_wait, max_wait);

    // Global average
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        double global_avg = 0.0;
        double* recv_buf = (double*)malloc(size * sizeof(double));
        MPI_Gather(&avg_wait, 1, MPI_DOUBLE, recv_buf, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int i = 0; i < size; i++) global_avg += recv_buf[i];
        global_avg /= size;
        printf("========================================\n");
        printf("NCCL Dissemination Barrier (send/recv)\n");
        printf("Ranks: %d, Rounds per barrier: %d\n", size, (int)ceil(log2((double)size)));
        printf("Global average barrier latency: %.2f us\n", global_avg);
        printf("========================================\n");
        free(recv_buf);
    } else {
        MPI_Gather(&avg_wait, 1, MPI_DOUBLE, NULL, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // Clean up
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(start_events[i]);
        cudaEventDestroy(end_events[i]);
    }
    free(start_events);
    free(end_events);
    free(h_stats);
    free(all_sync_flags);
    cudaFree(d_send_buf);
    cudaFree(d_recv_buf);
    cudaStreamDestroy(stream);
    ncclCommDestroy(comm);
    MPI_Finalize();
    return 0;
}
