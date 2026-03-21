#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>

//GPU barrier function to be implemented by the user
// rank: current rank, 
// total number of ranks
// sync_flag: a GPU-CPU synchronization flag
__device__ void gpu_barrier(int rank, int nranks, volatile int* sync_flag) {
        *sync_flag += 1; // Increment the sync flag to signal that this rank has reached the barrier
}

// kernel statistics structure to record timing and other info for each barrier iteration
struct KernelStats {
    double enter_time_us;   // time entering the barrier (in microseconds)
    double exit_time_us;    // time exiting the barrier
    double wait_time_us;    // wait time (exit_time - enter_time)
    int iter;               // iteration count
    int rank;               // current rank
    int magic_number;       // magic number for correctness verification
};

// test kernel: each rank's single thread executes multiple barriers, recording entry and exit times
__global__ void barrier_test_kernel(int rank, int nranks, int num_iters, 
                                    KernelStats* stats, int* sync_flag) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid != 0) return; // we only use one thread (thread 0) to execute the barrier
    for (int iter = 0; iter < num_iters; iter++) {
        // entering time
        unsigned long long start_clock = clock64();
        // convert to microseconds
        double enter_time = (double)start_clock / (double)1000.0; 
        // call user-implemented GPU barrier
        gpu_barrier(rank, nranks, sync_flag);
        // record exit time
        unsigned long long end_clock = clock64();
        double exit_time = (double)end_clock / (double)1000.0;
        // save statistics (one record per iteration)
        //int idx = iter * nranks + rank;
        stats[iter].enter_time_us = enter_time;
        stats[iter].exit_time_us = exit_time;
        stats[iter].wait_time_us = exit_time - enter_time;
        stats[iter].iter = iter;
        stats[iter].rank = rank;
    }
}
// helper function: check CUDA errors
void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 10;        // default iteration count
    int warmup = 2;            // warm-up iterations
    int device_count;          // number of CUDA devices
    MPI_Init(&argc, &argv);    // MPI initialization
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // get current rank
    MPI_Comm_size(MPI_COMM_WORLD, &size);  // get total number of ranks
    // check CUDA devices
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // each rank binds to a GPU
    int dev = rank % device_count;
    checkCudaError(cudaSetDevice(dev), "cudaSetDevice");
    printf("Rank %d using GPU %d\n", rank, dev);
    // allocate host memory for gathering synchronization flags on all ranks
    int *all_sync_flags = (int*)malloc(size * sizeof(int));
    // allocate host memory for this rank's synchronization flag
    int *my_sync_flag = (int*)malloc(sizeof(int));
    // parse arguments
    if (argc > 1) num_iters = atoi(argv[1]);
    // allocate host memory for statistics
    int stats_per_rank = num_iters;
    KernelStats* h_stats = (KernelStats*)malloc(stats_per_rank * sizeof(KernelStats));
    KernelStats* d_stats = NULL;
    int* d_sync_flag = NULL;  
    // allocate device memory for statistics and synchronization flag
    size_t stats_bytes = stats_per_rank * sizeof(KernelStats);
    checkCudaError(cudaMalloc(&d_stats, stats_bytes), "cudaMalloc d_stats");
    checkCudaError(cudaMalloc(&d_sync_flag, sizeof(int)), "cudaMalloc d_sync_flag");
    checkCudaError(cudaMemset(d_sync_flag, 0, sizeof(int)), "cudaMemset d_sync_flag");

    // global synchronization before starting the test by calling MPI_Barrier
    MPI_Barrier(MPI_COMM_WORLD);

    // warm-up: run several iterations of the kernel without collecting data
    for (int i = 0; i < warmup; i++) {
        barrier_test_kernel<<<1, 1>>>(rank, size, 1, d_stats, d_sync_flag);
        checkCudaError(cudaDeviceSynchronize(), "warmup kernel");
    }
     checkCudaError(cudaMemset(d_sync_flag, 0, sizeof(int)), "cudaMemset d_sync_flag"); 
    // start test. launch kernel with num_iters iterations, the kernel will loop internally
    barrier_test_kernel<<<1, 1>>>(rank, size, num_iters, d_stats, d_sync_flag);
    // synchronize to ensure kernel completion before copying data back
    checkCudaError(cudaDeviceSynchronize(), "barrier_test_kernel");
    checkCudaError(cudaMemcpy(my_sync_flag, d_sync_flag, sizeof(int), cudaMemcpyDeviceToHost), 
                   "cudaMemcpy stats");

    // gather synchronization flags from all ranks to rank 0 for verification. 
    // This is to check if all ranks have reached the barrier the expected number of times (num_iters)
    MPI_Gather(my_sync_flag, 1, MPI_INT, all_sync_flags, 1, MPI_INT, 0, MPI_COMM_WORLD);
    for (int i = 0; i < size; i++) {
        if(all_sync_flags[i] != num_iters) {
            printf("Fatal Error: different sync flag value from rank %d: expected %d, got %d\n", 
                    i, num_iters, all_sync_flags[i]);
        } 
    }

    // copy kernel stats back to host
    checkCudaError(cudaMemcpy(h_stats, d_stats, stats_bytes, cudaMemcpyDeviceToHost), 
                   "cudaMemcpy stats");
    // print information for each iteration
    for (int iter = 0; iter < num_iters; iter++) {
        int idx = iter * size + rank;
        double wait_time = h_stats[iter].exit_time_us - h_stats[iter].enter_time_us;
        printf("[Iter %d] Rank %d entered barrier at %.2f us, exited at %.2f us, waited %.2f us\n",
               iter, rank, h_stats[iter].enter_time_us, h_stats[iter].exit_time_us, wait_time);
    }
    // average wait time for each rank
    double sum_wait = 0.0, min_wait = 1e9, max_wait = 0.0;
    for (int iter = 0; iter < num_iters; iter++) {
        int idx = iter * size + rank;
        double wait = h_stats[iter].exit_time_us - h_stats[iter].enter_time_us;
        sum_wait += wait;
        if (wait < min_wait) min_wait = wait;
        if (wait > max_wait) max_wait = wait;
    }
    double avg_wait = sum_wait / num_iters;
    printf("Rank %d: avg wait = %.2f us, min = %.2f us, max = %.2f us\n",
           rank, avg_wait, min_wait, max_wait);
    // global synchronization, then have rank 0 collect the average wait times from all ranks and print the global average
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        double global_avg = 0.0;
        double* recv_buf = (double*)malloc(size * sizeof(double));
        MPI_Gather(&avg_wait, 1, MPI_DOUBLE, recv_buf, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int i = 0; i < size; i++) global_avg += recv_buf[i];
        global_avg /= size;
        printf("========================================\n");
        printf("Global average wait time across all ranks: %.2f us\n", global_avg);
        printf("========================================\n");
        free(recv_buf);
    } else {
        MPI_Gather(&avg_wait, 1, MPI_DOUBLE, NULL, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    // clean up
    free(h_stats);
    cudaFree(d_stats);
    cudaFree(d_sync_flag);
    MPI_Finalize();
    return 0;
}