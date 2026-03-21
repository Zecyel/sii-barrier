#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>

// GPU barrier function: spin-wait on peer flags via CUDA IPC
// rank: current rank
// nranks: total number of ranks
// sync_flag: this rank's local flag (also used for CPU-side verification)
// peer_flags: array of pointers to all ranks' sync_flags (via IPC)
__device__ void gpu_barrier(int rank, int nranks, volatile int* sync_flag,
                            volatile int** peer_flags) {
    // Signal arrival: increment local flag
    *sync_flag += 1;
    __threadfence_system();  // ensure write is visible to other GPUs via NVLink

    // Current iteration count (what we expect all peers to reach)
    int expected = *sync_flag;

    // Spin-wait until all peers have reached this iteration
    for (int r = 0; r < nranks; r++) {
        if (r == rank) continue;
        while (*(peer_flags[r]) < expected) {
            // busy wait
        }
    }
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
                                    KernelStats* stats, int* sync_flag,
                                    volatile int** peer_flags) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid != 0) return; // we only use one thread (thread 0) to execute the barrier
    for (int iter = 0; iter < num_iters; iter++) {
        // entering time
        unsigned long long start_clock = clock64();
        // convert to microseconds (clock64 returns cycles, divide by 1000 as approximate)
        double enter_time = (double)start_clock / (double)1000.0;
        // call user-implemented GPU barrier
        gpu_barrier(rank, nranks, sync_flag, peer_flags);
        // record exit time
        unsigned long long end_clock = clock64();
        double exit_time = (double)end_clock / (double)1000.0;
        // save statistics (one record per iteration)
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

    // parse arguments
    if (argc > 1) num_iters = atoi(argv[1]);

    // allocate host memory for gathering synchronization flags on all ranks
    int *all_sync_flags = (int*)calloc(size, sizeof(int));
    int *my_sync_flag = (int*)calloc(1, sizeof(int));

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

    // ========== IPC setup: share d_sync_flag across all ranks ==========

    // Get IPC handle for this rank's d_sync_flag
    cudaIpcMemHandle_t my_handle;
    checkCudaError(cudaIpcGetMemHandle(&my_handle, d_sync_flag), "cudaIpcGetMemHandle");

    // Exchange IPC handles with all ranks
    cudaIpcMemHandle_t* all_handles = (cudaIpcMemHandle_t*)malloc(size * sizeof(cudaIpcMemHandle_t));
    MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    // Open peer IPC handles to get device-accessible pointers
    volatile int** h_peer_flags = (volatile int**)malloc(size * sizeof(int*));
    for (int i = 0; i < size; i++) {
        if (i == rank) {
            // Use local pointer for self
            h_peer_flags[i] = (volatile int*)d_sync_flag;
        } else {
            // Open peer's memory
            void* ptr = NULL;
            checkCudaError(cudaIpcOpenMemHandle(&ptr, all_handles[i],
                           cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
            h_peer_flags[i] = (volatile int*)ptr;
        }
    }

    // Copy the pointer array to device memory
    volatile int** d_peer_flags = NULL;
    checkCudaError(cudaMalloc(&d_peer_flags, size * sizeof(int*)), "cudaMalloc d_peer_flags");
    checkCudaError(cudaMemcpy((void*)d_peer_flags, h_peer_flags, size * sizeof(int*),
                   cudaMemcpyHostToDevice), "cudaMemcpy d_peer_flags");

    // ========== End IPC setup ==========

    // global synchronization before starting the test
    MPI_Barrier(MPI_COMM_WORLD);

    // warm-up: run several iterations of the kernel without collecting data
    for (int i = 0; i < warmup; i++) {
        barrier_test_kernel<<<1, 1>>>(rank, size, 1, d_stats, d_sync_flag, d_peer_flags);
        checkCudaError(cudaDeviceSynchronize(), "warmup kernel");
        MPI_Barrier(MPI_COMM_WORLD);  // sync between warmup iterations
    }
    checkCudaError(cudaMemset(d_sync_flag, 0, sizeof(int)), "cudaMemset d_sync_flag");
    MPI_Barrier(MPI_COMM_WORLD);  // ensure all ranks reset before main test

    // start test. launch kernel with num_iters iterations, the kernel will loop internally
    barrier_test_kernel<<<1, 1>>>(rank, size, num_iters, d_stats, d_sync_flag, d_peer_flags);
    // synchronize to ensure kernel completion before copying data back
    checkCudaError(cudaDeviceSynchronize(), "barrier_test_kernel");
    checkCudaError(cudaMemcpy(my_sync_flag, d_sync_flag, sizeof(int), cudaMemcpyDeviceToHost),
                   "cudaMemcpy sync_flag");

    // gather synchronization flags from all ranks to rank 0 for verification
    MPI_Gather(my_sync_flag, 1, MPI_INT, all_sync_flags, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int i = 0; i < size; i++) {
            if (all_sync_flags[i] != num_iters) {
                printf("Fatal Error: different sync flag value from rank %d: expected %d, got %d\n",
                        i, num_iters, all_sync_flags[i]);
            }
        }
    }

    // copy kernel stats back to host
    checkCudaError(cudaMemcpy(h_stats, d_stats, stats_bytes, cudaMemcpyDeviceToHost),
                   "cudaMemcpy stats");
    // print information for each iteration
    for (int iter = 0; iter < num_iters; iter++) {
        double wait_time = h_stats[iter].exit_time_us - h_stats[iter].enter_time_us;
        printf("[Iter %d] Rank %d entered barrier at %.2f us, exited at %.2f us, waited %.2f us\n",
               iter, rank, h_stats[iter].enter_time_us, h_stats[iter].exit_time_us, wait_time);
    }
    // average wait time for each rank
    double sum_wait = 0.0, min_wait = 1e9, max_wait = 0.0;
    for (int iter = 0; iter < num_iters; iter++) {
        double wait = h_stats[iter].exit_time_us - h_stats[iter].enter_time_us;
        sum_wait += wait;
        if (wait < min_wait) min_wait = wait;
        if (wait > max_wait) max_wait = wait;
    }
    double avg_wait = sum_wait / num_iters;
    printf("Rank %d: avg wait = %.2f us, min = %.2f us, max = %.2f us\n",
           rank, avg_wait, min_wait, max_wait);

    // global synchronization, then have rank 0 collect avg wait times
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

    // clean up IPC handles
    for (int i = 0; i < size; i++) {
        if (i != rank) {
            cudaIpcCloseMemHandle((void*)h_peer_flags[i]);
        }
    }
    free(h_peer_flags);
    free(all_handles);

    // clean up
    free(h_stats);
    free(all_sync_flags);
    free(my_sync_flag);
    cudaFree(d_stats);
    cudaFree((void*)d_peer_flags);
    cudaFree(d_sync_flag);
    MPI_Finalize();
    return 0;
}
