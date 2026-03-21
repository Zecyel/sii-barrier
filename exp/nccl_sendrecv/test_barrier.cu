#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>

// ============================================================
// Algorithm enum
// ============================================================
enum BarrierAlgo {
    ALGO_CENTRALIZED = 0,
    ALGO_TREE,
    ALGO_DISSEMINATION,
    ALGO_BUTTERFLY,
    ALGO_TOURNAMENT,
    ALGO_MCS,
    ALGO_ALLREDUCE,
    ALGO_COUNT
};

const char* algo_names[] = {
    "centralized",
    "tree",
    "dissemination",
    "butterfly",
    "tournament",
    "mcs",
    "allreduce"
};

// ============================================================
// Helper functions
// ============================================================
void checkCudaError(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void checkNcclError(ncclResult_t res, const char* msg) {
    if (res != ncclSuccess) {
        fprintf(stderr, "NCCL error: %s: %s\n", msg, ncclGetErrorString(res));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ============================================================
// Algorithm 1: Centralized Barrier
// Phase 1: all non-root ranks send to root (rank 0)
// Phase 2: root broadcasts release to all
// Messages: 2(N-1), Rounds: 2
// ============================================================
int nccl_barrier_centralized(int rank, int nranks, ncclComm_t comm,
                             cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;

    // Phase 1: arrive — all ranks send to root, root recvs from all
    ncclGroupStart();
    if (rank == 0) {
        for (int i = 1; i < nranks; i++) {
            ncclRecv(recv_buf, 1, ncclInt8, i, comm, stream);
            msg_count++;
        }
    } else {
        ncclSend(send_buf, 1, ncclInt8, 0, comm, stream);
        msg_count++;
    }
    ncclGroupEnd();
    cudaStreamSynchronize(stream);

    // Phase 2: release — root sends to all, all ranks recv from root
    ncclGroupStart();
    if (rank == 0) {
        for (int i = 1; i < nranks; i++) {
            ncclSend(send_buf, 1, ncclInt8, i, comm, stream);
            msg_count++;
        }
    } else {
        ncclRecv(recv_buf, 1, ncclInt8, 0, comm, stream);
        msg_count++;
    }
    ncclGroupEnd();
    cudaStreamSynchronize(stream);

    return msg_count;
}

// ============================================================
// Algorithm 2: Binary Tree Barrier
// Fan-in: leaves → root (bottom-up)
// Fan-out: root → leaves (top-down)
// parent(i) = (i-1)/2, left(i) = 2i+1, right(i) = 2i+2
// Messages: 2(N-1), Rounds: 2*ceil(log2(N))
// ============================================================
int nccl_barrier_tree(int rank, int nranks, ncclComm_t comm,
                      cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
    int parent = (rank == 0) ? -1 : (rank - 1) / 2;
    int left_child = 2 * rank + 1;
    int right_child = 2 * rank + 2;

    // Fan-in: receive from children, then send to parent
    if (left_child < nranks) {
        ncclGroupStart();
        ncclRecv(recv_buf, 1, ncclInt8, left_child, comm, stream);
        msg_count++;
        if (right_child < nranks) {
            ncclRecv(recv_buf, 1, ncclInt8, right_child, comm, stream);
            msg_count++;
        }
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }
    if (parent >= 0) {
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, parent, comm, stream);
        msg_count++;
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }

    // Fan-out: receive from parent, then send to children
    if (parent >= 0) {
        ncclGroupStart();
        ncclRecv(recv_buf, 1, ncclInt8, parent, comm, stream);
        msg_count++;
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }
    if (left_child < nranks) {
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, left_child, comm, stream);
        msg_count++;
        if (right_child < nranks) {
            ncclSend(send_buf, 1, ncclInt8, right_child, comm, stream);
            msg_count++;
        }
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }

    return msg_count;
}

// ============================================================
// Algorithm 3: Dissemination Barrier
// ceil(log2(N)) rounds, round r: send to (rank+2^r)%N, recv from (rank-2^r+N)%N
// Messages: 2*N*ceil(log2(N)), Rounds: ceil(log2(N))
// Works for any N
// ============================================================
int nccl_barrier_dissemination(int rank, int nranks, ncclComm_t comm,
                               cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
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
        msg_count += 2;
    }
    return msg_count;
}

// ============================================================
// Algorithm 4: Butterfly Barrier
// log2(N) rounds, round r: exchange with rank XOR 2^r
// Messages: 2*N*log2(N), Rounds: log2(N)
// Requires N = power of 2
// ============================================================
int nccl_barrier_butterfly(int rank, int nranks, ncclComm_t comm,
                           cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
    int rounds = (int)(log2((double)nranks));
    for (int r = 0; r < rounds; r++) {
        int partner = rank ^ (1 << r);
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, partner, comm, stream);
        ncclRecv(recv_buf, 1, ncclInt8, partner, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count += 2;
    }
    return msg_count;
}

// ============================================================
// Algorithm 5: Tournament Barrier
// Simulates elimination tournament.
// Fan-in: round r, loser (rank with bit r set) sends to winner (bit r cleared)
// Fan-out: reverse, winner sends release to loser
// Messages: 2(N-1), Rounds: 2*log2(N)
// Requires N = power of 2
// ============================================================
int nccl_barrier_tournament(int rank, int nranks, ncclComm_t comm,
                            cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
    int rounds = (int)(log2((double)nranks));

    // Fan-in: losers send to winners, bottom-up
    int exit_round = rounds;  // track where this rank "lost"
    for (int r = 0; r < rounds; r++) {
        int mask = 1 << r;
        if ((rank & mask) != 0) {
            // Loser: send to winner and exit fan-in
            int winner = rank & ~mask;
            ncclGroupStart();
            ncclSend(send_buf, 1, ncclInt8, winner, comm, stream);
            ncclGroupEnd();
            cudaStreamSynchronize(stream);
            msg_count++;
            exit_round = r;
            break;
        } else {
            // Winner: receive from loser (if loser exists)
            int loser = rank | mask;
            if (loser < nranks) {
                ncclGroupStart();
                ncclRecv(recv_buf, 1, ncclInt8, loser, comm, stream);
                ncclGroupEnd();
                cudaStreamSynchronize(stream);
                msg_count++;
            }
        }
    }

    // Fan-out: winners send release to losers, top-down
    // Start from the round where this rank exited (or top for rank 0)
    for (int r = exit_round - 1; r >= 0; r--) {
        int mask = 1 << r;
        if ((rank & mask) != 0) {
            // Loser: receive release from winner
            int winner = rank & ~mask;
            ncclGroupStart();
            ncclRecv(recv_buf, 1, ncclInt8, winner, comm, stream);
            ncclGroupEnd();
            cudaStreamSynchronize(stream);
            msg_count++;
            // After receiving, continue to release own losers at lower rounds
        } else {
            // Winner: send release to loser
            int loser = rank | mask;
            if (loser < nranks) {
                ncclGroupStart();
                ncclSend(send_buf, 1, ncclInt8, loser, comm, stream);
                ncclGroupEnd();
                cudaStreamSynchronize(stream);
                msg_count++;
            }
        }
    }

    return msg_count;
}

// ============================================================
// Algorithm 6: MCS Tree Barrier (Mellor-Crummey & Scott, 1991)
// Arrive phase: 4-ary tree fan-in (depth = ceil(log4(N)))
//   parent(i) = (i-1)/4, children(i) = {4i+1, 4i+2, 4i+3, 4i+4}
// Release phase: binary tree fan-out (depth = ceil(log2(N)))
//   parent(i) = (i-1)/2, children(i) = {2i+1, 2i+2}
// Messages: 2(N-1), Works for any N
// ============================================================
int nccl_barrier_mcs(int rank, int nranks, ncclComm_t comm,
                     cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;

    // ---- Arrive phase: 4-ary tree fan-in ----
    // Receive from up to 4 children
    int first_child_4 = 4 * rank + 1;
    int num_children_4 = 0;
    for (int c = 0; c < 4; c++) {
        if (first_child_4 + c < nranks) num_children_4++;
    }
    if (num_children_4 > 0) {
        ncclGroupStart();
        for (int c = 0; c < num_children_4; c++) {
            ncclRecv(recv_buf, 1, ncclInt8, first_child_4 + c, comm, stream);
            msg_count++;
        }
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }
    // Send to parent (if not root)
    if (rank > 0) {
        int parent_4 = (rank - 1) / 4;
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, parent_4, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count++;
    }

    // ---- Release phase: binary tree fan-out ----
    // Receive from parent (if not root)
    if (rank > 0) {
        int parent_2 = (rank - 1) / 2;
        ncclGroupStart();
        ncclRecv(recv_buf, 1, ncclInt8, parent_2, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count++;
    }
    // Send to up to 2 children
    int left_2 = 2 * rank + 1;
    int right_2 = 2 * rank + 2;
    int has_left = (left_2 < nranks);
    int has_right = (right_2 < nranks);
    if (has_left) {
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, left_2, comm, stream);
        msg_count++;
        if (has_right) {
            ncclSend(send_buf, 1, ncclInt8, right_2, comm, stream);
            msg_count++;
        }
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
    }

    return msg_count;
}

// ============================================================
// Algorithm 7: NCCL AllReduce Baseline
// Use ncclAllReduce as barrier (standard practice: zero-byte or 1-int reduce)
// Messages: internal to NCCL (ring/tree), Rounds: internal
// ============================================================
int nccl_barrier_allreduce(int rank, int nranks, ncclComm_t comm,
                           cudaStream_t stream, void* send_buf, void* recv_buf) {
    ncclAllReduce(send_buf, recv_buf, 1, ncclInt8, ncclSum, comm, stream);
    cudaStreamSynchronize(stream);
    return 0;  // internal message count unknown
}

// ============================================================
// Unified barrier dispatch
// ============================================================
typedef int (*barrier_fn_t)(int, int, ncclComm_t, cudaStream_t, void*, void*);

barrier_fn_t barrier_funcs[] = {
    nccl_barrier_centralized,
    nccl_barrier_tree,
    nccl_barrier_dissemination,
    nccl_barrier_butterfly,
    nccl_barrier_tournament,
    nccl_barrier_mcs,
    nccl_barrier_allreduce
};

// Theoretical message count per rank per barrier call
int theoretical_msg_count(BarrierAlgo algo, int rank, int nranks) {
    switch (algo) {
        case ALGO_CENTRALIZED:
            return (rank == 0) ? 2 * (nranks - 1) : 2;
        case ALGO_TREE: {
            int cnt = 0;
            int parent = (rank == 0) ? -1 : (rank - 1) / 2;
            int left = 2 * rank + 1, right = 2 * rank + 2;
            if (left < nranks)  cnt += 2;  // recv + send to left child
            if (right < nranks) cnt += 2;  // recv + send to right child
            if (parent >= 0)    cnt += 2;  // send + recv from parent
            return cnt;
        }
        case ALGO_DISSEMINATION:
            return 2 * (int)ceil(log2((double)nranks));
        case ALGO_BUTTERFLY:
            return 2 * (int)(log2((double)nranks));
        case ALGO_TOURNAMENT: {
            // Each non-root rank: 1 send (fan-in) + 1 recv (fan-out) = 2
            // Root (rank 0): log2(N) recvs (fan-in) + log2(N) sends (fan-out)
            // Others vary by level, but total across all ranks = 2(N-1)
            int cnt = 0;
            int rounds = (int)(log2((double)nranks));
            for (int r = 0; r < rounds; r++) {
                int mask = 1 << r;
                if ((rank & mask) != 0) {
                    cnt += 2;  // send in fan-in + recv in fan-out
                    break;
                } else {
                    int loser = rank | mask;
                    if (loser < nranks) cnt += 2;  // recv in fan-in + send in fan-out
                }
            }
            return cnt;
        }
        case ALGO_MCS: {
            int cnt = 0;
            // 4-ary arrive: recv from children + send to parent
            int first_child_4 = 4 * rank + 1;
            for (int c = 0; c < 4; c++)
                if (first_child_4 + c < nranks) cnt++;
            if (rank > 0) cnt++;  // send to parent
            // Binary release: recv from parent + send to children
            if (rank > 0) cnt++;  // recv from parent
            if (2 * rank + 1 < nranks) cnt++;
            if (2 * rank + 2 < nranks) cnt++;
            return cnt;
        }
        case ALGO_ALLREDUCE:
            return 0;  // internal
        default: return 0;
    }
}

// Total messages across all ranks for one barrier
int theoretical_total_msgs(BarrierAlgo algo, int nranks) {
    switch (algo) {
        case ALGO_CENTRALIZED:  return 2 * (nranks - 1);
        case ALGO_TREE:         return 2 * (nranks - 1);
        case ALGO_DISSEMINATION: return 2 * nranks * (int)ceil(log2((double)nranks));
        case ALGO_BUTTERFLY:    return 2 * nranks * (int)(log2((double)nranks));
        case ALGO_TOURNAMENT:   return 2 * (nranks - 1);
        case ALGO_MCS:          return 2 * (nranks - 1);
        case ALGO_ALLREDUCE:    return 0;
        default: return 0;
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 100;
    int warmup = 10;
    int device_count;
    BarrierAlgo algo = ALGO_DISSEMINATION;  // default

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Parse arguments: <algorithm> [num_iters]
    if (argc > 1) {
        bool found = false;
        for (int i = 0; i < ALGO_COUNT; i++) {
            if (strcmp(argv[1], algo_names[i]) == 0) {
                algo = (BarrierAlgo)i;
                found = true;
                break;
            }
        }
        if (!found) {
            if (rank == 0) {
                fprintf(stderr, "Unknown algorithm: %s\n", argv[1]);
                fprintf(stderr, "Available: centralized, tree, dissemination, butterfly, tournament, mcs, allreduce\n");
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (argc > 2) num_iters = atoi(argv[2]);

    // Butterfly and tournament require power of 2
    if (algo == ALGO_BUTTERFLY || algo == ALGO_TOURNAMENT) {
        if ((size & (size - 1)) != 0) {
            if (rank == 0)
                fprintf(stderr, "Error: %s requires N to be a power of 2 (got %d)\n",
                        algo_names[algo], size);
            MPI_Finalize();
            return 1;
        }
    }

    // Setup GPU
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int dev = rank % device_count;
    checkCudaError(cudaSetDevice(dev), "cudaSetDevice");
    if (rank == 0)
        printf("Algorithm: %s, Ranks: %d, Iterations: %d\n", algo_names[algo], size, num_iters);

    // Initialize NCCL
    ncclComm_t comm;
    ncclUniqueId nccl_id;
    if (rank == 0) ncclGetUniqueId(&nccl_id);
    MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    checkNcclError(ncclCommInitRank(&comm, size, nccl_id, rank), "ncclCommInitRank");

    // Create stream and buffers
    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), "cudaStreamCreate");
    void* d_send_buf = NULL;
    void* d_recv_buf = NULL;
    checkCudaError(cudaMalloc(&d_send_buf, sizeof(int)), "cudaMalloc send_buf");
    checkCudaError(cudaMalloc(&d_recv_buf, sizeof(int)), "cudaMalloc recv_buf");

    // Create cuda events for timing
    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        checkCudaError(cudaEventCreate(&ev_start[i]), "cudaEventCreate");
        checkCudaError(cudaEventCreate(&ev_end[i]), "cudaEventCreate");
    }

    // Sync before test
    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        barrier_funcs[algo](rank, size, comm, stream, d_send_buf, d_recv_buf);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ========== Main test ==========
    int total_msgs = 0;
    double* latencies = (double*)malloc(num_iters * sizeof(double));

    for (int iter = 0; iter < num_iters; iter++) {
        checkCudaError(cudaEventRecord(ev_start[iter], stream), "cudaEventRecord");

        int msgs = barrier_funcs[algo](rank, size, comm, stream, d_send_buf, d_recv_buf);
        total_msgs += msgs;

        checkCudaError(cudaEventRecord(ev_end[iter], stream), "cudaEventRecord");
        checkCudaError(cudaStreamSynchronize(stream), "cudaStreamSync");
    }

    // ========== Collect statistics ==========
    double sum_wait = 0.0, min_wait = 1e9, max_wait = 0.0;
    for (int iter = 0; iter < num_iters; iter++) {
        float elapsed_ms = 0.0f;
        checkCudaError(cudaEventElapsedTime(&elapsed_ms, ev_start[iter], ev_end[iter]),
                       "cudaEventElapsedTime");
        double wait_us = (double)elapsed_ms * 1000.0;
        latencies[iter] = wait_us;
        sum_wait += wait_us;
        if (wait_us < min_wait) min_wait = wait_us;
        if (wait_us > max_wait) max_wait = wait_us;
    }
    double avg_wait = sum_wait / num_iters;

    // Sort latencies for percentile computation
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double tmp = latencies[i]; latencies[i] = latencies[j]; latencies[j] = tmp;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    // Print per-rank summary
    printf("Rank %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us, "
           "msgs/barrier=%d (theoretical=%d)\n",
           rank, avg_wait, min_wait, max_wait, p50, p99,
           total_msgs / num_iters, theoretical_msg_count(algo, rank, size));

    // Global statistics (rank 0 collects)
    MPI_Barrier(MPI_COMM_WORLD);
    double* all_avg = NULL;
    double* all_min = NULL;
    double* all_max = NULL;
    double* all_p50 = NULL;
    double* all_p99 = NULL;
    if (rank == 0) {
        all_avg = (double*)malloc(size * sizeof(double));
        all_min = (double*)malloc(size * sizeof(double));
        all_max = (double*)malloc(size * sizeof(double));
        all_p50 = (double*)malloc(size * sizeof(double));
        all_p99 = (double*)malloc(size * sizeof(double));
    }
    MPI_Gather(&avg_wait, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&min_wait, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&max_wait, 1, MPI_DOUBLE, all_max, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p50,      1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p99,      1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double global_avg = 0, global_min = 1e9, global_max = 0, global_p50 = 0, global_p99 = 0;
        for (int i = 0; i < size; i++) {
            global_avg += all_avg[i];
            if (all_min[i] < global_min) global_min = all_min[i];
            if (all_max[i] > global_max) global_max = all_max[i];
            global_p50 += all_p50[i];
            global_p99 += all_p99[i];
        }
        global_avg /= size;
        global_p50 /= size;
        global_p99 /= size;

        printf("========================================\n");
        printf("Algorithm:    %s\n", algo_names[algo]);
        printf("Ranks:        %d\n", size);
        printf("Iterations:   %d (warmup: %d)\n", num_iters, warmup);
        printf("Rounds/barrier: %d\n",
               algo == ALGO_CENTRALIZED ? 2 :
               algo == ALGO_TREE ? 2 * (int)ceil(log2((double)size)) :
               algo == ALGO_DISSEMINATION ? (int)ceil(log2((double)size)) :
               algo == ALGO_BUTTERFLY ? (int)(log2((double)size)) :
               algo == ALGO_TOURNAMENT ? 2 * (int)(log2((double)size)) :
               algo == ALGO_MCS ? (int)ceil(log2((double)size)/log2(4.0))
                                  + (int)ceil(log2((double)size)) : -1);
        printf("Total msgs/barrier (all ranks): %d (theoretical: %d)\n",
               total_msgs / num_iters * size,  // approximate (root's count * size not exact for asymmetric)
               theoretical_total_msgs(algo, size));
        printf("---\n");
        printf("Global avg:   %.2f us\n", global_avg);
        printf("Global min:   %.2f us\n", global_min);
        printf("Global max:   %.2f us\n", global_max);
        printf("Global p50:   %.2f us\n", global_p50);
        printf("Global p99:   %.2f us\n", global_p99);
        printf("========================================\n");

        free(all_avg); free(all_min); free(all_max); free(all_p50); free(all_p99);
    }

    // Clean up
    free(latencies);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start);
    free(ev_end);
    cudaFree(d_send_buf);
    cudaFree(d_recv_buf);
    cudaStreamDestroy(stream);
    ncclCommDestroy(comm);
    MPI_Finalize();
    return 0;
}
