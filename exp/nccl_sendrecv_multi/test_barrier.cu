#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <math.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>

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
// File-based cross-node synchronization
// ============================================================

// File-based barrier: each node writes a marker, all poll until all markers exist
void file_barrier(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    char path[512];

    // Write my marker
    snprintf(path, sizeof(path), "%s/.barrier_%s_node%d", shared_dir, tag, node_id);
    FILE* f = fopen(path, "w");
    if (f) { fprintf(f, "1"); fclose(f); }

    // Poll until all nodes have written their markers
    for (int n = 0; n < num_nodes; n++) {
        snprintf(path, sizeof(path), "%s/.barrier_%s_node%d", shared_dir, tag, n);
        while (access(path, F_OK) != 0) {
            usleep(1000);  // 1ms
        }
    }
    usleep(10000);  // 10ms extra for NFS sync
}

// Clean up barrier markers
void file_barrier_cleanup(int node_id, int num_nodes, const char* shared_dir, const char* tag) {
    if (node_id == 0) {
        char path[512];
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.barrier_%s_node%d", shared_dir, tag, n);
            unlink(path);
        }
    }
}

// ============================================================
// Algorithm implementations (unchanged)
// ============================================================

int nccl_barrier_centralized(int rank, int nranks, ncclComm_t comm,
                             cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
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

int nccl_barrier_tree(int rank, int nranks, ncclComm_t comm,
                      cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
    int parent = (rank == 0) ? -1 : (rank - 1) / 2;
    int left_child = 2 * rank + 1;
    int right_child = 2 * rank + 2;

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

int nccl_barrier_tournament(int rank, int nranks, ncclComm_t comm,
                            cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;
    int rounds = (int)(log2((double)nranks));

    int exit_round = rounds;
    for (int r = 0; r < rounds; r++) {
        int mask = 1 << r;
        if ((rank & mask) != 0) {
            int winner = rank & ~mask;
            ncclGroupStart();
            ncclSend(send_buf, 1, ncclInt8, winner, comm, stream);
            ncclGroupEnd();
            cudaStreamSynchronize(stream);
            msg_count++;
            exit_round = r;
            break;
        } else {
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

    if (exit_round < rounds) {
        int mask = 1 << exit_round;
        int winner = rank & ~mask;
        ncclGroupStart();
        ncclRecv(recv_buf, 1, ncclInt8, winner, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count++;
    }

    for (int r = exit_round - 1; r >= 0; r--) {
        int mask = 1 << r;
        int loser = rank | mask;
        if (loser < nranks) {
            ncclGroupStart();
            ncclSend(send_buf, 1, ncclInt8, loser, comm, stream);
            ncclGroupEnd();
            cudaStreamSynchronize(stream);
            msg_count++;
        }
    }
    return msg_count;
}

int nccl_barrier_mcs(int rank, int nranks, ncclComm_t comm,
                     cudaStream_t stream, void* send_buf, void* recv_buf) {
    int msg_count = 0;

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
    if (rank > 0) {
        int parent_4 = (rank - 1) / 4;
        ncclGroupStart();
        ncclSend(send_buf, 1, ncclInt8, parent_4, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count++;
    }

    if (rank > 0) {
        int parent_2 = (rank - 1) / 2;
        ncclGroupStart();
        ncclRecv(recv_buf, 1, ncclInt8, parent_2, comm, stream);
        ncclGroupEnd();
        cudaStreamSynchronize(stream);
        msg_count++;
    }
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

int nccl_barrier_allreduce(int rank, int nranks, ncclComm_t comm,
                           cudaStream_t stream, void* send_buf, void* recv_buf) {
    ncclAllReduce(send_buf, recv_buf, 1, ncclInt8, ncclSum, comm, stream);
    cudaStreamSynchronize(stream);
    return 0;
}

// ============================================================
// Dispatch table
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

int theoretical_msg_count(BarrierAlgo algo, int rank, int nranks) {
    switch (algo) {
        case ALGO_CENTRALIZED:
            return (rank == 0) ? 2 * (nranks - 1) : 2;
        case ALGO_TREE: {
            int cnt = 0;
            int parent = (rank == 0) ? -1 : (rank - 1) / 2;
            int left = 2 * rank + 1, right = 2 * rank + 2;
            if (left < nranks)  cnt += 2;
            if (right < nranks) cnt += 2;
            if (parent >= 0)    cnt += 2;
            return cnt;
        }
        case ALGO_DISSEMINATION:
            return 2 * (int)ceil(log2((double)nranks));
        case ALGO_BUTTERFLY:
            return 2 * (int)(log2((double)nranks));
        case ALGO_TOURNAMENT: {
            int cnt = 0;
            int rounds = (int)(log2((double)nranks));
            for (int r = 0; r < rounds; r++) {
                int mask = 1 << r;
                if ((rank & mask) != 0) { cnt += 2; break; }
                else { int loser = rank | mask; if (loser < nranks) cnt += 2; }
            }
            return cnt;
        }
        case ALGO_MCS: {
            int cnt = 0;
            int fc = 4 * rank + 1;
            for (int c = 0; c < 4; c++) if (fc + c < nranks) cnt++;
            if (rank > 0) cnt++;
            if (rank > 0) cnt++;
            if (2 * rank + 1 < nranks) cnt++;
            if (2 * rank + 2 < nranks) cnt++;
            return cnt;
        }
        case ALGO_ALLREDUCE: return 0;
        default: return 0;
    }
}

int theoretical_total_msgs(BarrierAlgo algo, int nranks) {
    switch (algo) {
        case ALGO_CENTRALIZED:   return 2 * (nranks - 1);
        case ALGO_TREE:          return 2 * (nranks - 1);
        case ALGO_DISSEMINATION: return 2 * nranks * (int)ceil(log2((double)nranks));
        case ALGO_BUTTERFLY:     return 2 * nranks * (int)(log2((double)nranks));
        case ALGO_TOURNAMENT:    return 2 * (nranks - 1);
        case ALGO_MCS:           return 2 * (nranks - 1);
        case ALGO_ALLREDUCE:     return 0;
        default: return 0;
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 10;
    int device_count;
    BarrierAlgo algo = ALGO_DISSEMINATION;

    MPI_Init(&argc, &argv);
    int local_rank, local_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    // ========== Multi-node detection via env vars ==========
    // Set NODE_ID, NUM_NODES, SHARED_DIR for multi-node mode
    // If not set, falls back to single-node MPI mode
    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared    = getenv("SHARED_DIR");

    int node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";
    int multinode = (num_nodes > 1);

    int global_rank = node_id * local_size + local_rank;
    int world_size  = num_nodes * local_size;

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
            if (global_rank == 0) {
                fprintf(stderr, "Unknown algorithm: %s\n", argv[1]);
                fprintf(stderr, "Available: centralized, tree, dissemination, butterfly, tournament, mcs, allreduce\n");
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (argc > 2) num_iters = atoi(argv[2]);

    if (algo == ALGO_BUTTERFLY || algo == ALGO_TOURNAMENT) {
        if ((world_size & (world_size - 1)) != 0) {
            if (global_rank == 0)
                fprintf(stderr, "Error: %s requires N to be a power of 2 (got %d)\n",
                        algo_names[algo], world_size);
            MPI_Finalize();
            return 1;
        }
    }

    // Setup GPU (use local_rank for device assignment)
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int dev = local_rank % device_count;
    checkCudaError(cudaSetDevice(dev), "cudaSetDevice");

    if (global_rank == 0) {
        printf("Algorithm: %s, World: %d (nodes=%d x local=%d), Iterations: %d\n",
               algo_names[algo], world_size, num_nodes, local_size, num_iters);
    }

    // ========== Initialize NCCL ==========
    ncclComm_t comm;
    ncclUniqueId nccl_id;

    if (multinode) {
        // Multi-node: exchange ncclUniqueId via shared filesystem
        char id_path[512];
        snprintf(id_path, sizeof(id_path), "%s/.nccl_unique_id", shared_dir);

        if (global_rank == 0) {
            ncclGetUniqueId(&nccl_id);
            FILE* f = fopen(id_path, "wb");
            if (!f) { fprintf(stderr, "Cannot write %s\n", id_path); MPI_Abort(MPI_COMM_WORLD, 1); }
            fwrite(&nccl_id, sizeof(nccl_id), 1, f);
            fclose(f);
        }

        // File barrier: wait until node 0 has written the ID
        MPI_Barrier(MPI_COMM_WORLD);  // local barrier first
        if (local_rank == 0) {
            file_barrier(node_id, num_nodes, shared_dir, "nccl_init");
        }
        MPI_Barrier(MPI_COMM_WORLD);  // wait for local_rank 0 to finish file barrier

        // All ranks read the ID
        if (global_rank != 0) {
            FILE* f = fopen(id_path, "rb");
            if (!f) { fprintf(stderr, "Rank %d: Cannot read %s\n", global_rank, id_path); MPI_Abort(MPI_COMM_WORLD, 1); }
            fread(&nccl_id, sizeof(nccl_id), 1, f);
            fclose(f);
        }
    } else {
        // Single-node: use MPI broadcast
        if (local_rank == 0) ncclGetUniqueId(&nccl_id);
        MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    checkNcclError(ncclCommInitRank(&comm, world_size, nccl_id, global_rank), "ncclCommInitRank");

    if (global_rank == 0 && multinode) {
        printf("NCCL initialized across %d nodes\n", num_nodes);
    }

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

    // Sync all ranks before test (cross-node aware)
    MPI_Barrier(MPI_COMM_WORLD);
    if (multinode && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "pre_test");
    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        barrier_funcs[algo](global_rank, world_size, comm, stream, d_send_buf, d_recv_buf);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (multinode && local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "post_warmup");
    MPI_Barrier(MPI_COMM_WORLD);

    // ========== Main test ==========
    int total_msgs = 0;
    double* latencies = (double*)malloc(num_iters * sizeof(double));

    for (int iter = 0; iter < num_iters; iter++) {
        checkCudaError(cudaEventRecord(ev_start[iter], stream), "cudaEventRecord");
        int msgs = barrier_funcs[algo](global_rank, world_size, comm, stream, d_send_buf, d_recv_buf);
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

    // Sort for percentiles
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double tmp = latencies[i]; latencies[i] = latencies[j]; latencies[j] = tmp;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    // Per-rank output
    printf("Rank %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us, "
           "msgs/barrier=%d (theoretical=%d)\n",
           global_rank, node_id, dev, avg_wait, min_wait, max_wait, p50, p99,
           total_msgs / num_iters, theoretical_msg_count(algo, global_rank, world_size));

    // ========== Write per-rank stats to shared file (for multi-node aggregation) ==========
    if (multinode) {
        char stat_path[512];
        snprintf(stat_path, sizeof(stat_path), "%s/.stats_rank%d", shared_dir, global_rank);
        FILE* f = fopen(stat_path, "w");
        if (f) {
            fprintf(f, "%.6f %.6f %.6f %.6f %.6f\n", avg_wait, min_wait, max_wait, p50, p99);
            fclose(f);
        }

        // File barrier: wait for all ranks to write
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) file_barrier(node_id, num_nodes, shared_dir, "stats");
        MPI_Barrier(MPI_COMM_WORLD);

        // Global rank 0 aggregates
        if (global_rank == 0) {
            double global_avg = 0, global_min = 1e9, global_max = 0, global_p50 = 0, global_p99 = 0;
            for (int r = 0; r < world_size; r++) {
                snprintf(stat_path, sizeof(stat_path), "%s/.stats_rank%d", shared_dir, r);
                FILE* sf = fopen(stat_path, "r");
                if (sf) {
                    double a, mn, mx, m, n;
                    fscanf(sf, "%lf %lf %lf %lf %lf", &a, &mn, &mx, &m, &n);
                    fclose(sf);
                    global_avg += a;
                    if (mn < global_min) global_min = mn;
                    if (mx > global_max) global_max = mx;
                    global_p50 += m;
                    global_p99 += n;
                    unlink(stat_path);  // cleanup
                }
            }
            global_avg /= world_size;
            global_p50 /= world_size;
            global_p99 /= world_size;

            printf("========================================\n");
            printf("Algorithm:    %s\n", algo_names[algo]);
            printf("World:        %d (nodes=%d x gpus=%d)\n", world_size, num_nodes, local_size);
            printf("Iterations:   %d (warmup: %d)\n", num_iters, warmup);
            printf("Total msgs/barrier (theoretical): %d\n", theoretical_total_msgs(algo, world_size));
            printf("---\n");
            printf("Global avg:   %.2f us\n", global_avg);
            printf("Global min:   %.2f us\n", global_min);
            printf("Global max:   %.2f us\n", global_max);
            printf("Global p50:   %.2f us\n", global_p50);
            printf("Global p99:   %.2f us\n", global_p99);
            printf("========================================\n");

            // Cleanup barrier files
            file_barrier_cleanup(0, num_nodes, shared_dir, "nccl_init");
            file_barrier_cleanup(0, num_nodes, shared_dir, "pre_test");
            file_barrier_cleanup(0, num_nodes, shared_dir, "post_warmup");
            file_barrier_cleanup(0, num_nodes, shared_dir, "stats");
            char id_path[512];
            snprintf(id_path, sizeof(id_path), "%s/.nccl_unique_id", shared_dir);
            unlink(id_path);
        }
    } else {
        // Single-node: use MPI_Gather as before
        MPI_Barrier(MPI_COMM_WORLD);
        double* all_avg = NULL, *all_min = NULL, *all_max = NULL, *all_p50 = NULL, *all_p99 = NULL;
        if (global_rank == 0) {
            all_avg = (double*)malloc(world_size * sizeof(double));
            all_min = (double*)malloc(world_size * sizeof(double));
            all_max = (double*)malloc(world_size * sizeof(double));
            all_p50 = (double*)malloc(world_size * sizeof(double));
            all_p99 = (double*)malloc(world_size * sizeof(double));
        }
        MPI_Gather(&avg_wait, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&min_wait, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&max_wait, 1, MPI_DOUBLE, all_max, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p50,      1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p99,      1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (global_rank == 0) {
            double global_avg = 0, global_min = 1e9, global_max = 0, global_p50 = 0, global_p99 = 0;
            for (int i = 0; i < world_size; i++) {
                global_avg += all_avg[i];
                if (all_min[i] < global_min) global_min = all_min[i];
                if (all_max[i] > global_max) global_max = all_max[i];
                global_p50 += all_p50[i];
                global_p99 += all_p99[i];
            }
            global_avg /= world_size;
            global_p50 /= world_size;
            global_p99 /= world_size;

            printf("========================================\n");
            printf("Algorithm:    %s\n", algo_names[algo]);
            printf("Ranks:        %d\n", world_size);
            printf("Iterations:   %d (warmup: %d)\n", num_iters, warmup);
            printf("Rounds/barrier: %d\n",
                   algo == ALGO_CENTRALIZED ? 2 :
                   algo == ALGO_TREE ? 2 * (int)ceil(log2((double)world_size)) :
                   algo == ALGO_DISSEMINATION ? (int)ceil(log2((double)world_size)) :
                   algo == ALGO_BUTTERFLY ? (int)(log2((double)world_size)) :
                   algo == ALGO_TOURNAMENT ? 2 * (int)(log2((double)world_size)) :
                   algo == ALGO_MCS ? (int)ceil(log2((double)world_size)/log2(4.0))
                                      + (int)ceil(log2((double)world_size)) : -1);
            printf("Total msgs/barrier (all ranks): %d (theoretical: %d)\n",
                   total_msgs / num_iters * world_size,
                   theoretical_total_msgs(algo, world_size));
            printf("---\n");
            printf("Global avg:   %.2f us\n", global_avg);
            printf("Global min:   %.2f us\n", global_min);
            printf("Global max:   %.2f us\n", global_max);
            printf("Global p50:   %.2f us\n", global_p50);
            printf("Global p99:   %.2f us\n", global_p99);
            printf("========================================\n");

            free(all_avg); free(all_min); free(all_max); free(all_p50); free(all_p99);
        }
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
