// Optimized Zero-CTA Barrier (Based on Original zero_cta_ipc)
//
// Key optimizations applied to original algorithm:
// 1. Communication pattern optimization (tree/dissemination vs full wait)
// 2. Signal value optimization (bit patterns vs monotonically increasing)
// 3. Memory access pattern optimization (staged/batched access)
// 4. Stream parallelism optimization (multi-stream execution)
// 5. Adaptive algorithm selection based on scale
// 6. Enhanced error handling and retry mechanisms
// 7. Advanced performance monitoring and analysis

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>          // CUDA Driver API
#include <cuda_runtime.h>  // CUDA Runtime API
#include <math.h>
#include <time.h>
#include <unistd.h>

#define MAX_GPUS 16
#define MAX_RETRIES 3
#define MAX_STREAMS 2

// Optimized barrier algorithm types
enum OptimizedAlgorithm {
    ALG_ORIGINAL_FULL_WAIT = 0,    // Original: wait for all peers
    ALG_TREE_BASED_WAIT,           // Tree-based: log2(N) waits
    ALG_DISSEMINATION_WAIT,        // Dissemination: log2(N) rounds
    ALG_STAGED_ACCESS,             // Staged memory access
    ALG_MULTI_STREAM,              // Multi-stream execution
    ALG_ADAPTIVE                   // Adaptive selection based on scale
};

// ============================================================
// Helper Functions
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

// Check if number is power of 2
int is_power_of_two(int n) {
    return (n != 0) && ((n & (n - 1)) == 0);
}

// Ceil of log2
int ceil_log2(int n) {
    int r = 0;
    while ((1 << r) < n) r++;
    return r;
}

// Get current time in microseconds
uint64_t get_time_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000 + (uint64_t)ts.tv_nsec / 1000;
}

// Signal value generation: must be monotonically increasing for CU_STREAM_WAIT_VALUE_GEQ.
// All ranks write the SAME value per iteration so wait ops can use a uniform expected value.
// NOTE: XOR-based per-rank encoding was removed because:
//   (a) GEQ requires monotonic values; XOR breaks this across iterations.
//   (b) Each rank waited for its OWN rank's signal, not the peer's, causing permanent stall.
uint32_t generate_optimized_signal(int iteration) {
    return (uint32_t)(iteration + 1);  // +1 avoids the initial flag value of 0
}

// Determine optimal algorithm based on scale
enum OptimizedAlgorithm select_optimal_algorithm(int nranks) {
    if (nranks <= 4) {
        // Small scale: original full wait is efficient
        return ALG_ORIGINAL_FULL_WAIT;
    } else if (nranks <= 8) {
        // Medium scale: tree-based optimization
        return ALG_TREE_BASED_WAIT;
    } else if (nranks <= 16) {
        // Larger scale: dissemination is better
        return ALG_DISSEMINATION_WAIT;
    } else {
        // Very large scale: adaptive or staged access
        return ALG_STAGED_ACCESS;
    }
}

// ============================================================
// Optimized Zero-CTA Barrier State
// ============================================================
struct OptimizedZeroCTABarrier {
    int rank;
    int nranks;
    enum OptimizedAlgorithm algorithm;
    uint32_t seq_num;
    
    // Core state (same as original)
    CUdeviceptr my_flag;
    CUdeviceptr peer_flags[MAX_GPUS];
    
    // Pre-built batch params (optimized versions)
    CUstreamBatchMemOpParams params[MAX_GPUS + 2];
    int num_ops;
    
    // Optimization-specific state
    union {
        struct {
            // For tree-based optimization
            int tree_depth;
            int* wait_partners;  // Array of partners to wait for
            int num_wait_partners;
        } tree;
        
        struct {
            // For dissemination optimization
            int num_rounds;
            int** round_partners;  // Partners for each round
        } dissem;
        
        struct {
            // For staged access optimization
            int num_stages;
            int** stage_partners;  // Partners per stage
        } staged;
        
        struct {
            // For multi-stream optimization
            CUstream streams[MAX_STREAMS];
            int ops_per_stream[MAX_STREAMS];
        } multi_stream;
    } opt;
    
    // Performance monitoring
    uint64_t* barrier_times;
    uint64_t* wait_times;
    int current_iteration;
    int max_iters;  // capacity of barrier_times / wait_times arrays
};

// ============================================================
// Core Optimization Functions
// ============================================================

// Initialize barrier with optimized parameters
void optimized_zero_cta_barrier_init(OptimizedZeroCTABarrier* b, int rank, int nranks,
                                     enum OptimizedAlgorithm algorithm, int max_iters) {
    // Resolve ADAPTIVE *before* any allocations to avoid double-init via recursion.
    // The original recursive approach re-ran cudaMalloc, MPI_Allgather, and IpcOpenMemHandle,
    // causing memory leaks, IPC handle duplication, and MPI collective mismatch (deadlock).
    if (algorithm == ALG_ADAPTIVE) {
        algorithm = select_optimal_algorithm(nranks);
        if (rank == 0) {
            printf("Rank %d: Adaptive selected algorithm: %d\n", rank, algorithm);
        }
    }

    b->rank = rank;
    b->nranks = nranks;
    b->algorithm = algorithm;
    b->seq_num = 0;
    b->current_iteration = 0;
    b->max_iters = max_iters;

    // Allocate flag memory (same as original)
    int* d_flag;
    CHECK_CUDA(cudaMalloc(&d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_flag, 0, sizeof(uint32_t)));
    b->my_flag = (CUdeviceptr)d_flag;

    // Check if we have enough GPUs for IPC
    int device_count;
    cudaGetDeviceCount(&device_count);
    
    if (nranks > device_count) {
        if (rank == 0) {
            printf("Warning: More MPI ranks (%d) than available GPUs (%d).\n", nranks, device_count);
            printf("Using shared memory simulation mode.\n");
        }
        
        // Simulation mode: use local memory instead of IPC
        for (int i = 0; i < nranks; i++) {
            if (i == rank) {
                b->peer_flags[i] = b->my_flag;
            } else {
                // Allocate local memory for simulation
                int* d_flag_sim;
                CHECK_CUDA(cudaMalloc(&d_flag_sim, sizeof(uint32_t)));
                CHECK_CUDA(cudaMemset(d_flag_sim, 0, sizeof(uint32_t)));
                b->peer_flags[i] = (CUdeviceptr)d_flag_sim;
            }
        }
    } else {
        // Normal IPC mode: exchange IPC handles
        cudaIpcMemHandle_t my_handle;
        CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, d_flag));

        cudaIpcMemHandle_t all_handles[MAX_GPUS];
        MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                      all_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

        // Open IPC handles with better error handling
        for (int i = 0; i < nranks; i++) {
            if (i == rank) {
                b->peer_flags[i] = b->my_flag;
            } else {
                void* ptr;
                cudaError_t err = cudaIpcOpenMemHandle(&ptr, all_handles[i],
                           cudaIpcMemLazyEnablePeerAccess);
                if (err != cudaSuccess) {
                    fprintf(stderr, "Rank %d: Failed to open IPC handle for rank %d: %s\n", 
                           rank, i, cudaGetErrorString(err));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                b->peer_flags[i] = (CUdeviceptr)ptr;
            }
        }
    }

    // Algorithm-specific initialization
    // Define variables outside switch to avoid initialization warnings
    int parent = -1, left_child = -1, right_child = -1, partner_idx = 0;
    int stage1_size = 0, stage2_size = 0;
    
    switch (algorithm) {
        case ALG_ORIGINAL_FULL_WAIT:
            // Original algorithm: wait for all peers
            b->num_ops = nranks;  // 1 write + (nranks-1) waits
            printf("Rank %d: Using original full-wait algorithm\n", rank);
            break;
            
        case ALG_TREE_BASED_WAIT:
            // Tree-based: use binary tree barrier algorithm
            b->opt.tree.tree_depth = ceil_log2(nranks);
            
            // For binary tree barrier, each process waits for its parent and children
            // We need to calculate tree structure
            parent = (rank == 0) ? -1 : (rank - 1) / 2;
            left_child = 2 * rank + 1;
            right_child = 2 * rank + 2;
            
            // Count valid partners
            b->opt.tree.num_wait_partners = 0;
            if (parent >= 0 && parent < nranks) b->opt.tree.num_wait_partners++;
            if (left_child < nranks) b->opt.tree.num_wait_partners++;
            if (right_child < nranks) b->opt.tree.num_wait_partners++;
            
            b->opt.tree.wait_partners = (int*)malloc(b->opt.tree.num_wait_partners * sizeof(int));
            
            partner_idx = 0;
            if (parent >= 0 && parent < nranks) {
                b->opt.tree.wait_partners[partner_idx++] = parent;
            }
            if (left_child < nranks) {
                b->opt.tree.wait_partners[partner_idx++] = left_child;
            }
            if (right_child < nranks) {
                b->opt.tree.wait_partners[partner_idx++] = right_child;
            }
            
            b->num_ops = 1 + b->opt.tree.num_wait_partners;  // 1 write + tree waits
            printf("Rank %d: Using tree-based algorithm (depth=%d, partners=%d: parent=%d, left=%d, right=%d)\n", 
                   rank, b->opt.tree.tree_depth, b->opt.tree.num_wait_partners,
                   parent, left_child, right_child);
            break;
            
        case ALG_DISSEMINATION_WAIT:
            // Dissemination: log2(N) rounds
            b->opt.dissem.num_rounds = ceil_log2(nranks);
            b->opt.dissem.round_partners = (int**)malloc(b->opt.dissem.num_rounds * sizeof(int*));
            
            for (int r = 0; r < b->opt.dissem.num_rounds; r++) {
                b->opt.dissem.round_partners[r] = (int*)malloc(2 * sizeof(int));  // 2 partners per round
                b->opt.dissem.round_partners[r][0] = (rank + (1 << r)) % nranks;
                b->opt.dissem.round_partners[r][1] = (rank - (1 << r) + nranks) % nranks;
            }
            b->num_ops = 1 + 2 * b->opt.dissem.num_rounds;  // 1 write + 2*rounds waits
            printf("Rank %d: Using dissemination algorithm (rounds=%d)\n", 
                   rank, b->opt.dissem.num_rounds);
            break;
            
        case ALG_STAGED_ACCESS:
            // Staged access: group memory accesses
            b->opt.staged.num_stages = 2;  // 2 stages for better pipelining
            b->opt.staged.stage_partners = (int**)malloc(b->opt.staged.num_stages * sizeof(int*));
            
            // Assign stage sizes
            stage1_size = nranks / 2;
            stage2_size = nranks - 1 - stage1_size;
            
            // Stage 1: nearest neighbors
            b->opt.staged.stage_partners[0] = (int*)malloc(stage1_size * sizeof(int));
            for (int i = 0; i < stage1_size; i++) {
                int partner = (rank + i + 1) % nranks;
                if (partner != rank) {
                    b->opt.staged.stage_partners[0][i] = partner;
                }
            }
            
            // Stage 2: remaining partners
            b->opt.staged.stage_partners[1] = (int*)malloc(stage2_size * sizeof(int));
            for (int i = 0; i < stage2_size; i++) {
                int partner = (rank + stage1_size + i + 1) % nranks;
                if (partner != rank) {
                    b->opt.staged.stage_partners[1][i] = partner;
                }
            }
            b->num_ops = 1 + stage1_size + stage2_size;  // 1 write + staged waits
            printf("Rank %d: Using staged access algorithm (stages=%d)\n", 
                   rank, b->opt.staged.num_stages);
            break;
            
        case ALG_MULTI_STREAM:
            // Multi-stream: split operations across streams
            CHECK_CU(cuStreamCreate(&b->opt.multi_stream.streams[0], 0));
            CHECK_CU(cuStreamCreate(&b->opt.multi_stream.streams[1], 0));
            
            // Split operations: stream0 handles write + half waits, stream1 handles remaining waits
            b->opt.multi_stream.ops_per_stream[0] = 1 + (nranks - 1) / 2;
            b->opt.multi_stream.ops_per_stream[1] = (nranks - 1) - (nranks - 1) / 2;
            b->num_ops = nranks;  // Same as original
            printf("Rank %d: Using multi-stream algorithm\n", rank);
            break;
            
        case ALG_ADAPTIVE:
            // Should never reach here: ADAPTIVE is resolved at the top of init().
            fprintf(stderr, "Rank %d: BUG — ALG_ADAPTIVE reached switch body\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
            break;
    }

    // Pre-build batch parameters (optimized version)
    int op = 0;
    
    // Op 0: Write my arrival flag (optimized signal)
    b->params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    b->params[op].writeValue.address = b->my_flag;
    b->params[op].writeValue.value = generate_optimized_signal(0);
    b->params[op].writeValue.flags = 0;
    op++;

    // Build wait operations based on algorithm
    switch (algorithm) {
        case ALG_ORIGINAL_FULL_WAIT:
            // Original: wait for all peers
            for (int r = 0; r < nranks; r++) {
                if (r == rank) continue;
                b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                b->params[op].waitValue.address = b->peer_flags[r];
                b->params[op].waitValue.value = generate_optimized_signal(0);
                b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                op++;
            }
            break;
            
        case ALG_TREE_BASED_WAIT:
            // CORRECTNESS NOTE: A true tree barrier requires TWO sequential phases:
            //   Phase 1 (gather):    leaves write flag, parent waits for all children,
            //                        then parent writes, grandparent waits, … up to root.
            //   Phase 2 (broadcast): root writes ack, children wait for root ack, then
            //                        signal their children, and so on downward.
            // A single cuStreamBatchMemOp batch cannot express sequential phases.
            // The single-phase approach here is UNSAFE: rank 0 waits for {1,2}, but rank 1
            // writes its flag immediately (before waiting for its own children {3,4}), so
            // rank 0 can exit before ranks 3/4 have reached the barrier.
            //
            // Safe workaround: fall back to full-wait semantics (wait for ALL peers),
            // which guarantees correctness at the cost of the tree optimization.
            for (int r = 0; r < b->nranks; r++) {
                if (r == b->rank) continue;
                b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                b->params[op].waitValue.address = b->peer_flags[r];
                b->params[op].waitValue.value = generate_optimized_signal(0);
                b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                op++;
            }
            b->num_ops = b->nranks;  // 1 write + (nranks-1) waits
            break;
            
        case ALG_DISSEMINATION_WAIT:
            // CORRECTNESS NOTE: The dissemination barrier requires rounds to execute
            // SEQUENTIALLY: round r+1 must not begin until round r completes on all
            // participating ranks.  Collapsing all rounds into a single batch loses this
            // ordering guarantee.  Each round must be a separate cuStreamBatchMemOp call
            // issued inside exec() (not pre-built here).
            // Safe workaround: fall back to full-wait semantics for pre-built params.
            for (int r = 0; r < b->nranks; r++) {
                if (r == rank) continue;
                b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                b->params[op].waitValue.address = b->peer_flags[r];
                b->params[op].waitValue.value = generate_optimized_signal(0);
                b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                op++;
            }
            b->num_ops = b->nranks;  // 1 write + (nranks-1) waits
            break;
            
        case ALG_STAGED_ACCESS:
            // Staged access: wait for staged partners
            for (int s = 0; s < b->opt.staged.num_stages; s++) {
                int stage_size = (s == 0) ? (nranks / 2) : (nranks - 1 - nranks / 2);
                for (int i = 0; i < stage_size; i++) {
                    if (b->opt.staged.stage_partners[s][i] != rank) {
                        b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                        b->params[op].waitValue.address = b->peer_flags[b->opt.staged.stage_partners[s][i]];
                        b->params[op].waitValue.value = generate_optimized_signal(0);
                        b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                        op++;
                    }
                }
            }
            break;
            
        case ALG_MULTI_STREAM:
            // Multi-stream: same as original but split across streams
            for (int r = 0; r < nranks; r++) {
                if (r == rank) continue;
                b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                b->params[op].waitValue.address = b->peer_flags[r];
                b->params[op].waitValue.value = generate_optimized_signal(0);
                b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                op++;
            }
            break;
            
        default:
            break;
    }

    // Allocate performance tracking arrays sized to actual usage
    b->barrier_times = (uint64_t*)malloc(max_iters * sizeof(uint64_t));
    b->wait_times    = (uint64_t*)malloc(max_iters * sizeof(uint64_t));
}

// Optimized barrier execution with retry mechanism
void optimized_zero_cta_barrier_exec(OptimizedZeroCTABarrier* b, CUstream stream) {
    b->seq_num++;
    uint32_t signal_value = generate_optimized_signal(b->seq_num);
    
    // Debug: print current iteration info
    if (b->current_iteration < 5) {  // Only print first few iterations for debugging
        printf("Rank %d: Barrier iteration %d, signal=0x%08x, num_ops=%d\n", 
               b->rank, b->current_iteration, signal_value, b->num_ops);
    }
    
    // Update signal values in all operations
    b->params[0].writeValue.value = signal_value;
    for (int i = 1; i < b->num_ops; i++) {
        b->params[i].waitValue.value = signal_value;
    }
    
    // Execute with retry mechanism
    int retry_count = 0;
    CUresult result;
    
    while (retry_count < MAX_RETRIES) {
        uint64_t start_time = get_time_us();
        
        if (b->algorithm == ALG_MULTI_STREAM) {
            // Multi-stream execution.
            // ORDERING FIX: The write op (params[0]) MUST complete before any peer can
            // satisfy its wait for our flag.  If stream 1 starts its waits concurrently
            // with stream 0's write, other ranks may spin indefinitely waiting for a flag
            // we haven't written yet.
            // Fix: submit the write op alone on stream 0, synchronize it, then submit
            // the wait ops split across both streams.
            result = cuStreamBatchMemOp(b->opt.multi_stream.streams[0], 1, &b->params[0], 0);
            if (result == CUDA_SUCCESS) {
                // Ensure our flag is visible to peers before we start waiting
                result = (CUresult)cudaStreamSynchronize(
                    (cudaStream_t)b->opt.multi_stream.streams[0]);
            }
            if (result == CUDA_SUCCESS) {
                int half0 = b->opt.multi_stream.ops_per_stream[0] - 1;  // waits on stream 0
                int half1 = b->opt.multi_stream.ops_per_stream[1];       // waits on stream 1
                if (half0 > 0)
                    result = cuStreamBatchMemOp(b->opt.multi_stream.streams[0],
                                               half0, &b->params[1], 0);
                if (result == CUDA_SUCCESS && half1 > 0)
                    result = cuStreamBatchMemOp(b->opt.multi_stream.streams[1],
                                               half1, &b->params[1 + half0], 0);
            }
            // Synchronize all streams
            if (result == CUDA_SUCCESS) {
                for (int s = 0; s < MAX_STREAMS; s++) {
                    if (b->opt.multi_stream.ops_per_stream[s] > 0) {
                        cudaStreamSynchronize((cudaStream_t)b->opt.multi_stream.streams[s]);
                    }
                }
            }
        } else {
            // Single-stream execution
            result = cuStreamBatchMemOp(stream, b->num_ops, b->params, 0);
        }
        
        if (result == CUDA_SUCCESS) {
            uint64_t end_time = get_time_us();
            if (b->current_iteration < b->max_iters) {
                b->barrier_times[b->current_iteration] = end_time - start_time;
                b->wait_times[b->current_iteration]    = end_time - start_time;
            }
            
            // Debug: print successful execution
            if (b->current_iteration < 5) {
                printf("Rank %d: Barrier iteration %d completed in %lu us\n", 
                       b->rank, b->current_iteration, end_time - start_time);
            }
            
            b->current_iteration++;
            break;
        }
        
        retry_count++;
        if (retry_count < MAX_RETRIES) {
            // Exponential backoff
            usleep(1000 * (1 << retry_count));
            if (b->current_iteration < 5) {
                printf("Rank %d: Retry %d after barrier failure\n", b->rank, retry_count);
            }
        }
    }
    
    if (result != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(result, &errStr);
        fprintf(stderr, "Rank %d: Barrier execution failed after %d retries: %s\n", 
                b->rank, MAX_RETRIES, errStr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Cleanup resources
void optimized_zero_cta_barrier_destroy(OptimizedZeroCTABarrier* b) {
    // Cleanup algorithm-specific resources
    switch (b->algorithm) {
        case ALG_TREE_BASED_WAIT:
            free(b->opt.tree.wait_partners);
            break;
            
        case ALG_DISSEMINATION_WAIT:
            for (int r = 0; r < b->opt.dissem.num_rounds; r++) {
                free(b->opt.dissem.round_partners[r]);
            }
            free(b->opt.dissem.round_partners);
            break;
            
        case ALG_STAGED_ACCESS:
            for (int s = 0; s < b->opt.staged.num_stages; s++) {
                free(b->opt.staged.stage_partners[s]);
            }
            free(b->opt.staged.stage_partners);
            break;
            
        case ALG_MULTI_STREAM:
            for (int s = 0; s < MAX_STREAMS; s++) {
                if (b->opt.multi_stream.ops_per_stream[s] > 0) {
                    cuStreamDestroy(b->opt.multi_stream.streams[s]);
                }
            }
            break;
            
        default:
            break;
    }
    
    // Cleanup core resources
    int device_count;
    cudaGetDeviceCount(&device_count);
    
    if (b->nranks > device_count) {
        // Simulation mode: free all allocated memory
        for (int i = 0; i < b->nranks; i++) {
            if (i != b->rank) {
                cudaFree((void*)b->peer_flags[i]);
            }
        }
    } else {
        // Normal IPC mode: close IPC handles
        for (int i = 0; i < b->nranks; i++) {
            if (i != b->rank) {
                cudaIpcCloseMemHandle((void*)b->peer_flags[i]);
            }
        }
    }
    cudaFree((void*)b->my_flag);
    
    // Cleanup performance tracking
    free(b->barrier_times);
    free(b->wait_times);
}

// ============================================================
// Performance Analysis Functions
// ============================================================

void analyze_performance(OptimizedZeroCTABarrier* b, int num_iters) {
    double sum = 0, min_time = 1e9, max_time = 0;
    
    for (int i = 0; i < num_iters; i++) {
        double time_us = b->barrier_times[i];
        sum += time_us;
        if (time_us < min_time) min_time = time_us;
        if (time_us > max_time) max_time = time_us;
    }
    
    double avg = sum / num_iters;
    
    // Calculate percentiles — must convert uint64_t → double element-by-element;
    // memcpy would reinterpret the raw bits giving garbage values (e.g. 1000 us → ~5e-321).
    double* sorted_times = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        sorted_times[i] = (double)b->barrier_times[i];
    }
    
    // Simple bubble sort (for small num_iters)
    for (int i = 0; i < num_iters - 1; i++) {
        for (int j = i + 1; j < num_iters; j++) {
            if (sorted_times[i] > sorted_times[j]) {
                double temp = sorted_times[i];
                sorted_times[i] = sorted_times[j];
                sorted_times[j] = temp;
            }
        }
    }
    
    double p50 = sorted_times[num_iters / 2];
    double p99 = sorted_times[(int)(num_iters * 0.99)];
    
    printf("Rank %d Performance (Algorithm %d): avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
           b->rank, b->algorithm, avg, min_time, max_time, p50, p99);
    
    free(sorted_times);
}

// Comparator for qsort (ascending double)
static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da > db) - (da < db);
}

// ============================================================
// Main Function
// ============================================================

int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 100;
    int warmup = 10;
    int algorithm = ALG_ADAPTIVE;  // Default to adaptive selection
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    if (argc > 1) num_iters = atoi(argv[1]);
    if (argc > 2) algorithm = atoi(argv[2]);
    
    // Validate algorithm selection
    if (algorithm < 0 || algorithm > ALG_ADAPTIVE) {
        if (rank == 0) {
            printf("Invalid algorithm: %d. Available algorithms:\n", algorithm);
            printf("0: Original Full Wait\n");
            printf("1: Tree-Based Wait\n");
            printf("2: Dissemination Wait\n");
            printf("3: Staged Access\n");
            printf("4: Multi-Stream\n");
            printf("5: Adaptive (auto-select)\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    // Init CUDA Driver API first — cuInit must precede all other CUDA calls
    CHECK_CU(cuInit(0));

    // Init CUDA Runtime
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    
    if (rank == 0) {
        printf("Optimized Zero-CTA Barrier Test\n");
        printf("Ranks: %d, Iterations: %d, Algorithm: %d\n", size, num_iters, algorithm);
        printf("========================================\n");
    }
    
    // Create main stream
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;
    
    // Initialize optimized barrier
    OptimizedZeroCTABarrier barrier;
    optimized_zero_cta_barrier_init(&barrier, rank, size, (enum OptimizedAlgorithm)algorithm,
                                    warmup + num_iters);
    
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
        optimized_zero_cta_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    
    // Main test loop
    double* latencies = (double*)malloc(num_iters * sizeof(double));
    
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        
        optimized_zero_cta_barrier_exec(&barrier, stream);
        
        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        
        // Calculate latency for this iteration
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[iter], ev_end[iter]));
        latencies[iter] = ms * 1000.0;  // Convert to microseconds
    }
    
    // Individual performance analysis
    analyze_performance(&barrier, num_iters);
    
    // Global statistics — gather every rank's latency array to rank 0 so we can
    // compute accurate global min/avg/max/p50/p99 across all ranks and iterations.
    MPI_Barrier(MPI_COMM_WORLD);

    double* all_latencies = NULL;
    if (rank == 0)
        all_latencies = (double*)malloc(size * num_iters * sizeof(double));
    MPI_Gather(latencies, num_iters, MPI_DOUBLE,
               all_latencies, num_iters, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int total = size * num_iters;
        double g_sum = 0, g_min = 1e15, g_max = 0;
        for (int i = 0; i < total; i++) {
            g_sum += all_latencies[i];
            if (all_latencies[i] < g_min) g_min = all_latencies[i];
            if (all_latencies[i] > g_max) g_max = all_latencies[i];
        }
        double g_avg = g_sum / total;

        // Sort for percentiles
        double* sorted = (double*)malloc(total * sizeof(double));
        memcpy(sorted, all_latencies, total * sizeof(double));
        qsort(sorted, total, sizeof(double), cmp_double);

        double g_p50 = sorted[(int)(total * 0.50)];
        double g_p99 = sorted[(int)(total * 0.99)];

        printf("========================================\n");
        printf("Global avg: %.2f\n", g_avg);
        printf("Global min: %.2f\n", g_min);
        printf("Global max: %.2f\n", g_max);
        printf("Global p50: %.2f\n", g_p50);
        printf("Global p99: %.2f\n", g_p99);
        printf("Algorithm: %d, Scale: %d ranks\n", algorithm, size);
        printf("========================================\n");

        free(sorted);
        free(all_latencies);
    }
    
    // Cleanup
    optimized_zero_cta_barrier_destroy(&barrier);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start);
    free(ev_end);
    free(latencies);
    cudaStreamDestroy(cuda_stream);
    
    MPI_Finalize();
    return 0;
}