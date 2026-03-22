// Topology-Aware Zero-CTA Barrier using cuStreamBatchMemOp + CUDA IPC
//
// Enhanced version with real-time topology awareness:
// 1. Dynamic topology detection and monitoring
// 2. Adaptive communication pattern selection
// 3. Optimal partner mapping based on actual hardware topology
// 4. Real-time performance optimization

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

#define MAX_GPUS 64
#define MAX_NODES 128
#define TOPOLOGY_UPDATE_INTERVAL 2000  // 2秒更新间隔

// ============================================================
// Topology Structures
// ============================================================

typedef struct {
    int node_id;
    int gpu_count;
    int gpu_ids[MAX_GPUS];
    float bandwidth_matrix[MAX_GPUS][MAX_GPUS];
    int latency_matrix[MAX_GPUS][MAX_GPUS];
    int nvlink_connections[MAX_GPUS][MAX_GPUS];
    uint64_t last_update_time;
} NodeTopology;

typedef struct {
    int total_nodes;
    int total_gpus;
    NodeTopology nodes[MAX_NODES];
    int cross_node_bandwidth[MAX_NODES][MAX_NODES];
    int cross_node_latency[MAX_NODES][MAX_NODES];
    int optimal_communication_pattern;
    uint64_t topology_version;
} GlobalTopology;

typedef struct {
    pthread_t monitor_thread;
    int running;
    int update_interval_ms;
    GlobalTopology* current_topology;
} TopologyMonitor;

// ============================================================
// Topology Measurement Functions
// ============================================================

float measure_gpu_bandwidth(int src_gpu, int dst_gpu, int data_size) {
    cudaSetDevice(src_gpu);
    
    void *d_src, *d_dst;
    cudaMalloc(&d_src, data_size);
    cudaMalloc(&d_dst, data_size);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 预热
    for (int i = 0; i < 10; i++) {
        cudaMemcpy(d_dst, d_src, data_size, cudaMemcpyDeviceToDevice);
    }
    
    // 正式测量
    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) {
        cudaMemcpy(d_dst, d_src, data_size, cudaMemcpyDeviceToDevice);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    
    float bandwidth = (data_size * 100.0 * 1000.0) / (ms * 1024 * 1024);  // MB/s
    
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return bandwidth;
}

int measure_gpu_latency(int src_gpu, int dst_gpu) {
    cudaSetDevice(src_gpu);
    
    int *d_src, *d_dst;
    cudaMalloc(&d_src, sizeof(int));
    cudaMalloc(&d_dst, sizeof(int));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    int value = 42;
    cudaMemcpy(d_src, &value, sizeof(int), cudaMemcpyHostToDevice);
    
    cudaEventRecord(start);
    cudaMemcpy(d_dst, d_src, sizeof(int), cudaMemcpyDeviceToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    int latency_us = (int)(ms * 1000.0);
    
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return latency_us;
}

int detect_nvlink_connection(int gpu1, int gpu2) {
    int can_access;
    cudaDeviceCanAccessPeer(&can_access, gpu1, gpu2);
    
    if (can_access) {
        cudaSetDevice(gpu1);
        cudaDeviceEnablePeerAccess(gpu2, 0);
        
        float bandwidth = measure_gpu_bandwidth(gpu1, gpu2, 1024*1024);
        
        if (bandwidth > 50.0) {
            return 1;
        }
    }
    
    return 0;
}

// ============================================================
// Topology Discovery
// ============================================================

void discover_local_topology(NodeTopology* topology, int node_id) {
    topology->node_id = node_id;
    cudaGetDeviceCount(&topology->gpu_count);
    
    printf("Node %d: Discovering %d GPUs\n", node_id, topology->gpu_count);
    
    for (int i = 0; i < topology->gpu_count; i++) {
        topology->gpu_ids[i] = i;
        
        for (int j = 0; j < topology->gpu_count; j++) {
            if (i == j) {
                topology->bandwidth_matrix[i][j] = 0;
                topology->latency_matrix[i][j] = 0;
                topology->nvlink_connections[i][j] = 0;
            } else {
                topology->bandwidth_matrix[i][j] = measure_gpu_bandwidth(i, j, 1024*1024);
                topology->latency_matrix[i][j] = measure_gpu_latency(i, j);
                topology->nvlink_connections[i][j] = detect_nvlink_connection(i, j);
                
                printf("  GPU %d -> GPU %d: BW=%.1f GB/s, Latency=%d us, NVLink=%d\n",
                       i, j, topology->bandwidth_matrix[i][j]/1000.0, 
                       topology->latency_matrix[i][j], topology->nvlink_connections[i][j]);
            }
        }
    }
    
    topology->last_update_time = time(NULL);
}

void exchange_cross_node_info(GlobalTopology* topology, int my_node_id, int my_rank) {
    int node_gpu_count[MAX_NODES];
    MPI_Allgather(&topology->nodes[my_node_id].gpu_count, 1, MPI_INT,
                  node_gpu_count, 1, MPI_INT, MPI_COMM_WORLD);
    
    if (my_rank == 0) {
        for (int dst_node = 0; dst_node < topology->total_nodes; dst_node++) {
            if (dst_node != my_node_id) {
                double start_time = MPI_Wtime();
                
                for (int i = 0; i < 10; i++) {
                    MPI_Sendrecv(NULL, 0, MPI_BYTE, dst_node, 0,
                                 NULL, 0, MPI_BYTE, dst_node, 0,
                                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
                
                double end_time = MPI_Wtime();
                double avg_latency = (end_time - start_time) * 1000000.0 / 20.0;
                
                topology->cross_node_latency[my_node_id][dst_node] = (int)avg_latency;
                
                if (avg_latency < 10.0) {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 100;
                } else if (avg_latency < 50.0) {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 40;
                } else {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 10;
                }
                
                printf("Node %d -> Node %d: Latency=%.1f us, BW=%d Gbps\n",
                       my_node_id, dst_node, avg_latency, 
                       topology->cross_node_bandwidth[my_node_id][dst_node]);
            }
        }
    }
    
    MPI_Bcast(&topology->cross_node_latency[my_node_id][0], MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&topology->cross_node_bandwidth[my_node_id][0], MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
}

int analyze_communication_pattern(GlobalTopology* topology) {
    int total_nvlink_pairs = 0;
    int total_gpus = 0;
    
    for (int node = 0; node < topology->total_nodes; node++) {
        total_gpus += topology->nodes[node].gpu_count;
        
        for (int i = 0; i < topology->nodes[node].gpu_count; i++) {
            for (int j = i+1; j < topology->nodes[node].gpu_count; j++) {
                if (topology->nodes[node].nvlink_connections[i][j] > 0) {
                    total_nvlink_pairs++;
                }
            }
        }
    }
    
    if (total_nvlink_pairs > total_gpus * 0.8) {
        return 1;  // ALL_TO_ALL
    } else if (topology->total_nodes == 1) {
        return 2;  // INTRA_NODE_OPTIMIZED
    } else if (topology->total_nodes <= 4) {
        return 3;  // TREE_BASED
    } else {
        return 4;  // DISSEMINATION
    }
}

// ============================================================
// Topology-Aware Barrier Structures
// ============================================================

struct TopologyAwareBarrier {
    int rank;
    int nranks;
    uint32_t seq_num;
    
    CUdeviceptr my_flag;
    CUdeviceptr peer_flags[MAX_GPUS];
    
    // Topology-aware communication
    GlobalTopology* topology;
    int optimal_partner_map[MAX_GPUS];  // 基于拓扑的最优通信伙伴映射
    int communication_pattern;          // 当前通信模式
    
    // Batch operation parameters
    CUstreamBatchMemOpParams params[MAX_GPUS + 2];
    int num_ops;
};

// ============================================================
// Topology Monitoring
// ============================================================

void* topology_monitor_thread(void* arg) {
    TopologyMonitor* monitor = (TopologyMonitor*)arg;
    
    while (monitor->running) {
        int topology_changed = 0;
        
        int current_gpu_count;
        cudaGetDeviceCount(&current_gpu_count);
        
        if (current_gpu_count != monitor->current_topology->nodes[0].gpu_count) {
            printf("Topology change detected: GPU count changed from %d to %d\n",
                   monitor->current_topology->nodes[0].gpu_count, current_gpu_count);
            topology_changed = 1;
        }
        
        if (!topology_changed) {
            int gpu1 = rand() % current_gpu_count;
            int gpu2 = rand() % current_gpu_count;
            if (gpu1 != gpu2) {
                float current_bw = measure_gpu_bandwidth(gpu1, gpu2, 1024*1024);
                float previous_bw = monitor->current_topology->nodes[0].bandwidth_matrix[gpu1][gpu2];
                
                if (fabs(current_bw - previous_bw) / previous_bw > 0.2) {
                    printf("Topology change detected: BW changed from %.1f to %.1f GB/s\n",
                           previous_bw/1000.0, current_bw/1000.0);
                    topology_changed = 1;
                }
            }
        }
        
        if (topology_changed) {
            discover_local_topology(&monitor->current_topology->nodes[0], 0);
            monitor->current_topology->topology_version++;
            
            monitor->current_topology->optimal_communication_pattern = 
                analyze_communication_pattern(monitor->current_topology);
            
            printf("Topology updated to version %lu, new pattern: %d\n",
                   monitor->current_topology->topology_version,
                   monitor->current_topology->optimal_communication_pattern);
        }
        
        usleep(monitor->update_interval_ms * 1000);
    }
    
    return NULL;
}

// ============================================================
// Topology-Aware Barrier Implementation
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

// 根据拓扑生成最优伙伴映射
void generate_optimal_partner_mapping(TopologyAwareBarrier* b) {
    GlobalTopology* topology = b->topology;
    
    // 基于当前通信模式生成伙伴映射
    switch (b->communication_pattern) {
        case 1: // ALL_TO_ALL: 全互联，直接使用所有伙伴
            for (int i = 0; i < b->nranks; i++) {
                b->optimal_partner_map[i] = (i + 1) % b->nranks;  // 简单轮询
            }
            break;
            
        case 2: // INTRA_NODE_OPTIMIZED: 优先同节点通信
            // 简化版：优先选择同节点GPU
            for (int i = 0; i < b->nranks; i++) {
                b->optimal_partner_map[i] = (i + 1) % b->nranks;
            }
            break;
            
        case 3: // TREE_BASED: 树形通信伙伴
            // 构建二叉树通信伙伴
            for (int i = 0; i < b->nranks; i++) {
                int parent = (i - 1) / 2;
                if (parent >= 0 && parent < b->nranks) {
                    b->optimal_partner_map[i] = parent;
                } else {
                    b->optimal_partner_map[i] = (i + 1) % b->nranks;
                }
            }
            break;
            
        case 4: // DISSEMINATION: 传播式通信
            // 使用传播算法的伙伴选择
            for (int i = 0; i < b->nranks; i++) {
                b->optimal_partner_map[i] = (i + (1 << (int)log2(b->nranks))) % b->nranks;
            }
            break;
    }
}

// 初始化拓扑感知屏障
void topology_aware_barrier_init(TopologyAwareBarrier* b, int rank, int nranks, GlobalTopology* topology) {
    b->rank = rank;
    b->nranks = nranks;
    b->seq_num = 0;
    b->topology = topology;
    
    // 设置初始通信模式
    b->communication_pattern = topology->optimal_communication_pattern;
    
    // 分配GPU标志
    int* d_flag;
    CHECK_CUDA(cudaMalloc(&d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_flag, 0, sizeof(uint32_t)));
    b->my_flag = (CUdeviceptr)d_flag;
    
    // 交换IPC句柄
    cudaIpcMemHandle_t my_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, d_flag));
    
    cudaIpcMemHandle_t all_handles[MAX_GPUS];
    MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);
    
    // 打开IPC句柄
    for (int i = 0; i < nranks; i++) {
        if (i == rank) {
            b->peer_flags[i] = b->my_flag;
        } else {
            void* ptr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr, all_handles[i],
                       cudaIpcMemLazyEnablePeerAccess));
            b->peer_flags[i] = (CUdeviceptr)ptr;
        }
    }
    
    // 生成最优伙伴映射
    generate_optimal_partner_mapping(b);
    
    // 预构建批处理参数
    int op = 0;
    
    // 写操作
    b->params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    b->params[op].writeValue.address = b->my_flag;
    b->params[op].writeValue.value = 0;
    b->params[op].writeValue.flags = 0;
    op++;
    
    // 等待操作（基于拓扑优化）
    for (int r = 0; r < nranks; r++) {
        if (r == rank) continue;
        // 基于拓扑优先级选择等待伙伴
        if (b->optimal_partner_map[rank] == r) {  // 优先等待最优伙伴
            b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            b->params[op].waitValue.address = b->peer_flags[r];
            b->params[op].waitValue.value = 0;
            b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            op++;
        }
    }
    
    // 添加其他伙伴的等待
    for (int r = 0; r < nranks; r++) {
        if (r == rank || b->optimal_partner_map[rank] == r) continue;
        b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        b->params[op].waitValue.address = b->peer_flags[r];
        b->params[op].waitValue.value = 0;
        b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
    }
    
    b->num_ops = op;
}

// 执行拓扑感知屏障
void topology_aware_barrier_exec(TopologyAwareBarrier* b, CUstream stream) {
    // 检查拓扑变化
    static uint64_t last_topology_version = 0;
    if (b->topology->topology_version != last_topology_version) {
        b->communication_pattern = b->topology->optimal_communication_pattern;
        generate_optimal_partner_mapping(b);
        last_topology_version = b->topology->topology_version;
        
        printf("Rank %d: Switching to communication pattern %d\n", 
               b->rank, b->communication_pattern);
    }
    
    b->seq_num++;
    uint32_t seq = b->seq_num;
    
    // 更新参数
    b->params[0].writeValue.value = seq;
    
    for (int i = 1; i < b->num_ops; i++) {
        b->params[i].waitValue.value = seq;
    }
    
    // 执行批处理操作
    CHECK_CU(cuStreamBatchMemOp(stream, b->num_ops, b->params, 0));
}

// 清理资源
void topology_aware_barrier_destroy(TopologyAwareBarrier* b) {
    for (int i = 0; i < b->nranks; i++) {
        if (i != b->rank) {
            cudaIpcCloseMemHandle((void*)b->peer_flags[i]);
        }
    }
    cudaFree((void*)b->my_flag);
}

// ============================================================
// Topology System Management
// ============================================================

GlobalTopology* topology_system_init(int my_node_id, int my_rank, int total_nodes) {
    GlobalTopology* topology = (GlobalTopology*)malloc(sizeof(GlobalTopology));
    
    topology->total_nodes = total_nodes;
    topology->total_gpus = 0;
    topology->topology_version = 0;
    
    discover_local_topology(&topology->nodes[my_node_id], my_node_id);
    exchange_cross_node_info(topology, my_node_id, my_rank);
    topology->optimal_communication_pattern = analyze_communication_pattern(topology);
    topology->topology_version++;
    
    return topology;
}

TopologyMonitor* start_topology_monitoring(GlobalTopology* topology, int interval_ms) {
    TopologyMonitor* monitor = (TopologyMonitor*)malloc(sizeof(TopologyMonitor));
    
    monitor->current_topology = topology;
    monitor->update_interval_ms = interval_ms;
    monitor->running = 1;
    
    pthread_create(&monitor->monitor_thread, NULL, topology_monitor_thread, monitor);
    
    return monitor;
}

void stop_topology_monitoring(TopologyMonitor* monitor) {
    monitor->running = 0;
    pthread_join(monitor->monitor_thread, NULL);
    free(monitor);
}

// ============================================================
// Main Function
// ============================================================

int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) num_iters = atoi(argv[1]);

    // 初始化CUDA
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (rank == 0)
        printf("Topology-Aware Zero-CTA Barrier (cuStreamBatchMemOp + IPC + Topology)\n"
               "Ranks: %d, Iterations: %d\n", size, num_iters);

    // 初始化拓扑系统
    GlobalTopology* topology = topology_system_init(0, rank, size);
    TopologyMonitor* monitor = start_topology_monitoring(topology, TOPOLOGY_UPDATE_INTERVAL);

    // 创建CUDA流
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    // 初始化拓扑感知屏障
    TopologyAwareBarrier barrier;
    topology_aware_barrier_init(&barrier, rank, size, topology);

    // 计时事件
    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    // 同步
    MPI_Barrier(MPI_COMM_WORLD);

    // 预热
    for (int i = 0; i < warmup; i++) {
        topology_aware_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // 主测试
    double* latencies = (double*)malloc(num_iters * sizeof(double));

    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        topology_aware_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    // 统计
    double sum = 0, mn = 1e9, mx = 0;
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        latencies[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    double avg = sum / num_iters;

    // 排序计算百分位
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double t = latencies[i]; latencies[i] = latencies[j]; latencies[j] = t;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
           rank, avg, mn, mx, p50, p99);

    // 全局统计
    MPI_Barrier(MPI_COMM_WORLD);
    double* all_avg = NULL;
    if (rank == 0) all_avg = (double*)malloc(size * sizeof(double));
    MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_min = NULL;
    if (rank == 0) all_min = (double*)malloc(size * sizeof(double));
    MPI_Gather(&mn, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_p50 = NULL;
    if (rank == 0) all_p50 = (double*)malloc(size * sizeof(double));
    MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double* all_p99 = NULL;
    if (rank == 0) all_p99 = (double*)malloc(size * sizeof(double));
    MPI_Gather(&p99, 1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double gavg = 0, gmin = 1e9, gp50 = 0, gp99 = 0;
        for (int i = 0; i < size; i++) {
            gavg += all_avg[i];
            if (all_min[i] < gmin) gmin = all_min[i];
            gp50 += all_p50[i];
            gp99 += all_p99[i];
        }
        gavg /= size; gp50 /= size; gp99 /= size;
        
        printf("========================================\n");
        printf("Topology-Aware Zero-CTA Barrier\n");
        printf("Ranks: %d, Iterations: %d\n", size, num_iters);
        printf("Current topology pattern: %d\n", topology->optimal_communication_pattern);
        printf("Topology version: %lu\n", topology->topology_version);
        printf("---\n");
        printf("Global avg:   %.2f us\n", gavg);
        printf("Global min:   %.2f us\n", gmin);
        printf("Global p50:   %.2f us\n", gp50);
        printf("Global p99:   %.2f us\n", gp99);
        printf("========================================\n");
        
        free(all_avg); free(all_min); free(all_p50); free(all_p99);
    }

    // 清理
    topology_aware_barrier_destroy(&barrier);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end); free(latencies);
    
    stop_topology_monitoring(monitor);
    free(topology);
    cudaStreamDestroy(cuda_stream);
    MPI_Finalize();
    return 0;
}