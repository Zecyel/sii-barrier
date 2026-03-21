// 实时网络拓扑感知系统
// 支持动态GPU拓扑变化检测和自适应通信优化

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <unistd.h>
#include <pthread.h>

#define MAX_GPUS 64
#define MAX_NODES 128
#define TOPOLOGY_UPDATE_INTERVAL 1000  // 1秒更新间隔

// 拓扑信息结构体
typedef struct {
    int node_id;
    int gpu_count;
    int gpu_ids[MAX_GPUS];
    float bandwidth_matrix[MAX_GPUS][MAX_GPUS];  // GPU间带宽
    int latency_matrix[MAX_GPUS][MAX_GPUS];     // GPU间延迟(us)
    int nvlink_connections[MAX_GPUS][MAX_GPUS];  // NVLink连接数
    uint64_t last_update_time;
} NodeTopology;

// 全局拓扑信息
typedef struct {
    int total_nodes;
    int total_gpus;
    NodeTopology nodes[MAX_NODES];
    int cross_node_bandwidth[MAX_NODES][MAX_NODES];  // 节点间带宽
    int cross_node_latency[MAX_NODES][MAX_NODES];    // 节点间延迟
    int optimal_communication_pattern;  // 最优通信模式
    uint64_t topology_version;          // 拓扑版本号
} GlobalTopology;

// 实时监控器
typedef struct {
    pthread_t monitor_thread;
    int running;
    int update_interval_ms;
    GlobalTopology* current_topology;
} TopologyMonitor;

// ============================================================
// 带宽和延迟测量函数
// ============================================================

// 测量GPU间带宽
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

// 测量GPU间延迟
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
    
    // 测量小数据包延迟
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

// 检测NVLink连接
int detect_nvlink_connection(int gpu1, int gpu2) {
    // 简化版：通过CUDA API检测NVLink状态
    int can_access;
    cudaDeviceCanAccessPeer(&can_access, gpu1, gpu2);
    
    if (can_access) {
        // 尝试启用P2P访问
        cudaSetDevice(gpu1);
        cudaDeviceEnablePeerAccess(gpu2, 0);
        
        // 测量带宽判断是否为NVLink
        float bandwidth = measure_gpu_bandwidth(gpu1, gpu2, 1024*1024);
        
        if (bandwidth > 50.0) {  // 假设NVLink带宽 > 50GB/s
            return 1;  // 存在NVLink连接
        }
    }
    
    return 0;  // 无NVLink或带宽较低
}

// ============================================================
// 拓扑发现算法
// ============================================================

// 发现本地节点拓扑
void discover_local_topology(NodeTopology* topology, int node_id) {
    topology->node_id = node_id;
    
    // 获取GPU数量
    cudaGetDeviceCount(&topology->gpu_count);
    
    printf("Node %d: Discovering %d GPUs\n", node_id, topology->gpu_count);
    
    // 测量GPU间性能
    for (int i = 0; i < topology->gpu_count; i++) {
        topology->gpu_ids[i] = i;
        
        for (int j = 0; j < topology->gpu_count; j++) {
            if (i == j) {
                topology->bandwidth_matrix[i][j] = 0;
                topology->latency_matrix[i][j] = 0;
                topology->nvlink_connections[i][j] = 0;
            } else {
                // 测量带宽和延迟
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

// 交换节点间拓扑信息
void exchange_cross_node_info(GlobalTopology* topology, int my_node_id, int my_rank) {
    // 收集所有节点的基本信息
    int node_gpu_count[MAX_NODES];
    MPI_Allgather(&topology->nodes[my_node_id].gpu_count, 1, MPI_INT,
                  node_gpu_count, 1, MPI_INT, MPI_COMM_WORLD);
    
    // 测量节点间延迟（简化版：使用MPI Ping-Pong）
    if (my_rank == 0) {
        for (int dst_node = 0; dst_node < topology->total_nodes; dst_node++) {
            if (dst_node != my_node_id) {
                // MPI Ping-Pong测量延迟
                double start_time = MPI_Wtime();
                
                for (int i = 0; i < 10; i++) {
                    MPI_Sendrecv(NULL, 0, MPI_BYTE, dst_node, 0,
                                 NULL, 0, MPI_BYTE, dst_node, 0,
                                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
                
                double end_time = MPI_Wtime();
                double avg_latency = (end_time - start_time) * 1000000.0 / 20.0;  // us
                
                topology->cross_node_latency[my_node_id][dst_node] = (int)avg_latency;
                
                // 估计带宽（基于网络类型）
                if (avg_latency < 10.0) {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 100;  // 100Gbps
                } else if (avg_latency < 50.0) {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 40;   // 40Gbps
                } else {
                    topology->cross_node_bandwidth[my_node_id][dst_node] = 10;   // 10Gbps
                }
                
                printf("Node %d -> Node %d: Latency=%.1f us, BW=%d Gbps\n",
                       my_node_id, dst_node, avg_latency, 
                       topology->cross_node_bandwidth[my_node_id][dst_node]);
            }
        }
    }
    
    // 广播拓扑信息
    MPI_Bcast(&topology->cross_node_latency[my_node_id][0], MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&topology->cross_node_bandwidth[my_node_id][0], MAX_NODES, MPI_INT, 0, MPI_COMM_WORLD);
}

// ============================================================
// 拓扑分析算法
// ============================================================

// 分析通信模式
int analyze_communication_pattern(GlobalTopology* topology) {
    // 分析整体拓扑特征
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
    
    // 基于拓扑特征选择最优通信模式
    if (total_nvlink_pairs > total_gpus * 0.8) {
        // 高NVLink连接度：使用All-to-All通信
        return 1;  // ALL_TO_ALL
    } else if (topology->total_nodes == 1) {
        // 单节点：使用节点内优化通信
        return 2;  // INTRA_NODE_OPTIMIZED
    } else if (topology->total_nodes <= 4) {
        // 小规模多节点：使用树形通信
        return 3;  // TREE_BASED
    } else {
        // 大规模：使用传播式通信
        return 4;  // DISSEMINATION
    }
}

// 生成最优通信伙伴映射
void generate_optimal_partner_mapping(GlobalTopology* topology, int* partner_map) {
    // 简化版：基于延迟和带宽选择最优伙伴
    for (int src_gpu = 0; src_gpu < topology->total_gpus; src_gpu++) {
        int best_partner = -1;
        float best_score = -1.0;
        
        for (int dst_gpu = 0; dst_gpu < topology->total_gpus; dst_gpu++) {
            if (src_gpu == dst_gpu) continue;
            
            // 计算通信得分（带宽/延迟）
            float bandwidth = 0.0;
            float latency = 1.0;
            
            // 这里需要更复杂的逻辑来计算跨节点通信的带宽和延迟
            // 简化版：优先选择同节点GPU
            if (/* 同节点 */) {
                bandwidth = topology->nodes[src_node].bandwidth_matrix[src_gpu][dst_gpu];
                latency = topology->nodes[src_node].latency_matrix[src_gpu][dst_gpu];
            } else {
                bandwidth = topology->cross_node_bandwidth[src_node][dst_node];
                latency = topology->cross_node_latency[src_node][dst_node];
            }
            
            float score = bandwidth / (latency + 0.1);  // 避免除零
            
            if (score > best_score) {
                best_score = score;
                best_partner = dst_gpu;
            }
        }
        
        partner_map[src_gpu] = best_partner;
    }
}

// ============================================================
// 实时监控线程
// ============================================================

void* topology_monitor_thread(void* arg) {
    TopologyMonitor* monitor = (TopologyMonitor*)arg;
    
    while (monitor->running) {
        // 周期性检查拓扑变化
        int topology_changed = 0;
        
        // 检查GPU可用性变化
        int current_gpu_count;
        cudaGetDeviceCount(&current_gpu_count);
        
        if (current_gpu_count != monitor->current_topology->nodes[0].gpu_count) {
            printf("Topology change detected: GPU count changed from %d to %d\n",
                   monitor->current_topology->nodes[0].gpu_count, current_gpu_count);
            topology_changed = 1;
        }
        
        // 检查性能变化（简化版：随机抽样测量）
        if (!topology_changed) {
            // 随机选择一对GPU测量性能
            int gpu1 = rand() % current_gpu_count;
            int gpu2 = rand() % current_gpu_count;
            if (gpu1 != gpu2) {
                float current_bw = measure_gpu_bandwidth(gpu1, gpu2, 1024*1024);
                float previous_bw = monitor->current_topology->nodes[0].bandwidth_matrix[gpu1][gpu2];
                
                // 如果带宽变化超过20%，认为拓扑变化
                if (fabs(current_bw - previous_bw) / previous_bw > 0.2) {
                    printf("Topology change detected: BW changed from %.1f to %.1f GB/s\n",
                           previous_bw/1000.0, current_bw/1000.0);
                    topology_changed = 1;
                }
            }
        }
        
        if (topology_changed) {
            // 重新发现拓扑
            discover_local_topology(&monitor->current_topology->nodes[0], 0);
            monitor->current_topology->topology_version++;
            
            // 重新分析通信模式
            monitor->current_topology->optimal_communication_pattern = 
                analyze_communication_pattern(monitor->current_topology);
            
            printf("Topology updated to version %lu, new pattern: %d\n",
                   monitor->current_topology->topology_version,
                   monitor->current_topology->optimal_communication_pattern);
        }
        
        // 休眠指定间隔
        usleep(monitor->update_interval_ms * 1000);
    }
    
    return NULL;
}

// ============================================================
// 主函数和API
// ============================================================

// 初始化拓扑系统
GlobalTopology* topology_system_init(int my_node_id, int my_rank, int total_nodes) {
    GlobalTopology* topology = (GlobalTopology*)malloc(sizeof(GlobalTopology));
    
    topology->total_nodes = total_nodes;
    topology->total_gpus = 0;
    topology->topology_version = 0;
    
    // 发现本地拓扑
    discover_local_topology(&topology->nodes[my_node_id], my_node_id);
    
    // 交换跨节点信息
    exchange_cross_node_info(topology, my_node_id, my_rank);
    
    // 分析最优通信模式
    topology->optimal_communication_pattern = analyze_communication_pattern(topology);
    
    topology->topology_version++;
    
    return topology;
}

// 启动实时监控
TopologyMonitor* start_topology_monitoring(GlobalTopology* topology, int interval_ms) {
    TopologyMonitor* monitor = (TopologyMonitor*)malloc(sizeof(TopologyMonitor));
    
    monitor->current_topology = topology;
    monitor->update_interval_ms = interval_ms;
    monitor->running = 1;
    
    // 创建监控线程
    pthread_create(&monitor->monitor_thread, NULL, topology_monitor_thread, monitor);
    
    return monitor;
}

// 停止监控
void stop_topology_monitoring(TopologyMonitor* monitor) {
    monitor->running = 0;
    pthread_join(monitor->monitor_thread, NULL);
    free(monitor);
}

// 获取当前拓扑版本
uint64_t get_topology_version(GlobalTopology* topology) {
    return topology->topology_version;
}

// 获取最优通信模式
int get_optimal_communication_pattern(GlobalTopology* topology) {
    return topology->optimal_communication_pattern;
}

// 主测试函数
int main(int argc, char* argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    printf("Starting Real-time Topology Awareness System\n");
    printf("Total MPI ranks: %d\n", size);
    
    // 初始化拓扑系统
    GlobalTopology* topology = topology_system_init(0, rank, size);
    
    // 启动实时监控
    TopologyMonitor* monitor = start_topology_monitoring(topology, TOPOLOGY_UPDATE_INTERVAL);
    
    // 主循环（模拟应用程序运行）
    for (int i = 0; i < 10; i++) {
        printf("Iteration %d: Topology version %lu, Pattern %d\n",
               i, get_topology_version(topology), 
               get_optimal_communication_pattern(topology));
        
        sleep(2);  // 模拟计算工作
        
        // 这里可以集成屏障或其他通信原语，使用当前拓扑信息
    }
    
    // 清理
    stop_topology_monitoring(monitor);
    free(topology);
    
    MPI_Finalize();
    return 0;
}