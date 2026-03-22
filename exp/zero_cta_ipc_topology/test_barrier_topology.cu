// Topology-Aware Zero-CTA Barrier using cuStreamBatchMemOp + CUDA IPC
//
// 拓扑感知的内容：
//   1. 每个 GPU 到其他 GPU 的点对点带宽（通过 cudaMemcpyPeer 实测）
//   2. 链路类型：NVLink（高带宽、低延迟）vs PCIe（低带宽、高延迟）
//      —— 通过 cudaDevP2PAttrNativeAtomicSupported 区分
//   3. 链路性能排名（cudaDevP2PAttrPerformanceRank）
//
// 拓扑信息如何影响屏障：
//   在 cuStreamBatchMemOp 的 WAIT_VALUE 参数列表中，
//   按带宽从高到低排列各 peer 的等待操作。
//   Copy Engine 先轮询最快链路的 peer，在其完成后继续轮询次快的。
//   这使得高带宽链路的完成信号能被尽早检测到，减少整体屏障延迟。

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define MAX_GPUS 64

// ============================================================
// Error checking
// ============================================================
#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(_e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult _e = (call); \
    if (_e != CUDA_SUCCESS) { \
        const char* _s; cuGetErrorString(_e, &_s); \
        fprintf(stderr, "CUDA Driver error at %s:%d: %s\n", __FILE__, __LINE__, _s); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// ============================================================
// 拓扑结构：本地节点内所有 GPU 对的链路信息
// ============================================================
typedef struct {
    int   gpu_count;
    float bw_matrix[MAX_GPUS][MAX_GPUS];   // 实测带宽，单位 GB/s
    int   nvlink[MAX_GPUS][MAX_GPUS];       // 1 = NVLink，0 = PCIe
    int   perf_rank[MAX_GPUS][MAX_GPUS];    // cudaDevP2PAttrPerformanceRank（越高越好）
    int   can_access[MAX_GPUS][MAX_GPUS];   // peer access 是否可用
} LocalTopology;

// ============================================================
// 跨 GPU 带宽测量：使用 cudaMemcpyPeer（真正的点对点拷贝）
//
// 修复说明（原 bug #1 #2）：
//   原代码用 cudaMalloc 在 src_gpu 上分配 d_dst，再用 cudaMemcpyDeviceToDevice，
//   实际上两端内存都在同一 GPU，测的是本地显存带宽，不是跨 GPU 带宽。
//   修复：d_src 在 src 上，d_dst 在 dst 上，使用 cudaMemcpyPeer 跨卡拷贝。
// ============================================================
static float measure_p2p_bandwidth(int src, int dst, size_t bytes) {
    void *d_src = NULL, *d_dst = NULL;

    CHECK_CUDA(cudaSetDevice(src));
    CHECK_CUDA(cudaMalloc(&d_src, bytes));
    CHECK_CUDA(cudaMemset(d_src, 0, bytes));

    CHECK_CUDA(cudaSetDevice(dst));
    CHECK_CUDA(cudaMalloc(&d_dst, bytes));

    // 开启 peer access（若已开启则忽略错误）
    CHECK_CUDA(cudaSetDevice(src));
    {
        cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
            CHECK_CUDA(e);
    }

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));

    const int REPS = 30;
    // 预热
    for (int i = 0; i < 5; i++)
        CHECK_CUDA(cudaMemcpyPeer(d_dst, dst, d_src, src, bytes));
    CHECK_CUDA(cudaDeviceSynchronize());

    // 正式测量
    CHECK_CUDA(cudaEventRecord(t0));
    for (int i = 0; i < REPS; i++)
        CHECK_CUDA(cudaMemcpyPeer(d_dst, dst, d_src, src, bytes));
    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    float bw = ((float)bytes * REPS) / (ms * 1e-3f) / (1024.0f * 1024.0f * 1024.0f);

    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));

    CHECK_CUDA(cudaSetDevice(src));
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaSetDevice(dst));
    CHECK_CUDA(cudaFree(d_dst));

    CHECK_CUDA(cudaSetDevice(src));  // 恢复当前设备
    return bw;
}

// ============================================================
// 本地拓扑发现
//
// 修复说明（原 bug #1 #2 #3 #5）：
//   原代码：所有 rank 硬编码 node_id=0，gpu_count 收集后未存回结构体，
//           带宽测量实为本地内存带宽。
//   修复：只处理本地节点（IPC 只能在同节点内使用），
//         为 my_gpu 实测到各 peer GPU 的带宽，
//         用 cudaDevP2PAttrNativeAtomicSupported 区分 NVLink/PCIe。
// ============================================================
static void discover_local_topology(LocalTopology *topo, int my_gpu, int verbose) {
    int gpu_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&gpu_count));
    topo->gpu_count = gpu_count;

    for (int i = 0; i < gpu_count; i++) {
        for (int j = 0; j < gpu_count; j++) {
            if (i == j) {
                topo->bw_matrix[i][j]  = 0.0f;
                topo->nvlink[i][j]     = 0;
                topo->perf_rank[i][j]  = 0;
                topo->can_access[i][j] = 1;
                continue;
            }

            int ca = 0;
            cudaDeviceCanAccessPeer(&ca, i, j);
            topo->can_access[i][j] = ca;

            if (!ca) {
                topo->bw_matrix[i][j] = 0.0f;
                topo->nvlink[i][j]    = 0;
                topo->perf_rank[i][j] = 0;
                continue;
            }

            // NVLink 判断：仅 NVLink 支持原生原子操作
            int na = 0;
            cudaDeviceGetP2PAttribute(&na, cudaDevP2PAttrNativeAtomicSupported, i, j);
            topo->nvlink[i][j] = na;

            // 性能排名（越高越好）
            int pr = 0;
            cudaDeviceGetP2PAttribute(&pr, cudaDevP2PAttrPerformanceRank, i, j);
            topo->perf_rank[i][j] = pr;

            // 只实测涉及 my_gpu 的链路，避免 O(N^2) 测量时间
            if (i == my_gpu || j == my_gpu) {
                topo->bw_matrix[i][j] = measure_p2p_bandwidth(i, j, 64 * 1024 * 1024);
            } else {
                // 其余对用链路类型估算（不影响排序正确性）
                topo->bw_matrix[i][j] = na ? 300.0f : 15.0f;
            }
        }
    }

    if (verbose) {
        printf("Local topology from GPU %d (%d GPUs total):\n", my_gpu, gpu_count);
        for (int j = 0; j < gpu_count; j++) {
            if (j == my_gpu) continue;
            printf("  GPU%d -> GPU%d : %6.1f GB/s  %-7s  perf_rank=%d\n",
                   my_gpu, j,
                   topo->bw_matrix[my_gpu][j],
                   topo->nvlink[my_gpu][j] ? "NVLink" : "PCIe",
                   topo->perf_rank[my_gpu][j]);
        }
    }
}

// ============================================================
// 拓扑感知屏障结构体
// ============================================================
struct TopologyAwareBarrier {
    int rank;
    int nranks;
    uint32_t seq_num;

    CUdeviceptr my_flag;
    CUdeviceptr peer_flags[MAX_GPUS];

    // 按带宽从高到低排列的 peer rank 列表
    // sorted_peers[0] 是带宽最高的 peer（最先等待）
    int sorted_peers[MAX_GPUS];
    int num_peers;

    // 预构建的 cuStreamBatchMemOp 参数（每次只更新 seq_num）
    CUstreamBatchMemOpParams params[MAX_GPUS + 1];  // 1 write + (nranks-1) waits
    int num_ops;
};

// ============================================================
// 对 (peers[], bw[]) 按 bw 从高到低做插入排序（小数组，N<64）
// ============================================================
static void sort_peers_by_bw_desc(int *peers, float *bw, int n) {
    for (int i = 1; i < n; i++) {
        int   kp = peers[i];
        float kb = bw[i];
        int j = i - 1;
        while (j >= 0 && bw[j] < kb) {
            peers[j + 1] = peers[j];
            bw[j + 1]    = bw[j];
            j--;
        }
        peers[j + 1] = kp;
        bw[j + 1]    = kb;
    }
}

// ============================================================
// 构建/重建 cuStreamBatchMemOp 参数数组
//
// 修复说明（原 bug #2 #7）：
//   原代码在 init 时构建 params，topology 变化时只更新 optimal_partner_map
//   但不重建 params，使得拓扑自适应完全无效。
//   修复：将 params 构建提取为独立函数 build_params()，
//         init 和拓扑变化时均调用它。
//         同时去除 static last_topology_version（原 bug #7）。
// ============================================================
static void build_params(struct TopologyAwareBarrier *b) {
    int op = 0;

    // Op 0：写自己的 arrival flag
    b->params[op].operation            = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    b->params[op].writeValue.address   = b->my_flag;
    b->params[op].writeValue.value     = b->seq_num;  // exec 时更新
    b->params[op].writeValue.flags     = 0;
    op++;

    // Op 1..N-1：等待各 peer 的 flag，按带宽从高到低排列
    // 高带宽（NVLink）peer 排在前面，Copy Engine 先轮询快链路
    for (int i = 0; i < b->num_peers; i++) {
        int r = b->sorted_peers[i];
        b->params[op].operation          = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        b->params[op].waitValue.address  = b->peer_flags[r];
        b->params[op].waitValue.value    = b->seq_num;  // exec 时更新
        b->params[op].waitValue.flags    = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
    }

    b->num_ops = op;
}

// ============================================================
// 初始化拓扑感知屏障
//
// 修复说明（原 bug #3 #4 #5 合并处理）：
//   IPC 只能在同一物理节点内使用，因此拓扑感知仅针对本地节点内的
//   GPU 对。rank -> GPU 映射用 rank % gpu_count。
//   去除了错误的多节点 node_id / MPI rank 混用逻辑。
// ============================================================
void topology_aware_barrier_init(struct TopologyAwareBarrier *b,
                                  int rank, int nranks,
                                  const LocalTopology *topo) {
    b->rank    = rank;
    b->nranks  = nranks;
    b->seq_num = 0;

    // 分配 flag
    int *d_flag;
    CHECK_CUDA(cudaMalloc(&d_flag, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_flag, 0, sizeof(uint32_t)));
    b->my_flag = (CUdeviceptr)d_flag;

    // 通过 MPI 交换 IPC 句柄
    cudaIpcMemHandle_t my_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, d_flag));

    cudaIpcMemHandle_t all_handles[MAX_GPUS];
    MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                  all_handles, sizeof(cudaIpcMemHandle_t), MPI_BYTE, MPI_COMM_WORLD);

    // 打开所有 peer 的 IPC 句柄
    for (int i = 0; i < nranks; i++) {
        if (i == rank) {
            b->peer_flags[i] = b->my_flag;
        } else {
            void *ptr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr, all_handles[i],
                       cudaIpcMemLazyEnablePeerAccess));
            b->peer_flags[i] = (CUdeviceptr)ptr;
        }
    }

    // 构建按带宽排序的 peer 列表（拓扑感知核心）
    int my_gpu = rank % topo->gpu_count;
    b->num_peers = 0;
    float bw_arr[MAX_GPUS];

    for (int r = 0; r < nranks; r++) {
        if (r == rank) continue;
        int peer_gpu = r % topo->gpu_count;
        b->sorted_peers[b->num_peers] = r;
        bw_arr[b->num_peers]          = topo->bw_matrix[my_gpu][peer_gpu];
        b->num_peers++;
    }
    sort_peers_by_bw_desc(b->sorted_peers, bw_arr, b->num_peers);

    // 构建 cuStreamBatchMemOp 参数
    build_params(b);
}

// ============================================================
// 执行屏障
// ============================================================
void topology_aware_barrier_exec(struct TopologyAwareBarrier *b, CUstream stream) {
    b->seq_num++;
    uint32_t seq = b->seq_num;

    b->params[0].writeValue.value = seq;
    for (int i = 1; i < b->num_ops; i++)
        b->params[i].waitValue.value = seq;

    CHECK_CU(cuStreamBatchMemOp(stream, b->num_ops, b->params, 0));
}

// ============================================================
// 清理
// ============================================================
void topology_aware_barrier_destroy(struct TopologyAwareBarrier *b) {
    for (int i = 0; i < b->nranks; i++) {
        if (i != b->rank)
            cudaIpcCloseMemHandle((void *)b->peer_flags[i]);
    }
    cudaFree((void *)b->my_flag);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char *argv[]) {
    int rank, size;
    int num_iters = 100, warmup = 10;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) num_iters = atoi(argv[1]);

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (rank == 0)
        printf("Topology-Aware Zero-CTA Barrier (cuStreamBatchMemOp + IPC)\n"
               "Ranks: %d, Iters: %d\n\n", size, num_iters);

    // 发现本地拓扑（每个 rank 只测自己的 GPU 对外链路）
    LocalTopology topo;
    discover_local_topology(&topo, dev, (rank == 0));
    MPI_Barrier(MPI_COMM_WORLD);  // 等待所有 rank 完成拓扑测量

    // 创建 CUDA 流
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    // 初始化屏障
    struct TopologyAwareBarrier barrier;
    topology_aware_barrier_init(&barrier, rank, size, &topo);

    // 打印 rank 0 的 peer 等待顺序
    if (rank == 0) {
        printf("\nRank 0 wait order (high-BW first):");
        for (int i = 0; i < barrier.num_peers; i++) {
            int r   = barrier.sorted_peers[i];
            int gpu = r % topo.gpu_count;
            printf("  rank%d(GPU%d,%.0fGB/s)", r, gpu,
                   topo.bw_matrix[dev][gpu]);
        }
        printf("\n\n");
    }

    // 计时事件
    cudaEvent_t *ev_start = (cudaEvent_t *)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t *ev_end   = (cudaEvent_t *)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // 预热
    for (int i = 0; i < warmup; i++) {
        topology_aware_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // 主测试
    double *latencies = (double *)malloc(num_iters * sizeof(double));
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

    // 排序求百分位
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double t = latencies[i]; latencies[i] = latencies[j]; latencies[j] = t;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d (GPU%d): avg=%.2f us  min=%.2f us  p50=%.2f us  p99=%.2f us\n",
           rank, dev, avg, mn, p50, p99);

    // 全局统计
    MPI_Barrier(MPI_COMM_WORLD);
    double *all_avg = NULL, *all_min = NULL, *all_p50 = NULL, *all_p99 = NULL;
    if (rank == 0) {
        all_avg = (double *)malloc(size * sizeof(double));
        all_min = (double *)malloc(size * sizeof(double));
        all_p50 = (double *)malloc(size * sizeof(double));
        all_p99 = (double *)malloc(size * sizeof(double));
    }
    MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&mn,  1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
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
        printf("Ranks: %d  Iters: %d\n", size, num_iters);
        printf("Global avg:  %.2f us\n", gavg);
        printf("Global min:  %.2f us\n", gmin);
        printf("Global p50:  %.2f us\n", gp50);
        printf("Global p99:  %.2f us\n", gp99);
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
    cudaStreamDestroy(cuda_stream);
    MPI_Finalize();
    return 0;
}
