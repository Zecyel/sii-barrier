#!/bin/bash
set -e

# 参数检查
NODE_ID=${1:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
NUM_NODES=${2:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
ITERS=${4:-100}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

# 获取当前脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 创建日志目录和日志文件名
LOG_DIR="$SCRIPT_DIR/logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/topo_barrier_${NODE_ID}_${NUM_NODES}n_${GPUS_PER_NODE}p_${ITERS}i_${TIMESTAMP}.log"

# 创建日志目录
mkdir -p "$LOG_DIR"

# 编译同步（仅在分布式模式下）
if [ "$NUM_NODES" -gt 1 ]; then
    if [ "$NODE_ID" = "0" ]; then
        echo "[Node $NODE_ID] Building topology-aware barrier..." | tee -a "$LOG_FILE"
        # 确保在源代码目录编译
        cd "$SCRIPT_DIR" && make build | tee -a "$LOG_FILE"
        # 将可执行文件复制到共享目录（源和目标相同时跳过）
        if [ ! "$SCRIPT_DIR/test_topo_barrier" -ef "$SHARED_DIR/test_topo_barrier" ]; then
            cp "$SCRIPT_DIR/test_topo_barrier" "$SHARED_DIR/"
            echo "[Node $NODE_ID] Binary copied to shared directory" | tee -a "$LOG_FILE"
        fi
        touch "${SHARED_DIR}/.topo_build_done"
        echo "[Node $NODE_ID] Build marker created" | tee -a "$LOG_FILE"
    else
        echo "[Node $NODE_ID] Waiting for build..." | tee -a "$LOG_FILE"
        while [ ! -f "${SHARED_DIR}/.topo_build_done" ]; do sleep 0.1; done
        sleep 2
        echo "[Node $NODE_ID] Build completed, proceeding..." | tee -a "$LOG_FILE"
    fi
    # 使用共享目录中的可执行文件
    BINARY="${SHARED_DIR}/test_topo_barrier"
else
    # 单节点模式：本地编译和运行
    echo "[Node $NODE_ID] Building locally..." | tee -a "$LOG_FILE"
    cd "$SCRIPT_DIR" && make build | tee -a "$LOG_FILE"
    BINARY="$SCRIPT_DIR/test_topo_barrier"
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE ranks (topology-aware RDMA barrier)" | tee -a "$LOG_FILE"
echo "[Node $NODE_ID] Log file: $LOG_FILE" | tee -a "$LOG_FILE"

# 设置环境变量
export NODE_ID NUM_NODES SHARED_DIR

# 启动MPI程序并同时输出到终端和日志文件
{
    echo "=== MPI Program Output ==="
    echo "Start time: $(date)"
    echo "Parameters: NodeID=$NODE_ID, NumNodes=$NUM_NODES, GPUsPerNode=$GPUS_PER_NODE, Iterations=$ITERS"
    echo ""
    
    mpirun --allow-run-as-root --bind-to none -np "$GPUS_PER_NODE" \
        --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
        "$BINARY" "$ITERS"
    
    echo ""
    echo "End time: $(date)"
    echo "Exit code: $?"
} | tee -a "$LOG_FILE"

# 清理
RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.topo_build_done"

echo "[Node $NODE_ID] Execution completed. Log saved to: $LOG_FILE"
exit $RC