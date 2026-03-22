#!/bin/bash
# Launch hierarchical barrier on one node of a multi-node setup
# Usage: ./launch.sh <node_id> <num_nodes> <shared_dir> [iters]

set -e
NODE_ID=${1:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
NUM_NODES=${2:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
ITERS=${4:-100}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

BINARY="${SHARED_DIR}/test_barrier"

if [ "$NODE_ID" = "0" ]; then
    echo "[Node $NODE_ID] Building..."
    cd "$SHARED_DIR" && make build
    touch "${SHARED_DIR}/.build_done"
else
    echo "[Node $NODE_ID] Waiting for build..."
    while [ ! -f "${SHARED_DIR}/.build_done" ]; do sleep 0.1; done
    sleep 1
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE ranks"
echo "[Node $NODE_ID] World = $NUM_NODES x $GPUS_PER_NODE = $((NUM_NODES * GPUS_PER_NODE))"

# NCCL configuration
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-bond0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}
export NCCL_SOCKET_NRETRIES=200   # lots of retries for cross-node bootstrap
export NODE_ID NUM_NODES SHARED_DIR

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done"
exit $RC
