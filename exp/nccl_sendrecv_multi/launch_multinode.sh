#!/bin/bash
# Multi-node launcher for NCCL barrier test
# Run this script on EACH node simultaneously
#
# Usage: ./launch_multinode.sh <node_id> <num_nodes> <shared_dir> <algorithm> [num_iters]
#
# Example (2 nodes, 8 GPUs each = 16 total):
#   Node A: ./launch_multinode.sh 0 2 /inspire/hdd/project/mianxianggpujiedian/261130135/sii-barrier/exp/nccl_sendrecv dissemination 100
#   Node B: ./launch_multinode.sh 1 2 /inspire/hdd/project/mianxianggpujiedian/261130135/sii-barrier/exp/nccl_sendrecv dissemination 100

set -e

NODE_ID=${1:?  "Usage: $0 <node_id> <num_nodes> <shared_dir> <algorithm> [num_iters]"}
NUM_NODES=${2:? "Usage: $0 <node_id> <num_nodes> <shared_dir> <algorithm> [num_iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> <algorithm> [num_iters]"}
ALGO=${4:-dissemination}
ITERS=${5:-100}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

BINARY="${SHARED_DIR}/gpu_barrier_test"

# Build if needed (only node 0 builds, others wait)
if [ "$NODE_ID" = "0" ]; then
    echo "[Node $NODE_ID] Building..."
    cd "$SHARED_DIR" && make build
    touch "${SHARED_DIR}/.build_done"
else
    echo "[Node $NODE_ID] Waiting for build..."
    while [ ! -f "${SHARED_DIR}/.build_done" ]; do sleep 0.1; done
    sleep 1  # NFS sync
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE ranks (algorithm=$ALGO, iters=$ITERS)"
echo "[Node $NODE_ID] World size = $NUM_NODES x $GPUS_PER_NODE = $((NUM_NODES * GPUS_PER_NODE))"

# Set NCCL env vars for RoCE
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-brainpf7}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}
export NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE:-1}  # avoid /dev/shm space issues in containers

# Multi-node env vars
export NODE_ID
export NUM_NODES
export SHARED_DIR

mpirun --allow-run-as-root \
    -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll \
    --mca btl tcp,self \
    --mca pml ob1 \
    "$BINARY" "$ALGO" "$ITERS"

RC=$?

# Cleanup (only node 0)
if [ "$NODE_ID" = "0" ]; then
    rm -f "${SHARED_DIR}/.build_done"
fi

exit $RC
