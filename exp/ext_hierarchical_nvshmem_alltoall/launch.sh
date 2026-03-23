#!/bin/bash
# Rail-optimized all-to-all barrier for N nodes
# Usage: ./launch.sh <node_id> <num_nodes> <shared_dir> [iters]
#
# Examples:
#   2 nodes (16 GPU):  Node0: ./launch.sh 0 2 $PWD 1000
#                      Node1: ./launch.sh 1 2 $PWD 1000
#   3 nodes (24 GPU):  Node0: ./launch.sh 0 3 $PWD 1000
#                      Node1: ./launch.sh 1 3 $PWD 1000
#                      Node2: ./launch.sh 2 3 $PWD 1000
#   4 nodes (32 GPU):  Node0-3: ./launch.sh <0-3> 4 $PWD 1000

set -e
NODE_ID=${1:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
NUM_NODES=${2:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
ITERS=${4:-1000}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NVSHMEM_SHARED=/inspire/hdd/project/mianxianggpujiedian/261130135/nvshmem

BINARY="${SHARED_DIR}/test_barrier"
TOTAL_PES=$((NUM_NODES * GPUS_PER_NODE))

if [ "$NODE_ID" = "0" ]; then
    echo "[Node $NODE_ID] Building..."
    cd "$SHARED_DIR" && make build
    touch "${SHARED_DIR}/.build_done"
else
    echo "[Node $NODE_ID] Waiting for build..."
    while [ ! -f "${SHARED_DIR}/.build_done" ]; do sleep 0.1; done
    sleep 2
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE PEs (total $TOTAL_PES across $NUM_NODES nodes)"

export NODE_ID NUM_NODES SHARED_DIR

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    -x LD_LIBRARY_PATH=${NVSHMEM_SHARED}/lib:$LD_LIBRARY_PATH \
    -x NVSHMEM_REMOTE_TRANSPORT=ibrc \
    -x NVSHMEM_IB_GID_INDEX=3 \
    -x NODE_ID -x NUM_NODES -x SHARED_DIR \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done"
exit $RC
