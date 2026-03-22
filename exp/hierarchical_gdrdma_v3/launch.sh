#!/bin/bash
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

export NODE_ID NUM_NODES SHARED_DIR
export GDR_IB_DEVICE=${GDR_IB_DEVICE:-mlx5_0}
export GDR_IB_PORT=${GDR_IB_PORT:-1}
export GDR_IB_GID_INDEX=${GDR_IB_GID_INDEX:-3}
export GDR_FILE_TIMEOUT_MS=${GDR_FILE_TIMEOUT_MS:-60000}

echo "[Node $NODE_ID] Launching topology-aware GPUDirect RDMA barrier"
echo "[Node $NODE_ID] GPUS_PER_NODE=$GPUS_PER_NODE ITERS=$ITERS"
echo "[Node $NODE_ID] GDR_IB_DEVICE=$GDR_IB_DEVICE GDR_IB_PORT=$GDR_IB_PORT GDR_IB_GID_INDEX=$GDR_IB_GID_INDEX"

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done"
exit $RC
