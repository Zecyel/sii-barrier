#!/bin/bash
set -e
NODE_ID=${1:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
NUM_NODES=${2:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
ITERS=${4:-100}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NVSHMEM_SHARED=$HOME/nvshmem

BINARY="${SHARED_DIR}/test_barrier"

if [ "$NODE_ID" = "0" ]; then
    echo "[Node $NODE_ID] Building..."
    cd "$SHARED_DIR" && make build
    touch "${SHARED_DIR}/.build_done"
else
    echo "[Node $NODE_ID] Waiting for build..."
    while [ ! -f "${SHARED_DIR}/.build_done" ]; do sleep 0.1; done
    sleep 2
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE PEs (hierarchical NVSHMEM)"

# Lock GPU clocks for stable benchmarking
nvidia-smi -pm 1 > /dev/null 2>&1 || true
nvidia-smi -lgc 1980,1980 > /dev/null 2>&1 || true

export NODE_ID NUM_NODES SHARED_DIR

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --bind-to core --map-by slot \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    -x LD_LIBRARY_PATH=${NVSHMEM_SHARED}/lib:$LD_LIBRARY_PATH \
    -x NVSHMEM_REMOTE_TRANSPORT=ibrc \
    -x NVSHMEM_IB_GID_INDEX=3 \
    -x NVSHMEM_BYPASS_ACCESSIBILITY_CHECK=1 \
    -x NVSHMEM_ENABLE_NIC_PE_MAPPING=1 \
    -x NVSHMEM_IB_DISABLE_NATIVE_ATOMICS=1 \
    -x NODE_ID -x NUM_NODES -x SHARED_DIR \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done"
exit $RC
