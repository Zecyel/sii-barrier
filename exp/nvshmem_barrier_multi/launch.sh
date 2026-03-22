#!/bin/bash
# Multi-node NVSHMEM barrier using UID bootstrap
set -e
NODE_ID=${1:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
NUM_NODES=${2:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
SHARED_DIR=${3:?"Usage: $0 <node_id> <num_nodes> <shared_dir> [iters]"}
ITERS=${4:-100}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

BINARY="${SHARED_DIR}/test_barrier"
NVSHMEM_SHARED=$HOME/nvshmem

if [ "$NODE_ID" = "0" ]; then
    echo "[Node $NODE_ID] Building..."
    cd "$SHARED_DIR" && make build
    touch "${SHARED_DIR}/.build_done"
else
    echo "[Node $NODE_ID] Waiting for build..."
    while [ ! -f "${SHARED_DIR}/.build_done" ]; do sleep 0.1; done
    sleep 2
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE PEs (NVSHMEM UID bootstrap)"
echo "[Node $NODE_ID] Total PEs: $((NUM_NODES * GPUS_PER_NODE)), PE start: $((NODE_ID * GPUS_PER_NODE))"

# Clean UID file on node 0 before launch
if [ "$NODE_ID" = "0" ]; then
    rm -f "${SHARED_DIR}/.nvshmem_uid"
fi

export NODE_ID NUM_NODES SHARED_DIR

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    -x LD_LIBRARY_PATH=${NVSHMEM_SHARED}/lib:$LD_LIBRARY_PATH \
    -x NVSHMEM_BOOTSTRAP=uid \
    -x NVSHMEM_BOOTSTRAP_UID_PLUGIN=${NVSHMEM_SHARED}/lib/nvshmem_bootstrap_uid.so \
    -x NVSHMEM_UID_FILE=${SHARED_DIR}/.nvshmem_uid \
    -x NVSHMEM_UID_NUM_PES=$((NUM_NODES * GPUS_PER_NODE)) \
    -x NVSHMEM_UID_PE_START=$((NODE_ID * GPUS_PER_NODE)) \
    -x NVSHMEM_REMOTE_TRANSPORT=ibrc \
    -x NVSHMEM_IB_GID_INDEX=3 \
    -x NODE_ID -x NUM_NODES -x SHARED_DIR \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done" "${SHARED_DIR}/.nvshmem_uid"
exit $RC
