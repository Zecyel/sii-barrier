#!/bin/bash
# Multi-node NVSHMEM barrier launch
# Usage: ./launch.sh <node_id> <num_nodes> <shared_dir> [iters]
#
# NVSHMEM + MPI handles everything — no manual IPC, no ibverbs, no file exchange.
# Just need both nodes to run mpirun with the same binary.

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
    sleep 2
fi

echo "[Node $NODE_ID] Launching $GPUS_PER_NODE PEs (NVSHMEM multi-node)"

# NVSHMEM env vars
export NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=/root/nvshmem/lib/nvshmem_bootstrap_mpi.so
export LD_LIBRARY_PATH=/root/nvshmem/lib:$LD_LIBRARY_PATH

# Use file-based NCCL-style init since no cross-node MPI
# Each node runs its own mpirun with local ranks
# NVSHMEM needs NVSHMEM_REMOTE_TRANSPORT to know about network
export NVSHMEM_REMOTE_TRANSPORT=ibrc
export NVSHMEM_IB_GID_INDEX=3

# For multi-node without cross-node MPI, we use NVSHMEM's UID bootstrap
# Node 0 generates a UID, shares via file, others read it
export NVSHMEM_BOOTSTRAP=uid
export NVSHMEM_UID_FILE="${SHARED_DIR}/.nvshmem_uid"
export NVSHMEM_UID_NUM_PES=$((NUM_NODES * GPUS_PER_NODE))
export NVSHMEM_UID_PE_START=$((NODE_ID * GPUS_PER_NODE))

if [ "$NODE_ID" = "0" ]; then
    # Node 0: generate UID (first mpirun process creates it)
    rm -f "$NVSHMEM_UID_FILE"
fi

mpirun --allow-run-as-root -np "$GPUS_PER_NODE" \
    --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
    "$BINARY" "$ITERS"

RC=$?
[ "$NODE_ID" = "0" ] && rm -f "${SHARED_DIR}/.build_done" "$NVSHMEM_UID_FILE"
exit $RC
