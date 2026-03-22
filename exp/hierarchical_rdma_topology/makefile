NVCC = nvcc

# Target architecture: adjust to match your GPU
# sm_89 = RTX 4060 / Ada; sm_80 = A100; sm_90 = H100
CUDA_ARCH = -arch=sm_89



# OpenMPI (system — detected via pkg-config)
MPI_INC  = /usr/lib/x86_64-linux-gnu/openmpi/include
MPI_LIB  = /usr/lib/x86_64-linux-gnu/openmpi/lib
MPIFLAGS = -I$(MPI_INC) -L$(MPI_LIB) -lmpi

CUDAFLAGS  = -lcuda
IBFLAGS    = -l:libibverbs.so.1
PTHFLAGS   = -lpthread
WFLAGS     = -Wno-deprecated-gpu-targets
OPTFLAGS   = -O3 -std=c++11

NPROCS_PER_NODE ?= 8
ITERS           ?= 100

TARGET = test_topo_barrier
SRCS   = test_topo_barrier.cu topology_detect.cu topology_monitor.cu
HDRS   = topology.h topology_types.h

# -----------------------------------------------------------------------
build: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(OPTFLAGS) $(CUDA_ARCH) -o $@ $(SRCS) \
		$(MPIFLAGS) $(CUDAFLAGS) $(IBFLAGS) $(PTHFLAGS) $(WFLAGS)

# -----------------------------------------------------------------------
# Single-node quick test (no RDMA, topology monitor still runs)
run_single: $(TARGET)
	NODE_ID=0 NUM_NODES=1 SHARED_DIR=/tmp \
	mpirun --allow-run-as-root --bind-to none \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		-np $(NPROCS_PER_NODE) ./$(TARGET) $(ITERS)

# -----------------------------------------------------------------------
# Two-node run: call launch.sh on each node with the shared NFS path.
#
#   Node 0:  NODE_ID=0 NUM_NODES=2 SHARED_DIR=/mnt/nfs ./launch.sh
#   Node 1:  NODE_ID=1 NUM_NODES=2 SHARED_DIR=/mnt/nfs ./launch.sh
#
# Or use the helper targets below (set SHARED_DIR on the command line):
SHARED_DIR ?= /tmp

run_node0: $(TARGET)
	NODE_ID=0 NUM_NODES=2 SHARED_DIR=$(SHARED_DIR) \
	mpirun --allow-run-as-root --bind-to none \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		-np $(NPROCS_PER_NODE) ./$(TARGET) $(ITERS)

run_node1: $(TARGET)
	NODE_ID=1 NUM_NODES=2 SHARED_DIR=$(SHARED_DIR) \
	mpirun --allow-run-as-root --bind-to none \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		-np $(NPROCS_PER_NODE) ./$(TARGET) $(ITERS)

# -----------------------------------------------------------------------
clean:
	rm -f $(TARGET) .topo_* .rdma_*

.PHONY: build run_single run_node0 run_node1 clean
