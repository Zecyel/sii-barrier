NVCC = nvcc
NVSHMEM_HOME ?= $(HOME)/nvshmem

MPIFLAGS = -lmpi -L/opt/hpcx/ompi/lib -I/opt/hpcx/ompi/include
ARCHFLAGS = -arch=sm_90
CUDAFLAGS = -lcuda
NVSHMEMFLAGS = -I$(NVSHMEM_HOME)/include -L$(NVSHMEM_HOME)/lib -lnvshmem_host -lnvshmem_device -Xlinker -rpath=$(NVSHMEM_HOME)/lib
WFLAGS = -Wno-deprecated-gpu-targets

NPROCS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o test_barrier test_barrier.cu $(ARCHFLAGS) $(NVSHMEMFLAGS) $(MPIFLAGS) $(CUDAFLAGS) $(WFLAGS)

run: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		./test_barrier $(ITERS)

# Multi-node: set NPROCS = total ranks across all nodes
# Example: 2 nodes x 8 GPUs = 16
run-multi: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--hostfile hostfile \
		./test_barrier $(ITERS)

clean:
	rm -f test_barrier

.PHONY: build run run-multi clean
