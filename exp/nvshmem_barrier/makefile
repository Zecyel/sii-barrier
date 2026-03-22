# Adjust NVSHMEM_HOME to your installation path
NVSHMEM_HOME ?= $(HOME)/nvshmem

NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
NVSHMEM_FLAGS = -I$(NVSHMEM_HOME)/include \
                -L$(NVSHMEM_HOME)/lib -lnvshmem_host -lnvshmem_device \
                -rpath $(NVSHMEM_HOME)/lib
CUDAFLAGS = -lcuda -lcudart
WFLAGS = -Wno-deprecated-gpu-targets
# NVSHMEM needs C++17 for some headers
CXXFLAGS = -std=c++17

NPROCS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o test_barrier test_barrier.cu \
		$(NVSHMEM_FLAGS) $(MPIFLAGS) $(CUDAFLAGS) $(WFLAGS) \
		-Xcompiler "-Wl,-rpath,$(NVSHMEM_HOME)/lib"

run: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		-x LD_LIBRARY_PATH=$(NVSHMEM_HOME)/lib:$$LD_LIBRARY_PATH \
		-x NVSHMEM_BOOTSTRAP=MPI \
		./test_barrier $(ITERS)

clean:
	rm -f test_barrier

.PHONY: build run clean
