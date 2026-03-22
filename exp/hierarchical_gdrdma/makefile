NVCC = nvcc
CUDAFLAGS = -lcuda
IBFLAGS = -l:libibverbs.so.1
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
WFLAGS = -Wno-deprecated-gpu-targets

NPROCS ?= 8
ITERS ?= 100

# Quick test for GPUDirect RDMA support
test_gdrdma: test_gdrdma.cu
	$(NVCC) -o test_gdrdma test_gdrdma.cu $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS)

# E2E GPUDirect RDMA test (no MPI, run manually on each node)
test_e2e: test_gdr_e2e.cu
	$(NVCC) -o test_gdr_e2e test_gdr_e2e.cu $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS)

check_e2e: test_e2e
	@echo "Run on Node A: NODE_ID=0 NUM_NODES=2 SHARED_DIR=$$PWD ./test_gdr_e2e"
	@echo "Run on Node B: NODE_ID=1 NUM_NODES=2 SHARED_DIR=$$PWD ./test_gdr_e2e"

# Full barrier
build: test_barrier.cu
	$(NVCC) -o test_barrier test_barrier.cu $(MPIFLAGS) $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS)

run: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		./test_barrier $(ITERS)

clean:
	rm -f test_gdrdma test_barrier .rdma_* .build_done

.PHONY: check build run clean
