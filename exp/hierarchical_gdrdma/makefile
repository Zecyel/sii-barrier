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

check: test_gdrdma
	./test_gdrdma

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
