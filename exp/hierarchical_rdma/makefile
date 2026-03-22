NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
CUDAFLAGS = -lcuda
IBFLAGS = -l:libibverbs.so.1
WFLAGS = -Wno-deprecated-gpu-targets

NPROCS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o test_barrier test_barrier.cu $(MPIFLAGS) $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS)

run: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		./test_barrier $(ITERS)

clean:
	rm -f test_barrier .rdma_* .build_done

.PHONY: build run clean
