NVCC = nvcc
CUDAFLAGS = -lcuda
IBFLAGS = -l:libibverbs.so.1
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
WFLAGS = -Wno-deprecated-gpu-targets
SRCS = test_barrier.cu hardware_topology.cu

NPROCS ?= 8
ITERS ?= 100

build: $(SRCS)
	$(NVCC) -o test_barrier $(SRCS) $(MPIFLAGS) $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS)

run: test_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		./test_barrier $(ITERS)

clean:
	rm -f test_barrier

.PHONY: build run clean
