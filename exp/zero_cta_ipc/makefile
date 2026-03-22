NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
CUDAFLAGS = -lcuda
WFLAGS = -Wno-deprecated-gpu-targets

NPROCS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o gpu_barrier_test test_barrier.cu $(MPIFLAGS) $(CUDAFLAGS) $(WFLAGS)

run: gpu_barrier_test
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		./gpu_barrier_test $(ITERS)

clean:
	rm -f gpu_barrier_test

.PHONY: build run clean
