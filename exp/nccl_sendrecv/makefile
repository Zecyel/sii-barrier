NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
NCCLFLAGS = -lnccl
WFLAGS = -Wno-deprecated-gpu-targets

ALGO ?= dissemination
NPROCS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o gpu_barrier_test test_barrier.cu $(MPIFLAGS) $(NCCLFLAGS) $(WFLAGS)

run: gpu_barrier_test
	mpirun --allow-run-as-root -np $(NPROCS) ./gpu_barrier_test $(ALGO) $(ITERS)

# Run all algorithms and collect results
run_all: gpu_barrier_test
	@echo "===== Running all NCCL send/recv barrier algorithms ====="
	@echo ""
	@for algo in centralized tree dissemination butterfly allreduce; do \
		echo ">>> $$algo (N=$(NPROCS), iters=$(ITERS))"; \
		mpirun --allow-run-as-root -np $(NPROCS) ./gpu_barrier_test $$algo $(ITERS) 2>&1 | grep -E "(Algorithm|Global|Rounds|Total msgs|Rank 0:)"; \
		echo ""; \
	done

# Run scalability test: vary number of ranks
run_scale: gpu_barrier_test
	@echo "===== Scalability test for $(ALGO) ====="
	@for np in 2 3 4; do \
		echo ">>> N=$$np"; \
		mpirun --allow-run-as-root -np $$np ./gpu_barrier_test $(ALGO) $(ITERS) 2>&1 | grep -E "(Global|Rounds|Total msgs)"; \
		echo ""; \
	done

clean:
	rm -f gpu_barrier_test

.PHONY: build run run_all run_scale clean
