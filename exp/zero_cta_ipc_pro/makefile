# Makefile for Optimized Zero-CTA Barrier
# Based on original zero_cta_ipc with targeted optimizations

NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/lib/x86_64-linux-gnu/openmpi/lib -I/usr/lib/x86_64-linux-gnu/openmpi/include
CUDAFLAGS = -lcuda
WFLAGS = -Wno-deprecated-gpu-targets
OPTFLAGS = -O3 -std=c++11

NPROCS ?= 8
ITERS ?= 100
ALGORITHM ?= 5  # Default: Adaptive (auto-selects best algorithm)

# Build targets
build: optimized_zero_cta_barrier

# Build the optimized test program
optimized_zero_cta_barrier: test_barrier_optimized.cu
	$(NVCC) $(OPTFLAGS) -o $@ $< $(MPIFLAGS) $(CUDAFLAGS) $(WFLAGS)

# Run with specific algorithm
run: optimized_zero_cta_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM)

# Run all optimization algorithms sequentially for comparison
run_all: optimized_zero_cta_barrier
	@echo "Testing all optimization algorithms with $(NPROCS) ranks, $(ITERS) iterations..."
	@echo "========================================"
	@for alg in 0 1 2 3 4 5; do \
		echo "Algorithm $$alg:"; \
		mpirun --allow-run-as-root -np $(NPROCS) \
			--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
			--mca btl_tcp_if_include eth0 \
			./optimized_zero_cta_barrier $(ITERS) $$alg; \
		echo ""; \
	done

# Run with different scale configurations
run_scale_2: optimized_zero_cta_barrier
	mpirun --allow-run-as-root -np 2 \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM)

run_scale_4: optimized_zero_cta_barrier
	mpirun --allow-run-as-root -np 4 \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM)

run_scale_8: optimized_zero_cta_barrier
	mpirun --allow-run-as-root -np 8 \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM)

run_scale_16: optimized_zero_cta_barrier
	mpirun --allow-run-as-root -np 16 \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM)

# Performance comparison across scales
benchmark_scales: optimized_zero_cta_barrier
	@echo "Benchmarking algorithm $(ALGORITHM) across different scales..."
	@echo "========================================"
	@for scale in 2 4 8 16; do \
		echo "Scale $$scale:"; \
		mpirun --allow-run-as-root -np $$scale \
			--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
			--mca btl_tcp_if_include eth0 \
			./optimized_zero_cta_barrier $(ITERS) $(ALGORITHM); \
		echo ""; \
	done

# Clean build artifacts
clean:
	rm -f optimized_zero_cta_barrier

# Help target
help:
	@echo "Optimized Zero-CTA Barrier Makefile Targets:"
	@echo "  build          - Build the optimized program"
	@echo "  run            - Run with default parameters (8 ranks, adaptive algorithm)"
	@echo "  run_all        - Run all optimization algorithms sequentially for comparison"
	@echo "  run_scale_X   - Run with specific scale (2,4,8,16)"
	@echo "  benchmark_scales - Benchmark across different scales"
	@echo "  clean          - Clean build artifacts"
	@echo ""
	@echo "Optimization Algorithm Codes:"
	@echo "  0 = Original Full Wait    (Wait for all peers)"
	@echo "  1 = Tree-Based Wait       (Log2(N) tree partners)"
	@echo "  2 = Dissemination Wait    (Log2(N) rounds)"
	@echo "  3 = Staged Access         (Grouped memory access)"
	@echo "  4 = Multi-Stream          (Parallel stream execution)"
	@echo "  5 = Adaptive              (Auto-selects best algorithm)"
	@echo ""
	@echo "Usage examples:"
	@echo "  make run ALGORITHM=2 NPROCS=4 ITERS=50"
	@echo "  make run_all NPROCS=8"
	@echo "  make benchmark_scales ALGORITHM=5"

.PHONY: build run run_all run_scale_2 run_scale_4 run_scale_8 run_scale_16 benchmark_scales clean help