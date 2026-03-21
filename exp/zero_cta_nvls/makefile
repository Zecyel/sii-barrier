NVCC = nvcc
CUDAFLAGS = -lcuda
WFLAGS = -Wno-deprecated-gpu-targets

NGPUS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o gpu_barrier_test test_barrier.cu $(CUDAFLAGS) $(WFLAGS) -lpthread

run: gpu_barrier_test
	./gpu_barrier_test $(ITERS) $(NGPUS)

clean:
	rm -f gpu_barrier_test

.PHONY: build run clean
