NVCC = nvcc
CUDAFLAGS = -lcuda -lcublas -lnccl -lpthread
WFLAGS = -Wno-deprecated-gpu-targets

ITERS ?= 50
GEMM ?= 2048
NGPUS ?= 8

build: test_overlap.cu
	$(NVCC) -o test_overlap test_overlap.cu $(CUDAFLAGS) $(WFLAGS)

run: test_overlap
	./test_overlap $(ITERS) $(GEMM) $(NGPUS)

clean:
	rm -f test_overlap

.PHONY: build run clean
