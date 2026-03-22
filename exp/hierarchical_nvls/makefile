NVCC = nvcc
CUDAFLAGS = -lcuda
IBFLAGS = -l:libibverbs.so.1
WFLAGS = -Wno-deprecated-gpu-targets

NGPUS ?= 8
ITERS ?= 100

build: test_barrier.cu
	$(NVCC) -o test_barrier test_barrier.cu $(CUDAFLAGS) $(IBFLAGS) $(WFLAGS) -lpthread

run: test_barrier
	./test_barrier $(ITERS) $(NGPUS)

# Multi-node (2 nodes): run one instance per node
# Node 0: NODE_ID=0 NUM_NODES=2 SHARED_DIR=/shared make run-multi
# Node 1: NODE_ID=1 NUM_NODES=2 SHARED_DIR=/shared make run-multi
run-multi: test_barrier
	NODE_ID=$(NODE_ID) NUM_NODES=$(NUM_NODES) SHARED_DIR=$(SHARED_DIR) \
		./test_barrier $(ITERS) $(NGPUS)

clean:
	rm -f test_barrier .nvls_*

.PHONY: build run run-multi clean
