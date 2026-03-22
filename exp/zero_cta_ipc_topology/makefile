NVCC = nvcc
MPIFLAGS = -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include
CUDAFLAGS = -lcuda -lpthread
WFLAGS = -Wno-deprecated-gpu-targets

NPROCS ?= 8
ITERS ?= 100

build: test_barrier_topology.cu
	$(NVCC) -o topology_aware_barrier test_barrier_topology.cu $(MPIFLAGS) $(CUDAFLAGS) $(WFLAGS)

run: topology_aware_barrier
	mpirun --allow-run-as-root -np $(NPROCS) \
		--mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
		--mca btl_tcp_if_include eth0 \
		./topology_aware_barrier $(ITERS)

run_cluster: topology_aware_barrier
	mpirun -np $(NPROCS) \
		--hostfile hostfile \
		--mca btl_tcp_if_include ib0 \
		./topology_aware_barrier $(ITERS)

clean:
	rm -f topology_aware_barrier

.PHONY: build run run_cluster clean