build: test_barrier.cu
	nvcc -o gpu_barrier_test test_barrier.cu -lmpi -L/usr/local/mpi/lib -I/usr/local/mpi/include -lnccl

run: gpu_barrier_test
	mpirun --allow-run-as-root -np 4 ./gpu_barrier_test 20
