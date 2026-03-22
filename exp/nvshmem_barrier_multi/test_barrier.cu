// NVSHMEM Multi-node Barrier using UID bootstrap
// Each node runs independent mpirun. NVSHMEM UID bootstrap handles cross-node.
// nvshmem_barrier_all() works transparently across nodes.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

struct KernelStats {
    double wait_clk;
    int iter;
    int rank;
};

__device__ void gpu_barrier(int rank, int nranks, volatile int* sync_flag) {
    nvshmem_barrier_all();
    *sync_flag += 1;
}

__global__ void barrier_test_kernel(int rank, int nranks, int num_iters,
                                    KernelStats* stats, int* sync_flag) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int iter = 0; iter < num_iters; iter++) {
        unsigned long long start = clock64();
        gpu_barrier(rank, nranks, sync_flag);
        unsigned long long end = clock64();
        stats[iter].wait_clk = (double)(end - start);
        stats[iter].iter = iter;
        stats[iter].rank = rank;
    }
}

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 20;
    if (argc > 1) num_iters = atoi(argv[1]);

    MPI_Init(&argc, &argv);
    int local_rank, local_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);

    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    int node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));

    // Init NVSHMEM
    if (num_nodes > 1) {
        // UID bootstrap: rank 0 generates uniqueid, shares via file, all init with it
        nvshmemx_uniqueid_t uid;
        char* shared_dir = getenv("SHARED_DIR");
        if (!shared_dir) shared_dir = (char*)"/tmp";
        char uid_path[512];
        snprintf(uid_path, sizeof(uid_path), "%s/.nvshmem_uid", shared_dir);

        if (local_rank == 0 && node_id == 0) {
            // Global rank 0: generate and write UID
            nvshmemx_get_uniqueid(&uid);
            FILE* f = fopen(uid_path, "wb");
            fwrite(&uid, sizeof(uid), 1, f);
            fflush(f); fsync(fileno(f));
            fclose(f);
        }

        // File barrier: wait for UID file to be ready
        MPI_Barrier(MPI_COMM_WORLD);  // local sync
        if (local_rank == 0) {
            // Signal ready
            char marker[512];
            snprintf(marker, sizeof(marker), "%s/.nvshmem_uid_ready_n%d", shared_dir, node_id);
            FILE* mf = fopen(marker, "w"); fprintf(mf, "1"); fclose(mf);
            // Wait for all nodes
            for (int n = 0; n < num_nodes; n++) {
                snprintf(marker, sizeof(marker), "%s/.nvshmem_uid_ready_n%d", shared_dir, n);
                while (access(marker, F_OK) != 0) usleep(1000);
            }
            usleep(50000);  // NFS settle
        }
        MPI_Barrier(MPI_COMM_WORLD);  // local sync

        // All ranks read UID (except the one that generated it)
        if (!(local_rank == 0 && node_id == 0)) {
            FILE* f = NULL;
            for (int retry = 0; retry < 100; retry++) {
                f = fopen(uid_path, "rb");
                if (f) {
                    fseek(f, 0, SEEK_END);
                    if (ftell(f) >= (long)sizeof(uid)) {
                        fseek(f, 0, SEEK_SET);
                        fread(&uid, sizeof(uid), 1, f);
                        fclose(f); break;
                    }
                    fclose(f);
                }
                f = NULL;
                usleep(100000);
            }
        }
        // Broadcast UID within local MPI
        MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD);

        int global_rank = node_id * local_size + local_rank;
        int world_size  = num_nodes * local_size;

        nvshmemx_init_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        nvshmemx_set_attr_uniqueid_args(global_rank, world_size, &uid, &attr);
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

        // Cleanup markers
        if (local_rank == 0 && node_id == 0) {
            char marker[512];
            for (int n = 0; n < num_nodes; n++) {
                snprintf(marker, sizeof(marker), "%s/.nvshmem_uid_ready_n%d", shared_dir, n);
                unlink(marker);
            }
            unlink(uid_path);
        }
    } else {
        // Single node: MPI bootstrap
        nvshmemx_init_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        MPI_Comm comm = MPI_COMM_WORLD;
        attr.mpi_comm = &comm;
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
    }

    int npes = nvshmem_n_pes();
    int mype = nvshmem_my_pe();

    if (mype == 0)
        printf("NVSHMEM Barrier (multi-node)\nPEs: %d (nodes=%d x local=%d), Iters: %d\n",
               npes, num_nodes, local_size, num_iters);

    KernelStats* d_stats;
    int* d_sync_flag;
    CHECK_CUDA(cudaMalloc(&d_stats, num_iters * sizeof(KernelStats)));
    CHECK_CUDA(cudaMalloc(&d_sync_flag, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_sync_flag, 0, sizeof(int)));

    int clock_khz;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    double clock_mhz = clock_khz / 1000.0;

    nvshmem_barrier_all();

    // Warmup
    for (int w = 0; w < warmup; w++) {
        barrier_test_kernel<<<1, 1>>>(mype, npes, 1, d_stats, d_sync_flag);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    CHECK_CUDA(cudaMemset(d_sync_flag, 0, sizeof(int)));
    nvshmem_barrier_all();

    // Main test
    barrier_test_kernel<<<1, 1>>>(mype, npes, num_iters, d_stats, d_sync_flag);
    CHECK_CUDA(cudaDeviceSynchronize());

    int h_flag = 0;
    CHECK_CUDA(cudaMemcpy(&h_flag, d_sync_flag, sizeof(int), cudaMemcpyDeviceToHost));

    KernelStats* h_stats = (KernelStats*)malloc(num_iters * sizeof(KernelStats));
    CHECK_CUDA(cudaMemcpy(h_stats, d_stats, num_iters * sizeof(KernelStats), cudaMemcpyDeviceToHost));

    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        double us = h_stats[i].wait_clk / clock_mhz;
        lats[i] = us;
        sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double avg = sum / num_iters;
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];

    printf("PE %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us, flag=%d/%d\n",
           mype, node_id, dev, avg, mn, p50, p99, h_flag, num_iters);

    // Stats collection
    if (num_nodes > 1) {
        char* shared_dir = getenv("SHARED_DIR");
        if (!shared_dir) shared_dir = (char*)"/tmp";
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/.nvshmem_stat_pe%d", shared_dir, mype);
        FILE* f = fopen(sp, "w");
        fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99);
        fclose(f);
        nvshmem_barrier_all();
        if (mype == 0) {
            double ga = 0, gm = 1e9, gp = 0, gq = 0;
            for (int r = 0; r < npes; r++) {
                snprintf(sp, sizeof(sp), "%s/.nvshmem_stat_pe%d", shared_dir, r);
                FILE* sf = fopen(sp, "r");
                if (sf) { double a,m,p,q; fscanf(sf,"%lf %lf %lf %lf",&a,&m,&p,&q);
                    fclose(sf); unlink(sp); ga+=a; if(m<gm)gm=m; gp+=p; gq+=q; }
            }
            ga/=npes; gp/=npes; gq/=npes;
            printf("========================================\n");
            printf("NVSHMEM Barrier (device-side, multi-node)\n");
            printf("PEs: %d (nodes=%d x gpus=%d)\n", npes, num_nodes, local_size);
            printf("Global avg: %.2f us, min: %.2f us, p50: %.2f us, p99: %.2f us\n", ga, gm, gp, gq);
            printf("========================================\n");
        }
    } else {
        double* all_avg=NULL, *all_p50=NULL, *all_min=NULL;
        if (mype==0) { all_avg=(double*)malloc(npes*sizeof(double));
            all_p50=(double*)malloc(npes*sizeof(double)); all_min=(double*)malloc(npes*sizeof(double)); }
        MPI_Gather(&avg,1,MPI_DOUBLE,all_avg,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
        MPI_Gather(&p50,1,MPI_DOUBLE,all_p50,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
        MPI_Gather(&mn,1,MPI_DOUBLE,all_min,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
        if (mype==0) { double ga=0,gm=1e9,gp=0;
            for(int i=0;i<npes;i++){ga+=all_avg[i];gp+=all_p50[i];if(all_min[i]<gm)gm=all_min[i];}
            ga/=npes; gp/=npes;
            printf("========================================\n");
            printf("NVSHMEM Barrier (device-side)\nPEs: %d\nGlobal avg: %.2f us, min: %.2f us, p50: %.2f us\n",
                   npes, ga, gm, gp);
            printf("========================================\n");
            free(all_avg);free(all_p50);free(all_min); }
    }

    free(h_stats); free(lats);
    cudaFree(d_stats); cudaFree(d_sync_flag);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
