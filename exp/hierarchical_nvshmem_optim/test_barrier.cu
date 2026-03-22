// Hierarchical Barrier: Zero-CTA intra-node + NVSHMEM inter-node
//
// Key advantages over ibverbs RDMA version:
//   - No manual IPC handle exchange — nvshmem_ptr() gives direct NVLink access
//   - No ibverbs QP setup/transitions — nvshmem_int_p() handles RDMA transparently
//   - Symmetric memory eliminates cudaIpcGetMemHandle/OpenMemHandle
//   - Supports N-node (not just 2-node) with simple alltoall pattern
//
// Phase 1: cuStreamBatchMemOp intra-node barrier (zero-CTA, ~5-11 us)
//   - Write own arrival flag (nvshmem symmetric memory)
//   - Wait for all local peers via nvshmem_ptr() direct pointers
//
// Phase 2: Host-side nvshmem_int_p inter-node (~6-10 us)
//   - Representative GPU signals CPU via host-mapped flag
//   - CPU calls nvshmem_int_p to write to all remote representatives
//   - GPU waits for incoming writes via cuStreamWaitValue32
//
// Phase 3: cuStreamBatchMemOp intra-node release (zero-CTA, ~3-5 us)
//   - Representative writes release flag to all local peers
//
// SM occupation: 0 CTA (all phases use Copy Engine only)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <math.h>

#define MAX_GPUS 16

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); if (e != cudaSuccess) { \
        fprintf(stderr, "R%d CUDA %s:%d: %s\n", g_rank, __FILE__, __LINE__, \
                cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult e = (call); if (e != CUDA_SUCCESS) { \
        const char* s; cuGetErrorString(e, &s); \
        fprintf(stderr, "R%d CU %s:%d: %s\n", g_rank, __FILE__, __LINE__, s?s:"?"); \
        MPI_Abort(MPI_COMM_WORLD, 1); } \
} while(0)

static int g_rank = 0;

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 50;

    MPI_Init(&argc, &argv);
    int local_rank, local_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &local_size);
    g_rank = local_rank;

    if (argc > 1) num_iters = atoi(argv[1]);

    // Multi-node via env vars (each node runs independent mpirun)
    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    int node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    int num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    int world_size = num_nodes * local_size;
    int world_rank = node_id * local_size + local_rank;
    int is_rep = (local_rank == 0);

    // Set GPU before NVSHMEM init
    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = local_rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    // Initialize NVSHMEM
    if (num_nodes > 1) {
        // UID bootstrap for multi-node (same as nvshmem_barrier_multi)
        nvshmemx_uniqueid_t uid;
        char* shared_dir = getenv("SHARED_DIR");
        if (!shared_dir) shared_dir = (char*)"/tmp";
        char uid_path[512];
        snprintf(uid_path, sizeof(uid_path), "%s/.nvshmem_hier_uid", shared_dir);

        if (local_rank == 0 && node_id == 0) {
            nvshmemx_get_uniqueid(&uid);
            FILE* f = fopen(uid_path, "wb");
            fwrite(&uid, sizeof(uid), 1, f);
            fflush(f); fsync(fileno(f)); fclose(f);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (local_rank == 0) {
            char marker[512];
            snprintf(marker, sizeof(marker), "%s/.nvshmem_hier_ready_n%d", shared_dir, node_id);
            FILE* mf = fopen(marker, "w"); fprintf(mf, "1"); fclose(mf);
            for (int n = 0; n < num_nodes; n++) {
                snprintf(marker, sizeof(marker), "%s/.nvshmem_hier_ready_n%d", shared_dir, n);
                while (access(marker, F_OK) != 0) usleep(1000);
            }
            usleep(50000);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (!(local_rank == 0 && node_id == 0)) {
            FILE* f = NULL;
            for (int retry = 0; retry < 100; retry++) {
                f = fopen(uid_path, "rb");
                if (f) { fseek(f,0,SEEK_END);
                    if (ftell(f) >= (long)sizeof(uid)) { fseek(f,0,SEEK_SET);
                        fread(&uid, sizeof(uid), 1, f); fclose(f); break; }
                    fclose(f); } f = NULL; usleep(100000);
            }
        }
        MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD);

        nvshmemx_init_attr_t nvshmem_attr;
        memset(&nvshmem_attr, 0, sizeof(nvshmem_attr));
        nvshmemx_set_attr_uniqueid_args(world_rank, world_size, &uid, &nvshmem_attr);
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &nvshmem_attr);

        if (local_rank == 0 && node_id == 0) {
            char marker[512];
            for (int n = 0; n < num_nodes; n++) {
                snprintf(marker, sizeof(marker), "%s/.nvshmem_hier_ready_n%d", shared_dir, n);
                unlink(marker);
            }
            unlink(uid_path);
        }
    } else {
        nvshmemx_init_attr_t nvshmem_attr;
        memset(&nvshmem_attr, 0, sizeof(nvshmem_attr));
        MPI_Comm mpi_comm = MPI_COMM_WORLD;
        nvshmem_attr.mpi_comm = &mpi_comm;
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &nvshmem_attr);
    }

    int my_pe = nvshmem_my_pe();
    int n_pes = nvshmem_n_pes();

    if (world_rank == 0) {
        printf("Hierarchical Barrier (Zero-CTA + NVSHMEM)\n"
               "World: %d PEs (nodes=%d x local=%d), Iters: %d\n",
               n_pes, num_nodes, local_size, num_iters);
    }

    // ===== Allocate symmetric memory =====
    // Each PE has 1 arrival flag and 1 release flag
    int* arrival = (int*)nvshmem_malloc(sizeof(int));
    int* release = (int*)nvshmem_malloc(sizeof(int));
    CHECK_CUDA(cudaMemset(arrival, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(release, 0, sizeof(int)));

    // Inter-node flags: one slot per node (representative PEs only use this)
    int* inter_flag = (int*)nvshmem_malloc(num_nodes * sizeof(int));
    CHECK_CUDA(cudaMemset(inter_flag, 0, num_nodes * sizeof(int)));

    // ===== Get direct pointers to intra-node peers =====
    int local_start = node_id * local_size;
    CUdeviceptr peer_arr[MAX_GPUS], peer_rel[MAX_GPUS];
    for (int i = 0; i < local_size; i++) {
        int pe = local_start + i;
        if (pe == my_pe) {
            peer_arr[i] = (CUdeviceptr)arrival;
            peer_rel[i] = (CUdeviceptr)release;
        } else {
            void* pa = nvshmem_ptr(arrival, pe);
            void* pr = nvshmem_ptr(release, pe);
            if (!pa || !pr) {
                fprintf(stderr, "PE %d: nvshmem_ptr to PE %d returned NULL "
                        "(not NVLink accessible?)\n", my_pe, pe);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            peer_arr[i] = (CUdeviceptr)pa;
            peer_rel[i] = (CUdeviceptr)pr;
        }
    }

    // ===== Build Phase 1 params (intra-node arrival) =====
    // For representative with multi-node: split into write + wait (for overlap)
    CUstreamBatchMemOpParams p1_write[1];
    int p1_write_n = 0;
    CUstreamBatchMemOpParams p1_wait[MAX_GPUS];
    int p1_wait_n = 0;

    // Combined Phase 1 (for non-rep or single-node)
    CUstreamBatchMemOpParams p1_all[MAX_GPUS + 1];
    int p1_all_n = 0;

    if (is_rep && num_nodes > 1) {
        // Split: write own flag (fast) → signal CPU → wait peers (parallel with RDMA)
        p1_write[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        p1_write[0].writeValue.address = peer_arr[local_rank];
        p1_write[0].writeValue.value = 0;
        p1_write[0].writeValue.flags = 0;
        p1_write_n = 1;
        for (int r = 0; r < local_size; r++) {
            if (r == local_rank) continue;
            p1_wait[p1_wait_n].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            p1_wait[p1_wait_n].waitValue.address = peer_arr[r];
            p1_wait[p1_wait_n].waitValue.value = 0;
            p1_wait[p1_wait_n].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            p1_wait_n++;
        }
    }

    // Combined params (for non-rep or single-node)
    p1_all[p1_all_n].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    p1_all[p1_all_n].writeValue.address = peer_arr[local_rank];
    p1_all[p1_all_n].writeValue.value = 0;
    p1_all[p1_all_n].writeValue.flags = 0;
    p1_all_n++;
    for (int r = 0; r < local_size; r++) {
        if (r == local_rank) continue;
        p1_all[p1_all_n].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p1_all[p1_all_n].waitValue.address = peer_arr[r];
        p1_all[p1_all_n].waitValue.value = 0;
        p1_all[p1_all_n].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p1_all_n++;
    }

    // ===== Build Phase 3 params (intra-node release) =====
    CUstreamBatchMemOpParams p3_params[MAX_GPUS + 1];
    int p3_ops = 0;
    if (is_rep) {
        // Write release to all local peers
        for (int r = 0; r < local_size; r++) {
            p3_params[p3_ops].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            p3_params[p3_ops].writeValue.address = peer_rel[r];
            p3_params[p3_ops].writeValue.value = 0;
            p3_params[p3_ops].writeValue.flags = 0;
            p3_ops++;
        }
    } else {
        // Wait for release from representative
        p3_params[p3_ops].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        p3_params[p3_ops].waitValue.address = peer_rel[local_rank];
        p3_params[p3_ops].waitValue.value = 0;
        p3_params[p3_ops].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        p3_ops++;
    }

    // ===== Host-mapped flags for GPU↔CPU signaling =====
    volatile uint32_t* h_gpu_done = NULL;
    CUdeviceptr d_gpu_done = 0;
    if (is_rep && num_nodes > 1) {
        CHECK_CUDA(cudaHostAlloc((void**)&h_gpu_done, sizeof(uint32_t),
                   cudaHostAllocMapped | cudaHostAllocWriteCombined));
        *h_gpu_done = 0;
        CHECK_CUDA(cudaHostGetDevicePointer((void**)&d_gpu_done, (void*)h_gpu_done, 0));
    }

    // ===== Stream + Events =====
    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (world_rank == 0) printf("NVSHMEM initialized, symmetric memory allocated\n");

    // ===== Warmup =====
    uint32_t intra_seq = 0, inter_seq = 0, gpu_done_seq = 0;
    for (int w = 0; w < warmup; w++) {
        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            // Overlapped warmup
            p1_write[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_n, p1_write, 0));
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
            for (int i = 0; i < p1_wait_n; i++) p1_wait[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_n, p1_wait, 0));

            // CPU: wait for GPU signal, then NVSHMEM put to all remote reps
            while (*h_gpu_done < gpu_done_seq) {}
            inter_seq++;
            for (int n = 0; n < num_nodes; n++) {
                if (n == node_id) continue;
                int target_pe = n * local_size;
                nvshmem_int_p(&inter_flag[node_id], inter_seq, target_pe);
            }

            // GPU: wait for all remote writes
            for (int n = 0; n < num_nodes; n++) {
                if (n == node_id) continue;
                CHECK_CU(cuStreamWaitValue32(stream, (CUdeviceptr)&inter_flag[n],
                         inter_seq, CU_STREAM_WAIT_VALUE_GEQ));
            }

            // Phase 3
            for (int i = 0; i < p3_ops; i++) p3_params[i].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else if (num_nodes > 1) {
            // Non-rep multi-node
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
            inter_seq++;
            p3_params[0].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else {
            // Single-node
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
        }
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // Reset
    CHECK_CUDA(cudaMemset(arrival, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(release, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(inter_flag, 0, num_nodes * sizeof(int)));
    intra_seq = 0; inter_seq = 0; gpu_done_seq = 0;
    if (is_rep && num_nodes > 1) *h_gpu_done = 0;
    MPI_Barrier(MPI_COMM_WORLD);

    // ===== Main test: each measurement has mini-warmup =====
    int mini_warmup = 5;  // warmup iterations before each measured iteration
    for (int iter = 0; iter < num_iters; iter++) {
        // Mini-warmup: run barrier a few times without timing
        for (int mw = 0; mw < mini_warmup; mw++) {
            intra_seq++;
            if (num_nodes > 1 && is_rep) {
                p1_write[0].writeValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1_write_n, p1_write, 0));
                gpu_done_seq++;
                CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
                for (int i = 0; i < p1_wait_n; i++) p1_wait[i].waitValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_n, p1_wait, 0));
                while (*h_gpu_done < gpu_done_seq) {}
                inter_seq++;
                for (int n = 0; n < num_nodes; n++) {
                    if (n == node_id) continue;
                    nvshmem_int_p(&inter_flag[node_id], inter_seq, n * local_size);
                }
                for (int n = 0; n < num_nodes; n++) {
                    if (n == node_id) continue;
                    CHECK_CU(cuStreamWaitValue32(stream, (CUdeviceptr)&inter_flag[n],
                             inter_seq, CU_STREAM_WAIT_VALUE_GEQ));
                }
                for (int i = 0; i < p3_ops; i++) p3_params[i].writeValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
            } else if (num_nodes > 1) {
                p1_all[0].writeValue.value = intra_seq;
                for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
                inter_seq++;
                p3_params[0].waitValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
            } else {
                p1_all[0].writeValue.value = intra_seq;
                for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
                CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

        // === Measured iteration ===
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        intra_seq++;

        if (num_nodes > 1 && is_rep) {
            p1_write[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_write_n, p1_write, 0));
            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(stream, d_gpu_done, gpu_done_seq, 0));
            for (int i = 0; i < p1_wait_n; i++) p1_wait[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_wait_n, p1_wait, 0));
            while (*h_gpu_done < gpu_done_seq) {}
            inter_seq++;
            for (int n = 0; n < num_nodes; n++) {
                if (n == node_id) continue;
                nvshmem_int_p(&inter_flag[node_id], inter_seq, n * local_size);
            }
            for (int n = 0; n < num_nodes; n++) {
                if (n == node_id) continue;
                CHECK_CU(cuStreamWaitValue32(stream, (CUdeviceptr)&inter_flag[n],
                         inter_seq, CU_STREAM_WAIT_VALUE_GEQ));
            }
            for (int i = 0; i < p3_ops; i++) p3_params[i].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else if (num_nodes > 1) {
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
            inter_seq++;
            p3_params[0].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p3_ops, p3_params, 0));
        } else {
            p1_all[0].writeValue.value = intra_seq;
            for (int i = 1; i < p1_all_n; i++) p1_all[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(stream, p1_all_n, p1_all, 0));
        }

        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));

    // ===== Stats =====
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(num_iters * sizeof(double));
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us;
        sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    double avg = sum / num_iters;
    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    double p50 = lats[num_iters / 2];
    double p99 = lats[(int)(num_iters * 0.99)];

    printf("PE %d (node%d:gpu%d): avg=%.2f us, min=%.2f us, p50=%.2f us, p99=%.2f us\n",
           my_pe, node_id, dev, avg, mn, p50, p99);

    // Global stats
    if (num_nodes > 1) {
        char* shared_dir = getenv("SHARED_DIR");
        if (!shared_dir) shared_dir = (char*)"/tmp";
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/.nvshmem_hier_stat_pe%d", shared_dir, my_pe);
        FILE* f = fopen(sp, "w");
        fprintf(f, "%.6f %.6f %.6f %.6f\n", avg, mn, p50, p99); fclose(f);
        nvshmem_barrier_all();
        if (my_pe == 0) {
            double ga=0,gm=1e9,gp=0,gq=0;
            for (int r = 0; r < n_pes; r++) {
                snprintf(sp, sizeof(sp), "%s/.nvshmem_hier_stat_pe%d", shared_dir, r);
                FILE* sf = fopen(sp, "r");
                if (sf) { double a,m,p,q; fscanf(sf,"%lf %lf %lf %lf",&a,&m,&p,&q);
                    fclose(sf); unlink(sp); ga+=a; if(m<gm)gm=m; gp+=p; gq+=q; }
            }
            ga/=n_pes; gp/=n_pes; gq/=n_pes;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + NVSHMEM, multi-node)\n");
            printf("World: %d PEs (nodes=%d x gpus=%d)\n", n_pes, num_nodes, local_size);
            printf("Phase 1: cuStreamBatchMemOp intra-node (nvshmem_ptr)\n");
            printf("Phase 2: nvshmem_int_p inter-node (overlapped)\n");
            printf("Phase 3: cuStreamBatchMemOp release\n");
            printf("---\n");
            printf("Global avg: %.2f us, min: %.2f us, p50: %.2f us, p99: %.2f us\n", ga,gm,gp,gq);
            printf("========================================\n");
        }
    } else {
        MPI_Barrier(MPI_COMM_WORLD);
        double* all_avg = NULL, *all_min = NULL, *all_p50 = NULL, *all_p99 = NULL;
        if (local_rank == 0) {
            all_avg = (double*)malloc(local_size * sizeof(double));
            all_min = (double*)malloc(local_size * sizeof(double));
            all_p50 = (double*)malloc(local_size * sizeof(double));
            all_p99 = (double*)malloc(local_size * sizeof(double));
        }
        MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&mn, 1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(&p99, 1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (local_rank == 0) {
            double ga=0,gm=1e9,gp=0,gq=0;
            for (int i = 0; i < local_size; i++) {
                ga+=all_avg[i]; if(all_min[i]<gm)gm=all_min[i]; gp+=all_p50[i]; gq+=all_p99[i];
            }
            ga/=local_size; gp/=local_size; gq/=local_size;
            printf("========================================\n");
            printf("Hierarchical Barrier (Zero-CTA + NVSHMEM)\n");
            printf("PEs: %d\nGlobal avg: %.2f us, min: %.2f us, p50: %.2f us, p99: %.2f us\n",
                   local_size, ga, gm, gp, gq);
            printf("========================================\n");
            free(all_avg); free(all_min); free(all_p50); free(all_p99);
        }
    }

    // Cleanup
    free(lats); free(ev_start); free(ev_end);
    if (h_gpu_done) cudaFreeHost((void*)h_gpu_done);
    cudaStreamDestroy(cuda_stream);
    nvshmem_free(arrival);
    nvshmem_free(release);
    nvshmem_free(inter_flag);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
