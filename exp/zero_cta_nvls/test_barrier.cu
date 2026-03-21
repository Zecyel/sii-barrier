// Zero-CTA Barrier using NVLS Multicast + cuStreamBatchMemOp
//
// Key improvement over IPC version:
//   IPC:  rank writes own flag (local), others WAIT via NVLink remote read (slow)
//   NVLS: rank writes to multicast addr → NVSwitch broadcasts to ALL peers' local memory
//         others WAIT on LOCAL copy (fast, no NVLink traversal for reads)
//
// Per barrier call: 1 multicast write + N-1 local waits (single cuStreamBatchMemOp)
// SM occupation: 0 CTA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define MAX_GPUS 16

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA RT error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult err = (call); \
    if (err != CUDA_SUCCESS) { \
        const char* errStr; \
        cuGetErrorString(err, &errStr); \
        fprintf(stderr, "CUDA Driver error at %s:%d: [%d] %s\n", __FILE__, __LINE__, \
                (int)err, errStr ? errStr : "unknown"); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// ============================================================
// NVLS Multicast Barrier State
// ============================================================
struct NVLSBarrier {
    int rank;
    int nranks;
    uint32_t seq_num;

    // Multicast address: writes go to all peers via NVSwitch
    CUdeviceptr mc_va;
    // Local address: direct mapping of this rank's physical memory (for fast local reads)
    CUdeviceptr local_va;
    size_t alloc_size;

    // Handles for cleanup
    CUmemGenericAllocationHandle mc_handle;
    CUmemGenericAllocationHandle mem_handle;

    // Pre-built batch params
    CUstreamBatchMemOpParams params[MAX_GPUS + 1];
    int num_ops;
};

void nvls_barrier_init(NVLSBarrier* b, int rank, int nranks, int dev) {
    b->rank = rank;
    b->nranks = nranks;
    b->seq_num = 0;

    // Step 1: Query multicast granularity
    CUmulticastObjectProp mc_prop = {};
    mc_prop.numDevices = (unsigned int)nranks;
    mc_prop.size = nranks * sizeof(uint32_t);  // will be rounded up
    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    mc_prop.flags = 0;

    size_t mc_gran = 0;
    CHECK_CU(cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    if (rank == 0)
        printf("Multicast granularity: %zu bytes\n", mc_gran);

    // Round up size to granularity
    size_t raw_size = nranks * sizeof(uint32_t);
    b->alloc_size = ((raw_size + mc_gran - 1) / mc_gran) * mc_gran;
    mc_prop.size = b->alloc_size;

    // Step 2: Create multicast object (rank 0 creates, others import)
    CUmemFabricHandle fabric_handle;
    if (rank == 0) {
        CHECK_CU(cuMulticastCreate(&b->mc_handle, &mc_prop));
        CHECK_CU(cuMemExportToShareableHandle(&fabric_handle, b->mc_handle,
                 CU_MEM_HANDLE_TYPE_FABRIC, 0));
    }
    MPI_Bcast(&fabric_handle, sizeof(fabric_handle), MPI_BYTE, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        CHECK_CU(cuMemImportFromShareableHandle(&b->mc_handle, &fabric_handle,
                 CU_MEM_HANDLE_TYPE_FABRIC));
    }

    // Step 3: Add this device to multicast team
    CHECK_CU(cuMulticastAddDevice(b->mc_handle, (CUdevice)dev));
    MPI_Barrier(MPI_COMM_WORLD);  // wait for all devices to be added

    // Step 4: Create physical memory for this rank's flags
    CUmemAllocationProp mem_prop = {};
    mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    mem_prop.location.id = dev;
    mem_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

    size_t mem_gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&mem_gran, &mem_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    // alloc_size should already be aligned to mc_gran which is typically >= mem_gran

    CHECK_CU(cuMemCreate(&b->mem_handle, b->alloc_size, &mem_prop, 0));

    // Step 5: Bind this rank's physical memory to multicast object
    CHECK_CU(cuMulticastBindMem(b->mc_handle, 0, b->mem_handle, 0, b->alloc_size, 0));
    MPI_Barrier(MPI_COMM_WORLD);

    // Step 6: Map multicast object to virtual address (for multicast writes)
    CHECK_CU(cuMemAddressReserve(&b->mc_va, b->alloc_size, mc_gran, 0, 0));
    CHECK_CU(cuMemMap(b->mc_va, b->alloc_size, 0, b->mc_handle, 0));

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(b->mc_va, b->alloc_size, &access, 1));

    // Step 7: Map physical memory directly (for local reads/waits)
    CHECK_CU(cuMemAddressReserve(&b->local_va, b->alloc_size, mem_gran, 0, 0));
    CHECK_CU(cuMemMap(b->local_va, b->alloc_size, 0, b->mem_handle, 0));
    CHECK_CU(cuMemSetAccess(b->local_va, b->alloc_size, &access, 1));

    // Initialize flags to 0
    CHECK_CU(cuMemsetD32(b->local_va, 0, b->alloc_size / sizeof(uint32_t)));

    MPI_Barrier(MPI_COMM_WORLD);

    // Step 8: Pre-build batch params
    int op = 0;

    // Op 0: Write my flag via MULTICAST address (NVSwitch broadcasts to all peers)
    b->params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    b->params[op].writeValue.address = b->mc_va + rank * sizeof(uint32_t);
    b->params[op].writeValue.value = 0;  // updated each barrier
    b->params[op].writeValue.flags = 0;
    op++;

    // Op 1..N-1: Wait on LOCAL memory for each peer's flag
    for (int r = 0; r < nranks; r++) {
        if (r == rank) continue;
        b->params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        b->params[op].waitValue.address = b->local_va + r * sizeof(uint32_t);
        b->params[op].waitValue.value = 0;  // updated each barrier
        b->params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
        op++;
    }
    b->num_ops = op;

    if (rank == 0)
        printf("NVLS barrier initialized: alloc=%zu bytes, %d ops/barrier\n",
               b->alloc_size, b->num_ops);
}

void nvls_barrier_exec(NVLSBarrier* b, CUstream stream) {
    b->seq_num++;
    uint32_t seq = b->seq_num;

    // Update write value (multicast)
    b->params[0].writeValue.value = seq;
    // Update wait values (local)
    for (int i = 1; i < b->num_ops; i++) {
        b->params[i].waitValue.value = seq;
    }

    CHECK_CU(cuStreamBatchMemOp(stream, b->num_ops, b->params, 0));
}

void nvls_barrier_destroy(NVLSBarrier* b) {
    cuMemUnmap(b->local_va, b->alloc_size);
    cuMemAddressFree(b->local_va, b->alloc_size);
    cuMemUnmap(b->mc_va, b->alloc_size);
    cuMemAddressFree(b->mc_va, b->alloc_size);
    cuMemRelease(b->mem_handle);
    // mc_handle is shared — only release if we created it? Actually cuMemRelease
    // on an imported handle is fine (decrements refcount)
    cuMemRelease(b->mc_handle);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    int rank, size;
    int num_iters = 100;
    int warmup = 10;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) num_iters = atoi(argv[1]);

    int device_count;
    cudaGetDeviceCount(&device_count);
    int dev = rank % device_count;
    CHECK_CUDA(cudaSetDevice(dev));
    CHECK_CU(cuInit(0));

    if (rank == 0)
        printf("Zero-CTA Barrier (NVLS Multicast + cuStreamBatchMemOp)\n"
               "Ranks: %d, Iterations: %d\n", size, num_iters);

    // Check multicast support
    int mc_supported = 0;
    CHECK_CU(cuDeviceGetAttribute(&mc_supported,
             CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, (CUdevice)dev));
    if (!mc_supported) {
        if (rank == 0)
            fprintf(stderr, "Error: GPU %d does not support NVLS multicast\n", dev);
        MPI_Finalize();
        return 1;
    }

    cudaStream_t cuda_stream;
    CHECK_CUDA(cudaStreamCreate(&cuda_stream));
    CUstream stream = (CUstream)cuda_stream;

    // Initialize NVLS barrier
    NVLSBarrier barrier;
    nvls_barrier_init(&barrier, rank, size, dev);

    // Timing
    cudaEvent_t* ev_start = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    cudaEvent_t* ev_end   = (cudaEvent_t*)malloc(num_iters * sizeof(cudaEvent_t));
    for (int i = 0; i < num_iters; i++) {
        CHECK_CUDA(cudaEventCreate(&ev_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_end[i]));
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Warm-up
    for (int i = 0; i < warmup; i++) {
        nvls_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Main test
    double* latencies = (double*)malloc(num_iters * sizeof(double));
    for (int iter = 0; iter < num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(ev_start[iter], cuda_stream));
        nvls_barrier_exec(&barrier, stream);
        CHECK_CUDA(cudaEventRecord(ev_end[iter], cuda_stream));
        CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    }

    // Statistics
    double sum = 0, mn = 1e9, mx = 0;
    for (int i = 0; i < num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
        double us = ms * 1000.0;
        latencies[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    double avg = sum / num_iters;

    for (int i = 0; i < num_iters - 1; i++)
        for (int j = i + 1; j < num_iters; j++)
            if (latencies[i] > latencies[j]) {
                double t = latencies[i]; latencies[i] = latencies[j]; latencies[j] = t;
            }
    double p50 = latencies[num_iters / 2];
    double p99 = latencies[(int)(num_iters * 0.99)];

    printf("Rank %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
           rank, avg, mn, mx, p50, p99);

    // Global stats
    MPI_Barrier(MPI_COMM_WORLD);
    double *all_avg = NULL, *all_min = NULL, *all_p50 = NULL, *all_p99 = NULL;
    if (rank == 0) {
        all_avg = (double*)malloc(size * sizeof(double));
        all_min = (double*)malloc(size * sizeof(double));
        all_p50 = (double*)malloc(size * sizeof(double));
        all_p99 = (double*)malloc(size * sizeof(double));
    }
    MPI_Gather(&avg, 1, MPI_DOUBLE, all_avg, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&mn,  1, MPI_DOUBLE, all_min, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p50, 1, MPI_DOUBLE, all_p50, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(&p99, 1, MPI_DOUBLE, all_p99, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double gavg = 0, gmin = 1e9, gp50 = 0, gp99 = 0;
        for (int i = 0; i < size; i++) {
            gavg += all_avg[i];
            if (all_min[i] < gmin) gmin = all_min[i];
            gp50 += all_p50[i];
            gp99 += all_p99[i];
        }
        gavg /= size; gp50 /= size; gp99 /= size;
        printf("========================================\n");
        printf("Zero-CTA Barrier (NVLS Multicast)\n");
        printf("Ranks: %d, Iterations: %d\n", size, num_iters);
        printf("Per barrier: 1 multicast write + %d local waits\n", size - 1);
        printf("Write: NVSwitch hardware broadcast (1 write → all peers)\n");
        printf("Wait:  local memory poll (no NVLink traversal)\n");
        printf("SM occupation: 0 CTA\n");
        printf("---\n");
        printf("Global avg:   %.2f us\n", gavg);
        printf("Global min:   %.2f us\n", gmin);
        printf("Global p50:   %.2f us\n", gp50);
        printf("Global p99:   %.2f us\n", gp99);
        printf("========================================\n");
        free(all_avg); free(all_min); free(all_p50); free(all_p99);
    }

    // Cleanup
    nvls_barrier_destroy(&barrier);
    for (int i = 0; i < num_iters; i++) {
        cudaEventDestroy(ev_start[i]);
        cudaEventDestroy(ev_end[i]);
    }
    free(ev_start); free(ev_end); free(latencies);
    cudaStreamDestroy(cuda_stream);
    MPI_Finalize();
    return 0;
}
