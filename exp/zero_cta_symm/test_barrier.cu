// Zero-CTA Barrier using Symmetric Memory + cuStreamBatchMemOp
// Single-process multi-GPU with pthread parallel launch
//
// Uses CUDA VMM APIs (cuMemCreate + cuMemMap) to create a unified
// virtual address space: all GPUs see the same VA layout, each GPU's
// physical memory mapped at the same offset.
//
// Write: local (own physical memory at sym_base + rank*4)
// Wait:  remote via NVLink (peer's physical memory at sym_base + peer*4)
// Same VA on all GPUs → no address lookup table needed.
//
// Per GPU per barrier: 1 local write + N-1 NVLink waits
// SM occupation: 0 CTA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define MAX_GPUS 16
#define MAX_ITERS 4096

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA RT error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); exit(1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult err = (call); \
    if (err != CUDA_SUCCESS) { \
        const char* errStr; \
        cuGetErrorString(err, &errStr); \
        fprintf(stderr, "CUDA Driver error at %s:%d: [%d] %s\n", __FILE__, __LINE__, \
                (int)err, errStr ? errStr : "unknown"); exit(1); \
    } \
} while(0)

struct PerGPUState {
    int dev;
    int nranks;
    CUcontext ctx;
    CUstream stream;
    cudaStream_t cuda_stream;

    // Symmetric VA: same base address on all GPUs
    // sym_va + rank * slot_size → this GPU's physical memory (local)
    // sym_va + peer * slot_size → peer's physical memory (via NVLink)
    CUdeviceptr sym_va;

    CUstreamBatchMemOpParams params[MAX_GPUS + 1];
    int num_ops;

    cudaEvent_t ev_start[MAX_ITERS];
    cudaEvent_t ev_end[MAX_ITERS];

    double avg, mn, mx, p50, p99;
};

// Shared globals
static pthread_barrier_t thread_barrier;
static int g_num_iters;
static int g_warmup;

void* gpu_thread_func(void* arg) {
    PerGPUState* g = (PerGPUState*)arg;
    CHECK_CU(cuCtxSetCurrent(g->ctx));

    // Warm-up
    for (int w = 0; w < g_warmup; w++) {
        uint32_t seq = w + 1;
        g->params[0].writeValue.value = seq;
        for (int i = 1; i < g->num_ops; i++)
            g->params[i].waitValue.value = seq;
        pthread_barrier_wait(&thread_barrier);
        CHECK_CU(cuStreamBatchMemOp(g->stream, g->num_ops, g->params, 0));
        CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));
        pthread_barrier_wait(&thread_barrier);
    }

    // Main test
    uint32_t base_seq = g_warmup;
    pthread_barrier_wait(&thread_barrier);

    for (int iter = 0; iter < g_num_iters; iter++) {
        uint32_t seq = base_seq + iter + 1;
        g->params[0].writeValue.value = seq;
        for (int i = 1; i < g->num_ops; i++)
            g->params[i].waitValue.value = seq;

        CHECK_CUDA(cudaEventRecord(g->ev_start[iter], g->cuda_stream));
        CHECK_CU(cuStreamBatchMemOp(g->stream, g->num_ops, g->params, 0));
        CHECK_CUDA(cudaEventRecord(g->ev_end[iter], g->cuda_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));

    // Stats
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(g_num_iters * sizeof(double));
    for (int i = 0; i < g_num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, g->ev_start[i], g->ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us;
        sum += us;
        if (us < mn) mn = us;
        if (us > mx) mx = us;
    }
    for (int i = 0; i < g_num_iters - 1; i++)
        for (int j = i + 1; j < g_num_iters; j++)
            if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
    g->avg = sum / g_num_iters;
    g->mn = mn; g->mx = mx;
    g->p50 = lats[g_num_iters / 2];
    g->p99 = lats[(int)(g_num_iters * 0.99)];
    free(lats);
    return NULL;
}

int main(int argc, char* argv[]) {
    g_num_iters = 100;
    g_warmup = 10;
    int nranks = 0;

    if (argc > 1) g_num_iters = atoi(argv[1]);
    if (argc > 2) nranks = atoi(argv[2]);
    if (g_num_iters > MAX_ITERS) { fprintf(stderr, "max %d iters\n", MAX_ITERS); return 1; }

    CHECK_CU(cuInit(0));

    int device_count;
    cudaGetDeviceCount(&device_count);
    if (nranks <= 0 || nranks > device_count) nranks = device_count;

    printf("Zero-CTA Barrier (Symmetric Memory + cuStreamBatchMemOp)\n");
    printf("GPUs: %d, Iterations: %d (pthread parallel launch)\n", nranks, g_num_iters);

    // ===== Create physical memory on each GPU =====
    // Each GPU gets one "slot" of size = granularity (minimum allocation unit)
    // Total symmetric region = nranks * slot_size

    CUmemAllocationProp mem_prop = {};
    mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    mem_prop.location.id = 0;

    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &mem_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("Memory granularity: %zu bytes\n", gran);

    // Each GPU's slot is one granularity unit (holds the flag)
    size_t slot_size = gran;
    size_t total_size = nranks * slot_size;

    CUmemGenericAllocationHandle mem_handles[MAX_GPUS];

    for (int d = 0; d < nranks; d++) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = d;
        CHECK_CU(cuMemCreate(&mem_handles[d], slot_size, &prop, 0));
    }

    // ===== Reserve SAME VA range on all GPUs, map all slots =====
    // VA layout: [slot0 | slot1 | ... | slotN-1]
    // slot_i backed by GPU i's physical memory

    // Reserve VA once (same address used on all GPU contexts)
    CUdeviceptr sym_base = 0;
    CHECK_CU(cuMemAddressReserve(&sym_base, total_size, gran, 0, 0));
    printf("Symmetric VA base: 0x%llx, total: %zu bytes\n",
           (unsigned long long)sym_base, total_size);

    // On each GPU context: map all slots and set access
    PerGPUState* gpus = (PerGPUState*)calloc(nranks, sizeof(PerGPUState));

    for (int d = 0; d < nranks; d++) {
        gpus[d].dev = d;
        gpus[d].nranks = nranks;

        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CU(cuCtxGetCurrent(&gpus[d].ctx));

        // Map each slot's physical memory at the correct offset
        for (int s = 0; s < nranks; s++) {
            CHECK_CU(cuMemMap(sym_base + s * slot_size, slot_size, 0, mem_handles[s], 0));
        }

        // Set read/write access to all slots from this GPU
        CUmemAccessDesc access_descs[MAX_GPUS];
        for (int s = 0; s < nranks; s++) {
            access_descs[s].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access_descs[s].location.id = d;  // this GPU gets access
            access_descs[s].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        CHECK_CU(cuMemSetAccess(sym_base, total_size, access_descs, 1));

        gpus[d].sym_va = sym_base;

        CHECK_CUDA(cudaStreamCreate(&gpus[d].cuda_stream));
        gpus[d].stream = (CUstream)gpus[d].cuda_stream;

        for (int i = 0; i < g_num_iters; i++) {
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_start[i]));
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_end[i]));
        }

        // Zero-init this GPU's slot
        CHECK_CU(cuMemsetD32(sym_base + d * slot_size, 0, slot_size / sizeof(uint32_t)));

        // Build batch params
        // Write: sym_base + rank * slot_size (first uint32 in my slot)
        // Wait:  sym_base + peer * slot_size (first uint32 in peer's slot, via NVLink)
        int op = 0;
        gpus[d].params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        gpus[d].params[op].writeValue.address = sym_base + d * slot_size;
        gpus[d].params[op].writeValue.value = 0;
        gpus[d].params[op].writeValue.flags = 0;
        op++;
        for (int r = 0; r < nranks; r++) {
            if (r == d) continue;
            gpus[d].params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            gpus[d].params[op].waitValue.address = sym_base + r * slot_size;
            gpus[d].params[op].waitValue.value = 0;
            gpus[d].params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            op++;
        }
        gpus[d].num_ops = op;
    }

    printf("Setup complete. Running with %d threads...\n", nranks);

    // Launch threads
    pthread_barrier_init(&thread_barrier, NULL, nranks);
    pthread_t threads[MAX_GPUS];
    for (int d = 0; d < nranks; d++)
        pthread_create(&threads[d], NULL, gpu_thread_func, &gpus[d]);
    for (int d = 0; d < nranks; d++)
        pthread_join(threads[d], NULL);
    pthread_barrier_destroy(&thread_barrier);

    // Print results
    double gavg = 0, gmin = 1e9, gp50 = 0, gp99 = 0;
    for (int d = 0; d < nranks; d++) {
        printf("GPU %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
               d, gpus[d].avg, gpus[d].mn, gpus[d].mx, gpus[d].p50, gpus[d].p99);
        gavg += gpus[d].avg;
        if (gpus[d].mn < gmin) gmin = gpus[d].mn;
        gp50 += gpus[d].p50;
        gp99 += gpus[d].p99;
    }
    gavg /= nranks; gp50 /= nranks; gp99 /= nranks;

    printf("========================================\n");
    printf("Zero-CTA Barrier (Symmetric Memory)\n");
    printf("GPUs: %d, Iterations: %d\n", nranks, g_num_iters);
    printf("Slot size: %zu bytes, Total: %zu bytes\n", slot_size, total_size);
    printf("Per barrier: 1 local write + %d NVLink waits (same VA)\n", nranks - 1);
    printf("SM occupation: 0 CTA\n");
    printf("---\n");
    printf("Global avg:   %.2f us\n", gavg);
    printf("Global min:   %.2f us\n", gmin);
    printf("Global p50:   %.2f us\n", gp50);
    printf("Global p99:   %.2f us\n", gp99);
    printf("========================================\n");

    // Cleanup
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        for (int i = 0; i < g_num_iters; i++) {
            cudaEventDestroy(gpus[d].ev_start[i]);
            cudaEventDestroy(gpus[d].ev_end[i]);
        }
        cudaStreamDestroy(gpus[d].cuda_stream);
        // Unmap all slots from this GPU's context
        for (int s = 0; s < nranks; s++) {
            cuMemUnmap(sym_base + s * slot_size, slot_size);
        }
    }
    cuMemAddressFree(sym_base, total_size);
    for (int d = 0; d < nranks; d++)
        cuMemRelease(mem_handles[d]);
    free(gpus);
    return 0;
}
