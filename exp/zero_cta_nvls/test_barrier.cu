// Zero-CTA Barrier using NVLS Multicast + cuStreamBatchMemOp
// Single-process multi-GPU with pthread parallel launch
//
// Fix for CPU serial stagger: each GPU gets its own pthread,
// all threads issue cuStreamBatchMemOp simultaneously.
//
// Per GPU per barrier: 1 multicast write + N-1 local waits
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

    CUdeviceptr mc_va;
    CUdeviceptr local_va;
    CUmemGenericAllocationHandle mem_handle;

    CUstreamBatchMemOpParams params[MAX_GPUS + 1];
    int num_ops;

    // Per-iteration timing
    cudaEvent_t ev_start[MAX_ITERS];
    cudaEvent_t ev_end[MAX_ITERS];

    // Results
    double avg, mn, mx, p50, p99;
};

// Shared state for pthread barrier (CPU-side sync)
static pthread_barrier_t thread_barrier;
static int g_num_iters;
static int g_warmup;

// Thread function: each thread owns one GPU and runs barriers
void* gpu_thread_func(void* arg) {
    PerGPUState* g = (PerGPUState*)arg;
    int d = g->dev;
    int nranks = g->nranks;

    CHECK_CU(cuCtxSetCurrent(g->ctx));

    // ===== Warm-up =====
    for (int w = 0; w < g_warmup; w++) {
        uint32_t seq = w + 1;
        g->params[0].writeValue.value = seq;
        for (int i = 1; i < g->num_ops; i++)
            g->params[i].waitValue.value = seq;

        pthread_barrier_wait(&thread_barrier);  // sync all threads before issuing
        CHECK_CU(cuStreamBatchMemOp(g->stream, g->num_ops, g->params, 0));
        CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));
        pthread_barrier_wait(&thread_barrier);  // sync before next warmup
    }

    // ===== Main test =====
    uint32_t base_seq = g_warmup;

    pthread_barrier_wait(&thread_barrier);  // sync once before test starts

    for (int iter = 0; iter < g_num_iters; iter++) {
        uint32_t seq = base_seq + iter + 1;
        g->params[0].writeValue.value = seq;
        for (int i = 1; i < g->num_ops; i++)
            g->params[i].waitValue.value = seq;

        // No CPU sync between iterations — GPU WAIT_VALUE_GEQ handles correctness
        CHECK_CUDA(cudaEventRecord(g->ev_start[iter], g->cuda_stream));
        CHECK_CU(cuStreamBatchMemOp(g->stream, g->num_ops, g->params, 0));
        CHECK_CUDA(cudaEventRecord(g->ev_end[iter], g->cuda_stream));
    }

    // Sync GPU after all iterations
    CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));

    // ===== Collect stats =====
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
    g->mn = mn;
    g->mx = mx;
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

    printf("Zero-CTA Barrier (NVLS Multicast + cuStreamBatchMemOp)\n");
    printf("GPUs: %d, Iterations: %d (pthread parallel launch)\n", nranks, g_num_iters);

    // Check multicast support
    CUdevice cu_dev0;
    CHECK_CU(cuDeviceGet(&cu_dev0, 0));
    int mc_supported = 0;
    CHECK_CU(cuDeviceGetAttribute(&mc_supported,
             CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, cu_dev0));
    if (!mc_supported) {
        fprintf(stderr, "Error: GPU does not support NVLS multicast\n");
        return 1;
    }

    // Query granularity
    CUmulticastObjectProp mc_prop = {};
    mc_prop.numDevices = (unsigned int)nranks;
    mc_prop.size = nranks * sizeof(uint32_t);
    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
    mc_prop.flags = 0;

    size_t mc_gran = 0;
    CHECK_CU(cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    printf("Multicast granularity: %zu bytes\n", mc_gran);

    size_t alloc_size = ((nranks * sizeof(uint32_t) + mc_gran - 1) / mc_gran) * mc_gran;
    mc_prop.size = alloc_size;

    // Create multicast object
    CUmemGenericAllocationHandle mc_handle;
    CHECK_CU(cuMulticastCreate(&mc_handle, &mc_prop));

    for (int d = 0; d < nranks; d++) {
        CUdevice cu_dev;
        CHECK_CU(cuDeviceGet(&cu_dev, d));
        CHECK_CU(cuMulticastAddDevice(mc_handle, cu_dev));
    }

    // Per-GPU setup
    PerGPUState* gpus = (PerGPUState*)calloc(nranks, sizeof(PerGPUState));

    for (int d = 0; d < nranks; d++) {
        gpus[d].dev = d;
        gpus[d].nranks = nranks;

        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CU(cuCtxGetCurrent(&gpus[d].ctx));

        CHECK_CUDA(cudaStreamCreate(&gpus[d].cuda_stream));
        gpus[d].stream = (CUstream)gpus[d].cuda_stream;

        for (int i = 0; i < g_num_iters; i++) {
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_start[i]));
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_end[i]));
        }

        // Physical memory
        CUmemAllocationProp mem_prop = {};
        mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mem_prop.location.id = d;

        CHECK_CU(cuMemCreate(&gpus[d].mem_handle, alloc_size, &mem_prop, 0));
        CHECK_CU(cuMulticastBindMem(mc_handle, 0, gpus[d].mem_handle, 0, alloc_size, 0));

        // Map multicast VA
        CHECK_CU(cuMemAddressReserve(&gpus[d].mc_va, alloc_size, mc_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].mc_va, alloc_size, 0, mc_handle, 0));
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = d;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU(cuMemSetAccess(gpus[d].mc_va, alloc_size, &access, 1));

        // Map local VA
        size_t mem_gran = 0;
        CHECK_CU(cuMemGetAllocationGranularity(&mem_gran, &mem_prop,
                 CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        CHECK_CU(cuMemAddressReserve(&gpus[d].local_va, alloc_size, mem_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].local_va, alloc_size, 0, gpus[d].mem_handle, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].local_va, alloc_size, &access, 1));

        CHECK_CU(cuMemsetD32(gpus[d].local_va, 0, alloc_size / sizeof(uint32_t)));

        // Build batch params
        int op = 0;
        gpus[d].params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        gpus[d].params[op].writeValue.address = gpus[d].mc_va + d * sizeof(uint32_t);
        gpus[d].params[op].writeValue.value = 0;
        gpus[d].params[op].writeValue.flags = 0;
        op++;
        for (int r = 0; r < nranks; r++) {
            if (r == d) continue;
            gpus[d].params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            gpus[d].params[op].waitValue.address = gpus[d].local_va + r * sizeof(uint32_t);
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
    for (int d = 0; d < nranks; d++) {
        pthread_create(&threads[d], NULL, gpu_thread_func, &gpus[d]);
    }
    for (int d = 0; d < nranks; d++) {
        pthread_join(threads[d], NULL);
    }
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
    printf("Zero-CTA Barrier (NVLS Multicast)\n");
    printf("GPUs: %d, Iterations: %d\n", nranks, g_num_iters);
    printf("Alloc: %zu bytes (gran: %zu)\n", alloc_size, mc_gran);
    printf("Per barrier: 1 multicast write + %d local waits\n", nranks - 1);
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
        cuMemUnmap(gpus[d].local_va, alloc_size);
        cuMemAddressFree(gpus[d].local_va, alloc_size);
        cuMemUnmap(gpus[d].mc_va, alloc_size);
        cuMemAddressFree(gpus[d].mc_va, alloc_size);
        cuMemRelease(gpus[d].mem_handle);
        for (int i = 0; i < g_num_iters; i++) {
            cudaEventDestroy(gpus[d].ev_start[i]);
            cudaEventDestroy(gpus[d].ev_end[i]);
        }
        cudaStreamDestroy(gpus[d].cuda_stream);
    }
    cuMemRelease(mc_handle);
    free(gpus);
    return 0;
}
