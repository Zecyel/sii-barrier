// Zero-CTA Barrier using NVLS Multicast + cuStreamBatchMemOp
// Single-process multi-GPU version (no MPI, no IMEX daemon needed)
//
// One process controls all GPUs. Each GPU has its own stream.
// Multicast object created in-process — no export/import needed.
//
// Per GPU per barrier: 1 multicast write + N-1 local waits
// SM occupation: 0 CTA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define MAX_GPUS 16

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
    CUcontext ctx;
    CUstream stream;
    cudaEvent_t ev_start[4096];  // max iters
    cudaEvent_t ev_end[4096];

    CUdeviceptr mc_va;      // multicast-mapped VA (writes broadcast via NVSwitch)
    CUdeviceptr local_va;   // local physical memory VA (reads are local)
    CUmemGenericAllocationHandle mem_handle;

    CUstreamBatchMemOpParams params[MAX_GPUS + 1];
    int num_ops;
};

int main(int argc, char* argv[]) {
    int num_iters = 100;
    int warmup = 10;
    int nranks = 0;  // auto-detect

    if (argc > 1) num_iters = atoi(argv[1]);
    if (argc > 2) nranks = atoi(argv[2]);

    if (num_iters > 4096) { fprintf(stderr, "max 4096 iters\n"); return 1; }

    CHECK_CU(cuInit(0));

    int device_count;
    cudaGetDeviceCount(&device_count);
    if (nranks <= 0 || nranks > device_count) nranks = device_count;

    printf("Zero-CTA Barrier (NVLS Multicast + cuStreamBatchMemOp)\n");
    printf("GPUs: %d, Iterations: %d (single-process, no MPI)\n", nranks, num_iters);

    // Check multicast support on GPU 0
    int mc_supported = 0;
    CUdevice cu_dev0;
    CHECK_CU(cuDeviceGet(&cu_dev0, 0));
    CHECK_CU(cuDeviceGetAttribute(&mc_supported,
             CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, cu_dev0));
    if (!mc_supported) {
        fprintf(stderr, "Error: GPU 0 does not support NVLS multicast\n");
        return 1;
    }

    // Query multicast granularity
    CUmulticastObjectProp mc_prop = {};
    mc_prop.numDevices = (unsigned int)nranks;
    mc_prop.size = nranks * sizeof(uint32_t);
    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;  // no export needed (single process)
    mc_prop.flags = 0;

    size_t mc_gran = 0;
    CHECK_CU(cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    printf("Multicast granularity: %zu bytes\n", mc_gran);

    size_t alloc_size = ((nranks * sizeof(uint32_t) + mc_gran - 1) / mc_gran) * mc_gran;
    mc_prop.size = alloc_size;

    // Create multicast object
    CUmemGenericAllocationHandle mc_handle;
    CHECK_CU(cuMulticastCreate(&mc_handle, &mc_prop));

    // Add all devices
    for (int d = 0; d < nranks; d++) {
        CUdevice cu_dev;
        CHECK_CU(cuDeviceGet(&cu_dev, d));
        CHECK_CU(cuMulticastAddDevice(mc_handle, cu_dev));
    }

    // Per-GPU setup
    PerGPUState* gpus = (PerGPUState*)calloc(nranks, sizeof(PerGPUState));

    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CU(cuCtxGetCurrent(&gpus[d].ctx));

        // Create stream
        cudaStream_t cs;
        CHECK_CUDA(cudaStreamCreate(&cs));
        gpus[d].stream = (CUstream)cs;

        // Create timing events
        for (int i = 0; i < num_iters; i++) {
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_start[i]));
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_end[i]));
        }

        // Allocate physical memory on this GPU
        CUmemAllocationProp mem_prop = {};
        mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mem_prop.location.id = d;

        CHECK_CU(cuMemCreate(&gpus[d].mem_handle, alloc_size, &mem_prop, 0));

        // Bind to multicast
        CHECK_CU(cuMulticastBindMem(mc_handle, 0, gpus[d].mem_handle, 0, alloc_size, 0));

        // Map multicast VA
        CHECK_CU(cuMemAddressReserve(&gpus[d].mc_va, alloc_size, mc_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].mc_va, alloc_size, 0, mc_handle, 0));

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = d;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU(cuMemSetAccess(gpus[d].mc_va, alloc_size, &access, 1));

        // Map local VA (direct mapping of this GPU's physical memory)
        size_t mem_gran = 0;
        CHECK_CU(cuMemGetAllocationGranularity(&mem_gran, &mem_prop,
                 CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        CHECK_CU(cuMemAddressReserve(&gpus[d].local_va, alloc_size, mem_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].local_va, alloc_size, 0, gpus[d].mem_handle, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].local_va, alloc_size, &access, 1));

        // Zero-init
        CHECK_CU(cuMemsetD32(gpus[d].local_va, 0, alloc_size / sizeof(uint32_t)));

        // Build batch params
        int op = 0;
        // Write my flag via multicast (NVSwitch broadcasts to all)
        gpus[d].params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        gpus[d].params[op].writeValue.address = gpus[d].mc_va + d * sizeof(uint32_t);
        gpus[d].params[op].writeValue.value = 0;
        gpus[d].params[op].writeValue.flags = 0;
        op++;
        // Wait on local memory for each peer's flag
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

    printf("Setup complete. Running barrier test...\n");

    // ========== Warm-up ==========
    for (int w = 0; w < warmup; w++) {
        uint32_t seq = w + 1;
        for (int d = 0; d < nranks; d++) {
            CHECK_CUDA(cudaSetDevice(d));
            gpus[d].params[0].writeValue.value = seq;
            for (int i = 1; i < gpus[d].num_ops; i++)
                gpus[d].params[i].waitValue.value = seq;
            CHECK_CU(cuStreamBatchMemOp(gpus[d].stream, gpus[d].num_ops, gpus[d].params, 0));
        }
        for (int d = 0; d < nranks; d++) {
            CHECK_CUDA(cudaSetDevice(d));
            CHECK_CUDA(cudaStreamSynchronize((cudaStream_t)gpus[d].stream));
        }
    }

    // ========== Main test ==========
    uint32_t base_seq = warmup;
    for (int iter = 0; iter < num_iters; iter++) {
        uint32_t seq = base_seq + iter + 1;

        // Record start on all GPUs, then issue barrier, then record end
        for (int d = 0; d < nranks; d++) {
            CHECK_CUDA(cudaSetDevice(d));
            CHECK_CUDA(cudaEventRecord(gpus[d].ev_start[iter], (cudaStream_t)gpus[d].stream));

            gpus[d].params[0].writeValue.value = seq;
            for (int i = 1; i < gpus[d].num_ops; i++)
                gpus[d].params[i].waitValue.value = seq;
            CHECK_CU(cuStreamBatchMemOp(gpus[d].stream, gpus[d].num_ops, gpus[d].params, 0));

            CHECK_CUDA(cudaEventRecord(gpus[d].ev_end[iter], (cudaStream_t)gpus[d].stream));
        }

        // Sync all GPUs
        for (int d = 0; d < nranks; d++) {
            CHECK_CUDA(cudaSetDevice(d));
            CHECK_CUDA(cudaStreamSynchronize((cudaStream_t)gpus[d].stream));
        }
    }

    // ========== Statistics ==========
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        double sum = 0, mn = 1e9, mx = 0;
        double* lats = (double*)malloc(num_iters * sizeof(double));

        for (int i = 0; i < num_iters; i++) {
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, gpus[d].ev_start[i], gpus[d].ev_end[i]));
            double us = ms * 1000.0;
            lats[i] = us;
            sum += us;
            if (us < mn) mn = us;
            if (us > mx) mx = us;
        }
        // Sort for percentiles
        for (int i = 0; i < num_iters - 1; i++)
            for (int j = i + 1; j < num_iters; j++)
                if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }

        printf("GPU %d: avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n",
               d, sum / num_iters, mn, mx, lats[num_iters / 2],
               lats[(int)(num_iters * 0.99)]);
        free(lats);
    }

    // Global summary (average across all GPUs)
    double gavg = 0, gmin = 1e9, gp50 = 0;
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        double sum = 0, mn = 1e9;
        double* lats = (double*)malloc(num_iters * sizeof(double));
        for (int i = 0; i < num_iters; i++) {
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, gpus[d].ev_start[i], gpus[d].ev_end[i]));
            double us = ms * 1000.0;
            lats[i] = us;
            sum += us;
            if (us < mn) mn = us;
        }
        for (int i = 0; i < num_iters - 1; i++)
            for (int j = i + 1; j < num_iters; j++)
                if (lats[i] > lats[j]) { double t = lats[i]; lats[i] = lats[j]; lats[j] = t; }
        gavg += sum / num_iters;
        if (mn < gmin) gmin = mn;
        gp50 += lats[num_iters / 2];
        free(lats);
    }
    gavg /= nranks;
    gp50 /= nranks;

    printf("========================================\n");
    printf("Zero-CTA Barrier (NVLS Multicast)\n");
    printf("GPUs: %d, Iterations: %d\n", nranks, num_iters);
    printf("Alloc size: %zu bytes (granularity: %zu)\n", alloc_size, mc_gran);
    printf("Per barrier: 1 multicast write + %d local waits\n", nranks - 1);
    printf("SM occupation: 0 CTA\n");
    printf("---\n");
    printf("Global avg:   %.2f us\n", gavg);
    printf("Global min:   %.2f us\n", gmin);
    printf("Global p50:   %.2f us\n", gp50);
    printf("========================================\n");

    // Cleanup
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        cuMemUnmap(gpus[d].local_va, alloc_size);
        cuMemAddressFree(gpus[d].local_va, alloc_size);
        cuMemUnmap(gpus[d].mc_va, alloc_size);
        cuMemAddressFree(gpus[d].mc_va, alloc_size);
        cuMemRelease(gpus[d].mem_handle);
        for (int i = 0; i < num_iters; i++) {
            cudaEventDestroy(gpus[d].ev_start[i]);
            cudaEventDestroy(gpus[d].ev_end[i]);
        }
        cudaStreamDestroy((cudaStream_t)gpus[d].stream);
    }
    cuMemRelease(mc_handle);
    free(gpus);

    return 0;
}
