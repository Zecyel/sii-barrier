// Quick test: can we register GPU memory with ibverbs?
// If nvidia-peermem kernel module is loaded, this succeeds → GPUDirect RDMA works.

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

int main() {
    // 1. Alloc GPU memory
    cudaSetDevice(0);
    void* d_buf = NULL;
    cudaError_t cerr = cudaMalloc(&d_buf, 4096);
    if (cerr != cudaSuccess) {
        printf("cudaMalloc failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }
    printf("GPU buffer: %p\n", d_buf);

    // 2. Open IB device
    int num_devs;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
        printf("No IB devices found\n");
        return 1;
    }

    struct ibv_device* ib_dev = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(ibv_get_device_name(dev_list[i]), "mlx5_0") == 0) {
            ib_dev = dev_list[i];
            break;
        }
    }
    if (!ib_dev) { printf("mlx5_0 not found\n"); return 1; }

    struct ibv_context* ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);
    if (!ctx) { printf("ibv_open_device failed\n"); return 1; }

    struct ibv_pd* pd = ibv_alloc_pd(ctx);
    if (!pd) { printf("ibv_alloc_pd failed\n"); return 1; }

    // 3. Try to register GPU memory
    struct ibv_mr* mr = ibv_reg_mr(pd, d_buf, 4096,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);

    if (mr) {
        printf("SUCCESS: GPUDirect RDMA is available!\n");
        printf("  GPU MR: lkey=0x%x rkey=0x%x addr=%p len=%zu\n",
               mr->lkey, mr->rkey, mr->addr, mr->length);
        ibv_dereg_mr(mr);
    } else {
        printf("FAILED: ibv_reg_mr with GPU memory failed.\n");
        printf("  GPUDirect RDMA NOT available (nvidia-peermem not loaded).\n");
        printf("  Falling back to host memory approach.\n");
    }

    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    cudaFree(d_buf);
    return mr ? 0 : 1;
}
