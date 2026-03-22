// Hierarchical Barrier: NVLS Multicast intra-node + ibverbs RDMA inter-node
//
// Key advantages over IPC-based intra-node:
//   - NVLS multicast: 1 write propagates to ALL peers via NVLink hardware multicast
//     (vs N-1 point-to-point NVLink reads in the IPC approach)
//   - Phase 3 release: 1 multicast write releases ALL local GPUs (O(1) vs O(N))
//   - Lower NVLink traffic and more uniform arrival times
//
// Architecture: single process per node, one pthread per GPU
//   - Phase 1: NVLS multicast write + local wait (zero-CTA, ~3-7 us)
//   - Phase 2: ibverbs RDMA between representative GPUs (~6 us)
//   - Phase 3: NVLS multicast write for release (zero-CTA, ~1-2 us)
//
// SM occupation: 0 CTA (all phases use Copy Engine only)
//
// Usage:
//   Single-node:  ./test_barrier [iters] [ngpus]
//   Multi-node:   NODE_ID=0 NUM_NODES=2 SHARED_DIR=/shared ./test_barrier [iters] [ngpus]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <sys/stat.h>

#define MAX_GPUS 16
#define MAX_ITERS 4096
#define IB_DEVICE "mlx5_0"
#define IB_PORT 1
#define IB_GID_INDEX 3

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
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

// ============================================================
// File-based barrier (for multi-node coordination)
// ============================================================
void file_barrier(int node_id, int num_nodes, const char* dir, const char* tag) {
    char p[512];
    snprintf(p, sizeof(p), "%s/.nvls_%s_n%d", dir, tag, node_id);
    FILE* f = fopen(p, "w"); fprintf(f, "1"); fclose(f);
    for (int n = 0; n < num_nodes; n++) {
        snprintf(p, sizeof(p), "%s/.nvls_%s_n%d", dir, tag, n);
        while (access(p, F_OK) != 0) usleep(1000);
    }
    usleep(50000);
}
void file_cleanup(int nid, int nn, const char* dir, const char* tag) {
    if (nid == 0) { char p[512]; for (int n = 0; n < nn; n++) {
        snprintf(p, sizeof(p), "%s/.nvls_%s_n%d", dir, tag, n); unlink(p); } }
}

// ============================================================
// ibverbs RDMA barrier (for inter-node Phase 2)
// ============================================================
struct QPInfo {
    uint32_t qpn, psn, rkey;
    uint64_t addr;
    union ibv_gid gid;
};

struct RDMABarrier {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr;

    volatile uint32_t* local_flag;
    uint32_t seq;

    uint32_t peer_qpn, peer_rkey;
    uint64_t peer_addr;
};

int rdma_init(RDMABarrier* b, int node_id, int num_nodes, const char* shared_dir) {
    int num_devs;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    struct ibv_device* ib_dev = NULL;
    for (int i = 0; i < num_devs; i++)
        if (strcmp(ibv_get_device_name(dev_list[i]), IB_DEVICE) == 0) { ib_dev = dev_list[i]; break; }
    if (!ib_dev) { fprintf(stderr, "IB device %s not found\n", IB_DEVICE); return -1; }
    b->ctx = ibv_open_device(ib_dev);
    ibv_free_device_list(dev_list);

    b->pd = ibv_alloc_pd(b->ctx);
    b->cq = ibv_create_cq(b->ctx, 16, NULL, NULL, 0);

    posix_memalign((void**)&b->local_flag, 64, sizeof(uint32_t));
    *b->local_flag = 0;
    b->seq = 0;

    b->mr = ibv_reg_mr(b->pd, (void*)b->local_flag, sizeof(uint32_t),
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!b->mr) { fprintf(stderr, "ibv_reg_mr failed\n"); return -1; }

    struct ibv_qp_init_attr qp_attr = {};
    qp_attr.send_cq = b->cq; qp_attr.recv_cq = b->cq;
    qp_attr.qp_type = IBV_QPT_RC;
    qp_attr.cap.max_send_wr = 16; qp_attr.cap.max_recv_wr = 16;
    qp_attr.cap.max_send_sge = 1; qp_attr.cap.max_recv_sge = 1;
    qp_attr.cap.max_inline_data = 64;
    b->qp = ibv_create_qp(b->pd, &qp_attr);
    if (!b->qp) { fprintf(stderr, "ibv_create_qp failed\n"); return -1; }

    union ibv_gid local_gid;
    ibv_query_gid(b->ctx, IB_PORT, IB_GID_INDEX, &local_gid);

    QPInfo my_info;
    my_info.qpn = b->qp->qp_num;
    my_info.psn = rand() & 0xFFFFFF;
    my_info.rkey = b->mr->rkey;
    my_info.addr = (uint64_t)b->local_flag;
    my_info.gid = local_gid;

    char path[512];
    snprintf(path, sizeof(path), "%s/.nvls_qpinfo_n%d", shared_dir, node_id);
    FILE* f = fopen(path, "wb");
    fwrite(&my_info, sizeof(my_info), 1, f);
    fflush(f); fsync(fileno(f)); fclose(f);

    file_barrier(node_id, num_nodes, shared_dir, "qp");

    int peer_id = 1 - node_id;
    QPInfo peer_info;
    snprintf(path, sizeof(path), "%s/.nvls_qpinfo_n%d", shared_dir, peer_id);
    for (int retry = 0; retry < 100; retry++) {
        f = fopen(path, "rb");
        if (f && (fseek(f, 0, SEEK_END), ftell(f)) >= (long)sizeof(QPInfo)) {
            fseek(f, 0, SEEK_SET); fread(&peer_info, sizeof(peer_info), 1, f);
            fclose(f); break;
        }
        if (f) fclose(f);
        usleep(100000);
    }
    b->peer_qpn = peer_info.qpn;
    b->peer_rkey = peer_info.rkey;
    b->peer_addr = peer_info.addr;

    // QP state: RESET → INIT → RTR → RTS
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_INIT; a.pkey_index = 0;
      a.port_num = IB_PORT; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096;
      a.dest_qp_num = peer_info.qpn; a.rq_psn = peer_info.psn;
      a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
      a.ah_attr.port_num = IB_PORT; a.ah_attr.is_global = 1;
      a.ah_attr.grh.dgid = peer_info.gid; a.ah_attr.grh.sgid_index = IB_GID_INDEX;
      a.ah_attr.grh.hop_limit = 64;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|
        IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14;
      a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = my_info.psn; a.max_rd_atomic = 1;
      ibv_modify_qp(b->qp, &a, IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|
        IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC); }

    file_barrier(node_id, num_nodes, shared_dir, "rts");

    if (node_id == 0) {
        for (int n = 0; n < num_nodes; n++) {
            snprintf(path, sizeof(path), "%s/.nvls_qpinfo_n%d", shared_dir, n); unlink(path);
        }
        file_cleanup(0, num_nodes, shared_dir, "qp");
        file_cleanup(0, num_nodes, shared_dir, "rts");
    }
    return 0;
}

void rdma_barrier_exec(RDMABarrier* b) {
    b->seq++;
    uint32_t seq = b->seq;

    struct ibv_sge sge = {};
    sge.addr = (uint64_t)&seq; sge.length = sizeof(uint32_t); sge.lkey = 0;

    struct ibv_send_wr wr = {};
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr.wr.rdma.remote_addr = b->peer_addr;
    wr.wr.rdma.rkey = b->peer_rkey;
    wr.sg_list = &sge; wr.num_sge = 1;

    struct ibv_send_wr* bad_wr;
    ibv_post_send(b->qp, &wr, &bad_wr);
    struct ibv_wc wc;
    while (ibv_poll_cq(b->cq, 1, &wc) < 1) {}
    while (*b->local_flag < seq) {}
}

void rdma_destroy(RDMABarrier* b) {
    if (b->qp) ibv_destroy_qp(b->qp);
    if (b->mr) ibv_dereg_mr(b->mr);
    if (b->cq) ibv_destroy_cq(b->cq);
    if (b->pd) ibv_dealloc_pd(b->pd);
    if (b->ctx) ibv_close_device(b->ctx);
    free((void*)b->local_flag);
}

// ============================================================
// Per-GPU state
// ============================================================
struct PerGPUState {
    int dev;
    int gpu_id;     // local GPU index (0..nranks-1)
    int nranks;
    CUcontext ctx;
    CUstream stream;
    cudaStream_t cuda_stream;

    // NVLS multicast VAs
    CUdeviceptr mc_arr_va;    // multicast VA for arrival flags
    CUdeviceptr local_arr_va; // local VA for arrival flags
    CUdeviceptr mc_rel_va;    // multicast VA for release flag
    CUdeviceptr local_rel_va; // local VA for release flag

    // Phase 1: 1 multicast write + N-1 local waits
    CUstreamBatchMemOpParams p1_params[MAX_GPUS + 1];
    int p1_ops;

    // Phase 1 split (for representative overlap)
    CUstreamBatchMemOpParams p1_write[1];
    int p1_write_n;
    CUstreamBatchMemOpParams p1_wait[MAX_GPUS];
    int p1_wait_n;

    // Phase 3: 1 multicast write (rep) or 1 local wait (non-rep)
    CUstreamBatchMemOpParams p3_params[2];
    int p3_ops;

    // Host-mapped GPU→CPU signal (representative only)
    volatile uint32_t* h_gpu_done;
    CUdeviceptr d_gpu_done;
    volatile uint32_t* h_rdma_done;
    CUdeviceptr d_rdma_done;

    // Per-iteration timing
    cudaEvent_t ev_start[MAX_ITERS];
    cudaEvent_t ev_end[MAX_ITERS];

    // Results
    double avg, mn, mx, p50, p99;
};

// Shared state
static pthread_barrier_t thread_barrier;
static int g_num_iters;
static int g_warmup;
static int g_num_nodes;
static int g_node_id;
static RDMABarrier g_rdma;

// ============================================================
// Thread function
// ============================================================
void* gpu_thread_func(void* arg) {
    PerGPUState* g = (PerGPUState*)arg;
    int d = g->gpu_id;
    int nranks = g->nranks;
    int is_rep = (d == 0);

    CHECK_CU(cuCtxSetCurrent(g->ctx));

    uint32_t intra_seq = 0;
    uint32_t gpu_done_seq = 0;
    uint32_t rdma_done_seq = 0;

    // ===== Warm-up =====
    for (int w = 0; w < g_warmup; w++) {
        intra_seq++;
        g->p1_params[0].writeValue.value = intra_seq;
        for (int i = 1; i < g->p1_ops; i++)
            g->p1_params[i].waitValue.value = intra_seq;

        pthread_barrier_wait(&thread_barrier);
        CHECK_CU(cuStreamBatchMemOp(g->stream, g->p1_ops, g->p1_params, 0));
        CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));

        // Phase 2 (representative only, multi-node)
        if (is_rep && g_num_nodes > 1) {
            rdma_barrier_exec(&g_rdma);
        }
        pthread_barrier_wait(&thread_barrier);

        // Phase 3
        if (g_num_nodes > 1) {
            if (is_rep) {
                g->p3_params[0].writeValue.value = intra_seq;
            } else {
                g->p3_params[0].waitValue.value = intra_seq;
            }
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p3_ops, g->p3_params, 0));
            CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));
        }
        pthread_barrier_wait(&thread_barrier);
    }

    // Reset
    intra_seq = 0; gpu_done_seq = 0; rdma_done_seq = 0;
    CHECK_CU(cuMemsetD32(g->local_arr_va, 0, nranks));
    CHECK_CU(cuMemsetD32(g->local_rel_va, 0, 1));
    if (is_rep && g_num_nodes > 1) {
        g_rdma.seq = 0; *g_rdma.local_flag = 0;
        *g->h_gpu_done = 0; *g->h_rdma_done = 0;
    }
    pthread_barrier_wait(&thread_barrier);

    // ===== Main test =====
    pthread_barrier_wait(&thread_barrier);

    for (int iter = 0; iter < g_num_iters; iter++) {
        CHECK_CUDA(cudaEventRecord(g->ev_start[iter], g->cuda_stream));
        intra_seq++;

        if (g_num_nodes > 1 && is_rep) {
            // OVERLAPPED: multicast write → signal CPU → wait peers → wait RDMA → release
            g->p1_write[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p1_write_n, g->p1_write, 0));

            gpu_done_seq++;
            CHECK_CU(cuStreamWriteValue32(g->stream, g->d_gpu_done, gpu_done_seq, 0));

            for (int i = 0; i < g->p1_wait_n; i++) g->p1_wait[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p1_wait_n, g->p1_wait, 0));

            // CPU: wait for GPU signal, then RDMA
            while (*g->h_gpu_done < gpu_done_seq) {}
            rdma_barrier_exec(&g_rdma);

            rdma_done_seq++;
            *g->h_rdma_done = rdma_done_seq;
            CHECK_CU(cuStreamWaitValue32(g->stream, g->d_rdma_done, rdma_done_seq,
                     CU_STREAM_WAIT_VALUE_GEQ));

            // Phase 3: single multicast write releases ALL local GPUs
            g->p3_params[0].writeValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p3_ops, g->p3_params, 0));

        } else if (g_num_nodes > 1) {
            // Non-representative: Phase 1 + Phase 3 wait
            g->p1_params[0].writeValue.value = intra_seq;
            for (int i = 1; i < g->p1_ops; i++) g->p1_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p1_ops, g->p1_params, 0));

            g->p3_params[0].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p3_ops, g->p3_params, 0));

        } else {
            // Single-node: just Phase 1
            g->p1_params[0].writeValue.value = intra_seq;
            for (int i = 1; i < g->p1_ops; i++) g->p1_params[i].waitValue.value = intra_seq;
            CHECK_CU(cuStreamBatchMemOp(g->stream, g->p1_ops, g->p1_params, 0));
        }

        CHECK_CUDA(cudaEventRecord(g->ev_end[iter], g->cuda_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(g->cuda_stream));

    // ===== Collect stats =====
    double sum = 0, mn = 1e9, mx = 0;
    double* lats = (double*)malloc(g_num_iters * sizeof(double));
    for (int i = 0; i < g_num_iters; i++) {
        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, g->ev_start[i], g->ev_end[i]));
        double us = ms * 1000.0;
        lats[i] = us; sum += us;
        if (us < mn) mn = us; if (us > mx) mx = us;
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

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    g_num_iters = 100;
    g_warmup = 10;
    int nranks = 0;

    if (argc > 1) g_num_iters = atoi(argv[1]);
    if (argc > 2) nranks = atoi(argv[2]);
    if (g_num_iters > MAX_ITERS) { fprintf(stderr, "max %d iters\n", MAX_ITERS); return 1; }

    char* env_node_id   = getenv("NODE_ID");
    char* env_num_nodes = getenv("NUM_NODES");
    char* env_shared    = getenv("SHARED_DIR");
    g_node_id   = env_node_id   ? atoi(env_node_id)   : 0;
    g_num_nodes = env_num_nodes ? atoi(env_num_nodes) : 1;
    const char* shared_dir = env_shared ? env_shared : "/tmp";

    CHECK_CU(cuInit(0));

    int device_count;
    cudaGetDeviceCount(&device_count);
    if (nranks <= 0 || nranks > device_count) nranks = device_count;

    printf("Hierarchical Barrier (NVLS Multicast + ibverbs RDMA)\n");
    printf("Node %d/%d, GPUs: %d, Iterations: %d\n", g_node_id, g_num_nodes, nranks, g_num_iters);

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

    // ===== NVLS Multicast setup for arrival flags =====
    // Arrival: nranks slots (one per GPU)
    CUmulticastObjectProp mc_arr_prop = {};
    mc_arr_prop.numDevices = (unsigned int)nranks;
    mc_arr_prop.size = nranks * sizeof(uint32_t);
    mc_arr_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;

    size_t mc_gran = 0;
    CHECK_CU(cuMulticastGetGranularity(&mc_gran, &mc_arr_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    printf("Multicast granularity: %zu bytes\n", mc_gran);

    size_t arr_alloc_size = ((nranks * sizeof(uint32_t) + mc_gran - 1) / mc_gran) * mc_gran;
    mc_arr_prop.size = arr_alloc_size;

    CUmemGenericAllocationHandle mc_arr_handle;
    CHECK_CU(cuMulticastCreate(&mc_arr_handle, &mc_arr_prop));

    // Release: 1 slot (rep writes, all GPUs read)
    CUmulticastObjectProp mc_rel_prop = {};
    mc_rel_prop.numDevices = (unsigned int)nranks;
    mc_rel_prop.size = sizeof(uint32_t);
    mc_rel_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;

    size_t rel_alloc_size = ((sizeof(uint32_t) + mc_gran - 1) / mc_gran) * mc_gran;
    mc_rel_prop.size = rel_alloc_size;

    CUmemGenericAllocationHandle mc_rel_handle;
    CHECK_CU(cuMulticastCreate(&mc_rel_handle, &mc_rel_prop));

    // Add all devices to both multicast objects
    for (int d = 0; d < nranks; d++) {
        CUdevice cu_dev;
        CHECK_CU(cuDeviceGet(&cu_dev, d));
        CHECK_CU(cuMulticastAddDevice(mc_arr_handle, cu_dev));
        CHECK_CU(cuMulticastAddDevice(mc_rel_handle, cu_dev));
    }

    // ===== Per-GPU setup =====
    PerGPUState* gpus = (PerGPUState*)calloc(nranks, sizeof(PerGPUState));

    for (int d = 0; d < nranks; d++) {
        gpus[d].dev = d;
        gpus[d].gpu_id = d;
        gpus[d].nranks = nranks;

        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CU(cuCtxGetCurrent(&gpus[d].ctx));
        CHECK_CUDA(cudaStreamCreate(&gpus[d].cuda_stream));
        gpus[d].stream = (CUstream)gpus[d].cuda_stream;

        for (int i = 0; i < g_num_iters; i++) {
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_start[i]));
            CHECK_CUDA(cudaEventCreate(&gpus[d].ev_end[i]));
        }

        CUmemAllocationProp mem_prop = {};
        mem_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        mem_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        mem_prop.location.id = d;

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = d;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        // Arrival: physical memory + bind to multicast + map both VAs
        CUmemGenericAllocationHandle arr_mem;
        CHECK_CU(cuMemCreate(&arr_mem, arr_alloc_size, &mem_prop, 0));
        CHECK_CU(cuMulticastBindMem(mc_arr_handle, 0, arr_mem, 0, arr_alloc_size, 0));

        CHECK_CU(cuMemAddressReserve(&gpus[d].mc_arr_va, arr_alloc_size, mc_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].mc_arr_va, arr_alloc_size, 0, mc_arr_handle, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].mc_arr_va, arr_alloc_size, &access, 1));

        size_t mem_gran = 0;
        CHECK_CU(cuMemGetAllocationGranularity(&mem_gran, &mem_prop,
                 CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        CHECK_CU(cuMemAddressReserve(&gpus[d].local_arr_va, arr_alloc_size, mem_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].local_arr_va, arr_alloc_size, 0, arr_mem, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].local_arr_va, arr_alloc_size, &access, 1));
        CHECK_CU(cuMemsetD32(gpus[d].local_arr_va, 0, arr_alloc_size / sizeof(uint32_t)));

        // Release: physical memory + bind to multicast + map both VAs
        CUmemGenericAllocationHandle rel_mem;
        CHECK_CU(cuMemCreate(&rel_mem, rel_alloc_size, &mem_prop, 0));
        CHECK_CU(cuMulticastBindMem(mc_rel_handle, 0, rel_mem, 0, rel_alloc_size, 0));

        CHECK_CU(cuMemAddressReserve(&gpus[d].mc_rel_va, rel_alloc_size, mc_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].mc_rel_va, rel_alloc_size, 0, mc_rel_handle, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].mc_rel_va, rel_alloc_size, &access, 1));

        CHECK_CU(cuMemAddressReserve(&gpus[d].local_rel_va, rel_alloc_size, mem_gran, 0, 0));
        CHECK_CU(cuMemMap(gpus[d].local_rel_va, rel_alloc_size, 0, rel_mem, 0));
        CHECK_CU(cuMemSetAccess(gpus[d].local_rel_va, rel_alloc_size, &access, 1));
        CHECK_CU(cuMemsetD32(gpus[d].local_rel_va, 0, rel_alloc_size / sizeof(uint32_t)));

        // Build Phase 1 params: 1 multicast write + N-1 local waits
        int op = 0;
        gpus[d].p1_params[op].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        gpus[d].p1_params[op].writeValue.address = gpus[d].mc_arr_va + d * sizeof(uint32_t);
        gpus[d].p1_params[op].writeValue.value = 0;
        gpus[d].p1_params[op].writeValue.flags = 0;
        op++;
        for (int r = 0; r < nranks; r++) {
            if (r == d) continue;
            gpus[d].p1_params[op].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            gpus[d].p1_params[op].waitValue.address = gpus[d].local_arr_va + r * sizeof(uint32_t);
            gpus[d].p1_params[op].waitValue.value = 0;
            gpus[d].p1_params[op].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            op++;
        }
        gpus[d].p1_ops = op;

        // Split Phase 1 (for representative overlap with RDMA)
        if (d == 0 && g_num_nodes > 1) {
            gpus[d].p1_write[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            gpus[d].p1_write[0].writeValue.address = gpus[d].mc_arr_va + d * sizeof(uint32_t);
            gpus[d].p1_write[0].writeValue.value = 0;
            gpus[d].p1_write[0].writeValue.flags = 0;
            gpus[d].p1_write_n = 1;

            gpus[d].p1_wait_n = 0;
            for (int r = 0; r < nranks; r++) {
                if (r == d) continue;
                gpus[d].p1_wait[gpus[d].p1_wait_n].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
                gpus[d].p1_wait[gpus[d].p1_wait_n].waitValue.address =
                    gpus[d].local_arr_va + r * sizeof(uint32_t);
                gpus[d].p1_wait[gpus[d].p1_wait_n].waitValue.value = 0;
                gpus[d].p1_wait[gpus[d].p1_wait_n].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
                gpus[d].p1_wait_n++;
            }
        }

        // Build Phase 3 params
        gpus[d].p3_ops = 0;
        if (d == 0) {
            // Representative: 1 multicast write releases ALL local GPUs
            gpus[d].p3_params[0].operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            gpus[d].p3_params[0].writeValue.address = gpus[d].mc_rel_va;
            gpus[d].p3_params[0].writeValue.value = 0;
            gpus[d].p3_params[0].writeValue.flags = 0;
            gpus[d].p3_ops = 1;
        } else {
            // Non-representative: wait on local release flag
            gpus[d].p3_params[0].operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            gpus[d].p3_params[0].waitValue.address = gpus[d].local_rel_va;
            gpus[d].p3_params[0].waitValue.value = 0;
            gpus[d].p3_params[0].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
            gpus[d].p3_ops = 1;
        }

        // Host-mapped flags for GPU→CPU signaling (representative only)
        gpus[d].h_gpu_done = NULL;
        gpus[d].h_rdma_done = NULL;
        if (d == 0 && g_num_nodes > 1) {
            CHECK_CUDA(cudaHostAlloc((void**)&gpus[d].h_gpu_done, sizeof(uint32_t),
                       cudaHostAllocMapped | cudaHostAllocWriteCombined));
            *gpus[d].h_gpu_done = 0;
            CHECK_CUDA(cudaHostGetDevicePointer((void**)&gpus[d].d_gpu_done,
                       (void*)gpus[d].h_gpu_done, 0));

            CHECK_CUDA(cudaHostAlloc((void**)&gpus[d].h_rdma_done, sizeof(uint32_t),
                       cudaHostAllocMapped));
            *gpus[d].h_rdma_done = 0;
            CHECK_CUDA(cudaHostGetDevicePointer((void**)&gpus[d].d_rdma_done,
                       (void*)gpus[d].h_rdma_done, 0));
        }
    }

    // ===== RDMA setup (multi-node only) =====
    memset(&g_rdma, 0, sizeof(g_rdma));
    if (g_num_nodes > 1) {
        if (rdma_init(&g_rdma, g_node_id, g_num_nodes, shared_dir) != 0) {
            fprintf(stderr, "RDMA init failed on node %d\n", g_node_id);
            return 1;
        }
        if (g_node_id == 0) printf("RDMA initialized (mlx5_0, GID index %d)\n", IB_GID_INDEX);
        file_barrier(g_node_id, g_num_nodes, shared_dir, "ready");
    }

    printf("Setup complete. Running with %d threads...\n", nranks);

    // ===== Launch threads =====
    pthread_barrier_init(&thread_barrier, NULL, nranks);
    pthread_t threads[MAX_GPUS];
    for (int d = 0; d < nranks; d++)
        pthread_create(&threads[d], NULL, gpu_thread_func, &gpus[d]);
    for (int d = 0; d < nranks; d++)
        pthread_join(threads[d], NULL);
    pthread_barrier_destroy(&thread_barrier);

    // ===== Print results =====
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
    printf("Hierarchical Barrier (NVLS Multicast + ibverbs RDMA)\n");
    printf("Node %d/%d, GPUs: %d, Iterations: %d\n", g_node_id, g_num_nodes, nranks, g_num_iters);
    printf("Phase 1: NVLS multicast write + local wait (zero-CTA)\n");
    printf("Phase 2: ibverbs RDMA write (mlx5_0)\n");
    printf("Phase 3: NVLS multicast release (1 write → all GPUs, zero-CTA)\n");
    printf("---\n");
    printf("Global avg:   %.2f us\n", gavg);
    printf("Global min:   %.2f us\n", gmin);
    printf("Global p50:   %.2f us\n", gp50);
    printf("Global p99:   %.2f us\n", gp99);
    printf("========================================\n");

    // ===== Cleanup =====
    for (int d = 0; d < nranks; d++) {
        CHECK_CUDA(cudaSetDevice(d));
        cuMemUnmap(gpus[d].local_arr_va, arr_alloc_size);
        cuMemAddressFree(gpus[d].local_arr_va, arr_alloc_size);
        cuMemUnmap(gpus[d].mc_arr_va, arr_alloc_size);
        cuMemAddressFree(gpus[d].mc_arr_va, arr_alloc_size);
        cuMemUnmap(gpus[d].local_rel_va, rel_alloc_size);
        cuMemAddressFree(gpus[d].local_rel_va, rel_alloc_size);
        cuMemUnmap(gpus[d].mc_rel_va, rel_alloc_size);
        cuMemAddressFree(gpus[d].mc_rel_va, rel_alloc_size);
        for (int i = 0; i < g_num_iters; i++) {
            cudaEventDestroy(gpus[d].ev_start[i]);
            cudaEventDestroy(gpus[d].ev_end[i]);
        }
        if (gpus[d].h_gpu_done) cudaFreeHost((void*)gpus[d].h_gpu_done);
        if (gpus[d].h_rdma_done) cudaFreeHost((void*)gpus[d].h_rdma_done);
        cudaStreamDestroy(gpus[d].cuda_stream);
    }
    cuMemRelease(mc_arr_handle);
    cuMemRelease(mc_rel_handle);
    if (g_num_nodes > 1) {
        rdma_destroy(&g_rdma);
        file_cleanup(g_node_id, g_num_nodes, shared_dir, "ready");
    }
    free(gpus);
    return 0;
}
