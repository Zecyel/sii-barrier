// End-to-end GPUDirect RDMA test between two nodes
// Node 0 RDMA writes 0xDEADBEEF to Node 1's GPU memory, Node 1 verifies.
// Uses shared file for QP exchange (same as barrier code).
//
// Run on each node:
//   Node A: NODE_ID=0 NUM_NODES=2 SHARED_DIR=<path> ./test_gdr_e2e
//   Node B: NODE_ID=1 NUM_NODES=2 SHARED_DIR=<path> ./test_gdr_e2e

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <infiniband/verbs.h>

#define IB_DEVICE "mlx5_0"
#define IB_PORT 1
#define IB_GID_INDEX 3

struct QPInfo { uint32_t qpn, psn, rkey; uint64_t addr; union ibv_gid gid; };

void file_wait(const char* path) { while (access(path, F_OK) != 0) usleep(1000); usleep(50000); }

int main() {
    char* env_nid = getenv("NODE_ID");
    char* env_nn  = getenv("NUM_NODES");
    char* env_sd  = getenv("SHARED_DIR");
    int node_id = env_nid ? atoi(env_nid) : 0;
    int num_nodes = env_nn ? atoi(env_nn) : 2;
    const char* sd = env_sd ? env_sd : "/tmp";
    int peer_id = 1 - node_id;

    printf("[Node %d] GPUDirect RDMA end-to-end test\n", node_id);

    cudaSetDevice(0);
    cuInit(0);

    // Alloc GPU memory
    uint32_t* d_buf;
    cudaMalloc(&d_buf, sizeof(uint32_t));
    cudaMemset(d_buf, 0, sizeof(uint32_t));

    // Open IB
    int nd; struct ibv_device** dl = ibv_get_device_list(&nd);
    struct ibv_device* dev = NULL;
    for (int i = 0; i < nd; i++) if (!strcmp(ibv_get_device_name(dl[i]), IB_DEVICE)) { dev = dl[i]; break; }
    struct ibv_context* ctx = ibv_open_device(dev); ibv_free_device_list(dl);
    struct ibv_pd* pd = ibv_alloc_pd(ctx);
    struct ibv_cq* cq = ibv_create_cq(ctx, 16, NULL, NULL, 0);

    // Register GPU memory
    struct ibv_mr* mr = ibv_reg_mr(pd, d_buf, sizeof(uint32_t),
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    printf("[Node %d] GPU MR: addr=%p rkey=0x%x\n", node_id, d_buf, mr->rkey);

    // Create QP
    struct ibv_qp_init_attr qa = {};
    qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = 16; qa.cap.max_recv_wr = 16;
    qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 64;
    struct ibv_qp* qp = ibv_create_qp(pd, &qa);

    union ibv_gid gid; ibv_query_gid(ctx, IB_PORT, IB_GID_INDEX, &gid);
    QPInfo my = { qp->qp_num, (uint32_t)(rand() & 0xFFFFFF), mr->rkey, (uint64_t)d_buf, gid };

    // Exchange
    char p[512];
    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d", sd, node_id);
    FILE* f = fopen(p, "wb"); fwrite(&my, sizeof(my), 1, f); fflush(f); fsync(fileno(f)); fclose(f);
    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.ready", sd, node_id);
    f = fopen(p, "w"); fprintf(f, "1"); fclose(f);

    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.ready", sd, peer_id);
    file_wait(p);

    QPInfo peer;
    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d", sd, peer_id);
    for (int r = 0; r < 100; r++) {
        f = fopen(p, "rb");
        if (f && (fseek(f,0,SEEK_END), ftell(f)) >= (long)sizeof(QPInfo)) {
            fseek(f,0,SEEK_SET); fread(&peer, sizeof(peer), 1, f); fclose(f); break;
        }
        if (f) fclose(f); usleep(100000);
    }

    // QP transitions
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_INIT; a.pkey_index = 0;
      a.port_num = IB_PORT; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ|IBV_ACCESS_LOCAL_WRITE;
      ibv_modify_qp(qp, &a, IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096;
      a.dest_qp_num = peer.qpn; a.rq_psn = peer.psn; a.max_dest_rd_atomic = 1; a.min_rnr_timer = 12;
      a.ah_attr.port_num = IB_PORT; a.ah_attr.is_global = 1; a.ah_attr.grh.dgid = peer.gid;
      a.ah_attr.grh.sgid_index = IB_GID_INDEX; a.ah_attr.grh.hop_limit = 64;
      ibv_modify_qp(qp, &a, IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|
        IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER); }
    { struct ibv_qp_attr a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14;
      a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = my.psn; a.max_rd_atomic = 1;
      ibv_modify_qp(qp, &a, IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|
        IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC); }

    printf("[Node %d] QP ready, peer GPU addr=0x%lx rkey=0x%x\n", node_id, peer.addr, peer.rkey);

    // Sync
    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.qp_ready", sd, node_id);
    f = fopen(p, "w"); fprintf(f, "1"); fclose(f);
    snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.qp_ready", sd, peer_id);
    file_wait(p);

    // Node 0 writes 0xDEADBEEF to Node 1's GPU memory
    if (node_id == 0) {
        uint32_t val = 0xDEADBEEF;
        struct ibv_sge sge = {}; sge.addr = (uint64_t)&val; sge.length = 4; sge.lkey = 0;
        struct ibv_send_wr wr = {}; wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        wr.wr.rdma.remote_addr = peer.addr; wr.wr.rdma.rkey = peer.rkey;
        wr.sg_list = &sge; wr.num_sge = 1;
        struct ibv_send_wr* bwr;
        int ret = ibv_post_send(qp, &wr, &bwr);
        printf("[Node 0] ibv_post_send returned %d\n", ret);
        struct ibv_wc wc;
        while (ibv_poll_cq(cq, 1, &wc) < 1) {}
        printf("[Node 0] CQ status: %d (%s)\n", wc.status,
               wc.status == IBV_WC_SUCCESS ? "SUCCESS" : "FAIL");
        printf("[Node 0] Wrote 0xDEADBEEF to Node 1's GPU memory\n");
    }

    sleep(2);  // wait for write to propagate

    // Both nodes read their GPU memory
    uint32_t h_val = 0;
    cudaMemcpy(&h_val, d_buf, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    printf("[Node %d] GPU memory value: 0x%08X %s\n", node_id, h_val,
           (node_id == 1 && h_val == 0xDEADBEEF) ? "← SUCCESS!" :
           (node_id == 1) ? "← FAILED (expected 0xDEADBEEF)" : "");

    // Also test GPU-side read with cuStreamWaitValue32
    if (node_id == 1) {
        CUstream s; cuStreamCreate(&s, 0);
        printf("[Node 1] Testing cuStreamWaitValue32 on GPU memory...\n");
        CUresult r = cuStreamWaitValue32(s, (CUdeviceptr)d_buf, 0xDEADBEEF, CU_STREAM_WAIT_VALUE_GEQ);
        printf("[Node 1] cuStreamWaitValue32 returned: %d\n", r);
        cudaError_t serr = cudaStreamSynchronize((cudaStream_t)s);
        printf("[Node 1] StreamSync: %s\n", serr == cudaSuccess ? "OK" : cudaGetErrorString(serr));
        cuStreamDestroy(s);
    }

    // Cleanup
    ibv_destroy_qp(qp); ibv_dereg_mr(mr); ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd); ibv_close_device(ctx); cudaFree(d_buf);

    // Remove temp files
    if (node_id == 0) {
        for (int n = 0; n < 2; n++) {
            snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d", sd, n); unlink(p);
            snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.ready", sd, n); unlink(p);
            snprintf(p, sizeof(p), "%s/.gdr_e2e_n%d.qp_ready", sd, n); unlink(p);
        }
    }
    return 0;
}
