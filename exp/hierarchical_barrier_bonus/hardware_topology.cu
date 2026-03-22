#include "hardware_topology.h"

#include <stdio.h>
#include <string.h>

static int safe_p2p_attribute(int* value, cudaDeviceP2PAttr attr, int src_dev, int dst_dev) {
    cudaError_t err = cudaDeviceGetP2PAttribute(value, attr, src_dev, dst_dev);
    if (err == cudaSuccess) return 0;
    cudaGetLastError();
    *value = 0;
    return -1;
}

int hb_discover_local_device_topology(DeviceTopologyInfo* info, int local_rank,
                                      int local_size, int cuda_device) {
    memset(info, 0, sizeof(*info));
    info->local_rank = local_rank;
    info->cuda_device = cuda_device;

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, cuda_device);
    if (err != cudaSuccess) return -1;

    info->sm_count = prop.multiProcessorCount;
    info->clock_rate_khz = prop.clockRate;
    snprintf(info->device_name, sizeof(info->device_name), "%s", prop.name);

    err = cudaDeviceGetPCIBusId(info->pci_bus_id, (int)sizeof(info->pci_bus_id), cuda_device);
    if (err != cudaSuccess) {
        cudaGetLastError();
        snprintf(info->pci_bus_id, sizeof(info->pci_bus_id), "unknown");
    }

    int device_count = 0;
    err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) return -1;

    for (int peer_rank = 0; peer_rank < local_size; peer_rank++) {
        int peer_dev = peer_rank % device_count;
        if (peer_rank == local_rank || peer_dev == cuda_device) continue;

        int can_access = 0;
        err = cudaDeviceCanAccessPeer(&can_access, cuda_device, peer_dev);
        if (err != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        if (!can_access) continue;

        info->peer_count++;

        int perf_rank = 0;
        if (safe_p2p_attribute(&perf_rank, cudaDevP2PAttrPerformanceRank, cuda_device, peer_dev) == 0) {
            int perf_score = 32 - perf_rank;
            if (perf_score < 1) perf_score = 1;
            info->p2p_score += perf_score;
        } else {
            info->p2p_score += 1;
        }

        int native_atomic = 0;
        if (safe_p2p_attribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported,
                               cuda_device, peer_dev) == 0 && native_atomic) {
            info->native_atomic_peers++;
            info->p2p_score += 4;
        }
    }

    return 0;
}

int hb_select_representative_rank(const DeviceTopologyInfo* infos, int local_size,
                                  int override_rank) {
    if (override_rank >= 0 && override_rank < local_size) return override_rank;

    int best = 0;
    for (int i = 1; i < local_size; i++) {
        const DeviceTopologyInfo* cand = &infos[i];
        const DeviceTopologyInfo* prev = &infos[best];

        if (cand->peer_count != prev->peer_count) {
            if (cand->peer_count > prev->peer_count) best = i;
            continue;
        }
        if (cand->p2p_score != prev->p2p_score) {
            if (cand->p2p_score > prev->p2p_score) best = i;
            continue;
        }
        if (cand->sm_count != prev->sm_count) {
            if (cand->sm_count > prev->sm_count) best = i;
            continue;
        }
        if (cand->clock_rate_khz != prev->clock_rate_khz) {
            if (cand->clock_rate_khz > prev->clock_rate_khz) best = i;
            continue;
        }
        if (cand->local_rank < prev->local_rank) best = i;
    }
    return best;
}

enum InterNodeAlgo hb_select_inter_node_algo(int num_nodes) {
    if (num_nodes <= 1) return INTER_NODE_ALGO_SKIP;
    if (num_nodes <= 4) return INTER_NODE_ALGO_CENTRALIZED;
    return INTER_NODE_ALGO_DISSEMINATION;
}

const char* hb_inter_node_algo_name(enum InterNodeAlgo algo) {
    switch (algo) {
        case INTER_NODE_ALGO_SKIP: return "skip";
        case INTER_NODE_ALGO_CENTRALIZED: return "centralized";
        case INTER_NODE_ALGO_DISSEMINATION: return "dissemination";
        default: return "unknown";
    }
}

void hb_print_topology_summary(const DeviceTopologyInfo* infos, int local_size,
                               int representative_local_rank,
                               enum InterNodeAlgo algo, const char* ib_hca,
                               int node_id) {
    printf("[Node %d] Hardware-aware representative selection\n", node_id);
    printf("[Node %d] Inter-node algorithm: %s, NCCL_IB_HCA=%s\n",
           node_id, hb_inter_node_algo_name(algo), ib_hca ? ib_hca : "(unset)");
    for (int i = 0; i < local_size; i++) {
        const DeviceTopologyInfo* info = &infos[i];
        printf("[Node %d] local_rank=%d dev=%d pci=%s peers=%d p2p_score=%d atomics=%d sm=%d clock=%d name=%s%s\n",
               node_id, info->local_rank, info->cuda_device, info->pci_bus_id,
               info->peer_count, info->p2p_score, info->native_atomic_peers,
               info->sm_count, info->clock_rate_khz, info->device_name,
               info->local_rank == representative_local_rank ? "  <rep>" : "");
    }
}
