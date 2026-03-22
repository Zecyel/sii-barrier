#include "hardware_topology.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

static int safe_p2p_attribute(int* value, cudaDeviceP2PAttr attr, int src_dev, int dst_dev) {
    cudaError_t err = cudaDeviceGetP2PAttribute(value, attr, src_dev, dst_dev);
    if (err == cudaSuccess) return 0;
    cudaGetLastError();
    *value = 0;
    return -1;
}

static int link_score_between_devices(int src_dev, int dst_dev, int* native_atomic_supported) {
    int can_access = 0;
    cudaError_t err = cudaDeviceCanAccessPeer(&can_access, src_dev, dst_dev);
    if (err != cudaSuccess || !can_access) {
        cudaGetLastError();
        if (native_atomic_supported) *native_atomic_supported = 0;
        return 0;
    }

    int perf_rank = 0;
    int perf_score = 1;
    if (safe_p2p_attribute(&perf_rank, cudaDevP2PAttrPerformanceRank, src_dev, dst_dev) == 0) {
        perf_score = 64 - perf_rank;
        if (perf_score < 1) perf_score = 1;
    }

    int native_atomic = 0;
    if (safe_p2p_attribute(&native_atomic, cudaDevP2PAttrNativeAtomicSupported, src_dev, dst_dev) == 0 &&
        native_atomic) {
        perf_score += 8;
    } else {
        native_atomic = 0;
    }

    if (native_atomic_supported) *native_atomic_supported = native_atomic;
    return perf_score;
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
    strncpy(info->device_name, prop.name, sizeof(info->device_name) - 1);
    info->device_name[sizeof(info->device_name) - 1] = '\0';

    err = cudaDeviceGetPCIBusId(info->pci_bus_id, (int)sizeof(info->pci_bus_id), cuda_device);
    if (err != cudaSuccess) {
        cudaGetLastError();
        strncpy(info->pci_bus_id, "unknown", sizeof(info->pci_bus_id) - 1);
        info->pci_bus_id[sizeof(info->pci_bus_id) - 1] = '\0';
    }

    int device_count = 0;
    err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) return -1;

    int top1 = 0;
    int top2 = 0;
    for (int peer_rank = 0; peer_rank < local_size; peer_rank++) {
        int peer_dev = peer_rank % device_count;
        if (peer_rank == local_rank || peer_dev == cuda_device) {
            info->peer_link_score[peer_rank] = 0;
            continue;
        }

        int native_atomic = 0;
        int link_score = link_score_between_devices(cuda_device, peer_dev, &native_atomic);
        info->peer_link_score[peer_rank] = link_score;
        if (link_score <= 0) continue;

        info->peer_count++;
        info->p2p_score += link_score;
        if (native_atomic) info->native_atomic_peers++;
        if (link_score > info->best_peer_link_score) info->best_peer_link_score = link_score;

        if (link_score >= top1) {
            top2 = top1;
            top1 = link_score;
        } else if (link_score > top2) {
            top2 = link_score;
        }
    }

    info->top2_peer_link_score_sum = top1 + top2;
    return 0;
}

static int candidate_better(const DeviceTopologyInfo* cand, const DeviceTopologyInfo* best) {
    if (cand->peer_count != best->peer_count) {
        return cand->peer_count > best->peer_count;
    }
    if (cand->native_atomic_peers != best->native_atomic_peers) {
        return cand->native_atomic_peers > best->native_atomic_peers;
    }
    if (cand->best_peer_link_score != best->best_peer_link_score) {
        return cand->best_peer_link_score > best->best_peer_link_score;
    }
    if (cand->top2_peer_link_score_sum != best->top2_peer_link_score_sum) {
        return cand->top2_peer_link_score_sum > best->top2_peer_link_score_sum;
    }
    if (cand->p2p_score != best->p2p_score) {
        return cand->p2p_score > best->p2p_score;
    }
    if (cand->sm_count != best->sm_count) {
        return cand->sm_count > best->sm_count;
    }
    if (cand->clock_rate_khz != best->clock_rate_khz) {
        return cand->clock_rate_khz > best->clock_rate_khz;
    }
    return cand->local_rank < best->local_rank;
}

int hb_select_representative_rank(const DeviceTopologyInfo* infos, int local_size,
                                  int override_rank) {
    if (override_rank >= 0 && override_rank < local_size) return override_rank;

    int best = 0;
    for (int i = 1; i < local_size; i++) {
        if (candidate_better(&infos[i], &infos[best])) best = i;
    }
    return best;
}

static int release_edge_better(int cand_score, int cand_parent_depth, int cand_parent_rank,
                               int best_score, int best_parent_depth, int best_parent_rank) {
    if (cand_score != best_score) return cand_score > best_score;
    if (cand_parent_depth != best_parent_depth) return cand_parent_depth < best_parent_depth;
    return cand_parent_rank < best_parent_rank;
}

void hb_build_release_tree(const DeviceTopologyInfo* infos, int local_size,
                           int representative_local_rank, ReleaseTreeNode* tree) {
    int attached[HBARRIER_MAX_GPUS];
    memset(attached, 0, sizeof(attached));

    for (int i = 0; i < local_size; i++) {
        tree[i].parent_local_rank = -1;
        tree[i].children[0] = -1;
        tree[i].children[1] = -1;
        tree[i].num_children = 0;
        tree[i].depth = -1;
    }

    attached[representative_local_rank] = 1;
    tree[representative_local_rank].depth = 0;

    for (int attached_count = 1; attached_count < local_size; attached_count++) {
        int best_parent = -1;
        int best_child = -1;
        int best_score = INT_MIN;
        int best_depth = INT_MAX;

        for (int parent = 0; parent < local_size; parent++) {
            if (!attached[parent] || tree[parent].num_children >= 2) continue;

            for (int child = 0; child < local_size; child++) {
                if (attached[child]) continue;

                int score = infos[parent].peer_link_score[child];
                if (best_child < 0 ||
                    release_edge_better(score, tree[parent].depth, parent,
                                        best_score, best_depth, best_parent)) {
                    best_parent = parent;
                    best_child = child;
                    best_score = score;
                    best_depth = tree[parent].depth;
                }
            }
        }

        if (best_child < 0) {
            for (int parent = 0; parent < local_size && best_child < 0; parent++) {
                if (!attached[parent] || tree[parent].num_children >= 2) continue;
                for (int child = 0; child < local_size; child++) {
                    if (attached[child]) continue;
                    best_parent = parent;
                    best_child = child;
                    break;
                }
            }
        }

        if (best_child < 0 || best_parent < 0) break;

        int slot = tree[best_parent].num_children++;
        tree[best_parent].children[slot] = best_child;
        tree[best_child].parent_local_rank = best_parent;
        tree[best_child].depth = tree[best_parent].depth + 1;
        attached[best_child] = 1;
    }
}

void hb_print_topology_summary(const DeviceTopologyInfo* infos,
                               const ReleaseTreeNode* tree,
                               int local_size,
                               int representative_local_rank,
                               const char* transport_name,
                               int node_id) {
    printf("[Node %d] Hardware-aware representative selection\n", node_id);
    printf("[Node %d] Representative local rank: %d, transport=%s\n",
           node_id, representative_local_rank, transport_name ? transport_name : "(unset)");
    for (int i = 0; i < local_size; i++) {
        const DeviceTopologyInfo* info = &infos[i];
        printf("[Node %d] local_rank=%d dev=%d pci=%s peers=%d p2p_score=%d best_link=%d top2=%d atomics=%d sm=%d clock=%d name=%s%s\n",
               node_id, info->local_rank, info->cuda_device, info->pci_bus_id,
               info->peer_count, info->p2p_score, info->best_peer_link_score,
               info->top2_peer_link_score_sum, info->native_atomic_peers,
               info->sm_count, info->clock_rate_khz, info->device_name,
               info->local_rank == representative_local_rank ? "  <rep>" : "");
    }

    printf("[Node %d] Release tree:", node_id);
    for (int i = 0; i < local_size; i++) {
        const ReleaseTreeNode* node = &tree[i];
        printf(" r%d<-", i);
        if (node->parent_local_rank >= 0) {
            printf("%d", node->parent_local_rank);
        } else {
            printf("root");
        }
        printf("[");
        for (int c = 0; c < node->num_children; c++) {
            if (c > 0) printf(",");
            printf("%d", node->children[c]);
        }
        printf("]");
    }
    printf("\n");
}
