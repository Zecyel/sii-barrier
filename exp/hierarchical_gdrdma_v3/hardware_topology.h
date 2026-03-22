#ifndef HIERARCHICAL_GDRDMA_V3_HARDWARE_TOPOLOGY_H
#define HIERARCHICAL_GDRDMA_V3_HARDWARE_TOPOLOGY_H

#include <cuda_runtime.h>

#define HBARRIER_MAX_GPUS 16
#define HBARRIER_MAX_NAME 128
#define HBARRIER_MAX_PCI_BUS_ID 32

struct DeviceTopologyInfo {
    int local_rank;
    int cuda_device;
    int sm_count;
    int clock_rate_khz;
    int peer_count;
    int p2p_score;
    int native_atomic_peers;
    int best_peer_link_score;
    int top2_peer_link_score_sum;
    int peer_link_score[HBARRIER_MAX_GPUS];
    char device_name[HBARRIER_MAX_NAME];
    char pci_bus_id[HBARRIER_MAX_PCI_BUS_ID];
};

struct ReleaseTreeNode {
    int parent_local_rank;
    int children[2];
    int num_children;
    int depth;
};

int hb_discover_local_device_topology(DeviceTopologyInfo* info, int local_rank,
                                      int local_size, int cuda_device);

int hb_select_representative_rank(const DeviceTopologyInfo* infos, int local_size,
                                  int override_rank);

void hb_build_release_tree(const DeviceTopologyInfo* infos, int local_size,
                           int representative_local_rank, ReleaseTreeNode* tree);

void hb_print_topology_summary(const DeviceTopologyInfo* infos,
                               const ReleaseTreeNode* tree,
                               int local_size,
                               int representative_local_rank,
                               const char* transport_name,
                               int node_id);

#endif
