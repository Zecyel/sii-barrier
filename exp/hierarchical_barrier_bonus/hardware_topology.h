#ifndef HIERARCHICAL_BARRIER_HARDWARE_TOPOLOGY_H
#define HIERARCHICAL_BARRIER_HARDWARE_TOPOLOGY_H

#include <cuda_runtime.h>

#define HBARRIER_MAX_NAME 128
#define HBARRIER_MAX_PCI_BUS_ID 32

enum InterNodeAlgo {
    INTER_NODE_ALGO_SKIP = 0,
    INTER_NODE_ALGO_CENTRALIZED,
    INTER_NODE_ALGO_DISSEMINATION
};

struct DeviceTopologyInfo {
    int local_rank;
    int cuda_device;
    int sm_count;
    int clock_rate_khz;
    int peer_count;
    int p2p_score;
    int native_atomic_peers;
    char device_name[HBARRIER_MAX_NAME];
    char pci_bus_id[HBARRIER_MAX_PCI_BUS_ID];
};

int hb_discover_local_device_topology(DeviceTopologyInfo* info, int local_rank,
                                      int local_size, int cuda_device);

int hb_select_representative_rank(const DeviceTopologyInfo* infos, int local_size,
                                  int override_rank);

enum InterNodeAlgo hb_select_inter_node_algo(int num_nodes);

const char* hb_inter_node_algo_name(enum InterNodeAlgo algo);

void hb_print_topology_summary(const DeviceTopologyInfo* infos, int local_size,
                               int representative_local_rank,
                               enum InterNodeAlgo algo, const char* ib_hca,
                               int node_id);

#endif
