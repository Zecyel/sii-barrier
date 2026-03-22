// topology_types.h — Data structures for the topology-aware hierarchical barrier
//
// Topology model:
//   Cluster = N nodes × M GPUs/node
//   Each node has ≥1 InfiniBand devices, each with ≥1 ports
//   Representative GPU (local_rank == 0) handles inter-node RDMA
//
// Change detection is based on:
//   - IB port state polling via ibv_query_port()
//   - Inter-node heartbeat files on shared filesystem (NFS)
//   - GPU health via cudaGetDeviceProperties() probe

#pragma once

#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <infiniband/verbs.h>

// ---- Capacity limits ----
#define TOPO_MAX_NODES           16
#define TOPO_MAX_GPUS_PER_NODE    8
#define TOPO_MAX_IB_DEVICES       4
#define TOPO_MAX_IB_PORTS         4
#define TOPO_MAX_CALLBACKS        8

// ---- Timing constants ----
#define TOPO_HEARTBEAT_INTERVAL_US  200000ULL   // write own HB every 200 ms
#define TOPO_DEAD_TIMEOUT_US       1500000ULL   // 1.5 s without HB → node dead
#define TOPO_POLL_INTERVAL_US        50000ULL   // poll every 50 ms

// ---- IB port state (mirrors ibv_port_state, stored independently) ----
typedef enum {
    IB_PORT_STATE_UNKNOWN      = 0,
    IB_PORT_STATE_DOWN         = 1,
    IB_PORT_STATE_INIT         = 2,
    IB_PORT_STATE_ARMED        = 3,
    IB_PORT_STATE_ACTIVE       = 4,
    IB_PORT_STATE_ACTIVE_DEFER = 5,
} IBPortState;

typedef struct {
    int            port_num;
    IBPortState    state;
    uint16_t       lid;
    union ibv_gid  gid;
    int            gid_index;    // index of the GID above
    enum ibv_mtu   active_mtu;
    uint8_t        active_speed;
    uint8_t        active_width;
} IBPortInfo;

typedef struct {
    char       name[64];
    int        num_ports;
    IBPortInfo ports[TOPO_MAX_IB_PORTS];
    int        usable;           // 1 if at least one port is ACTIVE
} IBDeviceInfo;

// ---- Per-GPU info (local perspective only; peer_access is local-GPU-to-local-GPU) ----
typedef struct {
    int    index;
    char   name[256];
    int    compute_major;
    int    compute_minor;
    size_t total_mem_bytes;
    int    peer_access[TOPO_MAX_GPUS_PER_NODE];  // [j] = 1 if this GPU has P2P to gpu[j]
    int    alive;
} GPUInfo;

// ---- Per-node state ----
typedef struct {
    int          node_id;
    char         hostname[256];
    int          num_gpus;
    GPUInfo      gpus[TOPO_MAX_GPUS_PER_NODE];
    int          num_ib_devices;
    IBDeviceInfo ib_devices[TOPO_MAX_IB_DEVICES];
    int          alive;
    uint64_t     last_heartbeat_us;   // monotonic µs of last received heartbeat
} NodeInfo;

// ---- Full topology snapshot (thread-safe via readers-writer lock) ----
typedef struct {
    int              num_nodes;
    NodeInfo         nodes[TOPO_MAX_NODES];
    int              version;          // incremented on every topology change
    pthread_rwlock_t lock;
} TopologySnapshot;

// ---- Change event types ----
typedef enum {
    TOPO_EVENT_NODE_JOINED  = 0,   // remote node started sending heartbeats
    TOPO_EVENT_NODE_LEFT    = 1,   // remote node heartbeat timed out
    TOPO_EVENT_IB_PORT_UP   = 2,   // local IB port transitioned → ACTIVE
    TOPO_EVENT_IB_PORT_DOWN = 3,   // local IB port transitioned ACTIVE →
    TOPO_EVENT_GPU_ADDED    = 4,   // (reserved for future hotplug support)
    TOPO_EVENT_GPU_REMOVED  = 5,
} TopoEventType;

// ---- Change event ----
typedef struct {
    TopoEventType type;
    int           node_id;           // which node this event concerns
    int           resource_index;    // GPU index or IB port number
    char          ib_device_name[64];
    IBPortState   old_state;         // previous IB port state (IB events only)
    IBPortState   new_state;         // new IB port state     (IB events only)
    uint64_t      timestamp_us;      // when the change was detected
    char          description[256];  // human-readable summary
} TopoEvent;

// ---- User callback, invoked from the monitor thread on each change ----
typedef void (*TopoChangeCallback)(const TopoEvent *event, void *user_data);
