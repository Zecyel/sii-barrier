// topology.h — Public API for the topology-aware module
//
// Usage pattern:
//   1. Call topo_detect_local_node() to build a NodeInfo for this node.
//   2. Call topo_publish_local()    to write it to the shared filesystem.
//   3. Initialize TopologySnapshot and load all nodes with topo_load_remote().
//   4. Create a TopoMonitor via topo_monitor_create(), register callbacks,
//      then call topo_monitor_start().  The background thread continuously:
//        - Writes own heartbeat to shared FS
//        - Checks peer heartbeats → fires NODE_JOINED / NODE_LEFT events
//        - Re-queries local IB ports → fires IB_PORT_UP / IB_PORT_DOWN events
//        - Updates the TopologySnapshot atomically
//   5. Query the snapshot anytime with the rlock/runlock helpers.

#pragma once
#include "topology_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ====================================================================
// Detection
// ====================================================================

// Populate 'out' with up to max_count local GPU descriptors.
// Returns the number of GPUs found.
int topo_detect_local_gpus(GPUInfo *out, int max_count);

// Populate 'out' with up to max_count local IB device descriptors.
// Returns the number of IB devices found.
int topo_detect_ib_devices(IBDeviceInfo *out, int max_count);

// Build a full NodeInfo for this node (calls both GPU + IB detection).
// Returns 0 on success.
int topo_detect_local_node(int node_id, NodeInfo *out);

// ====================================================================
// Shared-filesystem publish / load
// ====================================================================

// Write this node's NodeInfo to ${shared_dir}/.topo_node_${info->node_id}.
// Uses an atomic rename so readers never see a partial file.
// Returns 0 on success.
int topo_publish_local(const char *shared_dir, const NodeInfo *info);

// Read node ${remote_node_id}'s NodeInfo from the shared filesystem.
// Returns 0 on success, -1 if file not found or corrupt.
int topo_load_remote(const char *shared_dir, int remote_node_id, NodeInfo *out);

// ====================================================================
// Heartbeat
// ====================================================================

// Write a monotonic timestamp (µs) to ${shared_dir}/.topo_hb_${node_id}.
// Call this periodically so peers know we are alive.  Returns 0 on success.
int topo_write_heartbeat(const char *shared_dir, int node_id);

// Read the last heartbeat timestamp written by remote_node_id.
// Fills *ts_us and returns 0 on success, -1 if file not found.
int topo_read_heartbeat(const char *shared_dir, int remote_node_id,
                        uint64_t *ts_us);

// ====================================================================
// Monitor
// ====================================================================

typedef struct TopoMonitor TopoMonitor;

// Create a monitor for the given shared directory.
// local_node_id  — this node's ID
// num_nodes      — total nodes in the cluster
// snapshot       — caller-owned TopologySnapshot to keep up to date
// Returns NULL on allocation failure.
TopoMonitor *topo_monitor_create(const char *shared_dir,
                                 int local_node_id, int num_nodes,
                                 TopologySnapshot *snapshot);

// Register a change callback.  Up to TOPO_MAX_CALLBACKS callbacks allowed.
// The callback is invoked from the monitor thread; keep it short.
void topo_monitor_register_callback(TopoMonitor *m,
                                    TopoChangeCallback cb,
                                    void *user_data);

// Start the background monitoring thread.  Returns 0 on success.
int  topo_monitor_start(TopoMonitor *m);

// Stop the monitoring thread and free the TopoMonitor.  Blocks until
// the thread exits.
void topo_monitor_stop(TopoMonitor *m);

// ====================================================================
// Snapshot helpers
// ====================================================================

// Acquire / release a read lock on the snapshot.
void topo_snapshot_rlock  (TopologySnapshot *s);
void topo_snapshot_runlock(TopologySnapshot *s);

// Fill out_ids[] with node_ids of currently alive nodes.  Caller must
// hold at least a read lock.  Returns the count.
int  topo_snapshot_alive_nodes(const TopologySnapshot *s,
                                int *out_ids, int max);

// Return 1 if the named IB device's port is ACTIVE on node_id, else 0.
// Caller must hold at least a read lock.
int  topo_snapshot_ib_active(const TopologySnapshot *s,
                              int node_id,
                              const char *dev_name, int port_num);

// ====================================================================
// Utilities
// ====================================================================

uint64_t    topo_now_us(void);
const char *topo_event_type_str(TopoEventType t);
const char *topo_ib_state_str  (IBPortState s);
void        topo_print_node_info(const NodeInfo *n);
void        topo_print_snapshot (const TopologySnapshot *s);

#ifdef __cplusplus
}
#endif
