// topology_monitor.cu — Background topology monitoring thread
//
// The monitor runs as a pthread and performs three jobs every poll cycle:
//
//   1. Heartbeat write  — writes own timestamp to shared FS so peers know
//                         we are alive.
//
//   2. Peer liveness    — reads heartbeat timestamps for all remote nodes.
//                         If a node's last heartbeat is older than
//                         TOPO_DEAD_TIMEOUT_US, it is marked dead and a
//                         NODE_LEFT event is fired.  When it resumes it
//                         gets a NODE_JOINED event and its NodeInfo is
//                         reloaded from the shared FS.
//
//   3. IB port polling  — calls topo_detect_ib_devices() and compares each
//                         port's state with the value stored in the snapshot.
//                         Transitions to/from ACTIVE fire IB_PORT_UP /
//                         IB_PORT_DOWN events.
//
// Events are collected while holding the write-lock on the snapshot, then
// fired OUTSIDE the lock so callbacks can safely call topo_snapshot_rlock().

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>

#include "topology.h"

// ====================================================================
// Internal monitor structure (opaque to callers)
// ====================================================================

struct TopoMonitor {
    // Configuration
    char            shared_dir[512];
    int             local_node_id;
    int             num_nodes;
    TopologySnapshot *snapshot;

    // Registered callbacks
    TopoChangeCallback callbacks[TOPO_MAX_CALLBACKS];
    void              *cb_data  [TOPO_MAX_CALLBACKS];
    int                num_callbacks;

    // Thread state
    pthread_t        thread;
    volatile int     running;

    // Shadow IB state for change detection (updated alongside snapshot)
    IBPortState prev_ib_state[TOPO_MAX_IB_DEVICES][TOPO_MAX_IB_PORTS];

    // Shadow node-alive state
    int         prev_node_alive[TOPO_MAX_NODES];

    // Timing
    uint64_t last_hb_write_us;
};

// ====================================================================
// Internal helper: fire all registered callbacks
// ====================================================================

static void fire_callbacks(TopoMonitor *m, const TopoEvent *ev) {
    for (int i = 0; i < m->num_callbacks; i++)
        m->callbacks[i](ev, m->cb_data[i]);
}

// ====================================================================
// Internal helper: build a TopoEvent skeleton
// ====================================================================

static void mk_event(TopoEvent *ev, TopoEventType type,
                     int node_id, uint64_t ts_us) {
    memset(ev, 0, sizeof(*ev));
    ev->type         = type;
    ev->node_id      = node_id;
    ev->timestamp_us = ts_us;
}

// ====================================================================
// Monitor thread
// ====================================================================

static void *monitor_thread_fn(void *arg) {
    TopoMonitor *m = (TopoMonitor *)arg;

    // Collected events for this poll cycle (fired outside the lock)
    TopoEvent   pending[32];
    int         n_pending;

    while (m->running) {
        uint64_t now = topo_now_us();
        n_pending = 0;

        // ------------------------------------------------------------------
        // 1. Write own heartbeat (every TOPO_HEARTBEAT_INTERVAL_US)
        // ------------------------------------------------------------------
        if (now - m->last_hb_write_us >= TOPO_HEARTBEAT_INTERVAL_US) {
            topo_write_heartbeat(m->shared_dir, m->local_node_id);
            m->last_hb_write_us = now;
        }

        // ------------------------------------------------------------------
        // 2. Check peer heartbeats
        // ------------------------------------------------------------------
        for (int n = 0; n < m->num_nodes; n++) {
            if (n == m->local_node_id) continue;

            uint64_t ts = 0;
            int rc       = topo_read_heartbeat(m->shared_dir, n, &ts);
            int is_alive = (rc == 0) && (now - ts < TOPO_DEAD_TIMEOUT_US);
            int was_alive = m->prev_node_alive[n];

            if (was_alive == is_alive) continue;
            m->prev_node_alive[n] = is_alive;

            // --- Update snapshot ---
            pthread_rwlock_wrlock(&m->snapshot->lock);
            if (n < m->snapshot->num_nodes) {
                m->snapshot->nodes[n].alive = is_alive;
                if (is_alive) m->snapshot->nodes[n].last_heartbeat_us = ts;
            }
            m->snapshot->version++;
            pthread_rwlock_unlock(&m->snapshot->lock);

            // Reload remote NodeInfo when a node comes back up
            if (is_alive) {
                NodeInfo remote = {};
                if (topo_load_remote(m->shared_dir, n, &remote) == 0) {
                    pthread_rwlock_wrlock(&m->snapshot->lock);
                    memcpy(&m->snapshot->nodes[n], &remote, sizeof(remote));
                    m->snapshot->nodes[n].alive = 1;
                    m->snapshot->nodes[n].last_heartbeat_us = ts;
                    m->snapshot->version++;
                    pthread_rwlock_unlock(&m->snapshot->lock);
                }
            }

            // --- Queue event ---
            if (n_pending < 32) {
                TopoEvent *ev = &pending[n_pending++];
                mk_event(ev, is_alive ? TOPO_EVENT_NODE_JOINED
                                      : TOPO_EVENT_NODE_LEFT, n, now);
                snprintf(ev->description, sizeof(ev->description),
                         "Node %d %s (last HB %llu ms ago)",
                         n, is_alive ? "joined" : "left",
                         (unsigned long long)((now - ts) / 1000ULL));
            }
        }

        // ------------------------------------------------------------------
        // 3. Poll local IB port states
        // ------------------------------------------------------------------
        IBDeviceInfo cur_devs[TOPO_MAX_IB_DEVICES];
        int num_cur = topo_detect_ib_devices(cur_devs, TOPO_MAX_IB_DEVICES);

        pthread_rwlock_wrlock(&m->snapshot->lock);
        NodeInfo *local_node = &m->snapshot->nodes[m->local_node_id];

        for (int d = 0; d < num_cur && d < local_node->num_ib_devices; d++) {
            // Match by device name
            int snap_d = -1;
            for (int sd = 0; sd < local_node->num_ib_devices; sd++) {
                if (strcmp(local_node->ib_devices[sd].name,
                           cur_devs[d].name) == 0) {
                    snap_d = sd; break;
                }
            }
            if (snap_d < 0) continue;

            IBDeviceInfo *snap_dev = &local_node->ib_devices[snap_d];

            for (int p = 0; p < cur_devs[d].num_ports &&
                             p < snap_dev->num_ports; p++) {
                IBPortState old_st = m->prev_ib_state[snap_d][p];
                IBPortState new_st = cur_devs[d].ports[p].state;

                if (old_st == new_st) continue;
                m->prev_ib_state[snap_d][p] = new_st;

                // Update snapshot
                snap_dev->ports[p].state = new_st;
                snap_dev->usable = 0;
                for (int pp = 0; pp < snap_dev->num_ports; pp++)
                    if (snap_dev->ports[pp].state == IB_PORT_STATE_ACTIVE)
                        snap_dev->usable = 1;
                m->snapshot->version++;

                // Only fire events for transitions involving ACTIVE
                int old_active = (old_st == IB_PORT_STATE_ACTIVE);
                int new_active = (new_st == IB_PORT_STATE_ACTIVE);
                if (old_active == new_active) continue;

                if (n_pending < 32) {
                    TopoEvent *ev = &pending[n_pending++];
                    mk_event(ev,
                             new_active ? TOPO_EVENT_IB_PORT_UP
                                        : TOPO_EVENT_IB_PORT_DOWN,
                             m->local_node_id, now);
                    ev->resource_index = p + 1;
                    ev->old_state      = old_st;
                    ev->new_state      = new_st;
                    strncpy(ev->ib_device_name, cur_devs[d].name,
                            sizeof(ev->ib_device_name) - 1);
                    snprintf(ev->description, sizeof(ev->description),
                             "%.63s port %d: %s -> %s",
                             cur_devs[d].name, p + 1,
                             topo_ib_state_str(old_st),
                             topo_ib_state_str(new_st));
                }
            }
        }
        pthread_rwlock_unlock(&m->snapshot->lock);

        // ------------------------------------------------------------------
        // Fire collected events OUTSIDE the snapshot lock
        // ------------------------------------------------------------------
        for (int e = 0; e < n_pending; e++)
            fire_callbacks(m, &pending[e]);

        usleep((useconds_t)TOPO_POLL_INTERVAL_US);
    }

    return NULL;
}

// ====================================================================
// Public API
// ====================================================================

TopoMonitor *topo_monitor_create(const char *shared_dir,
                                 int local_node_id, int num_nodes,
                                 TopologySnapshot *snapshot) {
    TopoMonitor *m = (TopoMonitor *)calloc(1, sizeof(*m));
    if (!m) return NULL;

    strncpy(m->shared_dir, shared_dir, sizeof(m->shared_dir) - 1);
    m->local_node_id = local_node_id;
    m->num_nodes     = num_nodes;
    m->snapshot      = snapshot;
    m->running       = 0;

    // Initialise shadow alive state from current snapshot
    pthread_rwlock_rdlock(&snapshot->lock);
    for (int n = 0; n < snapshot->num_nodes && n < TOPO_MAX_NODES; n++)
        m->prev_node_alive[n] = snapshot->nodes[n].alive;
    // Initialise shadow IB state from current snapshot (local node)
    const NodeInfo *local = &snapshot->nodes[local_node_id];
    for (int d = 0; d < local->num_ib_devices; d++)
        for (int p = 0; p < local->ib_devices[d].num_ports; p++)
            m->prev_ib_state[d][p] = local->ib_devices[d].ports[p].state;
    pthread_rwlock_unlock(&snapshot->lock);

    return m;
}

void topo_monitor_register_callback(TopoMonitor *m,
                                    TopoChangeCallback cb,
                                    void *user_data) {
    if (!m || m->num_callbacks >= TOPO_MAX_CALLBACKS) return;
    m->callbacks[m->num_callbacks]  = cb;
    m->cb_data  [m->num_callbacks]  = user_data;
    m->num_callbacks++;
}

int topo_monitor_start(TopoMonitor *m) {
    if (!m) return -1;
    m->running        = 1;
    m->last_hb_write_us = 0;  // force immediate first HB write
    int rc = pthread_create(&m->thread, NULL, monitor_thread_fn, m);
    if (rc != 0) { m->running = 0; return -1; }
    return 0;
}

void topo_monitor_stop(TopoMonitor *m) {
    if (!m) return;
    m->running = 0;
    pthread_join(m->thread, NULL);
    free(m);
}
