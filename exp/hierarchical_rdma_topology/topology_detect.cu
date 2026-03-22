// topology_detect.cu — Local topology detection + shared-FS publish/load
//
// Implements all functions declared in topology.h EXCEPT the monitor.
// Compiled with NVCC so both CUDA Runtime and ibverbs APIs are available.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include "topology.h"

// ====================================================================
// Time utility
// ====================================================================

uint64_t topo_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

// ====================================================================
// String helpers
// ====================================================================

const char *topo_event_type_str(TopoEventType t) {
    switch (t) {
        case TOPO_EVENT_NODE_JOINED:  return "NODE_JOINED";
        case TOPO_EVENT_NODE_LEFT:    return "NODE_LEFT";
        case TOPO_EVENT_IB_PORT_UP:   return "IB_PORT_UP";
        case TOPO_EVENT_IB_PORT_DOWN: return "IB_PORT_DOWN";
        case TOPO_EVENT_GPU_ADDED:    return "GPU_ADDED";
        case TOPO_EVENT_GPU_REMOVED:  return "GPU_REMOVED";
        default:                      return "UNKNOWN";
    }
}

const char *topo_ib_state_str(IBPortState s) {
    switch (s) {
        case IB_PORT_STATE_DOWN:         return "DOWN";
        case IB_PORT_STATE_INIT:         return "INIT";
        case IB_PORT_STATE_ARMED:        return "ARMED";
        case IB_PORT_STATE_ACTIVE:       return "ACTIVE";
        case IB_PORT_STATE_ACTIVE_DEFER: return "ACTIVE_DEFER";
        default:                         return "UNKNOWN";
    }
}

// ====================================================================
// Internal: ibv_port_state → IBPortState
// ====================================================================

static IBPortState ib_cvt_state(enum ibv_port_state s) {
    switch (s) {
        case IBV_PORT_DOWN:         return IB_PORT_STATE_DOWN;
        case IBV_PORT_INIT:         return IB_PORT_STATE_INIT;
        case IBV_PORT_ARMED:        return IB_PORT_STATE_ARMED;
        case IBV_PORT_ACTIVE:       return IB_PORT_STATE_ACTIVE;
        case IBV_PORT_ACTIVE_DEFER: return IB_PORT_STATE_ACTIVE_DEFER;
        default:                    return IB_PORT_STATE_UNKNOWN;
    }
}

// ====================================================================
// GPU detection
// ====================================================================

int topo_detect_local_gpus(GPUInfo *out, int max_count) {
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess) return 0;
    if (num_gpus > max_count) num_gpus = max_count;

    for (int i = 0; i < num_gpus; i++) {
        GPUInfo *g = &out[i];
        memset(g, 0, sizeof(*g));
        g->index = i;
        g->alive = 1;

        struct cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            strncpy(g->name, prop.name, sizeof(g->name) - 1);
            g->compute_major   = prop.major;
            g->compute_minor   = prop.minor;
            g->total_mem_bytes = prop.totalGlobalMem;
        } else {
            snprintf(g->name, sizeof(g->name), "GPU%d", i);
            g->alive = 0;
        }

        // P2P reachability map
        for (int j = 0; j < num_gpus; j++) {
            if (j == i) { g->peer_access[j] = 1; continue; }
            int can = 0;
            cudaDeviceCanAccessPeer(&can, i, j);
            g->peer_access[j] = can;
        }
    }
    return num_gpus;
}

// ====================================================================
// IB device detection
// ====================================================================

int topo_detect_ib_devices(IBDeviceInfo *out, int max_count) {
    int num_devs = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        return 0;
    }

    int count = 0;
    for (int d = 0; d < num_devs && count < max_count; d++) {
        struct ibv_context *ctx = ibv_open_device(dev_list[d]);
        if (!ctx) continue;

        IBDeviceInfo *info = &out[count];
        memset(info, 0, sizeof(*info));
        strncpy(info->name, ibv_get_device_name(dev_list[d]),
                sizeof(info->name) - 1);

        // Number of physical ports
        struct ibv_device_attr dev_attr = {};
        int nports = 1;
        if (ibv_query_device(ctx, &dev_attr) == 0)
            nports = dev_attr.phys_port_cnt;
        if (nports > TOPO_MAX_IB_PORTS) nports = TOPO_MAX_IB_PORTS;
        info->num_ports = nports;

        info->usable = 0;
        for (int p = 0; p < nports; p++) {
            IBPortInfo *port = &info->ports[p];
            port->port_num = p + 1;

            struct ibv_port_attr pa = {};
            if (ibv_query_port(ctx, p + 1, &pa) == 0) {
                port->state       = ib_cvt_state(pa.state);
                port->lid         = pa.lid;
                port->active_mtu  = pa.active_mtu;
                port->active_speed= pa.active_speed;
                port->active_width= pa.active_width;

                // Scan GID table for first non-zero entry
                for (int g = 0; g < 16; g++) {
                    union ibv_gid gid;
                    if (ibv_query_gid(ctx, p + 1, g, &gid) != 0) continue;
                    int valid = 0;
                    for (int b = 0; b < 16; b++)
                        if (gid.raw[b]) { valid = 1; break; }
                    if (valid) {
                        port->gid       = gid;
                        port->gid_index = g;
                        break;
                    }
                }
                if (port->state == IB_PORT_STATE_ACTIVE) info->usable = 1;
            } else {
                port->state = IB_PORT_STATE_UNKNOWN;
            }
        }

        ibv_close_device(ctx);
        count++;
    }

    ibv_free_device_list(dev_list);
    return count;
}

// ====================================================================
// Build local NodeInfo
// ====================================================================

int topo_detect_local_node(int node_id, NodeInfo *out) {
    memset(out, 0, sizeof(*out));
    out->node_id  = node_id;
    out->alive    = 1;
    out->last_heartbeat_us = topo_now_us();
    gethostname(out->hostname, sizeof(out->hostname) - 1);
    out->num_gpus       = topo_detect_local_gpus  (out->gpus,       TOPO_MAX_GPUS_PER_NODE);
    out->num_ib_devices = topo_detect_ib_devices  (out->ib_devices, TOPO_MAX_IB_DEVICES);
    return 0;
}

// ====================================================================
// Shared-FS publish / load  (binary format, atomic rename)
// ====================================================================
//
// File layout:  [magic:uint32] [NodeInfo struct]
// The magic guards against reading a partially-written file.

#define TOPO_FILE_MAGIC 0x544F504FU  // "TOPO"

int topo_publish_local(const char *shared_dir, const NodeInfo *info) {
    char tmp[512], final[512];
    snprintf(tmp,   sizeof(tmp),   "%s/.topo_node_%d.tmp", shared_dir, info->node_id);
    snprintf(final, sizeof(final), "%s/.topo_node_%d",     shared_dir, info->node_id);

    FILE *f = fopen(tmp, "wb");
    if (!f) { perror("topo_publish_local: fopen"); return -1; }

    uint32_t magic = TOPO_FILE_MAGIC;
    fwrite(&magic, sizeof(magic), 1, f);
    fwrite(info,   sizeof(*info), 1, f);
    fflush(f);
    fsync(fileno(f));
    fclose(f);

    if (rename(tmp, final) != 0) { perror("topo_publish_local: rename"); return -1; }
    return 0;
}

int topo_load_remote(const char *shared_dir, int remote_node_id, NodeInfo *out) {
    char path[512];
    snprintf(path, sizeof(path), "%s/.topo_node_%d", shared_dir, remote_node_id);

    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint32_t magic = 0;
    if (fread(&magic, sizeof(magic), 1, f) != 1 || magic != TOPO_FILE_MAGIC) {
        fclose(f); return -1;
    }
    size_t n = fread(out, sizeof(*out), 1, f);
    fclose(f);
    if (n != 1) return -1;
    out->alive = 1;
    return 0;
}

// ====================================================================
// Heartbeat  (monotonic µs, atomic rename)
// ====================================================================

int topo_write_heartbeat(const char *shared_dir, int node_id) {
    char tmp[512], final[512];
    snprintf(tmp,   sizeof(tmp),   "%s/.topo_hb_%d.tmp", shared_dir, node_id);
    snprintf(final, sizeof(final), "%s/.topo_hb_%d",     shared_dir, node_id);

    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    fprintf(f, "%llu\n", (unsigned long long)topo_now_us());
    fflush(f); fclose(f);
    return (rename(tmp, final) == 0) ? 0 : -1;
}

int topo_read_heartbeat(const char *shared_dir, int remote_node_id,
                        uint64_t *ts_us) {
    char path[512];
    snprintf(path, sizeof(path), "%s/.topo_hb_%d", shared_dir, remote_node_id);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    unsigned long long ts = 0;
    int rc = (fscanf(f, "%llu", &ts) == 1) ? 0 : -1;
    fclose(f);
    if (rc == 0) *ts_us = (uint64_t)ts;
    return rc;
}

// ====================================================================
// Snapshot helpers
// ====================================================================

void topo_snapshot_rlock  (TopologySnapshot *s) { pthread_rwlock_rdlock(&s->lock); }
void topo_snapshot_runlock(TopologySnapshot *s) { pthread_rwlock_unlock(&s->lock); }

int topo_snapshot_alive_nodes(const TopologySnapshot *s, int *out_ids, int max) {
    int count = 0;
    for (int n = 0; n < s->num_nodes && count < max; n++)
        if (s->nodes[n].alive) out_ids[count++] = n;
    return count;
}

int topo_snapshot_ib_active(const TopologySnapshot *s,
                             int node_id, const char *dev_name, int port_num) {
    if (node_id < 0 || node_id >= s->num_nodes) return 0;
    const NodeInfo *node = &s->nodes[node_id];
    for (int d = 0; d < node->num_ib_devices; d++) {
        if (strcmp(node->ib_devices[d].name, dev_name) != 0) continue;
        for (int p = 0; p < node->ib_devices[d].num_ports; p++) {
            if (node->ib_devices[d].ports[p].port_num == port_num)
                return node->ib_devices[d].ports[p].state == IB_PORT_STATE_ACTIVE;
        }
    }
    return 0;
}

// ====================================================================
// Print helpers
// ====================================================================

void topo_print_node_info(const NodeInfo *n) {
    printf("  Node %d [%s] alive=%d hb=%llu us\n",
           n->node_id, n->hostname, n->alive,
           (unsigned long long)n->last_heartbeat_us);
    for (int g = 0; g < n->num_gpus; g++) {
        const GPUInfo *gpu = &n->gpus[g];
        printf("    GPU%d: %s  sm%d.%d  %.1f GB  alive=%d\n",
               gpu->index, gpu->name,
               gpu->compute_major, gpu->compute_minor,
               (double)gpu->total_mem_bytes / (1 << 30),
               gpu->alive);
    }
    for (int d = 0; d < n->num_ib_devices; d++) {
        const IBDeviceInfo *dev = &n->ib_devices[d];
        printf("    IB %s  usable=%d\n", dev->name, dev->usable);
        for (int p = 0; p < dev->num_ports; p++) {
            const IBPortInfo *port = &dev->ports[p];
            printf("      port %d: %s  lid=%u  gid_idx=%d\n",
                   port->port_num, topo_ib_state_str(port->state),
                   port->lid, port->gid_index);
        }
    }
}

void topo_print_snapshot(const TopologySnapshot *s) {
    printf("TopologySnapshot v%d  (%d nodes):\n", s->version, s->num_nodes);
    for (int n = 0; n < s->num_nodes; n++)
        topo_print_node_info(&s->nodes[n]);
}
