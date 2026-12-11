// Thin C shim for macOS Thunderbolt 5 RDMA (/usr/lib/librdma.dylib, UC verbs).
//
// Compiled ONLY on `target_os = "macos"`. Uses Apple's SDK `<infiniband/verbs.h>`
// for exact struct layouts and inline `context->ops` dispatch (`ibv_post_send`,
// `ibv_post_recv`, `ibv_poll_cq`), while loading all exported C functions via
// `dlopen("/usr/lib/librdma.dylib")` so no link-time `-lrdma` flag is required
// and older macOS SDKs without `<infiniband/verbs.h>` compile cleanly as stubs.

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint16_t lid;
    uint16_t active_mtu;
    uint32_t qpn;
    uint32_t psn;
    uint32_t send_rkey;
    uint32_t recv_rkey;
    uint64_t send_addr;
    uint64_t recv_addr;
    uint64_t send_len;
    uint64_t recv_len;
} PieRdmaEndpointInfo;

typedef struct {
    uint64_t wr_id;
    int32_t status;    // 0 = SUCCESS, non-zero = ibv_wc_status
    uint32_t opcode;   // 1 = SEND, 2 = RECV, 0 = other
    uint32_t byte_len;
    uint32_t imm_data; // host byte order
} PieRdmaWc;

#define PIE_RDMA_OK 0
#define PIE_RDMA_ERR_UNAVAILABLE -1
#define PIE_RDMA_ERR_DEVICE -2
#define PIE_RDMA_ERR_PORT -3
#define PIE_RDMA_ERR_ALLOC -4
#define PIE_RDMA_ERR_MODIFY -5
#define PIE_RDMA_ERR_POST -6
#define PIE_RDMA_ERR_BOUNDS -7

#if defined(__APPLE__) && defined(__has_include) && __has_include(<infiniband/verbs.h>)

#include <arpa/inet.h>
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <pthread.h>

typedef struct ibv_device **(*fn_get_device_list)(int *num_devices);
typedef void (*fn_free_device_list)(struct ibv_device **list);
typedef const char *(*fn_get_device_name)(struct ibv_device *device);
typedef struct ibv_context *(*fn_open_device)(struct ibv_device *device);
typedef int (*fn_close_device)(struct ibv_context *context);
typedef int (*fn_query_port)(struct ibv_context *context, uint8_t port_num, struct ibv_port_attr *port_attr);
typedef struct ibv_pd *(*fn_alloc_pd)(struct ibv_context *context);
typedef int (*fn_dealloc_pd)(struct ibv_pd *pd);
typedef struct ibv_cq *(*fn_create_cq)(struct ibv_context *context, int cqe, void *cq_context, struct ibv_comp_channel *channel, int comp_vector);
typedef int (*fn_destroy_cq)(struct ibv_cq *cq);
typedef struct ibv_qp *(*fn_create_qp)(struct ibv_pd *pd, struct ibv_qp_init_attr *qp_init_attr);
typedef int (*fn_destroy_qp)(struct ibv_qp *qp);
typedef int (*fn_modify_qp)(struct ibv_qp *qp, struct ibv_qp_attr *attr, int attr_mask);
typedef struct ibv_mr *(*fn_reg_mr)(struct ibv_pd *pd, void *addr, size_t length, int access);
typedef struct ibv_mr *(*fn_reg_mr_iova2)(struct ibv_pd *pd, void *addr, size_t length, uint64_t iova, unsigned int access);
typedef int (*fn_dereg_mr)(struct ibv_mr *mr);

typedef struct {
    int loaded;
    void *lib;
    fn_get_device_list get_device_list;
    fn_free_device_list free_device_list;
    fn_get_device_name get_device_name;
    fn_open_device open_device;
    fn_close_device close_device;
    fn_query_port query_port;
    fn_alloc_pd alloc_pd;
    fn_dealloc_pd dealloc_pd;
    fn_create_cq create_cq;
    fn_destroy_cq destroy_cq;
    fn_create_qp create_qp;
    fn_destroy_qp destroy_qp;
    fn_modify_qp modify_qp;
    fn_reg_mr reg_mr;
    fn_reg_mr_iova2 reg_mr_iova2;
    fn_dereg_mr dereg_mr;
} RdmaApi;

static pthread_once_t g_api_once = PTHREAD_ONCE_INIT;
static RdmaApi g_api;

static void init_rdma_api(void) {
    memset(&g_api, 0, sizeof(g_api));
    void *lib = dlopen("/usr/lib/librdma.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        return;
    }
    g_api.lib = lib;
    g_api.get_device_list = (fn_get_device_list)dlsym(lib, "ibv_get_device_list");
    g_api.free_device_list = (fn_free_device_list)dlsym(lib, "ibv_free_device_list");
    g_api.get_device_name = (fn_get_device_name)dlsym(lib, "ibv_get_device_name");
    g_api.open_device = (fn_open_device)dlsym(lib, "ibv_open_device");
    g_api.close_device = (fn_close_device)dlsym(lib, "ibv_close_device");
    g_api.query_port = (fn_query_port)dlsym(lib, "___ibv_query_port");
    if (!g_api.query_port) {
        g_api.query_port = (fn_query_port)dlsym(lib, "ibv_query_port");
    }
    g_api.alloc_pd = (fn_alloc_pd)dlsym(lib, "ibv_alloc_pd");
    g_api.dealloc_pd = (fn_dealloc_pd)dlsym(lib, "ibv_dealloc_pd");
    g_api.create_cq = (fn_create_cq)dlsym(lib, "ibv_create_cq");
    g_api.destroy_cq = (fn_destroy_cq)dlsym(lib, "ibv_destroy_cq");
    g_api.create_qp = (fn_create_qp)dlsym(lib, "ibv_create_qp");
    g_api.destroy_qp = (fn_destroy_qp)dlsym(lib, "ibv_destroy_qp");
    g_api.modify_qp = (fn_modify_qp)dlsym(lib, "ibv_modify_qp");
    g_api.reg_mr_iova2 = (fn_reg_mr_iova2)dlsym(lib, "ibv_reg_mr_iova2");
    g_api.reg_mr = (fn_reg_mr)dlsym(lib, "ibv_reg_mr");
    g_api.dereg_mr = (fn_dereg_mr)dlsym(lib, "ibv_dereg_mr");

    if (g_api.get_device_list && g_api.free_device_list && g_api.get_device_name &&
        g_api.open_device && g_api.close_device && g_api.query_port &&
        g_api.alloc_pd && g_api.dealloc_pd && g_api.create_cq && g_api.destroy_cq &&
        g_api.create_qp && g_api.destroy_qp && g_api.modify_qp &&
        (g_api.reg_mr_iova2 || g_api.reg_mr) && g_api.dereg_mr) {
        g_api.loaded = 1;
    }
}

static struct ibv_mr *reg_mr_compat(struct ibv_pd *pd, void *addr, size_t len, int access) {
    if (g_api.reg_mr_iova2) {
        return g_api.reg_mr_iova2(pd, addr, len, (uintptr_t)addr, (unsigned int)access);
    }
    return g_api.reg_mr(pd, addr, len, access);
}

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *send_mr;
    struct ibv_mr *recv_mr;
    uint8_t *send_buf;
    uint8_t *recv_buf;
    uint64_t send_len;
    uint64_t recv_len;
    int owns_send_buf;
    int owns_recv_buf;
    uint32_t local_psn;
} PieRdmaHandle;

int32_t pie_rdma_available(void) {
    pthread_once(&g_api_once, init_rdma_api);
    if (!g_api.loaded) {
        return 0;
    }
    int n = 0;
    struct ibv_device **list = g_api.get_device_list(&n);
    if (!list) {
        return 0;
    }
    g_api.free_device_list(list);
    return n > 0 ? 1 : 0;
}

int32_t pie_rdma_list_active_devices(char *out_buf, size_t cap) {
    if (!out_buf || cap == 0) {
        return 0;
    }
    out_buf[0] = '\0';
    pthread_once(&g_api_once, init_rdma_api);
    if (!g_api.loaded) {
        return 0;
    }
    int n = 0;
    struct ibv_device **list = g_api.get_device_list(&n);
    if (!list) {
        return 0;
    }
    size_t pos = 0;
    int32_t count = 0;
    for (int i = 0; i < n; i++) {
        const char *name = g_api.get_device_name(list[i]);
        if (!name) continue;
        struct ibv_context *ctx = g_api.open_device(list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr;
        memset(&pattr, 0, sizeof(pattr));
        int ok = (g_api.query_port(ctx, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE);
        g_api.close_device(ctx);
        if (!ok) continue;
        size_t len = strlen(name);
        if (pos + len + 2 > cap) break;
        if (pos > 0) {
            out_buf[pos++] = '\n';
        }
        memcpy(out_buf + pos, name, len);
        pos += len;
        out_buf[pos] = '\0';
        count++;
    }
    g_api.free_device_list(list);
    return count;
}

void pie_rdma_close_endpoint(void *raw_handle) {
    if (!raw_handle) {
        return;
    }
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (h->qp) g_api.destroy_qp(h->qp);
    if (h->cq) g_api.destroy_cq(h->cq);
    if (h->send_mr) g_api.dereg_mr(h->send_mr);
    if (h->recv_mr) g_api.dereg_mr(h->recv_mr);
    if (h->owns_send_buf && h->send_buf) free(h->send_buf);
    if (h->owns_recv_buf && h->recv_buf) free(h->recv_buf);
    if (h->pd) g_api.dealloc_pd(h->pd);
    if (h->ctx) g_api.close_device(h->ctx);
    free(h);
}

int32_t pie_rdma_open_endpoint(
    const char *dev_name,
    uint32_t port_num,
    uint32_t cq_depth,
    uint32_t max_send_wr,
    uint32_t max_recv_wr,
    uint64_t send_bytes,
    uint64_t recv_bytes,
    void *ext_send_ptr,
    uint64_t ext_send_bytes,
    void *ext_recv_ptr,
    uint64_t ext_recv_bytes,
    uint32_t local_psn,
    PieRdmaEndpointInfo *out_info,
    void **out_handle
) {
    pthread_once(&g_api_once, init_rdma_api);
    if (!g_api.loaded || !out_info || !out_handle) {
        return PIE_RDMA_ERR_UNAVAILABLE;
    }
    int num_dev = 0;
    struct ibv_device **list = g_api.get_device_list(&num_dev);
    if (!list || num_dev <= 0) {
        if (list) g_api.free_device_list(list);
        return PIE_RDMA_ERR_DEVICE;
    }
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num_dev; i++) {
        const char *name = g_api.get_device_name(list[i]);
        if (!dev_name || dev_name[0] == '\0' || (name && strcmp(name, dev_name) == 0)) {
            chosen = list[i];
            break;
        }
    }
    if (!chosen) {
        g_api.free_device_list(list);
        return PIE_RDMA_ERR_DEVICE;
    }
    PieRdmaHandle *h = (PieRdmaHandle *)calloc(1, sizeof(PieRdmaHandle));
    if (!h) {
        g_api.free_device_list(list);
        return PIE_RDMA_ERR_ALLOC;
    }
    h->local_psn = local_psn & 0x00FFFFFFu;
    h->ctx = g_api.open_device(chosen);
    g_api.free_device_list(list);
    if (!h->ctx) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_DEVICE;
    }

    struct ibv_port_attr pattr;
    memset(&pattr, 0, sizeof(pattr));
    if (g_api.query_port(h->ctx, (uint8_t)port_num, &pattr) != 0) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_PORT;
    }

    h->pd = g_api.alloc_pd(h->ctx);
    if (!h->pd) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_ALLOC;
    }
    h->cq = g_api.create_cq(h->ctx, (int)cq_depth, NULL, NULL, 0);
    if (!h->cq) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_ALLOC;
    }

    // Allocate or attach 16 KiB-aligned send and recv staging MRs.
    if (ext_send_ptr && ext_send_bytes > 0) {
        h->send_buf = (uint8_t *)ext_send_ptr;
        h->send_len = ext_send_bytes;
        h->owns_send_buf = 0;
    } else {
        void *mem = NULL;
        if (posix_memalign(&mem, 16384, (size_t)send_bytes) != 0 || !mem) {
            pie_rdma_close_endpoint(h);
            return PIE_RDMA_ERR_ALLOC;
        }
        memset(mem, 0, (size_t)send_bytes);
        h->send_buf = (uint8_t *)mem;
        h->send_len = send_bytes;
        h->owns_send_buf = 1;
    }
    if (ext_recv_ptr && ext_recv_bytes > 0) {
        h->recv_buf = (uint8_t *)ext_recv_ptr;
        h->recv_len = ext_recv_bytes;
        h->owns_recv_buf = 0;
    } else {
        void *mem = NULL;
        if (posix_memalign(&mem, 16384, (size_t)recv_bytes) != 0 || !mem) {
            pie_rdma_close_endpoint(h);
            return PIE_RDMA_ERR_ALLOC;
        }
        memset(mem, 0, (size_t)recv_bytes);
        h->recv_buf = (uint8_t *)mem;
        h->recv_len = recv_bytes;
        h->owns_recv_buf = 1;
    }

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    h->send_mr = reg_mr_compat(h->pd, h->send_buf, (size_t)h->send_len, access);
    h->recv_mr = reg_mr_compat(h->pd, h->recv_buf, (size_t)h->recv_len, access);
    if (!h->send_mr || !h->recv_mr) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_ALLOC;
    }

    struct ibv_qp_init_attr init_attr;
    memset(&init_attr, 0, sizeof(init_attr));
    init_attr.send_cq = h->cq;
    init_attr.recv_cq = h->cq;
    init_attr.qp_type = IBV_QPT_UC;
    init_attr.sq_sig_all = 0;
    init_attr.cap.max_send_wr = max_send_wr;
    init_attr.cap.max_recv_wr = max_recv_wr;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    h->qp = g_api.create_qp(h->pd, &init_attr);
    if (!h->qp) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_ALLOC;
    }

    // RESET -> INIT (UC QP with remote write enabled).
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = (uint8_t)port_num;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (g_api.modify_qp(h->qp, &attr, mask) != 0) {
        pie_rdma_close_endpoint(h);
        return PIE_RDMA_ERR_MODIFY;
    }

    memset(out_info, 0, sizeof(*out_info));
    out_info->lid = pattr.lid;
    out_info->active_mtu = (uint16_t)pattr.active_mtu;
    out_info->qpn = h->qp->qp_num;
    out_info->psn = h->local_psn;
    out_info->send_rkey = h->send_mr->rkey;
    out_info->recv_rkey = h->recv_mr->rkey;
    out_info->send_addr = (uint64_t)(uintptr_t)h->send_buf;
    out_info->recv_addr = (uint64_t)(uintptr_t)h->recv_buf;
    out_info->send_len = h->send_len;
    out_info->recv_len = h->recv_len;
    *out_handle = h;
    return PIE_RDMA_OK;
}

int32_t pie_rdma_connect_uc(
    void *raw_handle,
    uint16_t remote_lid,
    uint32_t remote_qpn,
    uint32_t remote_psn,
    uint32_t port_num
) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;

    // INIT -> RTR (LID-only TB5 UC QP, MTU 4096).
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote_qpn;
    attr.rq_psn = remote_psn & 0x00FFFFFFu;
    attr.ah_attr.is_global = 0;
    attr.ah_attr.dlid = remote_lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = (uint8_t)port_num;
    int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    if (g_api.modify_qp(h->qp, &attr, rtr_mask) != 0) {
        return PIE_RDMA_ERR_MODIFY;
    }

    // RTR -> RTS (UC requires only STATE + SQ_PSN).
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = h->local_psn;
    int rts_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
    if (g_api.modify_qp(h->qp, &attr, rts_mask) != 0) {
        return PIE_RDMA_ERR_MODIFY;
    }
    return PIE_RDMA_OK;
}

// macOS TB5 RDMA delivers only two-sided SEND/RECV (one-sided RDMA_WRITE
// completes locally but never lands; RDMA_WRITE_WITH_IMM never completes).

int32_t pie_rdma_post_recv(void *raw_handle, uint64_t wr_id, uint64_t offset, uint32_t len) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (offset > h->recv_len || (uint64_t)len > h->recv_len - offset) {
        return PIE_RDMA_ERR_BOUNDS;
    }
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)(uintptr_t)(h->recv_buf + offset);
    sge.length = len;
    sge.lkey = h->recv_mr->lkey;
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_recv_wr *bad = NULL;
    return ibv_post_recv(h->qp, &wr, &bad) == 0 ? PIE_RDMA_OK : PIE_RDMA_ERR_POST;
}

int32_t pie_rdma_post_send(void *raw_handle, uint64_t wr_id, uint64_t offset, uint32_t len) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (offset > h->send_len || (uint64_t)len > h->send_len - offset) {
        return PIE_RDMA_ERR_BOUNDS;
    }
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)(uintptr_t)(h->send_buf + offset);
    sge.length = len;
    sge.lkey = h->send_mr->lkey;
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_send_wr *bad = NULL;
    return ibv_post_send(h->qp, &wr, &bad) == 0 ? PIE_RDMA_OK : PIE_RDMA_ERR_POST;
}

int32_t pie_rdma_poll_cq(void *raw_handle, PieRdmaWc *out_wc, uint32_t max_wc) {
    if (!raw_handle || !out_wc || max_wc == 0) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    uint32_t cap = max_wc > 32 ? 32 : max_wc;
    struct ibv_wc raw[32];
    int n = ibv_poll_cq(h->cq, (int)cap, raw);
    if (n < 0) return PIE_RDMA_ERR_POST;
    for (int i = 0; i < n; i++) {
        out_wc[i].wr_id = raw[i].wr_id;
        out_wc[i].status = (int32_t)raw[i].status;
        if (raw[i].opcode == IBV_WC_SEND) {
            out_wc[i].opcode = 1;
        } else if (raw[i].opcode == IBV_WC_RECV) {
            out_wc[i].opcode = 2;
        } else {
            out_wc[i].opcode = 0;
        }
        out_wc[i].byte_len = raw[i].byte_len;
        out_wc[i].imm_data = (raw[i].wc_flags & IBV_WC_WITH_IMM) ? ntohl(raw[i].imm_data) : 0;
    }
    return n;
}

int32_t pie_rdma_write_send_buf(void *raw_handle, uint64_t offset, const uint8_t *src, uint64_t len) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (offset > h->send_len || len > h->send_len - offset) return PIE_RDMA_ERR_BOUNDS;
    if (len > 0 && src) memcpy(h->send_buf + offset, src, (size_t)len);
    return PIE_RDMA_OK;
}

int32_t pie_rdma_read_send_buf(void *raw_handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (offset > h->send_len || len > h->send_len - offset) return PIE_RDMA_ERR_BOUNDS;
    if (len > 0 && dst) memcpy(dst, h->send_buf + offset, (size_t)len);
    return PIE_RDMA_OK;
}

int32_t pie_rdma_read_recv_buf(void *raw_handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    if (!raw_handle) return PIE_RDMA_ERR_UNAVAILABLE;
    PieRdmaHandle *h = (PieRdmaHandle *)raw_handle;
    if (offset > h->recv_len || len > h->recv_len - offset) return PIE_RDMA_ERR_BOUNDS;
    if (len > 0 && dst) memcpy(dst, h->recv_buf + offset, (size_t)len);
    return PIE_RDMA_OK;
}

#else

// Fallback stubs when compiled on macOS SDKs without `<infiniband/verbs.h>`.
int32_t pie_rdma_available(void) { return 0; }
void pie_rdma_close_endpoint(void *raw_handle) { (void)raw_handle; }
int32_t pie_rdma_open_endpoint(
    const char *dev_name, uint32_t port_num, uint32_t cq_depth,
    uint32_t max_send_wr, uint32_t max_recv_wr, uint64_t send_bytes,
    uint64_t recv_bytes, void *ext_send_ptr, uint64_t ext_send_bytes,
    void *ext_recv_ptr, uint64_t ext_recv_bytes, uint32_t local_psn,
    PieRdmaEndpointInfo *out_info, void **out_handle
) {
    (void)dev_name; (void)port_num; (void)cq_depth; (void)max_send_wr;
    (void)max_recv_wr; (void)send_bytes; (void)recv_bytes; (void)ext_send_ptr;
    (void)ext_send_bytes; (void)ext_recv_ptr; (void)ext_recv_bytes;
    (void)local_psn; (void)out_info; (void)out_handle;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_connect_uc(
    void *raw_handle, uint16_t remote_lid, uint32_t remote_qpn,
    uint32_t remote_psn, uint32_t port_num
) {
    (void)raw_handle; (void)remote_lid; (void)remote_qpn;
    (void)remote_psn; (void)port_num;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_post_recv(void *raw_handle, uint64_t wr_id, uint64_t offset, uint32_t len) {
    (void)raw_handle; (void)wr_id; (void)offset; (void)len;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_post_send(void *raw_handle, uint64_t wr_id, uint64_t offset, uint32_t len) {
    (void)raw_handle; (void)wr_id; (void)offset; (void)len;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_read_send_buf(void *raw_handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    (void)raw_handle; (void)offset; (void)dst; (void)len;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_poll_cq(void *raw_handle, PieRdmaWc *out_wc, uint32_t max_wc) {
    (void)raw_handle; (void)out_wc; (void)max_wc;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_write_send_buf(void *raw_handle, uint64_t offset, const uint8_t *src, uint64_t len) {
    (void)raw_handle; (void)offset; (void)src; (void)len;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_read_recv_buf(void *raw_handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    (void)raw_handle; (void)offset; (void)dst; (void)len;
    return PIE_RDMA_ERR_UNAVAILABLE;
}
int32_t pie_rdma_list_active_devices(char *out_buf, size_t cap) {
    if (out_buf && cap > 0) out_buf[0] = '\0';
    return 0;
}

#endif
