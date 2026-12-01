// Which UC opcodes work over macOS TB5 RDMA: SEND, RDMA_WRITE, RDMA_WRITE_WITH_IMM.
//   server: ops serve <port> <dev>     client: ops dial <ip> <port> <dev>
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <time.h>

struct info { uint32_t lid, qpn, psn, rkey; uint64_t addr; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int poll1(struct ibv_cq *cq, struct ibv_wc *wc, double secs) {
  double t0 = now();
  while (now() - t0 < secs) { int n = ibv_poll_cq(cq, 1, wc); if (n) return n; }
  return 0;
}

int main(int argc, char **argv) {
  int serve = !strcmp(argv[1], "serve");
  const char *dev = serve ? argv[3] : argv[4];
  int port = atoi(serve ? argv[2] : argv[3]);
  int n; struct ibv_device **l = ibv_get_device_list(&n), *d = 0;
  for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(l[i]), dev)) d = l[i];
  struct ibv_context *ctx = ibv_open_device(d);
  struct ibv_pd *pd = ibv_alloc_pd(ctx);
  struct ibv_cq *cq = ibv_create_cq(ctx, 64, 0, 0, 0);
  size_t len = 1 << 20; void *buf; posix_memalign(&buf, 16384, len); memset(buf, 0, len);
  struct ibv_mr *mr = ibv_reg_mr(pd, buf, len, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  struct ibv_qp_init_attr ia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_UC,
    .cap = {.max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1}};
  struct ibv_qp *qp = ibv_create_qp(pd, &ia);
  struct ibv_port_attr pa; ibv_query_port(ctx, 1, &pa);
  struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE};
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) { puts("INIT failed"); return 1; }
  struct info me = {pa.lid, qp->qp_num, 4242, mr->rkey, (uint64_t)buf}, peer;
  int s = socket(AF_INET, SOCK_STREAM, 0), c;
  struct sockaddr_in sa = {.sin_family = AF_INET, .sin_port = htons(port)};
  if (serve) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, 4); bind(s, (void *)&sa, sizeof sa); listen(s, 1); c = accept(s, 0, 0); }
  else { inet_pton(AF_INET, argv[2], &sa.sin_addr); connect(s, (void *)&sa, sizeof sa); c = s; }
  write(c, &me, sizeof me); read(c, &peer, sizeof peer);
  printf("[%s] me lid=%u qpn=%u rkey=%u addr=%#llx | peer lid=%u qpn=%u rkey=%u\n", argv[1], me.lid, me.qpn, me.rkey, (unsigned long long)me.addr, peer.lid, peer.qpn, peer.rkey);
  struct ibv_qp_attr r = {.qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_4096, .dest_qp_num = peer.qpn, .rq_psn = peer.psn,
    .ah_attr = {.is_global = 0, .dlid = (uint16_t)peer.lid, .port_num = 1}};
  if (ibv_modify_qp(qp, &r, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN)) { puts("RTR failed"); return 1; }
  struct ibv_qp_attr t = {.qp_state = IBV_QPS_RTS, .sq_psn = 4242};
  if (ibv_modify_qp(qp, &t, IBV_QP_STATE | IBV_QP_SQ_PSN)) { puts("RTS failed"); return 1; }
  const char *names[3] = {"SEND", "RDMA_WRITE", "RDMA_WRITE_WITH_IMM"};
  int ops[3] = {IBV_WR_SEND, IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM};
  char sync;
  for (int k = 0; k < 3; k++) {
    if (serve) {
      // post a recv: SGE for SEND, zero-SGE for WITH_IMM
      struct ibv_sge sg = {.addr = (uint64_t)buf, .length = 4096, .lkey = mr->lkey};
      struct ibv_recv_wr rw = {.wr_id = 100 + k, .sg_list = ops[k] == IBV_WR_SEND ? &sg : 0, .num_sge = ops[k] == IBV_WR_SEND ? 1 : 0}, *bad;
      memset(buf, 0, 4096);
      int prc = ibv_post_recv(qp, &rw, &bad);
      write(c, "r", 1); // ready
      struct ibv_wc wc = {0};
      int got = poll1(cq, &wc, 3.0);
      read(c, &sync, 1);
      printf("[serve] %-20s post_recv=%d recv_cqe=%d status=%d opcode=%d imm=%u bytes=%u data[0..8]=%.8s\n", names[k], prc, got,
        got ? wc.status : -1, got ? wc.opcode : -1, got && (wc.wc_flags & IBV_WC_WITH_IMM) ? ntohl(wc.imm_data) : 0, got ? wc.byte_len : 0, (char *)buf);
    } else {
      read(c, &sync, 1);
      strcpy((char *)buf, "PIEHELLO");
      struct ibv_sge sg = {.addr = (uint64_t)buf, .length = 64, .lkey = mr->lkey};
      struct ibv_send_wr w = {.wr_id = k, .sg_list = &sg, .num_sge = 1, .opcode = ops[k], .send_flags = IBV_SEND_SIGNALED}, *bad;
      w.imm_data = htonl(77 + k);
      w.wr.rdma.remote_addr = peer.addr; w.wr.rdma.rkey = peer.rkey;
      int prc = ibv_post_send(qp, &w, &bad);
      struct ibv_wc wc = {0};
      int got = poll1(cq, &wc, 3.0);
      printf("[dial ] %-20s post_send=%d send_cqe=%d status=%d (%s)\n", names[k], prc, got, got ? wc.status : -1, got ? ibv_wc_status_str(wc.status) : "no completion in 3 s");
      usleep(300000);
      write(c, "d", 1);
    }
  }
  return 0;
}
