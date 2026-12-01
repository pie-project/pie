// Which receive SGE lengths accept a short UC SEND on macOS TB5?
//   rlen serve <port> <dev>   |   rlen dial <ip> <port> <dev>
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <time.h>
struct info { uint32_t lid, qpn, psn; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  int serve = !strcmp(argv[1], "serve");
  const char *dev = serve ? argv[3] : argv[4];
  int port = atoi(serve ? argv[2] : argv[3]);
  int n; struct ibv_device **l = ibv_get_device_list(&n), *d = 0;
  for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(l[i]), dev)) d = l[i];
  struct ibv_context *ctx = ibv_open_device(d);
  struct ibv_pd *pd = ibv_alloc_pd(ctx);
  struct ibv_cq *cq = ibv_create_cq(ctx, 64, 0, 0, 0);
  size_t len = 2 << 20; void *buf; posix_memalign(&buf, 16384, len); memset(buf, 0, len);
  struct ibv_mr *mr = ibv_reg_mr(pd, buf, len, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  struct ibv_qp_init_attr ia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_UC,
    .cap = {.max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1}};
  struct ibv_qp *qp = ibv_create_qp(pd, &ia);
  struct ibv_port_attr pa; ibv_query_port(ctx, 1, &pa);
  struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE};
  ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
  struct info me = {pa.lid, qp->qp_num, 4242}, peer;
  int s = socket(AF_INET, SOCK_STREAM, 0), c;
  struct sockaddr_in sa = {.sin_family = AF_INET, .sin_port = htons(port)};
  if (serve) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, 4); bind(s, (void *)&sa, sizeof sa); listen(s, 1); c = accept(s, 0, 0); }
  else { inet_pton(AF_INET, argv[2], &sa.sin_addr); connect(s, (void *)&sa, sizeof sa); c = s; }
  write(c, &me, sizeof me); read(c, &peer, sizeof peer);
  struct ibv_qp_attr r = {.qp_state = IBV_QPS_RTR, .path_mtu = IBV_MTU_4096, .dest_qp_num = peer.qpn, .rq_psn = peer.psn,
    .ah_attr = {.is_global = 0, .dlid = (uint16_t)peer.lid, .port_num = 1}};
  ibv_modify_qp(qp, &r, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
  struct ibv_qp_attr t = {.qp_state = IBV_QPS_RTS, .sq_psn = 4242};
  ibv_modify_qp(qp, &t, IBV_QP_STATE | IBV_QP_SQ_PSN);
  // (recv_len, send_len) cases
  // one (recv_len, send_len) case, repeated `reps` times on this fresh QP
  uint32_t RL = (uint32_t)atoi(argv[serve ? 4 : 5]), SL = (uint32_t)atoi(argv[serve ? 5 : 6]);
  int reps = 4;
  uint32_t cases[4][2]; for (int i = 0; i < reps; i++) { cases[i][0] = RL; cases[i][1] = SL; }
  int nc = reps;
  char sync;
  for (int k = 0; k < nc; k++) {
    uint32_t rl = cases[k][0], sl = cases[k][1];
    if (serve) {
      struct ibv_sge sg = {.addr = (uint64_t)buf, .length = rl, .lkey = mr->lkey};
      struct ibv_recv_wr rw = {.wr_id = k, .sg_list = &sg, .num_sge = 1}, *bad;
      int prc = ibv_post_recv(qp, &rw, &bad);
      write(c, "r", 1);
      struct ibv_wc wc = {0}; int got = 0; double t0 = now();
      while (!got && now() - t0 < 2.0) got = ibv_poll_cq(cq, 1, &wc);
      read(c, &sync, 1);
      printf("recv_sge %8u  send %8u : post=%d cqe=%d status=%d (%s) byte_len=%u\n", rl, sl, prc, got,
             got ? wc.status : -1, got ? ibv_wc_status_str(wc.status) : "none", got ? wc.byte_len : 0);
      fflush(stdout);
      if (got && wc.status) { // error moves QP to ERR: rebuild not attempted
        printf("  (QP likely in error state now)\n");
      }
    } else {
      read(c, &sync, 1);
      struct ibv_sge sg = {.addr = (uint64_t)buf, .length = sl, .lkey = mr->lkey};
      struct ibv_send_wr w = {.wr_id = k, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
      ibv_post_send(qp, &w, &bad);
      struct ibv_wc wc = {0}; int got = 0; double t0 = now();
      while (!got && now() - t0 < 1.0) got = ibv_poll_cq(cq, 1, &wc);
      usleep(200000);
      write(c, "d", 1);
    }
  }
  return 0;
}
