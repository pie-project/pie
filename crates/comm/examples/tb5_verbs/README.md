# macOS TB5 RDMA verbs probes

Small C programs that pin down what Apple's `/usr/lib/librdma.dylib` UC verbs
actually do over a Thunderbolt 5 cable. Build on each Mac with
`clang -O1 <file>.c -lrdma -o <name>`, start `serve` on one host and `dial`
from the other (the TCP port only carries the QP bootstrap).

- `ops.c`: which opcodes work. `IBV_WR_SEND` lands; `IBV_WR_RDMA_WRITE`
  completes locally but the bytes never arrive; `IBV_WR_RDMA_WRITE_WITH_IMM`
  never completes. MRs report `rkey = 0`.
  `ops serve <port> <dev>` / `ops dial <ip> <port> <dev>`
- `rlen.c`: a SEND must span the same number of 4 KiB MTU packets as the
  receive SGE it lands in (`sge_len - 4096 < len <= sge_len`); a shorter
  multi-packet SEND completes on the receiver with `IBV_WC_LOC_LEN_ERR` and
  errors the QP. One fresh QP per run, four SENDs each.
  `rlen serve <port> <dev> <recv_len> <send_len>` /
  `rlen dial <ip> <port> <dev> <recv_len> <send_len>`

`../tb_rdma_probe.rs` drives the real `comm::tb_rdma::TbRdmaChannel` between
two hosts (byte-exact ping-pong at several sizes, then a one-way stream);
`TB_SLOT_KIB` / `TB_SLOTS` override the slot geometry.
