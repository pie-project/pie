// Dense (bf16) `[gate | up]` products that land their gated unit in place of the plane: `act`'s
// `M` rows of `K` by `w`, the gate's `N` rows of `K` then the up's `N`, into `y`'s `M` rows of
// `N`. Each is `gemm.metal`'s form of the same name over the `[M, 2N]` product, its dots and tiles
// unchanged: the unit's column `n` takes the product's columns `n` and `N + n`, and the activation
// runs where the product's columns were written (`glu_unit.h`), so the `[M, 2N]` plane is never
// laid. Every entry is stamped per activation `G` (`PIE_GLU_*_POINT`), as `gemm::glu_kernel`
// names it.

#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

#define PIE_CONST static constant constexpr const
PIE_CONST int SIMD_SIZE = 32;

// What `gemm_loader.h`'s mxfp4 loaders read, as `gemm.metal` states it ahead of the header.
constant float kMxfp4Lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

inline float mxfp4_lo(uint8_t byte) { return kMxfp4Lut[byte & 0xf]; }
inline float mxfp4_hi(uint8_t byte) { return kMxfp4Lut[byte >> 4]; }

inline float mxfp4_block_scale(uint8_t code) {
  return code == 0xff ? NAN : metal::ldexp(1.0f, int(code) - 127);
}

#include "../prim/gemm_traits.h"
#include "../prim/gemm_transforms.h"
#include "../prim/gemm_mma.h"
#include "../prim/gemm_loader.h"
#include "glu_unit.h"

// `gemm.metal`'s dots (`bf16x2_dot`, `gemv_lane_dot`, `bf16x8_dot`, `gemv_rows_dot`), the same
// operations in the same order: that file is left as it is, since the measured `kernel.dense`
// curves are keyed by its text.

inline float glu_bf16x2_dot(uint a, uint b) {
  const float a_lo = as_type<float>(a << 16);
  const float a_hi = as_type<float>(a & 0xffff0000u);
  const float b_lo = as_type<float>(b << 16);
  const float b_hi = as_type<float>(b & 0xffff0000u);
  return a_lo * b_lo + a_hi * b_hi;
}

template <typename T>
inline float glu_lane_dot(const device T* act_row, const device T* w_row, int K, int k0,
                          int stride) {
  float acc = 0.0f;
  if ((K & 1) == 0) {
    const device uint* a2 = reinterpret_cast<const device uint*>(act_row);
    const device uint* w2 = reinterpret_cast<const device uint*>(w_row);
    const int pairs = K >> 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int p = k0;
    for (; p + 3 * stride < pairs; p += 4 * stride) {
      acc0 += glu_bf16x2_dot(a2[p], w2[p]);
      acc1 += glu_bf16x2_dot(a2[p + stride], w2[p + stride]);
      acc2 += glu_bf16x2_dot(a2[p + 2 * stride], w2[p + 2 * stride]);
      acc3 += glu_bf16x2_dot(a2[p + 3 * stride], w2[p + 3 * stride]);
    }
    for (; p < pairs; p += stride) {
      acc0 += glu_bf16x2_dot(a2[p], w2[p]);
    }
    acc = (acc0 + acc1) + (acc2 + acc3);
  } else {
    for (int k = k0; k < K; k += stride) {
      acc += float(act_row[k]) * float(w_row[k]);
    }
  }
  return acc;
}

// `glu_lane_dot` over the gate row and the up row at once: each step's two loads in flight
// together, each sum in the order `glu_lane_dot` keeps it.
template <typename T>
inline float2 glu_lane_dots(const device T* act_row, const device T* gate_row,
                            const device T* up_row, int K, int k0, int stride) {
  if ((K & 1) == 0) {
    const device uint* a2 = reinterpret_cast<const device uint*>(act_row);
    const device uint* g2 = reinterpret_cast<const device uint*>(gate_row);
    const device uint* u2 = reinterpret_cast<const device uint*>(up_row);
    const int pairs = K >> 1;
    float g0 = 0.0f, g1 = 0.0f, g2s = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2s = 0.0f, u3 = 0.0f;
    int p = k0;
    for (; p + 3 * stride < pairs; p += 4 * stride) {
      const uint a0 = a2[p], a1 = a2[p + stride], a2v = a2[p + 2 * stride], a3 = a2[p + 3 * stride];
      g0 += glu_bf16x2_dot(a0, g2[p]);
      u0 += glu_bf16x2_dot(a0, u2[p]);
      g1 += glu_bf16x2_dot(a1, g2[p + stride]);
      u1 += glu_bf16x2_dot(a1, u2[p + stride]);
      g2s += glu_bf16x2_dot(a2v, g2[p + 2 * stride]);
      u2s += glu_bf16x2_dot(a2v, u2[p + 2 * stride]);
      g3 += glu_bf16x2_dot(a3, g2[p + 3 * stride]);
      u3 += glu_bf16x2_dot(a3, u2[p + 3 * stride]);
    }
    for (; p < pairs; p += stride) {
      g0 += glu_bf16x2_dot(a2[p], g2[p]);
      u0 += glu_bf16x2_dot(a2[p], u2[p]);
    }
    return float2((g0 + g1) + (g2s + g3), (u0 + u1) + (u2s + u3));
  }
  float g = 0.0f, u = 0.0f;
  for (int k = k0; k < K; k += stride) {
    const float a = float(act_row[k]);
    g += a * float(gate_row[k]);
    u += a * float(up_row[k]);
  }
  return float2(g, u);
}

inline float glu_bf16x8_dot(uint4 a, uint4 b) {
  return (glu_bf16x2_dot(a.x, b.x) + glu_bf16x2_dot(a.y, b.y)) +
         (glu_bf16x2_dot(a.z, b.z) + glu_bf16x2_dot(a.w, b.w));
}

template <typename T, int R>
inline void glu_rows_dot(const device T* act, int M, const device T* w_row, int K, int k0,
                         int stride, thread float* acc) {
  for (int r = 0; r < R; ++r) {
    acc[r] = 0.0f;
  }
  if ((K & 7) == 0) {
    const int octs = K >> 3;
    const device uint4* w8 = reinterpret_cast<const device uint4*>(w_row);
    const device uint4* a8 = reinterpret_cast<const device uint4*>(act);
    for (int p = k0; p < octs; p += stride) {
      const uint4 wv = w8[p];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < M) {
          acc[r] += glu_bf16x8_dot(a8[size_t(r) * size_t(octs) + size_t(p)], wv);
        }
      }
    }
  } else {
    for (int k = k0; k < K; k += stride) {
      const float wv = float(w_row[k]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < M) {
          acc[r] += float(act[size_t(r) * size_t(K) + size_t(k)]) * wv;
        }
      }
    }
  }
}

// `glu_rows_dot` over the gate row and the up row at once, each sum in its order.
template <typename T, int R>
inline void glu_rows_dots(const device T* act, int M, const device T* gate_row,
                          const device T* up_row, int K, int k0, int stride, thread float* g,
                          thread float* u) {
  for (int r = 0; r < R; ++r) {
    g[r] = 0.0f;
    u[r] = 0.0f;
  }
  if ((K & 7) == 0) {
    const int octs = K >> 3;
    const device uint4* g8 = reinterpret_cast<const device uint4*>(gate_row);
    const device uint4* u8 = reinterpret_cast<const device uint4*>(up_row);
    const device uint4* a8 = reinterpret_cast<const device uint4*>(act);
    for (int p = k0; p < octs; p += stride) {
      const uint4 gv = g8[p];
      const uint4 uv = u8[p];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < M) {
          const uint4 av = a8[size_t(r) * size_t(octs) + size_t(p)];
          g[r] += glu_bf16x8_dot(av, gv);
          u[r] += glu_bf16x8_dot(av, uv);
        }
      }
    }
  } else {
    for (int k = k0; k < K; k += stride) {
      const float gv = float(gate_row[k]);
      const float uv = float(up_row[k]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < M) {
          const float av = float(act[size_t(r) * size_t(K) + size_t(k)]);
          g[r] += av * gv;
          u[r] += av * uv;
        }
      }
    }
  }
}

// The stored row of unit column `n`'s gate in a `[gate | up]` weight laid in `B`-row blocks
// (`ParamLayout::GateUpBlocks`: the gate's block `j`, then the up's): its up's is `B` rows on.
template <int B>
inline size_t glu_gate_row(int n) {
  return size_t(n / B) * size_t(2 * B) + size_t(n % B);
}

#define PIE_GLU_ARGS                                                                               \
  const device bfloat *act [[buffer(0)]], const device bfloat *w [[buffer(1)]],                    \
      device bfloat *y [[buffer(2)]], const constant int &M [[buffer(3)]],                         \
      const constant int &N [[buffer(4)]], const constant int &K [[buffer(5)]],                    \
      const constant float &p0 [[buffer(6)]], const constant float &p1 [[buffer(7)]],              \
      const constant float &p2 [[buffer(8)]]

#define PIE_GLU_TYPES                                                                              \
  const device bfloat *, const device bfloat *, device bfloat *, const constant int &,             \
      const constant int &, const constant int &, const constant float &, const constant float &, \
      const constant float &

// The vector forms' threadgroup is the product's (`dense_gemv_t`'s, `S` simdgroups, as the host
// launches it): each simdgroup one stored row as the product takes it, the gate rows of `S / 2`
// unit columns and then their up rows, `B` rows on; the up's sums meet the gate's in threadgroup
// memory.

// One row: a simdgroup a stored row (`dense_gemv_t`), its dot as that form takes a column.
template <int S, int B, int G>
[[kernel]] void glu_gemv_t(PIE_GLU_ARGS, uint2 tgid [[threadgroup_position_in_grid]],
                           uint2 gid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int GLU_VECTOR_UNITS = S / 2;
  static_assert(B % GLU_VECTOR_UNITS == 0, "a threadgroup's unit columns are in one block");
  threadgroup float ups[GLU_VECTOR_UNITS];
  const int side = int(sg) / GLU_VECTOR_UNITS;
  const int n = int(tgid.x) * GLU_VECTOR_UNITS + int(sg) % GLU_VECTOR_UNITS;
  const int m = int(gid.y);
  const bool live = n < N && m < M;
  float sum = 0.0f;
  if (live) {
    const device bfloat* row = w + (glu_gate_row<B>(n) + size_t(side * B)) * size_t(K);
    sum = simd_sum(glu_lane_dot<bfloat>(act + size_t(m) * size_t(K), row, K, int(lane), SIMD_SIZE));
  }
  if (side == 1 && lane == 0) {
    ups[sg % GLU_VECTOR_UNITS] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (side == 0 && lane == 0 && live) {
    y[size_t(m) * size_t(N) + size_t(n)] = bfloat(glu_unit<G>(sum, ups[sg], p0, p1, p2));
  }
}
#define PIE_GLU_GEMV_POINT(name, s, b, g)                                                          \
  template [[host_name(name)]] [[kernel]] void glu_gemv_t<s, b, g>(PIE_GLU_TYPES, uint2, uint2,    \
                                                                   uint, uint);

PIE_CONST int KSPLIT_GROUP = 128;
PIE_CONST int KSPLIT_SIMDGROUPS = KSPLIT_GROUP / SIMD_SIZE;

// One row: a threadgroup a unit column (`dense_gemv_t_ksplit`).
template <int B, int G>
[[kernel]] void glu_gemv_t_ksplit(PIE_GLU_ARGS, uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[2][KSPLIT_SIMDGROUPS];
  const int n = int(tgid.x);
  const int m = int(tgid.y);
  if (n >= N || m >= M) {
    return;
  }
  const device bfloat* act_row = act + size_t(m) * size_t(K);
  const device bfloat* gate_row = w + glu_gate_row<B>(n) * size_t(K);
  const float2 dots = glu_lane_dots<bfloat>(act_row, gate_row, gate_row + size_t(B) * size_t(K),
                                            K, int(tid), KSPLIT_GROUP);
  const float g = simd_sum(dots.x);
  const float u = simd_sum(dots.y);
  if (lane == 0) {
    part[0][sg] = g;
    part[1][sg] = u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gate = 0.0f, up = 0.0f;
    for (int i = 0; i < KSPLIT_SIMDGROUPS; ++i) {
      gate += part[0][i];
      up += part[1][i];
    }
    y[size_t(m) * size_t(N) + size_t(n)] = bfloat(glu_unit<G>(gate, up, p0, p1, p2));
  }
}

#define PIE_GLU_GEMV_KSPLIT_POINT(name, b, g)                                                      \
  template [[host_name(name)]] [[kernel]] void glu_gemv_t_ksplit<b, g>(PIE_GLU_TYPES, uint2, uint, \
                                                                       uint, uint);

// `M` rows (2 to 8) against one stored row a simdgroup (`dense_gemv_t_rows`), `R` unrolled, the
// vector forms' threadgroup.
template <int R, int S, int B, int G>
[[kernel]] void glu_gemv_t_rows(PIE_GLU_ARGS, uint2 tgid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int GLU_VECTOR_UNITS = S / 2;
  static_assert(B % GLU_VECTOR_UNITS == 0, "a threadgroup's unit columns are in one block");
  threadgroup float ups[GLU_VECTOR_UNITS][R];
  const int side = int(sg) / GLU_VECTOR_UNITS;
  const int n = int(tgid.x) * GLU_VECTOR_UNITS + int(sg) % GLU_VECTOR_UNITS;
  const bool live = n < N;
  float acc[R];
  for (int r = 0; r < R; ++r) {
    acc[r] = 0.0f;
  }
  if (live) {
    const device bfloat* row = w + (glu_gate_row<B>(n) + size_t(side * B)) * size_t(K);
    glu_rows_dot<bfloat, R>(act, M, row, K, int(lane), SIMD_SIZE, acc);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    acc[r] = simd_sum(acc[r]);
    if (side == 1 && lane == 0) {
      ups[sg % GLU_VECTOR_UNITS][r] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (side == 0 && lane == 0 && live) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < M) {
        y[size_t(r) * size_t(N) + size_t(n)] =
            bfloat(glu_unit<G>(acc[r], ups[sg][r], p0, p1, p2));
      }
    }
  }
}
#define PIE_GLU_GEMV_ROWS_POINT(name, r, s, b, g)                                                  \
  template [[host_name(name)]] [[kernel]] void glu_gemv_t_rows<r, s, b, g>(PIE_GLU_TYPES, uint2,    \
                                                                          uint, uint);

// `M` rows (2 to 8), a threadgroup a unit column (`dense_gemv_t_ksplit_rows`).
template <int R, int B, int G>
[[kernel]] void glu_gemv_t_ksplit_rows(PIE_GLU_ARGS,
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[2][KSPLIT_SIMDGROUPS][R];
  const int n = int(tgid.x);
  if (n >= N) {
    return;
  }
  float g[R], u[R];
  const device bfloat* gate_row = w + glu_gate_row<B>(n) * size_t(K);
  glu_rows_dots<bfloat, R>(act, M, gate_row, gate_row + size_t(B) * size_t(K), K, int(tid),
                           KSPLIT_GROUP, g, u);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float gate = simd_sum(g[r]);
    const float up = simd_sum(u[r]);
    if (lane == 0) {
      part[0][sg][r] = gate;
      part[1][sg][r] = up;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(tid) < M) {
    float gate = 0.0f, up = 0.0f;
    for (int i = 0; i < KSPLIT_SIMDGROUPS; ++i) {
      gate += part[0][i][tid];
      up += part[1][i][tid];
    }
    y[size_t(tid) * size_t(N) + size_t(n)] = bfloat(glu_unit<G>(gate, up, p0, p1, p2));
  }
}

#define PIE_GLU_GEMV_KSPLIT_ROWS_POINT(name, r, b, g)                                              \
  template [[host_name(name)]] [[kernel]] void glu_gemv_t_ksplit_rows<r, b, g>(                    \
      PIE_GLU_TYPES, uint2, uint, uint, uint);

// `dense_gemm_t`'s row tile over `BN` contiguous stored rows of the interleaved weight: a gate
// block of `B == BN / 2` rows, then its up block, so the tile's column fragments `j` and `j + 1`
// (`WN == 2` simdgroups a row, `BN / 16` fragments each, `BN == 32`) hold one unit column's gate
// and up sums in the same thread: the unit lands from the registers, `B` columns a tile.
template <int BM, int BK, int BN, int WM, int WN, int B, int G>
[[kernel]] void glu_gemm_t(PIE_GLU_ARGS, uint3 tid [[threadgroup_position_in_grid]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]],
                           uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(WN == 2 && BN == 32, "a thread's fragments 0 and 1 are one column's gate and up");
  static_assert(BN == 2 * B, "a tile's stored rows are one gate block and its up block");
  constexpr int HALF = BN / 2;
  constexpr int BK_padded = BK + 16 / sizeof(bfloat);
  constexpr int tgp_size = WM * WN * SIMD_SIZE;
  using loader_a_t = pie::gemm::BlockLoader<bfloat, BM, BK, BK_padded, 1, tgp_size>;
  using loader_b_t = pie::gemm::BlockLoader<bfloat, BN, BK, BK_padded, 1, tgp_size>;
  using mma_t =
      pie::gemm::BlockMMA<bfloat, bfloat, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;

  threadgroup bfloat As[BM * BK_padded];
  threadgroup bfloat Bs[BN * BK_padded];

  const int y_row = int(tid.y) * BM;
  const int y_col = int(tid.x) * HALF;
  const short rows_left = short(min(M - y_row, BM));
  const short cols_left = short(min(N - y_col, HALF));
  const bool whole = rows_left == BM && cols_left == HALF;

  loader_a_t loader_a(act + size_t(y_row) * size_t(K), K, As, simd_gid, simd_lid);
  loader_b_t loader_b(w + size_t(2 * y_col) * size_t(K), K, Bs, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  int k = 0;
  for (; k + BK <= K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (whole) {
      loader_a.load_unsafe();
      loader_b.load_unsafe();
    } else {
      loader_a.load_safe(short2(short(BK), rows_left));
      loader_b.load_safe(short2(short(BK), short(BN)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
    loader_a.next();
    loader_b.next();
  }

  if (k < K) {
    const short tail = short(K - k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_a.load_safe(short2(tail, rows_left));
    loader_b.load_safe(short2(tail, short(BN)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(As, Bs);
  }

  // Fragment (i, 0) of this thread holds the gate sums of rows `sm + i * TM_stride`, columns
  // `sn, sn + 1`; fragment (i, 1) the up sums of the same rows and columns.
  constexpr short TM_stride = mma_t::TM_stride;
  device bfloat* dst = y + size_t(y_row) * size_t(N) + size_t(y_col);
#pragma unroll
  for (short i = 0; i < mma_t::TM; ++i) {
    thread auto& gate = mma_op.Ctile.frag_at(i, 0);
    thread auto& up = mma_op.Ctile.frag_at(i, 1);
    const short row = mma_op.sm + i * TM_stride;
#pragma unroll
    for (short e = 0; e < 2; ++e) {
      const short col = mma_op.sn + e;
      if (whole || (row < rows_left && col < cols_left)) {
        dst[size_t(row) * size_t(N) + size_t(col)] =
            bfloat(glu_unit<G>(gate[e], up[e], p0, p1, p2));
      }
    }
  }
}

#define PIE_GLU_GEMM_POINT(name, bm, bk, bn, wm, wn, b, g)                                         \
  template [[host_name(name)]] [[kernel]] void glu_gemm_t<bm, bk, bn, wm, wn, b, g>(               \
      PIE_GLU_TYPES, uint3, uint, uint);
