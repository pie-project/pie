#include "gdn_scan.metal"

// The gated-delta prompt scan in chunks (the WY form): each chunk of C rows
// is a few small matrix products on the simdgroup MMA, not C steps of the
// recurrence, so a request's serial chain is its chunks, not its rows.
//
// Per value column c (its state s, a key-wide vector), with g_t the row's log
// decay, b_t its beta, q~ and k~ the rows' inverse norms (q~ with the scale)
// and q, k, v the raw rows, the recurrence is
//   s_t = e^{g_t} s_{t-1} + k~_t k_t d_t,
//   d_t = b_t (v_t - k~_t k_t . e^{g_t} s_{t-1}),   y_t = q~_t q_t . s_t.
// Over a chunk from state S0, with G_i the chunk's running sum of g and
// gamma_i = e^{G_i}, it is, for the chunk's rows at once,
//   D = T b (V - diag(gamma k~) K S0),  T = (I + A)^-1,
//       A_ij = b_i k~_i k~_j (k_i . k_j) gamma_i / gamma_j for j < i,
//   Y = diag(gamma q~) Q S0 + P D,  P_ij = q~_i k~_j (q_i . k_j) gamma_i / gamma_j for j <= i,
//   S = gamma_C S0 + K^T diag(k~ gamma_C / gamma) D,
// every ratio of gammas at most 1. A chunk is a simdgroup's width of rows:
// the running sum is one simdgroup prefix sum and T's 8 x 8 diagonal blocks
// are a lane a column. T's blocks below them are
// T_ab = -T_aa sum_{b <= c < a} A_ac T_cb, 8 x 8 products.
//
// A threadgroup walks one request's value head over 8 * NS of its value
// columns, a simdgroup 8 of them over the whole key width, its state in its
// registers: every product but A, P and T stays in the simdgroup's own
// columns, and those three are shared out once a chunk. A chunk ends early
// at a row whose state lands in a snapshot slot.
namespace gdn_chunk_mma {
__attribute__((always_inline)) inline thread float2 &te(thread simdgroup_matrix<float, 8, 8> &m) {
  return reinterpret_cast<thread float2 &>(m.thread_elements());
}
__attribute__((always_inline)) inline thread bfloat2 &tb(thread simdgroup_matrix<bfloat, 8, 8> &m) {
  return reinterpret_cast<thread bfloat2 &>(m.thread_elements());
}
// c += a x b, every operand an 8 x 8 tile, a lane holding (fm, fn..fn + 1).
__attribute__((always_inline)) inline void mma(thread float2 &c, float2 a, float2 b) {
  simdgroup_matrix<float, 8, 8> A, B, C, D;
  te(A) = a;
  te(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
// The same on bf16 operands (the rows as they arrive), into f32.
__attribute__((always_inline)) inline void mma(thread float2 &c, bfloat2 a, bfloat2 b) {
  simdgroup_matrix<bfloat, 8, 8> A, B;
  simdgroup_matrix<float, 8, 8> C, D;
  tb(A) = a;
  tb(B) = b;
  te(C) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = te(D);
}
} // namespace gdn_chunk_mma

template <int NS>
[[kernel]] void
gdn_chunk(const device bfloat *qkv [[buffer(0)]], const device int *indptr [[buffer(1)]],
          const device float *gates [[buffer(2)]], device float *state [[buffer(3)]],
          const device uint *slots [[buffer(4)]], device float *y [[buffer(5)]],
          constant int &kh [[buffer(6)]], constant int &vh [[buffer(7)]],
          constant int &dk [[buffer(8)]], constant int &dv [[buffer(9)]],
          const device int *snaps [[buffer(10)]], constant int &snap_lane0 [[buffer(11)]],
          const device ulong *map [[buffer(12)]], uint3 tile [[threadgroup_position_in_grid]],
          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
          uint tid [[thread_index_in_threadgroup]]) {
  using gdn_chunk_mma::mma;
  // C: a simdgroup's width of rows. D: the head's width, keys and values.
  // DP: a staged row's pitch, 8 past the head so a column's 8 rows of an
  // MMA tile fall in different banks.
  constexpr int C = 32, D = 128, VB = 8 * NS, KT = D / 8, CT = C / 8, DP = D + 8;
  const int req = tile.z / vh, hv = tile.z % vh, hk = hv / (vh / kh);
  const int begin = indptr[req], end = indptr[req + 1];
  if (end <= begin)
    return;
  const int col0 = int(tile.y) * VB + int(sg) * 8;
  const size_t keys = size_t(kh) * dk, pitch = 2 * keys + size_t(vh) * dv;
  const float scale = 1.0f / metal::sqrt(float(dk));
  // The 8 x 8 tile element (fm, fn) and (fm, fn + 1) this lane holds.
  const int quad = int(lane) / 4;
  const int fm = (quad & 4) + ((int(lane) / 2) % 4), fn = (quad & 2) * 2 + (int(lane) % 2) * 2;

  threadgroup bfloat Ks[C][DP], Qs[C][DP];
  threadgroup float Ts[C][C + 1], Ps[C][C + 1];
  threadgroup float qn[C], kn[C], Gs[C], bs[C];

  device float *cells =
      gdn_cells<1, 1>(state, map, slots + size_t(begin) * pie_state_pieces(map), hv, vh, 0, dk, dv);
  // The state's tile kt: keys 8 kt + fm, values col0 + fn and + 1.
  float2 S[KT];
#pragma unroll
  for (int kt = 0; kt < KT; ++kt)
    S[kt] = float2(cells[size_t(col0 + fn) * dk + kt * 8 + fm],
                   cells[size_t(col0 + fn + 1) * dk + kt * 8 + fm]);
  // The rows whose state lands in a slot of its own, ascending; 0 ends them.
  const device int *snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + req) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  int snapped = 0;
  int snap_at = snap != nullptr ? begin + snap[0] : -1;

  for (int t0 = begin; t0 < end;) {
    int n = min(C, end - t0);
    if (snap_at > t0 && snap_at < t0 + n)
      n = snap_at - t0;
    // The chunk's raw query and key rows, zero past its rows: a zero row
    // has a zero beta and decay 1, so it moves nothing.
    for (int i = int(tid); i < C * D / 4; i += 32 * NS) {
      const int r = i / (D / 4), e = (i % (D / 4)) * 4;
      packed_bfloat4 qv = packed_bfloat4(0), kv = packed_bfloat4(0);
      if (r < n) {
        const device bfloat *row = qkv + size_t(t0 + r) * pitch + size_t(hk) * dk;
        qv = *reinterpret_cast<const device packed_bfloat4 *>(row + e);
        kv = *reinterpret_cast<const device packed_bfloat4 *>(row + keys + e);
      }
      *reinterpret_cast<threadgroup packed_bfloat4 *>(&Qs[r][e]) = qv;
      *reinterpret_cast<threadgroup packed_bfloat4 *>(&Ks[r][e]) = kv;
    }
    if (sg == 0) {
      const int r = int(lane);
      float g = 0.0f, b = 0.0f;
      if (r < n) {
        const size_t at = size_t(t0 + r) * 2 * vh + hv;
        g = gates[at];
        b = gates[at + vh];
      }
      Gs[r] = simd_prefix_inclusive_sum(g);
      bs[r] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < C; r += NS) {
      const float4 qv = float4(*reinterpret_cast<const threadgroup packed_bfloat4 *>(&Qs[r][lane * 4]));
      const float4 kv = float4(*reinterpret_cast<const threadgroup packed_bfloat4 *>(&Ks[r][lane * 4]));
      const float qs = simd_sum(dot(qv, qv)), ks = simd_sum(dot(kv, kv));
      if (lane == 0) {
        qn[r] = metal::rsqrt(qs + 1e-6f) * scale;
        kn[r] = metal::rsqrt(ks + 1e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A (into Ts) and P, their tiles on or below the diagonal shared out
    // among the simdgroups.
    constexpr int TRI = CT * (CT + 1) / 2;
    for (int job = int(sg); job < 2 * TRI; job += NS) {
      const bool is_p = job >= TRI;
      int b = is_p ? job - TRI : job, a = 0;
      while (b > a) {
        b -= a + 1;
        ++a;
      }
      const threadgroup bfloat(*rows)[DP] = is_p ? Qs : Ks;
      float2 acc = 0.0f;
#pragma unroll
      for (int kt = 0; kt < KT; ++kt)
        mma(acc, *reinterpret_cast<const threadgroup bfloat2 *>(&rows[a * 8 + fm][kt * 8 + fn]),
            bfloat2(Ks[b * 8 + fn][kt * 8 + fm], Ks[b * 8 + fn + 1][kt * 8 + fm]));
      const int i = a * 8 + fm;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = b * 8 + fn + e;
        const float w = metal::exp(Gs[i] - Gs[j]) * kn[j] * acc[e];
        if (is_p)
          Ps[i][j] = j <= i ? w * qn[i] : 0.0f;
        else
          Ts[i][j] = j < i ? w * kn[i] * bs[i] : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // T = (I + A)^-1 on one simdgroup, while the others start on K S0.
    if (sg == 0) {
      const int blk = int(lane) / 8, col = int(lane) % 8, o = blk * 8;
      float t[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float acc = i == col ? 1.0f : 0.0f;
#pragma unroll
        for (int m = 0; m < i; ++m)
          acc = fma(-Ts[o + i][o + m], t[m], acc);
        t[i] = acc;
      }
      float2 Ab[CT][CT];
#pragma unroll
      for (int a = 1; a < CT; ++a)
#pragma unroll
        for (int c = 0; c < a; ++c)
          Ab[a][c] = float2(Ts[a * 8 + fm][c * 8 + fn], Ts[a * 8 + fm][c * 8 + fn + 1]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        Ts[o + i][o + col] = t[i];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float2 Tb[CT][CT];
#pragma unroll
      for (int a = 0; a < CT; ++a)
        Tb[a][a] = float2(Ts[a * 8 + fm][a * 8 + fn], Ts[a * 8 + fm][a * 8 + fn + 1]);
#pragma unroll
      for (int a = 1; a < CT; ++a) {
#pragma unroll
        for (int b = 0; b < a; ++b) {
          float2 acc = 0.0f;
#pragma unroll
          for (int c = b; c < a; ++c)
            mma(acc, Ab[a][c], Tb[c][b]);
          float2 r = 0.0f;
          mma(r, Tb[a][a], -acc);
          Tb[a][b] = r;
          Ts[a * 8 + fm][b * 8 + fn] = r.x;
          Ts[a * 8 + fm][b * 8 + fn + 1] = r.y;
        }
      }
    }
    // X = b (V - diag(gamma k~) K S0) and Y = diag(gamma q~) Q S0 on this
    // simdgroup's columns.
    float2 X[CT], Y[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
      X[ct] = 0.0f;
      Y[ct] = 0.0f;
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        mma(X[ct], float2(*reinterpret_cast<const threadgroup bfloat2 *>(&Ks[ct * 8 + fm][kt * 8 + fn])), S[kt]);
        mma(Y[ct], float2(*reinterpret_cast<const threadgroup bfloat2 *>(&Qs[ct * 8 + fm][kt * 8 + fn])), S[kt]);
      }
      const int i = ct * 8 + fm;
      const float gamma = metal::exp(Gs[i]);
      float2 v = 0.0f;
      if (i < n)
        v = float2(*reinterpret_cast<const device packed_bfloat2 *>(
            qkv + size_t(t0 + i) * pitch + 2 * keys + size_t(hv) * dv + col0 + fn));
      X[ct] = bs[i] * (v - X[ct] * (kn[i] * gamma));
      Y[ct] *= qn[i] * gamma;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // D = T X, then Y += P D, landed for the chunk's own rows.
    float2 Dm[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
      Dm[ct] = 0.0f;
#pragma unroll
      for (int c = 0; c <= ct; ++c)
        mma(Dm[ct], float2(Ts[ct * 8 + fm][c * 8 + fn], Ts[ct * 8 + fm][c * 8 + fn + 1]), X[c]);
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
      for (int c = 0; c <= ct; ++c)
        mma(Y[ct], float2(Ps[ct * 8 + fm][c * 8 + fn], Ps[ct * 8 + fm][c * 8 + fn + 1]), Dm[c]);
      const int i = ct * 8 + fm;
      if (i < n)
        *reinterpret_cast<device float2 *>(y + (size_t(t0 + i) * vh + hv) * dv + col0 + fn) = Y[ct];
    }
    // S = gamma_C S0 + K^T diag(k~ gamma_C / gamma) D.
    // Padding adds no decay, but its float prefix can round differently.
    const float last = Gs[n - 1];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
      const int i = ct * 8 + fm;
      Dm[ct] *= kn[i] * metal::exp(last - Gs[i]);
    }
    const float decay = metal::exp(last);
#pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
      S[kt] *= decay;
#pragma unroll
      for (int ct = 0; ct < CT; ++ct)
        mma(S[kt], float2(float(Ks[ct * 8 + fn][kt * 8 + fm]), float(Ks[ct * 8 + fn + 1][kt * 8 + fm])),
            Dm[ct]);
    }
    if (t0 + n == snap_at) {
      device float *slot = gdn_cells<1, 1>(
          state, map, snap + PIE_RS_SNAPSHOTS + snapped * int(pie_state_pieces(map)), hv, vh, 0, dk, dv);
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        slot[size_t(col0 + fn) * dk + kt * 8 + fm] = S[kt].x;
        slot[size_t(col0 + fn + 1) * dk + kt * 8 + fm] = S[kt].y;
      }
      ++snapped;
      snap_at = snapped < PIE_RS_SNAPSHOTS && snap[snapped] > 0 ? begin + snap[snapped] : -1;
    }
    // The next chunk restages the rows and T and P.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    t0 += n;
  }
#pragma unroll
  for (int kt = 0; kt < KT; ++kt) {
    cells[size_t(col0 + fn) * dk + kt * 8 + fm] = S[kt].x;
    cells[size_t(col0 + fn + 1) * dk + kt * 8 + fm] = S[kt].y;
  }
}

#define PIE_STAMP_gdn_chunk(entry, ns)                                                            \
  template [[host_name(entry)]] [[kernel]] void gdn_chunk<ns>(                                    \
      const device bfloat *, const device int *, const device float *, device float *,            \
      const device uint *, device float *, constant int &, constant int &, constant int &,        \
      constant int &, const device int *, constant int &, const device ulong *, uint3, uint,      \
      uint, uint);
