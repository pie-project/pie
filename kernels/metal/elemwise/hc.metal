#include <metal_stdlib>

using namespace metal;


constant constexpr int HC_MAX_MULT = 8;

constant constexpr int HC_GATES_CHUNK = 256;


template <typename T>
[[kernel]] void hc_expand(
    const device T* input      [[buffer(0)]],
    device T* output           [[buffer(1)]],
    const constant int& n_rows [[buffer(2)]],
    const constant int& M      [[buffer(3)]],
    const constant int& H      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int n = int(gid.y);
  if (h >= H || n >= n_rows) return;
  const T val = input[size_t(n) * size_t(H) + size_t(h)];
  device T* out = output + size_t(n) * size_t(M) * size_t(H) + size_t(h);
  for (int m = 0; m < M; ++m) {
    out[size_t(m) * size_t(H)] = val;
  }
}

#define instantiate_hc_expand(name, itype)                        \
  template [[host_name("hc_expand_" #name)]]                      \
  [[kernel]] void hc_expand<itype>(                               \
      const device itype*, device itype*,                         \
      const constant int&, const constant int&, const constant int&, \
      uint2);

instantiate_hc_expand(bfloat16, bfloat)


template <typename T, int BLOCK>
[[kernel]] void hc_rmsnorm_f32(
    const device T* input      [[buffer(0)]],
    device float* output       [[buffer(1)]],
    const constant int& dim    [[buffer(2)]],
    const constant float& eps  [[buffer(3)]],
    uint gid        [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size    [[threads_per_threadgroup]]) {
  threadgroup float partials[BLOCK / 32];
  threadgroup float inv_rms[1];

  const size_t base = size_t(gid) * size_t(dim);
  const device T* row = input + base;
  device float* out = output + base;

  float local = 0.0f;
  for (uint d = lid; d < uint(dim); d += tg_size) {
    const float v = float(row[d]);
    local += v * v;
  }
  local = simd_sum(local);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float total = simd_sum(partials[simd_lane]);
    if (simd_lane == 0) inv_rms[0] = precise::rsqrt(total / float(dim) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float s = inv_rms[0];
  for (uint d = lid; d < uint(dim); d += tg_size) {
    out[d] = float(row[d]) * s;
  }
}

#define instantiate_hc_rmsnorm_f32(name, itype, block)            \
  template [[host_name("hc_rmsnorm_f32_" #name)]]                 \
  [[kernel]] void hc_rmsnorm_f32<itype, block>(                   \
      const device itype*, device float*,                         \
      const constant int&, const constant float&,                 \
      uint, uint, uint, uint, uint);

instantiate_hc_rmsnorm_f32(bfloat16, bfloat, 256)


template <int BLOCK>
[[kernel]] void hc_project(
    const device float* normed  [[buffer(0)]],
    const device float* hc_fn   [[buffer(1)]],
    device float* mixes         [[buffer(2)]],
    const constant int& fan_in  [[buffer(3)]],
    const constant int& mix_hc  [[buffer(4)]],
    uint gid        [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size    [[threads_per_threadgroup]]) {
  threadgroup float partials[BLOCK / 32];

  const int o = int(gid) % mix_hc;
  const int n = int(gid) / mix_hc;

  const device float* row = normed + size_t(n) * size_t(fan_in);
  const device float* w = hc_fn + size_t(o) * size_t(fan_in);

  float local = 0.0f;
  for (uint d = lid; d < uint(fan_in); d += tg_size) {
    local += row[d] * w[d];
  }
  local = simd_sum(local);

  constexpr int GROUPS = BLOCK / 32;
  if (lid < uint(GROUPS)) partials[lid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float held = simd_lane < uint(GROUPS) ? partials[simd_lane] : 0.0f;
    const float total = simd_sum(held);
    if (simd_lane == 0) {
      mixes[size_t(n) * size_t(mix_hc) + size_t(o)] = total;
    }
  }
}

#define instantiate_hc_project(block)                             \
  template [[host_name("hc_project")]]                            \
  [[kernel]] void hc_project<block>(                              \
      const device float*, const device float*, device float*,    \
      const constant int&, const constant int&,                   \
      uint, uint, uint, uint, uint);

instantiate_hc_project(256)


// The combine gate's Sinkhorn normalization over `MM` streams: a row
// softmax plus `hc_eps`, a column normalization, and `iters - 1` more row
// and column normalizations, lane `tid < MM` a row, then a column, of
// `comb` (threadgroup memory, row-major). `hc_gates` and
// `hc_gates_shifted_norm` both run it, so their gates agree bit for bit.
// ONE_SIMD: only the first simdgroup calls it.
template <int MM, bool ONE_SIMD>
METAL_FUNC void hc_sinkhorn(threadgroup float* comb, int tid, float hc_eps, int iters) {
  auto step = [] {
    if (ONE_SIMD) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  if (tid < MM) {
    float max_v = -INFINITY;
    for (int j = 0; j < MM; ++j) max_v = max(max_v, comb[tid * MM + j]);
    float sum = 0.0f;
    for (int j = 0; j < MM; ++j) {
      comb[tid * MM + j] = precise::exp(comb[tid * MM + j] - max_v);
      sum += comb[tid * MM + j];
    }
    for (int j = 0; j < MM; ++j) comb[tid * MM + j] = comb[tid * MM + j] / sum + hc_eps;
  }
  step();
  if (tid < MM) {
    float col_sum = 0.0f;
    for (int i = 0; i < MM; ++i) col_sum += comb[i * MM + tid];
    col_sum += hc_eps;
    for (int i = 0; i < MM; ++i) comb[i * MM + tid] = comb[i * MM + tid] / col_sum;
  }
  step();
  for (int iter = 0; iter < iters - 1; ++iter) {
    if (tid < MM) {
      float row_sum = 0.0f;
      for (int j = 0; j < MM; ++j) row_sum += comb[tid * MM + j];
      row_sum += hc_eps;
      for (int j = 0; j < MM; ++j) comb[tid * MM + j] = comb[tid * MM + j] / row_sum;
    }
    step();
    if (tid < MM) {
      float col_sum = 0.0f;
      for (int i = 0; i < MM; ++i) col_sum += comb[i * MM + tid];
      col_sum += hc_eps;
      for (int i = 0; i < MM; ++i) comb[i * MM + tid] = comb[i * MM + tid] / col_sum;
    }
    step();
  }
}


template <typename T, int BLOCK>
[[kernel]] void hc_gates(
    const device float* mixes    [[buffer(0)]],
    const device float* scale    [[buffer(1)]],
    const device float* base     [[buffer(2)]],
    const device T* residual     [[buffer(3)]],
    device float* post_mix       [[buffer(4)]],
    device float* comb_mix       [[buffer(5)]],
    device T* layer_input        [[buffer(6)]],
    const constant int& M        [[buffer(7)]],
    const constant int& H        [[buffer(8)]],
    const constant float& hc_eps [[buffer(9)]],
    const constant float& hc_post_alpha [[buffer(10)]],
    const constant int& sinkhorn_iters  [[buffer(11)]],
    const constant int& combined [[buffer(12)]],
    uint2 gid    [[threadgroup_position_in_grid]],
    uint2 lid2   [[thread_position_in_threadgroup]],
    uint2 tg2    [[threads_per_threadgroup]]) {
  const uint lid = lid2.x;
  const uint tg_size = tg2.x;

  const int n = int(gid.x);
  const int tid = int(lid);

  // Without a combine (the independent form) the row is the pre and post
  // logits alone, the post gate carries the eps the pre gate does, and the
  // combine is the identity.
  const int mix_hc = combined ? M * 2 + M * M : M * 2;
  const device float* row = mixes + size_t(n) * size_t(mix_hc);

  threadgroup float pre[HC_MAX_MULT];
  threadgroup float post[HC_MAX_MULT];
  threadgroup float comb[HC_MAX_MULT * HC_MAX_MULT];

  if (tid < M) {
    const float logit = row[tid] * scale[0] + base[tid];
    pre[tid] = 1.0f / (1.0f + precise::exp(-logit)) + hc_eps;
  }
  if (tid < M) {
    const float logit = row[M + tid] * scale[1] + base[M + tid];
    post[tid] = 1.0f / (1.0f + precise::exp(-logit)) * hc_post_alpha + (combined ? 0.0f : hc_eps);
    if (gid.y == 0) post_mix[size_t(n) * size_t(M) + size_t(tid)] = post[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!combined) {
    if (tid < M * M && gid.y == 0) {
      comb_mix[size_t(n) * size_t(M) * size_t(M) + size_t(tid)] = (tid / M == tid % M) ? 1.0f : 0.0f;
    }
    const device T* res_n = residual + size_t(n) * size_t(M) * size_t(H);
    device T* out = layer_input + size_t(n) * size_t(H);
    const uint h_begin = gid.y * uint(HC_GATES_CHUNK);
    const uint h_end = min(uint(H), h_begin + uint(HC_GATES_CHUNK));
    for (uint h = h_begin + lid; h < h_end; h += tg_size) {
      float acc = 0.0f;
      for (int i = 0; i < M; ++i) {
        acc += pre[i] * float(res_n[size_t(i) * size_t(H) + size_t(h)]);
      }
      out[h] = T(acc);
    }
    return;
  }

  if (tid < M * M) {
    comb[tid] = row[2 * M + tid] * scale[2] + base[2 * M + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (M == 4) {
    hc_sinkhorn<4, false>(comb, tid, hc_eps, sinkhorn_iters);
  } else {
    if (tid < M) {
      float max_v = -INFINITY;
      for (int j = 0; j < M; ++j) max_v = max(max_v, comb[tid * M + j]);
      float sum = 0.0f;
      for (int j = 0; j < M; ++j) {
        comb[tid * M + j] = precise::exp(comb[tid * M + j] - max_v);
        sum += comb[tid * M + j];
      }
      for (int j = 0; j < M; ++j) comb[tid * M + j] = comb[tid * M + j] / sum + hc_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M) {
      float col_sum = 0.0f;
      for (int i = 0; i < M; ++i) col_sum += comb[i * M + tid];
      col_sum += hc_eps;
      for (int i = 0; i < M; ++i) comb[i * M + tid] = comb[i * M + tid] / col_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
      if (tid < M) {
        float row_sum = 0.0f;
        for (int j = 0; j < M; ++j) row_sum += comb[tid * M + j];
        row_sum += hc_eps;
        for (int j = 0; j < M; ++j) comb[tid * M + j] = comb[tid * M + j] / row_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid < M) {
        float col_sum = 0.0f;
        for (int i = 0; i < M; ++i) col_sum += comb[i * M + tid];
        col_sum += hc_eps;
        for (int i = 0; i < M; ++i) comb[i * M + tid] = comb[i * M + tid] / col_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid < M * M && gid.y == 0) {
    comb_mix[size_t(n) * size_t(M) * size_t(M) + size_t(tid)] = comb[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* res_n = residual + size_t(n) * size_t(M) * size_t(H);
  device T* out = layer_input + size_t(n) * size_t(H);

  const uint h_begin = gid.y * uint(HC_GATES_CHUNK);
  const uint h_end = min(uint(H), h_begin + uint(HC_GATES_CHUNK));
  for (uint h = h_begin + lid; h < h_end; h += tg_size) {
    float acc = 0.0f;
    for (int i = 0; i < M; ++i) {
      acc += pre[i] * float(res_n[size_t(i) * size_t(H) + size_t(h)]);
    }
    out[h] = T(acc);
  }
}

#define instantiate_hc_gates(name, itype, block)                  \
  template [[host_name("hc_gates_" #name)]]                       \
  [[kernel]] void hc_gates<itype, block>(                         \
      const device float*, const device float*, const device float*, \
      const device itype*, device float*, device float*, device itype*, \
      const constant int&, const constant int&, const constant float&, \
      const constant float&, const constant int&, const constant int&, \
      uint2, uint2, uint2);

instantiate_hc_gates(bfloat16, bfloat, 256)


template <typename T, int BLOCK>
[[kernel]] void hc_collapse(
    const device float* mixes    [[buffer(0)]],
    const device float* scale    [[buffer(1)]],
    const device float* base     [[buffer(2)]],
    const device T* residual     [[buffer(3)]],
    device T* out                [[buffer(4)]],
    const constant int& M        [[buffer(5)]],
    const constant int& H        [[buffer(6)]],
    const constant float& hc_eps [[buffer(7)]],
    uint gid     [[threadgroup_position_in_grid]],
    uint lid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int n = int(gid);
  const int tid = int(lid);

  threadgroup float gates[HC_MAX_MULT];
  if (tid < M) {
    const float logit = mixes[size_t(n) * size_t(M) + size_t(tid)] * scale[0] + base[tid];
    gates[tid] = 1.0f / (1.0f + precise::exp(-logit)) + hc_eps;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* res_n = residual + size_t(n) * size_t(M) * size_t(H);
  device T* out_n = out + size_t(n) * size_t(H);
  for (uint h = lid; h < uint(H); h += tg_size) {
    float acc = 0.0f;
    for (int i = 0; i < M; ++i) {
      acc += gates[i] * float(res_n[size_t(i) * size_t(H) + size_t(h)]);
    }
    out_n[h] = T(acc);
  }
}

#define instantiate_hc_collapse(name, itype, block)               \
  template [[host_name("hc_collapse_" #name)]]                    \
  [[kernel]] void hc_collapse<itype, block>(                      \
      const device float*, const device float*, const device float*, \
      const device itype*, device itype*,                         \
      const constant int&, const constant int&, const constant float&, \
      uint, uint, uint);

instantiate_hc_collapse(bfloat16, bfloat, 256)


template <typename T>
[[kernel]] void hc_fold(
    const device T* x            [[buffer(0)]],
    const device T* residual     [[buffer(1)]],
    const device float* post_mix [[buffer(2)]],
    const device float* comb_mix [[buffer(3)]],
    device T* out                [[buffer(4)]],
    const constant int& n_rows   [[buffer(5)]],
    const constant int& M        [[buffer(6)]],
    const constant int& H        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (M > HC_MAX_MULT) return;
  const int h = int(gid.x);
  const int n = int(gid.y);
  if (h >= H || n >= n_rows) return;

  const device float* comb_n = comb_mix + size_t(n) * size_t(M) * size_t(M);
  const device float* post_n = post_mix + size_t(n) * size_t(M);
  const float x_h = float(x[size_t(n) * size_t(H) + size_t(h)]);
  const device T* res_n = residual + size_t(n) * size_t(M) * size_t(H) + size_t(h);

  float r[HC_MAX_MULT];
  for (int i = 0; i < M; ++i) {
    r[i] = float(res_n[size_t(i) * size_t(H)]);
  }

  device T* out_n = out + size_t(n) * size_t(M) * size_t(H) + size_t(h);
  for (int j = 0; j < M; ++j) {
    float acc = post_n[j] * x_h;
    for (int i = 0; i < M; ++i) {
      acc += comb_n[i * M + j] * r[i];
    }
    out_n[size_t(j) * size_t(H)] = T(acc);
  }
}

#define instantiate_hc_fold(name, itype)                          \
  template [[host_name("hc_fold_" #name)]]                        \
  [[kernel]] void hc_fold<itype>(                                 \
      const device itype*, const device itype*,                   \
      const device float*, const device float*, device itype*,    \
      const constant int&, const constant int&, const constant int&, \
      uint2);

instantiate_hc_fold(bfloat16, bfloat)

// ---------------------------------------------------------------------------
// Single-Pass mHC pre-mix (`fused.hc_fold_pre_shifted`, `fused.hc_pre_shifted`)
// in two launches, each the arithmetic of the kernels it replaces, in their
// order: `hc_fold` -> `hc_rmsnorm_f32` -> `hc_project`, then `hc_gates` (the
// streams' own mixes: post and combine) -> `hc_gates` (the previous mixes:
// the pre-mixed row) -> `rms_single_row`.
// ---------------------------------------------------------------------------

// The streams' count the fused pre-mix serves (DeepSeek-V4.1's), at compile
// time: every per-element loop unrolls and the fold's coefficients index
// threadgroup memory, not a spilled array.
constant constexpr int HC_PRE_M = 4;
// The elements a lane loads ahead of summing them: its loads in flight
// together, its sums still one after another in `hc_rmsnorm_f32`'s and
// `hc_project`'s order.
constant constexpr int HC_PRE_BATCH = 20;
// The positions a lane holds a stream's elements at in registers on the
// fast path: a 5120-wide stream at 256 threads. Another width takes the
// batched loop, the same sums, slower.
constant constexpr int HC_PRE_SPAN = 20;
// The runs of `N_READS` a lane norms the pre-mixed row in, held in
// registers (a 5120-wide row at 256 threads).
constant constexpr int HC_PRE_GROUPS = 5;

// The `d`th element of row `n`'s streams: the fold of the sublayer output `x`
// into `residual` as `hc_fold` lands it (rounded to `T`; `coef` the combine
// gate, then the post gate), or the stream element as it stands.
template <typename T, bool FOLD>
METAL_FUNC float hc_stream_at(
    const device T* x_n, const device T* res_n, threadgroup const float* coef,
    uint H, uint d) {
  if (!FOLD) return float(res_n[d]);
  const uint j = d / H;
  const uint h = d - j * H;
  const float x_h = float(x_n[h]);
  float r[HC_PRE_M];
#pragma unroll
  for (int i = 0; i < HC_PRE_M; ++i) r[i] = float(res_n[size_t(i) * size_t(H) + size_t(h)]);
  float acc = coef[HC_PRE_M * HC_PRE_M + j] * x_h;
#pragma unroll
  for (int i = 0; i < HC_PRE_M; ++i) acc += coef[i * HC_PRE_M + int(j)] * r[i];
  return float(T(acc));
}

// One threadgroup a (row, mix): the row's streams (folded first under FOLD,
// threadgroup `o == 0` landing them), their unscaled f32 RMS norm, and the
// norm's dot with the projection's `o`th row. Every reduction runs in the
// order `hc_rmsnorm_f32` and `hc_project` run it at BLOCK threads.
template <typename T, int BLOCK, bool FOLD>
[[kernel]] void hc_fold_norm_project(
    const device T* x            [[buffer(0)]],
    const device T* residual     [[buffer(1)]],
    const device float* post_in  [[buffer(2)]],
    const device float* comb_in  [[buffer(3)]],
    const device float* plane    [[buffer(4)]],
    device T* folded             [[buffer(5)]],
    device float* mixes          [[buffer(6)]],
    const constant int& M        [[buffer(7)]],
    const constant int& H        [[buffer(8)]],
    const constant int& mix_hc   [[buffer(9)]],
    const constant float& eps    [[buffer(10)]],
    uint gid        [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (M != HC_PRE_M) return;
  threadgroup float partials[32];
  threadgroup float inv_rms[1];
  threadgroup float coef[HC_PRE_M * HC_PRE_M + HC_PRE_M];

  const int o = int(gid) % mix_hc;
  const int n = int(gid) / mix_hc;
  const uint width = uint(H);
  const uint dim = uint(HC_PRE_M) * width;
  const device T* x_n = FOLD ? x + size_t(n) * size_t(H) : x;
  const device T* res_n = residual + size_t(n) * size_t(dim);
  if (FOLD && lid < uint(HC_PRE_M * HC_PRE_M + HC_PRE_M)) {
    coef[lid] = lid < uint(HC_PRE_M * HC_PRE_M)
        ? comb_in[size_t(n) * size_t(HC_PRE_M * HC_PRE_M) + lid]
        : post_in[size_t(n) * size_t(HC_PRE_M) + lid - uint(HC_PRE_M * HC_PRE_M)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint STRIDE = uint(BLOCK) * uint(HC_PRE_BATCH);
  const device float* w = plane + size_t(o) * size_t(dim);
  device T* out_n = folded + size_t(n) * size_t(dim);
  const bool lands = FOLD && o == 0;

  if (width == uint(BLOCK) * uint(HC_PRE_SPAN)) {
    // A lane's elements (`d = lid + BLOCK * k`, in that order) are its
    // HC_PRE_SPAN positions in each stream, stream by stream: folded once
    // into registers, from one load of `x` and of each stream a position,
    // and held for both sums.
    float v[HC_PRE_M][HC_PRE_SPAN];
#pragma unroll
    for (int k = 0; k < HC_PRE_SPAN; ++k) {
      {
        const uint h = lid + uint(k) * uint(BLOCK);
        if (FOLD) {
          const float x_h = float(x_n[h]);
          float r[HC_PRE_M];
#pragma unroll
          for (int i = 0; i < HC_PRE_M; ++i) r[i] = float(res_n[size_t(i) * size_t(width) + h]);
#pragma unroll
          for (int j = 0; j < HC_PRE_M; ++j) {
            float acc = coef[HC_PRE_M * HC_PRE_M + j] * x_h;
#pragma unroll
            for (int i = 0; i < HC_PRE_M; ++i) acc += coef[i * HC_PRE_M + j] * r[i];
            v[j][k] = float(T(acc));
          }
        } else {
#pragma unroll
          for (int j = 0; j < HC_PRE_M; ++j) v[j][k] = float(res_n[size_t(j) * size_t(width) + h]);
        }
      }
    }
    float local = 0.0f;
#pragma unroll
    for (int j = 0; j < HC_PRE_M; ++j) {
#pragma unroll
      for (int k = 0; k < HC_PRE_SPAN; ++k) {
        local = fma(v[j][k], v[j][k], local);
      }
    }
    local = simd_sum(local);
    if (simd_group == 0) partials[simd_lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0) partials[simd_group] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
      const float total = simd_sum(partials[simd_lane]);
      if (simd_lane == 0) inv_rms[0] = precise::rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = inv_rms[0];

    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < HC_PRE_M; ++j) {
      float wv[HC_PRE_SPAN];
#pragma unroll
      for (int k = 0; k < HC_PRE_SPAN; ++k) {
        wv[k] = w[size_t(j) * size_t(width) + lid + uint(k) * uint(BLOCK)];
      }
#pragma unroll
      for (int k = 0; k < HC_PRE_SPAN; ++k) {
        {
          const uint d = uint(j) * width + lid + uint(k) * uint(BLOCK);
          if (lands) out_n[d] = T(v[j][k]);
          const float normed = v[j][k] * s;
          dot = fma(normed, wv[k], dot);
        }
      }
    }
    dot = simd_sum(dot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) partials[simd_lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0) partials[simd_group] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
      const float total = simd_sum(partials[simd_lane]);
      if (simd_lane == 0) mixes[size_t(n) * size_t(mix_hc) + size_t(o)] = total;
    }
    return;
  }

  float local = 0.0f;
  for (uint at = lid; at < dim; at += STRIDE) {
    float v[HC_PRE_BATCH];
#pragma unroll
    for (int b = 0; b < HC_PRE_BATCH; ++b) {
      const uint d = at + uint(b) * uint(BLOCK);
      v[b] = d < dim ? hc_stream_at<T, FOLD>(x_n, res_n, coef, width, d) : 0.0f;
    }
#pragma unroll
    for (int b = 0; b < HC_PRE_BATCH; ++b) {
      if (at + uint(b) * uint(BLOCK) < dim) local += v[b] * v[b];
    }
  }
  local = simd_sum(local);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float total = simd_sum(partials[simd_lane]);
    if (simd_lane == 0) inv_rms[0] = precise::rsqrt(total / float(dim) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float s = inv_rms[0];

  float dot = 0.0f;
  for (uint at = lid; at < dim; at += STRIDE) {
    float v[HC_PRE_BATCH];
    float wv[HC_PRE_BATCH];
#pragma unroll
    for (int b = 0; b < HC_PRE_BATCH; ++b) {
      const uint d = at + uint(b) * uint(BLOCK);
      v[b] = d < dim ? hc_stream_at<T, FOLD>(x_n, res_n, coef, width, d) : 0.0f;
      wv[b] = d < dim ? w[d] : 0.0f;
    }
#pragma unroll
    for (int b = 0; b < HC_PRE_BATCH; ++b) {
      const uint d = at + uint(b) * uint(BLOCK);
      if (d < dim) {
        if (lands) out_n[d] = T(v[b]);
        const float normed = v[b] * s;
        dot += normed * wv[b];
      }
    }
  }
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float total = simd_sum(partials[simd_lane]);
    if (simd_lane == 0) mixes[size_t(n) * size_t(mix_hc) + size_t(o)] = total;
  }
}

#define instantiate_hc_fold_norm_project(name, itype, block)          \
  template [[host_name("hc_fold_norm_project_" #name)]]              \
  [[kernel]] void hc_fold_norm_project<itype, block, true>(          \
      const device itype*, const device itype*, const device float*, \
      const device float*, const device float*, device itype*,       \
      device float*, const constant int&, const constant int&,       \
      const constant int&, const constant float&,                    \
      uint, uint, uint, uint);                                        \
  template [[host_name("hc_norm_project_" #name)]]                   \
  [[kernel]] void hc_fold_norm_project<itype, block, false>(         \
      const device itype*, const device itype*, const device float*, \
      const device float*, const device float*, device itype*,       \
      device float*, const constant int&, const constant int&,       \
      const constant int&, const constant float&,                    \
      uint, uint, uint, uint);

instantiate_hc_fold_norm_project(bfloat16, bfloat, 256)


// The pre-mixed row's `N_READS` elements from `h0`: `hc_gates`' sum over the
// streams, each rounded to `T`; past the row, zero.
template <typename T, int N_READS>
METAL_FUNC void hc_pre_mixed_run(
    const device T* res_n, threadgroup const float* pre, int M, uint H, uint h0,
    thread T* out) {
  float r[N_READS][HC_MAX_MULT];
#pragma unroll
  for (int k = 0; k < N_READS; ++k) {
    const uint h = h0 + uint(k);
    for (int i = 0; i < M; ++i) {
      r[k][i] = 0.0f;
      if (h < H) r[k][i] = float(res_n[size_t(i) * size_t(H) + size_t(h)]);
    }
  }
#pragma unroll
  for (int k = 0; k < N_READS; ++k) {
    float acc = 0.0f;
    for (int i = 0; i < M; ++i) acc += pre[i] * r[k][i];
    out[k] = T(acc);
  }
}

// Two threadgroups a row. The first: the previous mixes' pre gate, the
// pre-mixed row and its RMS norm through `weight`, as `rms_single_row<T, 4>`
// norms it at this threadgroup's width. The second, its first simdgroup:
// the streams' own mixes' post gate and Sinkhorn-normalized combine gate.
template <typename T>
[[kernel]] void hc_gates_shifted_norm(
    const device float* mixes        [[buffer(0)]],
    const device float* scale        [[buffer(1)]],
    const device float* base         [[buffer(2)]],
    const device float* prev         [[buffer(3)]],
    const device float* prev_scale   [[buffer(4)]],
    const device float* prev_base    [[buffer(5)]],
    const device T* streams          [[buffer(6)]],
    const device T* weight           [[buffer(7)]],
    device float* post_mix           [[buffer(8)]],
    device float* comb_mix           [[buffer(9)]],
    device T* y                      [[buffer(10)]],
    const constant int& M            [[buffer(11)]],
    const constant int& H            [[buffer(12)]],
    const constant int& prev_stride  [[buffer(13)]],
    const constant float& hc_eps     [[buffer(14)]],
    const constant float& hc_post_alpha [[buffer(15)]],
    const constant int& sinkhorn_iters  [[buffer(16)]],
    const constant float& prev_eps   [[buffer(17)]],
    const constant float& norm_eps   [[buffer(18)]],
    uint gid        [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size    [[threads_per_threadgroup]]) {
  if (M > HC_MAX_MULT) return;
  constexpr int N_READS = 4;
  const int n = int(gid) / 2;
  const int tid = int(lid);

  threadgroup float pre[HC_MAX_MULT];
  threadgroup float comb[HC_MAX_MULT * HC_MAX_MULT];
  threadgroup float partials[32];

  if (gid % 2 == 1) {
    // The gates: one simdgroup, its lanes in step.
    if (simd_group != 0 || M != HC_PRE_M) return;
    constexpr int MM = HC_PRE_M;
    const int mix_hc = MM * 2 + MM * MM;
    const device float* row = mixes + size_t(n) * size_t(mix_hc);
    if (tid < MM) {
      const float logit = row[MM + tid] * scale[1] + base[MM + tid];
      post_mix[size_t(n) * size_t(MM) + size_t(tid)] =
          1.0f / (1.0f + precise::exp(-logit)) * hc_post_alpha;
    }
    if (tid < MM * MM) {
      comb[tid] = row[2 * MM + tid] * scale[2] + base[2 * MM + tid];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    hc_sinkhorn<MM, true>(comb, tid, hc_eps, sinkhorn_iters);
    if (tid < M * M) {
      comb_mix[size_t(n) * size_t(M) * size_t(M) + size_t(tid)] = comb[tid];
    }
    return;
  }

  const device float* prev_row = prev + size_t(n) * size_t(prev_stride);
  if (tid < M) {
    const float logit = prev_row[tid] * prev_scale[0] + prev_base[tid];
    pre[tid] = 1.0f / (1.0f + precise::exp(-logit)) + prev_eps;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* res_n = streams + size_t(n) * size_t(M) * size_t(H);
  const uint axis = uint(H);
  const uint span = tg_size * uint(N_READS);

  if (M == HC_PRE_M && axis == span * uint(HC_PRE_GROUPS)) {
    // A lane's `HC_PRE_GROUPS` runs of the pre-mixed row, mixed once from
    // the streams into registers and held for both passes.
    float g[HC_PRE_M];
#pragma unroll
    for (int i = 0; i < HC_PRE_M; ++i) g[i] = pre[i];
    T xs[HC_PRE_GROUPS][N_READS];
#pragma unroll
    for (int q = 0; q < HC_PRE_GROUPS; ++q) {
      const uint start = lid * uint(N_READS) + uint(q) * span;
      float r[N_READS][HC_PRE_M];
#pragma unroll
      for (int k = 0; k < N_READS; ++k) {
#pragma unroll
        for (int i = 0; i < HC_PRE_M; ++i) {
          r[k][i] = float(res_n[size_t(i) * size_t(axis) + size_t(start + uint(k))]);
        }
      }
#pragma unroll
      for (int k = 0; k < N_READS; ++k) {
        float mixed = 0.0f;
#pragma unroll
        for (int i = 0; i < HC_PRE_M; ++i) mixed += g[i] * r[k][i];
        xs[q][k] = T(mixed);
      }
    }
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < HC_PRE_GROUPS; ++q) {
      float lane = 0.0f;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        const float xi = float(xs[q][i]);
        lane += xi * xi;
      }
      acc += lane;
    }
    acc = simd_sum(acc);
    if (simd_group == 0) partials[simd_lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0) partials[simd_group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = simd_sum(partials[simd_lane]);
    const float inv = precise::rsqrt(acc / float(axis) + norm_eps);

    device T* out = y + size_t(n) * size_t(H);
#pragma unroll
    for (int q = 0; q < HC_PRE_GROUPS; ++q) {
      const uint start = lid * uint(N_READS) + uint(q) * span;
#pragma unroll
      for (int i = 0; i < N_READS; ++i) {
        const uint h = start + uint(i);
        const T wv = T(1.0f * float(weight[h]));
        out[h] = wv * static_cast<T>(xs[q][i] * inv);
      }
    }
    return;
  }

  float acc = 0.0f;
  for (uint start = lid * uint(N_READS); start < axis; start += span) {
    T xs[N_READS];
    hc_pre_mixed_run<T, N_READS>(res_n, pre, M, axis, start, xs);
    float lane = 0.0f;
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      if (start + uint(i) < axis) {
        const float xi = float(xs[i]);
        lane += xi * xi;
      }
    }
    acc += lane;
  }
  acc = simd_sum(acc);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  acc = simd_sum(partials[simd_lane]);
  const float inv = precise::rsqrt(acc / float(axis) + norm_eps);

  device T* out = y + size_t(n) * size_t(H);
  for (uint start = lid * uint(N_READS); start < axis; start += span) {
    T xs[N_READS];
    hc_pre_mixed_run<T, N_READS>(res_n, pre, M, axis, start, xs);
#pragma unroll
    for (int i = 0; i < N_READS; ++i) {
      const uint h = start + uint(i);
      if (h < axis) {
        const T wv = T(1.0f * float(weight[h]));
        out[h] = wv * static_cast<T>(xs[i] * inv);
      }
    }
  }
}

#define instantiate_hc_gates_shifted_norm(name, itype)                 \
  template [[host_name("hc_gates_shifted_norm_" #name)]]              \
  [[kernel]] void hc_gates_shifted_norm<itype>(                       \
      const device float*, const device float*, const device float*,  \
      const device float*, const device float*, const device float*,  \
      const device itype*, const device itype*, device float*,        \
      device float*, device itype*, const constant int&,              \
      const constant int&, const constant int&, const constant float&, \
      const constant float&, const constant int&, const constant float&, \
      const constant float&, uint, uint, uint, uint, uint);

instantiate_hc_gates_shifted_norm(bfloat16, bfloat)



template <typename T>
[[kernel]] void hc_mix(
    const device T* gates      [[buffer(0)]],
    const device T* normed     [[buffer(1)]],
    device T* y                [[buffer(2)]],
    const constant int& n_rows [[buffer(3)]],
    const constant int& M      [[buffer(4)]],
    const constant int& H      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int n = int(gid.y);
  if (h >= H || n >= n_rows) return;

  const size_t base = size_t(n) * size_t(M) * size_t(H) + size_t(h);
  const device T* gr = gates + base;
  const device T* nr = normed + base;
  float acc = 0.0f;
  for (int s = 0; s < M; ++s) {
    const float g = float(gr[size_t(s) * size_t(H)]);
    const float v = float(nr[size_t(s) * size_t(H)]);
    acc += v / (1.0f + precise::exp(-g));
  }
  y[size_t(n) * size_t(H) + size_t(h)] = T(acc / float(M));
}

#define instantiate_hc_mix(name, itype)                           \
  template [[host_name("hc_mix_" #name)]]                         \
  [[kernel]] void hc_mix<itype>(                                  \
      const device itype*, const device itype*, device itype*,    \
      const constant int&, const constant int&, const constant int&, \
      uint2);

instantiate_hc_mix(bfloat16, bfloat)

template <typename T>
[[kernel]] void hc_inject(
    const device T* o          [[buffer(0)]],
    const device T* gates      [[buffer(1)]],
    device T* hyper            [[buffer(2)]],
    const constant int& n_rows [[buffer(3)]],
    const constant int& M      [[buffer(4)]],
    const constant int& H      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (M > HC_MAX_MULT) return;
  const int h = int(gid.x);
  const int n = int(gid.y);
  if (h >= H || n >= n_rows) return;

  const device T* gr = gates + size_t(n) * size_t(M);
  const float ov = float(o[size_t(n) * size_t(H) + size_t(h)]);
  device T* hr = hyper + size_t(n) * size_t(M) * size_t(H) + size_t(h);
  for (int s = 0; s < M; ++s) {
    const float logit = float(gr[s]) / float(M);
    const float g = 2.0f / (1.0f + precise::exp(-logit));
    hr[size_t(s) * size_t(H)] = T(float(hr[size_t(s) * size_t(H)]) + g * ov);
  }
}

#define instantiate_hc_inject(name, itype)                        \
  template [[host_name("hc_inject_" #name)]]                      \
  [[kernel]] void hc_inject<itype>(                               \
      const device itype*, const device itype*, device itype*,    \
      const constant int&, const constant int&, const constant int&, \
      uint2);

instantiate_hc_inject(bfloat16, bfloat)

template <typename T, int BLOCK>
[[kernel]] void ple_gate(
    const device T* key        [[buffer(0)]],
    const device T* query      [[buffer(1)]],
    const device T* value      [[buffer(2)]],
    device T* y                [[buffer(3)]],
    const constant int& M      [[buffer(4)]],
    const constant int& H      [[buffer(5)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint tg_size    [[threads_per_threadgroup]]) {
  const int n = int(gid) / M;
  const int s = int(gid) - n * M;

  const size_t stream = (size_t(n) * size_t(M) + size_t(s)) * size_t(H);
  const device T* kr = key + stream;
  const device T* qr = query + stream;
  const device T* vr = value + size_t(n) * size_t(H);
  device T* yr = y + stream;

  float local = 0.0f;
  for (uint i = lid; i < uint(H); i += tg_size) {
    local += float(kr[i]) * float(qr[i]);
  }

  threadgroup float partials[32];
  threadgroup float shared_gate[1];
  local = simd_sum(local);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    const float dot = simd_sum(partials[simd_lane]) * precise::rsqrt(float(H));
    if (simd_lane == 0) {

      float damped = precise::sqrt(fmax(fabs(dot), 1e-6f));
      damped = dot > 0.0f ? damped : (dot < 0.0f ? -damped : 0.0f);
      shared_gate[0] = 1.0f / (1.0f + precise::exp(-damped));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gate = shared_gate[0];

  for (uint i = lid; i < uint(H); i += tg_size) {
    yr[i] = T(gate * float(vr[i]));
  }
}

#define instantiate_ple_gate(name, itype, block)                  \
  template [[host_name("ple_gate_" #name)]]                       \
  [[kernel]] void ple_gate<itype, block>(                         \
      const device itype*, const device itype*, const device itype*, \
      device itype*, const constant int&, const constant int&,    \
      uint, uint, uint, uint, uint);

instantiate_ple_gate(bfloat16, bfloat, 256)
