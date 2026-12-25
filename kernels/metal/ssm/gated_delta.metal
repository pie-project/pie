#include <metal_stdlib>
using namespace metal;

#include "../prim/state_map.h"
#include "../prim/kv_page.h"

#ifndef PIE_RS_SNAPSHOTS
#define PIE_RS_SNAPSHOTS 4
#endif

template <typename T, int WIDTH, int KMAX>
[[kernel]] void gated_delta(
    const device T* qkv         [[buffer(0)]],
    const device float* gates   [[buffer(1)]],
    device float* rstate        [[buffer(2)]],
    const device uint* slots    [[buffer(3)]],
    device float* y             [[buffer(4)]],
    const constant int& k_heads [[buffer(5)]],
    const constant int& v_heads [[buffer(6)]],
    const constant int& k_dim   [[buffer(7)]],
    const constant int& v_dim   [[buffer(8)]],
    const constant int& splits  [[buffer(9)]],
    const device ulong* map     [[buffer(10)]],
    uint3 gpos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {

  constexpr int PER = KMAX / 32;
  threadgroup float sq[KMAX];
  threadgroup float sk[KMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int hv = int(gpos.y);
  const int n = int(gpos.z) / splits;
  const int part = int(gpos.z) % splits;
  const int dk = k_dim;
  const int dv = v_dim;
  const int hk = hv / (v_heads / k_heads);

  const size_t keys = size_t(k_heads) * size_t(dk);
  const size_t row =
      size_t(n) * (2 * keys + size_t(v_heads) * size_t(dv));
  const size_t qbase = row + size_t(hk) * size_t(dk);
  const size_t kbase = qbase + keys;
  const size_t vbase = row + 2 * keys + size_t(hv) * size_t(dv);

  float2 sums = float2(0.0f, 0.0f);
  for (int i = tid; i < dk; i += WIDTH) {
    const float qv = float(qkv[qbase + size_t(i)]);
    const float kv = float(qkv[kbase + size_t(i)]);
    sq[i] = qv;
    sk[i] = kv;
    sums += float2(qv * qv, kv * kv);
  }
  fold[tid] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = WIDTH / 2; off > 0; off >>= 1) {
    if (tid < off) {
      fold[tid] += fold[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float scale = 1.0f / metal::sqrt(float(dk));
  const float qinv = metal::rsqrt(fold[0].x + 1e-6f) * scale;
  const float kinv = metal::rsqrt(fold[0].y + 1e-6f);
  for (int i = tid; i < dk; i += WIDTH) {
    sq[i] *= qinv;
    sk[i] *= kinv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t fused = size_t(n) * 2 * size_t(v_heads) + size_t(hv);
  const float decay = metal::exp(gates[fused]);
  const float beta = gates[fused + size_t(v_heads)];

  device float* state =
      pie_state_atom(rstate, map, slots + size_t(n) * pie_state_pieces(map), uint(hv),
                              ulong(dv) * ulong(dk));
  const size_t out = (size_t(n) * size_t(v_heads) + size_t(hv)) * size_t(dv);

  const int per_part = dv / splits;
  const int c0 = part * per_part;
  constexpr int simdgroups = WIDTH / 32;
  const int lane = int(simd_lane);
  for (int c = c0 + int(simd_gid); c < c0 + per_part; c += simdgroups) {
    device float* cell = state + size_t(c) * size_t(dk);
    float s[PER];
    float kv_mem = 0.0f;
    for (int j = 0; j < PER; ++j) {
      const int i = lane + 32 * j;
      if (i < dk) {
        s[j] = cell[i] * decay;
        kv_mem += s[j] * sk[i];
      } else {
        s[j] = 0.0f;
      }
    }
    kv_mem = simd_sum(kv_mem);
    const float delta = (float(qkv[vbase + size_t(c)]) - kv_mem) * beta;
    float acc = 0.0f;
    for (int j = 0; j < PER; ++j) {
      const int i = lane + 32 * j;
      if (i < dk) {
        const float v = s[j] + sk[i] * delta;
        cell[i] = v;
        acc += v * sq[i];
      }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      y[out + size_t(c)] = acc;
    }
  }
}

template <typename T, int WIDTH, int KMAX>
[[kernel]] void gated_delta_chunked(
    const device T* qkv         [[buffer(0)]],
    const device int* indptr    [[buffer(1)]],
    const device float* gates   [[buffer(2)]],
    device float* rstate        [[buffer(3)]],
    const device uint* slots    [[buffer(4)]],
    device float* y             [[buffer(5)]],
    const constant int& k_heads [[buffer(6)]],
    const constant int& v_heads [[buffer(7)]],
    const constant int& k_dim   [[buffer(8)]],
    const constant int& v_dim   [[buffer(9)]],
    const device int* snaps     [[buffer(10)]],
    const constant int& snap_lane0 [[buffer(11)]],
    const device ulong* map     [[buffer(12)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sq[KMAX];
  threadgroup float sk[KMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int hv = int(pos.y);
  const int r = int(pos.z);
  const int begin = indptr[r];
  const int end = indptr[r + 1];

  if (end <= begin) {
    return;
  }
  const int dk = k_dim;
  const int dv = v_dim;
  const int hk = hv / (v_heads / k_heads);

  const size_t keys = size_t(k_heads) * size_t(dk);
  const size_t pitch = 2 * keys + size_t(v_heads) * size_t(dv);
  const float scale = 1.0f / metal::sqrt(float(dk));
  const uint pieces = pie_state_pieces(map);
  const ulong head = ulong(dv) * ulong(dk);
  device float* state =
      pie_state_atom(rstate, map, slots + size_t(begin) * pieces, uint(hv), head);
  // The rows whose state lands in a slot of its own, ascending; 0 ends them.
  const device int* snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  int snapped = 0;
  int snap_at = snap != nullptr ? begin + snap[0] : -1;

  for (int t = begin; t < end; ++t) {
    const size_t row = size_t(t) * pitch;
    const size_t qbase = row + size_t(hk) * size_t(dk);
    const size_t kbase = qbase + keys;
    const size_t vbase = row + 2 * keys + size_t(hv) * size_t(dv);

    float2 sums = float2(0.0f, 0.0f);
    for (int i = tid; i < dk; i += WIDTH) {
      const float qv = float(qkv[qbase + size_t(i)]);
      const float kv = float(qkv[kbase + size_t(i)]);
      sq[i] = qv;
      sk[i] = kv;
      sums += float2(qv * qv, kv * kv);
    }
    fold[tid] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = WIDTH / 2; off > 0; off >>= 1) {
      if (tid < off) {
        fold[tid] += fold[tid + off];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float qinv = metal::rsqrt(fold[0].x + 1e-6f) * scale;
    const float kinv = metal::rsqrt(fold[0].y + 1e-6f);
    for (int i = tid; i < dk; i += WIDTH) {
      sq[i] *= qinv;
      sk[i] *= kinv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t fused = size_t(t) * 2 * size_t(v_heads) + size_t(hv);
    const float decay = metal::exp(gates[fused]);
    const float beta = gates[fused + size_t(v_heads)];
    const size_t out = (size_t(t) * size_t(v_heads) + size_t(hv)) * size_t(dv);

    for (int c = tid; c < dv; c += WIDTH) {
      device float* cell = state + size_t(c) * size_t(dk);
      float kv_mem = 0.0f;
      for (int i = 0; i < dk; ++i) {
        const float s = cell[i] * decay;
        cell[i] = s;
        kv_mem += s * sk[i];
      }
      const float delta = (float(qkv[vbase + size_t(c)]) - kv_mem) * beta;
      float acc = 0.0f;
      for (int i = 0; i < dk; ++i) {
        const float s = cell[i] + sk[i] * delta;
        cell[i] = s;
        acc += s * sq[i];
      }
      y[out + size_t(c)] = acc;
    }
    if (t + 1 == snap_at) {
      device float* landed =
          pie_state_atom(rstate, map, snap + PIE_RS_SNAPSHOTS + snapped * pieces, uint(hv),
                                  head);
      for (int c = tid; c < dv; c += WIDTH) {
        for (int i = 0; i < dk; ++i) {
          landed[size_t(c) * size_t(dk) + size_t(i)] = state[size_t(c) * size_t(dk) + size_t(i)];
        }
      }
      ++snapped;
      snap_at = snapped < PIE_RS_SNAPSHOTS && snap[snapped] > 0 ? begin + snap[snapped] : -1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define instantiate_gated_delta(name, itype, width, kmax)                \
  template [[host_name("gated_delta_" #name)]]                           \
  [[kernel]] void gated_delta<itype, width, kmax>(                       \
      const device itype*, const device float*, device float*,           \
      const device uint*, device float*,                                 \
      const constant int&, const constant int&, const constant int&,     \
      const constant int&, const constant int&, const device ulong*,     \
      uint3, uint3, uint, uint);

#define instantiate_gated_delta_chunked(name, itype, width, kmax)        \
  template [[host_name("gated_delta_chunked_" #name)]]                   \
  [[kernel]] void gated_delta_chunked<itype, width, kmax>(               \
      const device itype*, const device int*, const device float*,       \
      device float*, const device uint*, device float*,                  \
      const constant int&, const constant int&, const constant int&,     \
      const constant int&, const device int*, const constant int&,       \
      const device ulong*, uint3, uint3);

instantiate_gated_delta(bfloat16, bfloat, 128, 256)

instantiate_gated_delta_chunked(bfloat16, bfloat, 128, 256)

// `v` summed over the threadgroup's WIDTH threads, every thread answered;
// `fold` free again on return.
template <int WIDTH>
inline float gdn_product_sum(threadgroup float* fold, float v, int tid) {
  fold[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = WIDTH / 2; off > 0; off >>= 1) {
    if (tid < off) {
      fold[tid] += fold[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float sum = fold[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

// The gated delta product: each row decays a head's state once, then folds
// its `householder` updates in order (`k` and `v` hold that many heads' worth
// a head, `beta` that many a head, each head's run together), and reads the
// state after the last by its `q`. A head's value columns do not read one
// another, so each four are a simdgroup's own, held in its registers over the
// lane's rows and stored after the last. The lane's rows are `indptr`'s, or
// with `rowwise` its own row alone (a decode step).
template <typename T, int KMAX>
[[kernel]] void gdn_product(
    const device T* qkv             [[buffer(0)]],
    const device int* indptr        [[buffer(1)]],
    const device float* gates       [[buffer(2)]],
    device float* rstate            [[buffer(3)]],
    const device uint* slots        [[buffer(4)]],
    device float* y                 [[buffer(5)]],
    const constant int& k_heads     [[buffer(6)]],
    const constant int& v_heads     [[buffer(7)]],
    const constant int& k_dim       [[buffer(8)]],
    const constant int& v_dim       [[buffer(9)]],
    const constant int& householder [[buffer(10)]],
    const constant int& rowwise     [[buffer(11)]],
    const device ulong* map         [[buffer(12)]],
    const device int* snaps         [[buffer(13)]],
    const constant int& snap_lane0  [[buffer(14)]],
    uint3 gpos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PER = KMAX / 32;
  const int dk = k_dim;
  const int dv = v_dim;
  const int n = householder;
  const int c0 = 4 * int(gpos.x);
  const int cols = metal::min(4, dv - c0);
  const int hv = int(gpos.y);
  const int r = int(gpos.z);
  const int begin = rowwise != 0 ? r : indptr[r];
  const int end = rowwise != 0 ? r + 1 : indptr[r + 1];
  if (end <= begin) {
    return;
  }
  const int hk = hv / (v_heads / k_heads);

  const size_t keys = size_t(k_heads) * size_t(dk);
  const size_t values_at = keys * size_t(1 + n);
  const size_t pitch = values_at + size_t(v_heads) * size_t(n) * size_t(dv);
  const size_t gate_pitch = size_t(v_heads) * size_t(1 + n);
  const float scale = 1.0f / metal::sqrt(float(dk));
  const uint pieces = pie_state_pieces(map);
  const ulong head = ulong(dv) * ulong(dk);
  const size_t at = size_t(c0) * size_t(dk) + size_t(lane);
  device float* state =
      pie_state_atom(rstate, map, slots + size_t(begin) * pieces, uint(hv), head) + at;
  // The rows whose state lands in a slot of its own, ascending; 0 ends them.
  const device int* snap =
      snap_lane0 >= 0 && rowwise == 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  int snapped = 0;
  int snap_at = snap != nullptr ? begin + snap[0] : -1;

  // This thread's keys (`lane + 32 p`) of the simdgroup's columns.
  float4 s[PER];
  for (int p = 0; p < PER; ++p) {
    s[p] = float4(0.0f);
    for (int c = 0; c < cols && int(lane) + 32 * p < dk; ++c) {
      s[p][c] = state[size_t(c) * size_t(dk) + size_t(32 * p)];
    }
  }

  for (int t = begin; t < end; ++t) {
    const device T* row = qkv + size_t(t) * pitch;
    const device float* g = gates + size_t(t) * gate_pitch;
    const float decay = metal::exp(g[hv]);
    for (int p = 0; p < PER; ++p) {
      s[p] *= decay;
    }

    float k[PER];
    for (int j = 0; j < n; ++j) {
      const device T* key = row + keys + (size_t(hk) * size_t(n) + size_t(j)) * size_t(dk) + lane;
      float4 held = float4(0.0f);
      float sums = 0.0f;
      for (int p = 0; p < PER; ++p) {
        k[p] = int(lane) + 32 * p < dk ? float(key[32 * p]) : 0.0f;
        held += s[p] * k[p];
        sums += k[p] * k[p];
      }
      const float inv = metal::rsqrt(simd_sum(sums) + 1e-6f);
      const device T* value =
          row + values_at + (size_t(hv) * size_t(n) + size_t(j)) * size_t(dv) + c0;
      float4 v = float4(0.0f);
      for (int c = 0; c < cols; ++c) {
        v[c] = float(value[c]);
      }
      const float beta = g[size_t(v_heads) + size_t(hv) * size_t(n) + size_t(j)];
      const float4 delta = (v - simd_sum(held) * inv) * (beta * inv);
      for (int p = 0; p < PER; ++p) {
        s[p] += k[p] * delta;
      }
    }

    const device T* query = row + size_t(hk) * size_t(dk) + lane;
    float4 read = float4(0.0f);
    float sums = 0.0f;
    for (int p = 0; p < PER; ++p) {
      const float q = int(lane) + 32 * p < dk ? float(query[32 * p]) : 0.0f;
      read += s[p] * q;
      sums += q * q;
    }
    read = simd_sum(read) * (metal::rsqrt(simd_sum(sums) + 1e-6f) * scale);
    if (int(lane) < cols) {
      y[(size_t(t) * size_t(v_heads) + size_t(hv)) * size_t(dv) + size_t(c0) + size_t(lane)] =
          read[lane];
    }

    if (t + 1 == snap_at) {
      device float* landed = pie_state_atom(rstate, map,
                                            snap + PIE_RS_SNAPSHOTS + snapped * int(pieces),
                                            uint(hv), head) + at;
      for (int p = 0; p < PER && int(lane) + 32 * p < dk; ++p) {
        for (int c = 0; c < cols; ++c) {
          landed[size_t(c) * size_t(dk) + size_t(32 * p)] = s[p][c];
        }
      }
      ++snapped;
      snap_at = snapped < PIE_RS_SNAPSHOTS && snap[snapped] > 0 ? begin + snap[snapped] : -1;
    }
  }
  for (int p = 0; p < PER && int(lane) + 32 * p < dk; ++p) {
    for (int c = 0; c < cols; ++c) {
      state[size_t(c) * size_t(dk) + size_t(32 * p)] = s[p][c];
    }
  }
}

#define instantiate_gdn_product(name, itype, kmax)                       \
  template [[host_name("gdn_product_" #name "_d_" #kmax)]]               \
  [[kernel]] void gdn_product<itype, kmax>(                              \
      const device itype*, const device int*, const device float*,       \
      device float*, const device uint*, device float*,                  \
      const constant int&, const constant int&, const constant int&,     \
      const constant int&, const constant int&, const constant int&,     \
      const device ulong*, const device int*, const constant int&,       \
      uint3, uint);

instantiate_gdn_product(bfloat16, bfloat, 128)
instantiate_gdn_product(bfloat16, bfloat, 256)

// The gated delta product over a buffering fire's extended rows: each lane's
// carried rows (re-stepped from their convolved `q k v` and their gates,
// buffered beside their conv input) then its own, from its committed state
// copied to `work`; the state stored once, as it stands after the lane's
// first `commit` rows (none where that is 0), and as of each snapshot row in
// that row's slot. Each own row (past the carried ones) lands its raw keys
// (`householder` a key head) in `keys` and its corrected values
// (`u_j = beta_j (v_j - S^T k_j)`, `householder` a value head) in `u`, at its
// own row `indptr[r] + e`, for the fire to scatter into its buffer: a beam
// group's fold reads them there. A threadgroup a (value head, lane), a thread
// a value column.
template <typename T, int WIDTH, int KMAX>
[[kernel]] void gdn_product_committed(
    const device T* qkv             [[buffer(0)]],
    const device int* indptr        [[buffer(1)]],
    const device int* replay        [[buffer(2)]],
    const device int* commit        [[buffer(3)]],
    const device int* slots         [[buffer(4)]],
    const constant int& lane0       [[buffer(5)]],
    const device float* gates       [[buffer(6)]],
    device float* rstate            [[buffer(7)]],
    device float* work              [[buffer(8)]],
    device float* y                 [[buffer(9)]],
    device T* keys_out              [[buffer(10)]],
    device float* u_out             [[buffer(11)]],
    const constant int& k_heads     [[buffer(12)]],
    const constant int& v_heads     [[buffer(13)]],
    const constant int& k_dim       [[buffer(14)]],
    const constant int& v_dim       [[buffer(15)]],
    const constant int& householder [[buffer(16)]],
    const device int* snaps         [[buffer(17)]],
    const constant int& snap_lane0  [[buffer(18)]],
    const device ulong* map         [[buffer(19)]],
    uint3 gpos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sq[KMAX];
  threadgroup float sk[KMAX];
  threadgroup float fold[WIDTH];

  const int tid = int(lpos.x);
  const int hv = int(gpos.y);
  const int r = int(gpos.z);
  int begin = indptr[r];
  for (int j = 0; j < r; ++j) {
    begin += replay[lane0 + j];
  }
  const int carried = replay[lane0 + r];
  const int span = (indptr[r + 1] - indptr[r]) + carried;
  if (span <= 0) {
    return;
  }
  const uint pieces = pie_state_pieces(map);
  const device int* ids = slots + size_t(lane0 + r) * pieces;
  if (ids[0] < 0) {
    return;
  }
  int keep = commit[lane0 + r];
  if (keep > span) {
    keep = span;
  }
  const int dk = k_dim;
  const int dv = v_dim;
  const int n = householder;
  const int group = v_heads / k_heads;
  const int hk = hv / group;

  const size_t keys = size_t(k_heads) * size_t(dk);
  const size_t values_at = keys * size_t(1 + n);
  const size_t pitch = values_at + size_t(v_heads) * size_t(n) * size_t(dv);
  const size_t gate_pitch = size_t(v_heads) * size_t(1 + n);
  const size_t key_pitch = keys * size_t(n);
  const size_t u_pitch = size_t(v_heads) * size_t(n) * size_t(dv);
  const float scale = 1.0f / metal::sqrt(float(dk));
  const size_t head = size_t(dv) * size_t(dk);
  device float* bank = pie_state_atom(rstate, map, ids, uint(hv), ulong(head));
  device float* state = work + (size_t(r) * size_t(v_heads) + size_t(hv)) * head;
  // A lane that snapshots folds its own rows, none replayed.
  const device int* snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  for (int c = tid; c < dv; c += WIDTH) {
    for (int i = 0; i < dk; ++i) {
      state[size_t(c) * size_t(dk) + size_t(i)] = bank[size_t(c) * size_t(dk) + size_t(i)];
    }
  }

  for (int t = 0; t < span; ++t) {
    const int at = begin + t;
    const size_t row = size_t(at) * pitch;
    const device float* g = gates + size_t(at) * gate_pitch;
    // The own row's place in the fire's rows, where it lands its planes.
    const int own = t >= carried ? indptr[r] + (t - carried) : -1;

    const size_t qbase = row + size_t(hk) * size_t(dk);
    float sums = 0.0f;
    for (int i = tid; i < dk; i += WIDTH) {
      const float qv = float(qkv[qbase + size_t(i)]);
      sq[i] = qv;
      sums += qv * qv;
    }
    const float qinv = metal::rsqrt(gdn_product_sum<WIDTH>(fold, sums, tid) + 1e-6f) * scale;
    for (int i = tid; i < dk; i += WIDTH) {
      sq[i] *= qinv;
    }

    const float decay = metal::exp(g[hv]);
    for (int c = tid; c < dv; c += WIDTH) {
      device float* cell = state + size_t(c) * size_t(dk);
      for (int i = 0; i < dk; ++i) {
        cell[i] *= decay;
      }
    }

    for (int j = 0; j < n; ++j) {
      const size_t kbase = row + keys + (size_t(hk) * size_t(n) + size_t(j)) * size_t(dk);
      sums = 0.0f;
      for (int i = tid; i < dk; i += WIDTH) {
        const T raw = qkv[kbase + size_t(i)];
        const float kv = float(raw);
        sk[i] = kv;
        sums += kv * kv;
        if (own >= 0 && hv % group == 0) {
          keys_out[size_t(own) * key_pitch + (size_t(hk) * size_t(n) + size_t(j)) * size_t(dk) +
                   size_t(i)] = raw;
        }
      }
      const float kinv = metal::rsqrt(gdn_product_sum<WIDTH>(fold, sums, tid) + 1e-6f);
      for (int i = tid; i < dk; i += WIDTH) {
        sk[i] *= kinv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float beta = g[size_t(v_heads) + size_t(hv) * size_t(n) + size_t(j)];
      const size_t vbase = row + values_at + (size_t(hv) * size_t(n) + size_t(j)) * size_t(dv);
      for (int c = tid; c < dv; c += WIDTH) {
        device float* cell = state + size_t(c) * size_t(dk);
        float kv_mem = 0.0f;
        for (int i = 0; i < dk; ++i) {
          kv_mem += cell[i] * sk[i];
        }
        const float delta = (float(qkv[vbase + size_t(c)]) - kv_mem) * beta;
        for (int i = 0; i < dk; ++i) {
          cell[i] += sk[i] * delta;
        }
        if (own >= 0) {
          u_out[size_t(own) * u_pitch + (size_t(hv) * size_t(n) + size_t(j)) * size_t(dv) +
                size_t(c)] = delta;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t out = (size_t(at) * size_t(v_heads) + size_t(hv)) * size_t(dv);
    for (int c = tid; c < dv; c += WIDTH) {
      const device float* cell = state + size_t(c) * size_t(dk);
      float acc = 0.0f;
      for (int i = 0; i < dk; ++i) {
        acc += cell[i] * sq[i];
      }
      y[out + size_t(c)] = acc;
    }
    for (int e = 0; snap != nullptr && e < PIE_RS_SNAPSHOTS && snap[e] > 0; ++e) {
      if (t + 1 != snap[e]) {
        continue;
      }
      device float* landed =
          pie_state_atom(rstate, map, snap + PIE_RS_SNAPSHOTS + e * int(pieces), uint(hv),
                         ulong(head));
      for (int c = tid; c < dv; c += WIDTH) {
        for (int i = 0; i < dk; ++i) {
          landed[size_t(c) * size_t(dk) + size_t(i)] = state[size_t(c) * size_t(dk) + size_t(i)];
        }
      }
    }
    if (t + 1 == keep) {
      for (int c = tid; c < dv; c += WIDTH) {
        for (int i = 0; i < dk; ++i) {
          bank[size_t(c) * size_t(dk) + size_t(i)] = state[size_t(c) * size_t(dk) + size_t(i)];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define instantiate_gdn_product_committed(name, itype, width, kmax)      \
  template [[host_name("gdn_product_committed_" #name)]]                 \
  [[kernel]] void gdn_product_committed<itype, width, kmax>(             \
      const device itype*, const device int*, const device int*,         \
      const device int*, const device int*, const constant int&,         \
      const device float*, device float*, device float*, device float*,  \
      device itype*, device float*,                                      \
      const constant int&, const constant int&, const constant int&,     \
      const constant int&, const constant int&, const device int*,       \
      const constant int&, const device ulong*, uint3, uint3);

instantiate_gdn_product_committed(bfloat16, bfloat, 128, 256)

// Buffered row `e` of a lane's plane through its page table row `pages`
// (the in-page token of its first extended row, then its pages' slots):
// `e` negative names a row ahead of the extended ones, a beam group's fold
// row.
inline device uchar* gdp_buffered_row(
    device uchar* slab, const device int* pages, int e, uint page_tokens, uint page_bytes,
    uint row_bytes) {
  const uint at = uint(pages[0] + e);
  return pie_page(slab, uint(pages[1 + at / page_tokens]), page_bytes, 1) +
         size_t(at % page_tokens) * row_bytes;
}

// A beam group's gated-delta-product fold: before the layer's step, each
// group's state takes the `n` rows every live beam shares, from its first
// lane's buffered gates, keys and `u`: `S <- g S`, then `S += k_j u_j^T`
// for each update, each key normed as the scan norms it, no value
// recomputed. That lane's page table row starts `n` rows past them, so row
// `t` is its extended row `t - n`. `folds` holds `[lane, n]` a group: the
// folding groups lead it and the first entry of no rows ends it. A
// threadgroup a value head, a thread a value column.
template <typename T, int WIDTH, int KMAX>
[[kernel]] void gdn_product_group_fold(
    const device int* folds          [[buffer(0)]],
    const constant int& lane0        [[buffer(1)]],
    const constant int& lanes        [[buffer(2)]],
    const device int* slots          [[buffer(3)]],
    device float* rstate             [[buffer(4)]],
    const constant int& k_heads      [[buffer(5)]],
    const constant int& v_heads      [[buffer(6)]],
    const constant int& k_dim        [[buffer(7)]],
    const constant int& v_dim        [[buffer(8)]],
    const constant int& householder  [[buffer(9)]],
    device uchar* gate_slab          [[buffer(10)]],
    const device int* page_table     [[buffer(11)]],
    const constant uint& page_tokens [[buffer(12)]],
    const constant uint& page_bytes  [[buffer(13)]],
    const constant uint& gate_row_bytes [[buffer(14)]],
    device uchar* key_slab           [[buffer(15)]],
    const constant uint& key_row_bytes [[buffer(16)]],
    device uchar* u_slab             [[buffer(17)]],
    const constant uint& u_row_bytes [[buffer(18)]],
    const device ulong* map          [[buffer(19)]],
    const constant uint& page_ints   [[buffer(20)]],
    uint3 gpos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sk[KMAX];
  threadgroup float fold[WIDTH];

  const int tid = int(lpos.x);
  const int hv = int(gpos.y);
  const int dk = k_dim;
  const int dv = v_dim;
  const int hn = householder;
  const int hk = hv / (v_heads / k_heads);
  const size_t head = size_t(dv) * size_t(dk);
  for (int f = 0; folds[2 * f + 1] > 0; ++f) {
    const int at_lane = folds[2 * f];
    const int rows = folds[2 * f + 1];
    if (at_lane < lane0 || at_lane >= lane0 + lanes) {
      continue;
    }
    const device int* ids = slots + size_t(at_lane) * pie_state_pieces(map);
    if (ids[0] < 0) {
      continue;
    }
    const device int* pages = page_table + size_t(at_lane) * page_ints;
    device float* bank = pie_state_atom(rstate, map, ids, uint(hv), ulong(head));
    for (int t = 0; t < rows; ++t) {
      const int e = t - rows;
      const device float* grow = reinterpret_cast<const device float*>(
          gdp_buffered_row(gate_slab, pages, e, page_tokens, page_bytes, gate_row_bytes));
      const device T* krow = reinterpret_cast<const device T*>(
          gdp_buffered_row(key_slab, pages, e, page_tokens, page_bytes, key_row_bytes));
      const device float* urow = reinterpret_cast<const device float*>(
          gdp_buffered_row(u_slab, pages, e, page_tokens, page_bytes, u_row_bytes));
      const float decay = metal::exp(grow[hv]);
      for (int c = tid; c < dv; c += WIDTH) {
        device float* cell = bank + size_t(c) * size_t(dk);
        for (int i = 0; i < dk; ++i) {
          cell[i] *= decay;
        }
      }
      for (int j = 0; j < hn; ++j) {
        const size_t kbase = (size_t(hk) * size_t(hn) + size_t(j)) * size_t(dk);
        float sums = 0.0f;
        for (int i = tid; i < dk; i += WIDTH) {
          const float kv = float(krow[kbase + size_t(i)]);
          sk[i] = kv;
          sums += kv * kv;
        }
        const float kinv = metal::rsqrt(gdn_product_sum<WIDTH>(fold, sums, tid) + 1e-6f);
        for (int i = tid; i < dk; i += WIDTH) {
          sk[i] *= kinv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t ubase = (size_t(hv) * size_t(hn) + size_t(j)) * size_t(dv);
        for (int c = tid; c < dv; c += WIDTH) {
          device float* cell = bank + size_t(c) * size_t(dk);
          const float u = urow[ubase + size_t(c)];
          for (int i = 0; i < dk; ++i) {
            cell[i] += sk[i] * u;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template [[host_name("gdn_product_group_fold_bfloat16")]]
[[kernel]] void gdn_product_group_fold<bfloat, 128, 256>(
    const device int*, const constant int&, const constant int&, const device int*,
    device float*, const constant int&, const constant int&, const constant int&,
    const constant int&, const constant int&, device uchar*, const device int*,
    const constant uint&, const constant uint&, const constant uint&, device uchar*,
    const constant uint&, device uchar*, const constant uint&, const device ulong*,
    const constant uint&, uint3, uint3);

template <typename T, int WIDTH, int KMAX>
[[kernel]] void gated_delta_committed(
    const device T* qkv         [[buffer(0)]],
    const device int* indptr    [[buffer(1)]],
    const device int* replay    [[buffer(2)]],
    const device int* commit    [[buffer(3)]],
    const device int* slots     [[buffer(4)]],
    const constant int& lane0   [[buffer(5)]],
    const device float* gates   [[buffer(6)]],
    device float* rstate        [[buffer(7)]],
    device float* work          [[buffer(8)]],
    device float* y             [[buffer(9)]],
    const constant int& k_heads [[buffer(10)]],
    const constant int& v_heads [[buffer(11)]],
    const constant int& k_dim   [[buffer(12)]],
    const constant int& v_dim   [[buffer(13)]],
    const constant int& splits  [[buffer(14)]],
    const device int* snaps     [[buffer(15)]],
    const constant int& snap_lane0 [[buffer(16)]],
    const device ulong* map     [[buffer(17)]],
    uint3 gpos [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {

  constexpr int PER = KMAX / 32;
  constexpr int SPAN = 4;
  constexpr int simdgroups = WIDTH / 32;
  threadgroup float sq[SPAN][KMAX];
  threadgroup float sk[SPAN][KMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int hv = int(gpos.y);
  const int r = int(gpos.z) / splits;
  const int part = int(gpos.z) % splits;
  int begin = indptr[r];
  for (int j = 0; j < r; ++j) {
    begin += replay[lane0 + j];
  }
  const int span = (indptr[r + 1] - indptr[r]) + replay[lane0 + r];
  if (span <= 0) {
    return;
  }
  const uint pieces = pie_state_pieces(map);
  const device int* ids = slots + size_t(lane0 + r) * pieces;
  if (ids[0] < 0) {
    return;
  }
  int keep = commit[lane0 + r];
  if (keep > span) {
    keep = span;
  }

  const int dk = k_dim;
  const int dv = v_dim;
  const int hk = hv / (v_heads / k_heads);

  const size_t keys = size_t(k_heads) * size_t(dk);
  const size_t pitch = 2 * keys + size_t(v_heads) * size_t(dv);
  const float scale = 1.0f / metal::sqrt(float(dk));
  const size_t head = size_t(dv) * size_t(dk);
  device float* bank = pie_state_atom(rstate, map, ids, uint(hv), ulong(head));
  device float* carry =
      work + (size_t(r) * size_t(v_heads) + size_t(hv)) * head;
  // A lane that snapshots folds its own rows, none replayed.
  const device int* snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;

  const int per_part = dv / splits;
  const int c0 = part * per_part;
  const int lane = int(simd_lane);

  for (int t0 = 0; t0 < span; t0 += SPAN) {
    const int rows = min(SPAN, span - t0);

    for (int t = 0; t < rows; ++t) {
      const size_t row = size_t(begin + t0 + t) * pitch;
      const size_t qbase = row + size_t(hk) * size_t(dk);
      const size_t kbase = qbase + keys;
      float2 sums = float2(0.0f, 0.0f);
      for (int i = tid; i < dk; i += WIDTH) {
        const float qv = float(qkv[qbase + size_t(i)]);
        const float kv = float(qkv[kbase + size_t(i)]);
        sq[t][i] = qv;
        sk[t][i] = kv;
        sums += float2(qv * qv, kv * kv);
      }
      fold[tid] = sums;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int off = WIDTH / 2; off > 0; off >>= 1) {
        if (tid < off) {
          fold[tid] += fold[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const float qinv = metal::rsqrt(fold[0].x + 1e-6f) * scale;
      const float kinv = metal::rsqrt(fold[0].y + 1e-6f);
      for (int i = tid; i < dk; i += WIDTH) {
        sq[t][i] *= qinv;
        sk[t][i] *= kinv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int c = c0 + int(simd_gid); c < c0 + per_part; c += simdgroups) {
      const device float* from = (t0 == 0 ? bank : carry) + size_t(c) * size_t(dk);
      float s[PER];
      for (int j = 0; j < PER; ++j) {
        const int i = lane + 32 * j;
        s[j] = (i < dk) ? from[i] : 0.0f;
      }
      for (int t = 0; t < rows; ++t) {
        const int at = begin + t0 + t;
        const size_t fused = size_t(at) * 2 * size_t(v_heads) + size_t(hv);
        const float decay = metal::exp(gates[fused]);
        const float beta = gates[fused + size_t(v_heads)];
        const size_t vbase = size_t(at) * pitch + 2 * keys + size_t(hv) * size_t(dv);
        float kv_mem = 0.0f;
        for (int j = 0; j < PER; ++j) {
          const int i = lane + 32 * j;
          if (i < dk) {
            s[j] *= decay;
            kv_mem += s[j] * sk[t][i];
          }
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (float(qkv[vbase + size_t(c)]) - kv_mem) * beta;
        float acc = 0.0f;
        for (int j = 0; j < PER; ++j) {
          const int i = lane + 32 * j;
          if (i < dk) {
            s[j] += sk[t][i] * delta;
            acc += s[j] * sq[t][i];
          }
        }
        acc = simd_sum(acc);
        if (lane == 0) {
          y[(size_t(at) * size_t(v_heads) + size_t(hv)) * size_t(dv) + size_t(c)] = acc;
        }
        for (int n = 0; snap != nullptr && n < PIE_RS_SNAPSHOTS && snap[n] > 0; ++n) {
          if (t0 + t + 1 != snap[n]) {
            continue;
          }
          device float* landed =
              pie_state_atom(rstate, map, snap + PIE_RS_SNAPSHOTS + n * int(pieces), uint(hv),
                                      ulong(head)) +
              size_t(c) * size_t(dk);
          for (int j = 0; j < PER; ++j) {
            const int i = lane + 32 * j;
            if (i < dk) {
              landed[i] = s[j];
            }
          }
        }
        if (t0 + t + 1 == keep) {
          device float* durable = bank + size_t(c) * size_t(dk);
          for (int j = 0; j < PER; ++j) {
            const int i = lane + 32 * j;
            if (i < dk) {
              durable[i] = s[j];
            }
          }
        }
      }
      if (t0 + rows < span) {
        device float* to = carry + size_t(c) * size_t(dk);
        for (int j = 0; j < PER; ++j) {
          const int i = lane + 32 * j;
          if (i < dk) {
            to[i] = s[j];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define instantiate_gated_delta_committed(name, itype, width, kmax)     \
  template [[host_name("gated_delta_committed_" #name)]]               \
  [[kernel]] void gated_delta_committed<itype, width, kmax>(           \
      const device itype*, const device int*, const device int*,       \
      const device int*, const device int*, const constant int&,       \
      const device float*, device float*, device float*, device float*,\
      const constant int&, const constant int&, const constant int&,   \
      const constant int&, const constant int&, const device int*,     \
      const constant int&, const device ulong*, uint3, uint3, uint, uint);

instantiate_gated_delta_committed(bfloat16, bfloat, 128, 256)
