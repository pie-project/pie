#include <metal_stdlib>
using namespace metal;

// DSpark's Markov head over a drafted block's readouts (`sampling.markov_walk`,
// DeepSeek-V4.1): the readout at depth `i` of its block adds the bias
// `head . embed[t]` of the token `t` the readout at depth `i - 1` picked (at
// depth 0, its own token) and picks its biased row's argmax. A depth a pass:
// `markov_bias` lands the depth's biased rows over the vocabulary, many groups
// a row, then `markov_pick` takes each row's argmax, which the next depth reads
// from `picks`.

constant constexpr uint kRank = 256;
constant constexpr uint kRowsPerSimd = 8;
constant constexpr uint kSimds = 8;

// A readout's depth: its position past its block's first (`ends - steps + 1`),
// -1 outside its block, and 0 where the readout before it is not its block's
// previous row (it reads its own token, as a block's first does).
inline int raw_depth(const device int* positions, const device int* ends, uint r, int steps) {
  const int d = positions[r] - (ends[r] - steps + 1);
  return d >= 0 && d < steps ? d : -1;
}

inline int depth_of(const device int* positions, const device int* ends, uint r, int steps) {
  const int d = raw_depth(positions, ends, r, steps);
  if (d > 0 && (r == 0 || raw_depth(positions, ends, r - 1, steps) != d - 1 || ends[r - 1] != ends[r])) {
    return 0;
  }
  return d;
}

template <typename T>
[[kernel]] void markov_bias(
    const device T* logits         [[buffer(0)]],
    const device int* tokens       [[buffer(1)]],
    const device int* positions    [[buffer(2)]],
    const device int* ends         [[buffer(3)]],
    const device bfloat* embed     [[buffer(4)]],
    const device bfloat* head      [[buffer(5)]],
    device T* biased               [[buffer(6)]],
    const device int* picks        [[buffer(7)]],
    const constant uint& vocab     [[buffer(8)]],
    const constant int& steps      [[buffer(9)]],
    const constant int& step       [[buffer(10)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint simd_lid                  [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg.y;
  const int d = depth_of(positions, ends, r, steps);
  const uint v0 = (tg.x * kSimds + simd_gid) * kRowsPerSimd;
  const device T* src = logits + size_t(r) * vocab;
  device T* dst = biased + size_t(r) * vocab;
  if (d < 0) {
    // Outside any block: its row as it was, once.
    if (step == 0 && simd_lid < kRowsPerSimd && v0 + simd_lid < vocab) dst[v0 + simd_lid] = src[v0 + simd_lid];
    return;
  }
  if (d != step) return;
  const int t = d == 0 ? tokens[r] : picks[r - 1];
  float e[kRank / 32];
  const bool live = t >= 0 && uint(t) < vocab;
  for (uint k = 0; k < kRank / 32; k++) {
    e[k] = live ? float(embed[size_t(t) * kRank + simd_lid * (kRank / 32) + k]) : 0.0f;
  }
  for (uint i = 0; i < kRowsPerSimd; i++) {
    const uint v = v0 + i;
    if (v >= vocab) break;
    const device bfloat* h = head + size_t(v) * kRank + simd_lid * (kRank / 32);
    float acc = 0.0f;
    for (uint k = 0; k < kRank / 32; k++) acc += float(h[k]) * e[k];
    acc = simd_sum(acc);
    if (simd_lid == 0) dst[v] = static_cast<T>(float(src[v]) + acc);
  }
}

template <typename T>
[[kernel]] void markov_pick(
    const device T* biased         [[buffer(0)]],
    const device int* positions    [[buffer(1)]],
    const device int* ends         [[buffer(2)]],
    device int* picks              [[buffer(3)]],
    const constant uint& vocab     [[buffer(4)]],
    const constant int& steps      [[buffer(5)]],
    const constant int& step       [[buffer(6)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint2 tl                       [[thread_position_in_threadgroup]],
    uint2 tn                       [[threads_per_threadgroup]],
    uint simd_lid                  [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]]) {
  const uint r = tg.y;
  const uint lid = tl.x;
  const uint threads = tn.x;
  const int d = depth_of(positions, ends, r, steps);
  if (d < 0) {
    if (step == 0 && lid == 0) picks[r] = -1;
    return;
  }
  if (d != step) return;
  const device T* row = biased + size_t(r) * vocab;
  float best = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint c = lid; c < vocab; c += threads) {
    const float v = float(row[c]);
    if (!isnan(v) && (v > best || (v == best && c < best_i))) {
      best = v;
      best_i = c;
    }
  }
  threadgroup float part_v[32];
  threadgroup uint part_i[32];
  const float m = simd_max(best);
  const uint w = simd_min(best == m ? best_i : 0xFFFFFFFFu);
  if (simd_lid == 0) {
    part_v[simd_gid] = m;
    part_i[simd_gid] = w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float top = -INFINITY;
    uint top_i = 0xFFFFFFFFu;
    for (uint sg = 0; sg < (threads + 31u) / 32u; ++sg) {
      if (part_i[sg] != 0xFFFFFFFFu && (part_v[sg] > top || (part_v[sg] == top && part_i[sg] < top_i))) {
        top = part_v[sg];
        top_i = part_i[sg];
      }
    }
    picks[r] = top_i == 0xFFFFFFFFu ? -1 : int(top_i);
  }
}

#define instantiate_markov(name, itype)                                               \
  template [[host_name("markov_bias_" #name)]] [[kernel]] void markov_bias<itype>(    \
      const device itype*, const device int*, const device int*, const device int*,   \
      const device bfloat*, const device bfloat*, device itype*, const device int*,   \
      const constant uint&, const constant int&, const constant int&, uint2, uint,    \
      uint);                                                                          \
  template [[host_name("markov_pick_" #name)]] [[kernel]] void markov_pick<itype>(    \
      const device itype*, const device int*, const device int*, device int*,         \
      const constant uint&, const constant int&, const constant int&, uint2, uint2,   \
      uint2, uint, uint);

instantiate_markov(bfloat16, bfloat)
instantiate_markov(float32, float)
