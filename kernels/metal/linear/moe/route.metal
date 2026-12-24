#include <metal_stdlib>

using namespace metal;

constant constexpr uint kRouterMaxTopK = 32;
constant constexpr uint kRouterMaxSimdgroups = 32;
constant constexpr uint kRouterMaxExperts = 32 * kRouterMaxSimdgroups;
constant constexpr uint kRouterMaxGroups = 64;

template <typename T, typename W, bool SCALED>
[[kernel]] void router_topk(
    const device T* logits     [[buffer(0)]],
    device int* expert_ids     [[buffer(1)]],
    device W* expert_weights   [[buffer(2)]],

    const device T* per_expert_scale [[buffer(3)]],

    const constant uint& n_experts         [[buffer(4)]],
    const constant uint& experts_per_token [[buffer(5)]],
    const constant uint& softmax_over_all  [[buffer(6)]],
    const constant uint& logits_pitch      [[buffer(7)]],
    uint3 lid3 [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint3 tgsize [[threads_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const uint lid = lid3.x;
  const uint n = n_experts;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint n_simd = min((tgsize.x + 31u) / 32u, kRouterMaxSimdgroups);
  constexpr float NEG_INF = -3.0e38f;

  const uint row = tgid.y;
  logits += size_t(row) * size_t(logits_pitch != 0u ? logits_pitch : n);
  expert_ids += size_t(row) * size_t(k);
  expert_weights += size_t(row) * size_t(k);

  float v = lid < n ? float(logits[lid]) : NEG_INF;

  threadgroup float part_v[kRouterMaxSimdgroups];
  threadgroup float part_s[kRouterMaxSimdgroups];
  threadgroup float all_max;
  threadgroup float all_sum;
  threadgroup float chosen[kRouterMaxTopK];

  if (softmax_over_all != 0u) {
    const float m0 = simd_max(v);
    if (simd_lid == 0) part_v[simd_gid] = m0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      float best = NEG_INF;
      for (uint sg = 0; sg < n_simd; ++sg) best = max(best, part_v[sg]);
      all_max = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float e = lid < n ? fast::exp(v - all_max) : 0.0f;
    const float s0 = simd_sum(e);
    if (simd_lid == 0) part_s[simd_gid] = s0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      float total = 0.0f;
      for (uint sg = 0; sg < n_simd; ++sg) total += part_s[sg];
      all_sum = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // The rounds run in the first simdgroup alone, over the scores staged in
  // threadgroup memory: lane `l` walks experts `l`, `l + 32`, ..., so a
  // round is a few loads and two simdgroup reductions, with no threadgroup
  // barrier (three a round across the threadgroup: Qwen4's 256-expert, top-8
  // router profiled 9.2 us a launch so, 7.6 this way). A round's winner is the
  // lowest-numbered expert of the highest score, as across simdgroups.
  threadgroup float staged[kRouterMaxSimdgroups * 32];
  const uint lanes = n_simd * 32u;
  if (lid < lanes) staged[lid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid != 0) return;
  for (uint r = 0; r < k; ++r) {
    float best = NEG_INF;
    uint best_i = 0xFFFFFFFFu;
    for (uint e = simd_lid; e < lanes; e += 32u) {
      const float s = staged[e];
      if (s > best || best_i == 0xFFFFFFFFu) {
        best = s;
        best_i = e;
      }
    }
    const float m = simd_max(best);
    const uint w = simd_min(best == m ? best_i : 0xFFFFFFFFu);
    if (simd_lid == 0) {
      expert_ids[r] = int(w);
      chosen[r] = m;
    }
    if (w < lanes && (w & 31u) == simd_lid) staged[w] = NEG_INF;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lid == 0) {

    float mx = all_max;
    float sum = all_sum;
    if (softmax_over_all == 0u) {
      mx = NEG_INF;
      for (uint r = 0; r < k; ++r) mx = max(mx, chosen[r]);
      sum = 0.0f;
      for (uint r = 0; r < k; ++r) sum += fast::exp(chosen[r] - mx);
    }
    for (uint r = 0; r < k; ++r) {
      chosen[r] = fast::exp(chosen[r] - mx);
    }
    for (uint r = 0; r < k; ++r) {
      float weight = chosen[r] / sum;
      if (SCALED) weight *= float(per_expert_scale[uint(expert_ids[r])]);
      expert_weights[r] = static_cast<W>(weight);
    }
  }
}

#define instantiate_router_topk(name, itype, wtype)                \
  template [[host_name("router_topk_" #name)]]                     \
  [[kernel]] void router_topk<itype, wtype, false>(                \
      const device itype*, device int*, device wtype*,             \
      const device itype*,                                         \
      const constant uint&, const constant uint&,                  \
      const constant uint&, const constant uint&,                  \
      uint3, uint, uint, uint3, uint3);

#define instantiate_router_topk_scaled(name, itype, wtype)         \
  template [[host_name("router_topk_scaled_" #name)]]              \
  [[kernel]] void router_topk<itype, wtype, true>(                 \
      const device itype*, device int*, device wtype*,             \
      const device itype*,                                         \
      const constant uint&, const constant uint&,                  \
      const constant uint&, const constant uint&,                  \
      uint3, uint, uint, uint3, uint3);

instantiate_router_topk(f32w_bfloat16, bfloat, float)
instantiate_router_topk(f32w_float32, float, float)
instantiate_router_topk_scaled(f32w_bfloat16, bfloat, float)

inline float router_sigmoid(float x) {
  return 1.0f / (1.0f + metal::exp(-x));
}

[[kernel]] void router_topk_sigmoid(
    const device bfloat* logits    [[buffer(0)]],
    device int* expert_ids         [[buffer(1)]],
    device float* expert_weights   [[buffer(2)]],
    const constant uint& n_experts         [[buffer(3)]],
    const constant uint& experts_per_token [[buffer(4)]],
    const constant uint& renormalize       [[buffer(5)]],
    const constant float& scaling          [[buffer(6)]],
    uint3 lid3    [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint3 tgsize  [[threads_per_threadgroup]],
    uint3 tgid    [[threadgroup_position_in_grid]]) {
  const uint lid = lid3.x;
  const uint n = n_experts;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint picks = min(k, n);
  const uint n_simd = min((tgsize.x + 31u) / 32u, kRouterMaxSimdgroups);
  constexpr float NEG_INF = -3.0e38f;

  const uint row = tgid.y;
  logits += size_t(row) * size_t(n);
  expert_ids += size_t(row) * size_t(k);
  expert_weights += size_t(row) * size_t(k);

  float v = lid < n ? router_sigmoid(float(logits[lid])) : NEG_INF;

  threadgroup float part_v[kRouterMaxSimdgroups];
  threadgroup uint part_i[kRouterMaxSimdgroups];
  threadgroup uint winner_of_round;

  for (uint r = 0; r < picks; ++r) {
    const float m = simd_max(v);
    const uint w = simd_min(v == m ? lid : 0xFFFFFFFFu);
    if (simd_lid == 0) {
      part_v[simd_gid] = m;
      part_i[simd_gid] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
      float best = NEG_INF;
      uint best_i = 0u;
      for (uint sg = 0; sg < n_simd; ++sg) {
        if (part_v[sg] > best) {
          best = part_v[sg];
          best_i = part_i[sg];
        }
      }
      expert_ids[r] = int(best_i);
      winner_of_round = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == winner_of_round) v = NEG_INF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lid == 0) {
    float sum = 0.0f;
    for (uint r = 0; r < picks; ++r) {
      const float w = router_sigmoid(float(logits[uint(expert_ids[r])]));
      expert_weights[r] = w;
      sum += w;
    }
    for (uint r = picks; r < k; ++r) {
      expert_ids[r] = 0;
      expert_weights[r] = 0.0f;
    }
    const float scale = (renormalize != 0u && sum > 0.0f) ? scaling / sum : scaling;
    for (uint r = 0; r < k; ++r) expert_weights[r] *= scale;
  }
}

// A pick limited to the `kept` best of `groups` equal groups of experts
// (none where `groups` is 0): a group scores the sum of its two best keys,
// the first group first among equals, and no expert of the others is picked.
template <typename L>
[[kernel]] void router_topk_sigmoid_biased_t(
    const device L* logits         [[buffer(0)]],
    const device float* correction [[buffer(1)]],
    device int* expert_ids         [[buffer(2)]],
    device float* expert_weights   [[buffer(3)]],
    const constant uint& n_experts         [[buffer(4)]],
    const constant uint& experts_per_token [[buffer(5)]],
    const constant uint& renormalize       [[buffer(6)]],
    const constant float& scaling          [[buffer(7)]],
    const constant uint& groups            [[buffer(8)]],
    const constant uint& kept              [[buffer(9)]],
    uint3 lid3    [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint3 tgsize  [[threads_per_threadgroup]],
    uint3 tgid    [[threadgroup_position_in_grid]]) {
  const uint lid = lid3.x;
  const uint n = n_experts;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint picks = min(k, n);
  const uint n_simd = min((tgsize.x + 31u) / 32u, kRouterMaxSimdgroups);
  constexpr float NEG_INF = -3.0e38f;

  const uint row = tgid.y;
  logits += size_t(row) * size_t(n);
  expert_ids += size_t(row) * size_t(k);
  expert_weights += size_t(row) * size_t(k);

  float v = lid < n ? router_sigmoid(float(logits[lid])) + correction[lid] : NEG_INF;

  threadgroup float keys[kRouterMaxExperts];
  threadgroup float group_scores[kRouterMaxGroups];
  if (groups != 0u) {
    const uint size = n / groups;
    if (lid < n) keys[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = lid; g < groups; g += tgsize.x) {
      float a = NEG_INF;
      float b = NEG_INF;
      for (uint i = g * size; i < (g + 1u) * size; ++i) {
        const float key = keys[i];
        b = max(b, min(a, key));
        a = max(a, key);
      }
      group_scores[g] = a + b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n) {
      const uint own = lid / size;
      uint ahead = 0u;
      for (uint g = 0u; g < groups; ++g) {
        ahead += uint(group_scores[g] > group_scores[own] ||
                      (group_scores[g] == group_scores[own] && g < own));
      }
      if (ahead >= kept) v = NEG_INF;
    }
  }

  threadgroup float part_v[kRouterMaxSimdgroups];
  threadgroup uint part_i[kRouterMaxSimdgroups];
  threadgroup uint winner_of_round;

  for (uint r = 0; r < picks; ++r) {
    const float m = simd_max(v);
    const uint w = simd_min(v == m ? lid : 0xFFFFFFFFu);
    if (simd_lid == 0) {
      part_v[simd_gid] = m;
      part_i[simd_gid] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
      float best = NEG_INF;
      uint best_i = 0u;
      for (uint sg = 0; sg < n_simd; ++sg) {
        if (part_v[sg] > best) {
          best = part_v[sg];
          best_i = part_i[sg];
        }
      }
      expert_ids[r] = int(best_i);
      winner_of_round = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == winner_of_round) v = NEG_INF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lid == 0) {
    float sum = 0.0f;
    for (uint r = 0; r < picks; ++r) {
      const float w = router_sigmoid(float(logits[uint(expert_ids[r])]));
      expert_weights[r] = w;
      sum += w;
    }
    for (uint r = picks; r < k; ++r) {
      expert_ids[r] = 0;
      expert_weights[r] = 0.0f;
    }
    const float scale = (renormalize != 0u && sum > 0.0f) ? scaling / sum : scaling;
    for (uint r = 0; r < k; ++r) expert_weights[r] *= scale;
  }
}

// bf16 logits, and f32 ones (a release that routes at f32, GLM-5.3-Flash's).
#define instantiate_router_sigmoid_biased(name, ltype)                       \
  template [[host_name(#name)]]                                              \
  [[kernel]] void router_topk_sigmoid_biased_t<ltype>(                       \
      const device ltype*, const device float*, device int*, device float*,  \
      const constant uint&, const constant uint&, const constant uint&,      \
      const constant float&, const constant uint&, const constant uint&,     \
      uint3, uint, uint, uint3, uint3);

instantiate_router_sigmoid_biased(router_topk_sigmoid_biased, bfloat)
instantiate_router_sigmoid_biased(router_topk_sigmoid_biased_float32, float)

// Sigmoid top-k over the first `n_experts` of a row of `n_experts + sink`
// scores, picked by the score plus `correction` where `biased`, then the
// `sink` experts past them always taken; every weight is its expert's score
// times `scaling * gain / (sum + 1e-20)`, the gain `global_scale[0]` where
// `scaled` (Inkling's `moe_topk_sigmoid_sink`). One threadgroup a row.
[[kernel]] void router_topk_sigmoid_sink(
    const device bfloat* logits    [[buffer(0)]],
    const device float* correction [[buffer(1)]],
    const device float* global_scale [[buffer(2)]],
    device int* expert_ids         [[buffer(3)]],
    device float* expert_weights   [[buffer(4)]],
    const constant uint& n_experts         [[buffer(5)]],
    const constant uint& experts_per_token [[buffer(6)]],
    const constant uint& sink              [[buffer(7)]],
    const constant float& scaling          [[buffer(8)]],
    const constant uint& biased            [[buffer(9)]],
    const constant uint& scaled            [[buffer(10)]],
    uint3 lid3    [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint3 tgsize  [[threads_per_threadgroup]],
    uint3 tgid    [[threadgroup_position_in_grid]]) {
  const uint lid = lid3.x;
  const uint n = n_experts;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint picks = min(k, n);
  const uint width = k + sink;
  const uint n_simd = min((tgsize.x + 31u) / 32u, kRouterMaxSimdgroups);
  constexpr float NEG_INF = -3.0e38f;

  const uint row = tgid.y;
  logits += size_t(row) * size_t(n + sink);
  expert_ids += size_t(row) * size_t(width);
  expert_weights += size_t(row) * size_t(width);

  float v = NEG_INF;
  if (lid < n) {
    v = router_sigmoid(float(logits[lid])) + (biased != 0u ? correction[lid] : 0.0f);
  }

  threadgroup float part_v[kRouterMaxSimdgroups];
  threadgroup uint part_i[kRouterMaxSimdgroups];
  threadgroup uint winner_of_round;

  for (uint r = 0; r < picks; ++r) {
    const float m = simd_max(v);
    const uint w = simd_min(v == m ? lid : 0xFFFFFFFFu);
    if (simd_lid == 0) {
      part_v[simd_gid] = m;
      part_i[simd_gid] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      float best = NEG_INF;
      uint best_i = 0u;
      for (uint sg = 0; sg < n_simd; ++sg) {
        if (part_v[sg] > best) {
          best = part_v[sg];
          best_i = part_i[sg];
        }
      }
      expert_ids[r] = int(best_i);
      winner_of_round = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == winner_of_round) v = NEG_INF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lid == 0) {
    float sum = 0.0f;
    for (uint r = 0; r < picks; ++r) {
      const float w = router_sigmoid(float(logits[uint(expert_ids[r])]));
      expert_weights[r] = w;
      sum += w;
    }
    for (uint r = picks; r < k; ++r) {
      expert_ids[r] = 0;
      expert_weights[r] = 0.0f;
    }
    for (uint j = 0; j < sink; ++j) {
      const float w = router_sigmoid(float(logits[n + j]));
      expert_ids[k + j] = int(n + j);
      expert_weights[k + j] = w;
      sum += w;
    }
    const float gain = scaled != 0u ? global_scale[0] : 1.0f;
    const float factor = scaling * gain / (sum + 1e-20f);
    for (uint r = 0; r < width; ++r) expert_weights[r] *= factor;
  }
}

inline float sqrt_softplus(float x) {
  const float sp = x > 20.0f ? x : metal::log(1.0f + metal::exp(x));
  return metal::sqrt(max(sp, 0.0f));
}

template <int TAG>
[[kernel]] void router_topk_sqrt_softplus_t(
    const device bfloat* logits    [[buffer(0)]],
    const device float* correction [[buffer(1)]],
    device int* expert_ids         [[buffer(2)]],
    device float* expert_weights   [[buffer(3)]],
    const constant uint& n_experts         [[buffer(4)]],
    const constant uint& experts_per_token [[buffer(5)]],
    const constant uint& renormalize       [[buffer(6)]],
    const constant float& scaling          [[buffer(7)]],
    uint3 lid3    [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint3 tgsize  [[threads_per_threadgroup]],
    uint3 tgid    [[threadgroup_position_in_grid]]) {
  const uint lid = lid3.x;
  const uint n = n_experts;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint picks = min(k, n);
  const uint n_simd = min((tgsize.x + 31u) / 32u, kRouterMaxSimdgroups);
  constexpr float NEG_INF = -3.0e38f;

  const uint row = tgid.y;
  logits += size_t(row) * size_t(n);
  expert_ids += size_t(row) * size_t(k);
  expert_weights += size_t(row) * size_t(k);

  float v = lid < n ? sqrt_softplus(float(logits[lid])) + correction[lid] : NEG_INF;

  threadgroup float part_v[kRouterMaxSimdgroups];
  threadgroup uint part_i[kRouterMaxSimdgroups];
  threadgroup uint winner_of_round;

  for (uint r = 0; r < picks; ++r) {
    const float m = simd_max(v);
    const uint w = simd_min(v == m ? lid : 0xFFFFFFFFu);
    if (simd_lid == 0) {
      part_v[simd_gid] = m;
      part_i[simd_gid] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
      float best = NEG_INF;
      uint best_i = 0u;
      for (uint sg = 0; sg < n_simd; ++sg) {
        if (part_v[sg] > best) {
          best = part_v[sg];
          best_i = part_i[sg];
        }
      }
      expert_ids[r] = int(best_i);
      winner_of_round = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == winner_of_round) v = NEG_INF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lid == 0) {
    float sum = 0.0f;
    for (uint r = 0; r < picks; ++r) {

      const float w = sqrt_softplus(float(logits[uint(expert_ids[r])]));
      expert_weights[r] = w;
      sum += w;
    }
    for (uint r = picks; r < k; ++r) {
      expert_ids[r] = 0;
      expert_weights[r] = 0.0f;
    }
    const float scale = (renormalize != 0u && sum > 0.0f) ? scaling / sum : scaling;
    for (uint r = 0; r < k; ++r) expert_weights[r] *= scale;
  }
}





#define instantiate_router_sqrt_softplus(name, tag)                          \
  template [[host_name(#name)]]                                              \
  [[kernel]] void router_topk_sqrt_softplus_t<tag>(                          \
      const device bfloat*, const device float*, device int*, device float*, \
      const constant uint&, const constant uint&, const constant uint&,      \
      const constant float&, uint3, uint, uint, uint3, uint3);

instantiate_router_sqrt_softplus(router_topk_sqrt_softplus, 0)
instantiate_router_sqrt_softplus(router_predict_sqrt_softplus, 1)




























[[kernel]] void hash_route_gather(
    const device uint* token_ids   [[buffer(0)]],
    const device long* tid2eid     [[buffer(1)]],
    const device bfloat* logits    [[buffer(2)]],
    device int* expert_ids         [[buffer(3)]],
    device float* expert_weights   [[buffer(4)]],
    const constant uint& vocab             [[buffer(5)]],
    const constant uint& n_experts         [[buffer(6)]],
    const constant uint& experts_per_token [[buffer(7)]],
    const constant uint& renormalize       [[buffer(8)]],
    const constant float& scaling          [[buffer(9)]],
    const constant uint& rows              [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {

  const uint row = gid;
  if (row >= rows) return;
  const uint k = min(experts_per_token, kRouterMaxTopK);
  const uint raw = token_ids[row];
  const uint tid = (vocab > 0u && raw < vocab) ? raw : 0u;
  const device long* picks = tid2eid + size_t(tid) * size_t(experts_per_token);
  const device bfloat* score = logits + size_t(row) * size_t(n_experts);
  device int* ids = expert_ids + size_t(row) * size_t(experts_per_token);
  device float* ws = expert_weights + size_t(row) * size_t(experts_per_token);
  float sum = 0.0f;
  for (uint r = 0; r < k; ++r) {
    const long e = picks[r];

    const float w = (e >= 0 && ulong(e) < ulong(n_experts))
        ? sqrt_softplus(float(score[uint(e)])) : 0.0f;
    ids[r] = int(e);
    ws[r] = w;
    sum += w;
  }
  const float scale = (renormalize != 0u && sum > 0.0f) ? scaling / sum : scaling;
  for (uint r = 0; r < k; ++r) ws[r] *= scale;
}




[[kernel]] void group_routes(
    device int* routes             [[buffer(0)]],
    const constant uint& groups    [[buffer(1)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  const uint slot = gid.x;
  const uint row = gid.y;
  if (slot >= groups) return;
  routes[size_t(row) * size_t(groups) + size_t(slot)] = int(slot);
}

constant constexpr uint kMaxExperts = 1024;

[[kernel]] void route_sort(
    const device int* expert_ids [[buffer(0)]],
    device int* perm            [[buffer(1)]],
    device int* row_expert      [[buffer(2)]],
    device int* tile_expert     [[buffer(3)]],

    device int* inv             [[buffer(4)]],

    const constant uint& n                 [[buffer(5)]],
    const constant uint& n_experts         [[buffer(6)]],
    const constant uint& experts_per_token [[buffer(7)]],
    const constant uint& tile_rows         [[buffer(8)]],
    const constant uint& padded            [[buffer(9)]],
    const constant uint& width             [[buffer(10)]],
    const constant uint& x_pitch           [[buffer(11)]],
    uint lid                    [[thread_position_in_threadgroup]],
    uint nthreads               [[threads_per_threadgroup]]) {
    threadgroup atomic_uint counts[kMaxExperts];
    threadgroup uint base[kMaxExperts];
    threadgroup uint sg_sum[32];

    const uint E = min(n_experts, kMaxExperts);
    const uint tile = tile_rows < 1u ? 1u : tile_rows;
    const uint tiles = padded / tile;

    for (uint e = lid; e < E; e += nthreads) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    for (uint i = lid; i < padded; i += nthreads) {
        perm[i] = -1;
        row_expert[i] = 0;
    }
    for (uint t = lid; t < tiles; t += nthreads) tile_expert[t] = -1;
    for (uint i = lid; i < n; i += nthreads) inv[i] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (uint i = lid; i < n; i += nthreads) {
        const int e = expert_ids[i];
        if (e >= 0 && uint(e) < E) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint span = lid < E
        ? (atomic_load_explicit(&counts[lid], memory_order_relaxed) > 0u
               ? ((atomic_load_explicit(&counts[lid], memory_order_relaxed) + tile - 1u) / tile) * tile
               : 0u)
        : 0u;
    const uint within = simd_prefix_exclusive_sum(span);
    const uint sg = lid / 32u;
    const uint n_sg = (nthreads + 31u) / 32u;

    const uint sg_total = simd_sum(span);
    if (lid % 32u == 0u) sg_sum[sg] = sg_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
        uint at = 0;
        for (uint i = 0; i < n_sg && i < 32u; ++i) {
            const uint t = sg_sum[i];
            sg_sum[i] = at;
            at += t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < E) {
        const uint at = sg_sum[sg] + within;
        base[lid] = at;
        for (uint t = at / tile; t < (at + span) / tile && t < tiles; ++t) {
            tile_expert[t] = int(lid);
        }

        atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < n; i += nthreads) {
        const int e = expert_ids[i];
        if (e < 0 || uint(e) >= E) continue;
        const uint at = base[e] + atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        if (at < padded) {
            perm[at] = int(i);
            row_expert[at] = e;
            inv[i] = int(at);
        }
    }
}

[[kernel]] void route_gather(
    const device bfloat* x     [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    const device int* perm     [[buffer(2)]],

    const constant uint& n                 [[buffer(3)]],
    const constant uint& n_experts         [[buffer(4)]],
    const constant uint& experts_per_token [[buffer(5)]],
    const constant uint& tile_rows         [[buffer(6)]],
    const constant uint& padded            [[buffer(7)]],
    const constant uint& width             [[buffer(8)]],
    const constant uint& x_pitch           [[buffer(9)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    if (gid.x >= width || gid.y >= padded) return;
    const int sel = perm[gid.y];
    // A padding row is left as it is: every matmul over the stack is row by
    // row, and no pass reads a padding row's output.
    if (sel < 0) return;
    const uint k = experts_per_token < 1u ? 1u : experts_per_token;

    const uint pitch = x_pitch != 0u ? x_pitch : width;
    out[uint(gid.y) * width + gid.x] = x[(uint(sel) / k) * pitch + gid.x];
}














// `route_gather` eight inputs a lane, for a width of whole eights: a 16-byte load and store
// a lane rather than one bfloat (the plain pass ran at a third of the bandwidth).
[[kernel]] void route_gather8(
    const device bfloat* x     [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    const device int* perm     [[buffer(2)]],

    const constant uint& n                 [[buffer(3)]],
    const constant uint& n_experts         [[buffer(4)]],
    const constant uint& experts_per_token [[buffer(5)]],
    const constant uint& tile_rows         [[buffer(6)]],
    const constant uint& padded            [[buffer(7)]],
    const constant uint& width             [[buffer(8)]],
    const constant uint& x_pitch           [[buffer(9)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    if (gid.x >= width / 8u || gid.y >= padded) return;
    const int sel = perm[gid.y];
    if (sel < 0) return;
    const uint k = experts_per_token < 1u ? 1u : experts_per_token;
    const uint pitch = x_pitch != 0u ? x_pitch : width;
    const device uint4* src =
        reinterpret_cast<const device uint4*>(x + ulong(uint(sel) / k) * pitch);
    device uint4* dst = reinterpret_cast<device uint4*>(out + ulong(gid.y) * width);
    dst[gid.x] = src[gid.x];
}

// `route_gather` that also lands each copied row's 64-wide group sums where the MPP routed
// matmul reads them (`qmm_mpp_input_sums`' layout over `tile_rows`-row tiles), so the stack
// is read once rather than again by a sums pass. A threadgroup takes one stack row; eight
// lanes take a 64-wide group, eight inputs each. A padding row is left as it is, sums too.
[[kernel]] void route_gather_sums(
    const device bfloat* x     [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    const device int* perm     [[buffer(2)]],
    device float* sums         [[buffer(3)]],
    const constant uint& experts_per_token [[buffer(4)]],
    const constant uint& width             [[buffer(5)]],
    const constant uint& tile_rows         [[buffer(6)]],
    const constant uint& x_pitch           [[buffer(7)]],
    uint2 tg                   [[threadgroup_position_in_grid]],
    uint2 lid2                 [[thread_position_in_threadgroup]],
    uint2 threads2             [[threads_per_threadgroup]]) {
    const uint lid = lid2.x, threads = threads2.x;
    const uint row = tg.y;
    const int sel = perm[row];
    if (sel < 0) return;
    const uint k = experts_per_token < 1u ? 1u : experts_per_token;
    const uint pitch = x_pitch != 0u ? x_pitch : width;
    const device bfloat* src = x + ulong(uint(sel) / k) * pitch;
    device bfloat* dst = out + ulong(row) * width;
    const uint groups = width / 64u;
    const ulong tile_base = ulong(row / tile_rows) * tile_rows * groups + row % tile_rows;
    for (uint at = lid * 8u; at < width; at += threads * 8u) {
        const bfloat4 a = *reinterpret_cast<const device bfloat4*>(src + at);
        const bfloat4 b = *reinterpret_cast<const device bfloat4*>(src + at + 4u);
        *reinterpret_cast<device bfloat4*>(dst + at) = a;
        *reinterpret_cast<device bfloat4*>(dst + at + 4u) = b;
        const float4 fa = float4(a), fb = float4(b);
        float sum = (fa.x + fa.y) + (fa.z + fa.w) + (fb.x + fb.y) + (fb.z + fb.w);
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(2));
        sum += simd_shuffle_xor(sum, ushort(4));
        if (lid % 8u == 0u) sums[tile_base + ulong(at / 64u) * tile_rows] = sum;
    }
}

[[kernel]] void route_scatter(
    const device bfloat* sorted [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    const device int* inv      [[buffer(2)]],

    const constant uint& rows      [[buffer(3)]],
    const constant uint& width     [[buffer(4)]],
    const constant uint& out_pitch [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    if (gid.x >= width || gid.y >= rows) return;
    const int at = inv[gid.y];
    const uint pitch = out_pitch != 0u ? out_pitch : width;
    // A dropped route (no expert, or one another rank holds) lands a zero
    // row, as an unsorted select lands it.
    if (at < 0) {
        out[uint(gid.y) * pitch + gid.x] = bfloat(0);
        return;
    }
    out[uint(gid.y) * pitch + gid.x] = sorted[uint(at) * width + gid.x];
}

// `route_scatter` eight outputs a lane, for a width (and pitch) of whole eights.
[[kernel]] void route_scatter8(
    const device bfloat* sorted [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    const device int* inv      [[buffer(2)]],

    const constant uint& rows      [[buffer(3)]],
    const constant uint& width     [[buffer(4)]],
    const constant uint& out_pitch [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    if (gid.x >= width / 8u || gid.y >= rows) return;
    const int at = inv[gid.y];
    const uint pitch = out_pitch != 0u ? out_pitch : width;
    device uint4* dst = reinterpret_cast<device uint4*>(out + ulong(gid.y) * pitch);
    dst[gid.x] = at < 0 ? uint4(0)
                        : reinterpret_cast<const device uint4*>(sorted + ulong(at) * width)[gid.x];
}

[[kernel]] void expert_combine(
    const device bfloat* y             [[buffer(0)]],
    const device float* expert_weights [[buffer(1)]],
    device bfloat* out                 [[buffer(2)]],
    const constant uint& width             [[buffer(3)]],
    const constant uint& experts_per_token [[buffer(4)]],
    uint2 gid                          [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint row = gid.y;
  const uint k = experts_per_token;
  const size_t base = size_t(row) * size_t(k);
  float acc = 0.0f;
  for (uint e = 0; e < k; ++e) {
    const size_t at = base + size_t(e);
    acc += expert_weights[at] * float(y[at * size_t(width) + size_t(c)]);
  }
  out[size_t(row) * size_t(width) + size_t(c)] = static_cast<bfloat>(acc);
}

// expert_combine over rows a routed chain left sorted: route at's row is y[inv[at]].
[[kernel]] void expert_combine_sorted(
    const device bfloat* y             [[buffer(0)]],
    const device float* expert_weights [[buffer(1)]],
    device bfloat* out                 [[buffer(2)]],
    const constant uint& width             [[buffer(3)]],
    const constant uint& experts_per_token [[buffer(4)]],
    const device int* inv              [[buffer(5)]],
    uint2 gid                          [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint row = gid.y;
  const uint k = experts_per_token;
  const size_t base = size_t(row) * size_t(k);
  float acc = 0.0f;
  for (uint e = 0; e < k; ++e) {
    const size_t at = base + size_t(e);
    // A dropped route's row is zero: no term.
    if (inv[at] < 0) continue;
    acc += expert_weights[at] * float(y[size_t(inv[at]) * size_t(width) + size_t(c)]);
  }
  out[size_t(row) * size_t(width) + size_t(c)] = static_cast<bfloat>(acc);
}

[[kernel]] void expert_bias_combine(
    const device bfloat* x             [[buffer(0)]],
    const device bfloat* bias          [[buffer(1)]],
    const device int* expert_ids       [[buffer(2)]],
    const device float* expert_weights [[buffer(3)]],
    device bfloat* out                 [[buffer(4)]],
    const constant uint& width             [[buffer(5)]],
    const constant uint& experts_per_token [[buffer(6)]],
    uint2 gid                          [[thread_position_in_grid]]) {
  const uint c = gid.x;
  if (c >= width) return;
  const uint row = gid.y;
  const uint k = experts_per_token;
  const size_t at = size_t(row) * size_t(width) + size_t(c);
  const size_t base = size_t(row) * size_t(k);
  float acc = float(x[at]);
  for (uint e = 0; e < k; ++e) {
    const int expert = expert_ids[base + size_t(e)];
    if (expert < 0) continue;
    acc += expert_weights[base + size_t(e)] *
           float(bias[size_t(uint(expert)) * size_t(width) + size_t(c)]);
  }
  out[at] = static_cast<bfloat>(acc);
}

[[kernel]] void shared_expert_combine(
    const device bfloat* routed [[buffer(0)]],
    const device bfloat* shared [[buffer(1)]],
    const device bfloat* gate   [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    constant uint& width        [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]) {
  const uint c = gid.x;
  if (c >= width) return;
  const uint row = gid.y;
  const float g = 1.0f / (1.0f + metal::exp(-float(gate[row])));
  const uint at = row * width + c;
  out[at] = static_cast<bfloat>(float(routed[at]) + g * float(shared[at]));
}

// One added to `hits[e]` for each of the `n` routes naming expert `e` (a
// dropped route, `e < 0`, and one past `experts` count nothing): the weight
// cache's use record of a routed bank read through its expert table.
[[kernel]] void moe_count_routes(const device int *routes [[buffer(0)]],
                                 device atomic_uint *hits [[buffer(1)]],
                                 constant uint &n [[buffer(2)]],
                                 constant uint &experts [[buffer(3)]],
                                 uint at [[thread_position_in_grid]]) {
  if (at >= n) {
    return;
  }
  const int e = routes[at];
  if (e >= 0 && uint(e) < experts) {
    atomic_fetch_add_explicit(&hits[e], 1u, memory_order_relaxed);
  }
}

// A tensor-parallel rank's band of an expert-cut bank: it holds experts
// `[start, start + local)`. Each route is rebased into the band, a route to
// an expert another rank holds dropped (-1), which its selects land as a
// zero row: the ranks' rows summed are the routed rows.
[[kernel]] void moe_routes_band(device int *routes [[buffer(0)]],
                                constant uint &n [[buffer(1)]],
                                constant uint &start [[buffer(2)]],
                                constant uint &local [[buffer(3)]],
                                uint at [[thread_position_in_grid]]) {
  if (at >= n)
    return;
  const int e = routes[at];
  const uint off = uint(e) - start;
  routes[at] = e >= 0 && off < local ? int(off) : -1;
}
