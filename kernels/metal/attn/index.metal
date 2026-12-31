#include <metal_stdlib>
using namespace metal;

#include "../linear/register_mma.h"
#include "../prim/kv_page.h"


constant constexpr int kIndexBlock = 256;

constant constexpr int kIndexSimds = kIndexBlock / 32;

constant constexpr int kMaxRopeDim = 256;

// `index_topk`'s scorer for a handful of heads: lanes that share one key, and
// the widest key it holds a register slice of.
constant constexpr int kSmallHeads = 4;
constant constexpr int kSmallLanes = 8;
constant constexpr int kSmallMaxDim = 128;

// Its scorer for more heads: the widest key it takes, in whole eights, and
// the keys a turn scores, one a lane.
constant constexpr int kTileMaxDim = 128;
constant constexpr int kTileKeys = 32;

inline float index_tg_sum(float v, threadgroup float* partials,
                          threadgroup float* bcast, uint simd_lane,
                          uint simd_group) {
  const float t = simd_sum(v);
  if (simd_lane == 0) partials[simd_group] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    float x = (simd_lane < uint(kIndexSimds)) ? partials[simd_lane] : 0.0f;
    x = simd_sum(x);
    if (simd_lane == 0) bcast[0] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = bcast[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline float index_tg_min(float v, threadgroup float* partials,
                          threadgroup float* bcast, uint simd_lane,
                          uint simd_group) {
  const float t = simd_min(v);
  if (simd_lane == 0) partials[simd_group] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    float x = (simd_lane < uint(kIndexSimds)) ? partials[simd_lane] : INFINITY;
    x = simd_min(x);
    if (simd_lane == 0) bcast[0] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = bcast[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline float index_tg_max(float v, threadgroup float* partials,
                          threadgroup float* bcast, uint simd_lane,
                          uint simd_group) {
  const float t = simd_max(v);
  if (simd_lane == 0) partials[simd_group] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    float x = (simd_lane < uint(kIndexSimds)) ? partials[simd_lane] : -INFINITY;
    x = simd_max(x);
    if (simd_lane == 0) bcast[0] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = bcast[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline void index_rope_pair(device bfloat* row, int i, int rope_dim, int pos,
                            float theta) {
  const float freq =
      precise::pow(theta, -2.0f * float(i) / float(rope_dim));
  const float ang = float(pos) * freq;
  const float c = fast::cos(ang);
  const float s = fast::sin(ang);
  const float a = float(row[2 * i]);
  const float b = float(row[2 * i + 1]);
  row[2 * i] = bfloat(a * c - b * s);
  row[2 * i + 1] = bfloat(b * c + a * s);
}

[[kernel]] void index_knorm_rope_bfloat16(
    device bfloat* idx_k          [[buffer(0)]],
    const device bfloat* w        [[buffer(1)]],
    const device bfloat* b        [[buffer(2)]],
    const device int* positions   [[buffer(3)]],
    const constant int& head_dim  [[buffer(4)]],
    const constant int& rope_dim  [[buffer(5)]],
    const constant float& theta   [[buffer(6)]],
    const constant float& eps     [[buffer(7)]],
    uint3 tgpos     [[threadgroup_position_in_grid]],
    uint3 lid       [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgpos.y);
  const int tid = int(lid.x);
  device bfloat* row = idx_k + size_t(n) * size_t(head_dim);

  threadgroup float partials[kIndexSimds];
  threadgroup float bcast[1];

  float s = 0.0f;
  for (int d = tid; d < head_dim; d += kIndexBlock) {
    s += float(row[d]);
  }
  const float mean =
      index_tg_sum(s, partials, bcast, simd_lane, simd_group) / float(head_dim);

  float vv = 0.0f;
  for (int d = tid; d < head_dim; d += kIndexBlock) {
    const float x = float(row[d]) - mean;
    vv += x * x;
  }
  const float inv = precise::rsqrt(
      index_tg_sum(vv, partials, bcast, simd_lane, simd_group) / float(head_dim) +
      eps);

  for (int d = tid; d < head_dim; d += kIndexBlock) {
    const float x = (float(row[d]) - mean) * inv;
    row[d] = bfloat(x * float(w[d]) + float(b[d]));
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  const int pos = positions[n];
  const int pairs = rope_dim / 2;
  for (int i = tid; i < pairs; i += kIndexBlock) {
    index_rope_pair(row, i, rope_dim, pos, theta);
  }
}

[[kernel]] void index_q_rope_bfloat16(
    device bfloat* idx_q          [[buffer(0)]],
    const device int* positions   [[buffer(1)]],
    const constant int& n_heads   [[buffer(2)]],
    const constant int& head_dim  [[buffer(3)]],
    const constant int& rope_dim  [[buffer(4)]],
    const constant float& theta   [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int h = int(tid.x);
  if (h >= n_heads) return;
  const int n = int(tid.y);
  device bfloat* row =
      idx_q + (size_t(n) * size_t(n_heads) + size_t(h)) * size_t(head_dim);
  const int pos = positions[n];
  const int pairs = rope_dim / 2;
  for (int i = 0; i < pairs; ++i) {
    index_rope_pair(row, i, rope_dim, pos, theta);
  }
}

// How many keys row `t` ranks: its complete blocks, at most the slab's.
inline int index_keys(const device int* positions, int t, int ratio, int score_stride) {
  return clamp((positions[t] + 1) / max(ratio, 1), 0, score_stride);
}

// `index_topk`'s scores: threadgroup `x` of `parts` scores an equal run of
// row `y`'s keys. A row that ranks no more than the budget is not scored.
[[kernel]] void index_score_paged_bfloat16(
    const device bfloat* idx_q         [[buffer(0)]],
    const device bfloat* idx_w         [[buffer(1)]],
    const device bfloat* key_pages     [[buffer(2)]],
    const device int* positions        [[buffer(3)]],
    const device int* req_of_token     [[buffer(4)]],
    const device uint* kv_page_indices [[buffer(5)]],
    const device uint* kv_page_indptr  [[buffer(6)]],
    device float* scores               [[buffer(7)]],
    const constant int& H              [[buffer(8)]],
    const constant int& D              [[buffer(9)]],
    const constant int& page_size      [[buffer(10)]],
    const constant int& score_stride   [[buffer(11)]],
    const constant int& topk           [[buffer(12)]],
    const constant int& ratio          [[buffer(13)]],
    const constant int& has_weights    [[buffer(14)]],
    const constant int& pitch          [[buffer(15)]],
    const constant ulong& k_page_stride [[buffer(16)]],
    const constant ulong& v_page_stride [[buffer(17)]],
    const constant ulong& k_offset [[buffer(18)]],
    const constant ulong& v_offset [[buffer(19)]],
    uint3 tgpos     [[threadgroup_position_in_grid]],
    uint3 groups    [[threadgroups_per_grid]],
    uint3 lid       [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const int t = int(tgpos.y);
  const int tid = int(lid.x);
  const int nkeys = index_keys(positions, t, ratio, score_stride);
  if (nkeys <= topk) return;
  const int run = (nkeys + int(groups.x) * kTileKeys - 1) / (int(groups.x) * kTileKeys) * kTileKeys;
  const int first = int(tgpos.x) * run;
  const int last = min(first + run, nkeys);
  if (first >= last) return;

  threadgroup float tile_parts[2 * kIndexSimds * kTileKeys];

  const int pages_first = int(kv_page_indptr[req_of_token[t]]);
  // The keys plane as the layout places it, in elements.
  key_pages = pie_kv_plane(key_pages, k_offset);
  const size_t k_page = k_page_stride / sizeof(bfloat);
  const int stride = max(ratio, 1);

  device float* frow = scores + size_t(t) * size_t(score_stride);
  const device bfloat* qi = idx_q + size_t(t) * size_t(H) * size_t(D);
  const device bfloat* wi = idx_w + size_t(t) * size_t(H);

  if (H <= kSmallHeads && D % (2 * kSmallLanes) == 0 && D <= kSmallMaxDim) {
    // A few heads cannot fill the lane-per-head layout below: at 4 heads, 60
    // of its 64 lanes idle and each of the others walks a whole dot product
    // alone. Here `kSmallLanes` lanes share one key, each holding a slice of
    // the width for every head, and fold the slices with shuffles.
    constexpr int kSlice = kSmallMaxDim / kSmallLanes;
    constexpr int kKeysPerPass = kIndexBlock / kSmallLanes;
    const int dpl = D / kSmallLanes;
    const int sub = int(simd_lane) % kSmallLanes;
    const int slot = tid / kSmallLanes;
    float qr[kSmallHeads][kSlice];
    float w[kSmallHeads];
    for (int h = 0; h < kSmallHeads; ++h) {
      for (int i = 0; i < kSlice; ++i) {
        qr[h][i] = (h < H && i < dpl)
                       ? float(qi[size_t(h) * size_t(D) + size_t(sub * dpl + i)])
                       : 0.0f;
      }
      w[h] = (h < H) ? ((has_weights != 0) ? float(wi[h]) : 1.0f) : 0.0f;
    }
    for (int j0 = first; j0 < last; j0 += kKeysPerPass) {
      const int j = j0 + slot;
      float part[kSmallHeads];
      for (int h = 0; h < kSmallHeads; ++h) part[h] = 0.0f;
      if (j < last) {
        const int cell = (j + 1) * stride - D / pitch;
        const uint page = kv_page_indices[pages_first + cell / page_size];
        const int off = cell % page_size;
        // Two bf16 a word: `dpl` is even and the row is D-aligned, so the
        // slice starts on a 4-byte boundary.
        const device uint* kw = (const device uint*)(
            pie_page(key_pages, page, k_page, sizeof(bfloat)) + size_t(off) * size_t(pitch) +
            size_t(sub * dpl));
        for (int i = 0; i < kSlice; i += 2) {
          if (i < dpl) {
            const uint bits = kw[i / 2];
            const float k0 = as_type<float>(bits << 16);
            const float k1 = as_type<float>(bits & 0xffff0000u);
            for (int h = 0; h < kSmallHeads; ++h) {
              part[h] = fma(qr[h][i], k0, fma(qr[h][i + 1], k1, part[h]));
            }
          }
        }
      }
      // Every lane folds, the tail's idle ones with zeros: a shuffle wants
      // the whole simdgroup.
      for (int h = 0; h < kSmallHeads; ++h) {
        for (int m = 1; m < kSmallLanes; m <<= 1) {
          part[h] += simd_shuffle_xor(part[h], ushort(m));
        }
      }
      if (j < last && sub == 0) {
        float acc = 0.0f;
        for (int h = 0; h < kSmallHeads; ++h) {
          acc += max(part[h], 0.0f) * w[h];
        }
        frow[j] = acc;
      }
    }
  } else {
    // Many heads: a simdgroup scores eight of them as 8x8 blocks, `kTileKeys`
    // keys a turn, every simdgroup the same keys; the eight simdgroups' parts
    // of a key are summed past the barrier, a key a lane.
    constexpr int kBlocks = kTileMaxDim / 8;
    constexpr int kTurnBlocks = kTileKeys / 8;
    // A lane holds row `fr`, columns `fc` and `fc + 1` of a block.
    const int fr = int((simd_lane >> 2) & 4) + int((simd_lane >> 1) & 3);
    const int fc = int((simd_lane >> 1) & 4) + int((simd_lane & 1) << 1);
    const int columns = D / 8;
    for (int h0 = 0; h0 < H; h0 += 8 * kIndexSimds) {
      const int h = h0 + int(simd_group) * 8 + fr;
      const float weight = (h < H) ? ((has_weights != 0) ? float(wi[h]) : 1.0f) : 0.0f;
      bfloat2 qh[kBlocks];
      for (int i = 0; i < kBlocks; ++i) {
        const device bfloat* at = qi + size_t(h) * size_t(D) + i * 8 + fc;
        qh[i] = (h < H && i < columns) ? bfloat2(at[0], at[1]) : bfloat2(0.0bf);
      }
      for (int j0 = first, turn = 0; j0 < last; j0 += kTileKeys, turn ^= 1) {
        threadgroup float* part = tile_parts + turn * kIndexSimds * kTileKeys;
        for (int t = 0; t < kTurnBlocks; ++t) {
          float2 dot = float2(0.0f);
          const device bfloat* k[2];
          bool2 held;
          for (int e = 0; e < 2; ++e) {
            const int j = j0 + t * 8 + fc + e;
            held[e] = j < last;
            const int cell = ((held[e] ? j : 0) + 1) * stride - D / pitch;
            const uint page = kv_page_indices[pages_first + cell / page_size];
            k[e] = pie_page(key_pages, page, k_page, sizeof(bfloat)) +
                   size_t(cell % page_size) * size_t(pitch) + fr;
          }
          for (int i = 0; i < kBlocks; ++i) {
            const bfloat2 kb =
                (i < columns) ? bfloat2(k[0][i * 8], k[1][i * 8]) : bfloat2(0.0bf);
            register_mma::mma(dot, qh[i], kb);
          }
          float2 sum = select(float2(0.0f), max(dot, 0.0f) * weight, held);
          for (ushort m = 2; m <= 16; m = (m == 4) ? 16 : m * 2) {
            sum += simd_shuffle_xor(sum, m);
          }
          if (fr == 0) {
            part[int(simd_group) * kTileKeys + t * 8 + fc] = sum.x;
            part[int(simd_group) * kTileKeys + t * 8 + fc + 1] = sum.y;
          }
        }
        // The other half of `tile_parts` is read out before this barrier, so
        // the next turn writes over it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int j = j0 + int(simd_lane);
        if (simd_group == 0 && j < last) {
          float total = 0.0f;
          for (int g = 0; g < kIndexSimds; ++g) {
            total += part[g * kTileKeys + int(simd_lane)];
          }
          frow[j] = (h0 == 0) ? total : frow[j] + total;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// A score's place in order as an unsigned word: greater scores, greater
// words; both zeros one word (they are equal), and an unordered score (NaN)
// 0, below every other, never taken.
inline uint index_rank(float score) {
  if (isnan(score)) return 0u;
  const uint bits = score == 0.0f ? 0u : as_type<uint>(score);
  return bits ^ ((bits >> 31) != 0 ? 0xffffffffu : 0x80000000u);
}

// `index_topk`'s pick over those scores: the budget's greatest, an equal score
// to the earlier key, their ids ascending and -1 past them.
[[kernel]] void index_pick(
    const device int* positions   [[buffer(0)]],
    const device float* scores    [[buffer(1)]],
    device int* selection         [[buffer(2)]],
    const constant int& score_stride [[buffer(3)]],
    const constant int& topk      [[buffer(4)]],
    const constant int& ratio     [[buffer(5)]],
    const constant int& sel_stride [[buffer(6)]],
    uint3 tgpos     [[threadgroup_position_in_grid]],
    uint3 lid       [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const int t = int(tgpos.y);
  const int tid = int(lid.x);
  device int* srow = selection + size_t(t) * size_t(sel_stride);
  const int nkeys = index_keys(positions, t, ratio, score_stride);

  // Every complete block is named, so there is nothing to rank: below the
  // budget this kernel is only the identity selection.
  if (nkeys <= topk) {
    for (int n = tid; n < topk; n += kIndexBlock) {
      srow[n] = (n < nkeys) ? n : -1;
    }
    return;
  }

  // The budget's last score, eight bits of its word a pass from the top: the
  // words that share the bits found so far are counted by their next eight.
  threadgroup atomic_uint bins[256];
  threadgroup uint found[2];
  const device float* frow = scores + size_t(t) * size_t(score_stride);
  uint word = 0;
  int room = topk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint above = (shift == 24) ? 0u : word >> (shift + 8);
    for (int j = tid; j < nkeys; j += kIndexBlock) {
      const uint key = index_rank(frow[j]);
      if (shift == 24 || (key >> (shift + 8)) == above) {
        atomic_fetch_add_explicit(&bins[(key >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
      // From the greatest bin down, thirty-two at a time.
      int left = room;
      uint bin = 0;
      for (int from = 255; from >= 0; from -= 32) {
        const int here =
            int(atomic_load_explicit(&bins[from - int(simd_lane)], memory_order_relaxed));
        const int through = simd_prefix_inclusive_sum(here);
        const int all = simd_sum(here);
        if (all >= left) {
          const int lane = int(simd_min((through >= left) ? simd_lane : 32u));
          left -= simd_shuffle(through - here, ushort(lane));
          bin = uint(from - lane);
          break;
        }
        left -= all;
      }
      if (simd_lane == 0) {
        found[0] = bin;
        found[1] = uint(left);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    word |= found[0] << shift;
    room = int(found[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // `room` of the scores equal to the last fit, the earliest. Each thread
  // takes a contiguous run of keys in order, so an exclusive prefix of the
  // counts puts every id where one thread walking them all would have.
  threadgroup int2 counts[kIndexSimds];
  const int order = int(simd_group) * 32 + int(simd_lane);
  const int chunk = (nkeys + kIndexBlock - 1) / kIndexBlock;
  const int b0 = min(order * chunk, nkeys);
  const int b1 = min(b0 + chunk, nkeys);
  int2 mine = int2(0);
  for (int j = b0; j < b1; ++j) {
    const uint key = index_rank(frow[j]);
    mine += int2(key > word, key == word && key != 0u);
  }
  int2 before = simd_prefix_exclusive_sum(mine);
  const int2 simd_total = simd_sum(mine);
  if (simd_lane == 0) counts[simd_group] = simd_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int2 all = int2(0);
  for (int g = 0; g < kIndexSimds; ++g) {
    if (g < int(simd_group)) before += counts[g];
    all += counts[g];
  }
  // Fewer keys than the budget are ordered where some are NaN.
  for (int at = tid; at < topk; at += kIndexBlock) {
    if (at >= all.x + min(all.y, room)) srow[at] = -1;
  }
  int n = before.x + min(before.y, room);
  int equal = before.y;
  for (int j = b0; j < b1; ++j) {
    const uint key = index_rank(frow[j]);
    if (key != 0u && (key > word || (key == word && equal++ < room))) srow[n++] = j;
  }
}

// A pooled ranking's blocks read back as the tokens each stands for, then the
// row's own open block's (`topk * ratio + ratio - 1` a row), with no gap
// between: a reader stops at the first -1. In place: the row's blocks lead it,
// and one thread walks it from its end, so each block is read before a token
// lands over it.
[[kernel]] void index_pool_tokens(
    device int* selection           [[buffer(0)]],
    const device int* positions     [[buffer(1)]],
    const constant int& rows        [[buffer(2)]],
    const constant int& topk        [[buffer(3)]],
    const constant int& ratio       [[buffer(4)]],
    uint t [[thread_position_in_grid]]) {
  if (int(t) >= rows) return;
  const int width = topk * ratio + ratio - 1;
  device int* row = selection + size_t(t) * size_t(width);
  const int q = positions[t];
  const int open_from = (q + 1) / ratio * ratio;
  int held = topk;
  while (held > 0 && row[held - 1] < 0) --held;
  for (int n = width - 1; n >= 0; --n) {
    const int at = open_from + (n - held * ratio);
    row[n] = (n < held * ratio) ? row[n / ratio] * ratio + n % ratio : (at <= q) ? at : -1;
  }
}

// A row's ranking of the blocks it sees, one per head (`attn.index_topk`
// scored `block_max`): a block scores the best `q_h.k` among its keys at or
// before the row; the row's own block is always kept, the other `topk - 1`
// are the best of the rest, and the run is written ascending, -1 past its end.
// Simdgroups score the blocks (a lane holds `D / 32` of each head's query);
// simdgroup `h` then ranks head `h`.
constant constexpr int kBlockMaxHeads = 8;
constant constexpr int kBlockMaxPer = 8;

[[kernel]] void index_topk_block_max_bfloat16(
    const device bfloat* idx_q         [[buffer(0)]],
    const device bfloat* key_pages     [[buffer(1)]],
    const device int* positions        [[buffer(2)]],
    const device int* req_of_token     [[buffer(3)]],
    const device uint* kv_page_indices [[buffer(4)]],
    const device uint* kv_page_indptr  [[buffer(5)]],
    device float* scores               [[buffer(6)]],
    device int* selection              [[buffer(7)]],
    const constant int& H              [[buffer(8)]],
    const constant int& D              [[buffer(9)]],
    const constant int& page_size      [[buffer(10)]],
    const constant int& slab_stride    [[buffer(11)]],
    const constant int& score_stride   [[buffer(12)]],
    const constant int& topk           [[buffer(13)]],
    const constant int& block          [[buffer(14)]],
    const constant ulong& k_page_stride [[buffer(15)]],
    const constant ulong& v_page_stride [[buffer(16)]],
    const constant ulong& k_offset [[buffer(17)]],
    const constant ulong& v_offset [[buffer(18)]],
    uint3 tgpos     [[threadgroup_position_in_grid]],
    uint3 lid       [[thread_position_in_threadgroup]],
    uint simd_lane  [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr float NEG_INF = -INFINITY;
  const int t = int(tgpos.y);
  const int tid = int(lid.x);
  const int lane = int(simd_lane);
  const int warp = int(simd_group);
  device int* srow = selection + size_t(t) * size_t(H) * size_t(topk);

  const int abs_q = positions[t];
  if (abs_q < 0) {
    for (int n = tid; n < H * topk; n += kIndexBlock) srow[n] = -1;
    return;
  }
  int nb = abs_q / block + 1;
  if (nb > score_stride) nb = score_stride;
  if (nb <= topk) {
    for (int n = tid; n < H * topk; n += kIndexBlock) {
      const int at = n % topk;
      srow[n] = (at < nb) ? at : -1;
    }
    return;
  }

  const int r = req_of_token[t];
  const int pages_first = int(kv_page_indptr[r]);
  const int per = D / 32;
  float qreg[kBlockMaxHeads][kBlockMaxPer];
  const device bfloat* qi = idx_q + size_t(t) * size_t(H) * size_t(D);
  for (int h = 0; h < H; ++h) {
    for (int i = 0; i < per; ++i) qreg[h][i] = float(qi[h * D + lane + i * 32]);
  }

  device float* frow = scores + size_t(t) * size_t(slab_stride);
  for (int b = warp; b < nb; b += kIndexSimds) {
    float best[kBlockMaxHeads];
    for (int h = 0; h < H; ++h) best[h] = NEG_INF;
    const int lo = b * block;
    const int hi = min(lo + block, abs_q + 1);
    for (int j = lo; j < hi; ++j) {
      const uint page = kv_page_indices[pages_first + j / page_size];
      const device bfloat* kj = pie_page(pie_kv_plane(key_pages, k_offset), page,
                                         k_page_stride / sizeof(bfloat), sizeof(bfloat)) +
                                size_t(j % page_size) * size_t(D);
      float kv[kBlockMaxPer];
      for (int i = 0; i < per; ++i) kv[i] = float(kj[lane + i * 32]);
      for (int h = 0; h < H; ++h) {
        float pd = 0.0f;
        for (int i = 0; i < per; ++i) pd += qreg[h][i] * kv[i];
        best[h] = max(best[h], simd_sum(pd));
      }
    }
    if (lane == 0) {
      for (int h = 0; h < H; ++h) frow[h * score_stride + b] = best[h];
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  for (int h = warp; h < H; h += kIndexSimds) {
    device float* hrow = frow + h * score_stride;
    device int* out = srow + h * topk;
    const int own = nb - 1;
    if (lane == 0) hrow[own] = NEG_INF;
    simdgroup_barrier(mem_flags::mem_device);
    int picked = 0;
    for (int n = 0; n < topk - 1; ++n) {
      float v = NEG_INF;
      int at = nb;
      for (int b = lane; b < nb; b += 32) {
        const float s = hrow[b];
        if (s > v || (s == v && b < at && s > NEG_INF)) { v = s; at = b; }
      }
      for (ushort sh = 16; sh > 0; sh >>= 1) {
        const float ov = simd_shuffle_xor(v, sh);
        const int oa = simd_shuffle_xor(at, sh);
        if (ov > v || (ov == v && oa < at)) { v = ov; at = oa; }
      }
      if (at >= nb) break;
      if (lane == 0) {
        out[picked] = at;
        hrow[at] = NEG_INF;
      }
      ++picked;
      simdgroup_barrier(mem_flags::mem_device);
    }
    if (lane == 0) {
      out[picked++] = own;
      for (int a = 1; a < picked; ++a) {
        const int key = out[a];
        int c = a - 1;
        while (c >= 0 && out[c] > key) { out[c + 1] = out[c]; --c; }
        out[c + 1] = key;
      }
      for (int n = picked; n < topk; ++n) out[n] = -1;
    }
  }
}
