#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

#include "../prim/kv_page.h"

// The head width of a launch no kernel is stamped at: the next stamp up runs
// it, its rows this wide and every element past it zero. Undefined, a head is
// its stamp's width.
constant uint sdpa_fc_head [[function_constant(14)]];
constant bool sdpa_narrow = is_function_constant_defined(sdpa_fc_head);
template <int D> METAL_FUNC size_t sdpa_head() {
  return sdpa_narrow ? size_t(sdpa_fc_head) : size_t(D);
}
METAL_FUNC bool sdpa_in_head(uint element) {
  return !sdpa_narrow || element < sdpa_fc_head;
}

METAL_FUNC void sdpa_online_update(
    float score, thread float& max_score, thread float& sum_exp_score,
    thread float& history_scale, thread float& score_scale) {
  const float new_max = max(max_score, score);
  history_scale = fast::exp(max_score - new_max);
  score_scale = fast::exp(score - new_max);
  max_score = new_max;
  sum_exp_score = sum_exp_score * history_scale + score_scale;
}

METAL_FUNC float sdpa_merge_sink(
    float sink, float reference_max, thread float& sum_exp_score) {
  const float merged_max = max(reference_max, sink);
  const float output_scale = fast::exp(reference_max - merged_max);
  sum_exp_score =
      sum_exp_score * output_scale + fast::exp(sink - merged_max);
  return output_scale;
}

METAL_FUNC float sdpa_lse_base2(float max_score, float sum_exp_score) {
  constexpr float kLog2E = 1.44269504088896340736f;
  return sum_exp_score > 0.0f ? (max_score * kLog2E + log2(sum_exp_score))
                              : -INFINITY;
}

// C2c-1 — the packed 4-bit KV read layout, mirrored from the C2b write path and
// the C2a codec. One whole kv head is an N-element block (N == head_dim) stored
// in N/2 + 2 bytes: N/2 nibble bytes then a little-endian fp16 scale. The block
// size is a PARAMETER (pie serves many head_dims); it is derived from the read
// kernel's template D, so `nib_bytes = D/2` and `block_bytes = D/2 + 2` (130 at
// D = 256, 66 at D = 128). A slot's heads are contiguous, so the block base (in
// BYTES) is
//   (slot * n_kv_heads + kv_head) * (D/2 + 2).
// Nibbles are offset-binary: the stored nibble is q + 8, the low nibble of byte
// b is element 2*b (even), the high nibble is element 2*b+1 (odd); dequant is
// q * scale. K and V are separate planes, each carrying its own per-block scale.

// Bytes per packed head at width D: N/2 nibble bytes + one inline fp16 scale.
template <int D> constexpr uint sdpa_kv_u4_bytes() { return uint(D) / 2u + 2u; }

// The block's inline fp16 scale (bytes [nib_bytes, nib_bytes+2), little-endian).
METAL_FUNC float sdpa_kv_u4_scale(const device uchar* block, uint nib_bytes) {
  const ushort bits =
      ushort(block[nib_bytes]) | (ushort(block[nib_bytes + 1]) << 8);
  return float(as_type<half>(bits));
}

// Dequantize this lane's `count` contiguous elements starting at `first` out of
// one packed block, into `dst`: dst[j] = (nibble(first+j) - 8) * scale. `first`
// is even (each lane owns a whole-byte-aligned slice), so element parity follows
// the element index directly.
METAL_FUNC void sdpa_kv_u4_lane(
    const device uchar* block, uint first, int count, float scale,
    thread float* dst) {
  for (int j = 0; j < count; j++) {
    const uint e = first + uint(j);
    const uchar byte = block[e >> 1];
    const int nib = (e & 1u) ? int((byte >> 4) & 0xf) : int(byte & 0xf);
    dst[j] = float(nib - 8) * scale;
  }
}

template <
    typename T,
    int D,
    int V,
    bool WITH_SINK,
    bool WITH_LSE,
    int PAGE_SIZE,
    bool FAST_FULL,
    int BN,
    bool SELECTED = false,
    bool PACKED = false,
    bool REL = false,
    typename S = T>
inline void sdpa_paged_decode_body(
    const device T* queries,
    const device T* k_pages,
    const device T* v_pages,
    device T* out,
    const int gqa_factor,
    const device int* position_ids,
    const device int* req_of_token,
    const device uint* kv_page_indices,
    const device uint* kv_page_indptr,
    const int page_size,
    const pie_kv_layout kv,
    const int n_kv_heads,
    const float scale,
    const device uchar* attention_mask,
    const uint attention_mask_stride,
    const device uint* attention_mask_enabled,
    const int window,
    const device S* sinks,
    device float* lse,
    threadgroup float* outputs,
    threadgroup float* max_scores,
    threadgroup float* sum_exp_scores,
    threadgroup float* factors,
    threadgroup float* final_sum,
    const device int* selection,
    const int top_k,
    const int ratio,
    uint3 tid,
    uint3 tpg,
    uint simd_gid,
    uint simd_lid,
    // With `REL` (Inkling's): each row's relative bias, `extent` a head
    // (`[rows, heads * extent]` f32), added to a score at its key's distance
    // below `extent`; the biased score times `1 + log_alpha · ln(n /
    // log_floor)` past `log_floor` keys (`n` the row's position + 1).
    const device float* rel_bias = nullptr,
    const int rel_extent = 0,
    const float log_floor = 0.0f,
    const float log_alpha = 0.0f) {
  static_assert(
      !(WITH_SINK && WITH_LSE),
      "a folded sink and a published lse are two readings of one denominator");
  static_assert(
      !(SELECTED && (WITH_SINK || WITH_LSE)),
      "the selected reader publishes neither a sink nor an lse");
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr float NEG_INF = -3.0e38f;

  // The pool's planes as the layout places them: each page `k_page`
  // (`v_page`) apart, a token's row `k_row` (`v_row`) wide, in the plane's
  // own units (bytes of a packed plane, elements else).
  k_pages = pie_kv_plane(k_pages, kv.k_offset);
  v_pages = pie_kv_plane(v_pages, kv.v_offset);
  constexpr size_t kv_unit = PACKED ? 1 : sizeof(T);
  const size_t kv_head_width = PACKED ? size_t(sdpa_kv_u4_bytes<D>()) : sdpa_head<D>();
  // A page and a row are each under 4 GiB: a cell is a 32x32 -> 64-bit
  // product (the page's start) plus a 32-bit offset into the page, not a
  // 64-bit product a token.
  const uint k_page = uint((pie_fc_pages ? pie_fc_k_page : kv.k_page) / kv_unit);
  const uint v_page = uint((pie_fc_pages ? pie_fc_v_page : kv.v_page) / kv_unit);
  const uint k_row = uint(n_kv_heads) * uint(kv_head_width);
  const uint v_row = k_row;

  typedef float U;
  thread U q[qk_per_thread];
  thread U k[qk_per_thread];
  thread U v[v_per_thread];
  thread U o[v_per_thread];

  const int q_batch_head_idx = tid.x;
  const int row              = tid.y;
  const int kv_head_idx      = q_batch_head_idx / gqa_factor;
  const int n_q_heads        = int(tpg.x);

  const int r          = req_of_token[row];
  const int q_pos      = position_ids[row];

  // A reader stating no mask plane (nil) reads every key of its window.
  const int mask_word  = (FAST_FULL || attention_mask_enabled == nullptr)
      ? 0 : int((attention_mask_enabled[row] & 3u));
  const bool wide      = window < 0 || mask_word == 2;
  const int  extent    = pie_window_extent(window);
  const int kv_start   =
      FAST_FULL ? 0 : ((extent > 0 && q_pos >= extent) ? (q_pos - extent + 1) : 0);
  const int page_base  = int(kv_page_indptr[r]);

  queries += (size_t(row) * n_q_heads + q_batch_head_idx) * sdpa_head<D>() + simd_lid * qk_per_thread;
  out     += (size_t(row) * n_q_heads + q_batch_head_idx) * sdpa_head<V>();
  if constexpr (BN == 32) out += simd_gid * v_per_thread;

  const uint qk_at = simd_lid * qk_per_thread;
  const uint v_at = simd_lid * v_per_thread;
  for (int i = 0; i < qk_per_thread; i++)
    q[i] = sdpa_in_head(qk_at + i) ? static_cast<U>(scale) * queries[i] : U(0);
  for (int i = 0; i < v_per_thread; i++) o[i] = 0;

  U rel_tau = 1;
  const device float* rel_row = rel_bias;
  if constexpr (REL) {
    const float ratio = float(q_pos + 1) / log_floor;
    if (log_alpha != 0.0f && log_floor > 0.0f && ratio > 1.0f) {
      rel_tau = 1.0f + log_alpha * metal::precise::log(ratio);
    }
    rel_row = rel_bias + (size_t(row) * size_t(n_q_heads) + size_t(q_batch_head_idx)) * size_t(rel_extent);
  }

  U max_score = NEG_INF;
  U sum_exp_score = 0;

  const bool masked = mask_word != 0;

  auto absorb = [&](uint page, uint off, int kp) {
    const size_t kcell = off * k_row;
    const size_t vcell = off * v_row;
    if constexpr (PACKED) {
      // Byte-index the lane's slice of the packed 130-byte block: read the K and
      // V per-block fp16 scales once, then dequantize this lane's own elements
      // (offset-binary q = nibble - 8, dequant = q * scale). Same math as the
      // bf16 branch below, only the source is the packed cache, not bf16 pages.
      static_assert(
          D == V && (D % 2 == 0),
          "the packed 4-bit KV decode reads whole even-width heads (block == head_dim)");
      constexpr uint nib = uint(D) / 2u;
      constexpr uint blk_bytes = sdpa_kv_u4_bytes<D>();
      const device uchar* kblk = pie_page((const device uchar*)k_pages, page, k_page, kv_unit) +
                                 kcell + size_t(kv_head_idx) * blk_bytes;
      const device uchar* vblk = pie_page((const device uchar*)v_pages, page, v_page, kv_unit) +
                                 vcell + size_t(kv_head_idx) * blk_bytes;
      sdpa_kv_u4_lane(kblk, simd_lid * qk_per_thread, qk_per_thread,
                      sdpa_kv_u4_scale(kblk, nib), k);
      sdpa_kv_u4_lane(vblk, simd_lid * v_per_thread, v_per_thread,
                      sdpa_kv_u4_scale(vblk, nib), v);
    } else {
      const device T* kptr = pie_page(k_pages, page, k_page, kv_unit) + kcell +
                             size_t(kv_head_idx) * sdpa_head<D>() + qk_at;
      const device T* vptr = pie_page(v_pages, page, v_page, kv_unit) + vcell +
                             size_t(kv_head_idx) * sdpa_head<V>() + v_at;
      for (int j = 0; j < qk_per_thread; j++) k[j] = sdpa_in_head(qk_at + j) ? U(kptr[j]) : U(0);
      for (int j = 0; j < v_per_thread; j++) v[j] = sdpa_in_head(v_at + j) ? U(vptr[j]) : U(0);
    }
    U score = 0;
    for (int j = 0; j < qk_per_thread; j++) score += q[j] * k[j];
    score = simd_sum(score);
    if constexpr (REL) {
      const int d = q_pos - kp;
      if (d >= 0 && d < rel_extent) score += rel_row[d];
      score *= rel_tau;
    }
    U factor, exp_score;
    sdpa_online_update(score, max_score, sum_exp_score, factor, exp_score);
    for (int j = 0; j < v_per_thread; j++) o[j] = o[j] * factor + exp_score * v[j];
  };

  auto attends = [&](int kp) {
    if constexpr (FAST_FULL) {
      return true;
    } else {
      return !masked ||
          pie_mask_admits(attention_mask, attention_mask_stride,
                          attention_mask_enabled[row] >> 2, uint(row), uint(kp));
    }
  };

  const int stride = PAGE_SIZE == 0 ? page_size : PAGE_SIZE;

  const int last_kp = wide
      ? pie_window_last(window, q_pos, int(kv_page_indptr[r + 1] - uint(page_base)) * stride - 1)
      : q_pos;
  const int first_page = kv_start / stride;
  const int last_page = last_kp / stride;

  if constexpr (SELECTED) {
    // `attends` reads the user mask only: the dense walks take causality from
    // `last_kp`, which this one replaces, so it carries its own guards. A block
    // below `nblocks` holds only cells below `nblocks * ratio <= q_pos + 1`, so
    // rejecting the block is the whole causal test. `index_topk` names blocks
    // ascending and pads with -1, which is what bounds the walk at `blocks`.
    const int j_end = q_pos + 1;
    const int nblocks = j_end / ratio;
    const int blocks = min(top_k, nblocks);
    const device int* srow = selection + size_t(row) * size_t(top_k);
    const int steps = blocks * ratio;
    for (int n = int(simd_gid); n < steps; n += BN) {
      const int c = srow[n / ratio];
      if (c < 0 || c >= nblocks) continue;
      const int kp = c * ratio + (n % ratio);
      if (attends(kp)) absorb(kv_page_indices[page_base + kp / stride], uint(kp % stride), kp);
    }
    // The open block the selection cannot name: its cells are never complete.
    for (int kp = nblocks * ratio + int(simd_gid); kp < j_end; kp += BN) {
      if (attends(kp)) absorb(kv_page_indices[page_base + kp / stride], uint(kp % stride), kp);
    }
  } else if (last_page - first_page + 1 >= BN) {
    for (int pix = first_page + simd_gid; pix <= last_page; pix += BN) {
      const uint page = kv_page_indices[page_base + pix];
      const int lo = max(kv_start, pix * stride);
      const int hi = min(last_kp, pix * stride + stride - 1);
      for (int kp = lo; kp <= hi; ++kp) {
        if (attends(kp)) absorb(page, uint(kp - pix * stride), kp);
      }
    }
  } else {
    int fast_page_ix = 0;
    int fast_page_off = simd_gid;
    for (int kp = kv_start + simd_gid; kp <= last_kp; kp += BN) {

      uint page, off;
      if constexpr (PAGE_SIZE == 32 && FAST_FULL) {
        page = kv_page_indices[page_base + fast_page_ix];
        off = uint(fast_page_off);
        fast_page_off += BN;
        if (fast_page_off >= 32) {
          fast_page_off -= 32;
          ++fast_page_ix;
        }
      } else {
        const int page_ix = PAGE_SIZE == 32 ? (kp >> 5) : (kp / page_size);
        const int page_off = PAGE_SIZE == 32 ? (kp & 31) : (kp % page_size);
        page = kv_page_indices[page_base + page_ix];
        off = uint(page_off);
      }
      if (attends(kp)) absorb(page, off, kp);
    }
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (BN == 32) {
    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

    if constexpr (WITH_LSE) {
      if (simd_gid == 0 && simd_lid == 0) {
        lse[size_t(row) * size_t(n_q_heads) + size_t(q_batch_head_idx)] =
            sdpa_lse_base2(new_max, sum_exp_score);
      }
    }

    U orescale = 1;
    if (WITH_SINK) {
      const U sink = static_cast<U>(sinks[tid.x]);
      orescale = sdpa_merge_sink(sink, new_max, sum_exp_score);
    }

    for (int i = 0; i < v_per_thread; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor) * orescale;
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0)
      for (int i = 0; i < v_per_thread; i++)
        if (sdpa_in_head(simd_gid * v_per_thread + i)) out[i] = static_cast<T>(o[i]);
  } else {
    if (simd_gid == 0) {
      const U lane_max = simd_lid < BN ? max_scores[simd_lid] : NEG_INF;
      U new_max = simd_max(lane_max);
      U factor = simd_lid < BN ? fast::exp(lane_max - new_max) : 0;
      U total = simd_sum(
          simd_lid < BN ? sum_exp_scores[simd_lid] * factor : U(0));
      if (simd_lid < BN) factors[simd_lid] = factor;
      if (simd_lid == 0) {

        if constexpr (WITH_LSE) {
          lse[size_t(row) * size_t(n_q_heads) + size_t(q_batch_head_idx)] =
              sdpa_lse_base2(new_max, total);
        }
        if (WITH_SINK) {
          const U sink = static_cast<U>(sinks[tid.x]);
          const U rescale = sdpa_merge_sink(sink, new_max, total);
          for (int s = 0; s < BN; ++s) factors[s] *= rescale;
        }
        final_sum[0] = total;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < v_per_thread; ++i) {
      outputs[simd_gid * BD + simd_lid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_gid == 0) {
        U acc = 0;
        for (int s = 0; s < BN; ++s)
          acc += outputs[s * BD + simd_lid] * factors[s];
        const U denom = final_sum[0];
        if (sdpa_in_head(v_at + i))
          out[v_at + i] = static_cast<T>(denom == 0 ? acc : acc / denom);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <int BN> constexpr int sdpa_decode_outputs() { return BN * 32; }

template <
    typename T,
    int D,
    int V = D,
    bool WITH_SINK = false,
    int PAGE_SIZE = 0,
    bool FAST_FULL = false,
    int BN = 32>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_decode(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant ulong& k_page_stride [[buffer(17)]],
    const constant ulong& v_page_stride [[buffer(18)]],
    const constant ulong& k_offset [[buffer(19)]],
    const constant ulong& v_offset [[buffer(20)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  threadgroup float outputs[sdpa_decode_outputs<BN>()];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];
  threadgroup float factors[BN];
  threadgroup float final_sum[1];
  sdpa_paged_decode_body<T, D, V, WITH_SINK, false, PAGE_SIZE, FAST_FULL, BN>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, nullptr, outputs, max_scores, sum_exp_scores, factors,
      final_sum, nullptr, 0, 1, tid, tpg, simd_gid, simd_lid);
}

// DeepSeek's window attention with its sinks folded in (`attn.window_sink`):
// each row reads the `window` keys of its lane that end at `positions[row]`
// (a DSpark block's rows each at the block's last), whatever its own
// position, its sink (`S`, one a head) in the denominator. No mask.
template <typename T, int D, typename S>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_window_sink(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const constant int& window              [[buffer(12)]],
    const device S* sinks                   [[buffer(13)]],
    const constant ulong& k_page_stride [[buffer(14)]],
    const constant ulong& v_page_stride [[buffer(15)]],
    const constant ulong& k_offset [[buffer(16)]],
    const constant ulong& v_offset [[buffer(17)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  threadgroup float outputs[sdpa_decode_outputs<32>()];
  threadgroup float max_scores[32];
  threadgroup float sum_exp_scores[32];
  threadgroup float factors[32];
  threadgroup float final_sum[1];
  if (req_of_token[tid.y] < 0 || position_ids[tid.y] < 0) return;
  sdpa_paged_decode_body<T, D, D, true, false, 0, false, 32, false, false, false, S>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      nullptr, 0, nullptr, window,
      sinks, nullptr, outputs, max_scores, sum_exp_scores, factors,
      final_sum, nullptr, 0, 1, tid, tpg, simd_gid, simd_lid);
}

template [[host_name("sdpa_paged_window_sink_bfloat16_f32_d_512")]] [[kernel]] void
sdpa_paged_window_sink<bfloat, 512, float>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    const constant int&, const device int*, const device int*, const device uint*,
    const device uint*, const constant int&, const constant int&, const constant float&,
    const constant int&, const device float*, PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);
template [[host_name("sdpa_paged_window_sink_bfloat16_d_512")]] [[kernel]] void
sdpa_paged_window_sink<bfloat, 512, bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    const constant int&, const device int*, const device int*, const device uint*,
    const device uint*, const constant int&, const constant int&, const constant float&,
    const constant int&, const device bfloat*, PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

template <typename T, int D, int V = D>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_selected(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const device int* selection                [[buffer(17)]],
    const constant int& top_k                  [[buffer(18)]],
    const constant int& ratio                  [[buffer(19)]],
    const constant int& per_head               [[buffer(20)]],
    const constant ulong& k_page_stride [[buffer(21)]],
    const constant ulong& v_page_stride [[buffer(22)]],
    const constant ulong& k_offset [[buffer(23)]],
    const constant ulong& v_offset [[buffer(24)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  threadgroup float outputs[sdpa_decode_outputs<BN>()];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];
  threadgroup float factors[BN];
  threadgroup float final_sum[1];
  // One run per kv head (`n_kv_heads` runs a row): the body walks
  // `selection + row * top_k`, so the row's own head's run is moved there.
  if (per_head != 0) {
    selection += (size_t(tid.y) * size_t(n_kv_heads - 1) + size_t(int(tid.x) / gqa_factor)) *
                 size_t(top_k);
  }
  sdpa_paged_decode_body<T, D, V, false, false, 0, false, BN, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, nullptr, outputs, max_scores, sum_exp_scores, factors, final_sum,
      selection, top_k, ratio, tid, tpg, simd_gid, simd_lid);
}

// C2c-1 — the DECODE read over a PACKED 4-bit KV cache. Identical attention math
// and identical kernel signature to `sdpa_paged_decode` (BN = 32, no sink, no
// lse, dynamic page size); the K/V pages are the packed KvU4 cache (uchar blocks
// bound through the same buffers) and the body dequantizes each lane's slice
// per (PACKED = true). Only the d = 256 head is stamped — a packed head is a
// whole 256-block, and the host refuses any other width.
template <typename T, int D, int V = D>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_decode_kv_u4(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant ulong& k_page_stride [[buffer(17)]],
    const constant ulong& v_page_stride [[buffer(18)]],
    const constant ulong& k_offset [[buffer(19)]],
    const constant ulong& v_offset [[buffer(20)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  threadgroup float outputs[sdpa_decode_outputs<BN>()];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];
  threadgroup float factors[BN];
  threadgroup float final_sum[1];
  sdpa_paged_decode_body<T, D, V, false, false, 0, false, BN, false, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, nullptr, outputs, max_scores, sum_exp_scores, factors,
      final_sum, nullptr, 0, 1, tid, tpg, simd_gid, simd_lid);
}

template <typename T, int D, int V = D>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_decode_lse(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    device float* lse                          [[buffer(17)]],
    const constant ulong& k_page_stride [[buffer(18)]],
    const constant ulong& v_page_stride [[buffer(19)]],
    const constant ulong& k_offset [[buffer(20)]],
    const constant ulong& v_offset [[buffer(21)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  threadgroup float outputs[sdpa_decode_outputs<BN>()];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];
  threadgroup float factors[BN];
  threadgroup float final_sum[1];
  sdpa_paged_decode_body<T, D, V, false, true, 0, false, BN>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, lse, outputs, max_scores, sum_exp_scores, factors, final_sum,
      nullptr, 0, 1, tid, tpg, simd_gid, simd_lid);
}

// `sdpa_paged_decode_lse` with Inkling's relative bias and log scale
// (`sdpa_paged_decode_body`'s `REL`); without `LSE` (Inkling 1's, which
// folds no sink) the log-sum-exp is not landed and `lse` is not read.
template <typename T, int D, int V = D, bool LSE = true>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_decode_rel(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    device float* lse                          [[buffer(17)]],
    const constant ulong& k_page_stride [[buffer(18)]],
    const constant ulong& v_page_stride [[buffer(19)]],
    const constant ulong& k_offset [[buffer(20)]],
    const constant ulong& v_offset [[buffer(21)]],
    const device float* rel_bias  [[buffer(22)]],
    const constant int& rel_extent [[buffer(23)]],
    const constant float& log_floor [[buffer(24)]],
    const constant float& log_alpha [[buffer(25)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  threadgroup float outputs[sdpa_decode_outputs<BN>()];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];
  threadgroup float factors[BN];
  threadgroup float final_sum[1];
  sdpa_paged_decode_body<T, D, V, false, LSE, 0, false, BN, false, false, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, lse, outputs, max_scores, sum_exp_scores, factors, final_sum,
      nullptr, 0, 1, tid, tpg, simd_gid, simd_lid, rel_bias, rel_extent, log_floor, log_alpha);
}

constant constexpr int kSdpaQT = 32;
template <int D> constexpr int sdpa_kt() { return 4096 / D; }
template <int D, bool KPL> constexpr int sdpa_kq() { return KPL ? kSdpaQT * D : 1; }
template <int D, bool KPL> constexpr int sdpa_kp_tile() {
  return KPL ? kSdpaQT * sdpa_kt<D>() : 1;
}

template <int D, bool KPL> constexpr int sdpa_kstride() { return KPL ? D + 2 : D; }

template <
    typename T,
    int D,
    int V,
    bool WITH_SINK,
    bool KEY_PER_LANE,
    bool WITH_LSE,
    bool PACKED = false,
    bool BOUNDED = false>
inline void sdpa_paged_tiled_body(
    const device T* queries,
    const device T* k_pages,
    const device T* v_pages,
    device T* out,
    const int gqa_factor,
    const device int* position_ids,
    const device int* req_of_token,
    const device uint* kv_page_indices,
    const device uint* kv_page_indptr,
    const int page_size,
    const pie_kv_layout kv,
    const int n_kv_heads,
    const float scale,
    const device uchar* attention_mask,
    const uint attention_mask_stride,
    const device uint* attention_mask_enabled,
    const int window,
    const device T* sinks,
    device float* lse,
    // BOUNDED: each row's first key (null: none) and its last, outright (a
    // null or a row's -1: its own).
    const device int* floors,
    const device int* ceilings,
    const int n_rows,
    const int q_row_pitch,
    const int o_row_pitch,
    threadgroup T* ktile,
    threadgroup T* vtile,
    threadgroup T* qtile,
    threadgroup float* ptile,
    threadgroup ulong* cells,
    uint3 tid,
    uint3 tpg,
    uint simd_gid,
    uint simd_lid) {

  static_assert(V == D, "the tiled path stages one shape for K and V");

  // The pool's planes as the layout places them: each page `k_page`
  // (`v_page`) apart, a token's row `k_row` (`v_row`) wide, in the plane's
  // own units (bytes of a packed plane, elements else).
  k_pages = pie_kv_plane(k_pages, kv.k_offset);
  v_pages = pie_kv_plane(v_pages, kv.v_offset);
  constexpr size_t kv_unit = PACKED ? 1 : sizeof(T);
  const size_t kv_head_width = PACKED ? size_t(sdpa_kv_u4_bytes<D>()) : sdpa_head<D>();
  const size_t k_page = size_t(kv.k_page) / kv_unit;
  const size_t v_page = size_t(kv.v_page) / kv_unit;
  const size_t k_row = size_t(n_kv_heads) * kv_head_width;
  const size_t v_row = k_row;
  static_assert(
      !(WITH_SINK && WITH_LSE),
      "a folded sink and a published lse are two readings of one denominator");

  constexpr int QT = 32;
  constexpr int KT = 4096 / D;
  constexpr int per_lane = D / 32;
  constexpr float NEG_INF = -3.0e38f;
  typedef float U;

  constexpr int kstride = KEY_PER_LANE ? D + 2 : D;
  constexpr int kcols = KEY_PER_LANE ? (KT + 31) / 32 : 1;

  const int q_head    = int(tid.x);
  const int n_q_heads = int(tpg.x);
  const int kv_head   = q_head / gqa_factor;
  const int row_lo    = int(tid.y) * QT;
  const int row       = row_lo + int(simd_gid);
  const bool live     = row < n_rows;
  const uint lid      = simd_gid * 32u + simd_lid;

  const uint lane_at  = simd_lid * per_lane;

  thread U q[per_lane];
  thread U o[per_lane];
  for (int i = 0; i < per_lane; i++) o[i] = 0;
  if (live) {
    const device T* qp =
        queries + (q_row_pitch > 0 ? size_t(row) * size_t(q_row_pitch)
                                  : size_t(row) * size_t(n_q_heads) * sdpa_head<D>()) +
        size_t(q_head) * sdpa_head<D>() + simd_lid * per_lane;
    for (int i = 0; i < per_lane; i++)
      q[i] = sdpa_in_head(lane_at + i) ? static_cast<U>(scale) * static_cast<U>(qp[i]) : U(0);

    if (KEY_PER_LANE) {
      for (int i = 0; i < per_lane; i++)
        qtile[simd_gid * D + lane_at + i] = sdpa_in_head(lane_at + i) ? qp[i] : T(0);
    }
  } else {
    for (int i = 0; i < per_lane; i++) q[i] = 0;
    if (KEY_PER_LANE) {
      for (int i = 0; i < per_lane; i++)
        qtile[simd_gid * D + simd_lid * per_lane + i] = T(0);
    }
  }

  const int q_pos     = live ? position_ids[row] : 0;

  const int mask_word = live ? int((attention_mask_enabled[row] & 3u)) : 0;
  const bool wide     = window < 0 || mask_word == 2;
  const int  extent   = pie_window_extent(window);
  int my_start        = (extent > 0 && q_pos >= extent) ? (q_pos - extent + 1) : 0;
  const bool masked   = mask_word != 0;
  int q_last          = q_pos;
  if constexpr (BOUNDED) {
    if (live && floors) my_start = max(my_start, floors[row]);
    if (live && ceilings && ceilings[row] >= 0) q_last = ceilings[row];
  }

  U max_score = NEG_INF;
  U sum_exp_score = 0;

  int sub = 0;
  while (sub < QT && row_lo + sub < n_rows) {
    const int r = req_of_token[row_lo + sub];
    int sub_hi = sub + 1;
    while (sub_hi < QT && row_lo + sub_hi < n_rows && req_of_token[row_lo + sub_hi] == r) sub_hi++;

    bool wide_here = window < 0;
    const int extent_here = pie_window_extent(window);
    int kp_hi = 0;
    int kp_lo = 0x7fffffff;
    for (int i = sub; i < sub_hi; i++) {
      const int p = position_ids[row_lo + i];
      int first = (extent_here > 0 && p >= extent_here) ? (p - extent_here + 1) : 0;
      int last = p;
      if constexpr (BOUNDED) {
        if (floors) first = max(first, floors[row_lo + i]);
        if (ceilings && ceilings[row_lo + i] >= 0) last = ceilings[row_lo + i];
      }
      kp_hi = max(kp_hi, last);
      kp_lo = min(kp_lo, first);
      wide_here = wide_here || (attention_mask_enabled[row_lo + i] & 3u) == 2;
    }
    const int page_base = int(kv_page_indptr[r]);
    if (wide_here) {
      // (the group's last position bounds every row's keys)
      kp_hi = pie_window_last(window, kp_hi, int(kv_page_indptr[r + 1] - uint(page_base)) * page_size - 1);
    }
    const bool mine = live && int(simd_gid) >= sub && int(simd_gid) < sub_hi;

    for (int base = kp_lo; base <= kp_hi; base += KT) {
      const int cnt = min(KT, kp_hi + 1 - base);

      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Each staged token's place in the K and V planes (its head's first
      // unit), found once a token rather than once an element: the page
      // lookup, the division by the page size and the 64-bit strides stay
      // out of the element loop.
      if (int(lid) < cnt) {
        const int kp = base + int(lid);
        const uint page = uint(kv_page_indices[page_base + kp / page_size]);
        const ulong off = ulong(kp % page_size);
        const ulong k_at = off * k_row + ulong(kv_head) * kv_head_width;
        const ulong v_at = off * v_row + ulong(kv_head) * kv_head_width;
        if constexpr (PACKED) {
          cells[lid] = pie_page_word((const device uchar*)k_pages, page, k_page, kv_unit, k_at);
          cells[KT + lid] = pie_page_word((const device uchar*)v_pages, page, v_page, kv_unit, v_at);
        } else {
          cells[lid] = pie_page_word(k_pages, page, k_page, kv_unit, k_at);
          cells[KT + lid] = pie_page_word(v_pages, page, v_page, kv_unit, v_at);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int e = int(lid); e < cnt * D; e += 1024) {
        const int kk = e / D;
        const int d  = e - kk * D;
        const size_t kcell = cells[kk];
        const size_t vcell = cells[KT + kk];
        if constexpr (PACKED) {
          // C2c-2 — the packed 4-bit KV staging load. This lane stages element
          // `d` of the block for cached token `kk`: byte-index the token's
          // 130-byte block (nibbles + inline fp16 scale), read the block scale,
          // and unpack the one element (offset-binary q = nibble - 8, dequant =
          // q * scale). Identical math to the C2c-1 decode read; only the source
          // is the packed cache, not bf16 pages. The rest of the tiled body (tile
          // matmul, softmax, lse) reads the staged bf16 tiles unchanged.
          static_assert(
              D % 2 == 0,
              "the packed 4-bit KV tiled read stages whole even-width heads (block == head_dim)");
          constexpr uint nib = uint(D) / 2u;
          constexpr uint blk_bytes = sdpa_kv_u4_bytes<D>();
          const device uchar* kblk = pie_page_word_at((const device uchar*)k_pages, kcell);
          const device uchar* vblk = pie_page_word_at((const device uchar*)v_pages, vcell);
          float kdq, vdq;
          sdpa_kv_u4_lane(kblk, uint(d), 1, sdpa_kv_u4_scale(kblk, nib), &kdq);
          sdpa_kv_u4_lane(vblk, uint(d), 1, sdpa_kv_u4_scale(vblk, nib), &vdq);
          ktile[kk * kstride + d] = static_cast<T>(kdq);
          vtile[e] = static_cast<T>(vdq);
        } else {
          const bool in_head = sdpa_in_head(uint(d));
          ktile[kk * kstride + d] = in_head ? pie_page_word_at(k_pages, kcell)[d] : T(0);
          vtile[e] = in_head ? pie_page_word_at(v_pages, vcell)[d] : T(0);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!mine) continue;

      const threadgroup T* vbase = vtile + simd_lid * per_lane;

      const auto keeps = [&](int kp) {
        if ((!wide && kp > q_last) || kp < my_start) return false;
        if (kp > pie_window_last(window, q_pos, kp)) return false;
        return !masked ||
            pie_mask_admits(attention_mask, attention_mask_stride,
                            attention_mask_enabled[row] >> 2, uint(row), uint(kp));
      };

      if (KEY_PER_LANE) {

        const threadgroup T* qrow = qtile + simd_gid * D;
        U s[kcols];
        U block_max = NEG_INF;
        for (int c = 0; c < kcols; c++) {
          const int kk = c * 32 + int(simd_lid);
          U sc = NEG_INF;
          if (kk < cnt && keeps(base + kk)) {
            const threadgroup T* kptr = ktile + kk * kstride;
            U acc = 0;
            for (int d = 0; d < D; d++)
              acc += static_cast<U>(qrow[d]) * static_cast<U>(kptr[d]);
            sc = static_cast<U>(scale) * acc;
          }
          s[c] = sc;
          block_max = sc > block_max ? sc : block_max;
        }

        block_max = simd_max(block_max);
        const U new_max = block_max > max_score ? block_max : max_score;

        if (new_max > NEG_INF) {
          const U factor = max_score == NEG_INF ? U(0) : fast::exp(max_score - new_max);
          U block_sum = 0;
          for (int c = 0; c < kcols; c++) {
            const int kk = c * 32 + int(simd_lid);
            const U p = s[c] == NEG_INF ? U(0) : fast::exp(s[c] - new_max);

            if (kk < KT) ptile[simd_gid * KT + kk] = p;
            block_sum += p;
          }
          block_sum = simd_sum(block_sum);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + block_sum;

          for (int j = 0; j < per_lane; j++) o[j] *= factor;
          for (int kk = 0; kk < cnt; kk++) {

            const U p = ptile[simd_gid * KT + kk];
            if (p == U(0)) continue;
            const threadgroup T* vptr = vbase + kk * D;
            for (int j = 0; j < per_lane; j++)
              o[j] += p * static_cast<U>(vptr[j]);
          }
        }
      } else {
        const threadgroup T* kbase = ktile + simd_lid * per_lane;
        for (int kk = 0; kk < cnt; kk++) {
          const int kp = base + kk;

          if (!keeps(kp)) continue;
          const threadgroup T* kptr = kbase + kk * kstride;
          U score = 0;
          for (int j = 0; j < per_lane; j++) score += q[j] * static_cast<U>(kptr[j]);
          score = simd_sum(score);

          U factor, exp_score;
          sdpa_online_update(
              score, max_score, sum_exp_score, factor, exp_score);
          const threadgroup T* vptr = vbase + kk * D;
          for (int j = 0; j < per_lane; j++)
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
      }
    }
    sub = sub_hi;
  }

  if (!live) return;

  if constexpr (WITH_LSE) {
    if (simd_lid == 0) {
      lse[size_t(row) * size_t(n_q_heads) + size_t(q_head)] =
          sdpa_lse_base2(max_score, sum_exp_score);
    }
  }

  U orescale = 1;
  if (WITH_SINK) {
    const U sink = static_cast<U>(sinks[q_head]);
    orescale = sdpa_merge_sink(sink, max_score, sum_exp_score);
  }

  device T* op = out +
                 (o_row_pitch > 0 ? size_t(row) * size_t(o_row_pitch)
                                  : size_t(row) * size_t(n_q_heads) * sdpa_head<V>()) +
                 size_t(q_head) * sdpa_head<V>() + simd_lid * per_lane;
  for (int j = 0; j < per_lane; j++) {
    const U x = o[j] * orescale;
    if (sdpa_in_head(lane_at + j)) op[j] = static_cast<T>(sum_exp_score == 0 ? x : x / sum_exp_score);
  }
}

template <typename T, int D, int V = D, bool WITH_SINK = false, bool KEY_PER_LANE = false>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_tiled(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant int& n_rows                 [[buffer(17)]],
    const constant ulong& k_page_stride [[buffer(18)]],
    const constant ulong& v_page_stride [[buffer(19)]],
    const constant ulong& k_offset [[buffer(20)]],
    const constant ulong& v_offset [[buffer(21)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  threadgroup T ktile[sdpa_kt<D>() * sdpa_kstride<D, KEY_PER_LANE>()];
  threadgroup T vtile[sdpa_kt<D>() * D];
  threadgroup T qtile[sdpa_kq<D, KEY_PER_LANE>()];
  threadgroup float ptile[sdpa_kp_tile<D, KEY_PER_LANE>()];
  threadgroup ulong cells[2 * sdpa_kt<D>()];
  sdpa_paged_tiled_body<T, D, V, WITH_SINK, KEY_PER_LANE, false>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, nullptr, nullptr, nullptr, n_rows,
      0, 0,
      ktile, vtile, qtile, ptile, cells, tid, tpg, simd_gid, simd_lid);
}

// The tiled read whose causal rows state their bounds: a picture's rows read
// on to its last one, an encoder-decoder's token its memory, or the tokens
// past it alone; the window behind each row as ever.
template <typename T, int D, int V = D, bool KEY_PER_LANE = false>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_bounded(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device int* floors                    [[buffer(16)]],
    const device int* ceilings                  [[buffer(17)]],
    // (which are stated: bit 0 the floors, bit 1 the ceilings)
    const constant uint& bounds                 [[buffer(23)]],
    const constant int& n_rows                 [[buffer(18)]],
    const constant ulong& k_page_stride [[buffer(19)]],
    const constant ulong& v_page_stride [[buffer(20)]],
    const constant ulong& k_offset [[buffer(21)]],
    const constant ulong& v_offset [[buffer(22)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  threadgroup T ktile[sdpa_kt<D>() * sdpa_kstride<D, KEY_PER_LANE>()];
  threadgroup T vtile[sdpa_kt<D>() * D];
  threadgroup T qtile[sdpa_kq<D, KEY_PER_LANE>()];
  threadgroup float ptile[sdpa_kp_tile<D, KEY_PER_LANE>()];
  threadgroup ulong cells[2 * sdpa_kt<D>()];
  sdpa_paged_tiled_body<T, D, V, false, KEY_PER_LANE, false, false, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      nullptr, nullptr, bounds & 1u ? floors : nullptr,
      bounds & 2u ? ceilings : nullptr, n_rows,
      0, 0,
      ktile, vtile, qtile, ptile, cells, tid, tpg, simd_gid, simd_lid);
}

template <typename T, int D, int V = D, bool KEY_PER_LANE = false>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_tiled_lse(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant int& n_rows                 [[buffer(17)]],
    device float* lse                          [[buffer(18)]],
    const constant ulong& k_page_stride [[buffer(19)]],
    const constant ulong& v_page_stride [[buffer(20)]],
    const constant ulong& k_offset [[buffer(21)]],
    const constant ulong& v_offset [[buffer(22)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  threadgroup T ktile[sdpa_kt<D>() * sdpa_kstride<D, KEY_PER_LANE>()];
  threadgroup T vtile[sdpa_kt<D>() * D];
  threadgroup T qtile[sdpa_kq<D, KEY_PER_LANE>()];
  threadgroup float ptile[sdpa_kp_tile<D, KEY_PER_LANE>()];
  threadgroup ulong cells[2 * sdpa_kt<D>()];
  sdpa_paged_tiled_body<T, D, V, false, KEY_PER_LANE, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, lse, nullptr, nullptr, n_rows,
      0, 0,
      ktile, vtile, qtile, ptile, cells, tid, tpg, simd_gid, simd_lid);
}

// C2c-2 — the TILED read over a PACKED 4-bit KV cache, covering prefill and the
// masked prefill (both dispatched as `sdpa_paged_tiled`). Same signature and same
// attention math as `sdpa_paged_tiled` at the 256-wide head (WITH_SINK = false,
// KEY_PER_LANE = false); the K/V pages are the packed KvU4 cache (uchar blocks
// bound through the same buffers) and the shared staging load dequantizes each
// element per PACKED = true. Only d = 256 is stamped — a packed head is a whole
// 256-block and the host refuses any other width.
template <typename T, int D, int V = D>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_tiled_kv_u4(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant int& n_rows                 [[buffer(17)]],
    const constant ulong& k_page_stride [[buffer(18)]],
    const constant ulong& v_page_stride [[buffer(19)]],
    const constant ulong& k_offset [[buffer(20)]],
    const constant ulong& v_offset [[buffer(21)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  static_assert(D % 2 == 0, "the packed 4-bit KV tiled read stages whole even-width heads (block == head_dim)");
  threadgroup T ktile[sdpa_kt<D>() * sdpa_kstride<D, false>()];
  threadgroup T vtile[sdpa_kt<D>() * D];
  threadgroup T qtile[sdpa_kq<D, false>()];
  threadgroup float ptile[sdpa_kp_tile<D, false>()];
  threadgroup ulong cells[2 * sdpa_kt<D>()];
  sdpa_paged_tiled_body<T, D, V, false, false, false, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, nullptr, nullptr, nullptr, n_rows,
      0, 0,
      ktile, vtile, qtile, ptile, cells, tid, tpg, simd_gid, simd_lid);
}

// C2c-2 — the TILED read with a published log-sum-exp (prefill_lse) over a PACKED
// 4-bit KV cache. Mirrors `sdpa_paged_tiled_lse` at d = 256 (KEY_PER_LANE =
// false) with PACKED = true and WITH_LSE = true; the same dequantizing staging
// load feeds the same lse math.
template <typename T, int D, int V = D>
[[kernel]] [[max_total_threads_per_threadgroup(1024)]] void sdpa_paged_tiled_lse_kv_u4(
    const device T* queries     [[buffer(0)]],
    const device T* k_pages     [[buffer(1)]],
    const device T* v_pages     [[buffer(2)]],
    device T* out               [[buffer(3)]],
    const constant int& gqa_factor          [[buffer(4)]],
    const device int* position_ids          [[buffer(5)]],
    const device int* req_of_token          [[buffer(6)]],
    const device uint* kv_page_indices      [[buffer(7)]],
    const device uint* kv_page_indptr       [[buffer(8)]],
    const constant int& page_size           [[buffer(9)]],
    const constant int& n_kv_heads          [[buffer(10)]],
    const constant float& scale             [[buffer(11)]],
    const device uchar* attention_mask      [[buffer(12)]],
    const device uint& attention_mask_stride[[buffer(13)]],
    const device uint* attention_mask_enabled [[buffer(14)]],
    const constant int& window                 [[buffer(15)]],
    const device T* sinks                      [[buffer(16)]],
    const constant int& n_rows                 [[buffer(17)]],
    device float* lse                          [[buffer(18)]],
    const constant ulong& k_page_stride [[buffer(19)]],
    const constant ulong& v_page_stride [[buffer(20)]],
    const constant ulong& k_offset [[buffer(21)]],
    const constant ulong& v_offset [[buffer(22)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tpg       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  static_assert(D % 2 == 0, "the packed 4-bit KV tiled read stages whole even-width heads (block == head_dim)");
  threadgroup T ktile[sdpa_kt<D>() * sdpa_kstride<D, false>()];
  threadgroup T vtile[sdpa_kt<D>() * D];
  threadgroup T qtile[sdpa_kq<D, false>()];
  threadgroup float ptile[sdpa_kp_tile<D, false>()];
  threadgroup ulong cells[2 * sdpa_kt<D>()];
  sdpa_paged_tiled_body<T, D, V, false, false, true, true>(
      queries, k_pages, v_pages, out, gqa_factor, position_ids, req_of_token,
      kv_page_indices, kv_page_indptr, page_size, PIE_KV_LAYOUT_ARGS, n_kv_heads, scale,
      attention_mask, attention_mask_stride, attention_mask_enabled, window,
      sinks, lse, nullptr, nullptr, n_rows,
      0, 0,
      ktile, vtile, qtile, ptile, cells, tid, tpg, simd_gid, simd_lid);
}

#define instantiate_sdpa_tiled_impl(fn, name, itype, d, v, sink, kpl)      \
  template [[host_name(fn "_" #name "_d_" #d)]]                            \
  [[kernel]] void sdpa_paged_tiled<itype, d, v, sink, kpl>(                \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*, const constant int&,       \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_tiled_impl("sdpa_paged_tiled", bfloat16, bfloat, 128, 128, false, true)
instantiate_sdpa_tiled_impl("sdpa_paged_tiled", bfloat16, bfloat, 64, 64, false, true)

instantiate_sdpa_tiled_impl("sdpa_paged_tiled", bfloat16, bfloat, 256, 256, false, false)
instantiate_sdpa_tiled_impl("sdpa_paged_tiled", bfloat16, bfloat, 512, 512, false, false)

#define instantiate_sdpa_bounded(name, itype, d, kpl)                       \
  template [[host_name("sdpa_paged_bounded_" #name "_d_" #d)]]              \
  [[kernel]] void sdpa_paged_bounded<itype, d, d, kpl>(                     \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device int*, const device int*,           \
      const constant uint&, const constant int&,                           \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_bounded(bfloat16, bfloat, 64, true)
instantiate_sdpa_bounded(bfloat16, bfloat, 128, true)
instantiate_sdpa_bounded(bfloat16, bfloat, 256, false)
instantiate_sdpa_bounded(bfloat16, bfloat, 512, false)

#define instantiate_sdpa_tiled_lse(fn, name, itype, d, v, kpl)             \
  template [[host_name(fn "_" #name "_d_" #d)]]                            \
  [[kernel]] void sdpa_paged_tiled_lse<itype, d, v, kpl>(                  \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*, const constant int&,       \
      device float*, PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_tiled_lse("sdpa_paged_tiled_lse", bfloat16, bfloat, 64, 64, true)
instantiate_sdpa_tiled_lse("sdpa_paged_tiled_lse", bfloat16, bfloat, 128, 128, true)
instantiate_sdpa_tiled_lse("sdpa_paged_tiled_lse", bfloat16, bfloat, 256, 256, false)
instantiate_sdpa_tiled_lse("sdpa_paged_tiled_lse", bfloat16, bfloat, 512, 512, false)

// C2c-2 — the packed 4-bit KV tiled read (prefill / masked / prefill_lse),
// stamped only at the 256-wide head.
#define instantiate_sdpa_tiled_kv_u4(name, itype, d, v)                    \
  template [[host_name("sdpa_paged_tiled_kv_u4_" #name "_d_" #d)]]         \
  [[kernel]] void sdpa_paged_tiled_kv_u4<itype, d, v>(                      \
      const device itype*, const device itype*, const device itype*,        \
      device itype*, const constant int&, const device int*,                \
      const device int*, const device uint*, const device uint*,            \
      const constant int&, const constant int&, const constant float&,      \
      const device uchar*, const device uint&, const device uint*,         \
      const constant int&, const device itype*, const constant int&,        \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

#define instantiate_sdpa_tiled_lse_kv_u4(name, itype, d, v)                \
  template [[host_name("sdpa_paged_tiled_lse_kv_u4_" #name "_d_" #d)]]     \
  [[kernel]] void sdpa_paged_tiled_lse_kv_u4<itype, d, v>(                  \
      const device itype*, const device itype*, const device itype*,        \
      device itype*, const constant int&, const device int*,                \
      const device int*, const device uint*, const device uint*,            \
      const constant int&, const constant int&, const constant float&,      \
      const device uchar*, const device uint&, const device uint*,         \
      const constant int&, const device itype*, const constant int&,        \
      device float*, PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_tiled_kv_u4(bfloat16, bfloat, 128, 128)
instantiate_sdpa_tiled_kv_u4(bfloat16, bfloat, 256, 256)
instantiate_sdpa_tiled_lse_kv_u4(bfloat16, bfloat, 128, 128)
instantiate_sdpa_tiled_lse_kv_u4(bfloat16, bfloat, 256, 256)

#define instantiate_sdpa_paged_impl(fn, name, itype, d, v, sink)           \
  template [[host_name(fn "_" #name "_d_" #d)]]                            \
  [[kernel]] void sdpa_paged_decode<itype, d, v, sink, 0, false, 32>(      \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*,                            \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

#define instantiate_sdpa_paged(name, itype, d, v)                          \
  instantiate_sdpa_paged_impl("sdpa_paged_decode", name, itype, d, v, false)

instantiate_sdpa_paged(bfloat16, bfloat, 256, 256)
instantiate_sdpa_paged(bfloat16, bfloat, 512, 512)
instantiate_sdpa_paged(bfloat16, bfloat, 128, 128)
instantiate_sdpa_paged(bfloat16, bfloat, 64, 64)

#define instantiate_sdpa_paged_selected(name, itype, d, v)                 \
  template [[host_name("sdpa_paged_selected_" #name "_d_" #d)]]            \
  [[kernel]] void sdpa_paged_selected<itype, d, v>(                        \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*, const device int*,         \
      const constant int&, const constant int&, const constant int&,       \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_paged_selected(bfloat16, bfloat, 256, 256)
instantiate_sdpa_paged_selected(bfloat16, bfloat, 512, 512)
instantiate_sdpa_paged_selected(bfloat16, bfloat, 128, 128)
instantiate_sdpa_paged_selected(bfloat16, bfloat, 64, 64)

// C2c-1 — the packed 4-bit KV decode read, stamped only at the 256-wide head.
#define instantiate_sdpa_paged_kv_u4(name, itype, d, v)                    \
  template [[host_name("sdpa_paged_decode_kv_u4_" #name "_d_" #d)]]        \
  [[kernel]] void sdpa_paged_decode_kv_u4<itype, d, v>(                     \
      const device itype*, const device itype*, const device itype*,        \
      device itype*, const constant int&, const device int*,                \
      const device int*, const device uint*, const device uint*,            \
      const constant int&, const constant int&, const constant float&,      \
      const device uchar*, const device uint&, const device uint*,         \
      const constant int&, const device itype*,                             \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_paged_kv_u4(bfloat16, bfloat, 128, 128)
instantiate_sdpa_paged_kv_u4(bfloat16, bfloat, 256, 256)

#define instantiate_sdpa_paged_lse(name, itype, d, v)                      \
  template [[host_name("sdpa_paged_decode_lse_" #name "_d_" #d)]]          \
  [[kernel]] void sdpa_paged_decode_lse<itype, d, v>(                      \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*, device float*,             \
      PIE_KV_LAYOUT_TYPES uint3, uint3, uint, uint);

instantiate_sdpa_paged_lse(bfloat16, bfloat, 64, 64)
instantiate_sdpa_paged_lse(bfloat16, bfloat, 128, 128)
instantiate_sdpa_paged_lse(bfloat16, bfloat, 256, 256)
instantiate_sdpa_paged_lse(bfloat16, bfloat, 512, 512)


#define instantiate_sdpa_paged_rel_as(host, lse, name, itype, d, v)      \
  template [[host_name(host #name "_d_" #d)]]                              \
  [[kernel]] void sdpa_paged_decode_rel<itype, d, v, lse>(                 \
      const device itype*, const device itype*, const device itype*,       \
      device itype*, const constant int&, const device int*,               \
      const device int*, const device uint*, const device uint*,           \
      const constant int&, const constant int&, const constant float&,     \
      const device uchar*, const device uint&, const device uint*,        \
      const constant int&, const device itype*, device float*,             \
      PIE_KV_LAYOUT_TYPES const device float*, const constant int&,        \
      const constant float&, const constant float&, uint3, uint3, uint, uint);
#define instantiate_sdpa_paged_rel(name, itype, d, v)                      \
  instantiate_sdpa_paged_rel_as("sdpa_paged_decode_rel_", true, name, itype, d, v) \
  instantiate_sdpa_paged_rel_as("sdpa_paged_decode_rel_nolse_", false, name, itype, d, v)

instantiate_sdpa_paged_rel(bfloat16, bfloat, 64, 64)
instantiate_sdpa_paged_rel(bfloat16, bfloat, 128, 128)
instantiate_sdpa_paged_rel(bfloat16, bfloat, 256, 256)
