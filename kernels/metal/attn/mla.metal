#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#include "../prim/kv_page.h"


constant constexpr int kMlaSplit = 8;

[[kernel]] void mla_latents_bfloat16(
    const device bfloat* kv_a          [[buffer(0)]],
    const device bfloat* norm_weight   [[buffer(1)]],
    device bfloat* kv_c                [[buffer(2)]],
    device bfloat* k_pe                [[buffer(3)]],
    const constant int& kv_lora        [[buffer(4)]],
    const constant int& rope           [[buffer(5)]],
    const constant int& src_row_stride [[buffer(6)]],
    const constant float& eps          [[buffer(7)]],
    uint gid            [[threadgroup_position_in_grid]],
    uint lid            [[thread_position_in_threadgroup]],
    uint simd_lane      [[thread_index_in_simdgroup]],
    uint simd_group     [[simdgroup_index_in_threadgroup]],
    uint tg_size        [[threads_per_threadgroup]]) {
  const device bfloat* row = kv_a + size_t(gid) * size_t(src_row_stride);

  for (int d = int(lid); d < rope; d += int(tg_size)) {
    k_pe[size_t(gid) * size_t(rope) + d] = row[kv_lora + d];
  }

  float local = 0.0f;
  for (int d = int(lid); d < kv_lora; d += int(tg_size)) {
    const float v = float(row[d]);
    local += v * v;
  }
  threadgroup float partials[32];
  threadgroup float inv_rms[1];
  local = simd_sum(local);
  if (simd_group == 0) partials[simd_lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane == 0) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0) {
    float acc = simd_sum(partials[simd_lane]);
    if (simd_lane == 0) inv_rms[0] = precise::rsqrt(acc / float(kv_lora) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_rms[0];

  for (int d = int(lid); d < kv_lora; d += int(tg_size)) {
    const float v = float(row[d]);
    const float w = float(norm_weight[d]);
    kv_c[size_t(gid) * size_t(kv_lora) + d] = bfloat(v * inv * w);
  }
}

[[kernel]] void mla_split_q_b_bfloat16(
    const device bfloat* q_b   [[buffer(0)]],
    device bfloat* q_nope      [[buffer(1)]],
    device bfloat* q_pe        [[buffer(2)]],
    const constant int& total  [[buffer(3)]],
    const constant int& heads  [[buffer(4)]],
    const constant int& nope   [[buffer(5)]],
    const constant int& rope   [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  const int i = int(gid);
  if (i >= total) return;
  const int per = nope + rope;
  const int d = i % per;
  const int h = (i / per) % heads;
  const int n = i / (heads * per);
  const bfloat v = q_b[i];
  if (d < nope) {
    q_nope[(size_t(n) * heads + h) * nope + d] = v;
  } else {
    q_pe[(size_t(n) * heads + h) * rope + (d - nope)] = v;
  }
}

[[kernel]] void mla_kv_append_bfloat16(
    const device bfloat* kv_c    [[buffer(0)]],
    const device bfloat* k_pe    [[buffer(1)]],
    device bfloat* ckv_pages     [[buffer(2)]],
    device bfloat* kpe_pages     [[buffer(3)]],
    const device uint* w_page    [[buffer(4)]],
    const device uint* w_off     [[buffer(5)]],
    const constant int& page_size [[buffer(6)]],
    const constant int& kv_lora   [[buffer(7)]],
    const constant int& rope      [[buffer(8)]],
    const constant ulong& k_page_stride [[buffer(9)]],
    const constant ulong& v_page_stride [[buffer(10)]],
    const constant ulong& k_offset [[buffer(11)]],
    const constant ulong& v_offset [[buffer(12)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int d = int(tid.x);
  const int row = int(tid.y);
  const uint page = w_page[row];
  const size_t off = size_t(w_off[row]);
  if (d < kv_lora) {
    pie_page(pie_kv_plane(ckv_pages, k_offset), page, k_page_stride / sizeof(bfloat), sizeof(bfloat))[
        off * size_t(kv_lora) + d] =
        kv_c[size_t(row) * size_t(kv_lora) + d];
  }
  if (d < rope) {
    pie_page(pie_kv_plane(kpe_pages, v_offset), page, v_page_stride / sizeof(bfloat), sizeof(bfloat))[
        off * size_t(rope) + d] =
        k_pe[size_t(row) * size_t(rope) + d];
  }
}

[[kernel]] void mla_absorb_q_bfloat16(
    const device bfloat* q_nope [[buffer(0)]],
    const device bfloat* kv_b   [[buffer(1)]],
    device bfloat* q_latent     [[buffer(2)]],
    const constant int& heads   [[buffer(3)]],
    const constant int& rank    [[buffer(4)]],
    const constant int& nope    [[buffer(5)]],
    const constant int& v_dim   [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const int i = int(tid.x);
  const int h = int(tid.y);
  const int t = int(tid.z);
  if (i >= rank) return;
  const size_t qn_base = (size_t(t) * heads + h) * nope;
  const size_t kb_base = size_t(h) * size_t(nope + v_dim) * size_t(rank);
  float acc = 0.0f;
  for (int j = 0; j < nope; ++j) {
    acc += float(q_nope[qn_base + j]) * float(kv_b[kb_base + size_t(j) * rank + i]);
  }
  q_latent[(size_t(t) * heads + h) * rank + i] = bfloat(acc);
}

[[kernel]] void mla_absorb_out_bfloat16(
    const device bfloat* latent [[buffer(0)]],
    const device bfloat* kv_b   [[buffer(1)]],
    device bfloat* o            [[buffer(2)]],
    const constant int& heads   [[buffer(3)]],
    const constant int& rank    [[buffer(4)]],
    const constant int& v_dim   [[buffer(5)]],
    const constant int& nope    [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]) {
  const int j = int(tid.x);
  const int h = int(tid.y);
  const int t = int(tid.z);
  if (j >= v_dim) return;
  const size_t lat_base = (size_t(t) * heads + h) * size_t(rank);
  const size_t wv_base =
      size_t(h) * size_t(nope + v_dim) * size_t(rank) + size_t(nope) * size_t(rank);
  float acc = 0.0f;
  for (int i = 0; i < rank; ++i) {
    acc += float(latent[lat_base + i]) * float(kv_b[wv_base + size_t(j) * rank + i]);
  }
  o[(size_t(t) * heads + h) * size_t(v_dim) + j] = bfloat(acc);
}

// The latents a row attends to, by matrix products: a threadgroup reads one
// row for `kTileHeads` heads at once, so its keys are fetched once for the
// eight, `KT` eights of them at a time. The simdgroups cut the key's
// width between them, eight columns a block, and add their parts of the
// scores up through threadgroup memory; each then weighs its own columns.
// `BC` and `BP`: the latent's and the rope's blocks a simdgroup holds at most.
constant constexpr int kTileHeads = 8;
constant constexpr int kTileKeys = 2;
constant constexpr int kTileParts = 2 * kMlaSplit * kTileKeys * 32;

inline void mla_tile_mma(thread float2& d, float2 a, float2 b) {
  simdgroup_float8x8 A, B, D;
  reinterpret_cast<thread float2&>(A.thread_elements()) = a;
  reinterpret_cast<thread float2&>(B.thread_elements()) = b;
  reinterpret_cast<thread float2&>(D.thread_elements()) = d;
  simdgroup_multiply_accumulate(D, A, B, D);
  d = reinterpret_cast<thread float2&>(D.thread_elements());
}

template <int BC, int BP>
inline void mla_tile_paged_body(
    const device bfloat* q_nope,
    const device bfloat* q_pe,
    const device bfloat* ckv_pages,
    const device bfloat* kpe_pages,
    device bfloat* o,
    const device int* position_ids,
    const device int* req_of_token,
    const device uint* kv_page_indices,
    const device uint* kv_page_indptr,
    const device int* selection,
    int top_k,
    int page_size,
    const pie_kv_layout kvl,
    int heads,
    int ckv,
    int kpe,
    float sm_scale,
    uint2 gid,
    uint lane,
    uint sg,
    threadgroup float2* parts,
    device float* lse,
    int window) {
  // A lane holds row `fr`, columns `fc` and `fc + 1` of an 8x8 block; the
  // lane that holds row `r`, column 0 is `lane_of(r)`.
  const int fr = int((lane >> 2) & 4) + int((lane >> 1) & 3);
  const int fc = int((lane >> 1) & 4) + int((lane & 1) << 1);
  const auto lane_of = [](int r) { return ushort((r & 4) * 4 + (r & 3) * 2); };
  const ushort2 of_cols(lane_of(fc), lane_of(fc + 1));
  const ushort across = lane_of(fc) + ushort((fr & 4) * 2 + ((fr >> 1) & 1));
  const ushort across_next = across - of_cols.x + of_cols.y;

  const int h0 = int(gid.x) * kTileHeads;
  const int row = int(gid.y);
  const int bc = ckv / 8;
  const int bp = kpe / 8;
  const int j_end = position_ids[row] + 1;
  const int page_base = int(kv_page_indptr[req_of_token[row]]);
  const device int* srow =
      (selection != nullptr) ? selection + size_t(row) * size_t(top_k) : nullptr;

  // Heads by columns.
  float2 qc[BC];
  float2 qp[BP];
  const bool head = h0 + fr < heads;
  const size_t q_row = size_t(row) * size_t(heads) + size_t(h0 + fr);
  for (int i = 0; i < BC; ++i) {
    const int b = i * kMlaSplit + int(sg);
    qc[i] = (head && b < bc)
                ? float2(*(const device packed_bfloat2*)(q_nope + q_row * size_t(ckv) + b * 8 + fc))
                : float2(0.0f);
  }
  for (int i = 0; i < BP; ++i) {
    const int b = i * kMlaSplit + int(sg);
    qp[i] = (head && b < bp)
                ? float2(*(const device packed_bfloat2*)(q_pe + q_row * size_t(kpe) + b * 8 + fc))
                : float2(0.0f);
  }

  // Columns by heads.
  float2 acc[BC];
  for (int i = 0; i < BC; ++i) acc[i] = float2(0.0f);
  float m = -3.0e38f, lsum = 0.0f;

  const int first = (srow == nullptr && window > 0) ? max(j_end - window, 0) : 0;
  const int steps = (srow != nullptr) ? top_k : j_end;
  constexpr int step = kTileKeys * 8;
  for (int n0 = first, turn = 0; n0 < steps; n0 += step, turn ^= 1) {
    if (srow != nullptr && srow[n0] < 0) break;
    // Columns by keys, this simdgroup's.
    bfloat2 kc[kTileKeys][BC];
    float2 s[kTileKeys];
    bool2 held[kTileKeys];
    for (int t = 0; t < kTileKeys; ++t) {
      s[t] = float2(0.0f);
      const device bfloat* c[2];
      const device bfloat* p[2];
      for (int e = 0; e < 2; ++e) {
        const int n = n0 + t * 8 + fc + e;
        int j = (n < steps) ? ((srow != nullptr) ? srow[n] : n) : -1;
        held[t][e] = j >= 0 && j < j_end;
        j = held[t][e] ? j : 0;
        const uint page = kv_page_indices[page_base + j / page_size];
        const size_t in_page = size_t(j % page_size);
        c[e] = pie_page(pie_kv_plane(ckv_pages, kvl.k_offset), page,
                        kvl.k_page / sizeof(bfloat), sizeof(bfloat)) +
               in_page * size_t(ckv);
        p[e] = pie_page(pie_kv_plane(kpe_pages, kvl.v_offset), page,
                        kvl.v_page / sizeof(bfloat), sizeof(bfloat)) +
               in_page * size_t(kpe);
      }
      for (int i = 0; i < BC; ++i) {
        const int b = i * kMlaSplit + int(sg);
        kc[t][i] = (b < bc) ? bfloat2(c[0][b * 8 + fr], c[1][b * 8 + fr]) : bfloat2(0.0bf);
        mla_tile_mma(s[t], qc[i], float2(kc[t][i]));
      }
      for (int i = 0; i < BP; ++i) {
        const int b = i * kMlaSplit + int(sg);
        const float2 k = (b < bp) ? float2(p[0][b * 8 + fr], p[1][b * 8 + fr]) : float2(0.0f);
        mla_tile_mma(s[t], qp[i], k);
      }
      parts[(((turn * kMlaSplit) + int(sg)) * kTileKeys + t) * 32 + int(lane)] = s[t];
    }
    // The other half of `parts` is read out by every simdgroup before this
    // barrier, so the next turn writes over it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = m;
    for (int t = 0; t < kTileKeys; ++t) {
      float2 whole = float2(0.0f);
      for (int g = 0; g < kMlaSplit; ++g) {
        whole += parts[((turn * kMlaSplit + g) * kTileKeys + t) * 32 + int(lane)];
      }
      s[t] = select(float2(-3.0e38f), whole * sm_scale, held[t]);
      top = max(top, max(s[t].x, s[t].y));
    }
    // A head's scores lie across four lanes.
    top = max(top, simd_shuffle_xor(top, ushort(1)));
    top = max(top, simd_shuffle_xor(top, ushort(8)));
    const float decay = fast::exp(m - top);
    m = top;
    float sum = 0.0f;
    for (int t = 0; t < kTileKeys; ++t) {
      s[t] = select(float2(0.0f), fast::exp(s[t] - top), held[t]);
      sum += s[t].x + s[t].y;
    }
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(8));
    lsum = lsum * decay + sum;
    const float2 by_col(simd_shuffle(decay, of_cols.x), simd_shuffle(decay, of_cols.y));
    for (int i = 0; i < BC; ++i) acc[i] *= by_col;
    for (int t = 0; t < kTileKeys; ++t) {
      // Keys by heads.
      const float2 a = simd_shuffle(s[t], across);
      const float2 b = simd_shuffle(s[t], across_next);
      const float2 weight = (fr & 1) ? float2(a.y, b.y) : float2(a.x, b.x);
      for (int i = 0; i < BC; ++i) mla_tile_mma(acc[i], float2(kc[t][i]), weight);
    }
  }

  const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  const float2 by_col(simd_shuffle(inv, of_cols.x), simd_shuffle(inv, of_cols.y));
  for (int i = 0; i < BC; ++i) {
    const int b = i * kMlaSplit + int(sg);
    if (b >= bc) break;
    for (int e = 0; e < 2; ++e) {
      if (h0 + fc + e < heads) {
        o[(size_t(row) * size_t(heads) + size_t(h0 + fc + e)) * size_t(ckv) + b * 8 + fr] =
            bfloat(acc[i][e] * by_col[e]);
      }
    }
  }
  if (lse != nullptr && sg == 0 && fc == 0 && head) {
    lse[q_row] = (lsum > 0.0f) ? (m + precise::log(lsum)) * 1.4426950408889634f : -INFINITY;
  }
}

template <int BC, int BP>
[[kernel]] void mla_tile_paged(
    const device bfloat* q_nope     [[buffer(0)]],
    const device bfloat* q_pe       [[buffer(1)]],
    const device bfloat* ckv_pages  [[buffer(2)]],
    const device bfloat* kpe_pages  [[buffer(3)]],
    device bfloat* o                [[buffer(4)]],
    const device int* position_ids  [[buffer(5)]],
    const device int* req_of_token  [[buffer(6)]],
    const device uint* kv_page_indices [[buffer(7)]],
    const device uint* kv_page_indptr  [[buffer(8)]],
    const constant int& page_size   [[buffer(9)]],
    const constant int& heads       [[buffer(10)]],
    const constant int& ckv         [[buffer(11)]],
    const constant int& kpe         [[buffer(12)]],
    const constant float& sm_scale  [[buffer(13)]],
    const constant ulong& k_page_stride [[buffer(14)]],
    const constant ulong& v_page_stride [[buffer(15)]],
    const constant ulong& k_offset [[buffer(16)]],
    const constant ulong& v_offset [[buffer(17)]],
    const constant int& window     [[buffer(18)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[kTileParts];
  mla_tile_paged_body<BC, BP>(q_nope, q_pe, ckv_pages, kpe_pages, o, position_ids, req_of_token,
                              kv_page_indices, kv_page_indptr, (const device int*)nullptr, 0,
                              page_size, PIE_KV_LAYOUT_ARGS, heads, ckv, kpe, sm_scale, gid, lane,
                              sg, parts, nullptr, window);
}

template <int BC, int BP>
[[kernel]] void mla_tile_paged_lse(
    const device bfloat* q_nope     [[buffer(0)]],
    const device bfloat* q_pe       [[buffer(1)]],
    const device bfloat* ckv_pages  [[buffer(2)]],
    const device bfloat* kpe_pages  [[buffer(3)]],
    device bfloat* o                [[buffer(4)]],
    const device int* position_ids  [[buffer(5)]],
    const device int* req_of_token  [[buffer(6)]],
    const device uint* kv_page_indices [[buffer(7)]],
    const device uint* kv_page_indptr  [[buffer(8)]],
    const constant int& page_size   [[buffer(9)]],
    const constant int& heads       [[buffer(10)]],
    const constant int& ckv         [[buffer(11)]],
    const constant int& kpe         [[buffer(12)]],
    const constant float& sm_scale  [[buffer(13)]],
    device float* lse               [[buffer(14)]],
    const constant ulong& k_page_stride [[buffer(15)]],
    const constant ulong& v_page_stride [[buffer(16)]],
    const constant ulong& k_offset [[buffer(17)]],
    const constant ulong& v_offset [[buffer(18)]],
    const constant int& window     [[buffer(19)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[kTileParts];
  mla_tile_paged_body<BC, BP>(q_nope, q_pe, ckv_pages, kpe_pages, o, position_ids, req_of_token,
                              kv_page_indices, kv_page_indptr, (const device int*)nullptr, 0,
                              page_size, PIE_KV_LAYOUT_ARGS, heads, ckv, kpe, sm_scale, gid, lane,
                              sg, parts, lse, window);
}

#define instantiate_mla_tile_paged(name, bc)                                 \
  template [[host_name(#name)]]                                              \
  [[kernel]] void mla_tile_paged<bc, 2>(                                     \
      const device bfloat*, const device bfloat*, const device bfloat*,      \
      const device bfloat*, device bfloat*, const device int*,               \
      const device int*, const device uint*, const device uint*,             \
      const constant int&, const constant int&, const constant int&,         \
      const constant int&, const constant float&, const constant ulong&,     \
      const constant ulong&, const constant ulong&, const constant ulong&,   \
      const constant int&, uint2, uint, uint);

instantiate_mla_tile_paged(mla_tile_paged_bfloat16, 8)
instantiate_mla_tile_paged(mla_tile_paged_wide_bfloat16, 16)

#define instantiate_mla_tile_paged_lse(name, bc)                             \
  template [[host_name(#name)]]                                              \
  [[kernel]] void mla_tile_paged_lse<bc, 2>(                                 \
      const device bfloat*, const device bfloat*, const device bfloat*,      \
      const device bfloat*, device bfloat*, const device int*,               \
      const device int*, const device uint*, const device uint*,             \
      const constant int&, const constant int&, const constant int&,         \
      const constant int&, const constant float&, device float*,             \
      const constant ulong&, const constant ulong&, const constant ulong&,   \
      const constant ulong&, const constant int&, uint2, uint, uint);

instantiate_mla_tile_paged_lse(mla_tile_paged_lse_bfloat16, 8)
instantiate_mla_tile_paged_lse(mla_tile_paged_wide_lse_bfloat16, 16)

[[kernel]] void mla_tile_paged_selected_bfloat16(
    const device bfloat* q_nope     [[buffer(0)]],
    const device bfloat* q_pe       [[buffer(1)]],
    const device bfloat* ckv_pages  [[buffer(2)]],
    const device bfloat* kpe_pages  [[buffer(3)]],
    device bfloat* o                [[buffer(4)]],
    const device int* position_ids  [[buffer(5)]],
    const device int* req_of_token  [[buffer(6)]],
    const device uint* kv_page_indices [[buffer(7)]],
    const device uint* kv_page_indptr  [[buffer(8)]],
    const constant int& page_size   [[buffer(9)]],
    const constant int& heads       [[buffer(10)]],
    const constant int& ckv         [[buffer(11)]],
    const constant int& kpe         [[buffer(12)]],
    const constant float& sm_scale  [[buffer(13)]],
    const device int* selection     [[buffer(14)]],
    const constant int& top_k       [[buffer(15)]],
    const constant ulong& k_page_stride [[buffer(16)]],
    const constant ulong& v_page_stride [[buffer(17)]],
    const constant ulong& k_offset [[buffer(18)]],
    const constant ulong& v_offset [[buffer(19)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[kTileParts];
  mla_tile_paged_body<8, 2>(q_nope, q_pe, ckv_pages, kpe_pages, o, position_ids, req_of_token,
                            kv_page_indices, kv_page_indptr, selection, top_k, page_size,
                            PIE_KV_LAYOUT_ARGS, heads, ckv, kpe, sm_scale, gid, lane, sg, parts,
                            nullptr, 0);
}

[[kernel]] void mla_tile_paged_selected_lse_bfloat16(
    const device bfloat* q_nope     [[buffer(0)]],
    const device bfloat* q_pe       [[buffer(1)]],
    const device bfloat* ckv_pages  [[buffer(2)]],
    const device bfloat* kpe_pages  [[buffer(3)]],
    device bfloat* o                [[buffer(4)]],
    const device int* position_ids  [[buffer(5)]],
    const device int* req_of_token  [[buffer(6)]],
    const device uint* kv_page_indices [[buffer(7)]],
    const device uint* kv_page_indptr  [[buffer(8)]],
    const constant int& page_size   [[buffer(9)]],
    const constant int& heads       [[buffer(10)]],
    const constant int& ckv         [[buffer(11)]],
    const constant int& kpe         [[buffer(12)]],
    const constant float& sm_scale  [[buffer(13)]],
    const device int* selection     [[buffer(14)]],
    const constant int& top_k       [[buffer(15)]],
    device float* lse               [[buffer(16)]],
    const constant ulong& k_page_stride [[buffer(17)]],
    const constant ulong& v_page_stride [[buffer(18)]],
    const constant ulong& k_offset [[buffer(19)]],
    const constant ulong& v_offset [[buffer(20)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[kTileParts];
  mla_tile_paged_body<8, 2>(q_nope, q_pe, ckv_pages, kpe_pages, o, position_ids, req_of_token,
                            kv_page_indices, kv_page_indptr, selection, top_k, page_size,
                            PIE_KV_LAYOUT_ARGS, heads, ckv, kpe, sm_scale, gid, lane, sg, parts,
                            lse, 0);
}
