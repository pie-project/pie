#include <metal_stdlib>

using namespace metal;

#include "../prim/kv_page.h"
#include "../prim/state_map.h"

// The first element of position `pos` of request `req` in a paged plane
// whose pages are `page_elems` apart and whose rows are `row` wide, its
// elements `unit` bytes.
inline size_t pool_paged_cell(
    const device uint* page_indices,
    const device uint* page_indptr,
    int req, int pos, int page_size, size_t page_elems, size_t row, size_t unit) {
  const uint page = page_indices[page_indptr[req] + uint(pos / page_size)];
  return pie_page_at(page, page_elems, unit) + size_t(pos % page_size) * row;
}


[[kernel]] void pool_boundary_decode(
    const device int* positions   [[buffer(0)]],
    device int* out_pos           [[buffer(1)]],
    device int* out_req           [[buffer(2)]],
    device int* out_rope          [[buffer(3)]],
    const constant int& n         [[buffer(4)]],
    const constant int& ratio     [[buffer(5)]],
    const device uchar* row_valid [[buffer(6)]],
    const device int* req_of_token[[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int t = int(gid);
  if (t >= n) return;
  const int p = positions[t];
  const bool valid = row_valid[t] != 0;
  const bool is_boundary = valid && (((p + 1) % ratio) == 0);
  out_pos[t] = is_boundary ? p : -1;
  // The request this row belongs to in the FIRE, because the pages the block is
  // filed into are the fire's. A row index inside this class's own window would
  // name whichever request sat at that offset.
  out_req[t] = req_of_token[t];
  out_rope[t] = is_boundary ? (p / ratio) * ratio : 0;
}

[[kernel]] void pool_boundary_prefill(
    const device int* positions    [[buffer(0)]],
    device int* out_pos            [[buffer(1)]],
    device int* out_req            [[buffer(2)]],
    device int* out_rope           [[buffer(3)]],
    const constant int& n          [[buffer(4)]],
    const constant int& ratio      [[buffer(5)]],
    const device uchar* row_valid  [[buffer(6)]],
    const device int* req_of_token [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int t = int(gid);
  if (t >= n) return;
  const int p = positions[t];
  const bool valid = row_valid[t] != 0;
  const bool is_boundary = valid && (((p + 1) % ratio) == 0);
  out_pos[t] = is_boundary ? p : -1;
  out_rope[t] = is_boundary ? (p / ratio) * ratio : 0;

  // As above: the fire's request, not this window's row group.
  out_req[t] = req_of_token[t];
}


template <typename T>
[[kernel]] void pool_state_write(
    const device T* kv             [[buffer(0)]],
    const device T* score          [[buffer(1)]],
    device T* state_kv             [[buffer(2)]],
    device T* state_score          [[buffer(3)]],
    const device uint* w_page      [[buffer(4)]],
    const device uint* w_off       [[buffer(5)]],
    const constant int& width      [[buffer(6)]],
    const constant int& page_size  [[buffer(7)]],
    const constant int& state_pitch[[buffer(8)]],
    const constant ulong& k_page_stride [[buffer(9)]],
    const constant ulong& v_page_stride [[buffer(10)]],
    const constant ulong& k_offset [[buffer(11)]],
    const constant ulong& v_offset [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int i = int(gid.y);
  if (d >= width) return;
  const size_t in_page = size_t(w_off[i]) * size_t(state_pitch) + size_t(d);
  const size_t src = size_t(i) * size_t(width) + size_t(d);
  pie_kv_plane(state_kv, k_offset)[pie_page_at(w_page[i], k_page_stride / sizeof(T), sizeof(T)) + in_page] =
      kv[src];
  pie_kv_plane(state_score, v_offset)[pie_page_at(w_page[i], v_page_stride / sizeof(T), sizeof(T)) +
                                      in_page] = score[src];
}

#define instantiate_pool_state_write(name, itype)                        \
  template [[host_name("pool_state_write_" #name)]]                      \
  [[kernel]] void pool_state_write<itype>(                               \
      const device itype*, const device itype*, device itype*,           \
      device itype*, const device uint*, const device uint*,             \
      const constant int&, const constant int&, const constant int&,     \
      PIE_KV_LAYOUT_TYPES uint2);

instantiate_pool_state_write(bfloat16, bfloat)


template <typename T>
[[kernel]] void pool_gather_paged(
    const device T* state_kv       [[buffer(0)]],
    const device T* state_score    [[buffer(1)]],
    const device float* ape        [[buffer(2)]],
    const device int* boundary_pos [[buffer(3)]],
    const device int* boundary_req [[buffer(4)]],
    const device uint* page_indices[[buffer(5)]],
    const device uint* page_indptr [[buffer(6)]],
    device T* out                  [[buffer(7)]],
    const constant int& head_dim   [[buffer(8)]],
    const constant int& ratio      [[buffer(9)]],
    const constant int& coff       [[buffer(10)]],
    const constant int& page_size  [[buffer(11)]],
    const constant int& has_ape    [[buffer(12)]],

    const constant int& state_pitch[[buffer(13)]],
    const constant ulong& k_page_stride [[buffer(14)]],
    const constant ulong& v_page_stride [[buffer(15)]],
    const constant ulong& k_offset [[buffer(16)]],
    const constant ulong& v_offset [[buffer(17)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int c = int(gid.y);
  if (d >= head_dim) return;

  const int window = coff * ratio;
  const int width = coff * head_dim;
  const size_t pitch = size_t(state_pitch);
  const device T* kvs = pie_kv_plane(state_kv, k_offset);
  const device T* scores = pie_kv_plane(state_score, v_offset);
  const size_t k_page = k_page_stride / sizeof(T);
  const size_t v_page = v_page_stride / sizeof(T);
  const int bpos = boundary_pos[c];
  const int req = boundary_req[c];

  if (bpos < 0) {
    out[size_t(c) * size_t(head_dim) + size_t(d)] = T(0);
    return;
  }

  float max_s = -INFINITY;
  for (int i = 0; i < window; ++i) {
    const int pos = bpos + i - (window - 1);
    if (pos < 0) continue;
    const int col = ((i >= ratio) ? head_dim : 0) + d;
    const size_t vcell =
        pool_paged_cell(page_indices, page_indptr, req, pos, page_size, v_page, pitch, sizeof(T));
    float sc = float(scores[vcell + size_t(col)]);
    if (has_ape != 0) {
      sc += ape[size_t(pos % ratio) * size_t(width) + size_t(col)];
    }
    max_s = max(max_s, sc);
  }
  if (!isfinite(max_s)) {
    out[size_t(c) * size_t(head_dim) + size_t(d)] = T(0);
    return;
  }

  float sum_e = 0.0f;
  float acc = 0.0f;
  for (int i = 0; i < window; ++i) {
    const int pos = bpos + i - (window - 1);
    if (pos < 0) continue;
    const int col = ((i >= ratio) ? head_dim : 0) + d;
    const size_t vcell =
        pool_paged_cell(page_indices, page_indptr, req, pos, page_size, v_page, pitch, sizeof(T));
    float sc = float(scores[vcell + size_t(col)]);
    if (has_ape != 0) {
      sc += ape[size_t(pos % ratio) * size_t(width) + size_t(col)];
    }
    const float e = precise::exp(sc - max_s);
    sum_e += e;
    const size_t kcell =
        pool_paged_cell(page_indices, page_indptr, req, pos, page_size, k_page, pitch, sizeof(T));
    acc += e * float(kvs[kcell + size_t(col)]);
  }
  out[size_t(c) * size_t(head_dim) + size_t(d)] =
      T(sum_e > 0.0f ? acc / sum_e : 0.0f);
}

#define instantiate_pool_gather_paged(name, itype)                       \
  template [[host_name("pool_gather_paged_" #name)]]                     \
  [[kernel]] void pool_gather_paged<itype>(                              \
      const device itype*, const device itype*, const device float*,     \
      const device int*, const device int*, const device uint*,          \
      const device uint*, device itype*, const constant int&,            \
      const constant int&, const constant int&, const constant int&,     \
      const constant int&, const constant int&, PIE_KV_LAYOUT_TYPES uint2);

instantiate_pool_gather_paged(bfloat16, bfloat)


template <typename T>
[[kernel]] void pool_store_entries(
    const device T* entries        [[buffer(0)]],
    device T* comp_kv_pages        [[buffer(1)]],
    const device int* boundary_pos [[buffer(2)]],
    const device int* boundary_req [[buffer(3)]],
    const device uint* page_indices[[buffer(4)]],
    const device uint* page_indptr [[buffer(5)]],
    const constant int& head_dim   [[buffer(6)]],
    const constant int& page_size  [[buffer(7)]],
    const constant int& pitch      [[buffer(8)]],
    const constant ulong& k_page_stride [[buffer(9)]],
    const constant ulong& v_page_stride [[buffer(10)]],
    const constant ulong& k_offset [[buffer(11)]],
    const constant ulong& v_offset [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int c = int(gid.y);
  if (d >= head_dim) return;
  if (boundary_pos[c] < 0) return;
  // A compact pool (`pitch` a position, `head_dim / pitch` positions an
  // entry) holds an entry from its block's first position on.
  const int div = head_dim / pitch;
  const size_t cell = pool_paged_cell(
      page_indices, page_indptr, boundary_req[c], boundary_pos[c] - (div - 1), page_size,
      k_page_stride / sizeof(T), size_t(pitch), sizeof(T));
  pie_kv_plane(comp_kv_pages, k_offset)[cell + size_t(d)] =
      entries[size_t(c) * size_t(head_dim) + size_t(d)];
}

#define instantiate_pool_store_entries(name, itype)                      \
  template [[host_name("pool_store_entries_" #name)]]                    \
  [[kernel]] void pool_store_entries<itype>(                             \
      const device itype*, device itype*, const device int*,             \
      const device int*, const device uint*, const device uint*,         \
      const constant int&, const constant int&, const constant int&,     \
      PIE_KV_LAYOUT_TYPES uint2);

instantiate_pool_store_entries(bfloat16, bfloat)


template <typename T>
[[kernel]] void index_block_mean_paged(
    const device T* key_pages      [[buffer(0)]],
    device T* out                  [[buffer(1)]],
    const device int* boundary_pos [[buffer(2)]],
    const device int* boundary_req [[buffer(3)]],
    const device uint* page_indices[[buffer(4)]],
    const device uint* page_indptr [[buffer(5)]],
    const constant int& head_dim   [[buffer(6)]],
    const constant int& ratio      [[buffer(7)]],
    const constant int& page_size  [[buffer(8)]],
    const constant ulong& k_page_stride [[buffer(9)]],
    const constant ulong& v_page_stride [[buffer(10)]],
    const constant ulong& k_offset [[buffer(11)]],
    const constant ulong& v_offset [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int c = int(gid.y);
  if (d >= head_dim) return;
  const int bpos = boundary_pos[c];
  const int req = boundary_req[c];
  if (bpos < 0) {
    out[size_t(c) * size_t(head_dim) + size_t(d)] = T(0);
    return;
  }
  float acc = 0.0f;
  for (int i = 0; i < ratio; ++i) {
    const int pos = bpos + i - (ratio - 1);
    if (pos < 0) continue;
    const size_t cell = pool_paged_cell(page_indices, page_indptr, req, pos, page_size,
                                        k_page_stride / sizeof(T), size_t(head_dim), sizeof(T));
    acc += float(pie_kv_plane(key_pages, k_offset)[cell + size_t(d)]);
  }
  out[size_t(c) * size_t(head_dim) + size_t(d)] = T(acc / float(ratio));
}

#define instantiate_index_block_mean_paged(name, itype)                  \
  template [[host_name("index_block_mean_paged_" #name)]]                \
  [[kernel]] void index_block_mean_paged<itype>(                         \
      const device itype*, device itype*, const device int*,             \
      const device int*, const device uint*, const device uint*,         \
      const constant int&, const constant int&, const constant int&,     \
      PIE_KV_LAYOUT_TYPES uint2);

instantiate_index_block_mean_paged(bfloat16, bfloat)


constant int POOL_ATTN_BLOCK = 128;

constant int POOL_HEAD_MAX = 512;
// `pool_lse_selected_paged`'s threadgroup: eight simdgroups over the keys.
constant int POOL_SELECTED_BLOCK = 256;

[[kernel]] void pool_lse_paged(
    const device bfloat* q            [[buffer(0)]],
    const device bfloat* comp_kv_pages[[buffer(1)]],
    device bfloat* o                  [[buffer(2)]],
    device float* lse_out             [[buffer(3)]],
    const device int* positions       [[buffer(4)]],
    const device uint* page_indices   [[buffer(5)]],
    const device uint* page_indptr    [[buffer(6)]],
    const device int* req_of_token    [[buffer(7)]],
    const constant int& num_q_heads   [[buffer(8)]],
    const constant int& head_dim      [[buffer(9)]],
    const constant int& ratio         [[buffer(10)]],
    const constant int& page_size     [[buffer(11)]],
    const constant float& scale       [[buffer(12)]],
    const constant int& pitch         [[buffer(13)]],
    const constant ulong& k_page_stride [[buffer(14)]],
    const constant ulong& v_page_stride [[buffer(15)]],
    const constant ulong& k_offset [[buffer(16)]],
    const constant ulong& v_offset [[buffer(17)]],
    uint3 tgpos    [[threadgroup_position_in_grid]],
    uint3 lid      [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group[[simdgroup_index_in_threadgroup]]) {
  const int qi = int(tgpos.y);
  const int q_head = int(tgpos.z);
  const int tid = int(lid.x);

  threadgroup float q_smem[POOL_HEAD_MAX];
  threadgroup float partials[4];
  threadgroup float bcast[1];

  const int req = req_of_token[qi];
  const int qpos = positions[qi];
  const int num_visible = (qpos + 1) / ratio;

  const device bfloat* q_row =
      q + (size_t(qi) * size_t(num_q_heads) + size_t(q_head)) * size_t(head_dim);
  for (int d = tid; d < head_dim; d += POOL_ATTN_BLOCK) {
    q_smem[d] = float(q_row[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device bfloat* o_row =
      o + (size_t(qi) * size_t(num_q_heads) + size_t(q_head)) * size_t(head_dim);

  if (num_visible <= 0) {
    for (int d = tid; d < head_dim; d += POOL_ATTN_BLOCK) {
      o_row[d] = bfloat(0.0f);
    }
    if (tid == 0) {
      lse_out[qi * num_q_heads + q_head] = -INFINITY;
    }
    return;
  }

  float local_max = -INFINITY;
  for (int c = tid; c < num_visible; c += POOL_ATTN_BLOCK) {
    const device bfloat* k_row =
        pie_kv_plane(comp_kv_pages, k_offset) +
        pool_paged_cell(page_indices, page_indptr, req, (c + 1) * ratio - head_dim / pitch,
                        page_size, k_page_stride / sizeof(bfloat), size_t(pitch), sizeof(bfloat));
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += q_smem[d] * float(k_row[d]);
    }
    local_max = max(local_max, dot * scale);
  }
  {
    float m = simd_max(local_max);
    if (simd_lane == 0) partials[simd_group] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
      float v = (simd_lane < 4) ? partials[simd_lane] : -INFINITY;
      v = simd_max(v);
      if (simd_lane == 0) bcast[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float row_max = bcast[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int dims_per_thread = (head_dim + POOL_ATTN_BLOCK - 1) / POOL_ATTN_BLOCK;
  float acc[8] = {0};
  float local_z = 0.0f;

  for (int c = 0; c < num_visible; ++c) {
    const device bfloat* k_row =
        pie_kv_plane(comp_kv_pages, k_offset) +
        pool_paged_cell(page_indices, page_indptr, req, (c + 1) * ratio - head_dim / pitch,
                        page_size, k_page_stride / sizeof(bfloat), size_t(pitch), sizeof(bfloat));
    float dot = 0.0f;
    for (int d = tid; d < head_dim; d += POOL_ATTN_BLOCK) {
      dot += q_smem[d] * float(k_row[d]);
    }
    float s = simd_sum(dot);
    if (simd_lane == 0) partials[simd_group] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
      float v = (simd_lane < 4) ? partials[simd_lane] : 0.0f;
      v = simd_sum(v);
      if (simd_lane == 0) bcast[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w = precise::exp(bcast[0] * scale - row_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local_z += w;
    for (int i = 0; i < dims_per_thread; ++i) {
      const int d = tid + i * POOL_ATTN_BLOCK;
      if (d < head_dim) {
        acc[i] += w * float(k_row[d]);
      }
    }
  }

  const float inv_z = local_z > 0.0f ? 1.0f / local_z : 0.0f;
  if (tid == 0) {
    const float kLog2e = 1.44269504088896340736f;
    lse_out[qi * num_q_heads + q_head] =
        local_z > 0.0f ? ((precise::log(local_z) + row_max) * kLog2e) : -INFINITY;
  }
  for (int i = 0; i < dims_per_thread; ++i) {
    const int d = tid + i * POOL_ATTN_BLOCK;
    if (d < head_dim) {
      o_row[d] = bfloat(acc[i] * inv_z);
    }
  }
}

[[kernel]] void pool_lse_selected_paged(
    const device bfloat* q            [[buffer(0)]],
    const device bfloat* comp_kv_pages[[buffer(1)]],
    const device int* selection       [[buffer(2)]],
    device bfloat* o                  [[buffer(3)]],
    device float* lse_out             [[buffer(4)]],
    const device int* positions       [[buffer(5)]],
    const device uint* page_indices   [[buffer(6)]],
    const device uint* page_indptr    [[buffer(7)]],
    const device int* req_of_token    [[buffer(8)]],
    const constant int& num_q_heads   [[buffer(9)]],
    const constant int& head_dim      [[buffer(10)]],
    const constant int& ratio         [[buffer(11)]],
    const constant int& top_k         [[buffer(12)]],
    const constant int& page_size     [[buffer(13)]],
    const constant float& scale       [[buffer(14)]],
    const constant int& pitch         [[buffer(15)]],
    const constant ulong& k_page_stride [[buffer(16)]],
    const constant ulong& v_page_stride [[buffer(17)]],
    const constant ulong& k_offset [[buffer(18)]],
    const constant ulong& v_offset [[buffer(19)]],
    uint3 tgpos    [[threadgroup_position_in_grid]],
    uint3 lid      [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group[[simdgroup_index_in_threadgroup]]) {
  // Each simdgroup walks every eighth selected key, its lanes splitting the
  // head's dims, with an online softmax; the eight merge at the end. A key
  // costs a simd reduction, not three threadgroup barriers in series.
  constexpr int GROUPS = POOL_SELECTED_BLOCK / 32;
  constexpr int DIMS_PER_LANE = POOL_HEAD_MAX / 32;
  const int qi = int(tgpos.y);
  const int q_head = int(tgpos.z);
  const int tid = int(lid.x);

  threadgroup float q_smem[POOL_HEAD_MAX];
  threadgroup float group_max[GROUPS];
  threadgroup float group_z[GROUPS];
  threadgroup float group_acc[GROUPS][POOL_HEAD_MAX];
  threadgroup int first_gap[1];

  const int req = req_of_token[qi];
  const int qpos = positions[qi];
  const int num_visible = (qpos + 1) / ratio;
  const device int* srow = selection + size_t(qi) * size_t(top_k);

  const device bfloat* q_row =
      q + (size_t(qi) * size_t(num_q_heads) + size_t(q_head)) * size_t(head_dim);
  for (int d = tid; d < head_dim; d += POOL_SELECTED_BLOCK) {
    q_smem[d] = float(q_row[d]);
  }
  if (tid == 0) first_gap[0] = top_k;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device bfloat* o_row =
      o + (size_t(qi) * size_t(num_q_heads) + size_t(q_head)) * size_t(head_dim);

  if (num_visible <= 0) {
    for (int d = tid; d < head_dim; d += POOL_SELECTED_BLOCK) {
      o_row[d] = bfloat(0.0f);
    }
    if (tid == 0) {
      lse_out[qi * num_q_heads + q_head] = -INFINITY;
    }
    return;
  }

  // The selection ends at its first negative id: nothing past it is read.
  for (int n = tid; n < top_k; n += POOL_SELECTED_BLOCK) {
    if (srow[n] < 0) {
      atomic_fetch_min_explicit((threadgroup atomic_int*)first_gap, n, memory_order_relaxed);
      break;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int ids = first_gap[0];

  float m = -INFINITY;
  float z = 0.0f;
  float acc[DIMS_PER_LANE];
  for (int i = 0; i < DIMS_PER_LANE; ++i) acc[i] = 0.0f;

  // Two keys an iteration: their loads and reductions overlap.
  const device bfloat* plane = pie_kv_plane(comp_kv_pages, k_offset);
  const size_t page_elems = k_page_stride / sizeof(bfloat);
  for (int n = int(simd_group); n < ids; n += 2 * GROUPS) {
    const int c0 = srow[n];
    const int n1 = n + GROUPS;
    const int c1 = n1 < ids ? srow[n1] : num_visible;
    const bool use0 = c0 < num_visible;
    const bool use1 = c1 < num_visible;
    if (!use0 && !use1) continue;
    const device bfloat* k0 = plane + pool_paged_cell(page_indices, page_indptr, req,
        (use0 ? c0 + 1 : c1 + 1) * ratio - head_dim / pitch, page_size, page_elems,
        size_t(pitch), sizeof(bfloat));
    const device bfloat* k1 = plane + pool_paged_cell(page_indices, page_indptr, req,
        (use1 ? c1 + 1 : c0 + 1) * ratio - head_dim / pitch, page_size, page_elems,
        size_t(pitch), sizeof(bfloat));
    float kv0[DIMS_PER_LANE];
    float kv1[DIMS_PER_LANE];
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
      const int d = int(simd_lane) + 32 * i;
      const bool in = d < head_dim;
      kv0[i] = in ? float(k0[d]) : 0.0f;
      kv1[i] = in ? float(k1[d]) : 0.0f;
      const float qd = in ? q_smem[d] : 0.0f;
      dot0 += qd * kv0[i];
      dot1 += qd * kv1[i];
    }
    const float s0 = use0 ? simd_sum(dot0) * scale : -INFINITY;
    const float s1 = use1 ? simd_sum(dot1) * scale : -INFINITY;
    const float top = max(s0, s1);
    if (top > m) {
      const float rescale = precise::exp(m - top);
      z *= rescale;
      for (int i = 0; i < DIMS_PER_LANE; ++i) acc[i] *= rescale;
      m = top;
    }
    const float w0 = use0 ? precise::exp(s0 - m) : 0.0f;
    const float w1 = use1 ? precise::exp(s1 - m) : 0.0f;
    z += w0 + w1;
    for (int i = 0; i < DIMS_PER_LANE; ++i) acc[i] += w0 * kv0[i] + w1 * kv1[i];
  }

  if (simd_lane == 0) {
    group_max[simd_group] = m;
    group_z[simd_group] = z;
  }
  for (int i = 0; i < DIMS_PER_LANE; ++i) {
    const int d = int(simd_lane) + 32 * i;
    if (d < head_dim) group_acc[simd_group][d] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float row_max = -INFINITY;
  for (int g = 0; g < GROUPS; ++g) row_max = max(row_max, group_max[g]);
  if (!isfinite(row_max)) {
    for (int d = tid; d < head_dim; d += POOL_SELECTED_BLOCK) {
      o_row[d] = bfloat(0.0f);
    }
    if (tid == 0) {
      lse_out[qi * num_q_heads + q_head] = -INFINITY;
    }
    return;
  }
  float weight[GROUPS];
  float total = 0.0f;
  for (int g = 0; g < GROUPS; ++g) {
    weight[g] = isfinite(group_max[g]) ? precise::exp(group_max[g] - row_max) : 0.0f;
    total += group_z[g] * weight[g];
  }
  const float inv_z = total > 0.0f ? 1.0f / total : 0.0f;
  if (tid == 0) {
    const float kLog2e = 1.44269504088896340736f;
    lse_out[qi * num_q_heads + q_head] =
        total > 0.0f ? ((precise::log(total) + row_max) * kLog2e) : -INFINITY;
  }
  for (int d = tid; d < head_dim; d += POOL_SELECTED_BLOCK) {
    float sum = 0.0f;
    for (int g = 0; g < GROUPS; ++g) sum += group_acc[g][d] * weight[g];
    o_row[d] = bfloat(sum * inv_z);
  }
}

// Bounded replay's floors (DeepSeek-V4.1's Causal Encoder-Decoder): a lane's
// least position whose window keys its decoder layers hold. With `mark` the
// lanes' rows are a prompt's encoder-only ones (a thread a lane): its state
// takes the position past its last row. Without, every row (a thread a row)
// reads the floor its lane's state holds (0 for a lane with no slot).
[[kernel]] void replay_floor(
    const device int* positions   [[buffer(0)]],
    device int* state             [[buffer(1)]],
    const device int* slots       [[buffer(2)]],
    const device uint* indptr     [[buffer(3)]],
    device int* floors            [[buffer(4)]],
    const constant int& stride    [[buffer(5)]],
    const constant int& rows      [[buffer(6)]],
    const constant int& lanes     [[buffer(7)]],
    const constant int& mark      [[buffer(8)]],
    const device ulong* map       [[buffer(9)]],
    uint t [[thread_position_in_grid]]) {
  // A lane's floor is one uncuttable piece of its record.
  (void)stride;
  if (mark == 0) {
    if (int(t) >= rows) return;
    const int slot = slots[t];
    floors[t] = slot >= 0 ? state[pie_state_slot(map, uint(slot))] : 0;
    return;
  }
  if (int(t) >= lanes) return;
  const int t0 = int(indptr[t]);
  const int n = int(indptr[t + 1]) - t0;
  if (n <= 0) return;
  const int floor = positions[t0 + n - 1] + 1;
  for (int i = 0; i < n; ++i) floors[t0 + i] = floor;
  const int slot = slots[t0];
  if (slot >= 0) state[pie_state_slot(map, uint(slot))] = floor;
}
