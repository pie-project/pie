#include <metal_stdlib>

using namespace metal;

#include "../prim/kv_page.h"

template <typename T>
[[kernel]] void kv_append_paged(
    const device T* k_new   [[buffer(0)]],
    const device T* v_new   [[buffer(1)]],
    device T* k_pages       [[buffer(2)]],
    device T* v_pages       [[buffer(3)]],
    const constant int& head_dim         [[buffer(5)]],

    const constant int& page_size        [[buffer(10)]],
    const constant int& n_kv_heads       [[buffer(12)]],
    const device uint* w_page            [[buffer(13)]],
    const device uint* w_off             [[buffer(14)]],

    const constant int& src_row_stride   [[buffer(15)]],
    const constant ulong& k_page_stride [[buffer(16)]],
    const constant ulong& v_page_stride [[buffer(17)]],
    const constant ulong& k_offset [[buffer(18)]],
    const constant ulong& v_offset [[buffer(19)]],
    uint3 tid [[thread_position_in_grid]]) {
  const int d = int(tid.x);
  const int h = int(tid.y);
  const int i = int(tid.z);
  if (d >= head_dim) return;

  const uint page = w_page[i];
  const size_t row_stride = size_t(n_kv_heads) * size_t(head_dim);
  const size_t in_row = size_t(w_off[i]) * row_stride + size_t(h) * size_t(head_dim) + size_t(d);
  const size_t k_dst = pie_page_at(page, k_page_stride / sizeof(T), sizeof(T)) + in_row;
  const size_t v_dst = pie_page_at(page, v_page_stride / sizeof(T), sizeof(T)) + in_row;
  k_pages = pie_kv_plane(k_pages, k_offset);
  v_pages = pie_kv_plane(v_pages, v_offset);
  const size_t src_row = src_row_stride > 0 ? size_t(src_row_stride) : row_stride;
  const size_t src = size_t(i) * src_row + size_t(h) * size_t(head_dim) + size_t(d);

  k_pages[k_dst] = k_new[src];
  v_pages[v_dst] = v_new[src];
}

#define instantiate_kv_append_paged(name, itype)                  \
  template [[host_name("kv_append_paged_" #name)]]                \
  [[kernel]] void kv_append_paged<itype>(                         \
      const device itype*, const device itype*, device itype*,    \
      device itype*, const constant int&, const constant int&,    \
      const constant int&, const device uint*,                    \
      const device uint*, const constant int&,      \
      PIE_KV_LAYOUT_TYPES uint3);

instantiate_kv_append_paged(bfloat16, bfloat)

// C2b — the QUANTIZING paged KV write. Where `kv_append_paged` copies one
// element per thread into a bf16 page, this packs one whole head (an N-block,
// N == head_dim) per threadgroup into the LOCKED v1 KV format: 4-bit symmetric
// absmax, one inline fp16 scale, N/2 + 2 bytes per head, offset-binary nibbles
// (store q+8). The block N is a PARAMETER (pie serves many head_dims); the
// kernel is stamped per N ∈ {128, 256}, and the dispatch selects it from the
// pool's head_dim.
//
// PRODUCTION SCALE REQUIREMENT (self-consistent): the fp16 scale is rounded
// FIRST and the codes are then quantized against that SAME fp16 scale, so the
// scale encode uses and the scale decode reads are identical — no systematic
// encode/decode mismatch. This is the one behavioural difference from the C2a
// pack kernel, which quantizes against the full-precision scale.
//
// One threadgroup per (kv head, token); the head_dim (== N) threads of the
// group reduce the block's absmax together, then the low N/2 threads each write
// one packed byte and thread 0 writes the fp16 scale. The launch MUST pin the
// x-extent (== head_dim) to N so every thread reaches each barrier — a head
// whose width is not a stamped block cannot pack and is refused on the host side.
#define KVP_LIM 7.0f

template <typename T, uint N>
[[kernel]] void kv_append_paged_pack_sym4(
    const device T* k_new   [[buffer(0)]],
    const device T* v_new   [[buffer(1)]],
    device uchar* k_pages   [[buffer(2)]],
    device uchar* v_pages   [[buffer(3)]],
    const constant int& head_dim         [[buffer(5)]],

    const constant int& page_size        [[buffer(10)]],
    const constant int& n_kv_heads       [[buffer(12)]],
    const device uint* w_page            [[buffer(13)]],
    const device uint* w_off             [[buffer(14)]],

    const constant int& src_row_stride   [[buffer(15)]],
    const constant ulong& k_page_stride [[buffer(16)]],
    const constant ulong& v_page_stride [[buffer(17)]],
    const constant ulong& k_offset [[buffer(18)]],
    const constant ulong& v_offset [[buffer(19)]],
    uint3 tid [[thread_position_in_grid]]) {
  constexpr uint NIB_BYTES = N / 2u;      // packed nibble bytes per block
  constexpr uint BYTES = NIB_BYTES + 2u;  // + one inline fp16 scale
  const uint d = tid.x;  // element within the head (== the N-block), [0, N)
  const uint h = tid.y;  // kv head
  const uint i = tid.z;  // token

  threadgroup float ak[N];
  threadgroup float av[N];
  threadgroup uchar nk[N];
  threadgroup uchar nv[N];

  const uint hd = uint(head_dim);
  const uint src_row =
      src_row_stride > 0 ? uint(src_row_stride) : uint(n_kv_heads) * hd;
  const uint src = i * src_row + h * hd + d;
  const float kx = float(k_new[src]);
  const float vx = float(v_new[src]);

  // Per-block absmax over the N threads (tree reduction).
  ak[d] = fabs(kx);
  av[d] = fabs(vx);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = N / 2u; stride > 0; stride >>= 1) {
    if (d < stride) {
      ak[d] = max(ak[d], ak[d + stride]);
      av[d] = max(av[d], av[d + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float absmax_k = ak[0];
  const float absmax_v = av[0];

  // Self-consistent scale: round to fp16 first, quantize against that fp16.
  const half hsk = half(absmax_k / KVP_LIM);
  const half hsv = half(absmax_v / KVP_LIM);
  const float sck = float(hsk);
  const float scv = float(hsv);
  const int qk = absmax_k > 0.0f ? int(round(clamp(kx / sck, -KVP_LIM, KVP_LIM))) : 0;
  const int qv = absmax_v > 0.0f ? int(round(clamp(vx / scv, -KVP_LIM, KVP_LIM))) : 0;
  nk[d] = uchar(qk + 8);  // offset-binary [1, 15]
  nv[d] = uchar(qv + 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Destination: one N/2+2-byte block per (slot, head); a slot's heads are
  // contiguous, so the whole slot is n_kv_heads * (N/2+2) bytes.
  const size_t in_page = (size_t(w_off[i]) * uint(n_kv_heads) + h) * BYTES;
  device uchar* kb = pie_kv_plane(k_pages, k_offset) + pie_page_at(w_page[i], k_page_stride, 1) + in_page;
  device uchar* vb = pie_kv_plane(v_pages, v_offset) + pie_page_at(w_page[i], v_page_stride, 1) + in_page;
  if (d < NIB_BYTES) {
    kb[d] = uchar((uint(nk[2 * d + 1]) << 4) | uint(nk[2 * d]));
    vb[d] = uchar((uint(nv[2 * d + 1]) << 4) | uint(nv[2 * d]));
  }
  if (d == 0) {
    const ushort bk = as_type<ushort>(hsk);
    const ushort bv = as_type<ushort>(hsv);
    kb[NIB_BYTES] = uchar(bk & 0xff);
    kb[NIB_BYTES + 1] = uchar((bk >> 8) & 0xff);
    vb[NIB_BYTES] = uchar(bv & 0xff);
    vb[NIB_BYTES + 1] = uchar((bv >> 8) & 0xff);
  }
}

#define instantiate_kv_append_paged_pack(name, itype, n)             \
  template [[host_name("kv_append_paged_pack_sym4_" #name "_d_" #n)]]\
  [[kernel]] void kv_append_paged_pack_sym4<itype, n##u>(            \
      const device itype*, const device itype*, device uchar*,       \
      device uchar*, const constant int&, const constant int&,       \
      const constant int&, const device uint*,                       \
      const device uint*, const constant int&,      \
      PIE_KV_LAYOUT_TYPES uint3);

instantiate_kv_append_paged_pack(bfloat16, bfloat, 128)
instantiate_kv_append_paged_pack(bfloat16, bfloat, 256)

// Each row's lane's last key position (`attn.kv_ends`): its kv extent (the
// lane's pages, the last `last_page_lens` deep) less one; -1 for a row of no
// lane.
kernel void attn_kv_ends(
    const device int* request_of_token [[buffer(0)]],
    const device uint* page_indptr     [[buffer(1)]],
    const device uint* last_page_lens  [[buffer(2)]],
    const constant int& page_size      [[buffer(3)]],
    device int* ends                   [[buffer(4)]],
    const constant uint& rows          [[buffer(5)]],
    uint t [[thread_position_in_grid]]) {
  if (t >= rows) return;
  const int req = request_of_token[t];
  if (req < 0) {
    ends[t] = -1;
    return;
  }
  const int pages = int(page_indptr[req + 1]) - int(page_indptr[req]);
  ends[t] = pages > 0 ? (pages - 1) * page_size + int(last_page_lens[req]) - 1 : -1;
}
