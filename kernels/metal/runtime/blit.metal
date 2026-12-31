#include <metal_stdlib>
#include "../prim/kv_page.h"
using namespace metal;

// Each kernel here is one over a unit `T`: a word, and under `_halves` a
// 16-bit value, for rows of an odd count of them. Such a row's neighbour
// lies in its last word, so its copy loads and stores no other bytes.

template <typename T>
[[kernel]] void rs_copy_units(
    const device T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    const constant uint& units [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= units) return;
  dst[tid] = src[tid];
}

// Up to four copies in one launch: row `y` of the grid is copy `y`.
// The copies one recurrent op lands are disjoint, so they run side by side.
template <typename T>
[[kernel]] void rs_copy_units4(
    const device T* src0 [[buffer(0)]],
    device T* dst0 [[buffer(1)]],
    const device T* src1 [[buffer(2)]],
    device T* dst1 [[buffer(3)]],
    const device T* src2 [[buffer(4)]],
    device T* dst2 [[buffer(5)]],
    const device T* src3 [[buffer(6)]],
    device T* dst3 [[buffer(7)]],
    const constant uint& units0 [[buffer(8)]],
    const constant uint& units1 [[buffer(9)]],
    const constant uint& units2 [[buffer(10)]],
    const constant uint& units3 [[buffer(11)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint w = tid.x;
  switch (tid.y) {
    case 0: if (w < units0) dst0[w] = src0[w]; break;
    case 1: if (w < units1) dst1[w] = src1[w]; break;
    case 2: if (w < units2) dst2[w] = src2[w]; break;
    default: if (w < units3) dst3[w] = src3[w]; break;
  }
}

// Extended row `e` of a lane's plane in its buffer, through its page table
// row `pages` (the in-page token of its first extended row, then
// the slots of the pages its rows touch), as the fire resolved it.
template <typename T>
inline device T* rs_buffered_row(
    device uchar* slab, const device int* pages, uint e, uint page_tokens, uint page_bytes,
    uint row_units) {
  const uint at = uint(pages[0]) + e;
  return reinterpret_cast<device T*>(
      pie_page(slab, uint(pages[1 + at / page_tokens]), page_bytes, 1) +
      size_t(at % page_tokens) * row_units * sizeof(T));
}

// A plane's extended rows, each lane's through its page table row: the rows
// it carries in read from its buffer, then its own, which land there too. A
// beam's pages are known to that table alone (`beam_step` resolves them).
// A thread a (unit, row, lane).
template <typename T>
[[kernel]] void rs_extend_units(
    const device T* own [[buffer(0)]],
    device T* ext [[buffer(1)]],
    device uchar* slab [[buffer(2)]],
    const device int* page_table [[buffer(3)]],
    const constant uint& page_tokens [[buffer(4)]],
    const constant uint& page_bytes [[buffer(5)]],
    const constant uint& row_units [[buffer(6)]],
    const constant uint& page_ints [[buffer(7)]],
    const device int* indptr [[buffer(8)]],
    const device int* replay [[buffer(9)]],
    const device int* ext_replay [[buffer(10)]],
    const constant uint& lane0 [[buffer(11)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint w = tid.x, e = tid.y, r = tid.z;
  const uint carried = uint(ext_replay[lane0 + r]);
  const uint rows = uint(indptr[r + 1] - indptr[r]);
  if (e >= carried + rows) return;
  uint begin = uint(indptr[r]);
  for (uint j = 0; j < r; ++j) begin += uint(ext_replay[lane0 + j]);
  const device int* pages = page_table + size_t(lane0 + r) * page_ints;
  device T* to = ext + size_t(begin + e) * row_units + w;
  if (e < carried) {
    if (pages[0] >= 0) {
      *to = rs_buffered_row<T>(slab, pages, e, page_tokens, page_bytes, row_units)[w];
    }
    return;
  }
  const T unit = own[size_t(uint(indptr[r]) + e - carried) * row_units + w];
  *to = unit;
  if (pages[0] >= 0) {
    const uint at = uint(replay[lane0 + r]) + e - carried;
    rs_buffered_row<T>(slab, pages, at, page_tokens, page_bytes, row_units)[w] = unit;
  }
}

// Each lane's own rows of a plane into its buffer, through its page table
// row, past the rows it carries in. A thread a (unit, row, lane).
template <typename T>
[[kernel]] void rs_scatter_units(
    const device T* own [[buffer(0)]],
    device uchar* slab [[buffer(1)]],
    const device int* page_table [[buffer(2)]],
    const constant uint& page_tokens [[buffer(3)]],
    const constant uint& page_bytes [[buffer(4)]],
    const constant uint& row_units [[buffer(5)]],
    const constant uint& page_ints [[buffer(6)]],
    const device int* indptr [[buffer(7)]],
    const device int* replay [[buffer(8)]],
    const constant uint& lane0 [[buffer(9)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint w = tid.x, e = tid.y, r = tid.z;
  const device int* pages = page_table + size_t(lane0 + r) * page_ints;
  if (e >= uint(indptr[r + 1] - indptr[r]) || pages[0] < 0) return;
  rs_buffered_row<T>(slab, pages, uint(replay[lane0 + r]) + e, page_tokens, page_bytes,
                    row_units)[w] = own[size_t(uint(indptr[r]) + e) * row_units + w];
}

#define instantiate_kernel(name, func, T) \
  template [[host_name(name)]] [[kernel]] decltype(func<T>) func<T>;

instantiate_kernel("rs_copy_words", rs_copy_units, uint)
instantiate_kernel("rs_copy_words4", rs_copy_units4, uint)
instantiate_kernel("rs_extend_paged", rs_extend_units, uint)
instantiate_kernel("rs_scatter_paged", rs_scatter_units, uint)
instantiate_kernel("rs_copy_halves", rs_copy_units, ushort)
instantiate_kernel("rs_copy_halves4", rs_copy_units4, ushort)
instantiate_kernel("rs_extend_paged_halves", rs_extend_units, ushort)
instantiate_kernel("rs_scatter_paged_halves", rs_scatter_units, ushort)
