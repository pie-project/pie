#include <metal_stdlib>
#include "../prim/kv_page.h"
using namespace metal;

kernel void rs_copy_words(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    const constant uint& words [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= words) return;
  dst[tid] = src[tid];
}

// Up to four word copies in one launch: row `y` of the grid is copy `y`.
// The copies one recurrent op lands are disjoint, so they run side by side.
kernel void rs_copy_words4(
    const device uint* src0 [[buffer(0)]],
    device uint* dst0 [[buffer(1)]],
    const device uint* src1 [[buffer(2)]],
    device uint* dst1 [[buffer(3)]],
    const device uint* src2 [[buffer(4)]],
    device uint* dst2 [[buffer(5)]],
    const device uint* src3 [[buffer(6)]],
    device uint* dst3 [[buffer(7)]],
    const constant uint& words0 [[buffer(8)]],
    const constant uint& words1 [[buffer(9)]],
    const constant uint& words2 [[buffer(10)]],
    const constant uint& words3 [[buffer(11)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint w = tid.x;
  switch (tid.y) {
    case 0: if (w < words0) dst0[w] = src0[w]; break;
    case 1: if (w < words1) dst1[w] = src1[w]; break;
    case 2: if (w < words2) dst2[w] = src2[w]; break;
    default: if (w < words3) dst3[w] = src3[w]; break;
  }
}

// Word `w` of extended row `e` of a lane's plane in its buffer, through its
// page table row `pages` (the in-page token of its first extended row, then
// the slots of the pages its rows touch), as the fire resolved it.
inline device uint* rs_buffered_words(
    device uchar* slab, const device int* pages, uint e, uint page_tokens, uint page_bytes,
    uint row_words) {
  const uint at = uint(pages[0]) + e;
  return reinterpret_cast<device uint*>(
      pie_page(slab, uint(pages[1 + at / page_tokens]), page_bytes, 1) +
      size_t(at % page_tokens) * row_words * 4);
}

// A plane's extended rows, each lane's through its page table row: the rows
// it carries in read from its buffer, then its own, which land there too. A
// beam's pages are known to that table alone (`beam_step` resolves them).
// A thread a (word, row, lane).
kernel void rs_extend_paged(
    const device uint* own [[buffer(0)]],
    device uint* ext [[buffer(1)]],
    device uchar* slab [[buffer(2)]],
    const device int* page_table [[buffer(3)]],
    const constant uint& page_tokens [[buffer(4)]],
    const constant uint& page_bytes [[buffer(5)]],
    const constant uint& row_words [[buffer(6)]],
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
  device uint* to = ext + size_t(begin + e) * row_words + w;
  if (e < carried) {
    if (pages[0] >= 0) {
      *to = rs_buffered_words(slab, pages, e, page_tokens, page_bytes, row_words)[w];
    }
    return;
  }
  const uint word = own[size_t(uint(indptr[r]) + e - carried) * row_words + w];
  *to = word;
  if (pages[0] >= 0) {
    const uint at = uint(replay[lane0 + r]) + e - carried;
    rs_buffered_words(slab, pages, at, page_tokens, page_bytes, row_words)[w] = word;
  }
}

// Each lane's own rows of a plane into its buffer, through its page table
// row, past the rows it carries in. A thread a (word, row, lane).
kernel void rs_scatter_paged(
    const device uint* own [[buffer(0)]],
    device uchar* slab [[buffer(1)]],
    const device int* page_table [[buffer(2)]],
    const constant uint& page_tokens [[buffer(3)]],
    const constant uint& page_bytes [[buffer(4)]],
    const constant uint& row_words [[buffer(5)]],
    const constant uint& page_ints [[buffer(6)]],
    const device int* indptr [[buffer(7)]],
    const device int* replay [[buffer(8)]],
    const constant uint& lane0 [[buffer(9)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint w = tid.x, e = tid.y, r = tid.z;
  const device int* pages = page_table + size_t(lane0 + r) * page_ints;
  if (e >= uint(indptr[r + 1] - indptr[r]) || pages[0] < 0) return;
  rs_buffered_words(slab, pages, uint(replay[lane0 + r]) + e, page_tokens, page_bytes,
                    row_words)[w] = own[size_t(uint(indptr[r]) + e) * row_words + w];
}
