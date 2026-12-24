#ifndef PIE_RAGGED_SPAN_H
#define PIE_RAGGED_SPAN_H
#include "../conv/grid.h"

constexpr constant int kMaskNone = 0;
constexpr constant int kMaskBias = 1;
constexpr constant int kMaskCustom = 2;

// Segment s keeps (qi, ki), each within the segment, where bit qi * kv_len + ki of its
// bits, from byte mask_indptr[s], is set.
inline bool custom_keeps(const device uchar* bits, const device int* mask_indptr, int s,
                         int qi, int ki, int kv_len) {
  const ulong cell = ulong(qi) * ulong(kv_len) + ulong(ki);
  return ((bits[size_t(mask_indptr[s]) + size_t(cell >> 3)] >> uint(cell & 7ul)) & 1u) != 0u;
}

// The segment `row` lies in, or -1.
inline int segment_of(const device int* indptr, int segments, int row) {
  const int first = indptr[0];
  const int total = indptr[segments];
  if (row < first || row >= total) return -1;
  int lo = 0;
  int hi = segments - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (indptr[mid] <= row) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

#endif
