#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void pool_rows(
    const device T* x         [[buffer(0)]],
    device T* y               [[buffer(1)]],
    const constant int& width [[buffer(2)]],
    const constant int& block [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const size_t c = size_t(tid.x);
  const size_t out = size_t(tid.y);
  const size_t base = out * size_t(block) * size_t(width);

  float acc = 0.0f;
  for (int r = 0; r < block; ++r) {
    acc += float(x[base + size_t(r) * size_t(width) + c]);
  }
  y[out * size_t(width) + c] = T(acc / float(block));
}

#define instantiate_pool_rows(name, itype)                            \
  template [[host_name("pool_rows_" #name)]]                          \
  [[kernel]] void pool_rows<itype>(                                   \
      const device itype*, device itype*, const constant int&,        \
      const constant int&, uint2);

instantiate_pool_rows(bfloat16, bfloat)

// One f32 row a lane of `x`'s rows, the segments `csr` bounds: the first
// (pooling 0), the last (1) or the mean (2); zeros for a lane of none.
template <typename T>
[[kernel]] void segment_pool(
    const device T* x           [[buffer(0)]],
    const device int* csr       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    const constant int& width   [[buffer(3)]],
    const constant int& x_rows  [[buffer(4)]],
    const constant int& lanes   [[buffer(5)]],
    const constant int& pooling [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  const int lane = int(tid.y);
  if (c >= width || lane >= lanes) return;
  const int lo = min(max(csr[lane], 0), x_rows);
  const int hi = min(max(csr[lane + 1], 0), x_rows);
  float v = 0.0f;
  if (hi > lo) {
    if (pooling == 0) {
      v = float(x[size_t(lo) * size_t(width) + size_t(c)]);
    } else if (pooling == 1) {
      v = float(x[size_t(hi - 1) * size_t(width) + size_t(c)]);
    } else {
      for (int r = lo; r < hi; ++r) {
        v += float(x[size_t(r) * size_t(width) + size_t(c)]);
      }
      v /= float(hi - lo);
    }
  }
  y[size_t(lane) * size_t(width) + size_t(c)] = v;
}

#define instantiate_segment_pool(name, itype)                         \
  template [[host_name("segment_pool_" #name)]]                       \
  [[kernel]] void segment_pool<itype>(                                \
      const device itype*, const device int*, device float*,          \
      const constant int&, const constant int&, const constant int&,  \
      const constant int&, uint2);

instantiate_segment_pool(bfloat16, bfloat)
instantiate_segment_pool(float32, float)

template <typename T>
[[kernel]] void merge_rows(
    const device T* x          [[buffer(0)]],
    device T* y                [[buffer(1)]],
    const constant int& merged [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]) {
  const size_t i = size_t(tid.y) * size_t(merged) + size_t(tid.x);
  y[i] = x[i];
}

#define instantiate_merge_rows(name, itype)                           \
  template [[host_name("merge_rows_" #name)]]                         \
  [[kernel]] void merge_rows<itype>(                                  \
      const device itype*, device itype*, const constant int&, uint2);

instantiate_merge_rows(bfloat16, bfloat)
