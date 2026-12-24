#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void row_gather(
    const device T* in            [[buffer(0)]],
    device T* out                 [[buffer(1)]],
    const device uint* rows       [[buffer(2)]],
    const constant uint& width    [[buffer(3)]],
    const constant uint& count    [[buffer(4)]],
    uint2 tid                     [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint i = tid.y;
  if (c >= width || i >= count) return;
  out[size_t(i) * size_t(width) + size_t(c)] =
      in[size_t(rows[i]) * size_t(width) + size_t(c)];
}

#define instantiate_row_gather(name, itype)                \
  template [[host_name("row_gather_" #name)]]              \
  [[kernel]] void row_gather<itype>(                       \
      const device itype*, device itype*,                  \
      const device uint*, const constant uint&,            \
      const constant uint&, uint2);

instantiate_row_gather(bfloat16, bfloat)

instantiate_row_gather(float32, float)

instantiate_row_gather(int32, int)

template <typename T>
[[kernel]] void row_scatter(
    const device T* in            [[buffer(0)]],
    device T* out                 [[buffer(1)]],
    const device uint* rows       [[buffer(2)]],
    const constant uint& width    [[buffer(3)]],
    const constant uint& count    [[buffer(4)]],
    uint2 tid                     [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint i = tid.y;
  if (c >= width || i >= count) return;
  out[size_t(rows[i]) * size_t(width) + size_t(c)] =
      in[size_t(i) * size_t(width) + size_t(c)];
}

#define instantiate_row_scatter(name, itype)               \
  template [[host_name("row_scatter_" #name)]]             \
  [[kernel]] void row_scatter<itype>(                      \
      const device itype*, device itype*,                  \
      const device uint*, const constant uint&,            \
      const constant uint&, uint2);

instantiate_row_scatter(bfloat16, bfloat)
instantiate_row_scatter(float32, float)

template <typename T>
[[kernel]] void row_scatter_live(
    const device T* in            [[buffer(0)]],
    device T* out                 [[buffer(1)]],
    const device int* rows        [[buffer(2)]],
    const constant uint& width    [[buffer(3)]],
    const constant uint& count    [[buffer(4)]],
    uint2 tid                     [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint i = tid.y;
  if (c >= width || i >= count) return;
  const int at = rows[i];
  if (at < 0) return;
  out[size_t(at) * size_t(width) + size_t(c)] =
      in[size_t(i) * size_t(width) + size_t(c)];
}

#define instantiate_row_scatter_live(name, itype)          \
  template [[host_name("row_scatter_live_" #name)]]        \
  [[kernel]] void row_scatter_live<itype>(                 \
      const device itype*, device itype*,                  \
      const device int*, const constant uint&,             \
      const constant uint&, uint2);

instantiate_row_scatter_live(bfloat16, bfloat)
instantiate_row_scatter_live(float32, float)

// Each lane's rows, those `bounds` states for its seat (`[first, end)`),
// pooled to one f32 row: the first (pooling 0), the last (1) or their mean
// (2); zeros for a lane of none.
template <typename T>
[[kernel]] void segment_pool(
    const device T* in            [[buffer(0)]],
    const device int* bounds      [[buffer(1)]],
    device float* out             [[buffer(2)]],
    const constant int& width     [[buffer(3)]],
    const constant int& in_rows   [[buffer(4)]],
    const constant int& seats     [[buffer(5)]],
    const constant int& pooling   [[buffer(6)]],
    uint2 tid                     [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  const int lane = int(tid.y);
  int lo = 0, hi = 0;
  if (lane < seats) {
    lo = clamp(bounds[2 * lane], 0, in_rows);
    hi = clamp(bounds[2 * lane + 1], 0, in_rows);
  }
  float v = 0.0f;
  if (hi > lo) {
    const int first = pooling == 1 ? hi - 1 : lo;
    const int last = pooling == 0 ? lo + 1 : hi;
    for (int r = first; r < last; ++r) {
      v += float(in[size_t(r) * size_t(width) + size_t(c)]);
    }
    v /= float(last - first);
  }
  out[size_t(lane) * size_t(width) + size_t(c)] = v;
}

#define instantiate_segment_pool(name, itype)              \
  template [[host_name("segment_pool_" #name)]]            \
  [[kernel]] void segment_pool<itype>(                     \
      const device itype*, const device int*,              \
      device float*, const constant int&,                  \
      const constant int&, const constant int&,            \
      const constant int&, uint2);

instantiate_segment_pool(bfloat16, bfloat)
instantiate_segment_pool(float32, float)
