#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void split_rows(
    const device T* src           [[buffer(0)]],
    device T* left                [[buffer(1)]],
    device T* right               [[buffer(2)]],
    const constant int& left_dim  [[buffer(3)]],
    const constant int& right_dim [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int total = left_dim + right_dim;
  const int c = int(tid.x);

  if (c >= total) {
    return;
  }
  const size_t row = size_t(tid.y);
  const T value = src[row * size_t(total) + size_t(c)];
  if (c < left_dim) {
    left[row * size_t(left_dim) + size_t(c)] = value;
  } else {
    right[row * size_t(right_dim) + size_t(c - left_dim)] = value;
  }
}

#define instantiate_split_rows(name, itype)                                 \
  template [[host_name("split_rows_" #name)]]                               \
  [[kernel]] void split_rows<itype>(                                        \
      const device itype*, device itype*, device itype*,                    \
      const constant int&, const constant int&, uint2);

// A cut moves its elements' bits, whatever they mean: one instance a width.
instantiate_split_rows(b8, uchar)
instantiate_split_rows(b16, ushort)
instantiate_split_rows(b32, uint)
instantiate_split_rows(b64, ulong)

template <typename T>
[[kernel]] void select_slice(
    const device T* table      [[buffer(0)]],
    device T* y                [[buffer(1)]],
    const constant int& stride [[buffer(2)]],
    const constant int& offset [[buffer(3)]],
    const constant int& width  [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  if (c >= width) {
    return;
  }
  const size_t row = size_t(tid.y);
  y[row * size_t(width) + size_t(c)] =
      table[row * size_t(stride) + size_t(offset) + size_t(c)];
}

#define instantiate_select_slice(name, itype)                               \
  template [[host_name("select_slice_" #name)]]                             \
  [[kernel]] void select_slice<itype>(                                      \
      const device itype*, device itype*, const constant int&,              \
      const constant int&, const constant int&, uint2);

instantiate_select_slice(b8, uchar)
instantiate_select_slice(b16, ushort)
instantiate_select_slice(b32, uint)
instantiate_select_slice(b64, ulong)

// `x`'s `width` columns land at column `offset` of `y`'s `stride`-wide rows.
template <typename T>
[[kernel]] void place_cols(
    const device T* x          [[buffer(0)]],
    device T* y                [[buffer(1)]],
    const constant int& stride [[buffer(2)]],
    const constant int& offset [[buffer(3)]],
    const constant int& width  [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  if (c >= width) {
    return;
  }
  const size_t row = size_t(tid.y);
  y[row * size_t(stride) + size_t(offset) + size_t(c)] =
      x[row * size_t(width) + size_t(c)];
}

#define instantiate_place_cols(name, itype)                                 \
  template [[host_name("place_cols_" #name)]]                               \
  [[kernel]] void place_cols<itype>(                                        \
      const device itype*, device itype*, const constant int&,              \
      const constant int&, const constant int&, uint2);

instantiate_place_cols(bfloat16, bfloat)

instantiate_place_cols(float32, float)

// Integer columns (a router's routes read back to the host) land bit for bit.
instantiate_place_cols(int32, int)
