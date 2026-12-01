// Tensor-parallel exchange kernels over a group's shared slots
// (backend-metal `tp`): every rank's slots lie `[rank][slot]` in one buffer
// bound from the exchange's parity. Sums run in rank order and accumulate in
// f32, so every rank lands the same bits.
#include <metal_stdlib>
using namespace metal;

// One rank's operand into its slot: `dst[i] = src[i]` for `n` elements.
template <typename T>
[[kernel]] void tp_copy(
    const device T* src [[buffer(0)]],
    device T* dst       [[buffer(1)]],
    const constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) {
    dst[i] = src[i];
  }
}

// The sum over every rank's slot, from `offset` within each: `out[i] =
// sum_r slots[r * stride + offset + i]`, in rank order.
template <typename T>
[[kernel]] void tp_sum(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& n      [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& offset [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) {
    return;
  }
  float acc = 0.0f;
  for (uint r = 0; r < world; ++r) {
    acc += float(slots[size_t(r) * stride + offset + i]);
  }
  out[i] = T(acc);
}

// A chunk of every rank's operand into its place, rank after rank: rank r's
// operand of `total` elements lies at `r * total`, and this chunk of `n` of
// its elements at `offset` within it: `out[r * total + offset + i] =
// slots[r * stride + i]`.
template <typename T>
[[kernel]] void tp_gather(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& n      [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& total  [[buffer(5)]],
    const constant uint& offset [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint i = tid.x;
  const uint r = tid.y;
  if (i < n && r < world) {
    out[size_t(r) * total + offset + i] = slots[size_t(r) * stride + i];
  }
}

// A chunk of `rows` rows of every rank's `width`-wide operand side by side
// in each row of `out`: row `row0 + r` of `out` is every rank's row, in rank
// order (a column-split value gathered whole): `out[(row0 + r) * world *
// width + w * width + c] = slots[w * stride + r * width + c]`.
template <typename T>
[[kernel]] void tp_gather_rows(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& width  [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& row0   [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint r = tid.y;
  const uint w = tid.z;
  if (c < width && w < world) {
    out[(size_t(row0) + r) * world * width + size_t(w) * width + c] =
        slots[size_t(w) * stride + size_t(r) * width + c];
  }
}

#define instantiate_tp(name, itype)                                   \
  template [[host_name("tp_copy_" #name)]] [[kernel]] void tp_copy<itype>( \
      const device itype*, device itype*, const constant uint&, uint);     \
  template [[host_name("tp_sum_" #name)]] [[kernel]] void tp_sum<itype>(   \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint);                                                               \
  template [[host_name("tp_gather_" #name)]] [[kernel]] void tp_gather<itype>( \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, uint2);                                        \
  template [[host_name("tp_gather_rows_" #name)]] [[kernel]] void tp_gather_rows<itype>( \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint3);

instantiate_tp(bfloat16, bfloat)
instantiate_tp(float16, half)
instantiate_tp(float32, float)

// Token ids move bit for bit (no float's flush of a small integer's bits).
template [[host_name("tp_copy_uint32")]] [[kernel]] void tp_copy<uint>(
    const device uint*, device uint*, const constant uint&, uint);
template [[host_name("tp_gather_uint32")]] [[kernel]] void tp_gather<uint>(
    const device uint*, device uint*, const constant uint&,
    const constant uint&, const constant uint&, const constant uint&,
    const constant uint&, uint2);
