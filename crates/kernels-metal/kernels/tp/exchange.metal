// Tensor-parallel exchange kernels over a group's shared slots
// (engine-metal `tp`): every rank's slots lie `[rank][slot]` in one buffer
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

// Every rank's operand, rank after rank: `out[r * n + i] = slots[r * stride + i]`.
template <typename T>
[[kernel]] void tp_gather(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& n      [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint i = tid.x;
  const uint r = tid.y;
  if (i < n && r < world) {
    out[size_t(r) * n + i] = slots[size_t(r) * stride + i];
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
      const constant uint&, const constant uint&, uint2);

instantiate_tp(bfloat16, bfloat)
instantiate_tp(float16, half)
instantiate_tp(float32, float)
