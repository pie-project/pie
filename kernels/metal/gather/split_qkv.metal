#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void split_qkv(
    const device T* packed [[buffer(0)]],
    device T* q            [[buffer(1)]],
    device T* k            [[buffer(2)]],
    device T* v            [[buffer(3)]],
    const constant uint& q_width  [[buffer(4)]],
    const constant uint& kv_width [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint packed_width = q_width + 2u * kv_width;
  const uint c = tid.x;

  if (c >= packed_width) {
    return;
  }
  const size_t row = size_t(tid.y);
  const T value = packed[row * size_t(packed_width) + size_t(c)];
  if (c < q_width) {
    q[row * size_t(q_width) + size_t(c)] = value;
  } else if (c < q_width + kv_width) {
    k[row * size_t(kv_width) + size_t(c - q_width)] = value;
  } else {
    v[row * size_t(kv_width) + size_t(c - q_width - kv_width)] = value;
  }
}

#define instantiate_split_qkv(name, itype)                                  \
  template [[host_name("split_qkv_" #name)]]                                \
  [[kernel]] void split_qkv<itype>(                                         \
      const device itype*, device itype*, device itype*, device itype*,     \
      const constant uint&, const constant uint&, uint2);

instantiate_split_qkv(bf16, bfloat)

// `split_qkv` from heads narrower than the cut's: `q_heads` queries, then
// `kv_heads` keys, each `qk_width` columns wide in the packed row, then as
// many values `v_width` wide, each landing `d` wide and zero past its width.
[[kernel]] void split_qkv_padded_bf16(
    const device bfloat* packed [[buffer(0)]],
    device bfloat* q            [[buffer(1)]],
    device bfloat* k            [[buffer(2)]],
    device bfloat* v            [[buffer(3)]],
    const constant uint& q_heads  [[buffer(4)]],
    const constant uint& kv_heads [[buffer(5)]],
    const constant uint& qk_width [[buffer(6)]],
    const constant uint& v_width  [[buffer(7)]],
    const constant uint& d        [[buffer(8)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint keys = (q_heads + kv_heads) * qk_width;
  const size_t src = size_t(tid.y) * size_t(keys + kv_heads * v_width);
  const uint c = tid.x % d;
  uint h = tid.x / d;
  device bfloat* out = q;
  uint of = q_heads;
  uint base = 0;
  uint width = qk_width;
  if (h >= q_heads) {
    h -= q_heads;
    out = k;
    of = kv_heads;
    base = q_heads * qk_width;
    if (h >= kv_heads) {
      h -= kv_heads;
      out = v;
      base = keys;
      width = v_width;
    }
  }
  out[size_t(tid.y) * size_t(of * d) + size_t(h * d + c)] =
      c < width ? packed[src + size_t(base + h * width + c)] : bfloat(0);
}
