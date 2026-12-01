// The relative-position bias (`linear.rel_bias`, Inkling's): bias[row, h, d]
// = Σ_j r[row, h, j] · proj[j, d], f32, over each head's `d_rel` relative
// features and a [d_rel, extent] profile bank. One thread a distance, a head
// and a row.
#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void rel_bias(
    const device T* r            [[buffer(0)]],
    const device T* proj         [[buffer(1)]],
    device float* bias           [[buffer(2)]],
    const constant uint& heads   [[buffer(3)]],
    const constant uint& d_rel   [[buffer(4)]],
    const constant uint& extent  [[buffer(5)]],
    uint3 pos [[thread_position_in_grid]]) {
  const uint d = pos.x;
  const uint h = pos.y;
  const uint row = pos.z;
  if (d >= extent || h >= heads) {
    return;
  }
  const device T* rr = r + (size_t(row) * heads + h) * d_rel;
  float acc = 0.0f;
  for (uint j = 0; j < d_rel; ++j) {
    acc += float(rr[j]) * float(proj[size_t(j) * extent + d]);
  }
  bias[(size_t(row) * heads + h) * extent + d] = acc;
}

template [[host_name("rel_bias_bfloat16")]] [[kernel]] void rel_bias<bfloat>(
    const device bfloat*, const device bfloat*, device float*, const constant uint&,
    const constant uint&, const constant uint&, uint3);
