// The relative-position bias (`linear.rel_bias`, Inkling's): bias[row, h, d]
// = Σ_j r[row, h, j] · proj[j, d], f32, over each head's `d_rel` relative
// features and a [d_rel, extent] profile bank.
//
// One thread a distance of one row, over all its heads: the thread holds the
// bank's column at its distance in registers (`rel_d` values, the pipeline
// specialized at the bank's `d_rel`), reads each head's features (the same for
// the whole threadgroup, one row's) and lands one f32 a head. The bank is read
// once a row, not once a head, and each bias costs its `d_rel` multiplies and
// one coalesced store: the kernel runs at the rate it writes its plane.
#include <metal_stdlib>
using namespace metal;

// `d_rel`: the relative features a head. Index 13, past the kv layout's
// (`kv_page.h`, 0 to 11) and the routed qmv's (12), which every pipeline or
// that kernel sets.
constant uint rel_d [[function_constant(13)]];
// The most relative features a head this kernel holds in registers
// (`kernels_metal::linear::rel_bias::REL_D_MAX`).
constexpr constant uint REL_D_MAX = 32;

template <typename T>
[[kernel]] void rel_bias(
    const device T* r            [[buffer(0)]],
    const device T* proj         [[buffer(1)]],
    device float* bias           [[buffer(2)]],
    const constant uint& heads   [[buffer(3)]],
    const constant uint& extent  [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint d = pos.x;
  const uint row = pos.y;
  if (d >= extent) {
    return;
  }
  float column[REL_D_MAX];
  for (uint j = 0; j < rel_d; ++j) {
    column[j] = float(proj[size_t(j) * extent + d]);
  }
  const device T* features = r + size_t(row) * heads * rel_d;
  device float* out = bias + size_t(row) * heads * extent + d;
  for (uint h = 0; h < heads; ++h) {
    float acc = 0.0f;
    for (uint j = 0; j < rel_d; ++j) {
      acc += float(features[h * rel_d + j]) * column[j];
    }
    out[size_t(h) * extent] = acc;
  }
}

template [[host_name("rel_bias_bfloat16")]] [[kernel]] void rel_bias<bfloat>(
    const device bfloat*, const device bfloat*, device float*, const constant uint&,
    const constant uint&, uint2);
