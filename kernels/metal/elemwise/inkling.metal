// Inkling 2's elementwise composites (`fused.l2_clip`, `fused.message_mix`).
#include <metal_stdlib>
using namespace metal;

// Each head's vector of `head_dim`, times its per-channel `scale` where
// `scaled`, scaled down to L2 norm `threshold` where longer: `x · min(1, t /
// (‖x‖ + 1e-6))`, in f32. One simdgroup a head of a row.
template <typename T, typename S>
[[kernel]] void l2_clip(
    const device T* x               [[buffer(0)]],
    const device S* scale           [[buffer(1)]],
    device T* y                     [[buffer(2)]],
    const constant float& threshold [[buffer(3)]],
    const constant uint& head_dim   [[buffer(4)]],
    const constant uint& heads      [[buffer(5)]],
    const constant uint& scaled     [[buffer(6)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = gid % heads;
  const size_t base = size_t(gid) * size_t(head_dim);
  float ss = 0.0f;
  for (uint c = lane; c < head_dim; c += 32) {
    float v = float(x[base + c]);
    if (scaled != 0) v *= float(scale[size_t(head) * head_dim + c]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  const float f = min(threshold * (1.0f / (sqrt(ss) + 1e-6f)), 1.0f);
  for (uint c = lane; c < head_dim; c += 32) {
    float v = float(x[base + c]);
    if (scaled != 0) v *= float(scale[size_t(head) * head_dim + c]);
    y[base + c] = T(v * f);
  }
}

template [[host_name("l2_clip_bfloat16")]] [[kernel]] void l2_clip<bfloat, bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*, const constant float&,
    const constant uint&, const constant uint&, const constant uint&, uint, uint);

// The loop message gate `(1 - tanh(forget)) · h + tanh(gain) · m` in f32,
// bf16 in and out. One thread an element.
[[kernel]] void message_mix(
    const device bfloat* h       [[buffer(0)]],
    const device bfloat* m       [[buffer(1)]],
    const device bfloat* forget  [[buffer(2)]],
    const device bfloat* gain    [[buffer(3)]],
    device bfloat* y             [[buffer(4)]],
    const constant uint& width   [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= width) {
    return;
  }
  const size_t i = size_t(pos.y) * size_t(width) + size_t(pos.x);
  const float keep = precise::tanh(float(forget[i])) * -1.0f + 1.0f;
  y[i] = bfloat(keep * float(h[i]) + precise::tanh(float(gain[i])) * float(m[i]));
}

// An attention residual's softmax blend (`fused.res_blend`, Kimi K3's and
// Inkling 2's): `blocks` closed blocks and the prefix, each scored by its
// RMS-normed dot with `norm · proj`, the raw rows blended by their softmax,
// in f32. One threadgroup a row; up to twelve blocks, each bound on its own.
template <typename T>
[[kernel]] void res_blend_blocks(
    const device T* prefix       [[buffer(0)]],
    const device T* norm         [[buffer(1)]],
    const device T* proj         [[buffer(2)]],
    device T* out                [[buffer(3)]],
    const constant uint& blocks  [[buffer(4)]],
    const constant uint& width   [[buffer(5)]],
    const constant float& eps    [[buffer(6)]],
    const device T* b0  [[buffer(7)]],  const device T* b1  [[buffer(8)]],
    const device T* b2  [[buffer(9)]],  const device T* b3  [[buffer(10)]],
    const device T* b4  [[buffer(11)]], const device T* b5  [[buffer(12)]],
    const device T* b6  [[buffer(13)]], const device T* b7  [[buffer(14)]],
    const device T* b8  [[buffer(15)]], const device T* b9  [[buffer(16)]],
    const device T* b10 [[buffer(17)]], const device T* b11 [[buffer(18)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threads_per_threadgroup]]) {
  const device T* cand[13] = {b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, prefix};
  const uint n = blocks + 1;
  threadgroup float part[2][32];
  threadgroup float logit[13];
  const size_t base = size_t(row) * width;
  for (uint i = 0; i < n; ++i) {
    const device T* x = (i == blocks) ? prefix : cand[i];
    float ss = 0.0f, dot = 0.0f;
    for (uint c = lid; c < width; c += tg) {
      const float v = float(x[base + c]);
      ss += v * v;
      dot += v * float(norm[c]) * float(proj[c]);
    }
    ss = simd_sum(ss);
    dot = simd_sum(dot);
    if (lane == 0) {
      part[0][sg] = ss;
      part[1][sg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
      float s = 0.0f, d = 0.0f;
      for (uint g = 0; g < (tg + 31) / 32; ++g) {
        s += part[0][g];
        d += part[1][g];
      }
      logit[i] = d * rsqrt(s / float(width) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float most = logit[0];
  for (uint i = 1; i < n; ++i) most = max(most, logit[i]);
  float total = 0.0f;
  float weight[13];
  for (uint i = 0; i < n; ++i) {
    weight[i] = exp(logit[i] - most);
    total += weight[i];
  }
  for (uint c = lid; c < width; c += tg) {
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
      const device T* x = (i == blocks) ? prefix : cand[i];
      acc += (weight[i] / total) * float(x[base + c]);
    }
    out[base + c] = T(acc);
  }
}

#define instantiate_res_blend_blocks(name, type)                                    \
  template [[host_name("res_blend_blocks_" #name)]] [[kernel]] void                 \
  res_blend_blocks<type>(                                                           \
      const device type*, const device type*, const device type*, device type*,     \
      const constant uint&, const constant uint&, const constant float&,            \
      const device type*, const device type*, const device type*, const device type*, \
      const device type*, const device type*, const device type*, const device type*, \
      const device type*, const device type*, const device type*, const device type*, \
      uint, uint, uint, uint, uint);

instantiate_res_blend_blocks(bfloat16, bfloat)
instantiate_res_blend_blocks(float32, float)
