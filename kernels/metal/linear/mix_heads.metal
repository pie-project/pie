#include <metal_stdlib>
using namespace metal;

// `y[t, n, d] = sum_h w[n, h] * act[t, h, d]`, accumulated in f32: an element
// a thread, `w` read `[n, h]` or, where `w_transposed` is 0, `[h, n]`.
[[kernel]] void mix_heads_bfloat16(
    const device bfloat* act          [[buffer(0)]],
    const device bfloat* w            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const constant uint& heads        [[buffer(3)]],
    const constant uint& n            [[buffer(4)]],
    const constant uint& dim          [[buffer(5)]],
    const constant uint& w_transposed [[buffer(6)]],
    uint3 at [[thread_position_in_grid]]) {
  const device bfloat* row = act + size_t(at.z) * size_t(heads) * size_t(dim) + at.x;
  const size_t first = w_transposed != 0u ? size_t(at.y) * size_t(heads) : size_t(at.y);
  const size_t step = w_transposed != 0u ? 1 : size_t(n);
  float sum = 0.0f;
  for (uint h = 0; h < heads; ++h) {
    sum += float(w[first + size_t(h) * step]) * float(row[size_t(h) * size_t(dim)]);
  }
  y[(size_t(at.z) * size_t(n) + at.y) * size_t(dim) + at.x] = bfloat(sum);
}
