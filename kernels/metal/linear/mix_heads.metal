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

// `y[t, h, n] = sum_k w[h, n, k] * act[t, h, k]`, accumulated in f32: an
// element a thread, each head's `w` read `[n, k]` or, where `w_transposed` is
// 0, `[k, n]`.
[[kernel]] void batched_matmul_bfloat16(
    const device bfloat* act          [[buffer(0)]],
    const device bfloat* w            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const constant uint& heads        [[buffer(3)]],
    const constant uint& len          [[buffer(4)]],
    const constant uint& n            [[buffer(5)]],
    const constant uint& w_transposed [[buffer(6)]],
    uint3 at [[thread_position_in_grid]]) {
  const size_t head = size_t(at.z) * size_t(heads) + at.y;
  const device bfloat* row = act + head * size_t(len);
  const size_t first = size_t(at.y) * size_t(n) * size_t(len) +
      (w_transposed != 0u ? size_t(at.x) * size_t(len) : size_t(at.x));
  const size_t step = w_transposed != 0u ? 1 : size_t(n);
  float sum = 0.0f;
  for (uint k = 0; k < len; ++k) {
    sum += float(w[first + size_t(k) * step]) * float(row[k]);
  }
  y[head * size_t(n) + at.x] = bfloat(sum);
}
