#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../conv/grid.h"

// `attn.rel_pos`: Transformer-XL relative-position attention within each clip of a voxel grid, all
// heads in one. Three passes over two `[span, C]` f32 tables, `reach` the farthest a key lies from
// its query, row `t` of a table the distance `r = reach - 1 - t`:
//   1. `rel_pos_sinusoids`: P(r), interleaved [sin(r f_m), cos(r f_m)];
//   2. `rel_pos_project`:   R(r) = rel_k P(r), a simdgroup landing 16 distances by 16 columns;
//   3. `rel_pos_attention`: a simdgroup a (row, head), scoring key j as
//      ((q_i + u) k_j + (q_i + v) R(i - j)) sm_scale under a running softmax.

[[kernel]] void rel_pos_sinusoids(
    device float* pe                  [[buffer(0)]],
    const constant int& reach         [[buffer(1)]],
    const constant int& c             [[buffer(2)]],
    const constant float& base        [[buffer(3)]],
    uint2 at                          [[thread_position_in_grid]]) {
  const int m = int(at.x);
  const float r = float(reach - 1 - int(at.y));
  const float f = 1.0f / precise::pow(base, float(2 * m) / float(c));
  device float* row = pe + size_t(at.y) * c + 2 * m;
  row[0] = precise::sin(r * f);
  row[1] = precise::cos(r * f);
}

[[kernel]] void rel_pos_project(
    const device float* pe            [[buffer(0)]],
    const device bfloat* w            [[buffer(1)]],
    device float* out                 [[buffer(2)]],
    const constant int& c             [[buffer(3)]],
    uint2 tile                        [[threadgroup_position_in_grid]]) {
  const size_t o0 = size_t(tile.x) * 16;
  const size_t t0 = size_t(tile.y) * 16;
  simdgroup_float8x8 acc[2][2];
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) acc[a][b] = simdgroup_float8x8(0);
  for (int k = 0; k < c; k += 8) {
    simdgroup_float8x8 lhs[2];
    simdgroup_matrix<bfloat, 8, 8> rhs[2];
    for (int a = 0; a < 2; ++a) simdgroup_load(lhs[a], pe + (t0 + 8 * a) * c + k, c);
    for (int b = 0; b < 2; ++b) simdgroup_load(rhs[b], w + (o0 + 8 * b) * c + k, c, 0, true);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        simdgroup_multiply_accumulate(acc[a][b], lhs[a], rhs[b], acc[a][b]);
  }
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b)
      simdgroup_store(acc[a][b], out + (t0 + 8 * a) * c + o0 + 8 * b, c);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void rel_pos_attention(
    const device bfloat* q            [[buffer(0)]],
    const device bfloat* k            [[buffer(1)]],
    const device bfloat* v            [[buffer(2)]],
    const device int* grid            [[buffer(3)]],
    const device float* bias_u        [[buffer(4)]],
    const device float* bias_v        [[buffer(5)]],
    const device float* rel           [[buffer(6)]],
    device bfloat* y                  [[buffer(7)]],
    const constant int& clips         [[buffer(8)]],
    const constant int& rows          [[buffer(9)]],
    const constant int& reach         [[buffer(10)]],
    const constant int& heads         [[buffer(11)]],
    const constant int& dim           [[buffer(12)]],
    const constant int& chunk         [[buffer(13)]],
    const constant int& left          [[buffer(14)]],
    const constant int& base          [[buffer(15)]],
    const constant float& sm_scale    [[buffer(16)]],
    uint2 position                    [[threadgroup_position_in_grid]],
    uint simd_gid                     [[simdgroup_index_in_threadgroup]],
    uint simd_lid                     [[thread_index_in_simdgroup]]) {
  constexpr int MOST = 8;
  const int r = int(position.y) * 4 + int(simd_gid);
  if (r >= rows) return;
  // This thread's columns of the head: `col`, `col + 32`, ....
  const int per = dim / 32;
  const size_t c = size_t(heads) * dim;
  const size_t col = size_t(position.x) * dim + simd_lid;
  device bfloat* out = y + size_t(r) * c + col;

  SpatialClip g;
  if (clip_of(grid, clips, r + base, g) < 0) {
    for (int e = 0; e < per; ++e) out[32 * e] = bfloat(0);
    return;
  }
  const int first = g.off - base;
  int begin = first, end = first + clip_voxels(g);
  if (chunk > 0) {
    const int own = (r - first) / chunk;
    begin = first + max(own - left, 0) * chunk;
    end = min(first + (own + 1) * chunk, end);
  }

  float qu[MOST], qv[MOST], acc[MOST];
  const device bfloat* qr = q + size_t(r) * c + col;
  for (int e = 0; e < per; ++e) {
    const float x = float(qr[32 * e]);
    qu[e] = (x + bias_u[col + 32 * e]) * sm_scale;
    qv[e] = (x + bias_v[col + 32 * e]) * sm_scale;
    acc[e] = 0.0f;
  }
  float most = -INFINITY;
  float sum = 0.0f;
  for (int j = begin; j < end; ++j) {
    const device bfloat* kr = k + size_t(j) * c + col;
    const device float* pr = rel + size_t(reach - 1 - (r - j)) * c + col;
    float s = 0.0f;
    for (int e = 0; e < per; ++e) s += qu[e] * float(kr[32 * e]) + qv[e] * pr[32 * e];
    s = simd_sum(s);
    const float now = max(most, s);
    const float kept = exp(most - now);
    const float p = exp(s - now);
    most = now;
    sum = sum * kept + p;
    const device bfloat* vr = v + size_t(j) * c + col;
    for (int e = 0; e < per; ++e) acc[e] = acc[e] * kept + p * float(vr[32 * e]);
  }
  for (int e = 0; e < per; ++e) out[32 * e] = bfloat(acc[e] / sum);
}
