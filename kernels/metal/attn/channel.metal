#include <metal_simdgroup>
#include "../conv/grid.h"

// `attn.channel`: attention over the channels of each group of `dim` within each clip of a voxel
// grid. Two passes over a `[clips, C, dim]` f32 table of weights:
//   1. `channel_scores`: a simdgroup a (clip, channel i), its threads the clip's rows, landing the
//      softmax over j of sum_r q[r, i] k[r, j] / sqrt(n);
//   2. `channel_mix`:    a thread an output cell, sum_j weight[i, j] v[r, j].

[[kernel, max_total_threads_per_threadgroup(32)]] void channel_scores(
    const device bfloat* q            [[buffer(0)]],
    const device bfloat* k            [[buffer(1)]],
    const device int* grid            [[buffer(2)]],
    device float* weights             [[buffer(3)]],
    const constant int& rows          [[buffer(4)]],
    const constant int& c             [[buffer(5)]],
    const constant int& dim           [[buffer(6)]],
    const constant int& base          [[buffer(7)]],
    uint2 at                          [[threadgroup_position_in_grid]],
    uint simd_lid                     [[thread_index_in_simdgroup]]) {
  constexpr int MOST = 64;
  const SpatialClip g = clip_at(grid, int(at.y));
  const int n = clip_voxels(g);
  const int first = g.off - base;
  if (n <= 0 || first < 0 || first + n > rows) return;
  const int i = int(at.x);
  const int group = i / dim * dim;

  float acc[MOST];
  for (int j = 0; j < dim; ++j) acc[j] = 0.0f;
  for (int r = first + int(simd_lid); r < first + n; r += 32) {
    const float x = float(q[size_t(r) * c + i]);
    const device bfloat* kr = k + size_t(r) * c + group;
    for (int j = 0; j < dim; ++j) acc[j] += x * float(kr[j]);
  }
  const float scale = 1.0f / sqrt(float(n));
  float most = -INFINITY;
  for (int j = 0; j < dim; ++j) {
    acc[j] = simd_sum(acc[j]) * scale;
    most = max(most, acc[j]);
  }
  if (simd_lid != 0) return;
  float sum = 0.0f;
  for (int j = 0; j < dim; ++j) {
    acc[j] = exp(acc[j] - most);
    sum += acc[j];
  }
  device float* out = weights + (size_t(at.y) * c + i) * dim;
  for (int j = 0; j < dim; ++j) out[j] = acc[j] / sum;
}

[[kernel]] void channel_mix(
    const device float* weights       [[buffer(0)]],
    const device bfloat* v            [[buffer(1)]],
    const device int* grid            [[buffer(2)]],
    device bfloat* y                  [[buffer(3)]],
    const constant int& clips         [[buffer(4)]],
    const constant int& c             [[buffer(5)]],
    const constant int& dim           [[buffer(6)]],
    const constant int& base          [[buffer(7)]],
    uint2 at                          [[thread_position_in_grid]]) {
  const int i = int(at.x), r = int(at.y);
  SpatialClip g;
  const int clip = clip_of(grid, clips, r + base, g);
  float sum = 0.0f;
  if (clip >= 0) {
    const device float* w = weights + (size_t(clip) * c + i) * dim;
    const device bfloat* vr = v + size_t(r) * c + i / dim * dim;
    for (int j = 0; j < dim; ++j) sum += w[j] * float(vr[j]);
  }
  y[size_t(r) * c + i] = bfloat(sum);
}
