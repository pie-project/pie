#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;
#include "voxel_window.h"

// A lane's two elements of its 8x8: row `fm`, columns `fn` and `fn + 1`.
template <typename T>
inline thread vec<T, 2> &lane_of(thread simdgroup_matrix<T, 8, 8> &block) {
  return reinterpret_cast<thread vec<T, 2> &>(block);
}

// `attn.voxel_window` on the simdgroup matrix unit: a simdgroup owns one head
// of a tile's 16 voxels (`VoxelTile`) and walks the union of their boxes 16
// keys at a time, a run along the width. A key outside a voxel's own box is
// dropped for it. `TD` is the head's width in eights.
template <int TD>
[[kernel, max_total_threads_per_threadgroup(128)]] void voxel_window_sg(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
    const device int *grid [[buffer(4)]], PIE_VOXEL_WINDOW_ARGS,
    uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
  const VoxelWindow p = PIE_VOXEL_WINDOW;
  VoxelTile tile;
  if (!tile.at(grid, p, int(at.y)))
    return;
  const short quad = lane / 4;
  const short fm = (quad & 4) + (lane / 2) % 4, fn = (quad & 2) * 2 + (lane % 2) * 2;
  const ulong stride = ulong(p.width);
  const ulong head = ulong(at.x * sgs + sg) * (TD * 8);
  const int last = p.rows - 1;
  // This lane's two voxels.
  const VoxelBox box[2] = {tile.box(fm), tile.box(fm + 8)};
  simdgroup_matrix<half, 8, 8> query[2][TD];
  float2 o[2][TD];
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    const device bfloat *from = q + ulong(box[i].row) * stride + head + fn;
#pragma unroll
    for (short d = 0; d < TD; ++d) {
      lane_of(query[i][d]) = half2(float2(from[d * 8], from[d * 8 + 1]) * p.sm_scale);
      o[i][d] = 0;
    }
  }
  float maxima[2] = {-1e30f, -1e30f}, totals[2] = {0, 0};

  for (VoxelRun run = tile.first(); tile.holds(run); tile.step(run)) {
    const int row = tile.row(run);
    simdgroup_matrix<float, 8, 8> score[2][2];
    simdgroup_matrix<half, 8, 8> weight[2][2];
#pragma unroll
    for (short g = 0; g < 2; ++g) {
      // (a run may pass its plane's end, and the rows')
      const device bfloat *a = k + ulong(min(row + 8 * g + fn, last)) * stride + head + fm;
      const device bfloat *b = k + ulong(min(row + 8 * g + fn + 1, last)) * stride + head + fm;
#pragma unroll
      for (short i = 0; i < 2; ++i)
        score[i][g] = simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
      for (short d = 0; d < TD; ++d) {
        simdgroup_matrix<half, 8, 8> keys;
        lane_of(keys) = half2(float2(a[d * 8], b[d * 8]));
#pragma unroll
        for (short i = 0; i < 2; ++i)
          simdgroup_multiply_accumulate(score[i][g], query[i][d], keys, score[i][g]);
      }
    }
    float factor[2];
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      float2 s[2];
#pragma unroll
      for (short g = 0; g < 2; ++g) {
        const bool2 held(box[i].holds(run, 8 * g + fn), box[i].holds(run, 8 * g + fn + 1));
        s[g] = select(float2(-1e30f), lane_of(score[i][g]), held);
      }
      const float2 pair = max(s[0], s[1]);
      float top = max(pair.x, pair.y);
      top = max(top, simd_shuffle_xor(top, ushort(1)));
      top = max(top, simd_shuffle_xor(top, ushort(8)));
      const float most = max(maxima[i], top);
      // A dropped score's weight is zero against any kept maximum; a voxel
      // that has kept nothing yet subtracts 0 instead.
      const float shift = most > -1e29f ? most : 0.0f;
      const float2 e0 = fast::exp(s[0] - shift), e1 = fast::exp(s[1] - shift);
      lane_of(weight[i][0]) = half2(e0);
      lane_of(weight[i][1]) = half2(e1);
      float sum = e0.x + e0.y + e1.x + e1.y;
      sum += simd_shuffle_xor(sum, ushort(1));
      sum += simd_shuffle_xor(sum, ushort(8));
      factor[i] = fast::exp(maxima[i] - shift);
      maxima[i] = most;
      totals[i] = totals[i] * factor[i] + sum;
    }
#pragma unroll
    for (short d = 0; d < TD; ++d) {
      simdgroup_matrix<float, 8, 8> mixed[2] = {simdgroup_matrix<float, 8, 8>(0.0f),
                                                simdgroup_matrix<float, 8, 8>(0.0f)};
#pragma unroll
      for (short g = 0; g < 2; ++g) {
        const device bfloat *from =
            v + ulong(min(row + 8 * g + fm, last)) * stride + head + d * 8 + fn;
        simdgroup_matrix<half, 8, 8> values;
        lane_of(values) = half2(float2(from[0], from[1]));
#pragma unroll
        for (short i = 0; i < 2; ++i)
          simdgroup_multiply_accumulate(mixed[i], weight[i][g], values, mixed[i]);
      }
#pragma unroll
      for (short i = 0; i < 2; ++i)
        o[i][d] = o[i][d] * factor[i] + lane_of(mixed[i]);
    }
  }
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    if (!box[i].live)
      continue;
    device bfloat *to = y + ulong(box[i].row) * stride + head + fn;
#pragma unroll
    for (short d = 0; d < TD; ++d) {
      const float2 mixed = o[i][d] / totals[i];
      to[d * 8] = bfloat(mixed.x);
      to[d * 8 + 1] = bfloat(mixed.y);
    }
  }
}

#define PIE_VOXEL_WINDOW_SG_POINT(name, td)                                                        \
  template [[host_name(name)]] [[kernel]] void voxel_window_sg<td>(                                \
      const device bfloat *, const device bfloat *, const device bfloat *, device bfloat *,        \
      const device int *, PIE_VOXEL_WINDOW_TYPES, uint2, ushort, ushort, ushort);
