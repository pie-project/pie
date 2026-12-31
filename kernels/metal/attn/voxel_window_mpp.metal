#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "../prim/nax_frag.h"
#include "voxel_window.h"

// `attn.voxel_window` on the Metal 4 tensor ops, every operand in registers:
// a simdgroup owns one head of a tile's 16 voxels (`VoxelTile`) and walks the
// union of their boxes 32 keys at a time, two runs of 16 along the width. A
// key outside a voxel's own box is dropped for it. `TD` is the head's width in
// fragments of 16.
template <int TD>
[[kernel, max_total_threads_per_threadgroup(128)]] void voxel_window_nax(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], device bfloat *y [[buffer(3)]],
    const device int *grid [[buffer(4)]], PIE_VOXEL_WINDOW_ARGS,
    uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
  static_assert(TD % 2 == 0, "the output's fragments pair");
  const VoxelWindow p = PIE_VOXEL_WINDOW;
  VoxelTile tile;
  if (!tile.at(grid, p, int(at.y)))
    return;
  const short2 sc = nax_coord(lane);
  const ulong stride = ulong(p.width);
  const ulong head = ulong(at.x * sgs + sg) * (TD * 16);
  const int last = p.rows - 1;
  // This lane's two voxels.
  const VoxelBox box[2] = {tile.box(sc.y), tile.box(sc.y + 8)};
  const device bfloat *qrow[2];
  nax_frag<float> of[TD];
#pragma unroll
  for (short i = 0; i < 2; ++i)
    qrow[i] = q + ulong(box[i].row) * stride + head + sc.x;
#pragma unroll
  for (short d = 0; d < TD; ++d)
    of[d] = 0;
  float maxima[2] = {-1e30f, -1e30f}, totals[2] = {0, 0};
  const float log2_scale = p.sm_scale * M_LOG2E_F;

  VoxelRun next = tile.first();
  while (tile.holds(next)) {
    // Two runs a step; a step past the last run reads the first's cells again
    // and drops them.
    VoxelRun run[2];
    bool held[2];
#pragma unroll
    for (short f = 0; f < 2; ++f) {
      held[f] = tile.holds(next);
      run[f] = held[f] ? next : run[0];
      tile.step(next);
    }
    // (a run may pass its plane's end, and the rows')
    int key[2][2];
#pragma unroll
    for (short f = 0; f < 2; ++f)
#pragma unroll
      for (short i = 0; i < 2; ++i)
        key[f][i] = min(tile.row(run[f]) + sc.y + 8 * i, last);
    nax_frag<float> s0 = 0, s1 = 0;
#pragma unroll
    for (short d = 0; d < TD; ++d) {
      nax_frag<bfloat> k0, k1, qf;
#pragma unroll
      for (short i = 0; i < 2; ++i) {
        const ulong cell = head + d * 16 + sc.x;
        const auto a = *reinterpret_cast<const device vec<bfloat, 4> *>(qrow[i] + d * 16);
        const auto b = *reinterpret_cast<const device vec<bfloat, 4> *>(k + key[0][i] * stride + cell);
        const auto c = *reinterpret_cast<const device vec<bfloat, 4> *>(k + key[1][i] * stride + cell);
#pragma unroll
        for (short j = 0; j < 4; ++j) {
          qf[i * 4 + j] = a[j];
          k0[i * 4 + j] = b[j];
          k1[i * 4 + j] = c[j];
        }
      }
      nax_mma<true>(s0, s1, qf, k0, k1);
    }
    nax_frag<bfloat> p0, p1;
    float factor[2];
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      float top = -1e30f;
#pragma unroll
      for (short j = 0; j < 4; ++j) {
        const bool a = held[0] && box[i].holds(run[0], sc.x + j);
        const bool b = held[1] && box[i].holds(run[1], sc.x + j);
        s0[i * 4 + j] = a ? s0[i * 4 + j] * log2_scale : -1e30f;
        s1[i * 4 + j] = b ? s1[i * 4 + j] * log2_scale : -1e30f;
        top = max(top, max(s0[i * 4 + j], s1[i * 4 + j]));
      }
      top = max(top, simd_shuffle_xor(top, ushort(1)));
      top = max(top, simd_shuffle_xor(top, ushort(8)));
      const float most = max(maxima[i], top);
      // A dropped score's weight is zero against any kept maximum; a voxel
      // that has kept nothing yet subtracts 0 instead.
      const float shift = most > -1e29f ? most : 0.0f;
      float sum = 0;
#pragma unroll
      for (short j = 0; j < 4; ++j) {
        const float a = fast::exp2(s0[i * 4 + j] - shift);
        const float b = fast::exp2(s1[i * 4 + j] - shift);
        p0[i * 4 + j] = bfloat(a);
        p1[i * 4 + j] = bfloat(b);
        sum += a + b;
      }
      sum += simd_shuffle_xor(sum, ushort(1));
      sum += simd_shuffle_xor(sum, ushort(8));
      factor[i] = fast::exp2(maxima[i] - shift);
      maxima[i] = most;
      totals[i] = totals[i] * factor[i] + sum;
    }
#pragma unroll
    for (short d = 0; d < TD; ++d)
#pragma unroll
      for (short i = 0; i < 8; ++i)
        of[d][i] *= factor[i / 4];
#pragma unroll
    for (short d = 0; d < TD; d += 2)
#pragma unroll
      for (short f = 0; f < 2; ++f) {
        nax_frag<bfloat> v0, v1;
#pragma unroll
        for (short i = 0; i < 2; ++i) {
          const device bfloat *from = v + key[f][i] * stride + head + d * 16 + sc.x;
          const auto a = *reinterpret_cast<const device vec<bfloat, 4> *>(from);
          const auto b = *reinterpret_cast<const device vec<bfloat, 4> *>(from + 16);
#pragma unroll
          for (short j = 0; j < 4; ++j) {
            v0[i * 4 + j] = a[j];
            v1[i * 4 + j] = b[j];
          }
        }
        nax_mma<false>(of[d], of[d + 1], f == 0 ? p0 : p1, v0, v1);
      }
  }
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    if (!box[i].live)
      continue;
    const float inverse = 1.0f / totals[i];
    device bfloat *to = y + ulong(box[i].row) * stride + head + sc.x;
#pragma unroll
    for (short d = 0; d < TD; ++d) {
      vec<bfloat, 4> o;
#pragma unroll
      for (short j = 0; j < 4; ++j)
        o[j] = bfloat(of[d][i * 4 + j] * inverse);
      *reinterpret_cast<device vec<bfloat, 4> *>(to + d * 16) = o;
    }
  }
}

#define PIE_VOXEL_WINDOW_NAX_POINT(name, td)                                                       \
  template [[host_name(name)]] [[kernel]] void voxel_window_nax<td>(                               \
      const device bfloat *, const device bfloat *, const device bfloat *, device bfloat *,        \
      const device int *, PIE_VOXEL_WINDOW_TYPES, uint2, ushort, ushort, ushort);
