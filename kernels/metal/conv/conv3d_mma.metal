#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#include "conv_tap.h"

// `conv3d` on the simdgroup matrices, for a GPU without tensor ops: as `conv3d_mpp`, a tap at a
// time, the product of the voxels it reads and its slab of the weight, summed. Each simdgroup lands
// a tile of its own, `8 * R` voxels by `8 * C` channels, and reads its operands where they lie: a
// matrix's row of `x` is any voxel, so nothing is gathered. A voxel past an edge is zero.
constant constexpr int R = 2;
constant constexpr int C = 2;

// The two elements of a matrix that a thread holds.
template <typename T>
METAL_FUNC thread vec<T, 2>& pair(thread simdgroup_matrix<T, 8, 8>& m) {
  return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements());
}

[[kernel, max_total_threads_per_threadgroup(128)]] void conv3d_mma(
    const device bfloat* x            [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    const device bfloat* w            [[buffer(2)]],
    const device float* bias          [[buffer(3)]],
    const device bfloat* cache        [[buffer(4)]],
    device bfloat* o                  [[buffer(5)]],
    const device int* o_grid          [[buffer(6)]],
    const constant int& c_in          [[buffer(7)]],
    const constant int& c_out         [[buffer(8)]],
    const constant int& kt            [[buffer(9)]],
    const constant int& kh            [[buffer(10)]],
    const constant int& kw            [[buffer(11)]],
    const constant int& st            [[buffer(12)]],
    const constant int& sh            [[buffer(13)]],
    const constant int& sw            [[buffer(14)]],
    const constant int& pt            [[buffer(15)]],
    const constant int& ph            [[buffer(16)]],
    const constant int& pw            [[buffer(17)]],
    const constant int& causal        [[buffer(18)]],
    const constant int& replicate     [[buffer(19)]],
    const constant int& clips         [[buffer(20)]],
    const constant int& rows_out      [[buffer(21)]],
    const constant int& has_cache     [[buffer(22)]],
    const constant uint& has_bias     [[buffer(23)]],
    const constant int& x_base        [[buffer(24)]],
    const constant int& o_base        [[buffer(25)]],
    const constant int& dt            [[buffer(26)]],
    const constant int& dh            [[buffer(27)]],
    const constant int& dw            [[buffer(28)]],
    const constant int& reflect       [[buffer(30)]],
    uint2 position                    [[threadgroup_position_in_grid]],
    uint simd_gid                     [[simdgroup_index_in_threadgroup]],
    uint simd_lid                     [[thread_index_in_simdgroup]]) {
  ConvGeom g;
  g.c_in = c_in; g.c_out = c_out;
  g.kt = kt; g.kh = kh; g.kw = kw;
  g.st = st; g.sh = sh; g.sw = sw;
  g.pt = pt; g.ph = ph; g.pw = pw;
  g.causal = causal; g.replicate = replicate; g.reflect = reflect;
  g.clips = clips; g.rows_out = rows_out; g.has_cache = has_cache;
  g.dt = dt; g.dh = dh; g.dw = dw;

  // A threadgroup's four tiles stand two by two.
  const int column = (int(position.x) * 2 + int(simd_gid & 1)) * 8 * C;
  const int first = (int(position.y) * 2 + int(simd_gid >> 1)) * 8 * R;
  if (column >= c_out || first >= rows_out) return;

  // This thread's row of each matrix, and its two columns from `at`.
  const int quad = int(simd_lid) / 4;
  const int row = (quad & 4) + (int(simd_lid) / 2) % 4;
  const int at = (quad & 2) * 2 + (int(simd_lid) % 2) * 2;

  SpatialClip in[R];
  SpatialVoxel v[R];
  bool lies[R];
  int cache_base[R];
  for (int r = 0; r < R; ++r) {
    const int landed = first + r * 8 + row;
    SpatialClip og;
    const int clip = landed < rows_out ? clip_of(o_grid, clips, landed + o_base, og) : -1;
    lies[r] = clip >= 0;
    if (lies[r]) {
      in[r] = clip_at(grid, clip);
      in[r].off -= x_base;
      cache_base[r] = conv_cache_base(g, grid, clip);
      v[r] = unravel(og, landed + o_base - og.off);
    }
  }

  simdgroup_float8x8 total[R][C];
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) total[r][c] = simdgroup_float8x8(0);

  const int width = kt * kh * kw * c_in;
  for (int tap = 0; tap < kt * kh * kw; ++tap) {
    const int it = tap / (kh * kw), rest = tap % (kh * kw);
    const device bfloat* voxel[R];
    bool held[R];
    for (int r = 0; r < R; ++r) {
      bool from_cache = false;
      const int source =
          lies[r] ? conv_tap_row(g, in[r], v[r], cache_base[r], it, rest / kw, rest % kw, from_cache)
                  : -1;
      held[r] = source >= 0;
      voxel[r] = (from_cache ? cache : x) + size_t(max(source, 0)) * c_in + at;
    }
    const device bfloat* slab[C];
    for (int c = 0; c < C; ++c)
      slab[c] = w + size_t(column + c * 8 + at) * width + size_t(tap) * c_in + row;
    for (int k = 0; k < c_in; k += 8) {
      simdgroup_matrix<bfloat, 8, 8> lhs[R], rhs[C];
#pragma unroll
      for (int r = 0; r < R; ++r)
        pair(lhs[r]) = held[r] ? bfloat2(voxel[r][k], voxel[r][k + 1]) : bfloat2(0);
#pragma unroll
      for (int c = 0; c < C; ++c) pair(rhs[c]) = bfloat2(slab[c][k], slab[c][width + k]);
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c)
          simdgroup_multiply_accumulate(total[r][c], lhs[r], rhs[c], total[r][c]);
    }
  }

  for (int r = 0; r < R; ++r) {
    const int landed = first + r * 8 + row;
    if (landed >= rows_out || !lies[r]) continue;
    for (int c = 0; c < C; ++c) {
      const int channel = column + c * 8 + at;
      float2 sum = pair(total[r][c]);
      if (has_bias != 0) sum += float2(bias[channel], bias[channel + 1]);
      device bfloat* out = o + size_t(landed) * c_out + channel;
      out[0] = bfloat(sum.x);
      out[1] = bfloat(sum.y);
    }
  }
}
