#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"
#include "conv_tap.h"

// `conv3d` on the Metal 4 tensor-op matmul: a convolution is, a tap at a time, the product of the
// voxels that tap reads and its slab of the weight, summed. A threadgroup lands `M` voxels by `N`
// channels in one float sum, each tap contracted `K` channels at a time. The voxels a tap reads
// for `M` rows of the answer are mostly evenly spaced rows of `x` (neighbours, or a stride apart),
// multiplied where they lie; where they are not (a row past an edge, a line's end under a stride,
// the last rows) they are gathered in threadgroup memory, a voxel past an edge zero. A frame before
// the first is the cache's where one is carried: its rows are named from `CACHED`.
constant constexpr int CACHED = 1 << 30;

template <int M, int N, int K>
[[kernel, max_total_threads_per_threadgroup(128)]] void conv3d_mpp(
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
  static_assert(M <= 128, "a thread finds one row's voxel");
  threadgroup bfloat gathered[M * K];
  threadgroup int from[M];
  threadgroup bool agrees[4];

  ConvGeom g;
  g.c_in = c_in; g.c_out = c_out;
  g.kt = kt; g.kh = kh; g.kw = kw;
  g.st = st; g.sh = sh; g.sw = sw;
  g.pt = pt; g.ph = ph; g.pw = pw;
  g.causal = causal; g.replicate = replicate; g.reflect = reflect;
  g.clips = clips; g.rows_out = rows_out; g.has_cache = has_cache;
  g.dt = dt; g.dh = dh; g.dw = dw;

  const int lid = int(simd_gid * 32 + simd_lid);
  const int first = int(position.y) * M;
  const int held = min(M, rows_out - first);
  const int column = int(position.x) * N;
  const int width = kt * kh * kw * c_in;

  // This thread's row of the answer, and the clip it lies in.
  SpatialClip in, og;
  SpatialVoxel v;
  int clip = -1, cache_base = 0;
  if (lid < held) {
    clip = clip_of(o_grid, clips, first + lid + o_base, og);
    if (clip >= 0) {
      in = clip_at(grid, clip);
      in.off -= x_base;
      cache_base = conv_cache_base(g, grid, clip);
      v = unravel(og, first + lid + o_base - og.off);
    }
  }
  const auto everywhere = [&](bool here) {
    agrees[simd_gid] = simd_all(here);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool all = agrees[0] && agrees[1] && agrees[2] && agrees[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return all;
  };
  const bool whole = everywhere(lid >= M || clip >= 0);

  // (a contraction under 16 is read off its operands' extents)
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, K % 16 == 0 ? K : static_cast<int>(dynamic_extent), false, true,
                          false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<4>> multiply;
  using Voxels = tensor<device bfloat, extents<int, K, M>, tensor_inline>;
  using Slab = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
  auto total = multiply.template get_destination_cooperative_tensor<Voxels, Slab, float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });

  for (int tap = 0; tap < kt * kh * kw; ++tap) {
    const int it = tap / (kh * kw), rest = tap % (kh * kw);
    bool from_cache = false;
    int row =
        clip < 0 ? -1 : conv_tap_row(g, in, v, cache_base, it, rest / kw, rest % kw, from_cache);
    if (from_cache) row += CACHED;
    if (lid < M) from[lid] = row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int at = from[0], step = from[1] - from[0];
    const bool even =
        everywhere(lid >= M || (at >= 0 && step > 0 && step < CACHED / M &&
                                row - at == lid * step && from_cache == (at >= CACHED)));
    const device bfloat* read = at >= CACHED ? cache + size_t(at - CACHED) * c_in
                                             : x + size_t(max(at, 0)) * c_in;
    device bfloat* slab =
        const_cast<device bfloat*>(w) + size_t(column) * width + size_t(tap) * c_in;
    for (int k = 0; k < c_in; k += K) {
      Slab rhs(slab + k, extents<int, K, N>(), array<int, 2>{1, width});
      if (even) {
        Voxels lhs(const_cast<device bfloat*>(read) + k, extents<int, K, M>(),
                   array<int, 2>{1, step * c_in});
        multiply.run(lhs, rhs, total);
      } else {
        for (int e = lid; e < M * K; e += 128) {
          const int source = from[e / K];
          gathered[e] = source < 0         ? bfloat(0)
                        : source >= CACHED ? cache[size_t(source - CACHED) * c_in + k + e % K]
                                           : x[size_t(source) * c_in + k + e % K];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, extents<int, K, M>, tensor_inline> lhs(
            gathered, extents<int, K, M>());
        multiply.run(lhs, rhs, total);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (has_bias != 0) {
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      total[i] += bias[column + total.get_multidimensional_index(i)[0]];
    });
  }
  if (!whole) {
    // Rows past the last and rows of no clip land nothing, the others an element at a time.
    if (lid < M) from[lid] = clip;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto index = total.get_multidimensional_index(i);
      if (index[1] < held && from[index[1]] >= 0)
        o[size_t(first + index[1]) * c_out + column + index[0]] = bfloat(total[i]);
    });
    return;
  }
  auto landed = multiply.template get_destination_cooperative_tensor<Voxels, Slab, bfloat>();
  mpp_for_each(total, valid_mask,
               [&](ushort i) __attribute__((always_inline)) { landed[i] = bfloat(total[i]); });
  tensor<device bfloat, extents<int, N, M>, tensor_inline> destination(
      o + size_t(first) * c_out + column, extents<int, N, M>(), array<int, 2>{1, c_out});
  landed.store(destination);
}

#define PIE_CONV3D_MPP_POINT(name, m, n, k)                                                        \
  template [[host_name(name)]] [[kernel]] void conv3d_mpp<m, n, k>(                                \
      const device bfloat*, const device int*, const device bfloat*, const device float*,          \
      const device bfloat*, device bfloat*, const device int*, const constant int&,                \
      const constant int&,                                                                         \
      const constant int&, const constant int&, const constant int&, const constant int&,          \
      const constant int&, const constant int&, const constant int&, const constant int&,          \
      const constant int&, const constant int&, const constant int&, const constant int&,          \
      const constant int&, const constant int&, const constant uint&, const constant int&,         \
      const constant int&,                                                                         \
      const constant int&, const constant int&, const constant int&, const constant int&,          \
      uint2, uint, uint);
