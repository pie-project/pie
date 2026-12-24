#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"
#include "moe/expert_at.h"

// `act . w^T` for bf16 activations and a bf16 weight of `N` rows of `K`, on the Metal 4
// tensor-op matmul: qmm_mpp's core with the weight read as it lies in place of the dequantize.
// A threadgroup lands an `M` x `N` tile, its float sum walked over the contraction 64 at a time;
// a row tail past `rows` is not written. The tile of product columns from `column` lands in `y`
// at `at` of rows `pitch` wide: the product's own row, or a segment of it (`dense_gemm_mpp_split`).
template <int M, int N, int S>
inline void dense_mpp_tile(const device bfloat *act, const device bfloat *w, device bfloat *y,
                           int pitch, uint at, int rows, int width, uint3 position) {
  const uint row = position.y * M, column = position.x * N;
  const int held = min(M, rows - int(row));
  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * width,
                            dextents<int, 2>{width, held}, array<int, 2>{1, width});
  auto weights = tensor(const_cast<device bfloat *>(w) + ulong(column) * width,
                        dextents<int, 2>{width, N}, array<int, 2>{1, width});
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<S>> multiply;
  auto a = activations.template slice<64, M>(0, 0);
  auto b = weights.template slice<64, N>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  for (int k = 0; k < width; k += 64) {
    auto lhs = activations.template slice<64, M>(k, 0);
    auto rhs = weights.template slice<64, N>(k, 0);
    multiply.run(lhs, rhs, total);
  }
  if (held < M) {
    // The tensor store lands the whole tile whatever the extents say: a tail lands its rows one
    // element at a time.
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto index = total.get_multidimensional_index(i);
      if (index[1] < held)
        y[ulong(row + index[1]) * pitch + at + index[0]] = bfloat(total[i]);
    });
    return;
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
  mpp_for_each(total, valid_mask,
               [&](ushort i) __attribute__((always_inline)) { converted[i] = bfloat(total[i]); });
  auto destination = tensor(y + ulong(row) * pitch + at, dextents<int, 2>{pitch, M},
                            array<int, 2>{1, pitch});
  converted.store(destination.template slice<N, M>(0, 0));
}

template <int M, int N, int S>
[[kernel]] void dense_gemm_mpp(const device bfloat *act [[buffer(0)]],
                               const device bfloat *w [[buffer(1)]],
                               device bfloat *y [[buffer(2)]], constant int &rows [[buffer(3)]],
                               constant int &columns [[buffer(4)]],
                               constant int &width [[buffer(5)]],
                               uint3 position [[threadgroup_position_in_grid]]) {
  dense_mpp_tile<M, N, S>(act, w, y, columns, position.x * N, rows, width, position);
}

// `dense_gemm_mpp` with the product's columns landed in two outputs, as a split of its rows at
// column `cut` would copy them: the columns before `cut` in `left`, rows `cut` wide, the rest in
// `right`, rows `columns - cut` wide. The host launches it only where `cut` and `columns` are
// whole `N`-column tiles, so each tile lands in one of the two whole.
template <int M, int N, int S>
[[kernel]] void dense_gemm_mpp_split(const device bfloat *act [[buffer(0)]],
                                     const device bfloat *w [[buffer(1)]],
                                     device bfloat *left [[buffer(2)]],
                                     constant int &rows [[buffer(3)]],
                                     constant int &columns [[buffer(4)]],
                                     constant int &width [[buffer(5)]],
                                     device bfloat *right [[buffer(6)]],
                                     constant int &cut [[buffer(7)]],
                                     uint3 position [[threadgroup_position_in_grid]]) {
  const uint column = position.x * N;
  if (column < uint(cut))
    dense_mpp_tile<M, N, S>(act, w, left, cut, column, rows, width, position);
  else
    dense_mpp_tile<M, N, S>(act, w, right, columns - cut, column - uint(cut), rows, width,
                            position);
}

#define PIE_DENSE_MPP_POINT(name, m, n, s)                                                         \
  template [[host_name(name)]] [[kernel]] void dense_gemm_mpp<m, n, s>(                            \
      const device bfloat *, const device bfloat *, device bfloat *, constant int &,               \
      constant int &, constant int &, uint3);

#define PIE_DENSE_MPP_SPLIT_POINT(name, m, n, s)                                                   \
  template [[host_name(name)]] [[kernel]] void dense_gemm_mpp_split<m, n, s>(                      \
      const device bfloat *, const device bfloat *, device bfloat *, constant int &,               \
      constant int &, constant int &, device bfloat *, constant int &, uint3);

// `act . w^T` for a few rows (a decode batch, 9 to 64): each simdgroup lands a `16 UM` x `16 UN`
// block over a `KS`-th of the contraction, 64 at a time, the weight read by the tensor op from
// device memory and the activations held in registers a step; a threadgroup holds `SN` column
// blocks of `KS` simdgroups each, whose partial sums meet in threadgroup memory. Threadgroups
// walk the rows first, so the ones running together share a weight block. The read of the
// weight is the cost at these rows: small blocks over many threadgroups keep more of it in
// flight than the 32-row tile above, which waits on each step's loads. As MLX lays its thin
// tensor-op GEMM (mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h, MIT).
template <int UM, int UN, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(SN *KS * 32)]] void
dense_gemm_thin(const device bfloat *act [[buffer(0)]], const device bfloat *w [[buffer(1)]],
                device bfloat *y [[buffer(2)]], constant int &rows [[buffer(3)]],
                constant int &columns [[buffer(4)]], constant int &width [[buffer(5)]],
                uint3 position [[threadgroup_position_in_grid]],
                ushort sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const int tiles_m = (rows + TSM - 1) / TSM;
  const int tile_m = int(position.x) % tiles_m, tile_n = int(position.x) / tiles_m;
  const int k_group = sgid / SN, sg = sgid % SN;
  const int row = tile_m * TSM, column = (tile_n * SN + sg) * TSN;
  const int held = min(TSM, rows - row);
  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * width,
                            dextents<int, 2>{width, held}, array<int, 2>{1, width});
  auto weights = tensor(const_cast<device bfloat *>(w) + ulong(column) * width,
                        dextents<int, 2>{width, TSN}, array<int, 2>{1, width});
  constexpr auto descriptor = matmul2d_descriptor(TSM, TSN, BK, false, true, true,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> multiply;
  auto a0 = activations.template slice<BK, TSM>(0, 0);
  auto b0 = weights.template slice<BK, TSN>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < total.get_capacity(); ++i)
    total[i] = 0;
  auto held_a = multiply.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  const int steps = width / BK;
  const int iterations = (steps + KS - 1) / KS;
  for (int it = 0; it < iterations; ++it) {
    // The simdgroups stay near each other in the contraction, so their shared loads hit.
    if ((it & 3) == 0)
      threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (k >= width)
      continue;
    auto lhs = activations.template slice<BK, TSM>(k, 0);
    auto rhs = weights.template slice<BK, TSN>(k, 0);
    if (held == TSM) {
      held_a.load(lhs);
      multiply.run(held_a, rhs, total);
    } else {
      multiply.run(lhs, rhs, total);
    }
  }
  if constexpr (KS > 1) {
    constexpr int BLOCK = TSM * TSN;
    threadgroup float partials[(KS - 1) * SN * BLOCK];
    if (k_group > 0) {
      auto part = tensor(partials + ((k_group - 1) * SN + sg) * BLOCK,
                         dextents<int, 2>{TSN, TSM}, array<int, 2>{1, TSN});
      total.store(part);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group > 0)
      return;
    for (int g = 0; g < KS - 1; ++g) {
      auto part = tensor(partials + (g * SN + sg) * BLOCK, dextents<int, 2>{TSN, TSM},
                         array<int, 2>{1, TSN});
      auto other = multiply.template get_destination_cooperative_tensor<decltype(a0),
                                                                        decltype(b0), float>();
      other.load(part);
#pragma unroll
      for (ushort i = 0; i < total.get_capacity(); ++i)
        total[i] += other[i];
    }
  }
  if (held < TSM) {
    // A tail lands its rows one element at a time.
#pragma unroll
    for (ushort i = 0; i < total.get_capacity(); ++i) {
      if (!total.is_valid_element(i))
        continue;
      auto at = total.get_multidimensional_index(i);
      if (at[1] < held)
        y[ulong(row + at[1]) * columns + column + at[0]] = bfloat(total[i]);
    }
    return;
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
#pragma unroll
  for (ushort i = 0; i < total.get_capacity(); ++i)
    converted[i] = bfloat(total[i]);
  auto destination = tensor(y + ulong(row) * columns + column, dextents<int, 2>{columns, TSM},
                            array<int, 2>{1, columns});
  converted.store(destination.template slice<TSN, TSM>(0, 0));
}

#define PIE_DENSE_THIN_POINT(name, um, un, sn, ks)                                                 \
  template [[host_name(name)]] [[kernel]] void dense_gemm_thin<um, un, sn, ks>(                    \
      const device bfloat *, const device bfloat *, device bfloat *, constant int &,               \
      constant int &, constant int &, uint3, ushort);

// A routed bank's dense (bf16) experts over a sorted stack of routed rows, on the tensor-op
// matmul: row tile `position.y` (whole, `M` rows) belongs to expert `tile_expert[position.y]`
// (none past the stack's end), whose [N][K] plane sits in the contiguous bank or where its
// table says; a threadgroup lands an `M` x `N` tile, the contraction walked 64 at a time
// (whole 64-wide steps); a cut table's pieces hold whole 32-column tiles.
// `dense_gemm_t_routed`'s arguments and grid, on the tensor ops.
// One `M` x `N` tile of a routed expert's rows `column ..`, all inside one table piece.
template <int M, int N, int S>
inline void dense_mpp_routed_tile(const device bfloat *w, const device bfloat *act,
                                  device bfloat *y, int K, int columns,
                                  const device ExpertPlaneAt *codes_at, int pieces,
                                  int piece_rows, uint e, uint row, uint column) {
  const ulong row_bytes = ulong(K) * sizeof(bfloat);
  const device bfloat *we = (const device bfloat *)expert_plane(
      (const device char *)w, codes_at, pieces, piece_rows, ulong(columns) * row_bytes, row_bytes,
      e, column);
  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * K,
                            dextents<int, 2>{K, M}, array<int, 2>{1, K});
  auto weights = tensor(const_cast<device bfloat *>(we) + ulong(column) * K,
                        dextents<int, 2>{K, N}, array<int, 2>{1, K});
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<S>> multiply;
  auto a = activations.template slice<64, M>(0, 0);
  auto b = weights.template slice<64, N>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  for (int k = 0; k < K; k += 64) {
    auto lhs = activations.template slice<64, M>(k, 0);
    auto rhs = weights.template slice<64, N>(k, 0);
    multiply.run(lhs, rhs, total);
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
  mpp_for_each(total, valid_mask,
               [&](ushort i) __attribute__((always_inline)) { converted[i] = bfloat(total[i]); });
  auto destination = tensor(y + ulong(row) * columns + column, dextents<int, 2>{columns, M},
                            array<int, 2>{1, columns});
  converted.store(destination.template slice<N, M>(0, 0));
}

// A column tile across a cut piece's edge lands as tiles each inside one piece (pieces hold
// whole 32s): the edge's two sides where it is the tile's one edge, else 32 columns at a time.
template <int M, int N, int S>
[[kernel]] void dense_gemm_mpp_routed(const device bfloat *w [[buffer(0)]],
                                      const device bfloat *act [[buffer(1)]],
                                      device bfloat *y [[buffer(2)]],
                                      const constant int &K [[buffer(3)]],
                                      const constant int &columns [[buffer(4)]],
                                      const device int *tile_expert [[buffer(12)]],
                                      PIE_EXPERT_TABLE_ARGS,
                                      uint3 position [[threadgroup_position_in_grid]]) {
  const int e = tile_expert[position.y];
  if (e < 0)
    return;
  const uint row = position.y * M, column = position.x * N;
  if (N > 32 && pieces > 0 &&
      column / uint(piece_rows) != (column + N - 1) / uint(piece_rows)) {
#define PIE_ROUTED_PART(n, at)                                                                     \
  dense_mpp_routed_tile<M, n, S>(w, act, y, K, columns, codes_at, pieces, piece_rows, uint(e),    \
                                 row, column + (at))
    // One edge inside a 128-wide tile (pieces of 128 rows or more): its two sides, each whole.
    const uint edge = uint(piece_rows) - column % uint(piece_rows);
    if (N == 128 && piece_rows >= 128 && edge == 32) {
      PIE_ROUTED_PART(32, 0);
      PIE_ROUTED_PART(96, 32);
    } else if (N == 128 && piece_rows >= 128 && edge == 64) {
      PIE_ROUTED_PART(64, 0);
      PIE_ROUTED_PART(64, 64);
    } else if (N == 128 && piece_rows >= 128 && edge == 96) {
      PIE_ROUTED_PART(96, 0);
      PIE_ROUTED_PART(32, 96);
    } else {
      for (uint at = 0; at < uint(N); at += 32)
        PIE_ROUTED_PART(32, at);
    }
#undef PIE_ROUTED_PART
    return;
  }
  dense_mpp_routed_tile<M, N, S>(w, act, y, K, columns, codes_at, pieces, piece_rows, uint(e),
                                 row, column);
}

#define PIE_DENSE_MPP_ROUTED_POINT(name, m, n, s)                                                  \
  template [[host_name(name)]] [[kernel]] void dense_gemm_mpp_routed<m, n, s>(                     \
      const device bfloat *, const device bfloat *, device bfloat *, const constant int &,         \
      const constant int &, const device int *, PIE_EXPERT_TABLE_TYPES, uint3);
