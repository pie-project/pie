#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"
#include "lora_row.h"

// `y + B (A x)` of `block` rows a threadgroup, as `lora.metal` computes it, its
// two products on the Metal 4 tensor ops. Each simdgroup lands tiles of its
// own: of the rows by the ranks, which meet in `waist`, then of the product.

constant constexpr int kTileRows = 16, kTileRanks = 16, kTileColumns = 32;

// The `kTileRows` x `kTileRanks` tile of `A x` at (`row`, `r`), into `waist`.
template <typename T>
static inline void lora_shrink_tile(
    const device T* x,
    const device T* down,
    threadgroup float* waist,
    int width,
    int rank,
    int row,
    int held,
    int r,
    int pitch) {
  auto rows = tensor(const_cast<device T*>(x), dextents<int, 2>{width, held}, array<int, 2>{1, width});
  auto ranks = tensor(const_cast<device T*>(down), dextents<int, 2>{width, rank}, array<int, 2>{1, width});
  constexpr auto descriptor = matmul2d_descriptor(
      kTileRows, kTileRanks, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> multiply;
  auto a = rows.template slice<64, kTileRows>(0, row);
  auto b = ranks.template slice<64, kTileRanks>(0, r);
  auto total = multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  mpp_for_each(total, mpp_valid_mask(total), [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  // (a tail's tile reads what lies within the extents alone)
  const bool whole = row + kTileRows <= held && r + kTileRanks <= rank;
  for (int k = 0; k < width; k += 64) {
    if (whole) {
      auto lhs = rows.template slice<64, kTileRows>(k, row);
      auto rhs = ranks.template slice<64, kTileRanks>(k, r);
      multiply.run(lhs, rhs, total);
    } else {
      auto lhs = rows.slice(k, row);
      auto rhs = ranks.slice(k, r);
      multiply.run(lhs, rhs, total);
    }
  }
  auto landed = tensor(
      waist + row * pitch + r, dextents<int, 2>{kTileRanks, kTileRows}, array<int, 2>{1, pitch});
  total.store(landed);
}

// The `kTileRows` x `kTileColumns` tile of `y + scaling B waist` at (`row`, `column`).
template <typename T>
static inline void lora_expand_tile(
    threadgroup float* waist,
    const device T* up,
    const device T* y_in,
    device T* y_out,
    float scaling,
    int columns,
    int rank,
    int row,
    int held,
    int column,
    int pitch) {
  auto ranks = tensor(
      waist + row * pitch, dextents<int, 2>{rank, kTileRows}, array<int, 2>{1, pitch});
  auto weights = tensor(
      const_cast<device T*>(up) + size_t(column) * rank, dextents<int, 2>{rank, kTileColumns},
      array<int, 2>{1, rank});
  constexpr auto descriptor = matmul2d_descriptor(
      kTileRows, kTileColumns, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> multiply;
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(ranks), decltype(weights), float>();
  const ulong mask = mpp_valid_mask(total);
  mpp_for_each(total, mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  multiply.run(ranks, weights, total);
  const device T* from = y_in + size_t(row) * columns + column;
  device T* into = y_out + size_t(row) * columns + column;
  // (the tensor store lands the whole tile whatever the extents say)
  if (row + kTileRows > held) {
    mpp_for_each(total, mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      if (row + int(at[1]) < held) {
        const size_t n = size_t(at[1]) * columns + at[0];
        into[n] = T(float(from[n]) + scaling * total[i]);
      }
    });
    return;
  }
  const auto extents = dextents<int, 2>{kTileColumns, kTileRows};
  const auto strides = array<int, 2>{1, columns};
  auto summed =
      multiply.template get_destination_cooperative_tensor<decltype(ranks), decltype(weights), T>();
  summed.load(tensor(const_cast<device T*>(from), extents, strides));
  mpp_for_each(total, mask, [&](ushort i) __attribute__((always_inline)) {
    summed[i] = T(float(summed[i]) + scaling * total[i]);
  });
  summed.store(tensor(into, extents, strides));
}

template <typename T>
static inline void lora_correct_tiles(
    const device T* x,
    const device PlaneAt<T>* table_a,
    const device PlaneAt<T>* table_b,
    const device int* routes,
    const device T* y_in,
    device T* y_out,
    float scaling,
    uint in_width,
    uint out_width,
    uint rank,
    uint rows,
    uint block,
    uint lid,
    uint simd_lid,
    uint simd_gid,
    uint threads,
    uint group,
    threadgroup float* waist) {
  const uint first = group * block, held = min(block, rows - first);
  const int adapter = lora_alike(routes, first, held);
  if (adapter < 0) {
    for (uint row = first; row < first + held; ++row) {
      lora_row<T>(
          x, table_a, table_b, routes, y_in, y_out, scaling, in_width, out_width, rank, row, lid,
          simd_lid, simd_gid, threads, waist);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  const uint n_simd = max((threads + 31u) / 32u, 1u);
  const uint row_tiles = (held + kTileRows - 1) / kTileRows;
  const uint rank_tiles = (rank + kTileRanks - 1) / kTileRanks;
  const uint pitch = rank_tiles * kTileRanks;
  for (uint t = simd_gid; t < row_tiles * rank_tiles; t += n_simd) {
    lora_shrink_tile<T>(
        x + size_t(first) * in_width, table_a[adapter].at, waist, in_width, rank,
        (t / rank_tiles) * kTileRows, held, (t % rank_tiles) * kTileRanks, pitch);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint column_tiles = out_width / kTileColumns;
  for (uint t = simd_gid; t < row_tiles * column_tiles; t += n_simd) {
    lora_expand_tile<T>(
        waist, table_b[adapter].at, y_in + size_t(first) * out_width,
        y_out + size_t(first) * out_width, scaling, out_width, rank,
        (t / column_tiles) * kTileRows, held, (t % column_tiles) * kTileColumns, pitch);
  }
}

#define DEFINE_LORA_MPP(NAME, T)                                        \
  [[kernel]] void NAME(                                                     \
      const device T* x                 [[buffer(0)]],                      \
      const device PlaneAt<T>* table_a  [[buffer(1)]],                      \
      const device PlaneAt<T>* table_b  [[buffer(2)]],                      \
      const device int* routes          [[buffer(3)]],                      \
      const device T* y_in              [[buffer(4)]],                      \
      device T* y_out                   [[buffer(5)]],                      \
      const constant float& scaling     [[buffer(6)]],                      \
      const constant uint& in_width     [[buffer(7)]],                      \
      const constant uint& out_width    [[buffer(8)]],                      \
      const constant uint& rank         [[buffer(9)]],                      \
      const constant uint& rows         [[buffer(10)]],                     \
      const constant uint& block        [[buffer(11)]],                     \
      uint lid      [[thread_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]],                          \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint3 tgsize  [[threads_per_threadgroup]],                            \
      uint3 tgid    [[threadgroup_position_in_grid]]) {                     \
    /* Metal declares a threadgroup array in the kernel alone. */           \
    threadgroup float waist[kLoraWaist];                                    \
    lora_correct_tiles<T>(                                                   \
        x, table_a, table_b, routes, y_in, y_out, scaling, in_width,        \
        out_width, rank, rows, block, lid, simd_lid, simd_gid, tgsize.x,    \
        tgid.y, waist);                                                     \
  }

DEFINE_LORA_MPP(lora_correct_mpp_bf16, bfloat)
DEFINE_LORA_MPP(lora_correct_mpp_f16, half)
