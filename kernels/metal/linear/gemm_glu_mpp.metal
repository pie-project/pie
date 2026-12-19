#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"
#include "glu_unit.h"

// `gemm_mpp.metal`'s tensor-op products over a dense `[gate | up]` weight stored with its gate's
// and up's rows interleaved in `B`-row blocks (`ParamLayout::GateUpBlocks`: the gate's block `j`,
// then the up's): each simdgroup's block of the product is one run over contiguous stored rows,
// as the product's is, and only its epilogue differs: its sums staged in threadgroup memory, each
// lane pairs a gate column with its up `B` rows on and lands the unit (`glu_unit.h`). `B` is the
// kernel's: half the thin block's stored rows (`gemm::GATE_UP_BLOCK`), every block here a whole
// number of `2 B`. That file is left as it is: the measured `kernel.dense` curves are keyed by
// its text.

#define PIE_GLU_MPP_ARGS                                                                           \
  const device bfloat *act [[buffer(0)]], const device bfloat *w [[buffer(1)]],                    \
      device bfloat *y [[buffer(2)]], constant int &rows [[buffer(3)]],                            \
      constant int &columns [[buffer(4)]], constant int &width [[buffer(5)]],                      \
      constant float &p0 [[buffer(6)]], constant float &p1 [[buffer(7)]],                          \
      constant float &p2 [[buffer(8)]]

#define PIE_GLU_MPP_TYPES                                                                          \
  const device bfloat *, const device bfloat *, device bfloat *, constant int &, constant int &,  \
      constant int &, constant float &, constant float &, constant float &

// The stored row, within a simdgroup's run, of its unit column `j`'s gate sum: its up's is `B`
// rows on.
template <int B>
inline int glu_gate_at(int j) {
  return (j / B) * 2 * B + j % B;
}

// A simdgroup's staged `rows` x `TSN` block of sums (`stage`, row-major) as the unit's `TSN / 2`
// columns from `column`, its `held` rows.
template <int B, int TSN, int G, typename S>
inline void glu_land(const threadgroup S *stage, device bfloat *y, int row, int held, int column,
                     int columns, ushort lane, float p0, float p1, float p2) {
  constexpr int TSH = TSN / 2;
  for (int at = lane; at < held * TSH; at += 32) {
    const int r = at / TSH, j = at % TSH;
    const int g = r * TSN + glu_gate_at<B>(j);
    y[ulong(row + r) * columns + column + j] =
        bfloat(glu_unit<G>(float(stage[g]), float(stage[g + B]), p0, p1, p2));
  }
}

// `dense_gemm_mpp`'s `M` x `N` tile of stored rows, as four single-simdgroup blocks of `M / 2`
// rows by `N / 2` stored rows: simdgroup `2 side + part` runs rows `part M / 2..` over stored rows
// `side N / 2..` of the tile, the unit's `N / 4` columns from `(position.x N + side N / 2) / 2`.
// (The product's four-simdgroup run lays its sums across the four; these blocks keep each
// simdgroup's gate and up in its own, measured at or under the product and its packed launch.)
template <int M, int N, int B, int G>
[[kernel, max_total_threads_per_threadgroup(128)]] void
glu_gemm_mpp(PIE_GLU_MPP_ARGS, uint3 position [[threadgroup_position_in_grid]],
             ushort sgid [[simdgroup_index_in_threadgroup]],
             ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int H = N / 2, R = M / 2;
  static_assert(H % (2 * B) == 0, "a simdgroup's stored rows are whole gate and up blocks");
  const int side = sgid / 2, part = sgid % 2;
  const int row = int(position.y) * M + part * R;
  const int stored = int(position.x) * N + side * H;
  const int held = max(0, min(R, rows - row));
  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(min(row, rows - 1)) * width,
                            dextents<int, 2>{width, max(held, 1)}, array<int, 2>{1, width});
  auto weights = tensor(const_cast<device bfloat *>(w) + ulong(stored) * width,
                        dextents<int, 2>{width, H}, array<int, 2>{1, width});
  constexpr auto descriptor = matmul2d_descriptor(R, H, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> multiply;
  auto a = activations.template slice<64, R>(0, 0);
  auto b = weights.template slice<64, H>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < total.get_capacity(); ++i)
    total[i] = 0;
  if (held == 0)
    return;
  for (int k = 0; k < width; k += 64) {
    auto lhs = activations.template slice<64, R>(k, 0);
    auto rhs = weights.template slice<64, H>(k, 0);
    multiply.run(lhs, rhs, total);
  }
  // Each sum rounded to bfloat, as the unit rounds it first.
  threadgroup bfloat staged[4 * R * H];
  threadgroup bfloat *mine = staged + sgid * R * H;
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
#pragma unroll
  for (ushort i = 0; i < total.get_capacity(); ++i)
    converted[i] = bfloat(total[i]);
  converted.store(tensor(mine, dextents<int, 2>{H, R}, array<int, 2>{1, H}));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  glu_land<B, H, G>(mine, y, row, held, stored / 2, columns, lane, p0, p1, p2);
}

#define PIE_GLU_MPP_POINT(name, m, n, b, g)                                                        \
  template [[host_name(name)]] [[kernel]] void glu_gemm_mpp<m, n, b, g>(PIE_GLU_MPP_TYPES, uint3,  \
                                                                      ushort, ushort);

// `dense_gemm_thin`'s blocks over the interleaved weight: each simdgroup's run is the product's,
// over its `16 UN` contiguous stored rows, the unit's `8 UN` columns.
template <int UM, int UN, int SN, int KS, int B, int G>
[[kernel, max_total_threads_per_threadgroup(SN *KS * 32)]] void
glu_gemm_thin(PIE_GLU_MPP_ARGS, uint3 position [[threadgroup_position_in_grid]],
              ushort sgid [[simdgroup_index_in_threadgroup]],
              ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int TSM = 16 * UM, TSN = 16 * UN, TSH = TSN / 2, BK = 64;
  static_assert(TSN % (2 * B) == 0, "a simdgroup's stored rows are whole gate and up blocks");
  const int tiles_m = (rows + TSM - 1) / TSM;
  const int tile_m = int(position.x) % tiles_m, tile_n = int(position.x) / tiles_m;
  const int k_group = sgid / SN, sg = sgid % SN;
  const int row = tile_m * TSM, column = (tile_n * SN + sg) * TSH;
  const int held = min(TSM, rows - row);
  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * width,
                            dextents<int, 2>{width, held}, array<int, 2>{1, width});
  auto weights = tensor(const_cast<device bfloat *>(w) + ulong(2 * column) * width,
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
  constexpr int BLOCK = TSM * TSN;
  if constexpr (KS > 1) {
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
  // Each sum rounded to bfloat, as the unit rounds it first.
  threadgroup bfloat staged[SN * BLOCK];
  threadgroup bfloat *mine = staged + sg * BLOCK;
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
#pragma unroll
  for (ushort i = 0; i < total.get_capacity(); ++i)
    converted[i] = bfloat(total[i]);
  converted.store(tensor(mine, dextents<int, 2>{TSN, TSM}, array<int, 2>{1, TSN}));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  glu_land<B, TSN, G>(mine, y, row, held, column, columns, lane, p0, p1, p2);
}

#define PIE_GLU_THIN_POINT(name, um, un, sn, ks, b, g)                                             \
  template [[host_name(name)]] [[kernel]] void glu_gemm_thin<um, un, sn, ks, b, g>(                \
      PIE_GLU_MPP_TYPES, uint3, ushort, ushort);
