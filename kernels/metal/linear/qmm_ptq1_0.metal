#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"

// `act . w^T` over a PTQ1_0 (ternary, `g128_t3_f16_n`) bank on the Metal 4
// tensor-op matmul: the prompt (many-row) form of `qmv_ptq1_0.metal`.
//
// A threadgroup of 4 simdgroups lands an `M` x 64 tile. It walks the
// contraction one 128-weight block at a time: the 128 threads decode the 64
// weight rows' blocks down the columns of a `[128][64]` threadgroup tile of
// halves, side by side so their stores spread over the banks (a decoded weight
// `(t - 1) * d` is exact in half: `d` is fp16 and `t - 1` is -1, 0 or 1), then
// the tensor op multiplies the activation rows by it, 64 of the contraction a
// run. See `qmv_ptq1_0.metal` for the block layout: element `e` is
//   e <  80: trit e/16       of qs byte e%16
//   e < 120: trit (e-80)/8   of qs byte 16 + (e-80)%8
//   else   : trit (e-120)/2  of qh byte (e-120)%2
// Thread `2r + h` decodes row `r`'s block: `h = 0` the 80 weights of the
// first 16 qs bytes, `h = 1` the 48 of the last 8 and the qh tail. A row past
// the bank's (`columns` not a whole tile) decodes to zeros and is not written.

#define PTQ1_0_BLOCK 128
#define PTQ1_0_BLOCK_BYTES 28
#define PTQ1_0_QMM_N 64

// Four trits of the four bytes of `w`, one step: `w` holds the even bytes in
// `even` and the odd in `odd` (16-bit halves), each advanced by the step.
inline half4 ptq1_0_quad(thread uint &even, thread uint &odd, half d) {
  const uint pe = even + (even << 1), po = odd + (odd << 1);
  even = pe & 0x00FF00FFu;
  odd = po & 0x00FF00FFu;
  const half4 t = half4(half((pe >> 8) & 3u), half((po >> 8) & 3u), half(pe >> 24), half(po >> 24));
  return (t - 1.0h) * d;
}

// A block of one bank row decoded down a column of a `[128][stride]` tile:
// element `e` lands at `into[e * stride]`, so a simdgroup's lanes, a row or
// half a row each, store side by side rather than all into one bank: `h = 0`
// the 80 weights of the first 16 qs bytes, `h = 1` the 48 of the last 8 and
// the qh tail, `h = 2` the whole block.
inline void ptq1_0_decode_column(const device uint8_t *blk, int h, bool live,
                                 threadgroup half *into, int stride) {
  const int first = h == 1 ? 80 : 0, last = h == 0 ? 80 : PTQ1_0_BLOCK;
  if (!live) {
    for (int e = first; e < last; e++)
      into[e * stride] = 0.0h;
    return;
  }
  const device uint *words = reinterpret_cast<const device uint *>(blk);
  const uint tail = words[6];
  const half d = as_type<half>(ushort(tail >> 16));
#pragma unroll
  for (int i = 0; i < 6; i++) {
    if ((h == 0 && i >= 4) || (h == 1 && i < 4))
      continue;
    const uint w = words[i];
    uint even = w & 0x00FF00FFu, odd = (w >> 8) & 0x00FF00FFu;
    const int at = i < 4 ? 4 * i : 80 + 4 * (i - 4);
    const int step = i < 4 ? 16 : 8;
#pragma unroll
    for (int n = 0; n < 5; n++) {
      const half4 t = ptq1_0_quad(even, odd, d);
#pragma unroll
      for (int j = 0; j < 4; j++)
        into[(at + step * n + j) * stride] = t[j];
    }
  }
  if (h == 0)
    return;
  uint pair = (tail & 0xFFu) | ((tail & 0xFF00u) << 8);
#pragma unroll
  for (int n = 0; n < 4; n++) {
    const uint p = pair + (pair << 1);
    pair = p & 0x00FF00FFu;
    into[(120 + 2 * n) * stride] = (half((p >> 8) & 3u) - 1.0h) * d;
    into[(121 + 2 * n) * stride] = (half(p >> 24) - 1.0h) * d;
  }
}

template <int M>
[[kernel]] void ptq1_0_qmm_mpp(const device uint8_t *w [[buffer(0)]],
                               const device bfloat *act [[buffer(1)]],
                               device bfloat *y [[buffer(2)]], constant int &rows [[buffer(3)]],
                               constant int &columns [[buffer(4)]],
                               constant int &width [[buffer(5)]],
                               uint3 position [[threadgroup_position_in_grid]],
                               uint thread_id [[thread_index_in_threadgroup]]) {
  constexpr int N = PTQ1_0_QMM_N;
  threadgroup half tile[N * PTQ1_0_BLOCK];
  const uint row = position.y * M, column = position.x * N;
  const int held = min(M, rows - int(row));
  const int blocks = width / PTQ1_0_BLOCK;
  const ulong row_bytes = ulong(blocks) * PTQ1_0_BLOCK_BYTES;
  const int r = int(thread_id) / 2, h = int(thread_id) % 2;
  const bool live = int(column) + r < columns;
  const device uint8_t *mine = w + ulong(live ? column + r : 0) * row_bytes;
  threadgroup half *into = tile + r;

  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * width,
                            dextents<int, 2>{width, held}, array<int, 2>{1, width});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> weights(
      tile, dextents<int, 2>{N, PTQ1_0_BLOCK}, array<int, 2>{1, N});
  constexpr auto descriptor = matmul2d_descriptor(
      M, N, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<4>> multiply;
  auto a = activations.template slice<64, M>(0, 0);
  auto b = weights.template slice<N, 64>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });

  for (int block = 0; block < blocks; ++block) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ptq1_0_decode_column(mine + ulong(block) * PTQ1_0_BLOCK_BYTES, h, live, into, N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto lhs0 = activations.template slice<64, M>(block * PTQ1_0_BLOCK, 0);
    auto rhs0 = weights.template slice<N, 64>(0, 0);
    multiply.run(lhs0, rhs0, total);
    auto lhs1 = activations.template slice<64, M>(block * PTQ1_0_BLOCK + 64, 0);
    auto rhs1 = weights.template slice<N, 64>(0, 64);
    multiply.run(lhs1, rhs1, total);
  }

  if (held < M || int(column) + N > columns) {
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      if (at[1] < held && int(column + at[0]) < columns)
        y[ulong(row + at[1]) * columns + column + at[0]] = bfloat(total[i]);
    });
    return;
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
  mpp_for_each(total, valid_mask,
               [&](ushort i) __attribute__((always_inline)) { converted[i] = bfloat(total[i]); });
  auto destination = tensor(y + ulong(row) * columns + column, dextents<int, 2>{columns, M},
                            array<int, 2>{1, columns});
  converted.store(destination.template slice<N, M>(0, 0));
}

#define instantiate_ptq1_0_qmm_mpp(m)                                                              \
  template [[host_name("ptq1_0_qmm_mpp_m" #m)]] [[kernel]] void ptq1_0_qmm_mpp<m>(                \
      const device uint8_t *, const device bfloat *, device bfloat *, constant int &,             \
      constant int &, constant int &, uint3, uint);

instantiate_ptq1_0_qmm_mpp(32)
instantiate_ptq1_0_qmm_mpp(64)

// The few-row form: a batch of decode rows (`rows <= M` a row tile), where a
// tile of 64 bank rows walking the whole contraction leaves the device idle.
// A threadgroup lands 32 bank rows; its 4 simdgroups each walk every 4th block
// of the contraction on their own (a lane decodes one bank row's block down
// a column of the simdgroup's own `[128][32]` tile, so only simdgroup
// barriers fence it), and the four partial sums meet in threadgroup memory at
// the end.
template <int M>
[[kernel]] void ptq1_0_qmm_split(const device uint8_t *w [[buffer(0)]],
                                 const device bfloat *act [[buffer(1)]],
                                 device bfloat *y [[buffer(2)]], constant int &rows [[buffer(3)]],
                                 constant int &columns [[buffer(4)]],
                                 constant int &width [[buffer(5)]],
                                 uint3 position [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr int N = 32, S = 4;
  threadgroup half tiles[S * N * PTQ1_0_BLOCK];
  threadgroup half *tile = tiles + simd * N * PTQ1_0_BLOCK;
  const uint row = position.y * M, column = position.x * N;
  const int held = min(M, rows - int(row));
  const int blocks = width / PTQ1_0_BLOCK;
  const ulong row_bytes = ulong(blocks) * PTQ1_0_BLOCK_BYTES;
  const bool live = int(column + lane) < columns;
  const device uint8_t *mine = w + ulong(live ? column + lane : 0) * row_bytes;
  threadgroup half *into = tile + lane;

  auto activations = tensor(const_cast<device bfloat *>(act) + ulong(row) * width,
                            dextents<int, 2>{width, held}, array<int, 2>{1, width});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> weights(
      tile, dextents<int, 2>{N, PTQ1_0_BLOCK}, array<int, 2>{1, N});
  constexpr auto descriptor = matmul2d_descriptor(
      M, N, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> multiply;
  auto a = activations.template slice<64, M>(0, 0);
  auto b = weights.template slice<N, 64>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });

  for (int block = int(simd); block < blocks; block += S) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const device uint8_t *blk = mine + ulong(block) * PTQ1_0_BLOCK_BYTES;
    ptq1_0_decode_column(blk, 2, live, into, N);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto lhs0 = activations.template slice<64, M>(block * PTQ1_0_BLOCK, 0);
    auto rhs0 = weights.template slice<N, 64>(0, 0);
    multiply.run(lhs0, rhs0, total);
    auto lhs1 = activations.template slice<64, M>(block * PTQ1_0_BLOCK + 64, 0);
    auto rhs1 = weights.template slice<N, 64>(0, 64);
    multiply.run(lhs1, rhs1, total);
  }

  // The partial sums meet: simdgroups 1..3 lay theirs in the (spent) tiles,
  // simdgroup 0 adds them to its own and lands the tile.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *parts = reinterpret_cast<threadgroup float *>(tiles);
  if (simd > 0) {
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      parts[(simd - 1) * M * N + at[1] * N + at[0]] = total[i];
    });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0) {
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      const int at_row = at[1], at_column = at[0];
      float sum = total[i];
#pragma unroll
      for (int s = 0; s < S - 1; s++)
        sum += parts[s * M * N + at_row * N + at_column];
      if (at_row < held && int(column) + at_column < columns)
        y[ulong(row + at_row) * columns + column + at_column] = bfloat(sum);
    });
  }
}

#define instantiate_ptq1_0_qmm_split(m)                                                            \
  template [[host_name("ptq1_0_qmm_split_m" #m)]] [[kernel]] void ptq1_0_qmm_split<m>(            \
      const device uint8_t *, const device bfloat *, device bfloat *, constant int &,             \
      constant int &, constant int &, uint3, uint, uint);

instantiate_ptq1_0_qmm_split(16)
instantiate_ptq1_0_qmm_split(32)
