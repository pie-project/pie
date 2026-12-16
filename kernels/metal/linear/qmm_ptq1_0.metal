#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../prim/mpp.h"
#include "../prim/nax_frag.h"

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

// The prompt tile on register-fed tensor ops, laid out as the affine 4-bit
// `affine_qmm_nax` (`qmm_nax.metal`): a threadgroup of four simdgroups lands a
// 64x64 tile, each simdgroup 16 rows of it, the activations going device to
// registers a step ahead. Each 64-wide contraction step (half a ternary
// block) the threadgroup decodes the tile's 64 bank rows' half blocks into
// one of two `[64][72]` threadgroup buffers of halves while the simdgroups
// multiply the other; one barrier a step. Simdgroup `sg` decodes bank rows
// `32 (sg / 2) + lane`, quarter `2 (step % 2) + sg % 2` of the block, so a
// simdgroup's lanes take the same quarter (no divergence) and each writes 32
// consecutive halves of its own row:
//   quarter 0: elements   0..31, trits 0-1 of qs bytes 0..15
//   quarter 1: elements  32..63, trits 2-3 of qs bytes 0..15
//   quarter 2: elements  64..95, trit 4 of qs bytes 0..15, trits 0-1 of 16..23
//   quarter 3: elements 96..127, trits 2-4 of qs bytes 16..23, the qh tail
constexpr constant int TN_BM = 64, TN_BN = 64, TN_BK = 64, TN_LD = TN_BK + 8;

// `COUNT` trits from trit `n0` of a word's four bytes (`pow3` = 3^n0): trit
// `n0 + n` of byte `c` lands at `out[at + n_step * n + c]`, as `(t - 1) d`.
template <int COUNT>
inline void ptq1_0_word_trits(uint word, uint pow3, half d, thread half *out, int at, int n_step) {
  uint even = ((word & 0x00FF00FFu) * pow3) & 0x00FF00FFu;
  uint odd = (((word >> 8) & 0x00FF00FFu) * pow3) & 0x00FF00FFu;
#pragma unroll
  for (int n = 0; n < COUNT; n++) {
    const uint pe = even + (even << 1), po = odd + (odd << 1);
    even = pe & 0x00FF00FFu;
    odd = po & 0x00FF00FFu;
    const half4 t =
        half4(half((pe >> 8) & 3u), half((po >> 8) & 3u), half(pe >> 24), half(po >> 24));
    const half4 v = fma(t, half4(d), half4(-d));
#pragma unroll
    for (int c = 0; c < 4; c++)
      out[at + n_step * n + c] = v[c];
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
ptq1_0_qmm_nax(const device uint8_t *w [[buffer(0)]], const device bfloat *x [[buffer(1)]],
               device bfloat *y [[buffer(2)]], constant int &M [[buffer(3)]],
               constant int &N [[buffer(4)]], constant int &K [[buffer(5)]],
               uint2 tile [[threadgroup_position_in_grid]],
               ushort lane [[thread_index_in_simdgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half staged[2 * TN_BN * TN_LD];
  const int y_row = int(tile.y) * TN_BM, y_col = int(tile.x) * TN_BN;
  const int blocks = K / PTQ1_0_BLOCK;
  const ulong row_bytes = ulong(blocks) * PTQ1_0_BLOCK_BYTES;

  // The decode: bank row `bi` of the tile, quarter `2 (step % 2) + hh`.
  const short bi = 32 * (sg >> 1) + lane, hh = sg & 1;
  const device uint *src =
      reinterpret_cast<const device uint *>(w + ulong(y_col + bi) * row_bytes);
  uint raw[6];
  half d;

  // This simdgroup's 16 rows: a lane's two, clamped into the matrix.
  const int tile_rows = min(TN_BM, M - y_row);
  const int sm = 16 * int(sg);
  const int rows = min(16, tile_rows - sm);
  const short2 sc = nax_coord(lane);
  const int r0 = min(sm + int(sc.y), tile_rows - 1);
  const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
  const device bfloat *x0 = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
  const device bfloat *x1 = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;

  nax_frag<float> acc[4];
#pragma unroll
  for (short j = 0; j < 4; ++j)
    acc[j] = 0;
  vec<bfloat, 4> a_cur[4][2];
  vec<bfloat, 4> a_next[4][2];

  // Step `it`'s quarter of the bank row's block into `raw`: the qs words 0..3
  // (and 4..5 for quarter 2), or for quarter 3 words 4..5 and the qh word.
#define TN_FETCH(it)                                                                               \
  {                                                                                                \
    const device uint *b = src + ((it) >> 1) * (PTQ1_0_BLOCK_BYTES / 4);                           \
    const uint tail = b[6];                                                                        \
    d = as_type<half>(ushort(tail >> 16));                                                         \
    if (((it) & 1) == 0 || hh == 0) {                                                              \
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) raw[i] = b[i];             \
      if (((it) & 1) == 1) {                                                                       \
        raw[4] = b[4];                                                                             \
        raw[5] = b[5];                                                                             \
      }                                                                                            \
    } else {                                                                                       \
      raw[0] = b[4];                                                                               \
      raw[1] = b[5];                                                                               \
      raw[2] = tail;                                                                               \
    }                                                                                              \
  }
#define TN_STORE(dst0, it)                                                                         \
  {                                                                                                \
    threadgroup half *dst = (dst0) + bi * TN_LD + 32 * hh;                                         \
    half v[32];                                                                                    \
    const int quarter = 2 * ((it) & 1) + hh;                                                       \
    if (quarter < 2) {                                                                             \
      const uint pow3 = quarter == 0 ? 1u : 9u;                                                    \
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++)                             \
          ptq1_0_word_trits<2>(raw[i], pow3, d, v, 4 * i, 16);                                     \
    } else if (quarter == 2) {                                                                     \
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++)                             \
          ptq1_0_word_trits<1>(raw[i], 81u, d, v, 4 * i, 16);                                      \
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; i++)                             \
          ptq1_0_word_trits<2>(raw[4 + i], 1u, d, v, 16 + 4 * i, 8);                               \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; i++)                             \
          ptq1_0_word_trits<3>(raw[i], 9u, d, v, 4 * i, 8);                                        \
      uint pair = (raw[2] & 0xFFu) | ((raw[2] & 0xFF00u) << 8);                                    \
      _Pragma("clang loop unroll(full)") for (short n = 0; n < 4; n++) {                           \
        const uint p = pair + (pair << 1);                                                         \
        pair = p & 0x00FF00FFu;                                                                    \
        v[24 + 2 * n] = fma(half((p >> 8) & 3u), d, -d);                                           \
        v[25 + 2 * n] = fma(half(p >> 24), d, -d);                                                 \
      }                                                                                            \
    }                                                                                              \
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 4; i++) {                             \
      vec<half, 8> o;                                                                              \
      _Pragma("clang loop unroll(full)") for (short c = 0; c < 8; c++) o[c] = v[8 * i + c];       \
      *(threadgroup vec<half, 8> *)(dst + 8 * i) = o;                                              \
    }                                                                                              \
  }

  TN_FETCH(0);
  TN_STORE(staged, 0);
  if (rows > 0) {
    _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
      a_cur[s][0] = *(const device vec<bfloat, 4> *)(x0 + s * 16);
      a_cur[s][1] = *(const device vec<bfloat, 4> *)(x1 + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int steps = K / TN_BK;
  for (int it = 0; it < steps; it++) {
    const bool more = it + 1 < steps;
    if (more) {
      TN_FETCH(it + 1);
    }
    if (rows > 0) {
      const int kn = (more ? it + 1 : it) * TN_BK;
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        a_next[s][0] = *(const device vec<bfloat, 4> *)(x0 + kn + s * 16);
        a_next[s][1] = *(const device vec<bfloat, 4> *)(x1 + kn + s * 16);
      }
      const threadgroup half *ws = staged + (it & 1) * (TN_BN * TN_LD) + sc.y * TN_LD + sc.x;
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j += 2) {
          const threadgroup half *p0 = ws + (j * 16) * TN_LD + s * 16;
          const threadgroup half *p1 = p0 + 16 * TN_LD;
          nax_frag<half> b0, b1;
          _Pragma("clang loop unroll(full)") for (short h = 0; h < 2; h++) {
            const vec<half, 4> u0 = *(const threadgroup vec<half, 4> *)(p0 + h * 8 * TN_LD);
            const vec<half, 4> u1 = *(const threadgroup vec<half, 4> *)(p1 + h * 8 * TN_LD);
            _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          nax_frag<bfloat> a;
          _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) {
            a[c] = a_cur[s][0][c];
            a[4 + c] = a_cur[s][1][c];
          }
          nax_mma<true>(acc[j], acc[j + 1], a, b0, b1);
        }
      }
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        a_cur[s][0] = a_next[s][0];
        a_cur[s][1] = a_next[s][1];
      }
    }
    if (more) {
      TN_STORE(staged + ((it + 1) & 1) * (TN_BN * TN_LD), it + 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // A row past the matrix multiplied the last row (its clamp) and lands that
  // row's own value there again: no row guard in the multiply's code.
  if (rows <= 0)
    return;
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    device bfloat *to = y + ulong(y_row + (i == 0 ? r0 : r1)) * N + y_col + sc.x;
#pragma unroll
    for (short j = 0; j < 4; ++j) {
      vec<bfloat, 4> v;
#pragma unroll
      for (short c = 0; c < 4; ++c)
        v[c] = bfloat(acc[j][i * 4 + c]);
      *reinterpret_cast<device vec<bfloat, 4> *>(to + j * 16) = v;
    }
  }
}

#undef TN_FETCH
#undef TN_STORE
