#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void qmm_mpp_input_sums(const device bfloat *input [[buffer(0)]],
                               device float *sums [[buffer(1)]], constant int &width [[buffer(2)]],
                               constant uint &tile_rows [[buffer(3)]],
                               uint2 tile [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint group [[simdgroup_index_in_threadgroup]]) {
  uint row = tile.y * 4 + group;
  ulong offset = ulong(row) * width + tile.x * 64 + lane;
  float sum = simd_sum(float(input[offset]) + float(input[offset + 32]));
  if (lane == 0)
    sums[ulong(row / tile_rows) * tile_rows * (width / 64) + tile.x * tile_rows + row % tile_rows] =
        sum;
}

kernel void qmm_mpp_pack_bank(const device uint *codes [[buffer(0)]],
                              const device bfloat *scales [[buffer(1)]],
                              const device bfloat *biases [[buffer(2)]],
                              device uint *packed [[buffer(3)]], constant uint &width [[buffer(4)]],
                              constant uint &columns [[buffer(5)]],
                              uint word [[thread_position_in_grid]]) {
  ulong words = ulong(columns) * width / 8;
  if (word >= words)
    return;
  uint column = word / (width / 8);
  uint group = (word % (width / 8)) / 8;
  ulong parameter = (ulong(column / 256) * (width / 64) + group) * 256 + column % 256;
  packed[parameter * 8 + word % 8] = codes[word];
  if (word % 8 == 0) {
    device bfloat *factors = reinterpret_cast<device bfloat *>(packed + words);
    ulong source = ulong(column) * (width / 64) + group;
    factors[parameter] = scales[source];
    factors[ulong(columns) * (width / 64) + parameter] = biases[source];
  }
}

#include "../prim/mpp.h"
#include "moe/expert_at.h"
#include "fp_codes.h"

template <int M, int N, int S, bool PACKED, bool RELAXED, int PARTS, bool PAIRED, bool LOCAL,
          int ROW_GROUP, class Index>
[[kernel]] void
affine_qmm_mpp(const device uchar *weights [[buffer(0)]], const device bfloat *scales [[buffer(1)]],
               const device bfloat *biases [[buffer(2)]], const device bfloat *input [[buffer(3)]],
               device bfloat *output [[buffer(4)]], constant int &width [[buffer(5)]],
               constant int &columns [[buffer(6)]], const device float *sums [[buffer(7)]],
               constant int &rows [[buffer(8)]], constant int &stride [[buffer(9)]],
               uint3 position [[threadgroup_position_in_grid]],
               uint thread_id [[thread_index_in_threadgroup]]) {
  uint row_tile = position.y, column_tile = position.x;
  if constexpr (ROW_GROUP == 0) {
    row_tile = position.x / (columns / N);
    column_tile = position.x % (columns / N);
  } else if constexpr (ROW_GROUP > 0) {
    uint span = ROW_GROUP * (columns / N);
    uint first = (position.x / span) * ROW_GROUP;
    uint count = min(uint(ROW_GROUP), uint(rows / M) - first);
    row_tile = first + (position.x % span) % count;
    column_tile = (position.x % span) / count;
  }
  const int groups = width / 64, groups_total = stride / 64;
  const uint row = row_tile * M, column = column_tile * N;
  const uint part = LOCAL ? thread_id / (S * 32) : position.z;
  if constexpr (PACKED) {
    scales = reinterpret_cast<const device bfloat *>(weights + Index(columns) * stride / 2);
    biases = scales + Index(columns) * groups_total;
  }
  const Index weight_base = PACKED ? Index(column / 256) * groups_total * 8192 + (column % 256) * 32
                                   : Index(column) * (stride / 2);
  auto activations = tensor(const_cast<device bfloat *>(input) + Index(row) * width,
                            dextents<int, 2>{width, M}, array<int, 2>{1, width});
  auto weight_view = [&](uint group) {
    Index offset = weight_base + Index(group) * (PACKED ? 8192 : 32);
    return tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        const_cast<device uchar *>(weights) + offset, dextents<int, 2>{64, N},
        array<int, 2>{1, PACKED ? 64 : stride});
  };
  constexpr auto descriptor = matmul2d_descriptor(M, N, 64, false, true, RELAXED);
  matmul2d<descriptor, execution_simdgroups<S>> multiply;
  auto a = activations.template slice<64, M>(0, 0);
  auto b = weight_view(0).template slice<64, N>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  auto dot = [&](uint group, thread decltype(total) &result) {
    auto lhs = activations.template slice<64, M>(group * 64, 0);
    auto rhs = weight_view(group).template slice<64, N>(0, 0);
    multiply.run(lhs, rhs, result);
  };
  auto accumulate = [&](uint group, const thread decltype(total) &result) {
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      Index parameter = PACKED ? (Index(column / 256) * groups_total + group) * 256 + column % 256 + at[0]
                               : Index(column + at[0]) * groups_total + group;
      Index sum = Index(row_tile) * M * groups + group * M + at[1];
      total[i] += result[i] * float(scales[parameter]) + sums[sum] * float(biases[parameter]);
    });
  };
  uint group = part * (groups / PARTS);
  const uint end = (part + 1) * (groups / PARTS);
  if constexpr (PAIRED) {
    for (; group + 1 < end; group += 2) {
      decltype(total) first, second;
      dot(group, first);
      dot(group + 1, second);
      accumulate(group, first);
      accumulate(group + 1, second);
    }
  }
  for (; group < end; ++group) {
    decltype(total) result;
    dot(group, result);
    accumulate(group, result);
  }
  if constexpr (LOCAL) {
    threadgroup float partials[PARTS * M * N];
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      partials[(part * M + at[1]) * N + at[0]] = total[i];
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < M * N; i += S * 32 * PARTS) {
      float sum = 0;
      for (uint p = 0; p < PARTS; ++p)
        sum += partials[p * M * N + i];
      if (row + i / N < uint(rows))
        output[Index(row + i / N) * columns + column + i % N] = bfloat(sum);
    }
  } else if constexpr (PARTS > 1) {
    auto destination = tensor(reinterpret_cast<device float *>(output) +
                                  Index(part) * rows * columns + Index(row) * columns + column,
                              dextents<int, 2>{columns, M}, array<int, 2>{1, columns});
    total.store(destination.template slice<N, M>(0, 0));
  } else {
    auto converted =
        multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
    mpp_for_each(total, valid_mask,
                 [&](ushort i) __attribute__((always_inline)) { converted[i] = bfloat(total[i]); });
    auto destination = tensor(output + Index(row) * columns + column, dextents<int, 2>{columns, M},
                              array<int, 2>{1, columns});
    converted.store(destination.template slice<N, M>(0, 0));
  }
}

#define PIE_MPP_POINT(name, m, n, s, packed, relaxed, parts, paired, local, grid, index)           \
  template [[host_name(name)]] [[kernel]] void                                                     \
  affine_qmm_mpp<m, n, s, packed, relaxed, parts, paired, local, grid, index>(                     \
      const device uchar *, const device bfloat *, const device bfloat *, const device bfloat *,   \
      device bfloat *, constant int &, constant int &, const device float *, constant int &,       \
      constant int &, uint3, uint);

// The multiply of a routed tile's first `MM` of its `M` rows against `N` columns of its
// expert's bank, landed in `output`; the input sums stay laid a whole `M`-row tile at a time.
template <int MM, int M, int N, int S>
__attribute__((always_inline)) void
affine_qmm_mpp_routed_rows(const device uchar *weights, const device bfloat *scales,
                           const device bfloat *biases, const device bfloat *input,
                           device bfloat *output, int width, int columns, const device float *sums,
                           uint row_tile, ulong column) {
  const int groups = width / 64;
  const uint row = row_tile * M;
  auto activations = tensor(const_cast<device bfloat *>(input) + ulong(row) * width,
                            dextents<int, 2>{width, MM}, array<int, 2>{1, width});
  auto weight_view = [&](uint group) {
    return tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(
        const_cast<device uchar *>(weights) + column * (width / 2) + ulong(group) * 32,
        dextents<int, 2>{64, N}, array<int, 2>{1, width});
  };
  constexpr auto descriptor = matmul2d_descriptor(MM, N, 64, false, true, false);
  matmul2d<descriptor, execution_simdgroups<S>> multiply;
  auto a = activations.template slice<64, MM>(0, 0);
  auto b = weight_view(0).template slice<64, N>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  for (uint group = 0; group < uint(groups); ++group) {
    decltype(total) result;
    auto lhs = activations.template slice<64, MM>(group * 64, 0);
    auto rhs = weight_view(group).template slice<64, N>(0, 0);
    multiply.run(lhs, rhs, result);
    mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
      auto at = total.get_multidimensional_index(i);
      const ulong parameter = (column + at[0]) * groups + group;
      const ulong sum = ulong(row_tile) * M * groups + group * M + at[1];
      total[i] += result[i] * float(scales[parameter]) + sums[sum] * float(biases[parameter]);
    });
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
  mpp_for_each(total, valid_mask,
               [&](ushort i) __attribute__((always_inline)) { converted[i] = bfloat(total[i]); });
  auto destination = tensor(output + ulong(row) * columns + column, dextents<int, 2>{columns, MM},
                            array<int, 2>{1, columns});
  converted.store(destination.template slice<N, MM>(0, 0));
}

// The routed twin of the in-place kernel: a row tile belongs to one expert, whose bank lies
// `expert * columns` rows into the planes, and a tile no expert claimed is left unwritten.
// A 16-row tile whose last 8 rows are padding (as `perm` says) multiplies its first 8 alone:
// a decode wave of distinct prompts routes a few rows an expert, which mostly fill half a tile,
// and the half multiply reads the same codes at half the work. On an M5 Max over 32 distinct
// prompts on Qwen3-30B-A3B the routed matmuls take 31.8 ms a step where whole tiles took 34.3.
template <int M, int N, int S, int TILE>
[[kernel]] void
affine_qmm_mpp_routed(const device uchar *weights [[buffer(0)]],
                      const device bfloat *scales [[buffer(1)]],
                      const device bfloat *biases [[buffer(2)]],
                      const device bfloat *input [[buffer(3)]],
                      device bfloat *output [[buffer(4)]], constant int &width [[buffer(5)]],
                      constant int &columns [[buffer(6)]], const device float *sums [[buffer(7)]],
                      const device int *tile_expert [[buffer(8)]],
                      const device int *perm [[buffer(9)]], PIE_EXPERT_TABLE_ARGS,
                      uint3 position [[threadgroup_position_in_grid]]) {
  const uint column_tile = position.x, row_tile = position.y;
  const int expert = tile_expert[row_tile * M / TILE];
  if (expert < 0)
    return;
  const int groups = width / 64;
  // The expert's planes as the bank lays them, or where its table puts the
  // piece holding this tile's N columns; `column` counts from the expert's.
  const ulong column = column_tile * N;
  const ulong w_row = ulong(width / 2), g_row = ulong(groups) * sizeof(bfloat);
  weights = (const device uchar *)expert_plane((const device char *)weights, codes_at, pieces,
                                               piece_rows, ulong(columns) * w_row, w_row,
                                               uint(expert), uint(column));
  scales = (const device bfloat *)expert_plane((const device char *)scales, scales_at, pieces,
                                               piece_rows, ulong(columns) * g_row, g_row,
                                               uint(expert), uint(column));
  biases = (const device bfloat *)expert_plane((const device char *)biases, biases_at, pieces,
                                               piece_rows, ulong(columns) * g_row, g_row,
                                               uint(expert), uint(column));
  if constexpr (M == 16) {
    if (perm[row_tile * M + M / 2] < 0) {
      affine_qmm_mpp_routed_rows<M / 2, M, N, S>(weights, scales, biases, input, output, width,
                                                 columns, sums, row_tile, column);
      return;
    }
  }
  affine_qmm_mpp_routed_rows<M, M, N, S>(weights, scales, biases, input, output, width, columns,
                                         sums, row_tile, column);
}

#define PIE_MPP_ROUTED_POINT(name, m, n, s, tile)                                                  \
  template [[host_name(name)]] [[kernel]] void affine_qmm_mpp_routed<m, n, s, tile>(               \
      const device uchar *, const device bfloat *, const device bfloat *, const device bfloat *,   \
      device bfloat *, constant int &, constant int &, const device float *, const device int *,   \
      const device int *, PIE_EXPERT_TABLE_TYPES, uint3);

// The routed block-format matmul on the MPP matmul: each 64-wide slice of the expert's codes
// is decoded into threadgroup bfloat and multiplied there, two slices in flight so one barrier
// separates a slice's decode from its multiply. MXFP4: an E2M1 value times its power-of-two
// block scale, exact in bfloat. NVFP4: an E2M1 value times its e4m3 scale, exact, then its
// row's f32 tensor scale, rounded once. MXFP8: an E4M3 value times its power-of-two block
// scale. Block FP8: an E4M3 value times its 128x128 tile's f32 factor, rounded once.
inline float mpp_mxfp4_scale(uchar code) {
  return code == 0xff ? NAN : metal::ldexp(1.0f, int(code) - 127);
}

// The multiply of a routed MXFP4 tile's first `R` rows: every thread decodes its run of each
// slice into `staged`, and the matmul reads only the rows an expert holds.
constant constexpr int BK_MPP_BLOCK = 64;

template <int R, int N, int S, int BK, int LD, bool BIAS, class Decode>
inline void mxfp4_mpp_rows(const device bfloat *input, device bfloat *output, int width,
                           int columns, const device bfloat *bias, ulong column, uint row,
                           uint column_tile, threadgroup bfloat (&staged)[2][N * LD],
                           thread Decode &decode) {
  auto activations = tensor(const_cast<device bfloat *>(input) + ulong(row) * width,
                            dextents<int, 2>{width, R}, array<int, 2>{1, width});
  auto weight_view = [&](uint buffer) {
    return tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        staged[buffer], dextents<int, 2>{BK, N}, array<int, 2>{1, LD});
  };
  constexpr auto descriptor = matmul2d_descriptor(
      R, N, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<S>> multiply;
  auto a = activations.template slice<BK, R>(0, 0);
  auto b = weight_view(0).template slice<BK, N>(0, 0);
  auto total =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  const ulong valid_mask = mpp_valid_mask(total);
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) { total[i] = 0; });
  uint buffer = 0;
  auto codes = decode.load(0);
  for (int k0 = 0; k0 < width; k0 += BK, buffer ^= 1) {
    decode.store(codes, staged[buffer]);
    if (k0 + BK < width)
      codes = decode.load(k0 + BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto lhs = activations.template slice<BK, R>(k0, 0);
    auto rhs = weight_view(buffer).template slice<BK, N>(0, 0);
    multiply.run(lhs, rhs, total);
  }
  auto converted =
      multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), bfloat>();
  mpp_for_each(total, valid_mask, [&](ushort i) __attribute__((always_inline)) {
    float value = total[i];
    if constexpr (BIAS)
      value += float(bias[column + total.get_multidimensional_index(i)[0]]);
    converted[i] = bfloat(value);
  });
  auto destination = tensor(output + ulong(row) * columns + column_tile * N,
                            dextents<int, 2>{columns, R}, array<int, 2>{1, columns});
  converted.store(destination.template slice<N, R>(0, 0));
}

// The format of a block bank's codes: `FMT`.
constant constexpr int MPP_MXFP4 = 1, MPP_NVFP4 = 2, MPP_MXFP8 = 3, MPP_TILE_FP8 = 4;

// Whether a format's codes are bytes (E4M3), not nibbles.
constexpr bool mpp_bytes(int fmt) { return fmt == MPP_MXFP8 || fmt == MPP_TILE_FP8; }

// A thread's run of a weight row a slice: 32 codes (16 bytes of E2M1 codes, 32 of E4M3 ones),
// their block's scale (an NVFP4 run's two blocks' scales), and an NVFP4 row's tensor scale.
template <int FMT> struct BlockRun {
  uint4 words[mpp_bytes(FMT) ? 2 : 1];
  float scale;
  float scale2;
};

template <int FMT> struct BlockDecoder {
  const device uchar *code_row;
  const device uchar *scale_row;
  float gain;
  uint offset;
  BlockRun<FMT> load(uint k0) const {
    BlockRun<FMT> run;
    if constexpr (mpp_bytes(FMT)) {
      run.words[0] = *reinterpret_cast<const device uint4 *>(code_row + k0);
      run.words[1] = *reinterpret_cast<const device uint4 *>(code_row + k0 + 16);
      run.scale = FMT == MPP_TILE_FP8
                      ? reinterpret_cast<const device float *>(scale_row)[k0 / 128]
                      : fp_e8m0(scale_row[k0 / 32]);
      run.scale2 = 0;
    } else if constexpr (FMT == MPP_NVFP4) {
      run.words[0] = *reinterpret_cast<const device uint4 *>(code_row + k0 / 2);
      run.scale = fp_e4m3(scale_row[k0 / 16]);
      run.scale2 = fp_e4m3(scale_row[k0 / 16 + 1]);
    } else {
      run.words[0] = *reinterpret_cast<const device uint4 *>(code_row + k0 / 2);
      run.scale = mpp_mxfp4_scale(scale_row[k0 / 32]);
      run.scale2 = 0;
    }
    return run;
  }
  void store(BlockRun<FMT> run, threadgroup bfloat *into) const {
    threadgroup bfloat4 *to = reinterpret_cast<threadgroup bfloat4 *>(into + offset);
    if constexpr (mpp_bytes(FMT)) {
      // Four E4M3 codes a word, each times its block's scale.
#pragma unroll
      for (int w = 0; w < 8; ++w)
        to[w] = bfloat4(fp_e4m3x4(run.words[w / 4][w % 4]) * run.scale);
      return;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        // An E2M1 code's low three bits placed at a half's bits 9..11 read as the code's value
        // over 2^14, exactly.
        const uint word = run.words[0][w] >> (16 * h);
        const uint low = ((word & 0x7u) << 9) | ((word & 0x8u) << 12) |
                         ((word & 0x70u) << 21) | ((word & 0x80u) << 24);
        const uint high = (((word >> 8) & 0x7u) << 9) | (((word >> 8) & 0x8u) << 12) |
                          (((word >> 8) & 0x70u) << 21) | (((word >> 8) & 0x80u) << 24);
        // An NVFP4 run's first 16 codes (words 0 and 1) lie in its first block.
        const float scale = FMT == MPP_NVFP4 && w >= 2 ? run.scale2 : run.scale;
        float2 a = float2(as_type<half2>(low) * half(16384.0h)) * scale;
        float2 b = float2(as_type<half2>(high) * half(16384.0h)) * scale;
        if constexpr (FMT == MPP_NVFP4) {
          a *= gain;
          b *= gain;
        }
        to[2 * w + h] = bfloat4(bfloat(a.x), bfloat(a.y), bfloat(b.x), bfloat(b.y));
      }
    }
  }
};

template <int FMT, int M, int N, int S, int TILE, bool BIAS>
[[kernel]] void
block_qmm_mpp_routed(const device uchar *codes [[buffer(0)]],
                     const device uchar *scales [[buffer(1)]],
                     const device bfloat *input [[buffer(2)]], device bfloat *output [[buffer(3)]],
                     constant int &width [[buffer(4)]], constant int &columns [[buffer(5)]],
                     const device bfloat *bias [[buffer(6)]],
                     const device int *tile_expert [[buffer(7)]],
                     const device int *perm [[buffer(8)]],
                     const device float *gains [[buffer(9)]], PIE_EXPERT_TABLE_ARGS,
                     uint3 position [[threadgroup_position_in_grid]],
                     uint thread_id [[thread_index_in_threadgroup]]) {
  constexpr bool BYTES = mpp_bytes(FMT), TILED = FMT == MPP_TILE_FP8;
  // A row's codes a slice, and its scales a row: one a 32-code block, or a 16-code one.
  constexpr int SLICE_BYTES = BYTES ? BK_MPP_BLOCK : BK_MPP_BLOCK / 2;
  constexpr int BK = BK_MPP_BLOCK, LD = BK + 8, THREADS = 32 * S;
  constexpr int BLOCK = FMT == MPP_NVFP4 ? 16 : 32;
  constexpr int PER_THREAD = N * SLICE_BYTES / THREADS;
  const uint column_tile = position.x, row_tile = position.y;
  const int expert = tile_expert[row_tile * M / TILE];
  if (expert < 0)
    return;
  const uint row = row_tile * M;
  // The expert's planes as the bank lays them, or where its table puts the
  // piece holding this tile's N columns; `column` counts from the expert's.
  const ulong column = column_tile * N;
  const ulong w_row = BYTES ? ulong(width) : ulong(width / 2), s_row = ulong(width / BLOCK);
  // A tile's factors: one f32 a 128 codes and one what is left of a row, a row of them a 128
  // columns.
  const ulong t_row = ulong((width + 127) / 128) * sizeof(float);
  codes = (const device uchar *)expert_plane((const device char *)codes, codes_at, pieces,
                                             piece_rows, ulong(columns) * w_row, w_row,
                                             uint(expert), uint(column));
  if (TILED) {
    // A bank read in place: tiled factors have no piece table.
    scales += (ulong(expert) * ulong((columns + 127) / 128) + (column / 128)) * t_row;
  } else {
    scales = (const device uchar *)expert_plane((const device char *)scales, scales_at, pieces,
                                                piece_rows, ulong(columns) * s_row, s_row,
                                                uint(expert), uint(column));
  }
  if (FMT == MPP_NVFP4) {
    gains = (const device float *)expert_plane((const device char *)gains, biases_at, pieces,
                                               piece_rows, ulong(columns) * sizeof(float),
                                               sizeof(float), uint(expert), uint(column));
  }
  if (BIAS) {
    bias = (const device bfloat *)expert_plane((const device char *)bias, bias_at, pieces,
                                               piece_rows, ulong(columns) * sizeof(bfloat),
                                               sizeof(bfloat), uint(expert), uint(column));
  }
  threadgroup bfloat staged[2][N * LD];

  // This thread's run of 32 codes of one weight row (PER_THREAD bytes), on a 16-byte boundary
  // inside one 32-code block: one MXFP block's exponent, or two NVFP4 blocks' scales.
  static_assert(PER_THREAD == (BYTES ? 32 : 16), "a thread decodes one run of 32 codes");
  const uint first = thread_id * 32;
  const uint n = first / BK, code = first % BK;
  BlockDecoder<FMT> decode{
      codes + (column + n) * w_row + (BYTES ? code : code / 2),
      TILED ? scales + ((column + n) / 128 - column / 128) * t_row
            : scales + (column + n) * s_row + code / BLOCK,
      FMT == MPP_NVFP4 ? gains[column + n] : 1.0f,
      n * LD + code};
  // An expert's rows fill its tiles from the front, so a tile whose later rows no route
  // claimed multiplies only its leading 16 or 32 rows (of 64), or 8 (of 16: a decode wave's
  // few routes an expert).
  if constexpr (M == 64) {
    if (perm[row + 16] < 0) {
      mxfp4_mpp_rows<16, N, S, BK, LD, BIAS>(input, output, width, columns, bias, column, row,
                                             column_tile, staged, decode);
      return;
    }
    if (perm[row + 32] < 0) {
      mxfp4_mpp_rows<32, N, S, BK, LD, BIAS>(input, output, width, columns, bias, column, row,
                                             column_tile, staged, decode);
      return;
    }
  }
  if constexpr (M == 16) {
    if (perm[row + 8] < 0) {
      mxfp4_mpp_rows<8, N, S, BK, LD, BIAS>(input, output, width, columns, bias, column, row,
                                            column_tile, staged, decode);
      return;
    }
  }
  mxfp4_mpp_rows<M, N, S, BK, LD, BIAS>(input, output, width, columns, bias, column, row,
                                        column_tile, staged, decode);
}

#define PIE_MPP_BLOCK_POINT(name, format, m, n, s, tile, bias)                                     \
  template [[host_name(name)]] [[kernel]] void block_qmm_mpp_routed<format, m, n, s, tile, bias>(  \
      const device uchar *, const device uchar *, const device bfloat *, device bfloat *,          \
      constant int &, constant int &, const device bfloat *, const device int *, const device int *, \
      const device float *, PIE_EXPERT_TABLE_TYPES, uint3, uint);
