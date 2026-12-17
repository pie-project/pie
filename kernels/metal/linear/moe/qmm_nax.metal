#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "../../prim/mpp.h"
#include "expert_at.h"
#include "../fp_codes.h"

// The routed prompt matmul on the tensor ops a simdgroup at a time: a threadgroup multiplies
// a BM-row tile of one expert's sorted rows by a 128-column slice of that expert's bank. Each
// step of K (below) the threadgroup decodes the slice's codes into threadgroup bfloat once
// for all its rows (an affine code times its group's scale plus its zero point, rounded once;
// an E2M1 code times its block's power of two, exact; an NVFP4 E2M1 code times its e4m3
// scale, exact, then its row's tensor scale, rounded once; an MXFP8 E4M3 code times its
// block's power of two), and each of its BM/16 simdgroups
// multiplies its 32x64 share as four 16x32 sums it keeps across the whole of K, four
// independent chains of tensor-op steps, the rows read straight from the sorted stack.
// Nothing is folded a group at a time, so the matmul needs no input sums. A simdgroup's
// 16-row block whose first row is padding skips its steps (an expert's rows fill its tiles
// from the front), as does a simdgroup whose 64 columns lie past the bank's last (N an odd
// number of 64s).

inline float nax_mxfp4_scale(uchar code) {
  return code == 0xff ? NAN : metal::ldexp(1.0f, int(code) - 127);
}

// A threadgroup's memory on the Apple GPUs (the Metal feature set tables' maximum, as
// `plugins.rs` states it for a pipeline's `max_smem`).
constant constexpr int PIE_THREADGROUP_BYTES = 32 * 1024;

// The format of a bank's codes: `FMT`.
constant constexpr int NAX_AFFINE = 0, NAX_MXFP4 = 1, NAX_NVFP4 = 2, NAX_MXFP8 = 3;

// A run of a weight row a step: 32 codes (16 bytes of 4-bit codes, 32 of 8-bit ones), their
// scale (an NVFP4 run's two 16-code blocks' scales) and zero point (an NVFP4 row's tensor
// scale).
template <bool BYTES>
struct NaxRun {
  uint4 words[BYTES ? 2 : 1];
  float scale;
  float scale2;
  float zero;
};

template <int BM, int FMT, bool BIAS>
[[kernel]] void routed_qmm_nax(const device uchar *codes [[buffer(0)]],
                               const device uchar *scales [[buffer(1)]],
                               const device bfloat *zeros [[buffer(2)]],
                               const device bfloat *input [[buffer(3)]],
                               device bfloat *output [[buffer(4)]],
                               constant int &width [[buffer(5)]],
                               constant int &columns [[buffer(6)]],
                               const device bfloat *bias [[buffer(7)]],
                               const device int *tile_expert [[buffer(8)]],
                               const device int *perm [[buffer(9)]], PIE_EXPERT_TABLE_ARGS,
                               uint3 position [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]]) {
  // A step is BK deep: a 32-code run, or the format's scale group where that is longer (an
  // affine bank's 64), so a run reads its group's factors once. Where two stages of the slice
  // (128 rows, padded 8 to spread the banks) fit the threadgroup's memory, the next step
  // decodes into one while the tensor ops read the other: one barrier a step, and the decode
  // runs under the other simdgroups' products. Otherwise one stage is decoded between two
  // barriers.
  constexpr int BN = 128, BK = FMT == NAX_AFFINE ? 64 : 32, LD = BK + 8, THREADS = BM * 2;
  constexpr int STAGES = 2 * BN * LD * int(sizeof(bfloat)) <= PIE_THREADGROUP_BYTES ? 2 : 1;
  // The step's 128 rows of BK/32 32-code runs each, RUNS a thread: thread `tid` takes row
  // `tid % 128`'s runs from `32 * (tid / 128)` on.
  constexpr int RUNS = BN * (BK / 32) / THREADS;
  static_assert(RUNS >= 1 && THREADS % BN == 0 && BM % 32 == 0,
                "a tile is whole 32-row simdgroup blocks, a thread to a slice row or more");
  const uint column_tile = position.x, row_tile = position.y;
  const int expert = tile_expert[row_tile];
  if (expert < 0)
    return;
  const uint row = row_tile * BM;
  const ulong column = ulong(column_tile) * BN;
  constexpr bool BYTES = FMT == NAX_MXFP8;
  const ulong code_row = BYTES ? ulong(width) : ulong(width / 2);
  // A scale a 64-wide group (bfloat), a 32-wide block (one E8M0 byte) or a 16-wide one (one
  // E4M3 byte).
  const ulong scale_row = FMT == NAX_AFFINE  ? ulong(width / 64) * sizeof(bfloat)
                          : FMT == NAX_NVFP4 ? ulong(width / 16)
                                             : ulong(width / 32);
  codes = (const device uchar *)expert_plane((const device char *)codes, codes_at, pieces,
                                             piece_rows, ulong(columns) * code_row, code_row,
                                             uint(expert), uint(column));
  scales = (const device uchar *)expert_plane((const device char *)scales, scales_at, pieces,
                                              piece_rows, ulong(columns) * scale_row, scale_row,
                                              uint(expert), uint(column));
  if constexpr (FMT == NAX_AFFINE)
    zeros = (const device bfloat *)expert_plane((const device char *)zeros, biases_at, pieces,
                                                piece_rows, ulong(columns) * scale_row,
                                                scale_row, uint(expert), uint(column));
  // An NVFP4 bank's tensor scales ride in the zero points' place, one f32 a row.
  const device float *gains =
      FMT == NAX_NVFP4
          ? (const device float *)expert_plane((const device char *)zeros, biases_at, pieces,
                                               piece_rows, ulong(columns) * sizeof(float),
                                               sizeof(float), uint(expert), uint(column))
          : nullptr;
  if constexpr (BIAS)
    bias = (const device bfloat *)expert_plane((const device char *)bias, bias_at, pieces,
                                               piece_rows, ulong(columns) * sizeof(bfloat),
                                               sizeof(bfloat), uint(expert), uint(column));

  threadgroup bfloat staged[STAGES * BN * LD];
  const uint n = THREADS == BN ? uint(tid) : tid % BN;
  const uint first = THREADS == BN ? 0 : 32 * (tid / BN);
  // Past the bank's last column this thread decodes its slice's first row, which no kept
  // output reads.
  const ulong weight_row = column + (column + n < ulong(columns) ? n : 0);
  const device uchar *run_codes = codes + weight_row * code_row;
  // An NVFP4 row's tensor scale, the same at every step.
  const float gain = FMT == NAX_NVFP4 ? gains[weight_row] : 0.0f;
  auto load = [&](int k) {
    NaxRun<BYTES> run;
    run.scale2 = 0;
    if constexpr (BYTES) {
      run.words[0] = *reinterpret_cast<const device uint4 *>(run_codes + k);
      run.words[1] = *reinterpret_cast<const device uint4 *>(run_codes + k + 16);
    } else {
      run.words[0] = *reinterpret_cast<const device uint4 *>(run_codes + k / 2);
    }
    if constexpr (FMT == NAX_MXFP4) {
      run.scale = nax_mxfp4_scale(scales[weight_row * scale_row + k / 32]);
      run.zero = 0;
    } else if constexpr (FMT == NAX_MXFP8) {
      run.scale = fp_e8m0(scales[weight_row * scale_row + k / 32]);
      run.zero = 0;
    } else if constexpr (FMT == NAX_NVFP4) {
      // A run's two 16-code blocks' scales, adjacent bytes at an even offset (a run starts
      // at a multiple of 32 codes), read as one.
      const ushort pair =
          *reinterpret_cast<const device ushort *>(scales + weight_row * scale_row + k / 16);
      run.scale = fp_e4m3(uchar(pair & 0xff));
      run.scale2 = fp_e4m3(uchar(pair >> 8));
      run.zero = gain;
    } else {
      const ulong factor = weight_row * (scale_row / sizeof(bfloat)) + k / 64;
      run.scale = float(reinterpret_cast<const device bfloat *>(scales)[factor]);
      run.zero = float(zeros[factor]);
    }
    return run;
  };
  auto store = [&](const thread NaxRun<BYTES> &run, uint stage, uint at) {
    threadgroup bfloat4 *to =
        reinterpret_cast<threadgroup bfloat4 *>(staged + stage * (BN * LD) + n * LD + at);
    if constexpr (BYTES) {
      // Four E4M3 codes a word, each times its block's power of two.
#pragma unroll
      for (int w = 0; w < 8; ++w)
        to[w] = bfloat4(fp_e4m3x4(run.words[w / 4][w % 4]) * run.scale);
      return;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint word = run.words[0][w] >> (16 * h);
        if constexpr (FMT == NAX_MXFP4 || FMT == NAX_NVFP4) {
          // An E2M1 code's low three bits placed at a half's bits 9..11 read as the code's
          // value over 2^14, exactly.
          const uint low = ((word & 0x7u) << 9) | ((word & 0x8u) << 12) |
                           ((word & 0x70u) << 21) | ((word & 0x80u) << 24);
          const uint high = (((word >> 8) & 0x7u) << 9) | (((word >> 8) & 0x8u) << 12) |
                            (((word >> 8) & 0x70u) << 21) | (((word >> 8) & 0x80u) << 24);
          // An NVFP4 run's first 16 codes (words 0 and 1) lie in its first block.
          const float scale = FMT == NAX_NVFP4 && w >= 2 ? run.scale2 : run.scale;
          float2 a = float2(as_type<half2>(low) * half(16384.0h)) * scale;
          float2 b = float2(as_type<half2>(high) * half(16384.0h)) * scale;
          if constexpr (FMT == NAX_NVFP4) {
            a *= run.zero;
            b *= run.zero;
          }
          to[2 * w + h] = bfloat4(bfloat(a.x), bfloat(a.y), bfloat(b.x), bfloat(b.y));
        } else {
          const float4 q = float4(word & 0xfu, (word >> 4) & 0xfu, (word >> 8) & 0xfu,
                                  (word >> 12) & 0xfu);
          to[2 * w + h] = bfloat4(q * run.scale + run.zero);
        }
      }
    }
  };

  const uint tm = (sg / 2) * 32, tn = (sg % 2) * 64;
  const bool live0 = perm[row + tm] >= 0 && column + tn < ulong(columns),
             live1 = live0 && perm[row + tm + 16] >= 0;
  auto rows = tensor(const_cast<device bfloat *>(input) + ulong(row + tm) * width,
                     dextents<int, 2>{width, 32}, array<int, 2>{1, width});
  auto weights = tensor(staged + tn * LD, extents<int, BK, 64>{}, array<int, 2>{1, LD});
  auto weights1 = tensor(staged + (STAGES - 1) * BN * LD + tn * LD, extents<int, BK, 64>{},
                         array<int, 2>{1, LD});
  constexpr int SK = 32;
  constexpr auto descriptor = matmul2d_descriptor(
      16, 32, SK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto a0 = rows.template slice<SK, 16>(0, 0);
  auto b0 = weights.template slice<SK, 32>(0, 0);
  auto s00 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto s01 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto s10 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto s11 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  const ulong valid = mpp_valid_mask(s00);
  mpp_for_each(s00, valid, [&](ushort i) __attribute__((always_inline)) {
    s00[i] = 0;
    s01[i] = 0;
    s10[i] = 0;
    s11[i] = 0;
  });

  NaxRun<BYTES> next[RUNS];
#pragma unroll
  for (int j = 0; j < RUNS; ++j)
    next[j] = load(first + 32 * j);
  if constexpr (STAGES == 2) {
#pragma unroll
    for (int j = 0; j < RUNS; ++j)
      store(next[j], 0, first + 32 * j);
    if (BK < width) {
#pragma unroll
      for (int j = 0; j < RUNS; ++j)
        next[j] = load(BK + first + 32 * j);
    }
  }
  uint stage = 0;
  for (int k0 = 0; k0 < width; k0 += BK, stage ^= STAGES - 1) {
    // Every simdgroup is done reading the stage this step writes.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ahead = STAGES == 2 ? k0 + BK : k0;
    if (ahead < width) {
#pragma unroll
      for (int j = 0; j < RUNS; ++j)
        store(next[j], STAGES == 2 ? stage ^ 1 : 0, first + 32 * j);
      if (ahead + BK < width) {
#pragma unroll
        for (int j = 0; j < RUNS; ++j)
          next[j] = load(ahead + BK + first + 32 * j);
      }
    }
    // A single stage lands before the tensor ops read it.
    if constexpr (STAGES == 1)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live0)
      continue;
#pragma unroll
    for (int kk = 0; kk < BK; kk += SK) {
      auto step = [&](auto staged_weights) __attribute__((always_inline)) {
        auto w0 = staged_weights.template slice<SK, 32>(kk, 0);
        auto w1 = staged_weights.template slice<SK, 32>(kk, 32);
        auto x0 = rows.template slice<SK, 16>(k0 + kk, 0);
        op.run(x0, w0, s00);
        op.run(x0, w1, s01);
        if (live1) {
          auto x1 = rows.template slice<SK, 16>(k0 + kk, 16);
          op.run(x1, w0, s10);
          op.run(x1, w1, s11);
        }
      };
      if (stage == 0)
        step(weights);
      else
        step(weights1);
    }
  }
  if (!live0)
    return;

  auto land = [&](thread decltype(s00) &sum, uint r, uint c) __attribute__((always_inline)) {
    auto converted =
        op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
    mpp_for_each(sum, valid, [&](ushort i) __attribute__((always_inline)) {
      float value = sum[i];
      if constexpr (BIAS)
        value += float(bias[column + c + sum.get_multidimensional_index(i)[0]]);
      converted[i] = bfloat(value);
    });
    auto destination =
        tensor(output + ulong(row + r) * columns + column + c, dextents<int, 2>{columns, 16},
               array<int, 2>{1, columns});
    converted.store(destination.template slice<32, 16>(0, 0));
  };
  land(s00, tm, tn);
  land(s01, tm, tn + 32);
  if (live1) {
    land(s10, tm + 16, tn);
    land(s11, tm + 16, tn + 32);
  }
}

#define PIE_ROUTED_NAX_POINT(name, bm, format, biased)                                            \
  template [[host_name(name)]] [[kernel]] void routed_qmm_nax<bm, format, biased>(               \
      const device uchar *, const device uchar *, const device bfloat *, const device bfloat *,  \
      device bfloat *, constant int &, constant int &, const device bfloat *, const device int *, \
      const device int *, PIE_EXPERT_TABLE_TYPES, uint3, ushort, ushort);
