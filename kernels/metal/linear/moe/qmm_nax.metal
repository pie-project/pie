#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "../../prim/nax_frag.h"
#include "expert_at.h"
#include "../fp_codes.h"

// The routed prompt matmul on the tensor ops, laid out as the dense `affine_qmm_nax`
// (`linear/qmm_nax.metal`) and MLX's NAX qmm lay theirs: a threadgroup of four simdgroups
// multiplies a 64-row tile of one expert's sorted rows by a 64-column slice of that expert's
// bank, each simdgroup 16 rows by the slice's 64 columns. Each 64-deep step of K the
// threadgroup decodes the slice's codes into one of two threadgroup bfloat stages while the
// simdgroups multiply the other (an affine code times its group's scale plus its zero point,
// rounded once; an E2M1 code times its block's power of two, exact; an NVFP4 E2M1 code times
// its e4m3 scale, exact, then its row's tensor scale, rounded once; an MXFP8 E4M3 code times
// its block's power of two; a block FP8 code times its 128x128 tile's f32 factor, rounded
// once): one barrier a step. A simdgroup holds its operands in registers
// (`nax_frag.h`): its rows' activations go device to registers a step ahead, each 16-column
// fragment of the stage is read once a 16-deep step, and four 16x16 sums stay in registers
// across the whole of K. Nothing is folded a group at a time, so the matmul needs no input
// sums. A simdgroup whose 16 rows begin with padding skips its steps (an expert's rows fill
// its tiles from the front). The decode and the activation loads are macros: lambdas over the
// same state measure slower.

inline float nax_mxfp4_scale(uchar code) {
  return code == 0xff ? NAN : metal::ldexp(1.0f, int(code) - 127);
}

// The format of a bank's codes: `FMT`.
constant constexpr int NAX_AFFINE = 0, NAX_MXFP4 = 1, NAX_NVFP4 = 2, NAX_MXFP8 = 3,
                       NAX_TILE_FP8 = 4, NAX_AFFINE_G32 = 5, NAX_AFFINE_U8 = 6;

// Whether the kernel multiplies one projection by its rows as they lie, `rows` of them, the last
// tile's part full: no expert, no sort (`linear.matmul` over a weight in block codes).
constant bool nax_fc_plain [[function_constant(15)]];
constant bool nax_plain = is_function_constant_defined(nax_fc_plain) && nax_fc_plain;

// A tile's rows, its slice's columns (`kernels_metal::linear::moe::NAX_COLUMNS`) and a step's
// depth: a 64-wide affine group, or two 32-code runs of the block formats and of 32-wide groups.
constexpr constant int RN_BM = 64, RN_BN = 64, RN_BK = 64, RN_LD = RN_BK + 8;

template <int BM, int FMT, bool BIAS>
[[kernel, max_total_threads_per_threadgroup(128)]] void
routed_qmm_nax(const device uchar *codes [[buffer(0)]], const device uchar *scales [[buffer(1)]],
               const device bfloat *zeros [[buffer(2)]], const device bfloat *input [[buffer(3)]],
               device bfloat *output [[buffer(4)]], constant int &width [[buffer(5)]],
               constant int &columns [[buffer(6)]], const device bfloat *bias [[buffer(7)]],
               const device int *tile_expert [[buffer(8)]], const device int *perm [[buffer(9)]],
               PIE_EXPERT_TABLE_ARGS,
               constant int &rows [[buffer(19), function_constant(nax_plain)]], uint3 position [[threadgroup_position_in_grid]],
               ushort tid [[thread_index_in_threadgroup]],
               ushort lane [[thread_index_in_simdgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(BM == RN_BM, "a tile is four simdgroups' 16 rows");
  const uint column_tile = position.x, row_tile = position.y;
  const int expert = nax_plain ? 0 : tile_expert[row_tile];
  if (expert < 0)
    return;
  const uint row = row_tile * BM;
  const ulong column = ulong(column_tile) * RN_BN;
  constexpr bool BYTES = fp_bytes(FMT) || FMT == NAX_AFFINE_U8;
  const ulong code_row = BYTES ? ulong(width) : ulong(width / 2);
  constexpr bool AFFINE = FMT == NAX_AFFINE || FMT == NAX_AFFINE_G32 || FMT == NAX_AFFINE_U8;
  constexpr int GROUP = FMT == NAX_AFFINE_G32 ? 32 : 64;
  // A scale an affine group (bfloat), a 32-wide block (one E8M0 byte), a 16-wide one (one
  // E4M3 byte) or a 128-wide tile (an f32), a row's last over what is left.
  constexpr int COLUMNS = fp_scale_columns(FMT), ROWS = AFFINE ? 1 : fp_scale_rows(FMT);
  const ulong scale_row =
      AFFINE ? ulong(width / GROUP) * sizeof(bfloat)
             : ulong((width + COLUMNS - 1) / COLUMNS) * fp_scale_bytes(FMT);
  codes = (const device uchar *)expert_plane((const device char *)codes, codes_at, pieces,
                                             piece_rows, ulong(columns) * code_row, code_row,
                                             uint(expert), uint(column));
  if constexpr (ROWS > 1) {
    // A bank read in place, a row of its factors a tile of columns: no piece table.
    scales += ulong(expert) * ulong((columns + ROWS - 1) / ROWS) * scale_row;
  } else {
    scales = (const device uchar *)expert_plane((const device char *)scales, scales_at, pieces,
                                                piece_rows, ulong(columns) * scale_row,
                                                scale_row, uint(expert), uint(column));
  }
  if constexpr (AFFINE)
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

  threadgroup bfloat staged[2 * RN_BN * RN_LD];
  // The decode: thread `tid` takes the slice's row `tid / 2` and the 32 codes from
  // `32 * (tid % 2)` of each step.
  const uint bi = tid >> 1, bj = (tid & 1) * 32;
  const ulong weight_row = column + bi;
  const device uchar *run_codes = codes + weight_row * code_row + (BYTES ? bj : bj / 2);
  const device uchar *run_scales = scales + (weight_row / ROWS) * scale_row;
  // An NVFP4 row's tensor scale, the same at every step.
  const float gain = FMT == NAX_NVFP4 ? gains[weight_row] : 0.0f;
  uint4 words[BYTES ? 2 : 1];
  float scale, scale2, zero;

#define RN_FETCH(k)                                                                                \
  {                                                                                                \
    const int at = (k) + int(bj);                                                                  \
    words[0] = *reinterpret_cast<const device uint4 *>(run_codes + (BYTES ? (k) : (k) / 2));      \
    /* A byte code's run is two words; `words` then has two. The index is written `BYTES ? 1 : 0` \
       so the discarded branch of a nibble format (one word) still indexes in bounds. */          \
    if constexpr (BYTES)                                                                           \
      words[BYTES ? 1 : 0] = *reinterpret_cast<const device uint4 *>(run_codes + (k) + 16);        \
    scale2 = 0;                                                                                    \
    zero = 0;                                                                                      \
    if constexpr (FMT == NAX_MXFP4) {                                                              \
      scale = nax_mxfp4_scale(run_scales[at / 32]);                                                \
    } else if constexpr (fp_bytes(FMT) && fp_scale_bytes(FMT) == 1) {                              \
      scale = fp_e8m0(run_scales[at / COLUMNS]);                                                   \
    } else if constexpr (fp_bytes(FMT)) {                                                          \
      scale = reinterpret_cast<const device float *>(run_scales)[at / COLUMNS];                    \
    } else if constexpr (FMT == NAX_NVFP4) {                                                       \
      /* The run's two 16-code blocks' scales, adjacent bytes at an even offset. */                \
      const ushort pair = *reinterpret_cast<const device ushort *>(run_scales + at / 16);          \
      scale = fp_e4m3(uchar(pair & 0xff));                                                         \
      scale2 = fp_e4m3(uchar(pair >> 8));                                                          \
      zero = gain;                                                                                 \
    } else {                                                                                       \
      const int factor = at / GROUP;                                                               \
      scale = float(reinterpret_cast<const device bfloat *>(run_scales)[factor]);                  \
      zero = float(zeros[weight_row * (scale_row / sizeof(bfloat)) + factor]);                     \
    }                                                                                              \
  }
#define RN_STORE(stage)                                                                            \
  {                                                                                                \
    threadgroup bfloat4 *to =                                                                      \
        reinterpret_cast<threadgroup bfloat4 *>((stage) + bi * RN_LD + bj);                        \
    if constexpr (FMT == NAX_AFFINE_U8) {                                                          \
      _Pragma("clang loop unroll(full)") for (int w = 0; w < 8; ++w) to[w] =                       \
          bfloat4(float4(as_type<uchar4>(words[w / 4][w % 4])) * scale + zero);                    \
    } else if constexpr (BYTES) {                                                                  \
      /* Four E4M3 codes a word, each times its block's scale. */                                  \
      _Pragma("clang loop unroll(full)") for (int w = 0; w < 8; ++w) to[w] =                       \
          bfloat4(fp_e4m3x4(words[w / 4][w % 4]) * scale);                                         \
    } else {                                                                                       \
      _Pragma("clang loop unroll(full)") for (int w = 0; w < 4; ++w) {                             \
        _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) {                           \
          const uint word = words[0][w] >> (16 * h);                                               \
          if constexpr (FMT == NAX_MXFP4 || FMT == NAX_NVFP4) {                                    \
            /* An E2M1 code's low three bits placed at a half's bits 9..11 read as the code's      \
               value over 2^14, exactly. */                                                        \
            const uint low = ((word & 0x7u) << 9) | ((word & 0x8u) << 12) |                        \
                             ((word & 0x70u) << 21) | ((word & 0x80u) << 24);                      \
            const uint high = (((word >> 8) & 0x7u) << 9) | (((word >> 8) & 0x8u) << 12) |         \
                              (((word >> 8) & 0x70u) << 21) | (((word >> 8) & 0x80u) << 24);       \
            /* An NVFP4 run's first 16 codes (words 0 and 1) lie in its first block. */            \
            const float s = FMT == NAX_NVFP4 && w >= 2 ? scale2 : scale;                           \
            float2 a = float2(as_type<half2>(low) * half(16384.0h)) * s;                           \
            float2 b = float2(as_type<half2>(high) * half(16384.0h)) * s;                          \
            if constexpr (FMT == NAX_NVFP4) {                                                      \
              a *= zero;                                                                           \
              b *= zero;                                                                           \
            }                                                                                      \
            to[2 * w + h] = bfloat4(bfloat(a.x), bfloat(a.y), bfloat(b.x), bfloat(b.y));           \
          } else {                                                                                 \
            const float4 q = float4(word & 0xfu, (word >> 4) & 0xfu, (word >> 8) & 0xfu,           \
                                    (word >> 12) & 0xfu);                                          \
            to[2 * w + h] = bfloat4(q * scale + zero);                                             \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }

  // This simdgroup's 16 rows: a lane's two (`nax_coord`).
  const uint sm = 16 * uint(sg);
  const bool live = nax_plain ? int(row + sm) < rows : perm[row + sm] >= 0;
  const short2 sc = nax_coord(lane);
  uint at0 = row + sm + sc.y, at1 = at0 + 8;
  if (nax_plain) {
    at0 = min(at0, uint(rows) - 1);
    at1 = min(at1, uint(rows) - 1);
  }
  const device bfloat *x0 = input + ulong(at0) * width + sc.x;
  const device bfloat *x1 = input + ulong(at1) * width + sc.x;
  nax_frag<float> acc[4];
  for (short j = 0; j < 4; ++j)
    acc[j] = 0;
  vec<bfloat, 4> a_cur[4][2];
  vec<bfloat, 4> a_next[4][2];
#define RN_ACTIVATIONS(into, k)                                                                    \
  _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {                               \
    into[s][0] = *(const device vec<bfloat, 4> *)(x0 + (k) + s * 16);                              \
    into[s][1] = *(const device vec<bfloat, 4> *)(x1 + (k) + s * 16);                              \
  }

  RN_FETCH(0);
  RN_STORE(staged);
  if (live) {
    RN_ACTIVATIONS(a_cur, 0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0, it = 0; k < width; k += RN_BK, it++) {
    const bool more = k + RN_BK < width;
    if (more) {
      RN_FETCH(k + RN_BK);
    }
    if (live) {
      const int kn = more ? k + RN_BK : k;
      RN_ACTIVATIONS(a_next, kn);
      const threadgroup bfloat *ws = staged + (it & 1) * (RN_BN * RN_LD) + sc.y * RN_LD + sc.x;
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        nax_frag<bfloat> a;
        _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) {
          a[c] = a_cur[s][0][c];
          a[4 + c] = a_cur[s][1][c];
        }
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j += 2) {
          const threadgroup bfloat *p0 = ws + (j * 16) * RN_LD + s * 16;
          const threadgroup bfloat *p1 = p0 + 16 * RN_LD;
          nax_frag<bfloat> b0, b1;
          _Pragma("clang loop unroll(full)") for (short h = 0; h < 2; h++) {
            const vec<bfloat, 4> u0 = *(const threadgroup vec<bfloat, 4> *)(p0 + h * 8 * RN_LD);
            const vec<bfloat, 4> u1 = *(const threadgroup vec<bfloat, 4> *)(p1 + h * 8 * RN_LD);
            _Pragma("clang loop unroll(full)") for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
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
      RN_STORE(staged + ((it + 1) & 1) * (RN_BN * RN_LD));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!live)
    return;
  for (short i = 0; i < 2; ++i) {
    if (nax_plain && int(row + sm + sc.y + 8 * i) >= rows)
      continue;
    device bfloat *to = output + ulong(row + sm + sc.y + 8 * i) * columns + column + sc.x;
    for (short j = 0; j < 4; ++j) {
      vec<bfloat, 4> v;
      for (short c = 0; c < 4; ++c) {
        float value = acc[j][i * 4 + c];
        if constexpr (BIAS)
          value += float(bias[column + sc.x + j * 16 + c]);
        v[c] = bfloat(value);
      }
      *reinterpret_cast<device vec<bfloat, 4> *>(to + j * 16) = v;
    }
  }
}

#undef RN_FETCH
#undef RN_STORE
#undef RN_ACTIVATIONS

#define PIE_ROUTED_NAX_POINT(name, bm, format, biased)                                            \
  template [[host_name(name)]] [[kernel]] void routed_qmm_nax<bm, format, biased>(               \
      const device uchar *, const device uchar *, const device bfloat *, const device bfloat *,  \
      device bfloat *, constant int &, constant int &, const device bfloat *, const device int *, \
      const device int *, PIE_EXPERT_TABLE_TYPES, constant int &, uint3, ushort, ushort, ushort);
