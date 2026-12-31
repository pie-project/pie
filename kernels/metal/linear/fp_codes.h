#pragma once

#include <metal_stdlib>

// The minifloat codes and scales of the block formats a routed bank stores
// (OCP MX v1.0 and NVFP4), decoded to f32 exactly as `checkpoint::codec`
// decodes them on the host.
//
// e2m1: one sign, two exponent bits (bias 1), one mantissa bit; no
// infinity, no NaN. Largest magnitude 6.
// e4m3: one sign, four exponent bits (bias 7), three mantissa bits; the
// all-ones exponent and mantissa (S.1111.111) is NaN, there is no infinity.
// Largest magnitude 448, subnormals `m * 2^-9`.
// e8m0: an unsigned power of two, `2^(e - 127)`; 0xFF is NaN.

constant float kFpE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

inline float fp_e2m1(uint code) { return kFpE2m1[code & 0xfu]; }

// An e4m3 code's magnitude bits placed at a half's bits 7..13 read as the
// code's value over 2^8, subnormals too; the sign is the half's own.
inline float fp_e4m3(uint code) {
  if ((code & 0x7fu) == 0x7fu) {
    return NAN;
  }
  const ushort bits = ushort(((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
  return float(as_type<half>(bits)) * 256.0f;
}

// Four e4m3 codes, a word's bytes lower first.
inline float4 fp_e4m3x4(uint word) {
  return float4(fp_e4m3(word & 0xffu), fp_e4m3((word >> 8) & 0xffu),
                fp_e4m3((word >> 16) & 0xffu), fp_e4m3(word >> 24));
}

// The block formats a kernel takes as a number (1 to 4 as the routed tiles
// count them): e2m1 codes under e8m0 exponents (MXFP4) or e4m3 scales
// (NVFP4), and e4m3 codes under e8m0 exponents (MXFP8 a row's 32, or a 128-
// or 32-square block) or f32 factors (a 128-square block, or a row's 128).
constant constexpr int FP_MXFP4 = 1, FP_NVFP4 = 2, FP_MXFP8 = 3, FP_TILE = 4, FP_ROW = 7,
                       FP_B128 = 8, FP_B32 = 9;

// The columns and the rows one scale covers, and its bytes.
constexpr int fp_scale_columns(int format) {
  return format == FP_NVFP4 ? 16
         : format == FP_MXFP4 || format == FP_MXFP8 || format == FP_B32 ? 32
                                                                       : 128;
}
constexpr int fp_scale_rows(int format) {
  return format == FP_TILE || format == FP_B128 ? 128 : format == FP_B32 ? 32 : 1;
}
constexpr int fp_scale_bytes(int format) { return format == FP_TILE || format == FP_ROW ? 4 : 1; }
constexpr bool fp_bytes(int format) { return format == FP_MXFP8 || format == FP_TILE || format >= FP_ROW; }

inline float fp_e8m0(uint code) {
  return code == 0xffu ? NAN : as_type<float>(code == 0u ? 0x00400000u : code << 23);
}
