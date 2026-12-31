// Portions derived from MLX (https://github.com/ml-explore/mlx, MIT License):
//   mlx/backend/metal/kernels/quantized.h
// renamed into Pie's namespaces; crates/kernels-metal/NOTICE lists the changes.
//
// Copyright © 2023 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// `coherent(system)` is behind Metal's internals pragma (as in
// `tp/exchange.metal`): a routed select reading the weight cache's slots
// reads them through it.
#pragma METAL internals : enable
#include <metal_simdgroup>
#include <metal_stdlib>
#include "moe/expert_at.h"
#include "fp_codes.h"
using namespace metal;

// A pointer to `E` the kernel reads, through a system-coherent pointer where
// `C`: the bytes of a weight cache slot the host writes while the buffer that
// reads them may already be committed (a ring fill), which a line an earlier
// read left in a GPU cache must not answer in place of (as `host_take` reads
// the host's bytes).
template <bool C, typename E>
struct SlotRead {
  typedef const device E* type;
};
template <typename E>
struct SlotRead<true, E> {
  typedef coherent(system) const device E* type;
};

#define PIE_CONST static constant constexpr const
PIE_CONST int SIMD_SIZE = 32;

template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}
template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector(const device T* x, thread U* x_thread) {
  static_assert(bits == 2 || bits == 4 || bits == 8,
                "port covers the affine widths this box ships");
  U sum = 0;
  if (bits == 2) {

    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
      x_thread[i + 4] = x[i + 4] / 256.0f;
      x_thread[i + 5] = x[i + 5] / 1024.0f;
      x_thread[i + 6] = x[i + 6] / 4096.0f;
      x_thread[i + 7] = x[i + 7] / 16384.0f;
    }
  } else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename U, int values_per_thread, int bits, bool C = false>
inline U qdot(
    typename SlotRead<C, uint8_t>::type w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  static_assert(bits == 2 || bits == 4 || bits == 8,
                "port covers the affine widths this box ships");
  typedef typename SlotRead<C, uint16_t>::type W16;
  U accum = 0;
  if (bits == 2) {

    W16 ws = (W16)w;
    for (int i = 0; i < (values_per_thread / 8); i++) {
      accum +=
          (x_thread[8 * i] * (ws[i] & 0x0003) +
           x_thread[8 * i + 1] * (ws[i] & 0x000c) +
           x_thread[8 * i + 2] * (ws[i] & 0x0030) +
           x_thread[8 * i + 3] * (ws[i] & 0x00c0) +
           x_thread[8 * i + 4] * (ws[i] & 0x0300) +
           x_thread[8 * i + 5] * (ws[i] & 0x0c00) +
           x_thread[8 * i + 6] * (ws[i] & 0x3000) +
           x_thread[8 * i + 7] * (ws[i] & 0xc000));
    }
  } else if (bits == 4) {
    W16 ws = (W16)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <typename T, int group_size, int bits, int packs_per_thread_ = 2>
METAL_FUNC void qmv_fast_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& ld,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = packs_per_thread_;
  constexpr int num_simdgroups = 2;

  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = ld * bytes_per_pack / pack_factor;
  const int in_vec_size_g = ld / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += int64_t(out_row) * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += int64_t(tid.x) * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {

    if (k + int(simd_lid) * values_per_thread < in_vec_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);
      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;
        U s = sl[0];
        U b = bl[0];
        result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && out_row + row < out_vec_size) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_qmv_fast(
    const device uint32_t* w   [[buffer(0)]],
    const device T* scales     [[buffer(1)]],
    const device T* biases     [[buffer(2)]],
    const device T* x          [[buffer(3)]],
    device T* y                [[buffer(4)]],
    const constant int& in_vec_size  [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& ld     [[buffer(12)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  qmv_fast_impl<T, group_size, bits>(
      w, scales, biases, x, y, in_vec_size, ld, out_vec_size, tid, simd_gid, simd_lid);
}

template <typename T, int group_size, int bits>
METAL_FUNC void qmv_fast_residual_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const device T* residual,
    const constant int& in_vec_size,
    const constant int& ld,
    const constant int& out_vec_size,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = ld * bytes_per_pack / pack_factor;
  const int in_vec_size_g = ld / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += int64_t(out_row) * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += int64_t(out_row) * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += int64_t(tid.x) * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;
  residual += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    if (k + int(simd_lid) * values_per_thread < in_vec_size) {
      U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);
      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device T* sl = scales + row * in_vec_size_g;
        const device T* bl = biases + row * in_vec_size_g;
        U s = sl[0];
        U b = bl[0];
        result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && out_row + row < out_vec_size) {
      T q = static_cast<T>(result[row]);
      y[row] = static_cast<T>(float(q) + float(residual[row]));
    }
  }
}

template <typename T, int group_size, int bits>
[[kernel]] void affine_qmv_fast_residual(
    const device uint32_t* w   [[buffer(0)]],
    const device T* scales     [[buffer(1)]],
    const device T* biases     [[buffer(2)]],
    const device T* x          [[buffer(3)]],
    device T* y                [[buffer(4)]],
    const constant int& in_vec_size  [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& ld     [[buffer(12)]],
    const device T* residual   [[buffer(7)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  qmv_fast_residual_impl<T, group_size, bits>(
      w, scales, biases, x, y, residual, in_vec_size, ld, out_vec_size, tid, simd_gid, simd_lid);
}

#define instantiate_qmv_fast(name, itype, gs, b)                         \
  template [[host_name("affine_qmv_fast_" #name "_gs_" #gs "_b_" #b)]]    \
  [[kernel]] void affine_qmv_fast<itype, gs, b>(                         \
      const device uint32_t*, const device itype*, const device itype*,  \
      const device itype*, device itype*, const constant int&,           \
      const constant int&, const constant int&, uint3, uint, uint);

instantiate_qmv_fast(bfloat16, bfloat, 64, 4)
instantiate_qmv_fast(bfloat16, bfloat, 32, 4)
instantiate_qmv_fast(bfloat16, bfloat, 128, 4)
instantiate_qmv_fast(bfloat16, bfloat, 64, 8)
instantiate_qmv_fast(bfloat16, bfloat, 32, 8)
instantiate_qmv_fast(bfloat16, bfloat, 128, 8)

instantiate_qmv_fast(bfloat16, bfloat, 64, 2)
instantiate_qmv_fast(bfloat16, bfloat, 32, 2)
instantiate_qmv_fast(bfloat16, bfloat, 128, 2)

// The vector kernel with its contraction split across a threadgroup: for a
// decode whose output rows are too few to fill the GPU (a hyper-connection's
// 256-wide projection off an 8192-wide row, Qwen4's), each threadgroup's
// `simds` simdgroups (its `y` extent, 1 to QMV_SPLIT_MAX) walk interleaved
// blocks of the same 4 rows' contraction and sum their partials through
// threadgroup memory, so the launch keeps `simds` times as many simdgroups
// in flight. Each lane reads one 32-bit pack a row a step (`qmv_fast` reads
// two): the block is half as wide, so a short contraction (256 4-bit codes)
// keeps every lane busy and a long one has twice the blocks to split; at
// one simdgroup a threadgroup it measured even with or ahead of two packs.
// A row past the bank's (`out_vec_size` not a multiple of 4) reads the last
// row and is not written.
PIE_CONST int QMV_SPLIT_MAX = 8;
PIE_CONST int QMV_SPLIT_ROWS = 4;

template <typename T, int group_size, int bits>
[[kernel]] void affine_qmv_split(
    const device uint32_t* w   [[buffer(0)]],
    const device T* scales     [[buffer(1)]],
    const device T* biases     [[buffer(2)]],
    const device T* x          [[buffer(3)]],
    device T* y                [[buffer(4)]],
    const constant int& in_vec_size  [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& ld     [[buffer(7)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]],
    uint simds      [[simdgroups_per_threadgroup]]) {
  constexpr int R = QMV_SPLIT_ROWS;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  typedef float U;

  threadgroup float part[QMV_SPLIT_MAX][R];
  thread U x_thread[values_per_thread];
  thread U result[R] = {0};

  const int in_vec_size_w = ld * bytes_per_pack / pack_factor;
  const int in_vec_size_g = ld / group_size;
  const int out_row = int(tid.y) * R;
  const int last = out_vec_size - 1;

  const device uint8_t* wr[R];
  const device T* sr[R];
  const device T* br[R];
  for (int r = 0; r < R; r++) {
    const int64_t at = int64_t(min(out_row + r, last));
    wr[r] = (const device uint8_t*)w + at * in_vec_size_w;
    sr[r] = scales + at * in_vec_size_g;
    br[r] = biases + at * in_vec_size_g;
  }
  x += int64_t(tid.x) * in_vec_size;

  const int stride = int(simds) * block_size;
  for (int k = int(simd_gid) * block_size + int(simd_lid) * values_per_thread;
       k < in_vec_size; k += stride) {
    U sum = load_vector<T, U, values_per_thread, bits>(x + k, x_thread);
    const int wo = k * bytes_per_pack / pack_factor;
    const int g = k / group_size;
    for (int r = 0; r < R; r++) {
      U s = sr[r][g];
      U b = br[r][g];
      result[r] += qdot<U, values_per_thread, bits>(wr[r] + wo, x_thread, s, b, sum);
    }
  }

  for (int r = 0; r < R; r++) {
    result[r] = simd_sum(result[r]);
  }
  if (simds == 1) {
    if (simd_lid == 0) {
      for (int r = 0; r < R && out_row + r < out_vec_size; r++) {
        y[int64_t(tid.x) * out_vec_size + out_row + r] = static_cast<T>(result[r]);
      }
    }
    return;
  }
  if (simd_lid == 0) {
    for (int r = 0; r < R; r++) {
      part[simd_gid][r] = result[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0 && simd_lid < uint(R) && out_row + int(simd_lid) < out_vec_size) {
    U total = 0;
    for (uint s = 0; s < simds; s++) {
      total += part[s][simd_lid];
    }
    y[int64_t(tid.x) * out_vec_size + out_row + simd_lid] = static_cast<T>(total);
  }
}

#define instantiate_qmv_split(name, itype, gs, b)                             \
  template [[host_name("affine_qmv_split_" #name "_gs_" #gs "_b_" #b)]]       \
  [[kernel]] void affine_qmv_split<itype, gs, b>(                             \
      const device uint32_t*, const device itype*, const device itype*,       \
      const device itype*, device itype*, const constant int&,                \
      const constant int&, const constant int&, uint3, uint, uint, uint);

instantiate_qmv_split(bfloat16, bfloat, 32, 2)
instantiate_qmv_split(bfloat16, bfloat, 64, 2)
instantiate_qmv_split(bfloat16, bfloat, 128, 2)
instantiate_qmv_split(bfloat16, bfloat, 32, 4)
instantiate_qmv_split(bfloat16, bfloat, 64, 4)
instantiate_qmv_split(bfloat16, bfloat, 128, 4)
instantiate_qmv_split(bfloat16, bfloat, 32, 8)
instantiate_qmv_split(bfloat16, bfloat, 64, 8)
instantiate_qmv_split(bfloat16, bfloat, 128, 8)

#define instantiate_qmv_fast_residual(name, itype, gs, b)                       \
  template [[host_name("affine_qmv_fast_residual_" #name "_gs_" #gs "_b_" #b)]] \
  [[kernel]] void affine_qmv_fast_residual<itype, gs, b>(                       \
      const device uint32_t*, const device itype*, const device itype*,         \
      const device itype*, device itype*, const constant int&,                  \
      const constant int&, const constant int&, const device itype*, uint3, uint, uint);

instantiate_qmv_fast_residual(bfloat16, bfloat, 64, 4)
instantiate_qmv_fast_residual(bfloat16, bfloat, 32, 4)
instantiate_qmv_fast_residual(bfloat16, bfloat, 128, 4)
instantiate_qmv_fast_residual(bfloat16, bfloat, 64, 8)
instantiate_qmv_fast_residual(bfloat16, bfloat, 32, 8)
instantiate_qmv_fast_residual(bfloat16, bfloat, 128, 8)
instantiate_qmv_fast_residual(bfloat16, bfloat, 64, 2)
instantiate_qmv_fast_residual(bfloat16, bfloat, 32, 2)
instantiate_qmv_fast_residual(bfloat16, bfloat, 128, 2)

constant float kMxfp4Lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

inline float mxfp4_lo(uint8_t byte) { return kMxfp4Lut[byte & 0xf]; }
inline float mxfp4_hi(uint8_t byte) { return kMxfp4Lut[byte >> 4]; }

inline float mxfp4_block_scale(uint8_t code) {
  return code == 0xff ? NAN : metal::ldexp(1.0f, int(code) - 127);
}
template <typename T, int BITS, int GROUP = 64>
struct AffineQ {
  typedef T scale_t;
  PIE_CONST int bits = BITS;

  PIE_CONST int group_size = GROUP;
  PIE_CONST bool zero_point = true;
  PIE_CONST bool row_gain = false;
  static METAL_FUNC float scale_of(scale_t s) { return float(s); }
  template <typename U, int VPT>
  static METAL_FUNC U prepare(const device T* x, thread U* x_thread) {
    return load_vector<T, U, VPT, BITS>(x, x_thread);
  }
  template <typename U, int VPT, bool C = false>
  static METAL_FUNC U dot(typename SlotRead<C, uint8_t>::type w, const thread U* x_thread,
                          U scale, U bias, U sum) {
    return qdot<U, VPT, BITS, C>(w, x_thread, scale, bias, sum);
  }
};

template <typename T> using AffineU4 = AffineQ<T, 4>;
template <typename T> using AffineU4_gs32 = AffineQ<T, 4, 32>;
template <typename T> using AffineU8 = AffineQ<T, 8>;

template <typename T> using AffineU2 = AffineQ<T, 2, 64>;
template <typename T> using AffineU2_gs32 = AffineQ<T, 2, 32>;
template <typename T> using AffineU2_gs128 = AffineQ<T, 2, 128>;

template <typename T>
struct Mxfp4 {
  typedef uint8_t scale_t;
  PIE_CONST int bits = 4;
  PIE_CONST int group_size = 32;
  PIE_CONST bool zero_point = false;
  PIE_CONST bool row_gain = false;
  static METAL_FUNC float scale_of(scale_t s) { return mxfp4_block_scale(s); }
  template <typename U, int VPT>
  static METAL_FUNC U prepare(const device T* x, thread U* x_thread) {
    for (int i = 0; i < VPT; i++) {
      x_thread[i] = U(x[i]);
    }
    return U(0);
  }
  template <typename U, int VPT, bool C = false>
  static METAL_FUNC U dot(typename SlotRead<C, uint8_t>::type w, const thread U* x_thread,
                          U scale, U, U) {
    U accum = 0;
    for (int i = 0; i < VPT / 2; i++) {
      const uint8_t byte = w[i];
      accum += x_thread[2 * i] * mxfp4_lo(byte) + x_thread[2 * i + 1] * mxfp4_hi(byte);
    }
    return scale * accum;
  }
};

// NVFP4: e2m1 codes two a byte (the lower first) under an e4m3 scale a 16,
// each row's sum under its f32 tensor scale (`row_gain`: the plane in the
// zero points' place, one f32 a row).
template <typename T>
struct Nvfp4 {
  typedef uint8_t scale_t;
  PIE_CONST int bits = 4;
  PIE_CONST int group_size = 16;
  PIE_CONST bool zero_point = false;
  PIE_CONST bool row_gain = true;
  static METAL_FUNC float scale_of(scale_t s) { return fp_e4m3(s); }
  template <typename U, int VPT>
  static METAL_FUNC U prepare(const device T* x, thread U* x_thread) {
    for (int i = 0; i < VPT; i++) {
      x_thread[i] = U(x[i]);
    }
    return U(0);
  }
  template <typename U, int VPT, bool C = false>
  static METAL_FUNC U dot(typename SlotRead<C, uint8_t>::type w, const thread U* x_thread,
                          U scale, U, U) {
    U accum = 0;
    for (int i = 0; i < VPT / 2; i++) {
      const uint8_t byte = w[i];
      accum += x_thread[2 * i] * fp_e2m1(byte) + x_thread[2 * i + 1] * fp_e2m1(byte >> 4);
    }
    return scale * accum;
  }
};

// OCP MXFP8: e4m3 codes a byte each under an e8m0 exponent a 32.
template <typename T>
struct Mxfp8 {
  typedef uint8_t scale_t;
  PIE_CONST int bits = 8;
  PIE_CONST int group_size = 32;
  PIE_CONST bool zero_point = false;
  PIE_CONST bool row_gain = false;
  static METAL_FUNC float scale_of(scale_t s) { return fp_e8m0(s); }
  template <typename U, int VPT>
  static METAL_FUNC U prepare(const device T* x, thread U* x_thread) {
    for (int i = 0; i < VPT; i++) {
      x_thread[i] = U(x[i]);
    }
    return U(0);
  }
  template <typename U, int VPT, bool C = false>
  static METAL_FUNC U dot(typename SlotRead<C, uint8_t>::type w, const thread U* x_thread,
                          U scale, U, U) {
    U accum = 0;
    for (int i = 0; i < VPT; i++) {
      accum += x_thread[i] * fp_e4m3(w[i]);
    }
    return scale * accum;
  }
};

inline float fp8_scale(float factor) { return factor; }
inline float fp8_scale(uint8_t exponent) { return fp_e8m0(exponent); }

// Block FP8: e4m3 codes a byte each under one factor (an f32, or an e8m0
// exponent) a block of ROWS rows by COLUMNS codes, an expert's rows blocked
// from its first.
template <typename T, typename S, int ROWS, int COLUMNS>
struct Fp8Block {
  typedef S scale_t;
  PIE_CONST int bits = 8;
  PIE_CONST int group_size = COLUMNS;
  PIE_CONST bool zero_point = false;
  PIE_CONST bool row_gain = false;
  static METAL_FUNC float scale_of(scale_t s) { return fp8_scale(s); }
  template <typename U, int VPT>
  static METAL_FUNC U prepare(const device T* x, thread U* x_thread) {
    return Mxfp8<T>::template prepare<U, VPT>(x, x_thread);
  }
  template <typename U, int VPT, bool C = false>
  static METAL_FUNC U dot(typename SlotRead<C, uint8_t>::type w, const thread U* x_thread,
                          U scale, U a, U b) {
    return Mxfp8<T>::template dot<U, VPT, C>(w, x_thread, scale, a, b);
  }
};
template <typename T> using TileFp8 = Fp8Block<T, float, 128, 128>;
template <typename T> using RowFp8 = Fp8Block<T, float, 1, 128>;
template <typename T> using Fp8b128 = Fp8Block<T, uint8_t, 128, 128>;
template <typename T> using Fp8b32 = Fp8Block<T, uint8_t, 32, 32>;

// The rows of a weight one row of its scales covers.
template <typename Codec> struct ScaleRows { PIE_CONST int value = 1; };
template <typename T, typename S, int ROWS, int COLUMNS>
struct ScaleRows<Fp8Block<T, S, ROWS, COLUMNS>> { PIE_CONST int value = ROWS; };

// Whether a routed select keeps the weight cache's use record (counts each
// route against its expert, `hits`): stated true only for a select that
// reads its bank through the cache's slots. A bank read in place keeps no
// record, and its select carries neither the arguments nor the branch.
constant bool qmv_fc_counts [[function_constant(12)]];
constant bool qmv_counts = is_function_constant_defined(qmv_fc_counts) && qmv_fc_counts;

// `expert_plane` over a table and its planes read through `SlotRead<C>`.
template <bool C>
inline typename SlotRead<C, char>::type slot_plane(
    typename SlotRead<C, char>::type bank, const device ExpertPlaneAt* table, int pieces,
    int piece_rows, ulong expert_bytes, ulong row_bytes, uint e, uint row) {
  if (pieces <= 0) {
    return bank + ulong(e) * expert_bytes;
  }
  typedef typename SlotRead<C, ExpertPlaneAt>::type Table;
  const uint piece = row / uint(piece_rows);
  return (typename SlotRead<C, char>::type)(((Table)table)[e * uint(pieces) + piece].at) -
      ulong(piece) * ulong(piece_rows) * row_bytes;
}

template <typename T, typename Codec, bool BIASED, bool ROUTED, int PPT, bool C = false>
METAL_FUNC void qmv_codec_impl(
    const device uint32_t* w,
    const device typename Codec::scale_t* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const device T* bias,
    const device int* expert_ids,
    int in_vec_size,
    int out_vec_size,
    int x_slot_stride,
    int x_row_stride,
    int slots_per_row,
    const device ExpertPlaneAt* codes_at,
    const device ExpertPlaneAt* scales_at,
    const device ExpertPlaneAt* biases_at,
    const device ExpertPlaneAt* bias_at,
    int pieces,
    int piece_rows,
    device atomic_uint* hits,
    uint hits_n,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int bits = Codec::bits;
  constexpr int group_size = Codec::group_size;
  constexpr int packs_per_thread = PPT;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;

  typedef typename SlotRead<C, uint8_t>::type WP;
  typedef typename SlotRead<C, typename Codec::scale_t>::type SP;
  typedef typename SlotRead<C, T>::type TP;
  typedef typename SlotRead<C, char>::type CP;
  WP ws = (WP)w;
  SP scs = (SP)scales;
  TP bis = (TP)biases;
  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  // (a block FP8 row's last tile covers what is left of it)
  const int in_vec_size_g = (in_vec_size + group_size - 1) / group_size;
  // A simdgroup's rows lie in one tile of scales.
  constexpr int scale_rows = ScaleRows<Codec>::value;
  const int scale_step = scale_rows > 1 ? 0 : in_vec_size_g;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int row = int(tid.x);
  const int slot = ROUTED ? int(tid.z) : 0;
  const int sel = row * slots_per_row + slot;
  if (ROUTED) {

    // A dropped route (no expert, or one another rank holds) lands a zero
    // row: a sum over the routes reads it as no term.
    if (expert_ids[sel] < 0) {
      device T* y_row = y + sel * out_vec_size + out_row;
      if (simd_lid == 0) {
        for (int r = 0; r < results_per_simdgroup && out_row + r < out_vec_size; r++) {
          y_row[r] = T(0);
        }
      }
      return;
    }
    // The weight cache's use record (`moe_count_routes`'s count, where
    // `hits_n` names its experts): each route once, by its first tile's
    // first thread.
    if (qmv_counts && hits_n != 0 && tid.y == 0 && simd_gid == 0 && simd_lid == 0 &&
        uint(expert_ids[sel]) < hits_n) {
      atomic_fetch_add_explicit(&hits[expert_ids[sel]], 1u, memory_order_relaxed);
    }
    // Each expert's planes where the bank lays them, or where the weight
    // cache's tables put the piece of this simdgroup's rows (a piece holds
    // whole threadgroups' rows: `piece_rows` is a multiple of 8).
    const uint e = uint(expert_ids[sel]);
    const ulong rows = ulong(out_vec_size);
    const ulong scale_row = ulong(in_vec_size_g) * sizeof(typename Codec::scale_t);
    ws = (WP)slot_plane<C>(
        (CP)ws, codes_at, pieces, piece_rows,
        rows * ulong(in_vec_size_w), ulong(in_vec_size_w), e, uint(out_row));
    if (scale_rows > 1) {
      // A bank read in place: tiled scales have no piece table.
      scs += ulong(e) * ((rows + scale_rows - 1) / scale_rows) * ulong(in_vec_size_g);
    } else {
      scs = (SP)slot_plane<C>(
          (CP)scs, scales_at, pieces, piece_rows, rows * scale_row,
          scale_row, e, uint(out_row));
    }
    if (Codec::zero_point) {
      const ulong bias_row = ulong(in_vec_size_g) * sizeof(T);
      bis = (TP)slot_plane<C>(
          (CP)bis, biases_at, pieces, piece_rows, rows * bias_row,
          bias_row, e, uint(out_row));
    }
    if (Codec::row_gain) {
      bis = (TP)slot_plane<C>(
          (CP)bis, biases_at, pieces, piece_rows, rows * sizeof(float),
          sizeof(float), e, uint(out_row));
    }
  }

  WP ws_row = ws + int64_t(out_row) * in_vec_size_w;
  SP sc_row = scs + int64_t(out_row / scale_rows) * in_vec_size_g;
  TP bi_row = Codec::zero_point ? bis + int64_t(out_row) * in_vec_size_g : bis;

  const device T* x_row = x + int64_t(row) * x_row_stride + int64_t(slot) * x_slot_stride;

  for (int k = 0; k < in_vec_size; k += block_size) {
    const int base = k + int(simd_lid) * values_per_thread;

    if (base + values_per_thread <= in_vec_size) {
      WP wl = ws_row + size_t(base) * size_t(bytes_per_pack) / size_t(pack_factor);
      U sum = Codec::template prepare<U, values_per_thread>(x_row + base, x_thread);
      const int g = base / group_size;
      for (int row = 0; row < results_per_simdgroup; row++) {
        if (!ROUTED && out_row + row >= out_vec_size) break;
        WP wr = wl + row * in_vec_size_w;
        U s = Codec::scale_of(sc_row[row * scale_step + g]);
        U b = Codec::zero_point ? U(bi_row[row * in_vec_size_g + g]) : U(0);
        result[row] += Codec::template dot<U, values_per_thread, C>(wr, x_thread, s, b, sum);
      }
    }
  }

  device T* y_row = y + (ROUTED ? sel : row) * out_vec_size + out_row;
  TP bias_row = (TP)bias;
  if (BIASED && ROUTED) {
    bias_row = (TP)slot_plane<C>(
        (CP)bias, bias_at, pieces, piece_rows,
        ulong(out_vec_size) * sizeof(T), sizeof(T), uint(expert_ids[sel]), uint(out_row));
  }
  typedef typename SlotRead<C, float>::type GP;
  for (int row = 0; row < results_per_simdgroup; row++) {
    U v = simd_sum(result[row]);
    if (simd_lid == 0 && out_row + row < out_vec_size) {
      if (Codec::row_gain) v *= U(((GP)bis)[out_row + row]);
      if (BIASED) v += U(bias_row[out_row + row]);
      y_row[row] = static_cast<T>(v);
    }
  }
}

#define qmv_codec_kernel(name, BIASED, ROUTED, PPT, C)                             \
  template <typename T, template <typename> class Codec>                       \
  [[kernel]] void name(                                                        \
      const device uint32_t* w   [[buffer(0)]],                                \
      const device typename Codec<T>::scale_t* scales [[buffer(1)]],           \
      const device T* biases     [[buffer(2)]],                                \
      const device T* x          [[buffer(3)]],                                \
      device T* y                [[buffer(4)]],                                \
      const constant int& in_vec_size  [[buffer(5)]],                          \
      const constant int& out_vec_size [[buffer(6)]],                          \
      const device T* bias       [[buffer(7)]],                                \
      const device int* expert_ids [[buffer(8)]],                              \
      const constant int& x_slot_stride [[buffer(9)]],                         \
      const constant int& x_row_stride  [[buffer(10)]],                        \
      const constant int& slots_per_row [[buffer(11)]],                        \
      const device ExpertPlaneAt* codes_at  [[buffer(12)]],                    \
      const device ExpertPlaneAt* scales_at [[buffer(13)]],                    \
      const device ExpertPlaneAt* biases_at [[buffer(14)]],                    \
      const device ExpertPlaneAt* bias_at   [[buffer(15)]],                    \
      const constant int& pieces     [[buffer(16)]],                           \
      const constant int& piece_rows [[buffer(17)]],                           \
      device atomic_uint* hits                                                 \
          [[buffer(18), function_constant(qmv_counts)]],                       \
      const constant uint& hits_n                                              \
          [[buffer(19), function_constant(qmv_counts)]],                       \
      uint3 tid       [[threadgroup_position_in_grid]],                        \
      uint simd_gid   [[simdgroup_index_in_threadgroup]],                      \
      uint simd_lid   [[thread_index_in_simdgroup]]) {                         \
    qmv_codec_impl<T, Codec<T>, BIASED, ROUTED, PPT, C>(                           \
        w, scales, biases, x, y, bias, expert_ids, in_vec_size, out_vec_size,  \
        x_slot_stride, x_row_stride, slots_per_row, codes_at, scales_at,       \
        biases_at, bias_at, ROUTED ? pieces : 0, ROUTED ? piece_rows : 0,      \
        hits, (ROUTED && qmv_counts) ? hits_n : 0u, tid, simd_gid, simd_lid); \
  }

qmv_codec_kernel(qmv_tail, false, false, 2, false)
qmv_codec_kernel(qmv_tail_bias, true, false, 2, false)

qmv_codec_kernel(qmv_routed_bias, true, true, 1, false)
qmv_codec_kernel(qmv_routed, false, true, 1, false)

qmv_codec_kernel(qmv_routed_bias_p2, true, true, 2, false)
qmv_codec_kernel(qmv_routed_p2, false, true, 2, false)

// The routed selects over the weight cache's slots: each plane and table
// entry read through a system-coherent pointer (`SlotRead`).
qmv_codec_kernel(qmv_routed_bias_slots, true, true, 1, true)
qmv_codec_kernel(qmv_routed_slots, false, true, 1, true)

qmv_codec_kernel(qmv_routed_bias_p2_slots, true, true, 2, true)
qmv_codec_kernel(qmv_routed_p2_slots, false, true, 2, true)

#define instantiate_qmv_codec(host, fn, codec, name, itype, gs, b)           \
  template [[host_name(#host "_" #name "_gs_" #gs "_b_" #b)]]                 \
  [[kernel]] void fn<itype, codec>(                                           \
      const device uint32_t*, const device codec<itype>::scale_t*,            \
      const device itype*,                                                    \
      const device itype*, device itype*, const constant int&,                \
      const constant int&, const device itype*, const device int*,            \
      const constant int&, const constant int&, const constant int&,          \
      const device ExpertPlaneAt*, const device ExpertPlaneAt*,               \
      const device ExpertPlaneAt*, const device ExpertPlaneAt*,               \
      const constant int&, const constant int&, device atomic_uint*,          \
      const constant uint&, uint3, uint, uint);

instantiate_qmv_codec(affine_qmv_tail, qmv_tail, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_tail_bias, qmv_tail_bias, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias_p2, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed_p2, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias_p2, AffineU4_gs32, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed_p2, AffineU4_gs32, bfloat16, bfloat, 32, 4)

instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias, AffineU2, bfloat16, bfloat, 64, 2)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed, AffineU2, bfloat16, bfloat, 64, 2)
instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias, AffineU2_gs32, bfloat16, bfloat, 32, 2)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed, AffineU2_gs32, bfloat16, bfloat, 32, 2)
instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias, AffineU2_gs128, bfloat16, bfloat, 128, 2)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed, AffineU2_gs128, bfloat16, bfloat, 128, 2)

instantiate_qmv_codec(mxfp4_qmv_routed_bias, qmv_routed_bias, Mxfp4, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(mxfp4_qmv_routed, qmv_routed, Mxfp4, bfloat16, bfloat, 32, 4)

instantiate_qmv_codec(nvfp4_qmv_routed, qmv_routed, Nvfp4, bfloat16, bfloat, 16, 4)
instantiate_qmv_codec(mxfp8_qmv_routed, qmv_routed_p2, Mxfp8, bfloat16, bfloat, 32, 8)
instantiate_qmv_codec(tile_fp8_qmv_routed, qmv_routed_p2, TileFp8, bfloat16, bfloat, 128, 8)

// A projection's rows as they lie, a few of them (`linear.matmul`).
instantiate_qmv_codec(mxfp4_qmv, qmv_tail, Mxfp4, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(nvfp4_qmv, qmv_tail, Nvfp4, bfloat16, bfloat, 16, 4)
instantiate_qmv_codec(mxfp8_qmv, qmv_tail, Mxfp8, bfloat16, bfloat, 32, 8)
instantiate_qmv_codec(tile_fp8_qmv, qmv_tail, TileFp8, bfloat16, bfloat, 128, 8)
instantiate_qmv_codec(row_fp8_qmv, qmv_tail, RowFp8, bfloat16, bfloat, 128, 8)
instantiate_qmv_codec(fp8b128_qmv, qmv_tail, Fp8b128, bfloat16, bfloat, 128, 8)
instantiate_qmv_codec(fp8b32_qmv, qmv_tail, Fp8b32, bfloat16, bfloat, 32, 8)

instantiate_qmv_codec(affine_qmv_tail_bias, qmv_tail_bias, AffineU8, bfloat16, bfloat, 64, 8)

instantiate_qmv_codec(affine_qmv_tail, qmv_tail, AffineU8, bfloat16, bfloat, 64, 8)
instantiate_qmv_codec(affine_qmv_routed_bias, qmv_routed_bias_p2, AffineU8, bfloat16, bfloat, 64, 8)
instantiate_qmv_codec(affine_qmv_routed, qmv_routed_p2, AffineU8, bfloat16, bfloat, 64, 8)

instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_p2_slots, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_p2_slots, AffineU4, bfloat16, bfloat, 64, 4)
instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_p2_slots, AffineU4_gs32, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_p2_slots, AffineU4_gs32, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_slots, AffineU2, bfloat16, bfloat, 64, 2)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_slots, AffineU2, bfloat16, bfloat, 64, 2)
instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_slots, AffineU2_gs32, bfloat16, bfloat, 32, 2)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_slots, AffineU2_gs32, bfloat16, bfloat, 32, 2)
instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_slots, AffineU2_gs128, bfloat16, bfloat, 128, 2)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_slots, AffineU2_gs128, bfloat16, bfloat, 128, 2)
instantiate_qmv_codec(mxfp4_qmv_routed_bias_slots, qmv_routed_bias_slots, Mxfp4, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(mxfp4_qmv_routed_slots, qmv_routed_slots, Mxfp4, bfloat16, bfloat, 32, 4)
instantiate_qmv_codec(affine_qmv_routed_bias_slots, qmv_routed_bias_p2_slots, AffineU8, bfloat16, bfloat, 64, 8)
instantiate_qmv_codec(affine_qmv_routed_slots, qmv_routed_p2_slots, AffineU8, bfloat16, bfloat, 64, 8)
