#ifndef PIE_NAX_FRAG_H
#define PIE_NAX_FRAG_H
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// One simdgroup's 16x16 operand held in registers for the Metal 4 tensor ops
// (Apple10's neural accelerators), as one simdgroup's matmul2d lays it: a lane
// holds rows `y` and `y + 8` and, of each, the four columns from `x`
// (`nax_coord`). Element `i * 4 + j` is row `y + 8 * i`, column `x + j`. Two
// fragments side by side are the 16x32 right operand and destination of one
// 16x32x16 multiply, so a simdgroup's matmul never leaves its registers.
template <typename T> using nax_frag = vec<T, 8>;

inline short2 nax_coord(ushort lane) {
  const short quad = lane >> 2;
  const short row = (quad & 4) | ((lane >> 1) & 3);
  const short column = ((quad & 2) | (lane & 1)) * 4;
  return short2{column, row};
}

// c0|c1 (16x32) += a (16x16) x b0|b1: b0|b1 is 16x32 as stored, or with
// `TRANSPOSE_B` the 32x16 transpose (b0 its first 16 rows), so a row-major K
// tile multiplies as K^T.
template <bool TRANSPOSE_B, typename A, typename B>
__attribute__((always_inline)) inline void nax_mma(thread nax_frag<float> &c0,
                                                   thread nax_frag<float> &c1,
                                                   const thread nax_frag<A> &a,
                                                   const thread nax_frag<B> &b0,
                                                   const thread nax_frag<B> &b1) {
  constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TRANSPOSE_B, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<descriptor, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<A, B, float>();
  auto cb = op.template get_right_input_cooperative_tensor<A, B, float>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  // One loop an operand, each unrolled in full: interleaving them in one loop
  // costs the multiply two thirds of its rate in an attention step (M5 Max).
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) ca[i] = a[i];
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) {
    cb[i] = b0[i];
    cb[8 + i] = b1[i];
  }
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) {
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}
#endif
