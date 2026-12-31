#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define PIE_CONST static constant constexpr const
PIE_CONST int SIMD_SIZE = 32;

#include "../prim/gemm_traits.h"
#include "../prim/gemm_transforms.h"
#include "../prim/gemm_mma.h"
#include "../prim/gemm_loader.h"
#include "fp_codes.h"

// The prompt matmul of a weight in block codes (`fp_codes.h`'s formats) where the GPU has no
// tensor ops, or the weight no whole 64-wide tiles, y[M, N] = x[M, K] W[N, K]^T: the dense
// `dense_gemm_t` (`gemm.metal`) with the weight's 32x32 tile decoded to bfloat as it is staged,
// eight codes a thread.
template <int FORMAT>
[[kernel]] void block_qmm_sg(
    const device uchar *codes [[buffer(0)]], const device uchar *scales [[buffer(1)]],
    const device float *gains [[buffer(2)]], const device bfloat *x [[buffer(3)]],
    device bfloat *y [[buffer(4)]], constant int &K [[buffer(5)]], constant int &N [[buffer(6)]],
    constant int &M [[buffer(7)]], uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int B = 32, LD = B + 16 / sizeof(bfloat), RUN = 8;
  constexpr bool BYTES = fp_bytes(FORMAT);
  constexpr int COLUMNS = fp_scale_columns(FORMAT);
  threadgroup bfloat As[B * LD];
  threadgroup bfloat Bs[B * LD];
  const int y_row = int(tid.y) * B, y_col = int(tid.x) * B;
  const short rows_left = short(min(M - y_row, B)), cols_left = short(min(N - y_col, B));
  pie::gemm::BlockLoader<bfloat, B, B, LD, 1, 4 * SIMD_SIZE> rows(x + size_t(y_row) * size_t(K), K,
                                                                As, simd_gid, simd_lid);
  pie::gemm::BlockMMA<bfloat, bfloat, B, B, B, 2, 2, false, true, LD, LD> mma(simd_gid, simd_lid);

  // This thread's run of the weight's tile.
  const int thread_at = int(simd_gid) * SIMD_SIZE + int(simd_lid);
  const int bi = thread_at * RUN / B, bj = thread_at * RUN % B;
  const bool held = bi < cols_left;
  const ulong row = ulong(y_col + (held ? bi : 0));
  const device uchar *run = codes + row * (BYTES ? ulong(K) : ulong(K / 2));
  const device uchar *factors = scales + (row / fp_scale_rows(FORMAT)) *
                                             ulong((K + COLUMNS - 1) / COLUMNS) *
                                             fp_scale_bytes(FORMAT);
  const float gain = FORMAT == FP_NVFP4 ? gains[row] : 1.0f;
  threadgroup bfloat4 *to = reinterpret_cast<threadgroup bfloat4 *>(Bs + bi * LD + bj);

  for (int k = 0; k < K; k += B) {
    const short tail = short(min(K - k, B));
    const int at = k + bj;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tail == B && rows_left == B) {
      rows.load_unsafe();
    } else {
      rows.load_safe(short2(tail, rows_left));
    }
    if (held && at < K) {
      const int block = at / COLUMNS;
      const float scale = FORMAT == FP_NVFP4 ? fp_e4m3(factors[block])
                          : fp_scale_bytes(FORMAT) == 1
                              ? fp_e8m0(factors[block])
                              : reinterpret_cast<const device float *>(factors)[block];
      if constexpr (BYTES) {
        const device uint *words = reinterpret_cast<const device uint *>(run + at);
        to[0] = bfloat4(fp_e4m3x4(words[0]) * scale);
        to[1] = bfloat4(fp_e4m3x4(words[1]) * scale);
      } else {
        const uint word = *reinterpret_cast<const device uint *>(run + at / 2);
        for (short h = 0; h < 2; ++h) {
          const uint w = word >> (16 * h);
          to[h] = bfloat4(float4(fp_e2m1(w), fp_e2m1(w >> 4), fp_e2m1(w >> 8), fp_e2m1(w >> 12)) *
                          scale * gain);
        }
      }
    } else {
      to[0] = to[1] = bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma.mma(As, Bs);
    rows.next();
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *into = y + size_t(y_row) * size_t(N) + size_t(y_col);
  if (rows_left == B && cols_left == B) {
    mma.store_result(into, N);
  } else {
    mma.store_result_safe(into, N, short2(cols_left, rows_left));
  }
}

#define PIE_BLOCK_SG_POINT(name, format)                                                           \
  template [[host_name(name)]] [[kernel]] void block_qmm_sg<format>(                               \
      const device uchar *, const device uchar *, const device float *, const device bfloat *,     \
      device bfloat *, constant int &, constant int &, constant int &, uint3, uint, uint);
PIE_BLOCK_SG_POINT("block_qmm_sg_f1", FP_MXFP4)
PIE_BLOCK_SG_POINT("block_qmm_sg_f2", FP_NVFP4)
PIE_BLOCK_SG_POINT("block_qmm_sg_f3", FP_MXFP8)
PIE_BLOCK_SG_POINT("block_qmm_sg_f4", FP_TILE)
PIE_BLOCK_SG_POINT("block_qmm_sg_f7", FP_ROW)
PIE_BLOCK_SG_POINT("block_qmm_sg_f8", FP_B128)
PIE_BLOCK_SG_POINT("block_qmm_sg_f9", FP_B32)
