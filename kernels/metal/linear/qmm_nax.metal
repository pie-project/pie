#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "../prim/nax_frag.h"

// The prompt matmul of an affine 4- or 8-bit bank on Apple10's tensor ops,
// y[M, N] = x[M, K] W[N, K]^T, laid out as MLX's staged NAX qmm lays it
// (mlx/backend/metal/kernels/quantized_nax.h, MIT): a threadgroup of four
// simdgroups lands a 64x64 tile, each simdgroup 16 rows of it. Each 64-wide
// contraction step the threadgroup decodes the tile's 64 columns of the
// step's group, or its two groups of 32 codes (each code times scale plus
// bias, rounded once to bfloat), into one of two threadgroup buffers while the
// simdgroups multiply the other, the activations going device to registers a
// step ahead; one barrier a step.
// The decode and the activation loads stay macros: written as lambdas over the
// same state, the step ran at three quarters of this rate (M5 Max, 47 against
// 64 TFLOPS on Llama-3.1-8B's gate-up at 2048 rows).
constexpr constant int QN_BM = 64, QN_BN = 64, QN_BK = 64, QN_LD = QN_BK + 8;

template <int BITS, int GROUP, bool ALIGNED>
[[kernel, max_total_threads_per_threadgroup(128)]] void
affine_qmm_nax(const device uchar *codes [[buffer(0)]], const device bfloat *scales [[buffer(1)]],
               const device bfloat *biases [[buffer(2)]], const device bfloat *x [[buffer(3)]],
               device bfloat *y [[buffer(4)]], constant int &K [[buffer(5)]],
               constant int &N [[buffer(6)]], constant int &M [[buffer(7)]],
               constant int &stride [[buffer(8)]], uint2 tile [[threadgroup_position_in_grid]],
               ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
               ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat staged[2 * QN_BN * QN_LD];
  const int y_row = int(tile.y) * QN_BM, y_col = int(tile.x) * QN_BN;
  static_assert(GROUP == 64 || GROUP == 32, "a thread's 32 codes lie in one group");
  const int groups = stride / GROUP;
  // The decode: thread `tid` takes column `tid / 2`'s half `tid % 2` of the
  // step's 64 codes (32 values, `BITS` words).
  const short bi = tid >> 1, bj = (tid & 1) * 32;
  const device uchar *src = codes + (ulong(y_col + bi) * stride + bj) * BITS / 8;
  const device bfloat *dscales = scales + ulong(y_col + bi) * groups;
  const device bfloat *dbiases = biases + ulong(y_col + bi) * groups;
  uint raw[BITS];
  bfloat scale, bias;

  // This simdgroup's 16 rows: a lane's two, clamped into the matrix.
  const int tile_rows = min(QN_BM, M - y_row);
  const int sm = 16 * int(sg);
  const int rows = min(16, tile_rows - sm);
  const short2 sc = nax_coord(lane);
  const int r0 = min(sm + int(sc.y), tile_rows - 1);
  const int r1 = min(sm + int(sc.y) + 8, tile_rows - 1);
  const device bfloat *x0 = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
  const device bfloat *x1 = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;

  nax_frag<float> acc[4];
  for (short j = 0; j < 4; ++j)
    acc[j] = 0;
  vec<bfloat, 4> a_cur[4][2];
  vec<bfloat, 4> a_next[4][2];

#define QN_FETCH(k)                                                                                \
  {                                                                                                \
    auto p = (const device uint32_t *)(src + (k) * BITS / 8);                                      \
    _Pragma("clang loop unroll(full)") for (short i = 0; i < BITS; i++) raw[i] = p[i];             \
    const int g = ((k) + bj) / GROUP;                                                              \
    scale = dscales[g];                                                                            \
    bias = dbiases[g];                                                                             \
  }
#define QN_STORE(dst0)                                                                             \
  {                                                                                                \
    threadgroup bfloat *dst = (dst0) + bi * QN_LD + bj;                                            \
    const float s = float(scale), b = float(bias);                                                 \
    _Pragma("clang loop unroll(full)") for (short w = 0; w < 4; ++w) {                             \
      vec<bfloat, 8> v;                                                                            \
      _Pragma("clang loop unroll(full)") for (short n = 0; n < 8; ++n) v[n] =                      \
          bfloat(fma(float((raw[(8 * w + n) * BITS / 32] >> (n * BITS % 32)) & ((1u << BITS) - 1)), \
                     s, b));                                                                       \
      *(threadgroup vec<bfloat, 8> *)(dst + 8 * w) = v;                                            \
    }                                                                                              \
  }

  QN_FETCH(0);
  QN_STORE(staged);
  if (rows > 0) {
    _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
      a_cur[s][0] = *(const device vec<bfloat, 4> *)(x0 + s * 16);
      a_cur[s][1] = *(const device vec<bfloat, 4> *)(x1 + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int k_end = K;
  for (int k = 0, it = 0; k < k_end; k += QN_BK, it++) {
    const bool more = k + QN_BK < k_end;
    if (more) {
      QN_FETCH(k + QN_BK);
    }
    if (rows > 0) {
      const int kn = more ? k + QN_BK : k;
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        a_next[s][0] = *(const device vec<bfloat, 4> *)(x0 + kn + s * 16);
        a_next[s][1] = *(const device vec<bfloat, 4> *)(x1 + kn + s * 16);
      }
      const threadgroup bfloat *ws = staged + (it & 1) * (QN_BN * QN_LD) + sc.y * QN_LD + sc.x;
      _Pragma("clang loop unroll(full)") for (short s = 0; s < 4; s++) {
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; j += 2) {
          const threadgroup bfloat *p0 = ws + (j * 16) * QN_LD + s * 16;
          const threadgroup bfloat *p1 = p0 + 16 * QN_LD;
          nax_frag<bfloat> b0, b1;
          _Pragma("clang loop unroll(full)") for (short h = 0; h < 2; h++) {
            const vec<bfloat, 4> u0 = *(const threadgroup vec<bfloat, 4> *)(p0 + h * 8 * QN_LD);
            const vec<bfloat, 4> u1 = *(const threadgroup vec<bfloat, 4> *)(p1 + h * 8 * QN_LD);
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
      QN_STORE(staged + ((it + 1) & 1) * (QN_BN * QN_LD));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (rows <= 0)
    return;
  for (short i = 0; i < 2; ++i) {
    if (!ALIGNED && sc.y + 8 * i >= rows)
      continue;
    device bfloat *to = y + ulong(y_row + sm + sc.y + 8 * i) * N + y_col + sc.x;
    for (short j = 0; j < 4; ++j) {
      vec<bfloat, 4> v;
      for (short c = 0; c < 4; ++c)
        v[c] = bfloat(acc[j][i * 4 + c]);
      *reinterpret_cast<device vec<bfloat, 4> *>(to + j * 16) = v;
    }
  }
}

#undef QN_FETCH
#undef QN_STORE

#define PIE_QMM_NAX(NAME, BITS, GROUP, ALIGNED)                                                    \
  template [[host_name(NAME)]] [[kernel]] void affine_qmm_nax<BITS, GROUP, ALIGNED>(               \
      const device uchar *, const device bfloat *, const device bfloat *, const device bfloat *,   \
      device bfloat *, constant int &, constant int &, constant int &, constant int &, uint2,      \
      ushort, ushort, ushort);
PIE_QMM_NAX("affine_qmm_nax_gs_64_b_4_aligned", 4, 64, true)
PIE_QMM_NAX("affine_qmm_nax_gs_64_b_4", 4, 64, false)
PIE_QMM_NAX("affine_qmm_nax_gs_32_b_4_aligned", 4, 32, true)
PIE_QMM_NAX("affine_qmm_nax_gs_32_b_4", 4, 32, false)
PIE_QMM_NAX("affine_qmm_nax_gs_64_b_8_aligned", 8, 64, true)
PIE_QMM_NAX("affine_qmm_nax_gs_64_b_8", 8, 64, false)
PIE_QMM_NAX("affine_qmm_nax_gs_32_b_8_aligned", 8, 32, true)
PIE_QMM_NAX("affine_qmm_nax_gs_32_b_8", 8, 32, false)
