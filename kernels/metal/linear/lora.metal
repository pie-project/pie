#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define PIE_CONST static constant constexpr const
PIE_CONST int SIMD_SIZE = 32;

#include "../prim/gemm_traits.h"
#include "../prim/gemm_transforms.h"
#include "../prim/gemm_mma.h"

#include "lora_row.h"

// `y + B (A x)` of the `held` rows from `first`, one adapter's (`down`, `up`):
// two products of 8 x 8 blocks, the rows by the ranks between them in `waist`,
// so its planes are read once for the block and not once a row.
template <typename T>
static inline void lora_block(
    const device T* x,
    const device T* down,
    const device T* up,
    const device T* y_in,
    device T* y_out,
    float scaling,
    uint in_width,
    uint out_width,
    uint rank,
    uint first,
    uint held,
    uint simd_lid,
    uint simd_gid,
    uint n_simd,
    threadgroup float* waist) {
  using Frag = pie::gemm::BaseMMAFrag<float, 8, 8>;
  using Two = typename Frag::frag_type;
  // (this thread's row of a block, and the first of its two columns)
  const short2 coord = Frag::get_coord(ushort(simd_lid));
  const uint i = uint(coord.y), j = uint(coord.x);
  const uint row_blocks = (held + 7u) / 8u, ranks = (rank + 7u) / 8u, pitch = ranks * 8u;

  for (uint t = simd_gid; t < row_blocks * ranks; t += n_simd) {
    const uint row = (t / ranks) * 8u + i, r = (t % ranks) * 8u + j;
    const device T* a = x + size_t(first + row) * size_t(in_width);
    const device T* d = down + size_t(r) * size_t(in_width) + i;
    const bool row_in = row < held;
    const bool2 rank_in = bool2(r < rank, r + 1u < rank);
    Two acc = Two(0.0f), lhs, rhs;
    uint c = 0;
    for (; c + 8u <= in_width; c += 8u) {
      lhs = row_in ? Two(float(a[c + j]), float(a[c + j + 1u])) : Two(0.0f);
      rhs = Two(rank_in.x ? float(d[c]) : 0.0f, rank_in.y ? float(d[c + in_width]) : 0.0f);
      Frag::mma(acc, lhs, rhs, acc);
    }
    if (c < in_width) {
      const bool mine = c + i < in_width;
      lhs = Two(
          row_in && c + j < in_width ? float(a[c + j]) : 0.0f,
          row_in && c + j + 1u < in_width ? float(a[c + j + 1u]) : 0.0f);
      rhs = Two(
          mine && rank_in.x ? float(d[c]) : 0.0f,
          mine && rank_in.y ? float(d[c + in_width]) : 0.0f);
      Frag::mma(acc, lhs, rhs, acc);
    }
    waist[row * pitch + r] = acc.x;
    waist[row * pitch + r + 1u] = acc.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint out_blocks = (out_width + 7u) / 8u;
  for (uint t = simd_gid; t < row_blocks * out_blocks; t += n_simd) {
    const uint row = (t / out_blocks) * 8u + i, n = (t % out_blocks) * 8u + j;
    const device T* u = up + size_t(n) * size_t(rank) + i;
    const bool2 col_in = bool2(n < out_width, n + 1u < out_width);
    const threadgroup float* w = waist + row * pitch + j;
    Two acc = Two(0.0f), lhs, rhs;
    for (uint k = 0; k < pitch; k += 8u) {
      const bool mine = k + i < rank;
      lhs = Two(w[k], w[k + 1u]);
      rhs = Two(
          mine && col_in.x ? float(u[k]) : 0.0f, mine && col_in.y ? float(u[k + rank]) : 0.0f);
      Frag::mma(acc, lhs, rhs, acc);
    }
    if (row < held) {
      const size_t at = size_t(first + row) * size_t(out_width) + n;
      if (col_in.x) y_out[at] = static_cast<T>(float(y_in[at]) + scaling * acc.x);
      if (col_in.y) y_out[at + 1u] = static_cast<T>(float(y_in[at + 1u]) + scaling * acc.y);
    }
  }
}

// Each threadgroup corrects `block` rows: at once where one adapter corrects
// them all, else a row at a time.
template <typename T>
static inline void lora_correct_impl(
    const device T* x,
    const device PlaneAt<T>* table_a,
    const device PlaneAt<T>* table_b,
    const device int* routes,
    const device T* y_in,
    device T* y_out,
    float scaling,
    uint in_width,
    uint out_width,
    uint rank,
    uint rows,
    uint block,
    uint lid,
    uint simd_lid,
    uint simd_gid,
    uint threads,
    uint group,
    threadgroup float* waist) {
  const uint first = group * block, held = min(block, rows - first);
  const int adapter = lora_alike(routes, first, held);
  if (adapter >= 0) {
    lora_block<T>(
        x, table_a[adapter].at, table_b[adapter].at, y_in, y_out, scaling, in_width, out_width,
        rank, first, held, simd_lid, simd_gid, max((threads + 31u) / 32u, 1u), waist);
    return;
  }
  for (uint row = first; row < first + held; ++row) {
    lora_row<T>(
        x, table_a, table_b, routes, y_in, y_out, scaling, in_width, out_width, rank, row, lid,
        simd_lid, simd_gid, threads, waist);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define DEFINE_LORA_CORRECT(NAME, T)                                        \
  [[kernel]] void NAME(                                                     \
      const device T* x                 [[buffer(0)]],                      \
      const device PlaneAt<T>* table_a  [[buffer(1)]],                      \
      const device PlaneAt<T>* table_b  [[buffer(2)]],                      \
      const device int* routes          [[buffer(3)]],                      \
      const device T* y_in              [[buffer(4)]],                      \
      device T* y_out                   [[buffer(5)]],                      \
      const constant float& scaling     [[buffer(6)]],                      \
      const constant uint& in_width     [[buffer(7)]],                      \
      const constant uint& out_width    [[buffer(8)]],                      \
      const constant uint& rank         [[buffer(9)]],                      \
      const constant uint& rows         [[buffer(10)]],                     \
      const constant uint& block        [[buffer(11)]],                     \
      uint lid      [[thread_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]],                          \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint3 tgsize  [[threads_per_threadgroup]],                            \
      uint3 tgid    [[threadgroup_position_in_grid]]) {                     \
    /* Metal declares a threadgroup array in the kernel alone. */           \
    threadgroup float waist[kLoraWaist];                                    \
    lora_correct_impl<T>(                                                   \
        x, table_a, table_b, routes, y_in, y_out, scaling, in_width,        \
        out_width, rank, rows, block, lid, simd_lid, simd_gid, tgsize.x,    \
        tgid.y, waist);                                                     \
  }

DEFINE_LORA_CORRECT(lora_correct_bf16, bfloat)
DEFINE_LORA_CORRECT(lora_correct_f16, half)
DEFINE_LORA_CORRECT(lora_correct_f32, float)

// Uncovered `Linear::IndexedMatmul` over a `Def::Bank(Adapter)`: a page counts
// the experts of one adapter after another's, `experts` of them each (1 of a
// bank with no experts), and `picks` rows are routed of each row of `x`.
template <typename T>
static inline void bank_select_impl(
    const device T* x,
    const device PlaneAt<T>* table,
    const device int* routes,
    device T* y,
    uint in_width,
    uint out_width,
    uint experts,
    uint picks,
    uint3 lid3,
    uint3 tgsize,
    uint3 tgid) {
  const uint row = tgid.y;
  const int page = routes[row];
  device T* out = y + size_t(row) * size_t(out_width);
  if (page < 0) {
    for (uint n = lid3.x; n < out_width; n += tgsize.x) {
      out[n] = static_cast<T>(0.0f);
    }
    return;
  }
  const device T* a = x + size_t(row / picks) * size_t(in_width);
  const device T* bank = table[uint(page) / experts].at +
      size_t(uint(page) % experts) * size_t(out_width) * size_t(in_width);
  for (uint n = lid3.x; n < out_width; n += tgsize.x) {
    const device T* w = bank + size_t(n) * size_t(in_width);
    float acc = 0.0f;
    for (uint c = 0; c < in_width; ++c) {
      acc += float(w[c]) * float(a[c]);
    }
    out[n] = static_cast<T>(acc);
  }
}

#define DEFINE_BANK_SELECT(NAME, T)                                    \
  [[kernel]] void NAME(                                                     \
      const device T* x                 [[buffer(0)]],                      \
      const device PlaneAt<T>* table    [[buffer(1)]],                      \
      const device int* routes          [[buffer(2)]],                      \
      device T* y                       [[buffer(3)]],                      \
      const constant uint& in_width     [[buffer(4)]],                      \
      const constant uint& out_width    [[buffer(5)]],                      \
      const constant uint& experts      [[buffer(6)]],                      \
      const constant uint& picks        [[buffer(7)]],                      \
      uint3 lid3    [[thread_position_in_threadgroup]],                     \
      uint3 tgsize  [[threads_per_threadgroup]],                            \
      uint3 tgid    [[threadgroup_position_in_grid]]) {                     \
    bank_select_impl<T>(                                               \
        x, table, routes, y, in_width, out_width, experts, picks, lid3,     \
        tgsize, tgid);                                                      \
  }

DEFINE_BANK_SELECT(bank_select_bf16, bfloat)
DEFINE_BANK_SELECT(bank_select_f16, half)
DEFINE_BANK_SELECT(bank_select_f32, float)

// Uncovered fallback for `Gather::Rows` over a `Def::Bank(Adapter)` of one row a page (IA3/DoRA scale).
template <typename T>
static inline void bank_gather_impl(
    const device PlaneAt<T>* table,
    const device int* routes,
    device T* y,
    uint width,
    uint experts,
    uint3 lid3,
    uint3 tgsize,
    uint3 tgid) {
  const uint row = tgid.y;
  const int page = routes[row];
  device T* out = y + size_t(row) * size_t(width);
  if (page < 0) {
    for (uint c = lid3.x; c < width; c += tgsize.x) {
      out[c] = static_cast<T>(0.0f);
    }
    return;
  }
  const device T* vec =
      table[uint(page) / experts].at + size_t(uint(page) % experts) * size_t(width);
  for (uint c = lid3.x; c < width; c += tgsize.x) {
    out[c] = vec[c];
  }
}

#define DEFINE_BANK_GATHER(NAME, T)                                    \
  [[kernel]] void NAME(                                                     \
      const device PlaneAt<T>* table    [[buffer(0)]],                      \
      const device int* routes          [[buffer(1)]],                      \
      device T* y                       [[buffer(2)]],                      \
      const constant uint& width        [[buffer(3)]],                      \
      const constant uint& experts      [[buffer(4)]],                      \
      uint3 lid3    [[thread_position_in_threadgroup]],                     \
      uint3 tgsize  [[threads_per_threadgroup]],                            \
      uint3 tgid    [[threadgroup_position_in_grid]]) {                     \
    bank_gather_impl<T>(                                               \
        table, routes, y, width, experts, lid3, tgsize, tgid);              \
  }

DEFINE_BANK_GATHER(bank_gather_bf16, bfloat)
DEFINE_BANK_GATHER(bank_gather_f16, half)
DEFINE_BANK_GATHER(bank_gather_f32, float)
