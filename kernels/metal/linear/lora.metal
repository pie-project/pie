#include <metal_stdlib>

using namespace metal;

constant constexpr uint kLoraMaxRank = 256;

// One GPU address per adapter id: where that adapter's plane of a bank lies
// (an `Adapter` slot or zero plane).
template <typename T>
struct PlaneAt {
  const device T* at;
};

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
    uint3 lid3,
    uint simd_lid,
    uint simd_gid,
    uint3 tgsize,
    uint3 tgid,
    threadgroup float* waist) {
  const uint row = tgid.y;
  const int adapter = routes[row];
  const device T* yin = y_in + size_t(row) * size_t(out_width);
  device T* out = y_out + size_t(row) * size_t(out_width);
  if (adapter < 0) {
    if (y_out != y_in) {
      for (uint n = lid3.x; n < out_width; n += tgsize.x) {
        out[n] = yin[n];
      }
    }
    return;
  }

  const uint r = min(rank, kLoraMaxRank);
  const device T* down = table_a[adapter].at;
  const device T* up = table_b[adapter].at;
  const device T* a = x + size_t(row) * size_t(in_width);

  const uint n_simd = max((tgsize.x + 31u) / 32u, 1u);
  for (uint i = simd_gid; i < r; i += n_simd) {
    const device T* w = down + size_t(i) * size_t(in_width);
    float acc = 0.0f;
    for (uint c = simd_lid; c < in_width; c += 32u) {
      acc += float(w[c]) * float(a[c]);
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) waist[i] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint n = lid3.x; n < out_width; n += tgsize.x) {
    const device T* brow = up + size_t(n) * size_t(r);
    float acc = 0.0f;
    for (uint i = 0; i < r; ++i) {
      acc += float(brow[i]) * waist[i];
    }
    out[n] = static_cast<T>(float(yin[n]) + scaling * acc);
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
      uint3 lid3    [[thread_position_in_threadgroup]],                     \
      uint simd_lid [[thread_index_in_simdgroup]],                          \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                     \
      uint3 tgsize  [[threads_per_threadgroup]],                            \
      uint3 tgid    [[threadgroup_position_in_grid]]) {                     \
    /* Metal declares a threadgroup array in the kernel alone. */           \
    threadgroup float waist[kLoraMaxRank];                                  \
    lora_correct_impl<T>(                                                   \
        x, table_a, table_b, routes, y_in, y_out, scaling, in_width,        \
        out_width, rank, lid3, simd_lid, simd_gid, tgsize, tgid, waist);    \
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
