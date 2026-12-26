#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// `a / b`, exact where `b` divides `a` in whole numbers: fast math's quotient
// may stand a few ulps off, and one just under a whole number floors to the
// one before it (Python's `//`).
inline float quotient(float a, float b) {
  const float q = a / b;
  const float whole = precise::round(q);
  return whole * b == a ? whole : q;
}

// Floored: x - y·floor(x / y), as Python's `%`, and exact: fast math's
// quotient of whole numbers past 2^23 can round up to the next one, and the
// remainder then lands below 0.
inline float floored_mod(float a, float b) {
  const float r = precise::fmod(a, b);
  return (r != 0.0f && (r < 0.0f) != (b < 0.0f)) ? r + b : r;
}

template <typename T>
[[kernel]] void binary_add(
    const device T* x  [[buffer(0)]],
    const device T* y  [[buffer(1)]],
    device T* o        [[buffer(2)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(float(x[gid]) + float(y[gid]));
}

template <typename T>
[[kernel]] void binary_mul(
    const device T* x  [[buffer(0)]],
    const device T* y  [[buffer(1)]],
    device T* o        [[buffer(2)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(float(x[gid]) * float(y[gid]));
}

template <typename T>
[[kernel]] void binary_div(
    const device T* x  [[buffer(0)]],
    const device T* y  [[buffer(1)]],
    device T* o        [[buffer(2)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(quotient(float(x[gid]), float(y[gid])));
}

template <typename T>
[[kernel]] void binary_mod(
    const device T* x  [[buffer(0)]],
    const device T* y  [[buffer(1)]],
    device T* o        [[buffer(2)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(floored_mod(float(x[gid]), float(y[gid])));
}

#define instantiate_binary(op, name, itype)                          \
  template [[host_name(#op "_" #name)]]                              \
  [[kernel]] void op<itype>(                                         \
      const device itype*, const device itype*, device itype*, uint);

instantiate_binary(binary_add, bfloat16, bfloat)
instantiate_binary(binary_add, float32, float)
instantiate_binary(binary_mul, bfloat16, bfloat)
instantiate_binary(binary_mul, float32, float)
instantiate_binary(binary_div, bfloat16, bfloat)
instantiate_binary(binary_div, float32, float)
instantiate_binary(binary_mod, bfloat16, bfloat)
instantiate_binary(binary_mod, float32, float)

template <typename T>
[[kernel]] void act_silu(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  const float v = float(x[gid]);
  o[gid] = static_cast<T>(v / (1.0f + precise::exp(-v)));
}

template <typename T>
[[kernel]] void act_tanh(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(precise::tanh(float(x[gid])));
}

template <typename T>
[[kernel]] void act_gelu_tanh(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  constexpr float k = 0.7978845608028654f;
  const float v = float(x[gid]);
  const float inner = k * (v + 0.044715f * v * v * v);
  o[gid] = static_cast<T>(0.5f * v * (1.0f + precise::tanh(inner)));
}

template <typename T>
[[kernel]] void act_sqrt(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(precise::sqrt(float(x[gid])));
}

template <typename T>
[[kernel]] void act_abs(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  o[gid] = static_cast<T>(fabs(float(x[gid])));
}

// erf to 1.5e-7 (Abramowitz & Stegun 7.1.26).
inline float gelu_erf(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));
  const float y = 1.0f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                           - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);
  return x < 0.0f ? -y : y;
}

template <typename T>
[[kernel]] void act_gelu(
    const device T* x  [[buffer(0)]],
    device T* o        [[buffer(1)]],
    uint gid           [[thread_position_in_grid]]) {
  const float v = float(x[gid]);
  o[gid] = static_cast<T>(0.5f * v * (1.0f + gelu_erf(v * 0.70710678118654752f)));
}

#define instantiate_activation(op, name, itype)                      \
  template [[host_name(#op "_" #name)]]                              \
  [[kernel]] void op<itype>(                                         \
      const device itype*, device itype*, uint);

instantiate_activation(act_silu, bfloat16, bfloat)
instantiate_activation(act_silu, float32, float)
instantiate_activation(act_tanh, bfloat16, bfloat)
instantiate_activation(act_tanh, float32, float)
instantiate_activation(act_gelu_tanh, bfloat16, bfloat)
instantiate_activation(act_gelu_tanh, float32, float)
instantiate_activation(act_sqrt, bfloat16, bfloat)
instantiate_activation(act_sqrt, float32, float)
instantiate_activation(act_gelu, bfloat16, bfloat)
instantiate_activation(act_gelu, float32, float)
instantiate_activation(act_abs, bfloat16, bfloat)
instantiate_activation(act_abs, float32, float)

// SnakeBeta in place, `x + sin²(x·e^alpha) / (e^beta + 1e-9)`; `alpha` and
// `beta` are f32 logs, one a channel of the `width`-wide rows.
template <typename T>
[[kernel]] void act_snake(
    device T* x                   [[buffer(0)]],
    const device float* alpha     [[buffer(1)]],
    const device float* beta      [[buffer(2)]],
    const constant uint& width    [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]) {
  const uint c = gid % width;
  const float v = float(x[gid]);
  const float s = precise::sin(v * precise::exp(alpha[c]));
  x[gid] = static_cast<T>(v + s * s / (precise::exp(beta[c]) + 1e-9f));
}

#define instantiate_snake(name, itype)                               \
  template [[host_name("act_snake_" #name)]]                         \
  [[kernel]] void act_snake<itype>(                                  \
      device itype*, const device float*, const device float*,       \
      const constant uint&, uint);

instantiate_snake(bfloat16, bfloat)
instantiate_snake(float32, float)

// A blockwise butterfly FWHT over the last dim. The row is cut into contiguous
// N-vectors (N a power of two) and each is turned by the normalized Sylvester
// Hadamard matrix H, whose entries are (-1)^popcount(i & j) / sqrt(N). The
// standard radix-2 fast Walsh-Hadamard transform pairs each index g with
// g ^ 2^b at stage b, and its natural (Sylvester) ordering is exactly H, so the
// pure transform is symmetric and orthonormal: H . H = I.
//
// When a sign buffer is bound (signs_width != 0) each element is multiplied by
// its ±1 sign on load, before the butterfly — this realizes the Randomized
// Hadamard H·S. Because S and H do not commute, H·S is not self-inverse. The
// sign vector repeats block-wise: element at flat offset `p` reads
// signs[p % signs_width].
//
// The elements of one N-block are spread across the group's threads in an
// interleaved layout: register i of thread t holds the block's element
// (i * THREADS + t). Stages whose stride is below the simd width are exchanged
// with simd_shuffle_xor; the wide variant exchanges the mid stages (one simd
// width up to the threadgroup size) through threadgroup memory; the top stages
// live entirely within a thread's own registers.

// The block is read from `src` and written to `x`; a thread writes only the
// elements it read, so `src` may be `x` itself (the turn in place).
//
// N <= 256: one simdgroup (32 lanes) owns one block, no threadgroup memory.
template <typename T, int N>
[[kernel]] void fwht_simd(
    device T* x                       [[buffer(0)]],
    const device T* signs             [[buffer(1)]],
    const constant uint& signs_width  [[buffer(2)]],
    const device T* src               [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_position_in_threadgroup]]) {
  constexpr int NW = 32;
  constexpr int NE = N / NW;
  const float scale = 1.0f / sqrt(float(N));
  const size_t base = size_t(tgid) * size_t(N);

  // The block's signs start at `base % signs_width`, in 32 bits (as below).
  const uint sign_base = signs_width != 0u ? (tgid % (signs_width / uint(N))) * uint(N) : 0u;
  thread float reg[NE];
  for (int i = 0; i < NE; ++i) {
    const uint within = uint(i) * uint(NW) + lane;
    const size_t p = base + size_t(within);
    float s = 1.0f;
    if (signs_width != 0u) {
      s = float(signs[sign_base + within]);
    }
    reg[i] = float(src[p]) * s * scale;
  }

  for (uint b = 1u; b < uint(NW); b <<= 1) {
    for (int i = 0; i < NE; ++i) {
      const float v = reg[i];
      const float v2 = simd_shuffle_xor(v, b);
      reg[i] = ((lane & b) == 0u) ? (v2 + v) : (v2 - v);
    }
  }

  for (int step = 1; step < NE; step <<= 1) {
    for (int j = 0; j < NE; j += 2 * step) {
      for (int k = 0; k < step; ++k) {
        const float a = reg[j + k];
        const float bb = reg[j + k + step];
        reg[j + k] = a + bb;
        reg[j + k + step] = a - bb;
      }
    }
  }

  for (int i = 0; i < NE; ++i) {
    x[base + size_t(uint(i) * uint(NW) + lane)] = static_cast<T>(reg[i]);
  }
}

// N >= 512: one threadgroup (THREADS threads) owns one block; the mid stages go
// through threadgroup memory.
template <typename T, int N, int THREADS>
[[kernel]] void fwht_tg(
    device T* x                       [[buffer(0)]],
    const device T* signs             [[buffer(1)]],
    const constant uint& signs_width  [[buffer(2)]],
    const device T* src               [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]]) {
  constexpr int NW = 32;
  constexpr int NE = N / THREADS;
  const float scale = 1.0f / sqrt(float(N));
  const size_t base = size_t(tgid) * size_t(N);
  threadgroup float shmem[N];

  // The block's signs start at `base % signs_width`: the block index modulo
  // the blocks a sign vector spans, in 32 bits (a 64-bit modulo an element
  // cost the turn a third of its rate).
  const uint sign_base = signs_width != 0u ? (tgid % (signs_width / uint(N))) * uint(N) : 0u;
  thread float reg[NE];
  for (int i = 0; i < NE; ++i) {
    const uint within = uint(i) * uint(THREADS) + tid;
    const size_t p = base + size_t(within);
    float s = 1.0f;
    if (signs_width != 0u) {
      s = float(signs[sign_base + within]);
    }
    reg[i] = float(src[p]) * s * scale;
  }

  for (uint b = 1u; b < uint(NW); b <<= 1) {
    for (int i = 0; i < NE; ++i) {
      const float v = reg[i];
      const float v2 = simd_shuffle_xor(v, b);
      reg[i] = ((tid & b) == 0u) ? (v2 + v) : (v2 - v);
    }
  }

  for (uint b = uint(NW); b < uint(THREADS); b <<= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NE; ++i) {
      shmem[uint(i) * uint(THREADS) + tid] = reg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NE; ++i) {
      const uint within = uint(i) * uint(THREADS) + tid;
      const float partner = shmem[within ^ b];
      reg[i] = ((tid & b) == 0u) ? (reg[i] + partner) : (partner - reg[i]);
    }
  }

  for (int step = 1; step < NE; step <<= 1) {
    for (int j = 0; j < NE; j += 2 * step) {
      for (int k = 0; k < step; ++k) {
        const float a = reg[j + k];
        const float bb = reg[j + k + step];
        reg[j + k] = a + bb;
        reg[j + k + step] = a - bb;
      }
    }
  }

  for (int i = 0; i < NE; ++i) {
    x[base + size_t(uint(i) * uint(THREADS) + tid)] = static_cast<T>(reg[i]);
  }
}

#define instantiate_fwht_simd(name, itype, n)                        \
  template [[host_name("fwht_simd_" #name "_n_" #n)]]                \
  [[kernel]] void fwht_simd<itype, n>(                               \
      device itype*, const device itype*, const constant uint&,      \
      const device itype*, uint, uint);

instantiate_fwht_simd(bfloat16, bfloat, 64)
instantiate_fwht_simd(bfloat16, bfloat, 128)
instantiate_fwht_simd(bfloat16, bfloat, 256)
instantiate_fwht_simd(float32, float, 64)
instantiate_fwht_simd(float32, float, 128)
instantiate_fwht_simd(float32, float, 256)

#define instantiate_fwht_tg(name, itype, n, threads)                 \
  template [[host_name("fwht_tg_" #name "_n_" #n)]]                   \
  [[kernel]] void fwht_tg<itype, n, threads>(                        \
      device itype*, const device itype*, const constant uint&,      \
      const device itype*, uint, uint);

instantiate_fwht_tg(bfloat16, bfloat, 512, 256)
instantiate_fwht_tg(bfloat16, bfloat, 1024, 256)
instantiate_fwht_tg(float32, float, 512, 256)
instantiate_fwht_tg(float32, float, 1024, 256)

template <typename T>
[[kernel]] void clamp_bounds(
    device T* x                [[buffer(0)]],
    const constant float& lo   [[buffer(1)]],
    const constant float& hi   [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]) {
  const float v = float(x[gid]);
  const float c = v < lo ? lo : (v > hi ? hi : v);
  x[gid] = static_cast<T>(c);
}

template <typename T>
[[kernel]] void clamp_learned(
    device T* x                [[buffer(0)]],
    const device T* lo         [[buffer(1)]],
    const device T* hi         [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]) {
  const float lo_v = float(lo[0]);
  const float hi_v = float(hi[0]);
  const float v = float(x[gid]);
  const float c = v < lo_v ? lo_v : (v > hi_v ? hi_v : v);
  x[gid] = static_cast<T>(c);
}

#define instantiate_clamp_learned(name, itype)                       \
  template [[host_name("clamp_learned_" #name)]]                     \
  [[kernel]] void clamp_learned<itype>(                              \
      device itype*, const device itype*, const device itype*, uint);

instantiate_clamp_learned(bfloat16, bfloat)
instantiate_clamp_learned(float32, float)

#define instantiate_clamp(name, itype)                               \
  template [[host_name("clamp_bounds_" #name)]]                      \
  [[kernel]] void clamp_bounds<itype>(                               \
      device itype*, const constant float&, const constant float&, uint);

instantiate_clamp(bfloat16, bfloat)
instantiate_clamp(float32, float)

[[kernel]] void cast_f32_to_bf16(
    const device float* x  [[buffer(0)]],
    device bfloat* o       [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<bfloat>(x[gid]);
}

[[kernel]] void cast_bf16_to_f32(
    const device bfloat* x [[buffer(0)]],
    device float* o        [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<float>(x[gid]);
}

[[kernel]] void cast_i32_to_f32(
    const device int* x    [[buffer(0)]],
    device float* o        [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<float>(x[gid]);
}

[[kernel]] void cast_f32_to_i32(
    const device float* x  [[buffer(0)]],
    device int* o          [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<int>(x[gid]);
}

[[kernel]] void cast_f16_to_f32(
    const device half* x   [[buffer(0)]],
    device float* o        [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<float>(x[gid]);
}

[[kernel]] void cast_f32_to_f16(
    const device float* x  [[buffer(0)]],
    device half* o         [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<half>(x[gid]);
}

[[kernel]] void cast_bf16_to_f16(
    const device bfloat* x [[buffer(0)]],
    device half* o         [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<half>(static_cast<float>(x[gid]));
}

[[kernel]] void cast_f16_to_bf16(
    const device half* x   [[buffer(0)]],
    device bfloat* o       [[buffer(1)]],
    uint gid               [[thread_position_in_grid]]) {
  o[gid] = static_cast<bfloat>(static_cast<float>(x[gid]));
}

[[kernel]] void fill_float32(
    device float* y              [[buffer(0)]],
    const constant float& value  [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]) {
  y[gid] = value;
}

[[kernel]] void fill_bfloat16(
    device bfloat* y             [[buffer(0)]],
    const constant float& value  [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]) {
  y[gid] = static_cast<bfloat>(value);
}

[[kernel]] void fill_float16(
    device half* y               [[buffer(0)]],
    const constant float& value  [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]) {
  y[gid] = static_cast<half>(value);
}

inline int relative_position_bucket(int d, bool bidirectional, int num_buckets, float log_ratio) {
  int bucket = 0;
  int n;
  if (bidirectional) {
    num_buckets /= 2;
    if (d > 0) bucket += num_buckets;
    n = d < 0 ? -d : d;
  } else {
    n = d < 0 ? -d : 0;
  }
  const int max_exact = num_buckets / 2;
  if (n < max_exact) return bucket + n;
  const float x = precise::log(float(n) / float(max_exact));
  const float scaled = x / log_ratio * float(num_buckets - max_exact);
  int large = max_exact + int(scaled);
  if (large > num_buckets - 1) large = num_buckets - 1;
  return bucket + large;
}

template <typename T>
[[kernel]] void relative_bucket_bias(
    const device T* embedding          [[buffer(0)]],
    device float* y                    [[buffer(1)]],
    const constant uint& heads         [[buffer(2)]],
    const constant uint& span          [[buffer(3)]],
    const constant uint& max_len       [[buffer(4)]],
    const constant uint& stride        [[buffer(5)]],
    const constant uint& num_buckets   [[buffer(6)]],
    const constant uint& bidirectional [[buffer(7)]],
    const constant float& log_ratio    [[buffer(8)]],
    uint2 tid                          [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint h = tid.y;
  if (c >= span || h >= heads) return;
  const int d = int(c) - (int(max_len) - 1);
  const int b = relative_position_bucket(d, bidirectional != 0, int(num_buckets), log_ratio);
  y[size_t(h) * size_t(span) + size_t(c)] =
      float(embedding[size_t(b) * size_t(stride) + size_t(h)]);
}

#define instantiate_relative_bucket_bias(name, itype)                \
  template [[host_name("relative_bucket_bias_" #name)]]              \
  [[kernel]] void relative_bucket_bias<itype>(                       \
      const device itype*, device float*, const constant uint&,      \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant float&, \
      uint2);

instantiate_relative_bucket_bias(bfloat16, bfloat)
instantiate_relative_bucket_bias(float32, float)

template <typename T>
[[kernel]] void residual_add(
    const device T* x        [[buffer(0)]],
    const device T* residual [[buffer(1)]],
    device T* out            [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  out[tid] = T(float(x[tid]) + float(residual[tid]));
}

#define instantiate_residual_add(name, itype)                     \
  template [[host_name("residual_add_" #name)]]                   \
  [[kernel]] void residual_add<itype>(                            \
      const device itype*, const device itype*, device itype*, uint);

instantiate_residual_add(bfloat16, bfloat)
instantiate_residual_add(float32, float)

template <typename T, typename TB>
[[kernel]] void add_bias(
    device T* out            [[buffer(0)]],
    const device TB* bias    [[buffer(1)]],
    const constant int& width [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]) {
  const size_t i = size_t(tid.y) * size_t(width) + size_t(tid.x);
  out[i] = T(float(out[i]) + float(bias[tid.x]));
}

#define instantiate_add_bias(name, itype, btype)                   \
  template [[host_name("add_bias_" #name)]]                        \
  [[kernel]] void add_bias<itype, btype>(                          \
      device itype*, const device btype*, const constant int&, uint2);

instantiate_add_bias(bfloat16, bfloat, bfloat)
instantiate_add_bias(bfloat16_f32, bfloat, float)
instantiate_add_bias(float32, float, float)
instantiate_add_bias(float32_bf16, float, bfloat)

template <typename T>
[[kernel]] void layer_scalar_mul(
    const device T* x                [[buffer(0)]],
    const device T* scalar           [[buffer(1)]],
    device T* out                    [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]) {
  const float s = static_cast<float>(scalar[0]);
  out[gid] = static_cast<T>(static_cast<float>(x[gid]) * s);
}

#define instantiate_layer_scalar(name, itype)                          \
  template [[host_name("layer_scalar_mul_" #name)]]                    \
  [[kernel]] void layer_scalar_mul<itype>(                             \
      const device itype*, const device itype*, device itype*, uint);

instantiate_layer_scalar(bfloat16, bfloat)

instantiate_layer_scalar(float32, float)

template <typename T>
[[kernel]] void binary_mul_row_scalar(
    const device T* x                [[buffer(0)]],
    const device float* s            [[buffer(1)]],
    device float* out                [[buffer(2)]],
    const constant int& width        [[buffer(3)]],
    const constant uint& s_stride    [[buffer(4)]],
    uint2 tid                        [[thread_position_in_grid]]) {
  const size_t i = size_t(tid.y) * size_t(width) + size_t(tid.x);
  out[i] = static_cast<float>(x[i]) * s[size_t(tid.y) * size_t(s_stride)];
}

#define instantiate_binary_mul_row_scalar(name, itype)                 \
  template [[host_name("binary_mul_row_scalar_" #name)]]               \
  [[kernel]] void binary_mul_row_scalar<itype>(                        \
      const device itype*, const device float*, device float*,         \
      const constant int&, const constant uint&, uint2);

instantiate_binary_mul_row_scalar(bfloat16, bfloat)
instantiate_binary_mul_row_scalar(float32, float)

// `fused.mul_scalar`: `x * s` by a constant `s`, in f32, rounded to `x`'s
// dtype; what the frontend's fill, broadcast multiply and cast compute.
template <typename T>
[[kernel]] void mul_scalar_stated(
    const device T* x                [[buffer(0)]],
    device T* y                      [[buffer(1)]],
    const constant float& s          [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]) {
  y[gid] = static_cast<T>(static_cast<float>(x[gid]) * s);
}

#define instantiate_mul_scalar_stated(name, itype)                     \
  template [[host_name("mul_scalar_stated_" #name)]]                   \
  [[kernel]] void mul_scalar_stated<itype>(                            \
      const device itype*, device itype*, const constant float&, uint);

instantiate_mul_scalar_stated(bfloat16, bfloat)
instantiate_mul_scalar_stated(float32, float)

// `fused.add_scaled_rounded`: `x + y * s` by a constant `s`, the bf16 rows
// read in f32 and the sum rounded once to bf16, what the f32 ops a model
// states it through land (LFM2's short conv taking its input back off).
[[kernel]] void add_scaled_stated_bfloat16(
    const device bfloat* x           [[buffer(0)]],
    const device bfloat* y           [[buffer(1)]],
    device bfloat* o                 [[buffer(2)]],
    const constant float& s          [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]]) {
  const float t = static_cast<float>(y[gid]) * s;
  o[gid] = static_cast<bfloat>(static_cast<float>(x[gid]) + t);
}

// `fused.silu_scaled`: `silu(x * s)` by a constant `s`, in f32, rounded to
// `x`'s dtype.
template <typename T>
[[kernel]] void silu_scaled_stated(
    const device T* x                [[buffer(0)]],
    device T* y                      [[buffer(1)]],
    const constant float& s          [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]) {
  // x * s rounds to x's dtype before the silu, as the unfused graph and
  // every other backend's kernel round it.
  const float v = static_cast<float>(static_cast<T>(static_cast<float>(x[gid]) * s));
  y[gid] = static_cast<T>(v / (1.0f + precise::exp(-v)));
}

#define instantiate_silu_scaled_stated(name, itype)                    \
  template [[host_name("silu_scaled_stated_" #name)]]                  \
  [[kernel]] void silu_scaled_stated<itype>(                           \
      const device itype*, device itype*, const constant float&, uint);

instantiate_silu_scaled_stated(bfloat16, bfloat)
instantiate_silu_scaled_stated(float32, float)

// ---------------------------------------------------------------------------
// Complete leaf elemwise floor: general 2D broadcast binary, all 17 unary ops,
// broadcast select, axis reduce (Row / Head / Stride), iota, and peer gather.
// ---------------------------------------------------------------------------

inline uint bcast_col(uint col, uint out_w, uint in_w, uint in_is_w) {
  if (in_w == 1u) return 0u;
  if (in_w == out_w) return col;
  if (in_is_w != 0u) return col % in_w;
  return col / (out_w / in_w);
}

inline float safe_pow(float a, float b) {
  if (b == 0.0f) return 1.0f;
  if (a == 0.0f) {
    if (b > 0.0f) return 0.0f;
    if (b < 0.0f) return INFINITY;
    return NAN;
  }
  if (a > 0.0f) return precise::pow(a, b);
  if (a < 0.0f) {
    if (floor(b) == b) {
      const float mag = precise::pow(-a, b);
      const bool odd = (fabs(b) < 16777216.0f) && ((int(b) & 1) != 0);
      return odd ? -mag : mag;
    }
    return NAN;
  }
  return NAN;
}

// op_code: 0=add, 1=sub, 2=mul, 3=div, 4=mod, 5=max, 6=min, 7=pow,
//          8=gt, 9=ge, 10=eq, 11=ne, 12=lt, 13=le
template <typename X, typename Y, typename O>
[[kernel]] void binary_broadcast(
    const device X* x              [[buffer(0)]],
    const device Y* y              [[buffer(1)]],
    device O* o                    [[buffer(2)]],
    const constant uint& x_rows    [[buffer(3)]],
    const constant uint& x_w       [[buffer(4)]],
    const constant uint& x_is_w    [[buffer(5)]],
    const constant uint& y_rows    [[buffer(6)]],
    const constant uint& y_w       [[buffer(7)]],
    const constant uint& y_is_w    [[buffer(8)]],
    const constant uint& out_w     [[buffer(9)]],
    const constant uint& total     [[buffer(10)]],
    const constant uint& op_code   [[buffer(11)]],
    uint gid                       [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint row = gid / out_w;
  const uint col = gid % out_w;
  const uint xr = (x_rows == 1u) ? 0u : row;
  const uint xc = bcast_col(col, out_w, x_w, x_is_w);
  const uint yr = (y_rows == 1u) ? 0u : row;
  const uint yc = bcast_col(col, out_w, y_w, y_is_w);
  const float a = float(x[size_t(xr) * size_t(x_w) + size_t(xc)]);
  const float b = float(y[size_t(yr) * size_t(y_w) + size_t(yc)]);
  float r = 0.0f;
  switch (op_code) {
    case 0u:  r = a + b; break;
    case 1u:  r = a - b; break;
    case 2u:  r = a * b; break;
    case 3u:  r = quotient(a, b); break;
    case 4u:  r = floored_mod(a, b); break;
    case 5u:  r = fmax(a, b); break;
    case 6u:  r = fmin(a, b); break;
    case 7u:  r = safe_pow(a, b); break;
    case 8u:  r = (a > b) ? 1.0f : 0.0f; break;
    case 9u:  r = (a >= b) ? 1.0f : 0.0f; break;
    case 10u: r = (a == b) ? 1.0f : 0.0f; break;
    case 11u: r = (a != b) ? 1.0f : 0.0f; break;
    case 12u: r = (a < b) ? 1.0f : 0.0f; break;
    case 13u: r = (a <= b) ? 1.0f : 0.0f; break;
    default:  break;
  }
  o[gid] = static_cast<O>(r);
}

// Whole numbers, as an f32 holds no sum past 2^24: add, sub, mul, max and min
// of the op codes above.
[[kernel]] void binary_broadcast_i32(
    const device int* x            [[buffer(0)]],
    const device int* y            [[buffer(1)]],
    device int* o                  [[buffer(2)]],
    const constant uint& x_rows    [[buffer(3)]],
    const constant uint& x_w       [[buffer(4)]],
    const constant uint& x_is_w    [[buffer(5)]],
    const constant uint& y_rows    [[buffer(6)]],
    const constant uint& y_w       [[buffer(7)]],
    const constant uint& y_is_w    [[buffer(8)]],
    const constant uint& out_w     [[buffer(9)]],
    const constant uint& total     [[buffer(10)]],
    const constant uint& op_code   [[buffer(11)]],
    uint gid                       [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint row = gid / out_w;
  const uint col = gid % out_w;
  const uint xr = (x_rows == 1u) ? 0u : row;
  const uint yr = (y_rows == 1u) ? 0u : row;
  const int a = x[size_t(xr) * size_t(x_w) + size_t(bcast_col(col, out_w, x_w, x_is_w))];
  const int b = y[size_t(yr) * size_t(y_w) + size_t(bcast_col(col, out_w, y_w, y_is_w))];
  switch (op_code) {
    case 0u: o[gid] = a + b; break;
    case 1u: o[gid] = a - b; break;
    case 2u: o[gid] = a * b; break;
    case 5u: o[gid] = max(a, b); break;
    default: o[gid] = min(a, b); break;
  }
}

#define instantiate_binary_broadcast(name, xtype, ytype, otype)        \
  template [[host_name("binary_broadcast_" #name)]]                    \
  [[kernel]] void binary_broadcast<xtype, ytype, otype>(               \
      const device xtype*, const device ytype*, device otype*,         \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant uint&, \
      uint);

instantiate_binary_broadcast(f32_f32_f32, float, float, float)
instantiate_binary_broadcast(bf16_bf16_bf16, bfloat, bfloat, bfloat)
instantiate_binary_broadcast(f32_bf16_f32, float, bfloat, float)
instantiate_binary_broadcast(bf16_f32_f32, bfloat, float, float)
instantiate_binary_broadcast(bf16_bf16_f32, bfloat, bfloat, float)
instantiate_binary_broadcast(f32_f32_bf16, float, float, bfloat)
instantiate_binary_broadcast(f32_bf16_bf16, float, bfloat, bfloat)
instantiate_binary_broadcast(bf16_f32_bf16, bfloat, float, bfloat)
instantiate_binary_broadcast(f16_f16_f16, half, half, half)
instantiate_binary_broadcast(f32_f16_f32, float, half, float)
instantiate_binary_broadcast(f16_f32_f32, half, float, float)
instantiate_binary_broadcast(f16_f16_f32, half, half, float)
instantiate_binary_broadcast(f32_f32_f16, float, float, half)
instantiate_binary_broadcast(f32_f16_f16, float, half, half)
instantiate_binary_broadcast(f16_f32_f16, half, float, half)

// op_code: 0=exp, 1=log, 2=recip, 3=sin, 4=cos, 5=sqrt, 6=rsqrt, 7=tanh,
//          8=erf, 9=floor, 10=neg, 11=abs, 12=sign, 13=sigmoid, 14=silu,
//          15=gelu, 16=gelu_tanh, 17=atan
template <typename T>
[[kernel]] void unary_op(
    const device T* x             [[buffer(0)]],
    device T* o                   [[buffer(1)]],
    const constant uint& total    [[buffer(2)]],
    const constant uint& op_code  [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const float v = float(x[gid]);
  float r = v;
  switch (op_code) {
    case 0u:  r = precise::exp(v); break;
    case 1u:  r = precise::log(v); break;
    case 2u:  r = 1.0f / v; break;
    case 3u:  r = precise::sin(v); break;
    case 4u:  r = precise::cos(v); break;
    case 5u:  r = precise::sqrt(v); break;
    case 6u:  r = precise::rsqrt(v); break;
    case 7u:  r = precise::tanh(v); break;
    case 8u:  r = gelu_erf(v); break;
    case 9u:  r = floor(v); break;
    case 10u: r = -v; break;
    case 11u: r = fabs(v); break;
    case 12u: r = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f); break;
    case 13u: r = 1.0f / (1.0f + precise::exp(-v)); break;
    case 14u: r = v / (1.0f + precise::exp(-v)); break;
    case 15u: r = 0.5f * v * (1.0f + gelu_erf(v * 0.70710678118654752f)); break;
    case 16u: {
      constexpr float k = 0.7978845608028654f;
      const float inner = k * (v + 0.044715f * v * v * v);
      r = 0.5f * v * (1.0f + precise::tanh(inner));
      break;
    }
    case 17u: r = precise::atan(v); break;
    default:  break;
  }
  o[gid] = static_cast<T>(r);
}

#define instantiate_unary_op(name, itype)                              \
  template [[host_name("unary_op_" #name)]]                            \
  [[kernel]] void unary_op<itype>(                                     \
      const device itype*, device itype*, const constant uint&,        \
      const constant uint&, uint);

instantiate_unary_op(bfloat16, bfloat)
instantiate_unary_op(float32, float)
instantiate_unary_op(float16, half)

template <typename C, typename A, typename B, typename O>
[[kernel]] void select_broadcast(
    const device C* cond          [[buffer(0)]],
    const device A* a             [[buffer(1)]],
    const device B* b             [[buffer(2)]],
    device O* o                   [[buffer(3)]],
    const constant uint& c_rows   [[buffer(4)]],
    const constant uint& c_w      [[buffer(5)]],
    const constant uint& c_is_w   [[buffer(6)]],
    const constant uint& a_rows   [[buffer(7)]],
    const constant uint& a_w      [[buffer(8)]],
    const constant uint& a_is_w   [[buffer(9)]],
    const constant uint& b_rows   [[buffer(10)]],
    const constant uint& b_w      [[buffer(11)]],
    const constant uint& b_is_w   [[buffer(12)]],
    const constant uint& out_w    [[buffer(13)]],
    const constant uint& total    [[buffer(14)]],
    uint gid                      [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint row = gid / out_w;
  const uint col = gid % out_w;
  const uint cr = (c_rows == 1u) ? 0u : row;
  const uint cc = bcast_col(col, out_w, c_w, c_is_w);
  const uint ar = (a_rows == 1u) ? 0u : row;
  const uint ac = bcast_col(col, out_w, a_w, a_is_w);
  const uint br = (b_rows == 1u) ? 0u : row;
  const uint bc = bcast_col(col, out_w, b_w, b_is_w);
  const float cv = float(cond[size_t(cr) * size_t(c_w) + size_t(cc)]);
  const float av = float(a[size_t(ar) * size_t(a_w) + size_t(ac)]);
  const float bv = float(b[size_t(br) * size_t(b_w) + size_t(bc)]);
  o[gid] = static_cast<O>((cv != 0.0f) ? av : bv);
}

#define instantiate_select_broadcast(name, ctype, atype, btype, otype) \
  template [[host_name("select_broadcast_" #name)]]                    \
  [[kernel]] void select_broadcast<ctype, atype, btype, otype>(        \
      const device ctype*, const device atype*, const device btype*,   \
      device otype*,                                                   \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, uint);

instantiate_select_broadcast(f32_f32_f32_f32, float, float, float, float)
instantiate_select_broadcast(f32_bf16_bf16_bf16, float, bfloat, bfloat, bfloat)
instantiate_select_broadcast(bf16_bf16_bf16_bf16, bfloat, bfloat, bfloat, bfloat)
instantiate_select_broadcast(f32_f16_f16_f16, float, half, half, half)
instantiate_select_broadcast(f16_f16_f16_f16, half, half, half, half)
instantiate_select_broadcast(f32_f32_bf16_f32, float, float, bfloat, float)
instantiate_select_broadcast(f32_bf16_f32_f32, float, bfloat, float, float)
instantiate_select_broadcast(f32_f32_f16_f32, float, float, half, float)
instantiate_select_broadcast(f32_f16_f32_f32, float, half, float, float)
instantiate_select_broadcast(bf16_f32_f32_f32, bfloat, float, float, float)

// op_code: 0=Sum, 1=Max, 2=Min
// axis_kind: 0=Row, 1=Head(param), 2=Stride(param)
template <typename T, typename O>
[[kernel]] void reduce_axis(
    const device T* x               [[buffer(0)]],
    device O* o                     [[buffer(1)]],
    const constant uint& in_w       [[buffer(2)]],
    const constant uint& out_w      [[buffer(3)]],
    const constant uint& total      [[buffer(4)]],
    const constant uint& op_code    [[buffer(5)]],
    const constant uint& axis_kind  [[buffer(6)]],
    const constant uint& axis_param [[buffer(7)]],
    uint gid                        [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint row = gid / out_w;
  const uint oc = gid % out_w;
  const size_t base = size_t(row) * size_t(in_w);
  float acc = (op_code == 0u) ? 0.0f : ((op_code == 1u) ? -INFINITY : INFINITY);
  if (axis_kind == 0u) {
    for (uint c = 0u; c < in_w; ++c) {
      const float v = float(x[base + size_t(c)]);
      if (op_code == 0u) acc += v;
      else if (op_code == 1u) acc = fmax(acc, v);
      else acc = fmin(acc, v);
    }
  } else if (axis_kind == 1u) {
    const uint start = oc * axis_param;
    for (uint k = 0u; k < axis_param; ++k) {
      const float v = float(x[base + size_t(start + k)]);
      if (op_code == 0u) acc += v;
      else if (op_code == 1u) acc = fmax(acc, v);
      else acc = fmin(acc, v);
    }
  } else {
    const uint lanes = in_w / axis_param;
    for (uint m = 0u; m < lanes; ++m) {
      const float v = float(x[base + size_t(m * axis_param + oc)]);
      if (op_code == 0u) acc += v;
      else if (op_code == 1u) acc = fmax(acc, v);
      else acc = fmin(acc, v);
    }
  }
  o[gid] = static_cast<O>(acc);
}

#define instantiate_reduce_axis(name, itype, otype)                    \
  template [[host_name("reduce_axis_" #name)]]                         \
  [[kernel]] void reduce_axis<itype, otype>(                           \
      const device itype*, device otype*,                              \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant uint&, const constant uint&, const constant uint&, \
      uint);

instantiate_reduce_axis(float32, float, float)
instantiate_reduce_axis(bfloat16, bfloat, float)
instantiate_reduce_axis(float16, half, float)
instantiate_reduce_axis(bfloat16_bf16, bfloat, bfloat)

template <typename T>
[[kernel]] void iota(
    device T* o                   [[buffer(0)]],
    const constant uint& width    [[buffer(1)]],
    const constant uint& total    [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]) {
  if (gid >= total) return;
  o[gid] = static_cast<T>(float(gid % width));
}

#define instantiate_iota(name, otype)                                  \
  template [[host_name("iota_" #name)]]                                \
  [[kernel]] void iota<otype>(                                         \
      device otype*, const constant uint&, const constant uint&, uint);

instantiate_iota(float32, float)
instantiate_iota(bfloat16, bfloat)
instantiate_iota(float16, half)

template <typename X, typename A, typename O>
[[kernel]] void peer_gather(
    const device X* x             [[buffer(0)]],
    const device A* at            [[buffer(1)]],
    device O* o                   [[buffer(2)]],
    const constant uint& in_w     [[buffer(3)]],
    const constant uint& out_w    [[buffer(4)]],
    const constant uint& total    [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]]) {
  if (gid >= total) return;
  const uint row = gid / out_w;
  const float raw = float(at[gid]);
  const float max_idx = float(in_w - 1u);
  const float clamped_f = fmin(fmax(raw, 0.0f), max_idx);
  const uint idx = min(uint(clamped_f), in_w - 1u);
  o[gid] = static_cast<O>(x[size_t(row) * size_t(in_w) + size_t(idx)]);
}

#define instantiate_peer_gather(name, xtype, atype, otype)             \
  template [[host_name("peer_gather_" #name)]]                         \
  [[kernel]] void peer_gather<xtype, atype, otype>(                    \
      const device xtype*, const device atype*, device otype*,         \
      const constant uint&, const constant uint&, const constant uint&, \
      uint);

instantiate_peer_gather(f32_f32_f32, float, float, float)
instantiate_peer_gather(bf16_f32_bf16, bfloat, float, bfloat)
instantiate_peer_gather(bf16_bf16_bf16, bfloat, bfloat, bfloat)
instantiate_peer_gather(f16_f32_f16, half, float, half)
