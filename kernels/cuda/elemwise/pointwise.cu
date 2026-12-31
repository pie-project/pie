#include "prim/device.cuh"
#include "window.cuh"

namespace pie::elemwise {

template <class T>
__device__ __forceinline__ void residual_add_rows(Live live, T* __restrict__ y,
                                                  const T* __restrict__ x, usize n, int width) {
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;
    y[i] = Elem<T>::from_f32(Elem<T>::to_f32(y[i]) + Elem<T>::to_f32(x[i]));
}

template <class T>
__global__ void residual_add(T* __restrict__ y, const T* __restrict__ x, usize n,
                             int width, FireWindow win) {
    windowed<&residual_add_rows<T>>(win, by_rows(y, width), by_rows(x, width), n, width);
}

// Eight bf16 lanes a thread, rows of whole 16-byte groups (`width8` a row).
__device__ __forceinline__ void residual_add_vec8_rows(Live live, float4* __restrict__ y,
                                                       const float4* __restrict__ x, usize n8,
                                                       int width8) {
    // A programmatic dependent (`kernel.pdl`) touches nothing a producer
    // writes until it is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8 || live.past<usize>(i, width8)) return;
    float4 a = y[i];
    const float4 b = x[i];
    bf16x2* ah = reinterpret_cast<bf16x2*>(&a);
    const bf16x2* bh = reinterpret_cast<const bf16x2*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fa = bf16x2_to_f32(ah[j]);
        const float2 fb = bf16x2_to_f32(bh[j]);
        ah[j] = f32_to_bf16x2(fa.x + fb.x, fa.y + fb.y);
    }
    y[i] = a;
}

__global__ void residual_add_vec8(bf16* __restrict__ y, const bf16* __restrict__ x, usize n8,
                                  int width8, FireWindow win) {
    windowed<&residual_add_vec8_rows>(win, by_rows(reinterpret_cast<float4*>(y), width8),
                                      by_rows(reinterpret_cast<const float4*>(x), width8), n8,
                                      width8);
}

// `o = x * s[0]`: a row block scaled by one scalar the device holds (a
// layer's scalar weight), eight bf16 lanes a thread, in f32 as the reference
// floor computes it.
template <class TS>
__device__ __forceinline__ void scale_scalar_vec8_rows(Live live, const float4* __restrict__ x,
                                                       const TS* __restrict__ s,
                                                       float4* __restrict__ o, usize n8,
                                                       int width8) {
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8 || live.past<usize>(i, width8)) return;
    const float k = Elem<TS>::to_f32(s[0]);
    float4 a = x[i];
    bf16x2* ah = reinterpret_cast<bf16x2*>(&a);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fa = bf16x2_to_f32(ah[j]);
        ah[j] = f32_to_bf16x2(fa.x * k, fa.y * k);
    }
    o[i] = a;
}

template <class TS>
__global__ void scale_scalar_vec8(const bf16* __restrict__ x, const TS* __restrict__ s,
                                  bf16* __restrict__ o, usize n8, int width8, FireWindow win) {
    windowed<&scale_scalar_vec8_rows<TS>>(win, by_rows(reinterpret_cast<const float4*>(x), width8),
                                          s, by_rows(reinterpret_cast<float4*>(o), width8), n8,
                                          width8);
}

// `o = x * s[0]` one element a thread, for rows that are not whole 16-byte groups.
template <class T, class TS>
__device__ __forceinline__ void scale_scalar_rows(Live live, const T* __restrict__ x,
                                                  const TS* __restrict__ s, T* __restrict__ o,
                                                  usize n, int width) {
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;
    o[i] = Elem<T>::from_f32(Elem<T>::to_f32(x[i]) * Elem<TS>::to_f32(s[0]));
}

template <class T, class TS>
__global__ void scale_scalar(const T* __restrict__ x, const TS* __restrict__ s, T* __restrict__ o,
                             usize n, int width, FireWindow win) {
    windowed<&scale_scalar_rows<T, TS>>(win, by_rows(x, width), s, by_rows(o, width), n, width);
}

template <class T, class TB>
__device__ __forceinline__ void add_bias_rows(Live live, T* __restrict__ out,
                                              const TB* __restrict__ bias, int dim)
{
    if (live.past<u32>(blockIdx.x)) return;
    T* row = out + static_cast<long long>(blockIdx.x) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = Elem<T>::to_f32(row[d]) + Elem<TB>::to_f32(bias[d]);
        row[d] = Elem<T>::from_f32(v);
    }
}

template <class T, class TB = T>
__global__ void add_bias(T* __restrict__ out, const TB* __restrict__ bias, int dim, FireWindow win)
{
    windowed<&add_bias_rows<T, TB>>(win, by_rows(out, dim), bias, dim);
}

constexpr int kBinAdd = 0;
constexpr int kBinMul = 1;
constexpr int kBinDiv = 2;
constexpr int kBinMod = 3;

template <class T, int OP>
__device__ __forceinline__ void binary_rows(Live live, const T* __restrict__ x,
                                            const T* __restrict__ y, T* __restrict__ o, i64 n,
                                            i32 width)
{
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<i64>(i, width)) return;

    const float a = Elem<T>::to_f32(x[i]);
    const float b = Elem<T>::to_f32(y[i]);
    float r;
    if (OP == kBinAdd) r = a + b;
    else if (OP == kBinMul) r = a * b;
    else if (OP == kBinDiv) r = a / b;
    else r = a - b * floorf(a / b);
    o[i] = Elem<T>::from_f32(r);
}

template <class T, int OP>
__global__ void binary(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ o, i64 n,
                       i32 width, FireWindow win)
{
    windowed<&binary_rows<T, OP>>(win, by_rows(x, width), by_rows(y, width), by_rows(o, width), n,
                                  width);
}

constexpr int kActSilu = 0;
constexpr int kActTanh = 1;
constexpr int kActSqrt = 2;
constexpr int kActGelu = 3;

template <class T, int ACT>
__device__ __forceinline__ void activation_rows(Live live, const T* __restrict__ x,
                                                T* __restrict__ o, i64 n, i32 width)
{
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<i64>(i, width)) return;

    const float v = Elem<T>::to_f32(x[i]);

    o[i] = Elem<T>::from_f32(
        ACT == kActSilu   ? v / (1.f + __expf(-v))
        : ACT == kActTanh ? tanhf(v)
        : ACT == kActGelu ? 0.5f * v * (1.f + erff(v * 0.70710678118654752f))
                          : sqrtf(v));
}

template <class T, int ACT>
__global__ void activation(const T* __restrict__ x, T* __restrict__ o, i64 n, i32 width,
                           FireWindow win)
{
    windowed<&activation_rows<T, ACT>>(win, by_rows(x, width), by_rows(o, width), n, width);
}

// SnakeBeta in place, `x + sin²(x·e^alpha) / (e^beta + 1e-9)`; `alpha` and
// `beta` are f32 logs, one a channel of the `width`-wide rows.
template <class T>
__device__ __forceinline__ void snake_rows(Live live, T* __restrict__ x,
                                           const float* __restrict__ alpha,
                                           const float* __restrict__ beta, usize n, int width) {
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;

    const int c = static_cast<int>(i % static_cast<usize>(width));
    const float v = Elem<T>::to_f32(x[i]);
    const float s = sinf(v * expf(alpha[c]));
    x[i] = Elem<T>::from_f32(v + s * s / (expf(beta[c]) + 1e-9f));
}

template <class T>
__global__ void snake(T* __restrict__ x, const float* __restrict__ alpha,
                      const float* __restrict__ beta, usize n, int width, FireWindow win) {
    windowed<&snake_rows<T>>(win, by_rows(x, width), alpha, beta, n, width);
}

template <class T>
__device__ __forceinline__ void clamp_rows(Live live, T* __restrict__ x, float lo, float hi,
                                           usize n, int width)
{
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;

    const float lo_r = Elem<T>::to_f32(Elem<T>::from_f32(lo));
    const float hi_r = Elem<T>::to_f32(Elem<T>::from_f32(hi));
    const float v = Elem<T>::to_f32(x[i]);
    x[i] = Elem<T>::from_f32(fminf(fmaxf(v, lo_r), hi_r));
}

template <class T>
__global__ void clamp(T* __restrict__ x, float lo, float hi, usize n, int width, FireWindow win)
{
    windowed<&clamp_rows<T>>(win, by_rows(x, width), lo, hi, n, width);
}

template <class T>
__device__ __forceinline__ void clamp_learned_rows(Live live, T* __restrict__ x,
                                                   const T* __restrict__ lo,
                                                   const T* __restrict__ hi, usize n, int width)
{
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;

    const float lo_v = Elem<T>::to_f32(lo[0]);
    const float hi_v = Elem<T>::to_f32(hi[0]);
    const float v = Elem<T>::to_f32(x[i]);
    x[i] = Elem<T>::from_f32(fminf(fmaxf(v, lo_v), hi_v));
}

template <class T>
__global__ void clamp_learned(T* __restrict__ x, const T* __restrict__ lo,
                              const T* __restrict__ hi, usize n, int width, FireWindow win)
{
    windowed<&clamp_learned_rows<T>>(win, by_rows(x, width), lo, hi, n, width);
}

}
