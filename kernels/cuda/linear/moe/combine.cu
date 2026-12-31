#include "linear/act_quant.cuh"
#include "linear/moe/table.cuh"
#include "prim/device.cuh"
#include "window.cuh"
#ifdef __CUDACC_RTC__

#include "prim/mma_sm80.cuh"
#else

#include <cuda_bf16.h>
#include <mma.h>
#endif

namespace pie::linear {

// A word's two bf16 as f32 (`lo` low).
__device__ __forceinline__ float bf16x2_lo(u32 w) { return __uint_as_float(w << 16); }

__device__ __forceinline__ float bf16x2_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }

// `grouped[pos[r]] = x[r / div]`, 16 bytes a thread, `x` read from the live
// window's first token, `per` rows a token; a dropped route lands nowhere.
__device__ __forceinline__ void route_scatter_body(
    Live live, const bf16* __restrict__ x, const i32* __restrict__ pos, bf16* __restrict__ grouped,
    int count, int k, int div, int per) {
    const long long at = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int runs = k / 8;
    if (at >= static_cast<long long>(count) * runs) return;
    const int r = static_cast<int>(at / runs);
    const int c = static_cast<int>(at % runs) * 8;
    const int o = pos[r];
    if (o < 0) return;
    *reinterpret_cast<uint4*>(grouped + static_cast<long long>(o) * k + c) =
        *reinterpret_cast<const uint4*>(x + static_cast<long long>(r / div) * k + c);
}

__global__ void route_scatter_rows(
        const bf16* __restrict__ x, const i32* __restrict__ pos, bf16* __restrict__ grouped,
        int count, int k, int div, int per, FireWindow win) {
    windowed<&route_scatter_body>(
        win, by_rows(x, 1ull * per * k), pos, grouped, count, k, div, per);
}

// As `route_scatter_rows`, each row landing as fp16 (a W4A16 MXFP4 select's
// activations: bf16 within fp16's range lands exactly).
__device__ __forceinline__ void route_scatter_body_f16(
    Live live, const bf16* __restrict__ x, const i32* __restrict__ pos,
    __half* __restrict__ grouped, int count, int k, int div, int per) {
    const long long at = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int runs = k / 8;
    if (at >= static_cast<long long>(count) * runs) return;
    const int r = static_cast<int>(at / runs);
    const int c = static_cast<int>(at % runs) * 8;
    const int o = pos[r];
    if (o < 0) return;
    const uint4 v = *reinterpret_cast<const uint4*>(x + static_cast<long long>(r / div) * k + c);
    const u32 w[4] = {v.x, v.y, v.z, v.w};
    u32 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 p = __floats2half2_rn(bf16x2_lo(w[i]), bf16x2_hi(w[i]));
        h[i] = *reinterpret_cast<const u32*>(&p);
    }
    *reinterpret_cast<uint4*>(grouped + static_cast<long long>(o) * k + c) =
        make_uint4(h[0], h[1], h[2], h[3]);
}

__global__ void route_scatter_rows_f16(
        const bf16* __restrict__ x, const i32* __restrict__ pos, __half* __restrict__ grouped,
        int count, int k, int div, int per, FireWindow win) {
    windowed<&route_scatter_body_f16>(
        win, by_rows(x, 1ull * per * k), pos, grouped, count, k, div, per);
}

template <class T>
__device__ __forceinline__ void moe_weighted_sum_rows(
    Live live, T* __restrict__ out, const T* __restrict__ src, const float* __restrict__ weights,
    int top_k, int hidden) {
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= hidden) return;

    const long long base = static_cast<long long>(n) * top_k;
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < top_k; ++k) {
        const long long r = base + k;
        const float v = Elem<T>::to_f32(src[r * hidden + h]);
        acc += weights[r] * v;
    }
    out[static_cast<long long>(n) * hidden + h] = Elem<T>::from_f32(acc);
}

template <class T>
__global__ void moe_weighted_sum(
        T* __restrict__ out, const T* __restrict__ src, const float* __restrict__ weights,
        int top_k, int hidden, FireWindow win) {
    windowed<&moe_weighted_sum_rows<T>>(
        win, by_rows(out, hidden), by_rows(src, 1ull * top_k * hidden), by_rows(weights, top_k),
        top_k, hidden);
}

// `moe_weighted_sum` eight columns a thread, 16 bytes at a time: the same
// sum, in the same order, for every element.
template <class T>
__device__ __forceinline__ void moe_weighted_sum_vec8_rows(
    Live live, T* __restrict__ out, const T* __restrict__ src, const float* __restrict__ weights,
    int top_k, int hidden) {
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int h0 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (h0 >= hidden) return;

    const long long base = static_cast<long long>(n) * top_k;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int k = 0; k < top_k; ++k) {
        const long long r = base + k;
        const uint4 w = *reinterpret_cast<const uint4*>(src + r * hidden + h0);
        const T* v8 = reinterpret_cast<const T*>(&w);
        const float wr = weights[r];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += wr * Elem<T>::to_f32(v8[i]);
    }
    uint4 o;
    T* o8 = reinterpret_cast<T*>(&o);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = Elem<T>::from_f32(acc[i]);
    *reinterpret_cast<uint4*>(out + static_cast<long long>(n) * hidden + h0) = o;
}

template <class T>
__global__ void moe_weighted_sum_vec8(
        T* __restrict__ out, const T* __restrict__ src, const float* __restrict__ weights,
        int top_k, int hidden, FireWindow win) {
    windowed<&moe_weighted_sum_vec8_rows<T>>(
        win, by_rows(out, hidden), by_rows(src, 1ull * top_k * hidden), by_rows(weights, top_k),
        top_k, hidden);
}

// Each token's weighted routed rows plus its shared row, summed in f32.
template <class T>
__device__ __forceinline__ void moe_sum_add_rows(
    Live live, T* __restrict__ out, const T* __restrict__ src, const T* __restrict__ shared,
    int top_k, int hidden) {
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= hidden) return;

    const long long base = static_cast<long long>(n) * top_k;
    float acc = 0.f;
    for (int k = 0; k < top_k; ++k) {
        acc += Elem<T>::to_f32(src[(base + k) * hidden + h]);
    }
    const long long at = static_cast<long long>(n) * hidden + h;
    out[at] = Elem<T>::from_f32(acc + Elem<T>::to_f32(shared[at]));
}

template <class T>
__global__ void moe_sum_add(
        T* __restrict__ out, const T* __restrict__ src, const T* __restrict__ shared, int top_k,
        int hidden, FireWindow win) {
    windowed<&moe_sum_add_rows<T>>(
        win, by_rows(out, hidden), by_rows(src, 1ull * top_k * hidden), by_rows(shared, hidden),
        top_k, hidden);
}

}
