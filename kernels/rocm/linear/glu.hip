#pragma once

// Gated activations. A packed row is [gate | up], each `I` wide; a launch
// over a window covers `fan` launch rows per stated row.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::linear {

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// x *= sigmoid(gate), elementwise over a `width`-wide plane.
// The live rows (the window's `fan`-row groups, else all `n` elements) are
// one contiguous run, swept by a grid sized to the device rather than to the
// launch's padded extent, four elements (8 bytes) a thread where the rows
// allow: the sigmoid's ALU wants more threads in flight than 16-byte packs
// leave at decode rows.
template <class T>
struct alignas(4 * sizeof(T)) GatePack {
    T v[4];
};

// y = silu(gate) · up. Grid: (rows, ⌈I / block⌉).
template <class T>
__device__ __forceinline__ void mlp_swiglu_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan) {
    if (live.past<long long>(blockIdx.x, fan)) return;
    const i32 i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= I) return;
    const long long row = blockIdx.x;
    const float g = to_f32(packed[row * 2 * I + i]);
    const float u = to_f32(packed[row * 2 * I + I + i]);
    y[row * I + i] = from_f32<T>(g * sigmoid(g) * u);
}

template <class T>
__global__ void mlp_swiglu(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan, FireWindow win) {
    windowed<&mlp_swiglu_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, fan);
}

// mlp_swiglu eight elements a thread, for an intermediate width of whole
// eights and 16-byte aligned planes. Grid: (rows, ⌈I / (8 · block)⌉).
template <class T>
__device__ __forceinline__ void mlp_swiglu_vec8_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan) {
    if (live.past<long long>(blockIdx.x, fan)) return;
    const i32 k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= I / 8) return;
    const long long row = blockIdx.x;
    const Pack8<T> g = reinterpret_cast<const Pack8<T>*>(packed + row * 2 * I)[k];
    const Pack8<T> u = reinterpret_cast<const Pack8<T>*>(packed + row * 2 * I + I)[k];
    Pack8<T> out;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float gv = to_f32(g.v[e]);
        out.v[e] = from_f32<T>(gv * sigmoid(gv) * to_f32(u.v[e]));
    }
    reinterpret_cast<Pack8<T>*>(y + row * I)[k] = out;
}

template <class T>
__global__ void mlp_swiglu_vec8(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan, FireWindow win) {
    windowed<&mlp_swiglu_vec8_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, fan);
}

// 0.5·g·(1 + tanh(√(2/π)·(g + 0.044715·g³))), the tanh form of GELU.
__device__ __forceinline__ float gelu_tanh(float g) {
    constexpr float kAlpha = 0.7978845608028654f;
    constexpr float kBeta = 0.044715f;
    return 0.5f * g * (1.f + tanhf(kAlpha * (g + kBeta * g * g * g)));
}

// The flat element `i` of a `width`-wide plane, or -1 past the live rows.
template <class I>
__device__ __forceinline__ long long flat_at(Live live, I i, i32 width, i32 fan) {
    const I row = i / static_cast<I>(width);
    if (live.past<I>(row, fan)) return -1;
    return i;
}

// y = gelu_tanh(x), or relu(x)² under RELU2.
template <class T, bool RELU2, class I>
__device__ __forceinline__ void mlp_act_rows(
    Live live, const T* __restrict__ x, T* __restrict__ y, I n, i32 width, i32 fan) {
    sweep(n, [&](I i) {
        const long long at = flat_at(live, i, width, fan);
        if (at < 0) return false;
        const float v = to_f32(x[at]);
        const float r = fmaxf(v, 0.f);
        y[at] = from_f32<T>(RELU2 ? r * r : gelu_tanh(v));
        return true;
    });
}

template <class T, bool RELU2, class I>
__global__ void mlp_act(
        const T* __restrict__ x, T* __restrict__ y, I n, i32 width, i32 fan, FireWindow win) {
    windowed<&mlp_act_rows<T, RELU2, I>>(
        win, by_rows(x, 1ull * fan * width), by_rows(y, 1ull * fan * width), n, width, fan);
}

}  // namespace pie::linear
