#pragma once

// What rides beside the attention kernels: the attention-sink rescale.
//
// An lse plane is f32 [row][head] in the log2 domain (paged.hip's
// convention): lse = m + log2(Σ 2^(s - m)), -inf for a row that saw no key.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::attn {

constexpr float kLn2 = 0.69314718055994530942f;

// V elements a thread (V divides the head width), a row's heads·head_dim / V
// threads over blockIdx.y blocks of blockDim.x: thread (t, i) owns elements
// V·i .. of row t, head V·i / head_dim.
template <class T, int V>
struct alignas(sizeof(T) * V) HeadRun {
    T v[V];
};

// `fused.sink` (`attn.poem`): each head's rows of `o` scaled by
// 1 / (1 + exp(sink - lse)) and landed in `y`, `o` itself where the arena
// lays the scaled rows in place, a plane of its own where it does not.
// Rounded once.
template <class T, class S, int V>
__device__ __forceinline__ void pie_sink_rescale_rows(
    Live live, const T* __restrict__ o, const float* __restrict__ lse, const S* __restrict__ sinks,
    T* __restrict__ y, i32 N, i32 num_q_heads, i32 head_dim) {
    const int t = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
    if (t >= N || i >= num_q_heads * head_dim / V || live.past<long long>(t)) return;
    const long long row = t;
    const int h = V * i / head_dim;

    const float lse_val = lse[row * num_q_heads + h];
    const float r = isfinite(lse_val) ? 1.f / (1.f + __expf(-(lse_val * kLn2 - static_cast<float>(sinks[h])))) : 1.f;

    HeadRun<T, V> x = reinterpret_cast<const HeadRun<T, V>*>(o + row * num_q_heads * head_dim)[i];
#pragma unroll
    for (int j = 0; j < V; ++j) x.v[j] = from_f32<T>(to_f32(x.v[j]) * r);
    reinterpret_cast<HeadRun<T, V>*>(y + row * num_q_heads * head_dim)[i] = x;
}

template <class T, class S, int V>
__global__ void pie_sink_rescale(
        const T* __restrict__ o, const float* __restrict__ lse, const S* __restrict__ sinks,
        T* __restrict__ y, i32 N, i32 num_q_heads, i32 head_dim, FireWindow win) {
    windowed<&pie_sink_rescale_rows<T, S, V>>(
        win, by_rows(o, 1ull * num_q_heads * head_dim), by_rows(lse, num_q_heads), sinks,
        by_rows(y, 1ull * num_q_heads * head_dim), N, num_q_heads, head_dim);
}

}  // namespace pie::attn
