#pragma once

// Products over an attention's heads, each element accumulated in f32 and
// rounded once. `batched_matmul`, one within each head: `y[row, h, o] =
// Σ_i act[row, h, i] · w[h, o, i]`. `mix_heads`, across them: `y[row, o, i]
// = Σ_h act[row, h, i] · w[o, h]`. `kTransposed` where `w` lies as written
// here, else its last two axes the other way round. Grids (⌈n / block⌉,
// heads, rows) and (⌈inner / block⌉, n, rows).

#include "prim/device.hip"

namespace pie::linear {

template <class T, bool kTransposed>
__global__ void batched_matmul(const T* __restrict__ act, const T* __restrict__ w, T* __restrict__ y, int rows,
                               int heads, int inner, int n, const u32* __restrict__ win) {
    const Window window{win};
    const int row = blockIdx.z;
    if (row >= rows || !window.live(row)) return;
    const long long at = window.plane(row);
    const int h = blockIdx.y, o = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads || o >= n) return;
    const T* x = act + (at * heads + h) * inner;
    const T* by = w + static_cast<long long>(h) * n * inner + (kTransposed ? static_cast<long long>(o) * inner : o);
    const long long step = kTransposed ? 1 : n;
    float acc = 0.f;
    for (int i = 0; i < inner; ++i) acc += to_f32(x[i]) * to_f32(by[i * step]);
    y[(at * heads + h) * n + o] = from_f32<T>(acc);
}

template <class T, bool kTransposed>
__global__ void mix_heads(const T* __restrict__ act, const T* __restrict__ w, T* __restrict__ y, int rows,
                          int heads, int inner, int n, const u32* __restrict__ win) {
    const Window window{win};
    const int row = blockIdx.z;
    if (row >= rows || !window.live(row)) return;
    const long long at = window.plane(row);
    const int o = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n || i >= inner) return;
    const T* x = act + at * heads * inner + i;
    const T* by = w + (kTransposed ? static_cast<long long>(o) * heads : o);
    const long long step = kTransposed ? 1 : n;
    float acc = 0.f;
    for (int h = 0; h < heads; ++h) acc += to_f32(x[static_cast<long long>(h) * inner]) * to_f32(by[h * step]);
    y[(at * n + o) * inner + i] = from_f32<T>(acc);
}

}  // namespace pie::linear
