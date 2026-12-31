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

__device__ __forceinline__ void gate_sigmoid_mul_rows(
    Live live, bf16* __restrict__ x, const bf16* __restrict__ gate, i64 n, i32 width, i32 fan) {
    const long long lands = live.past<i64>(n, static_cast<i64>(fan) * width) ? static_cast<i64>(live.rows_or(0u)) * fan * width : n;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const long long first = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const usize ends = reinterpret_cast<usize>(x) | reinterpret_cast<usize>(gate);
    if (width % 4 == 0 && (ends & (4 * sizeof(bf16) - 1)) == 0) {
        for (long long p = first; p < lands / 4; p += stride) {
            GatePack<bf16> v = reinterpret_cast<GatePack<bf16>*>(x)[p];
            const GatePack<bf16> g = reinterpret_cast<const GatePack<bf16>*>(gate)[p];
#pragma unroll
            for (int e = 0; e < 4; ++e) v.v[e] = from_f32<bf16>(to_f32(v.v[e]) * sigmoid(to_f32(g.v[e])));
            reinterpret_cast<GatePack<bf16>*>(x)[p] = v;
        }
        return;
    }
    for (long long i = first; i < lands; i += stride) x[i] = from_f32<bf16>(to_f32(x[i]) * sigmoid(to_f32(gate[i])));
}

__global__ void gate_sigmoid_mul(
        bf16* __restrict__ x, const bf16* __restrict__ gate, i64 n, i32 width, i32 fan,
        FireWindow win) {
    windowed<&gate_sigmoid_mul_rows>(
        win, by_rows(x, 1ull * fan * width), by_rows(gate, 1ull * fan * width), n, width, fan);
}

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

// y = gelu_tanh(gate) · up, over separate gate and up planes.
template <class T, class I>
__device__ __forceinline__ void mlp_geglu_tanh_rows(
    Live live, const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n,
    i32 width, i32 fan) {
    sweep(n, [&](I i) {
        const long long at = flat_at(live, i, width, fan);
        if (at < 0) return false;
        y[at] = from_f32<T>(gelu_tanh(to_f32(gate[at])) * to_f32(up[at]));
        return true;
    });
}

template <class T, class I>
__global__ void mlp_geglu_tanh(
        const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n, i32 width,
        i32 fan, FireWindow win) {
    windowed<&mlp_geglu_tanh_rows<T, I>>(
        win, by_rows(gate, 1ull * fan * width), by_rows(up, 1ull * fan * width),
        by_rows(y, 1ull * fan * width), n, width, fan);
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

// The packed launches below share mlp_swiglu's grid, (rows, ⌈I / block⌉):
// `row` is the launch's row and `i` the element.
template <class F>
__device__ __forceinline__ void packed_each(Live live, i32 I, i32 fan, F&& f) {
    if (live.past<u32>(blockIdx.x, fan)) return;
    const i32 i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= I) return;
    f(blockIdx.x, i);
}

// y = gelu_tanh(gate) · up over a packed [gate | up] row.
template <class T>
__device__ __forceinline__ void mlp_geglu_tanh_packed_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan) {
    packed_each(live, I, fan, [&](long long row, i32 i) {
        const float g = to_f32(packed[row * 2 * I + i]);
        const float u = to_f32(packed[row * 2 * I + I + i]);
        y[row * I + i] = from_f32<T>(gelu_tanh(g) * u);
    });
}

template <class T>
__global__ void mlp_geglu_tanh_packed(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan, FireWindow win) {
    windowed<&mlp_geglu_tanh_packed_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, fan);
}

// The same over 16-byte packs of eight, for an `I` that is a multiple of 8
// and 16-byte aligned planes. Grid: (rows, ⌈I / (8 · block)⌉).
template <class T>
__device__ __forceinline__ void mlp_geglu_tanh_packed_vec8_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan) {
    if (live.past<long long>(blockIdx.x, fan)) return;
    const i32 k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= I / 8) return;
    const long long row = blockIdx.x;
    const Pack8<T> g = reinterpret_cast<const Pack8<T>*>(packed + row * 2 * I)[k];
    const Pack8<T> u = reinterpret_cast<const Pack8<T>*>(packed + row * 2 * I + I)[k];
    Pack8<T> out;
#pragma unroll
    for (int e = 0; e < 8; ++e) out.v[e] = from_f32<T>(gelu_tanh(to_f32(g.v[e])) * to_f32(u.v[e]));
    reinterpret_cast<Pack8<T>*>(y + row * I)[k] = out;
}

template <class T>
__global__ void mlp_geglu_tanh_packed_vec8(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan, FireWindow win) {
    windowed<&mlp_geglu_tanh_packed_vec8_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, fan);
}

// y = β·tanh(g/β)·sigmoid(g) · u, the up half capped to β'·tanh(u/β') when
// β' (`linear_beta`) is positive.
template <class T>
__device__ __forceinline__ void mlp_situ_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, float beta,
    float linear_beta, i32 fan) {
    packed_each(live, I, fan, [&](long long row, i32 i) {
        const float g = to_f32(packed[row * 2 * I + i]);
        float u = to_f32(packed[row * 2 * I + I + i]);
        const float s = beta * tanhf(g / beta) / (1.f + __expf(-g));
        if (linear_beta > 0.f) u = linear_beta * tanhf(u / linear_beta);
        y[row * I + i] = from_f32<T>(s * u);
    });
}

template <class T>
__global__ void mlp_situ(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, float beta, float linear_beta,
        i32 fan, FireWindow win) {
    windowed<&mlp_situ_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, beta, linear_beta, fan);
}

// The clamped swiglu: the gate capped above at `limit`, the up half to
// [−limit, limit], then silu(g) · u.
template <class T>
__device__ __forceinline__ void mlp_swiglu_clamp_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, float limit, i32 fan) {
    packed_each(live, I, fan, [&](long long row, i32 i) {
        const float g = fminf(to_f32(packed[row * 2 * I + i]), limit);
        const float u = fminf(fmaxf(to_f32(packed[row * 2 * I + I + i]), -limit), limit);
        y[row * I + i] = from_f32<T>(g / (1.f + expf(-g)) * u);
    });
}

template <class T>
__global__ void mlp_swiglu_clamp(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, float limit, i32 fan, FireWindow win) {
    windowed<&mlp_swiglu_clamp_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, limit, fan);
}

// `mlp_swiglu_clamp` over VEC elements of a row a lane (8: one 16-byte
// pack, the row a whole number of them), of a gate and an up plane held
// apart, or of packed rows (`PACKED`: row r's `width` gate columns at 2 r
// width, its up columns after them); under `ROUTED` each row times its
// route's weight before it rounds. `n` counts the lanes' runs.
template <class T, bool PACKED, bool ROUTED, int VEC, class I>
__device__ __forceinline__ void mlp_swiglu_clamp_lanes_rows(
    Live live, const T* __restrict__ gate, const T* __restrict__ up,
    const float* __restrict__ weights, T* __restrict__ y, I n, i32 width, float limit, i32 fan) {
    sweep(n, [&](I i) {
        const I r = i * VEC / static_cast<I>(width);
        const i32 col = static_cast<i32>(i * VEC - r * width);
        if (live.past<long long>(r, fan)) return false;
        const long long row = r;
        const T* g = gate + (PACKED ? row * 2 * width : row * width) + col;
        const T* u = PACKED ? g + width : up + row * width + col;
        const float w = ROUTED ? weights[row] : 1.f;
        auto one = [&](T gv, T uv) {
            const float a = fminf(to_f32(gv), limit);
            const float b = fminf(fmaxf(to_f32(uv), -limit), limit);
            float s = a / (1.f + expf(-a)) * b;
            if constexpr (ROUTED) s *= w;
            return from_f32<T>(s);
        };
        if constexpr (VEC == 8) {
            const Pack8<T> gp = *reinterpret_cast<const Pack8<T>*>(g);
            const Pack8<T> up8 = *reinterpret_cast<const Pack8<T>*>(u);
            Pack8<T> o;
#pragma unroll
            for (int e = 0; e < 8; ++e) o.v[e] = one(gp.v[e], up8.v[e]);
            *reinterpret_cast<Pack8<T>*>(y + row * width + col) = o;
        } else {
            y[row * width + col] = one(*g, *u);
        }
        return true;
    });
}

template <class T, bool PACKED, bool ROUTED, int VEC, class I>
__global__ void mlp_swiglu_clamp_lanes(
        const T* __restrict__ gate, const T* __restrict__ up, const float* __restrict__ weights,
        T* __restrict__ y, I n, i32 width, float limit, i32 fan, FireWindow win) {
    windowed<&mlp_swiglu_clamp_lanes_rows<T, PACKED, ROUTED, VEC, I>>(
        win, by_rows(gate, (PACKED ? 2ull : 1ull) * fan * width), by_rows(up, 1ull * fan * width),
        by_rows(weights, fan), by_rows(y, 1ull * fan * width), n, width, limit, fan);
}

// As mlp_swiglu_clamp, with the gate's sigmoid sharpened by `alpha` and the
// up half shifted by one: (u + 1) · g·sigmoid(α·g).
template <class T>
__device__ __forceinline__ void mlp_swiglu_clamp_alpha_rows(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, float limit, float alpha,
    i32 fan) {
    packed_each(live, I, fan, [&](long long row, i32 i) {
        const float g = fminf(to_f32(packed[row * 2 * I + i]), limit);
        const float u = fminf(fmaxf(to_f32(packed[row * 2 * I + I + i]), -limit), limit);
        y[row * I + i] = from_f32<T>((u + 1.f) * (g / (1.f + expf(-alpha * g))));
    });
}

template <class T>
__global__ void mlp_swiglu_clamp_alpha(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, float limit, float alpha, i32 fan,
        FireWindow win) {
    windowed<&mlp_swiglu_clamp_alpha_rows<T>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, limit, alpha, fan);
}

// mlp_swiglu_clamp_alpha over a gate and an up plane held apart.
template <class T, class I>
__device__ __forceinline__ void mlp_swiglu_clamp_alpha_split_rows(
    Live live, const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n,
    i32 width, float limit, float alpha, i32 fan) {
    sweep(n, [&](I i) {
        const long long at = flat_at(live, i, width, fan);
        if (at < 0) return false;
        const float g = fminf(to_f32(gate[at]), limit);
        const float u = fminf(fmaxf(to_f32(up[at]), -limit), limit);
        y[at] = from_f32<T>((u + 1.f) * (g / (1.f + expf(-alpha * g))));
        return true;
    });
}

template <class T, class I>
__global__ void mlp_swiglu_clamp_alpha_split(
        const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n, i32 width,
        float limit, float alpha, i32 fan, FireWindow win) {
    windowed<&mlp_swiglu_clamp_alpha_split_rows<T, I>>(
        win, by_rows(gate, 1ull * fan * width), by_rows(up, 1ull * fan * width),
        by_rows(y, 1ull * fan * width), n, width, limit, alpha, fan);
}

// mlp_situ over a gate and an up plane held apart.
template <class T, class I>
__device__ __forceinline__ void mlp_situ_split_rows(
    Live live, const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n,
    i32 width, float beta, float linear_beta, i32 fan) {
    sweep(n, [&](I i) {
        const long long at = flat_at(live, i, width, fan);
        if (at < 0) return false;
        const float g = to_f32(gate[at]);
        float u = to_f32(up[at]);
        const float s = beta * tanhf(g / beta) / (1.f + __expf(-g));
        if (linear_beta > 0.f) u = linear_beta * tanhf(u / linear_beta);
        y[at] = from_f32<T>(s * u);
        return true;
    });
}

template <class T, class I>
__global__ void mlp_situ_split(
        const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ y, I n, i32 width,
        float beta, float linear_beta, i32 fan, FireWindow win) {
    windowed<&mlp_situ_split_rows<T, I>>(
        win, by_rows(gate, 1ull * fan * width), by_rows(up, 1ull * fan * width),
        by_rows(y, 1ull * fan * width), n, width, beta, linear_beta, fan);
}

// ---------------------------------------------------------------- MoE --

// y = routed + shared · sigmoid(gate[row · stride]): the shared expert
// folded in behind its scalar gate. Grid (rows, ⌈H / block⌉).
template <class T>
__device__ __forceinline__ void moe_sigmoid_gate_add_rows(
    Live live, T* __restrict__ out, const T* __restrict__ sum, const T* __restrict__ x,
    const T* __restrict__ scalar_gate, i32 H, i32 stride) {
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const i32 h = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= H) return;
    const float s = sigmoid(to_f32(scalar_gate[row * stride]));
    const long long i = row * H + h;
    out[i] = from_f32<T>(to_f32(sum[i]) + to_f32(x[i]) * s);
}

template <class T>
__global__ void moe_sigmoid_gate_add(
        T* __restrict__ out, const T* __restrict__ sum, const T* __restrict__ x,
        const T* __restrict__ scalar_gate, i32 H, i32 stride, FireWindow win) {
    windowed<&moe_sigmoid_gate_add_rows<T>>(
        win, by_rows(out, H), by_rows(sum, H), by_rows(x, H), by_rows(scalar_gate, stride), H,
        stride);
}

}  // namespace pie::linear

// ---------------------------------------------------------------------------
// Per-head sigmoid gate.
// ---------------------------------------------------------------------------

namespace pie::linear {

// x *= scale · sigmoid(gate[head]): one logit per `head_dim`-wide head, the
// gate plane `heads` wide. One block per row.
__device__ __forceinline__ void gate_sigmoid_mul_heads_rows(
    Live live, bf16* __restrict__ x, const bf16* __restrict__ gate, i32 heads, i32 head_dim,
    float scale) {
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const i32 width = heads * head_dim;
    bf16* xr = x + row * width;
    const bf16* gr = gate + row * heads;
    for (i32 i = threadIdx.x; i < width; i += blockDim.x) {
        const float s = scale / (1.f + __expf(-to_f32(gr[i / head_dim])));
        xr[i] = from_f32<bf16>(to_f32(xr[i]) * s);
    }
}

__global__ void gate_sigmoid_mul_heads(
        bf16* __restrict__ x, const bf16* __restrict__ gate, i32 heads, i32 head_dim, float scale,
        FireWindow win) {
    windowed<&gate_sigmoid_mul_heads_rows>(
        win, by_rows(x, 1ull * heads * head_dim), by_rows(gate, heads), heads, head_dim, scale);
}

}  // namespace pie::linear
