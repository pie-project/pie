#pragma once

// Pointer-table LoRA shrink/expand and uncovered Def::Bank select/gather kernels.

#include "prim/device.hip"

namespace pie::linear {

template <class T>
__global__ void lora_project(const i32* __restrict__ routes, const T* __restrict__ x,
                             const u64* __restrict__ bank_a_ptrs, T* __restrict__ t,
                             const i32* __restrict__ segments, int segs, int in_width, int rank,
                             const u32* __restrict__ win) {
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs || static_cast<int>(blockIdx.y) >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + blockIdx.y;
    }
    const Window window{win};
    if (!window.live(row)) return;
    const long long at = window.plane(row);
    const int adapter = routes[at];
    if (adapter < 0) return;

    const T* a = reinterpret_cast<const T*>(bank_a_ptrs[adapter]);
    const T* xv = x + at * in_width;
    T* out = t + at * rank;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rank; r += gridDim.x * blockDim.x) {
        const T* arow = a + static_cast<long long>(r) * in_width;
        float acc = 0.f;
        for (int k = 0; k < in_width; ++k) acc += to_f32(arow[k]) * to_f32(xv[k]);
        out[r] = from_f32<T>(acc);
    }
}

template <class T>
__global__ void lora_combine(const i32* __restrict__ routes, const T* __restrict__ t,
                             const u64* __restrict__ bank_b_ptrs, const T* __restrict__ y_in,
                             T* __restrict__ y_out, const i32* __restrict__ segments, int segs,
                             int rank, int out_width, float scaling, const u32* __restrict__ win) {
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs || static_cast<int>(blockIdx.y) >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + blockIdx.y;
    }
    const Window window{win};
    if (!window.live(row)) return;
    const long long at = window.plane(row);
    const int adapter = routes[at];
    if (adapter < 0) return;

    const T* b = reinterpret_cast<const T*>(bank_b_ptrs[adapter]);
    const T* tv = t + at * rank;
    const T* yin = y_in + at * out_width;
    T* out = y_out + at * out_width;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width; n += gridDim.x * blockDim.x) {
        const T* brow = b + static_cast<long long>(n) * rank;
        float acc = 0.f;
        for (int r = 0; r < rank; ++r) acc += to_f32(brow[r]) * to_f32(tv[r]);
        out[n] = from_f32<T>(to_f32(yin[n]) + scaling * acc);
    }
}

template <class T>
__global__ void lora_bank_select(const i32* __restrict__ routes, const T* __restrict__ x,
                                 const u64* __restrict__ bank_ptrs, T* __restrict__ y_out,
                                 int in_width, int out_width, const u32* __restrict__ win) {
    const int row = blockIdx.y;
    const Window window{win};
    if (!window.live(row)) return;
    const long long at = window.plane(row);
    const int adapter = routes[at];
    T* out = y_out + at * out_width;
    if (adapter < 0) {
        for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width; n += gridDim.x * blockDim.x) {
            out[n] = from_f32<T>(0.f);
        }
        return;
    }
    const T* w = reinterpret_cast<const T*>(bank_ptrs[adapter]);
    const T* xv = x + at * in_width;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width; n += gridDim.x * blockDim.x) {
        const T* wrow = w + static_cast<long long>(n) * in_width;
        float acc = 0.f;
        for (int k = 0; k < in_width; ++k) acc += to_f32(wrow[k]) * to_f32(xv[k]);
        out[n] = from_f32<T>(acc);
    }
}

template <class T>
__global__ void lora_bank_gather(const i32* __restrict__ routes, const u64* __restrict__ bank_ptrs,
                                 T* __restrict__ y_out, int width, const u32* __restrict__ win) {
    const int row = blockIdx.y;
    const Window window{win};
    if (!window.live(row)) return;
    const long long at = window.plane(row);
    const int adapter = routes[at];
    T* out = y_out + at * width;
    if (adapter < 0) {
        for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < width; n += gridDim.x * blockDim.x) {
            out[n] = from_f32<T>(0.f);
        }
        return;
    }
    const T* src = reinterpret_cast<const T*>(bank_ptrs[adapter]);
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < width; n += gridDim.x * blockDim.x) {
        out[n] = src[n];
    }
}

}  // namespace pie::linear
