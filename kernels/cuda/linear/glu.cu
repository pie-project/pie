#include "linear/codec.cuh"
#include "linear/act_quant.cuh"
#include "prim/device.cuh"
#include "window.cuh"

namespace pie::linear {

// `gelu_tanh(x)` (`RELU2` false) or `relu(x)^2`, element for element.
template <class T, bool RELU2>
__device__ __forceinline__ void act_rows(
    Live live, const T* __restrict__ x, T* __restrict__ y, i64 n, i32 width, i32 fan) {
    const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (live.past<i64>(idx, static_cast<i64>(fan) * width)) return;

    constexpr float c = 0.7978845608028654f;
    const float g = Elem<T>::to_f32(x[idx]);
    if constexpr (RELU2) {
        const float r = fmaxf(g, 0.f);
        y[idx] = Elem<T>::from_f32(r * r);
    } else {
        y[idx] = Elem<T>::from_f32(
            0.5f * g * (1.f + tanhf(c * (g + 0.044715f * g * g * g))));
    }
}

template <class T, bool RELU2>
__global__ void act(
        const T* __restrict__ x, T* __restrict__ y, i64 n, i32 width, i32 fan, FireWindow win) {
    windowed<&act_rows<T, RELU2>>(
        win, by_rows(x, 1ull * fan * width), by_rows(y, 1ull * fan * width), n, width, fan);
}

template <bool GateSecond>
__device__ __forceinline__ i32 gate_offset(i32 i, i32 I) {
    return GateSecond ? I + i : i;
}

template <bool GateSecond>
__device__ __forceinline__ i32 up_offset(i32 i, i32 I) {
    return GateSecond ? i : I + i;
}

template <class T, bool GateSecond>
__device__ __forceinline__ void swiglu_body(
    Live live, const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan) {
    const i32 n = blockIdx.x;

    if (live.past(n, fan)) return;

    const i32 i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= I) return;

    const long long row = static_cast<long long>(n) * I;
    const long long packed_row = row * 2;
    const float g = Elem<T>::to_f32(packed[packed_row + gate_offset<GateSecond>(i, I)]);
    const float u = Elem<T>::to_f32(packed[packed_row + up_offset<GateSecond>(i, I)]);
    const float silu = g / (1.f + __expf(-g));
    y[row + i] = Elem<T>::from_f32(silu * u);
}

template <class T>
__global__ void swiglu(
        const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan, FireWindow win) {
    windowed<&swiglu_body<T, false>>(
        win, by_rows(packed, 2ull * fan * I), by_rows(y, 1ull * fan * I), I, fan);
}

// `swiglu` eight columns a thread, read and written 16 bytes at a time:
// the same value for every element.
template <class T>
__device__ __forceinline__ void swiglu_vec8_rows(Live live, const T* __restrict__ packed,
                                                 T* __restrict__ y, i32 I, i32 fan) {
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const u32 n = blockIdx.x;
    if (live.past<u32>(n, fan)) return;
    const i32 i0 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (i0 >= I) return;
    const long long row = static_cast<long long>(n) * I;
    const long long packed_row = row * 2;
    const uint4 gw = *reinterpret_cast<const uint4*>(packed + packed_row + i0);
    const uint4 uw = *reinterpret_cast<const uint4*>(packed + packed_row + I + i0);
    const T* g8 = reinterpret_cast<const T*>(&gw);
    const T* u8 = reinterpret_cast<const T*>(&uw);
    uint4 out;
    T* o8 = reinterpret_cast<T*>(&out);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = Elem<T>::to_f32(g8[k]);
        const float u = Elem<T>::to_f32(u8[k]);
        const float silu = g / (1.f + __expf(-g));
        o8[k] = Elem<T>::from_f32(silu * u);
    }
    *reinterpret_cast<uint4*>(y + row + i0) = out;
}

template <class T>
__global__ void swiglu_vec8(const T* __restrict__ packed, T* __restrict__ y, i32 I, i32 fan,
                            FireWindow win) {
    const unsigned long long row = static_cast<unsigned long long>(fan) * I;
    windowed<&swiglu_vec8_rows<T>>(win, by_rows(packed, 2 * row), by_rows(y, row), I, fan);
}

}
