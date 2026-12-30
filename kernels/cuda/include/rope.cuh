#pragma once

#include "prim/device.cuh"

namespace pie {

// A head's pair turned: widened, turned in f32, each half rounded once.
template <class T>
__device__ __forceinline__ void rotate_pair(
    T* h_ptr, int half, int dim_pair, float cos_v, float sin_v)
{
    const float a = Elem<T>::to_f32(h_ptr[dim_pair]);
    const float b = Elem<T>::to_f32(h_ptr[dim_pair + half]);
    h_ptr[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
    h_ptr[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
}

template <class T>
__device__ __forceinline__ void rotate_pair_interleaved(
    T* h_ptr, int dim_pair, float cos_v, float sin_v)
{
    const float a = Elem<T>::to_f32(h_ptr[2 * dim_pair]);
    const float b = Elem<T>::to_f32(h_ptr[2 * dim_pair + 1]);
    h_ptr[2 * dim_pair]     = Elem<T>::from_f32(a * cos_v - b * sin_v);
    h_ptr[2 * dim_pair + 1] = Elem<T>::from_f32(b * cos_v + a * sin_v);
}

__device__ __forceinline__ float yarn_original_freq(
    float base_freq, float factor,
    float low_dim, float high_dim, int dim_pair)
{
    const float denom = (high_dim == low_dim) ? (high_dim + 1e-3f - low_dim)
                                              : (high_dim - low_dim);
    float ramp = (static_cast<float>(dim_pair) - low_dim) / denom;
    if (ramp < 0.f) ramp = 0.f;
    if (ramp > 1.f) ramp = 1.f;
    return base_freq * ((1.f - ramp) + ramp / factor);
}

}
