#pragma once

// Clamps in place over the first `n` elements of a `width`-wide plane.

#include "prim/device.hip"
#include "elemwise/pointwise.hip"
#include "include/window.h"

namespace pie::elemwise {

// x = min(max(x, lo), hi), the bounds rounded to T first as the reference
// does: a bound between two representable values clamps to the stored one.
template <class T, class I>
__device__ __forceinline__ void clamp_rows(Live live, T* __restrict__ x, float lo, float hi, I n,
                                           int width)
{
    sweep(n, [&](I i) {
        if (live.past<long long>(i, width)) return false;
        const float l = to_f32(from_f32<T>(lo));
        const float h = to_f32(from_f32<T>(hi));
        x[i] = from_f32<T>(fminf(fmaxf(to_f32(x[i]), l), h));
        return true;
    });
}

template <class T, class I>
__global__ void clamp(T* __restrict__ x, float lo, float hi, I n, int width, FireWindow win)
{
    windowed<&clamp_rows<T, I>>(win, by_rows(x, width), lo, hi, n, width);
}

// The same with the bounds read from one-element device planes (learned
// clip ranges).
template <class T, class I>
__device__ __forceinline__ void clamp_learned_rows(Live live, T* __restrict__ x,
                                                   const T* __restrict__ lo,
                                                   const T* __restrict__ hi, I n, int width)
{
    sweep(n, [&](I i) {
        if (live.past<long long>(i, width)) return false;
        x[i] = from_f32<T>(fminf(fmaxf(to_f32(x[i]), to_f32(lo[0])), to_f32(hi[0])));
        return true;
    });
}

template <class T, class I>
__global__ void clamp_learned(T* __restrict__ x, const T* __restrict__ lo, const T* __restrict__ hi,
                              I n, int width, FireWindow win)
{
    windowed<&clamp_learned_rows<T, I>>(win, by_rows(x, width), lo, hi, n, width);
}

}  // namespace pie::elemwise
