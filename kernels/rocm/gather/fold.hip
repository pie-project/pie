#pragma once

// Folds of consecutive row blocks (a vision tower's side x side patch
// squares, laid out block by block): averaged into one row, or set side by
// side into one wide row, and a lane's rows pooled to one. One block per
// folded row.

#include "prim/device.hip"

namespace pie::layout {

// y[o] = the mean of x[o·block .. (o+1)·block].
template <class T>
__global__ void pool_rows(const T* __restrict__ x, T* __restrict__ y, int width, int block) {
    const long long out = blockIdx.x;
    const T* src = x + out * block * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < block; ++r) acc += to_f32(src[static_cast<long long>(r) * width + i]);
        y[out * width + i] = from_f32<T>(acc / static_cast<float>(block));
    }
}

// y[o] = [x[o·block] | x[o·block + 1] | ...]: the rows are contiguous, so a
// copy of block·width elements.
template <class T>
__global__ void merge_rows(const T* __restrict__ x, T* __restrict__ y, int width, int block) {
    const long long units = static_cast<long long>(block) * width;
    const T* src = x + blockIdx.x * units;
    T* dst = y + blockIdx.x * units;
    for (long long i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

// One f32 row a lane of `x`'s rows, those `bounds` states for its seat
// (`[first, end)`): the first (pooling 0), the last (1) or the mean (2);
// zeros for a lane of none and past the `seats` it states. A lane whose
// bounds fall outside `x`'s rows reads NaN, not a pool of what is left of
// them: such bounds count rows `x` is not bound from. Block = lane, threads
// stride the columns.
template <class T>
__global__ void segment_pool(const T* __restrict__ x, const i32* __restrict__ bounds,
                             float* __restrict__ y, int width, int x_rows, int seats,
                             int pooling) {
    const long long lane = blockIdx.x;
    int lo = 0;
    int hi = 0;
    if (lane < seats) {
        lo = bounds[2 * lane];
        hi = bounds[2 * lane + 1];
    }
    const bool outside = lo < 0 || hi < lo || hi > x_rows;
    const int first = pooling == 1 ? hi - 1 : lo;
    const int end = pooling == 0 ? lo + 1 : hi;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float v = 0.f;
        if (outside) {
            v = __uint_as_float(0x7fc00000u);
        } else if (hi > lo) {
            for (int r = first; r < end; ++r) v += to_f32(x[static_cast<long long>(r) * width + c]);
            v /= static_cast<float>(end - first);
        }
        y[lane * width + c] = v;
    }
}

}  // namespace pie::layout
