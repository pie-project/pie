#pragma once

// wide[index[n]] = tight[n] for the live rows whose index is not negative:
// a tower's rows placed into the token rows they stand for. One block per
// row.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::layout {

template <class U>
__device__ __forceinline__ void scatter_live_row(Live live, const U* __restrict__ tight,
                                                 U* __restrict__ wide,
                                                 const i32* __restrict__ index, int units)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const i32 at = index[row];
    if (at < 0) return;
    const U* src = tight + row * units;
    U* dst = wide + static_cast<long long>(at) * units;
    for (int i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

template <class U>
__global__ void scatter_live_rows(const U* __restrict__ tight, U* __restrict__ wide,
                                  const i32* __restrict__ index, int units, FireWindow win)
{
    windowed<&scatter_live_row<U>>(win, by_rows(tight, units), wide, by_rows(index, 1), units);
}

}  // namespace pie::layout
