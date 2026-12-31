#pragma once

// A vision tower's position-table taps for each patch, which embed_weighted
// then gathers: corners (kind 0), bilinear over its image's grid stretched onto a
// side x side table, four taps; axes (kind 1), one unit tap on the
// column into the first `side` rows and one on the row into the next
// `side`; or centres, four bilinear taps at each patch's centre, a tap off
// the table weighing nothing (kind 2) or reading its edge (kind 3). One thread per patch.

#include "prim/device.hip"

namespace pie::layout {

// The two taps of index `index` along a `size`-long axis stretched onto
// `side` table entries, or for a kind of centres sampled at its centre
// (`(index + 0.5) side / size - 0.5`, a tap off the table weighing
// nothing at kind 2), and their linear weights.
__device__ __forceinline__ void grid_axis_taps(int index, int size, int side, int kind, int (&taps)[2],
                                               float (&w)[2]) {
    const float src = kind >= 2 ? (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
                                         static_cast<float>(size) -
                                     0.5f
                               : static_cast<float>(index) * static_cast<float>(side - 1) /
                                     static_cast<float>(max(size - 1, 1));
    const float fl = floorf(src);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int raw = static_cast<int>(fl) + t;
        taps[t] = min(max(raw, 0), side - 1);
        w[t] = fmaxf(1.f - fabsf(src - fl - static_cast<float>(t)), 0.f);
        if (kind == 2 && (raw < 0 || raw > side - 1)) w[t] = 0.f;
    }
}

// positions: [patches, 3] (t, row, col); grids: [images, 3] (t, h, w);
// segments: each image's first patch, ascending.
__global__ void grid_taps(const i32* __restrict__ positions, const i32* __restrict__ grids,
                          const i32* __restrict__ segments, i32* __restrict__ ids, float* __restrict__ weights,
                          int kind, int side, int images, int patches) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= patches) return;
    const int row = positions[n * 3 + 1];
    const int col = positions[n * 3 + 2];
    if (kind == 1) {
        ids[n * 2] = min(col, side - 1);
        ids[n * 2 + 1] = side + min(row, side - 1);
        weights[n * 2] = 1.f;
        weights[n * 2 + 1] = 1.f;
        return;
    }
    // The patch's image: the last one starting at or before it. The segments
    // count the fire's patches, the first the row 0 bound.
    int lo = 0, hi = images;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (segments[mid] - segments[0] <= n) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int h_taps[2], w_taps[2];
    float h_w[2], w_w[2];
    grid_axis_taps(row, grids[lo * 3 + 1], side, kind, h_taps, h_w);
    grid_axis_taps(col, grids[lo * 3 + 2], side, kind, w_taps, w_w);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            ids[n * 4 + a * 2 + b] = h_taps[a] * side + w_taps[b];
            weights[n * 4 + a * 2 + b] = h_w[a] * w_w[b];
        }
    }
}

}  // namespace pie::layout
