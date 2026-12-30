#pragma once

// y[n] = Σₜ weights[n][t] · table[ids[n][t]]: a row interpolated from a few
// table rows (a vision tower's position table resampled to an image's
// grid). An id outside the table reads row 0. One block per row.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::layout {

template <class T>
__device__ __forceinline__ void embed_weighted_rows(Live live, const i32* __restrict__ ids,
                                                    const float* __restrict__ weights,
                                                    const T* __restrict__ table, T* __restrict__ y,
                                                    int hidden, int vocab, int taps,
                                                    const u64* __restrict__ expert_table)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const i32* row_ids = ids + row * taps;
    const float* row_w = weights + row * taps;
    T* out = y + row * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < taps; ++t) {
            const i32 id = row_ids[t];
            const int row_at = (id >= 0 && id < vocab) ? id : 0;
            const T* row_tbl = expert_table != nullptr
                ? reinterpret_cast<const T*>(expert_table[row_at])
                : (table + static_cast<long long>(row_at) * hidden);
            acc += row_w[t] * to_f32(row_tbl[i]);
        }
        out[i] = from_f32<T>(acc);
    }
}

template <class T>
__global__ void embed_weighted(const i32* __restrict__ ids, const float* __restrict__ weights,
                               const T* __restrict__ table, T* __restrict__ y, int hidden,
                               int vocab, int taps, FireWindow win,
                               const u64* __restrict__ expert_table)
{
    windowed<&embed_weighted_rows<T>>(win, by_rows(ids, taps), by_rows(weights, taps), table,
                                      by_rows(y, hidden), hidden, vocab, taps, expert_table);
}

}  // namespace pie::layout
