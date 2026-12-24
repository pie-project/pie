#pragma once

// A causal conv3d's frame cache: the last `frames` frames of each lane, kept
// in a state row between fires, cut along its frame-position rows (whole rows
// of C, `rows.atoms` of them a piece). `cache_gather` lays a fire's slots out
// as `[Σ frames·plane, C]` rows, lane after lane; `cache_store` writes the
// frames the next fire reads back (this fire's last ones, topped up from the
// cache it read when the fire held fewer).

#include "prim/device.hip"
#include "prim/voxels.hip"
#include "prim/state_rows.hip"

namespace pie::conv {

using namespace ::pie::voxels;

// Where element `col` of row `local_row` of lane `l`'s frame slab lives.
template <class T>
__device__ __forceinline__ T* cache_cell(const StateRows& rows, int l, int local_row, int c, int col) {
    const int p = local_row / rows.atoms;
    return rows.piece<T>(rows.row(l), p) + static_cast<long long>(local_row - p * rows.atoms) * c + col;
}

__device__ __forceinline__ int cache_lane_of(const int* __restrict__ grid, int lanes, int frames, int row, int& base,
                                             Lane& out) {
    int at = 0;
    for (int l = 0; l < lanes; ++l) {
        const Lane g = lane_at(grid, l);
        const int rows = frames * g.plane();
        if (row < at + rows) {
            base = at;
            out = g;
            return l;
        }
        at += rows;
    }
    return -1;
}

template <class T>
__global__ __launch_bounds__(256) void cache_gather(StateRows rows, const int* __restrict__ grid,
                                                    const int* __restrict__ clip_lanes, int lane_base,
                                                    T* __restrict__ cache, int lanes, int frames, int c,
                                                    long long row_elems, long long total) {
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c);
    const int col = static_cast<int>(e - static_cast<long long>(row) * c);
    int base;
    Lane g;
    const int l = cache_lane_of(grid, lanes, frames, row, base, g);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const long long local = static_cast<long long>(row - base) * c + col;
    if (local >= row_elems) {
        cache[e] = from_f32<T>(0.f);
        return;
    }
    cache[e] = *cache_cell<const T>(rows, clip_lanes[l] - lane_base, row - base, c, col);
}

template <class T>
__device__ __forceinline__ void cache_store_impl(const T* __restrict__ x, const T* __restrict__ cache,
                                                 StateRows rows, const int* __restrict__ grid,
                                                 const int* __restrict__ clip_lanes, int lane_base, int lanes,
                                                 int frames, int c, long long row_elems, int x_base,
                                                 long long total) {
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c);
    const int col = static_cast<int>(e - static_cast<long long>(row) * c);
    int base;
    Lane g;
    const int l = cache_lane_of(grid, lanes, frames, row, base, g);
    if (l < 0) return;
    // `x_base`: the row `grid` addresses `x`'s row 0 at.
    g.off -= x_base;
    const int local_row = row - base;
    const long long local = static_cast<long long>(local_row) * c + col;
    if (local >= row_elems) return;
    const int plane = g.plane();
    const int f = local_row / plane;
    const int hw = local_row - f * plane;

    // Frame f of the stored window is the fire's frame t - frames + f, or,
    // before the fire's first, the cached frame it continues.
    const int src_t = g.t - frames + f;
    T value;
    if (src_t >= 0) {
        value = x[(static_cast<long long>(g.off) + static_cast<long long>(src_t) * plane + hw) * c + col];
    } else {
        value = cache[(static_cast<long long>(base) + static_cast<long long>(f + g.t) * plane + hw) * c + col];
    }
    *cache_cell<T>(rows, clip_lanes[l] - lane_base, local_row, c, col) = value;
}

template <class T>
__global__ __launch_bounds__(256) void cache_store(const T* __restrict__ x, const T* __restrict__ cache,
                                                   StateRows rows, const int* __restrict__ grid,
                                                   const int* __restrict__ clip_lanes, int lane_base, int lanes,
                                                   int frames, int c, long long row_elems, int x_base,
                                                   long long total) {
    cache_store_impl<T>(x, cache, rows, grid, clip_lanes, lane_base, lanes, frames, c, row_elems, x_base, total);
}

}  // namespace pie::conv

extern "C" __global__ __launch_bounds__(256) void pie_cache_store(
    const ::pie::bf16* __restrict__ x, const ::pie::bf16* __restrict__ cache,
    ::pie::StateRows rows, const int* __restrict__ grid,
    ::pie::u32 clip_lanes_lo, ::pie::u32 clip_lanes_hi, int lane_base, int lanes,
    int frames, int c, long long row_elems, int x_base, long long total) {
    const int* clip_lanes = reinterpret_cast<const int*>(
        (static_cast<::pie::u64>(clip_lanes_hi) << 32) | static_cast<::pie::u64>(clip_lanes_lo));
    ::pie::conv::cache_store_impl<::pie::bf16>(
        x, cache, rows, grid, clip_lanes, lane_base, lanes, frames, c, row_elems, x_base, total);
}
