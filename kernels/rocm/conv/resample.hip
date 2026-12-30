#pragma once

// The voxel reshapes, one thread an output element: nearest upsampling, the
// pixel (un)shuffle between space-time blocks and channels, and avg-down
// (unshuffle, then a mean over `group` adjacent channels), the max of a box,
// a frame's plane resized bilinearly, and its tiling into windows and back.

#include "prim/device.hip"
#include "prim/voxels.hip"

namespace pie::conv {

using namespace ::pie::voxels;

// `x_base` / `y_base`: the rows the fire-wide grids address `x`'s and `y`'s row 0 at.

template <class T>
__global__ __launch_bounds__(256) void upsample_nearest(const T* __restrict__ x, const int* __restrict__ grid,
                                                        T* __restrict__ y, const int* __restrict__ o_grid, int c,
                                                        int lanes, int ft, int fh, int fw, int keep_first,
                                                        int x_base, int y_base, long long total) {
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c) + y_base;
    const int col = static_cast<int>(e % c);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    const Voxel o = unravel(og, row - og.off);
    const int ti = keep_first ? (o.t == 0 ? 0 : (o.t - 1) / ft + 1) : o.t / ft;
    const int src = ravel(ig, ti, o.h / fh, o.w / fw) - x_base;
    y[e] = x[static_cast<long long>(src) * c + col];
}

template <class T>
__global__ __launch_bounds__(256) void pixel_shuffle(const T* __restrict__ x, const int* __restrict__ grid,
                                                     T* __restrict__ y, const int* __restrict__ o_grid, int c,
                                                     int lanes, int r1, int r2, int r3, int trim_t,
                                                     int x_base, int y_base, long long total) {
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c) + y_base;
    const int col = static_cast<int>(e % c);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    const Voxel o = unravel(og, row - og.off);
    const int ot = o.t + trim_t;
    const int src = ravel(ig, ot / r1, o.h / r2, o.w / r3) - x_base;
    const int block = ((ot % r1) * r2 + (o.h % r2)) * r3 + (o.w % r3);
    const int c_in = c * (r1 * r2 * r3);
    y[e] = x[static_cast<long long>(src) * c_in + col * (r1 * r2 * r3) + block];
}

template <class T>
__global__ __launch_bounds__(256) void pixel_unshuffle(const T* __restrict__ x, const int* __restrict__ grid,
                                                       T* __restrict__ y, const int* __restrict__ o_grid, int c,
                                                       int lanes, int r1, int r2, int r3, int x_base, int y_base,
                                                       long long total) {
    const int r = r1 * r2 * r3;
    const int c_out = c * r;
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c_out) + y_base;
    const int col = static_cast<int>(e % c_out);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    const Voxel o = unravel(og, row - og.off);
    const int cin = col / r;
    const int block = col - cin * r;
    const int i1 = block / (r2 * r3);
    const int i2 = (block / r3) % r2;
    const int i3 = block % r3;
    const int src = ravel(ig, o.t * r1 + i1, o.h * r2 + i2, o.w * r3 + i3) - x_base;
    y[e] = x[static_cast<long long>(src) * c + cin];
}

template <class T>
__global__ __launch_bounds__(256) void avg_down(const T* __restrict__ x, const int* __restrict__ grid,
                                                T* __restrict__ y, const int* __restrict__ o_grid, int c, int lanes,
                                                int r1, int r2, int r3, int group, int x_base, int y_base,
                                                long long total) {
    const int r = r1 * r2 * r3;
    const int c_out = c * r / group;
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c_out) + y_base;
    const int n = static_cast<int>(e % c_out);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    const Voxel o = unravel(og, row - og.off);
    // A time axis that does not divide by r1 is padded in front, and the
    // pad's frames count as zeros in the mean.
    const int pad_t = (r1 - ig.t % r1) % r1;
    float acc = 0.f;
    for (int j = 0; j < group; ++j) {
        const int q = n * group + j;
        const int cin = q / r;
        const int block = q - cin * r;
        const int i1 = block / (r2 * r3);
        const int i2 = (block / r3) % r2;
        const int i3 = block % r3;
        const int ti = o.t * r1 + i1 - pad_t;
        if (ti < 0) continue;
        const int src = ravel(ig, ti, o.h * r2 + i2, o.w * r3 + i3) - x_base;
        acc += to_f32(x[static_cast<long long>(src) * c + cin]);
    }
    y[e] = from_f32<T>(acc / static_cast<float>(group));
}

// torch's bilinear source index along an axis of `n_in` read at `o` of `n_out`:
// the two taps and the far one's weight.
__device__ __forceinline__ void bilinear_taps(int n_in, int n_out, int o, int align, int& lo, int& hi, float& f)
{
    float src;
    if (align) {
        src = n_out > 1 ? static_cast<float>(o) * static_cast<float>(n_in - 1) / static_cast<float>(n_out - 1) : 0.f;
    } else {
        src = fmaxf((static_cast<float>(o) + 0.5f) * static_cast<float>(n_in) / static_cast<float>(n_out) - 0.5f, 0.f);
    }
    lo = min(static_cast<int>(src), n_in - 1);
    hi = min(lo + 1, n_in - 1);
    f = src - static_cast<float>(lo);
}

// Each frame's plane resampled bilinearly onto `o_grid`'s extent, the frames kept.
template <class T>
__global__ __launch_bounds__(256) void resize_bilinear(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    T* __restrict__ y,
    const int* __restrict__ o_grid,
    int c,
    int lanes,
    int align,
    int x_base,
    int y_base,
    long long total)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c) + y_base;
    const int col = static_cast<int>(e % c);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    // (frames alike on both grids, as the trace holds them: a bound, no more)
    if (ig.h <= 0 || ig.w <= 0 || og.t > ig.t) {
        y[e] = from_f32<T>(0.f);
        return;
    }
    const Voxel o = unravel(og, row - og.off);
    const int t = o.t;
    int h0, h1, w0, w1;
    float a, b;
    bilinear_taps(ig.h, og.h, o.h, align, h0, h1, a);
    bilinear_taps(ig.w, og.w, o.w, align, w0, w1, b);
    auto at = [&](int h, int w) {
        const long long src = ravel(ig, t, h, w) - x_base;
        return to_f32(x[src * c + col]);
    };
    const float x00 = at(h0, w0), x01 = at(h0, w1), x10 = at(h1, w0), x11 = at(h1, w1);
    const float top = x00 + (x01 - x00) * b;
    const float bottom = x10 + (x11 - x10) * b;
    y[e] = from_f32<T>(top + (bottom - top) * a);
}

// Each channel's largest value over its `r1 x r2 x r3` block (`avg_down`'s
// box, no fold): a clip's time axis padded at its front to whole blocks, a
// padded frame holding nothing the max reads.
template <class T>
__global__ __launch_bounds__(256) void max_down(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    T* __restrict__ y,
    const int* __restrict__ o_grid,
    int c,
    int lanes,
    int r1,
    int r2,
    int r3,
    int x_base,
    int y_base,
    long long total)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c) + y_base;
    const int cin = static_cast<int>(e % c);
    Lane og;
    const int l = lane_of(o_grid, lanes, row, og);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const Lane ig = lane_at(grid, l);
    const Voxel o = unravel(og, row - og.off);
    const int pad_t = (r1 - ig.t % r1) % r1;
    float best = neg_inf();
    for (int i1 = 0; i1 < r1; ++i1) {
        const int ti = o.t * r1 + i1 - pad_t;
        if (ti < 0) continue;
        for (int i2 = 0; i2 < r2; ++i2) {
            for (int i3 = 0; i3 < r3; ++i3) {
                const int src = ravel(ig, ti, o.h * r2 + i2, o.w * r3 + i3) - x_base;
                best = fmaxf(best, to_f32(x[static_cast<long long>(src) * c + cin]));
            }
        }
    }
    y[e] = from_f32<T>(best);
}

// A tiling of each frame's plane into `wh x ww` windows (an axis of 0: one
// window across it), padded at the bottom and right to whole windows: the
// window-major rows run clip by clip, frame by frame, window by window,
// each window's rows in raster order (`poem_ir::Tiling`).
struct Tiles {
    int wh;
    int ww;
    int nh;
    int nw;

    __device__ __forceinline__ long long rows(const Lane& g) const {
        return static_cast<long long>(g.t) * nh * wh * nw * ww;
    }
};

__device__ __forceinline__ Tiles tiles_of(const Lane& g, int wh, int ww) {
    Tiles s;
    s.wh = wh > 0 ? wh : g.h;
    s.ww = ww > 0 ? ww : g.w;
    s.nh = s.wh > 0 ? (g.h + s.wh - 1) / s.wh : 0;
    s.nw = s.ww > 0 ? (g.w + s.ww - 1) / s.ww : 0;
    return s;
}

// `x`'s raster rows window-major, a padding row zero; a row past every
// clip's left as it is. `y`'s rows start at the first clip's.
template <class T>
__global__ __launch_bounds__(256) void windows(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    T* __restrict__ y,
    int c,
    int lanes,
    int wh,
    int ww,
    int x_base,
    long long total)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const long long row = e / c;
    const int col = static_cast<int>(e % c);
    long long base = 0;
    for (int l = 0; l < lanes; ++l) {
        const Lane g = lane_at(grid, l);
        const Tiles s = tiles_of(g, wh, ww);
        const long long n = s.rows(g);
        if (row < base + n) {
            const long long local = row - base;
            const int per = s.wh * s.ww;
            const int window = static_cast<int>(local / per);
            const int in = static_cast<int>(local % per);
            const int across = s.nh * s.nw;
            const int t = window / across;
            const int at = window % across;
            const int h = (at / s.nw) * s.wh + in / s.ww;
            const int w = (at % s.nw) * s.ww + in % s.ww;
            if (h < g.h && w < g.w) {
                const int src = ravel(g, t, h, w) - x_base;
                y[e] = x[static_cast<long long>(src) * c + col];
            } else {
                y[e] = from_f32<T>(0.f);
            }
            return;
        }
        base += n;
    }
}

// Each window's first window-major row, then the end of the last, repeated
// to the bounds' end.
__global__ __launch_bounds__(256) void window_bounds(
    const int* __restrict__ grid,
    int* __restrict__ indptr,
    int lanes,
    int wh,
    int ww,
    int rows)
{
    const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= rows) return;
    long long base = 0;
    long long first = 0;
    for (int l = 0; l < lanes; ++l) {
        const Lane g = lane_at(grid, l);
        const Tiles s = tiles_of(g, wh, ww);
        const long long n = static_cast<long long>(g.t) * s.nh * s.nw;
        if (k < first + n) {
            indptr[k] = static_cast<int>(base + (k - first) * s.wh * s.ww);
            return;
        }
        first += n;
        base += s.rows(g);
    }
    indptr[k] = static_cast<int>(base);
}

// `windows`' inverse: each raster row of `grid` from its window-major row,
// the padding dropped.
template <class T>
__global__ __launch_bounds__(256) void unwindows(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    T* __restrict__ y,
    int c,
    int lanes,
    int wh,
    int ww,
    int y_base,
    long long x_rows,
    long long total)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c) + y_base;
    const int col = static_cast<int>(e % c);
    Lane g;
    const int l = lane_of(grid, lanes, row, g);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    long long base = 0;
    for (int k = 0; k < l; ++k) {
        const Lane before = lane_at(grid, k);
        base += tiles_of(before, wh, ww).rows(before);
    }
    const Tiles s = tiles_of(g, wh, ww);
    const Voxel v = unravel(g, row - g.off);
    const long long window = (static_cast<long long>(v.t) * s.nh + v.h / s.wh) * s.nw + v.w / s.ww;
    const long long src = base + window * s.wh * s.ww + (v.h % s.wh) * s.ww + v.w % s.ww;
    // (a clip padded past the rows `x` was carved at reads nothing)
    y[e] = src < x_rows ? x[src * c + col] : from_f32<T>(0.f);
}

}  // namespace pie::conv
