#pragma once

// Row norms. One block of `BLOCK` threads (whole wavefronts) per normed row,
// f32 accumulation, one rounding on the store. A row whose width is a
// multiple of 8 and whose planes are 16-byte aligned moves in 16-byte packs.

#include "prim/device.hip"
#include "prim/voxels.hip"
#include "elemwise/pointwise.hip"
#include "include/window.h"

namespace pie::elemwise {

// Sum of squares of `n` elements of `x`, over the block.
template <class T, int BLOCK>
__device__ __forceinline__ float sum_squares(const T* __restrict__ x, int n, bool packed,
                                             float* smem) {
    float local = 0.f;
    if constexpr (sizeof(T) == 2) {
        if (packed) {
            for (int i = threadIdx.x; i < n / 8; i += BLOCK) {
                const Pack8<T> p = reinterpret_cast<const Pack8<T>*>(x)[i];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = to_f32(p.v[j]);
                    local += v * v;
                }
            }
            return block_sum(local, smem);
        }
    }
    for (int i = threadIdx.x; i < n; i += BLOCK) {
        const float v = to_f32(x[i]);
        local += v * v;
    }
    return block_sum(local, smem);
}

// y = x * rsqrt(mean(x²) + eps) * (w [+ 1]); `w` null scales by one.
template <class T, int BLOCK, bool PLUS_ONE>
__device__ __forceinline__ void norm_row(const T* __restrict__ x, const T* __restrict__ w,
                                         T* __restrict__ y, int n, float eps) {
    __shared__ float smem[BLOCK / kWave];
    const bool packed = n % 8 == 0 && aligned16(x) && aligned16(y) && (w == nullptr || aligned16(w));
    const float inv = rsqrtf(sum_squares<T, BLOCK>(x, n, packed, smem) / static_cast<float>(n) + eps);
    auto scale = [&](int i) {
        float s = w == nullptr ? 1.f : to_f32(w[i]);
        if constexpr (PLUS_ONE) s += 1.f;
        return s;
    };
    if constexpr (sizeof(T) == 2) {
        if (packed) {
            for (int i = threadIdx.x; i < n / 8; i += BLOCK) {
                const Pack8<T> p = reinterpret_cast<const Pack8<T>*>(x)[i];
                Pack8<T> q;
#pragma unroll
                for (int j = 0; j < 8; ++j) q.v[j] = from_f32<T>(to_f32(p.v[j]) * inv * scale(8 * i + j));
                reinterpret_cast<Pack8<T>*>(y)[i] = q;
            }
            return;
        }
    }
    for (int i = threadIdx.x; i < n; i += BLOCK) y[i] = from_f32<T>(to_f32(x[i]) * inv * scale(i));
}

// A launch over `rows * heads` blocks norms each `hidden`-wide head row;
// `heads` is 1 for a whole-row norm. Strides are in elements.
template <class T, int BLOCK, bool PLUS_ONE>
__device__ __forceinline__ void rmsnorm_rows(Live live, const T* x, const T* w, T* y, int hidden,
                                             int x_stride, int y_stride, float eps, int heads) {
    if (live.past<long long>(blockIdx.x, heads)) return;
    const long long row = blockIdx.x;
    norm_row<T, BLOCK, PLUS_ONE>(x + row * x_stride, w, y + row * y_stride, hidden, eps);
}

template <class T, int BLOCK>
__global__ __launch_bounds__(BLOCK) void rmsnorm(const T* __restrict__ x, const T* __restrict__ w,
                                                 T* __restrict__ y, int hidden, int x_stride,
                                                 int y_stride, float eps, int heads,
                                                 FireWindow win) {
    windowed<&rmsnorm_rows<T, BLOCK, false>>(win,
                                             by_rows(x, x_stride * heads),
                                             w,
                                             by_rows(y, y_stride * heads),
                                             hidden, x_stride, y_stride, eps, heads);
}

// y += x (the residual stream, rounded once), then out = rmsnorm(y) · (w [+ 1]).
// `y_out` may be `y` (the stream added in place) or a plane of its own.
template <class T, int BLOCK, bool PLUS_ONE>
__device__ __forceinline__ void residual_add_rmsnorm_rows(Live live, const T* __restrict__ x,
                                                          const T* y, T* y_out,
                                                          const T* __restrict__ w,
                                                          T* __restrict__ out, int hidden,
                                                          float eps)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = static_cast<long long>(blockIdx.x) * hidden;
    const T* xr = x + row;
    const T* yr = y + row;
    T* yo = y_out + row;
    const bool packed = hidden % 8 == 0 && aligned16(xr) && aligned16(yr) && aligned16(yo);
    // A row of at most PPT packs a thread stays in registers from the add to
    // the scale: no store and reload of the stream between them. The sums
    // walk the same packs in the same order as `norm_row`'s.
    constexpr int PPT = 4;
    if (packed && hidden / 8 <= PPT * BLOCK && aligned16(out + row) && (w == nullptr || aligned16(w))) {
        __shared__ float smem[BLOCK / kWave];
        const int packs = hidden / 8;
        Pack8<T> b[PPT], wv[PPT];
#pragma unroll
        for (int p = 0; p < PPT; ++p) {
            const int i = threadIdx.x + p * BLOCK;
            if (i < packs) {
                const Pack8<T> a = reinterpret_cast<const Pack8<T>*>(xr)[i];
                b[p] = reinterpret_cast<const Pack8<T>*>(yr)[i];
                if (w != nullptr) wv[p] = reinterpret_cast<const Pack8<T>*>(w)[i];
#pragma unroll
                for (int j = 0; j < 8; ++j) b[p].v[j] = from_f32<T>(to_f32(b[p].v[j]) + to_f32(a.v[j]));
            }
        }
        float local = 0.f;
#pragma unroll
        for (int p = 0; p < PPT; ++p) {
            const int i = threadIdx.x + p * BLOCK;
            if (i < packs) {
                reinterpret_cast<Pack8<T>*>(yo)[i] = b[p];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = to_f32(b[p].v[j]);
                    local += v * v;
                }
            }
        }
        const float inv = rsqrtf(block_sum(local, smem) / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int p = 0; p < PPT; ++p) {
            const int i = threadIdx.x + p * BLOCK;
            if (i < packs) {
                Pack8<T> q;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sc = w == nullptr ? 1.f : to_f32(wv[p].v[j]);
                    if constexpr (PLUS_ONE) sc += 1.f;
                    q.v[j] = from_f32<T>(to_f32(b[p].v[j]) * inv * sc);
                }
                reinterpret_cast<Pack8<T>*>(out + row)[i] = q;
            }
        }
        return;
    }
    if (packed) {
        for (int i = threadIdx.x; i < hidden / 8; i += BLOCK) {
            const Pack8<T> a = reinterpret_cast<const Pack8<T>*>(xr)[i];
            Pack8<T> b = reinterpret_cast<const Pack8<T>*>(yr)[i];
#pragma unroll
            for (int j = 0; j < 8; ++j) b.v[j] = from_f32<T>(to_f32(b.v[j]) + to_f32(a.v[j]));
            reinterpret_cast<Pack8<T>*>(yo)[i] = b;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += BLOCK) yo[i] = from_f32<T>(to_f32(yr[i]) + to_f32(xr[i]));
    }
    // The norm may walk the row in a different order than the add did.
    __syncthreads();
    norm_row<T, BLOCK, PLUS_ONE>(yo, w, out + row, hidden, eps);
}

template <class T, int BLOCK, bool PLUS_ONE>
__global__ __launch_bounds__(BLOCK) void residual_add_rmsnorm(
    const T* __restrict__ x, const T* y, T* y_out, const T* __restrict__ w, T* __restrict__ out,
    int hidden, float eps, FireWindow win)
{
    windowed<&residual_add_rmsnorm_rows<T, BLOCK, PLUS_ONE>>(
        win, by_rows(x, hidden), by_rows(y, hidden), by_rows(y_out, hidden), w, by_rows(out, hidden),
        hidden, eps);
}

// The gated norm over an f32 accumulator, heads of 8·LPH elements: LPH lanes a head row,
// eight elements a lane, the sum of squares across them by shuffles; 256 /
// LPH head rows a block, `total` (rows x heads) in all. Planes 16-byte
// aligned.
template <class T, int LPH>
__device__ __forceinline__ void rmsnorm_gated_f32_lanes_rows(
    Live live, const float* __restrict__ x, const T* __restrict__ gate, const float* __restrict__ w,
    T* __restrict__ y, long long total, float eps, int sigmoid_gate, int heads)
{
    constexpr int HD = 8 * LPH;
    const long long hr = static_cast<long long>(blockIdx.x) * (256 / LPH) + threadIdx.x / LPH;
    if (hr >= total || live.past<long long>(hr, heads)) return;
    const long long row = static_cast<long long>(hr) * HD;
    const int c = (threadIdx.x % LPH) * 8;
    const float4 a = *reinterpret_cast<const float4*>(x + row + c);
    const float4 b = *reinterpret_cast<const float4*>(x + row + c + 4);
    const Pack8<T> g = *reinterpret_cast<const Pack8<T>*>(gate + row + c);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ws[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    if (w != nullptr) {
        const float4 wa = *reinterpret_cast<const float4*>(w + c);
        const float4 wb = *reinterpret_cast<const float4*>(w + c + 4);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) ws[e] = wv[e];
    }
    float local = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) local += v[e] * v[e];
#pragma unroll
    for (int off = LPH / 2; off > 0; off >>= 1) local += __shfl_xor(local, off, kWave);
    const float inv = rsqrtf(local / static_cast<float>(HD) + eps);
    Pack8<T> out;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float gv = to_f32(g.v[e]);
        const float sig = 1.f / (1.f + __expf(-gv));
        const float gated = sigmoid_gate ? sig : gv * sig;
        out.v[e] = from_f32<T>(ws[e] * (v[e] * inv) * gated);
    }
    *reinterpret_cast<Pack8<T>*>(y + row + c) = out;
}

template <class T, int LPH>
__global__ __launch_bounds__(256) void rmsnorm_gated_f32_lanes(
    const float* __restrict__ x, const T* __restrict__ gate, const float* __restrict__ w,
    T* __restrict__ y, long long total, float eps, int sigmoid_gate, int heads, FireWindow win)
{
    windowed<&rmsnorm_gated_f32_lanes_rows<T, LPH>>(win, by_rows(x, 8 * LPH * heads),
                                                    by_rows(gate, 8 * LPH * heads), w,
                                                    by_rows(y, 8 * LPH * heads), total, eps,
                                                    sigmoid_gate, heads);
}

// y += x over the first `n` elements of a `width`-wide plane: the live rows
// (the window's, else all) are one contiguous run, swept by a grid sized to
// the device rather than to the launch's padded extent, eight elements a
// thread where the rows allow.
template <class T>
__device__ __forceinline__ void residual_add_rows(Live live, T* __restrict__ y,
                                                  const T* __restrict__ x, usize n, int width)
{
    const long long ends = static_cast<long long>(live.rows(static_cast<u32>(n / width))) * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const long long first = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (width % 8 == 0 && aligned16(y) && aligned16(x)) {
        for (long long p = first; p < ends / 8; p += stride) {
            const Pack8<T> a = reinterpret_cast<const Pack8<T>*>(x)[p];
            Pack8<T> b = reinterpret_cast<Pack8<T>*>(y)[p];
#pragma unroll
            for (int e = 0; e < 8; ++e) b.v[e] = from_f32<T>(to_f32(b.v[e]) + to_f32(a.v[e]));
            reinterpret_cast<Pack8<T>*>(y)[p] = b;
        }
        return;
    }
    for (long long i = first; i < ends; i += stride) y[i] = from_f32<T>(to_f32(y[i]) + to_f32(x[i]));
}

template <class T>
__global__ void residual_add(T* __restrict__ y, const T* __restrict__ x, usize n, int width,
                             FireWindow win)
{
    windowed<&residual_add_rows<T>>(win, by_rows(y, width), by_rows(x, width), n, width);
}

// out[n] += bias, one block per row.
template <class T, class TB>
__device__ __forceinline__ void add_bias_rows(Live live, T* __restrict__ out,
                                              const TB* __restrict__ bias, int dim)
{
    if (live.past<long long>(blockIdx.x)) return;
    T* row = out + static_cast<long long>(blockIdx.x) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) row[d] = from_f32<T>(to_f32(row[d]) + to_f32(bias[d]));
}

template <class T, class TB>
__global__ void add_bias(T* __restrict__ out, const TB* __restrict__ bias, int dim, FireWindow win)
{
    windowed<&add_bias_rows<T, TB>>(win, by_rows(out, dim), bias, dim);
}

// y = rmsnorm(x) · w (`w + 1` under PLUS_ONE) over each `group`-wide slice
// of a row; the weight spans the full row, one slice of it per group. A
// launch over `rows * groups` blocks.
template <class T, int BLOCK, bool PLUS_ONE>
__device__ __forceinline__ void rmsnorm_grouped_rows(Live live, const T* __restrict__ x,
                                                     const T* __restrict__ w, T* __restrict__ y,
                                                     int group, int groups, float eps)
{
    if (live.past<long long>(blockIdx.x, groups)) return;
    const long long at = static_cast<long long>(blockIdx.x) * group;
    const T* wg = w + static_cast<long long>(blockIdx.x % groups) * group;
    norm_row<T, BLOCK, PLUS_ONE>(x + at, wg, y + at, group, eps);
}

template <class T, int BLOCK, bool PLUS_ONE>
__global__ __launch_bounds__(BLOCK) void rmsnorm_grouped(const T* __restrict__ x,
                                                         const T* __restrict__ w, T* __restrict__ y,
                                                         int group, int groups, float eps,
                                                         FireWindow win)
{
    windowed<&rmsnorm_grouped_rows<T, BLOCK, PLUS_ONE>>(win, by_rows(x, group * groups), w,
                                                        by_rows(y, group * groups), group, groups,
                                                        eps);
}

// `V` elements moved as one access: a 16-byte pack of eight, or one.
template <class T, int V>
struct alignas(sizeof(T) * V) Lanes {
    T v[V];
};

// Group norm over a voxel grid: a lane's voxels × a group's channels share
// one mean and variance. Three launches: Welford moments over a split of
// each lane's voxels, the splits merged into each
// (lane, group)'s mean and inverse deviation, and the normalisation (with a
// per-channel affine and an optional SiLU), one thread an element.

__device__ __forceinline__ void welford_merge(float& cnt, float& mean, float& m2, float cnt_b, float mean_b,
                                              float m2_b) {
    const float n = cnt + cnt_b;
    if (n == 0.f) return;
    const float delta = mean_b - mean;
    const float f = cnt_b / n;
    mean += delta * f;
    m2 += m2_b + delta * delta * cnt * f;
    cnt = n;
}

// Block (split, lane, z): the split's voxels over the `BLOCK` groups from
// `z * BLOCK` on, each group's channels walked by its share of the threads
// and merged into its partial `{count, mean, m2}`.
template <class T, int BLOCK>
__global__ __launch_bounds__(BLOCK) void group_norm_stats(const T* __restrict__ x, const int* __restrict__ grid,
                                                          float4* __restrict__ partials, int c, int groups,
                                                          int splits, int base) {
    __shared__ float s_cnt[BLOCK];
    __shared__ float s_mean[BLOCK];
    __shared__ float s_m2[BLOCK];

    const int split = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    const voxels::Lane g = voxels::lane_at(grid, l);
    const int n = g.voxels();
    const int chunk = (n + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(n, begin + chunk);
    const int tid = static_cast<int>(threadIdx.x);

    const int g0 = static_cast<int>(blockIdx.z) * BLOCK;
    const int here = min(groups - g0, BLOCK);
    const int cg = c / groups;
    const int per = BLOCK / here;
    const int group = tid / per;

    float cnt = 0.f;
    float mean = 0.f;
    float m2 = 0.f;
    if (group < here) {
        const int first = (g0 + group) * cg;
        for (int ch = first + tid % per; ch < first + cg; ch += per) {
            // `base`: the row `grid` addresses `x`'s row 0 at.
            const T* at = x + static_cast<long long>(g.off - base + begin) * c + ch;
            for (int v = begin; v < end; ++v, at += c) {
                const float val = to_f32(*at);
                cnt += 1.f;
                const float d = val - mean;
                mean += d / cnt;
                m2 += d * (val - mean);
            }
        }
    }
    s_cnt[tid] = cnt;
    s_mean[tid] = mean;
    s_m2[tid] = m2;
    __syncthreads();

    if (tid < here) {
        float gcnt = 0.f;
        float gmean = 0.f;
        float gm2 = 0.f;
        for (int i = tid * per; i < (tid + 1) * per; ++i) welford_merge(gcnt, gmean, gm2, s_cnt[i], s_mean[i], s_m2[i]);
        partials[(static_cast<long long>(l) * splits + split) * groups + g0 + tid] = make_float4(gcnt, gmean, gm2, 0.f);
    }
}

// Block (group, lane), one wavefront: the lane's splits merged into the
// group's `{mean, 1/sqrt(var + eps)}`.
__global__ __launch_bounds__(kWave) void group_norm_finalize(const float4* __restrict__ partials,
                                                             float2* __restrict__ stats, int groups, int splits,
                                                             float eps) {
    const int l = static_cast<int>(blockIdx.y);
    const int group = static_cast<int>(blockIdx.x);
    const int ln = lane();
    float cnt = 0.f;
    float mean = 0.f;
    float m2 = 0.f;
    for (int s = ln; s < splits; s += kWave) {
        const float4 p = partials[(static_cast<long long>(l) * splits + s) * groups + group];
        welford_merge(cnt, mean, m2, p.x, p.y, p.z);
    }
#pragma unroll
    for (int off = kWave / 2; off > 0; off >>= 1) {
        const float o_cnt = __shfl_xor(cnt, off, kWave);
        const float o_mean = __shfl_xor(mean, off, kWave);
        const float o_m2 = __shfl_xor(m2, off, kWave);
        welford_merge(cnt, mean, m2, o_cnt, o_mean, o_m2);
    }
    if (ln == 0) {
        const float var = cnt > 0.f ? m2 / cnt : 0.f;
        stats[l * groups + group] = make_float2(mean, rsqrtf(var + eps));
    }
}

// One thread an element.
template <class T, bool SILU>
__global__ __launch_bounds__(256) void group_norm_apply(const T* __restrict__ x, const int* __restrict__ grid,
                                                        const float2* __restrict__ stats,
                                                        const float* __restrict__ weight,
                                                        const float* __restrict__ bias, T* __restrict__ y, int c,
                                                        int groups, int lanes, int base, long long total) {
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const int row = static_cast<int>(e / c);
    const int col = static_cast<int>(e - static_cast<long long>(row) * c);
    voxels::Lane box;
    const int l = voxels::lane_of(grid, lanes, row + base, box);
    // A row of no clip may be the next class's first: left as it is.
    if (l < 0) return;
    const int group = col / (c / groups);
    const float2 st = stats[l * groups + group];
    float v = fmaf((to_f32(x[e]) - st.x) * st.y, weight[col], bias[col]);
    if constexpr (SILU) v = v / (1.f + __expf(-v));
    y[e] = from_f32<T>(v);
}

}  // namespace pie::elemwise
