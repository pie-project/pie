#include "prim/device.cuh"
#include "prim/mma_sm80.cuh"
#include "prim/smem.cuh"
#include "prim/voxels.cuh"

#include <cuda_pipeline.h>

namespace pie::conv {

using namespace ::pie::voxels;

struct ConvGeom {
    int c_in;
    int c_out;
    int kt;
    int kh;
    int kw;
    int st;
    int sh;
    int sw;

    int pt;
    int ph;
    int pw;

    int causal;

    // The axes padded with their edge voxel: bit 0 time, 1 height, 2 width.
    int replicate;
    // The axes padded by reflection, the edge not repeated: bits as `replicate`'s.
    int reflect;
    int lanes;
    int rows_out;

    // The rows the fire-wide grids address `x`'s and `o`'s row 0 at.
    int x_base;
    int o_base;
    int dt;
    int dh;
    int dw;
};

struct OutRow {
    Lane in;
    Voxel o;
    int cache_base;
    bool live;
};

__device__ __forceinline__ OutRow out_row(
    const ConvGeom& g,
    const int* __restrict__ grid,
    const int* __restrict__ o_grid,
    int m)
{
    OutRow r;
    r.live = false;
    r.cache_base = 0;
    if (m >= g.rows_out) return r;
    Lane og;
    const int l = lane_of(o_grid, g.lanes, m + g.o_base, og);
    if (l < 0) return r;
    r.in = lane_at(grid, l);
    r.in.off -= g.x_base;
    r.o = unravel(og, m + g.o_base - og.off);

    int planes = 0;
    for (int j = 0; j < l; ++j) planes += lane_at(grid, j).plane();
    r.cache_base = planes * g.pt;
    r.live = true;
    return r;
}

// The index an axis of `n` reads at `at` past its edge: the edge voxel, or
// (`reflect`) the voxel mirrored about the edge, the edge not repeated.
// The host serves no clip with a reflected side as wide as its axis
// (`PadMode::refusal`); the clamp after mirroring only keeps such a read
// inside the plane.
__device__ __forceinline__ int past_edge(int at, int n, int reflect) {
    if (reflect) at = at < 0 ? -at : 2 * (n - 1) - at;
    return min(max(at, 0), n - 1);
}

__device__ __forceinline__ int tap_row(
    const ConvGeom& g,
    const OutRow& r,
    int it,
    int ih,
    int iw,
    bool has_cache,
    bool& from_cache)
{
    from_cache = false;
    int hi = r.o.h * g.sh - g.ph + ih * g.dh;
    int wi = r.o.w * g.sw - g.pw + iw * g.dw;
    // Past a spatial edge: the edge voxel where the axis replicates, the
    // voxels inside it mirrored where it reflects.
    if (hi < 0 || hi >= r.in.h) {
        if (!((g.replicate | g.reflect) & 2)) return -1;
        hi = past_edge(hi, r.in.h, g.reflect & 2);
    }
    if (wi < 0 || wi >= r.in.w) {
        if (!((g.replicate | g.reflect) & 4)) return -1;
        wi = past_edge(wi, r.in.w, g.reflect & 4);
    }
    int ti = r.o.t * g.st - g.pt + it * g.dt;
    if (ti < 0) {
        if (g.causal && has_cache) {
            from_cache = true;
            return r.cache_base + ((ti + g.pt) * r.in.h + hi) * r.in.w + wi;
        }
        if (!((g.replicate | g.reflect) & 1)) return -1;
        ti = past_edge(ti, r.in.t, g.reflect & 1);
    }
    if (ti >= r.in.t) {

        if (g.causal || !((g.replicate | g.reflect) & 1)) return -1;
        ti = past_edge(ti, r.in.t, g.reflect & 1);
    }
    return ravel(r.in, ti, hi, wi);
}

__device__ __forceinline__ void tap_of(const ConvGeom& g, int tap, int& it, int& ih, int& iw) {
    const int plane = g.kh * g.kw;
    it = tap / plane;
    const int rest = tap - it * plane;
    ih = rest / g.kw;
    iw = rest - ih * g.kw;
}

constexpr int kDirectTM = 64;
constexpr int kDirectTN = 64;
constexpr int kDirectBK = 32;
constexpr int kDirectThreads = 256;

// `T`'s 2-byte element at `p` (bf16 or f16), widened.
template <class T>
__device__ __forceinline__ float ld_f32(const T* p) {
    return Elem<T>::to_f32(T{__ldg(reinterpret_cast<const unsigned short*>(p))});
}

template <class T, bool VEC>
__device__ __forceinline__ void gather8(const T* __restrict__ row, int c, int c_in, float (&out)[8]) {
    if constexpr (VEC) {
        if (c < c_in) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + c));
            const T* e = reinterpret_cast<const T*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = Elem<T>::to_f32(e[j]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c + j < c_in) out[j] = ld_f32(row + c + j);
        }
    }
}

// Planes of `T`: bf16, or f16 as torch's half convolution reads them (cuDNN
// over half data with a float compute type, `getCudnnDataType` and the
// descriptor's math type in `aten/src/ATen/native/cudnn/Conv_v7.cpp`): the
// products summed in f32, the bias added, and each result rounded once.
template <class T, bool VEC>
__device__ __forceinline__ void conv3d_direct_impl(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    const T* __restrict__ w,
    const float* __restrict__ bias,
    const T* __restrict__ cache,
    T* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g)
{
    __shared__ __align__(16) float As[kDirectBK][kDirectTM];
    __shared__ __align__(16) float Bs[kDirectBK][kDirectTN];

    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * kDirectTM;
    const int n0 = blockIdx.y * kDirectTN;

    const int s_row = tid % 64;
    const int s_k = (tid / 64) * 8;
    const OutRow r = out_row(g, grid, o_grid, m0 + s_row);
    const bool has_cache = cache != nullptr;
    const int taps = g.kt * g.kh * g.kw;
    const int cchunks = (g.c_in + kDirectBK - 1) / kDirectBK;
    const int steps = taps * cchunks;
    const bool n_live = (n0 + s_row) < g.c_out;
    const T* wrow = w + static_cast<long long>(n_live ? n0 + s_row : 0) * taps * g.c_in;

    const int ty = tid / 16;
    const int tx = tid % 16;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    }

    int src_row = -1;
    bool from_cache = false;
    for (int s = 0; s < steps; ++s) {
        const int tap = s / cchunks;
        const int c0 = (s - tap * cchunks) * kDirectBK;
        if (c0 == 0 && r.live) {
            int it, ih, iw;
            tap_of(g, tap, it, ih, iw);
            src_row = tap_row(g, r, it, ih, iw, has_cache, from_cache);
        }

        float a[8];
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a[j] = 0.f;
            b[j] = 0.f;
        }
        if (r.live && src_row >= 0) {
            const T* row = (from_cache ? cache : x) + static_cast<long long>(src_row) * g.c_in;
            gather8<T, VEC>(row, c0 + s_k, g.c_in, a);
        }
        if (n_live) {
            gather8<T, VEC>(wrow + static_cast<long long>(tap) * g.c_in, c0 + s_k, g.c_in, b);
        }

        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            As[s_k + j][s_row] = a[j];
            Bs[s_k + j][s_row] = b[j];
        }
        __syncthreads();

#pragma unroll 8
        for (int k = 0; k < kDirectBK; ++k) {
            const float4 av = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            const float ar[4] = {av.x, av.y, av.z, av.w};
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= g.rows_out) continue;
        Lane box;
        // A row of no clip may be the next class's first: left as it is.
        if (lane_of(o_grid, g.lanes, m + g.o_base, box) < 0) continue;
        T* orow = o + static_cast<long long>(m) * g.c_out;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx * 4 + j;
            if (n >= g.c_out) continue;
            float v = acc[i][j];
            if (bias != nullptr) v += __ldg(bias + n);
            orow[n] = Elem<T>::from_f32(v);
        }
    }
}

template <class T, bool VEC>
__global__ __launch_bounds__(kDirectThreads) void conv3d_direct(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    const T* __restrict__ w,
    const float* __restrict__ bias,
    const T* __restrict__ cache,
    T* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g)
{
    conv3d_direct_impl<T, VEC>(x, grid, w, bias, cache, o, o_grid, g);
}

constexpr int kMmaTM = 128;
constexpr int kMmaTN = 128;
constexpr int kMmaBK = 32;
constexpr int kMmaThreads = 256;

constexpr int kMmaLd = kMmaBK + 8;
constexpr int kMmaStageElems = (kMmaTM + kMmaTN) * kMmaLd;

constexpr int kMmaLdC = kMmaTN + 8;

__device__ __forceinline__ void conv_cp_async16(void* dst, const void* src, int bytes) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(d), "l"(src), "r"(bytes)
                 : "memory");
}

template <int kStages>
__device__ __forceinline__ void conv3d_mma_impl(
    const bf16* __restrict__ x,
    const int* __restrict__ grid,
    const bf16* __restrict__ w,
    const float* __restrict__ bias,
    const bf16* __restrict__ cache,
    bf16* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g,
    unsigned char* conv_smem)
{
    static_assert(kStages >= 2, "one stage in flight while one is multiplied, at least");
    bf16* ring = reinterpret_cast<bf16*>(conv_smem);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * kMmaTM;
    const int n0 = blockIdx.y * kMmaTN;
    const bool has_cache = cache != nullptr;
    const int taps = g.kt * g.kh * g.kw;
    const int cchunks = (g.c_in + kMmaBK - 1) / kMmaBK;
    const int steps = taps * cchunks;
    const long long wpitch = static_cast<long long>(taps) * g.c_in;

    const int s_kc = (tid & 3) * 8;
    OutRow rows[2];
    int src_row[2] = {-1, -1};
    bool from_cache[2] = {false, false};
    const bf16* wrows[2];
    bool n_live[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int s_row = (tid >> 2) + 64 * i;
        rows[i] = out_row(g, grid, o_grid, m0 + s_row);
        n_live[i] = (n0 + s_row) < g.c_out;
        wrows[i] = w + static_cast<long long>(n_live[i] ? n0 + s_row : 0) * wpitch;
    }

    auto stage = [&](int buf, int step) {
        const int tap = step / cchunks;
        const int c0 = (step - tap * cchunks) * kMmaBK;
        if (c0 == 0) {
            int it, ih, iw;
            tap_of(g, tap, it, ih, iw);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                src_row[i] = rows[i].live ? tap_row(g, rows[i], it, ih, iw, has_cache, from_cache[i]) : -1;
            }
        }
        bf16* adst = ring + buf * kMmaStageElems;
        bf16* bdst = adst + kMmaTM * kMmaLd;
        const int c = c0 + s_kc;
        const bool k_live = c < g.c_in;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s_row = (tid >> 2) + 64 * i;
            const bool a_live = k_live && src_row[i] >= 0;
            const bf16* asrc = a_live
                ? (from_cache[i] ? cache : x) + static_cast<long long>(src_row[i]) * g.c_in + c
                : x;
            conv_cp_async16(adst + s_row * kMmaLd + s_kc, asrc, a_live ? 16 : 0);
            const bool b_live = k_live && n_live[i];
            const bf16* bsrc = b_live ? wrows[i] + static_cast<long long>(tap) * g.c_in + c : w;
            conv_cp_async16(bdst + s_row * kMmaLd + s_kc, bsrc, b_live ? 16 : 0);
        }
        __pipeline_commit();
    };

    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
        }
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < steps) {
            stage(s, s);
        } else {
            __pipeline_commit();
        }
    }

    const int frag_row = lane & 15;
    const int frag_col = (lane >> 4) << 3;

    for (int step = 0; step < steps; ++step) {
        const int fetch = step + kStages - 1;
        if (fetch < steps) {
            stage(fetch % kStages, fetch);
        } else {
            __pipeline_commit();
        }
        __pipeline_wait_prior(kStages - 1);
        __syncthreads();

        const bf16* asrc = ring + (step % kStages) * kMmaStageElems + (warp_m * 64 + frag_row) * kMmaLd + frag_col;
        const bf16* bsrc = ring + (step % kStages) * kMmaStageElems + kMmaTM * kMmaLd + (warp_n * 32 + frag_row) * kMmaLd + frag_col;
#pragma unroll
        for (int kk = 0; kk < kMmaBK / 16; ++kk) {
            unsigned a[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ldmatrix_x4(a[i], asrc + i * 16 * kMmaLd + kk * 16);
            }
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                unsigned b[4];
                ldmatrix_x4(b, bsrc + pair * 16 * kMmaLd + kk * 16);
                const unsigned b_lo[2] = {b[0], b[2]};
                const unsigned b_hi[2] = {b[1], b[3]};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ::nvcuda::wmma::detail::mma_m16n8k16(acc[i][2 * pair], a[i], b_lo, acc[i][2 * pair]);
                    ::nvcuda::wmma::detail::mma_m16n8k16(acc[i][2 * pair + 1], a[i], b_hi, acc[i][2 * pair + 1]);
                }
            }
        }
        __syncthreads();
    }

    __pipeline_wait_prior(0);
    __syncthreads();
    bf16* c_tile = ring;
    {
        const int gq = lane >> 2;
        const int tq = lane & 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = warp_n * 32 + j * 8 + 2 * tq;
                const int n = n0 + col;
                const float b0 = (bias != nullptr && n < g.c_out) ? __ldg(bias + n) : 0.f;
                const float b1 = (bias != nullptr && n + 1 < g.c_out) ? __ldg(bias + n + 1) : 0.f;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = warp_m * 64 + i * 16 + gq + 8 * half;
                    *reinterpret_cast<unsigned*>(c_tile + row * kMmaLdC + col) =
                        pack_bf16x2(acc[i][j][2 * half] + b0, acc[i][j][2 * half + 1] + b1);
                }
            }
        }
    }
    __syncthreads();

    constexpr int kChunksOfRow = kMmaTN / 8;
    constexpr int kDrain = kMmaTM * kChunksOfRow;
    const bool whole_chunks = (g.c_out & 7) == 0;
#pragma unroll
    for (int i = 0; i < kDrain / kMmaThreads; ++i) {
        const int chunk = tid + i * kMmaThreads;
        const int r = chunk / kChunksOfRow;
        const int c = (chunk % kChunksOfRow) * 8;
        const int m = m0 + r;
        const int n = n0 + c;
        if (m >= g.rows_out || n >= g.c_out) continue;
        Lane box;
        // A row of no clip may be the next class's first: left as it is.
        if (lane_of(o_grid, g.lanes, m + g.o_base, box) < 0) continue;
        bf16* dst = o + static_cast<long long>(m) * g.c_out + n;
        const bf16* src = c_tile + r * kMmaLdC + c;
        if (whole_chunks) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (n + j < g.c_out) dst[j] = src[j];
            }
        }
    }
}

template <int kStages>
__global__ __launch_bounds__(kMmaThreads) void conv3d_mma(
    const bf16* __restrict__ x,
    const int* __restrict__ grid,
    const bf16* __restrict__ w,
    const float* __restrict__ bias,
    const bf16* __restrict__ cache,
    bf16* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g)
{
    extern __shared__ __align__(16) unsigned char conv_smem[];
    conv3d_mma_impl<kStages>(x, grid, w, bias, cache, o, o_grid, g, conv_smem);
}

// Each channel convolved alone, an output element a thread: the weight is
// `[C, taps]`, and a row no lane holds is left as it is. Its planes are `T`, summed
// in f32 and rounded once, as `conv3d_direct_impl`.
template <class T>
__device__ __forceinline__ void conv3d_depthwise_impl(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    const T* __restrict__ w,
    const float* __restrict__ bias,
    const T* __restrict__ cache,
    T* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= static_cast<long long>(g.rows_out) * g.c_out) return;
    const int m = static_cast<int>(e / g.c_out);
    const int n = static_cast<int>(e - static_cast<long long>(m) * g.c_out);
    const OutRow r = out_row(g, grid, o_grid, m);
    // A row of no clip may be the next class's first: left as it is.
    if (!r.live) return;
    float acc = 0.f;
    const int taps = g.kt * g.kh * g.kw;
    for (int tap = 0; tap < taps; ++tap) {
        int it, ih, iw;
        tap_of(g, tap, it, ih, iw);
        bool from_cache = false;
        const int src = tap_row(g, r, it, ih, iw, cache != nullptr, from_cache);
        if (src < 0) continue;
        const T* row = (from_cache ? cache : x) + static_cast<long long>(src) * g.c_in;
        acc += ld_f32(row + n) * ld_f32(w + static_cast<long long>(n) * taps + tap);
    }
    if (bias != nullptr) acc += bias[n];
    o[e] = Elem<T>::from_f32(acc);
}

template <class T>
__global__ void conv3d_depthwise(
    const T* __restrict__ x,
    const int* __restrict__ grid,
    const T* __restrict__ w,
    const float* __restrict__ bias,
    const T* __restrict__ cache,
    T* __restrict__ o,
    const int* __restrict__ o_grid,
    ConvGeom g)
{
    conv3d_depthwise_impl<T>(x, grid, w, bias, cache, o, o_grid, g);
}

__global__ void conv_weight_taps_major(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int c_out,
    int c_in,
    int taps)
{
    const long long total = static_cast<long long>(c_out) * c_in * taps;
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const long long pitch = static_cast<long long>(c_in) * taps;
    const int n = static_cast<int>(e / pitch);
    const int k = static_cast<int>(e - n * pitch);
    const int tap = k / c_in;
    const int c = k - tap * c_in;
    dst[e] = src[n * pitch + static_cast<long long>(c) * taps + tap];
}

}

// The pack's entries (`conv.poem`): a convolution's geometry as flat
// arguments, its planes bf16 or (the `_f16` entries) f16.
extern "C" __global__ __launch_bounds__(::pie::conv::kDirectThreads) void pie_conv3d_direct(
    const ::pie::bf16* __restrict__ x, const int* __restrict__ grid, const ::pie::bf16* __restrict__ w,
    const float* __restrict__ bias, const ::pie::bf16* __restrict__ cache, ::pie::bf16* __restrict__ o,
    const int* __restrict__ o_grid, int c_in, int c_out, int kt, int kh, int kw, int st, int sh,
    int sw, int pt, int ph, int pw, int causal, int replicate, int reflect, int lanes, int rows_out,
    int x_base, int o_base, int dt, int dh, int dw)
{
    const ::pie::conv::ConvGeom g{c_in, c_out, kt, kh, kw, st, sh, sw, pt, ph, pw, causal, replicate, reflect,
                                  lanes, rows_out, x_base, o_base, dt, dh, dw};
    ::pie::conv::conv3d_direct_impl<::pie::bf16, false>(x, grid, w, bias, cache, o, o_grid, g);
}

extern "C" __global__ __launch_bounds__(::pie::conv::kDirectThreads) void pie_conv3d_direct_f16(
    const ::pie::f16* __restrict__ x, const int* __restrict__ grid, const ::pie::f16* __restrict__ w,
    const float* __restrict__ bias, const ::pie::f16* __restrict__ cache, ::pie::f16* __restrict__ o,
    const int* __restrict__ o_grid, int c_in, int c_out, int kt, int kh, int kw, int st, int sh,
    int sw, int pt, int ph, int pw, int causal, int replicate, int reflect, int lanes, int rows_out,
    int x_base, int o_base, int dt, int dh, int dw)
{
    const ::pie::conv::ConvGeom g{c_in, c_out, kt, kh, kw, st, sh, sw, pt, ph, pw, causal, replicate, reflect,
                                  lanes, rows_out, x_base, o_base, dt, dh, dw};
    ::pie::conv::conv3d_direct_impl<::pie::f16, false>(x, grid, w, bias, cache, o, o_grid, g);
}

extern "C" __global__ __launch_bounds__(::pie::conv::kMmaThreads) void pie_conv3d_mma(
    const ::pie::bf16* __restrict__ x, const int* __restrict__ grid, const ::pie::bf16* __restrict__ w,
    const float* __restrict__ bias, const ::pie::bf16* __restrict__ cache, ::pie::bf16* __restrict__ o,
    const int* __restrict__ o_grid, int c_in, int c_out, int kt, int kh, int kw, int st, int sh,
    int sw, int pt, int ph, int pw, int causal, int replicate, int reflect, int lanes, int rows_out,
    int x_base, int o_base, int dt, int dh, int dw)
{
    extern __shared__ __align__(16) unsigned char conv_smem[];
    const ::pie::conv::ConvGeom g{c_in, c_out, kt, kh, kw, st, sh, sw, pt, ph, pw, causal, replicate, reflect,
                                  lanes, rows_out, x_base, o_base, dt, dh, dw};
    ::pie::conv::conv3d_mma_impl<3>(x, grid, w, bias, cache, o, o_grid, g, conv_smem);
}

extern "C" __global__ __launch_bounds__(::pie::conv::kDirectThreads) void pie_conv3d_depthwise(
    const ::pie::bf16* __restrict__ x, const int* __restrict__ grid, const ::pie::bf16* __restrict__ w,
    const float* __restrict__ bias, const ::pie::bf16* __restrict__ cache, ::pie::bf16* __restrict__ o,
    const int* __restrict__ o_grid, int c_in, int c_out, int kt, int kh, int kw, int st, int sh,
    int sw, int pt, int ph, int pw, int causal, int replicate, int reflect, int lanes, int rows_out,
    int x_base, int o_base, int dt, int dh, int dw)
{
    const ::pie::conv::ConvGeom g{c_in, c_out, kt, kh, kw, st, sh, sw, pt, ph, pw, causal, replicate, reflect,
                                  lanes, rows_out, x_base, o_base, dt, dh, dw};
    ::pie::conv::conv3d_depthwise_impl<::pie::bf16>(x, grid, w, bias, cache, o, o_grid, g);
}

extern "C" __global__ __launch_bounds__(::pie::conv::kDirectThreads) void pie_conv3d_depthwise_f16(
    const ::pie::f16* __restrict__ x, const int* __restrict__ grid, const ::pie::f16* __restrict__ w,
    const float* __restrict__ bias, const ::pie::f16* __restrict__ cache, ::pie::f16* __restrict__ o,
    const int* __restrict__ o_grid, int c_in, int c_out, int kt, int kh, int kw, int st, int sh,
    int sw, int pt, int ph, int pw, int causal, int replicate, int reflect, int lanes, int rows_out,
    int x_base, int o_base, int dt, int dh, int dw)
{
    const ::pie::conv::ConvGeom g{c_in, c_out, kt, kh, kw, st, sh, sw, pt, ph, pw, causal, replicate, reflect,
                                  lanes, rows_out, x_base, o_base, dt, dh, dw};
    ::pie::conv::conv3d_depthwise_impl<::pie::f16>(x, grid, w, bias, cache, o, o_grid, g);
}
