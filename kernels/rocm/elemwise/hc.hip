#pragma once

// Hyper-connections: a residual row carries M streams of H ([M][H]). mHC
// (DeepSeek-V4, GLM-5 Flash) projects the f32-normed row to 2M + M² logits:
// pre and post gates a stream and an M×M mix made doubly stochastic by
// Sinkhorn; stream j becomes post[j]·x + Σ_i comb[i][j]·stream_i. The
// gated-residual form (Qwen3.8 Flash Next) mixes and injects by sigmoid
// gates. f32 throughout, one rounding a store.

#include "prim/device.hip"
#include "prim/mfma.hip"
#include "include/window.h"

namespace pie::elemwise {

__device__ __forceinline__ float sigmoid(float z) { return 1.f / (1.f + expf(-z)); }

// The streams' kernels split each row along H: block (n, c) takes elements
// [c·8·BLOCK, (c+1)·8·BLOCK) of row n, every thread a pack of 8 when the
// launcher found the row 16-byte aligned (VEC) and otherwise 8 elements
// BLOCK apart. M (the stream count) is a template parameter, so the stream
// loops unroll and every stream's pack is in flight at once.

template <class T>
__device__ __forceinline__ void load8(const T* p, float (&v)[8]) {
    const Pack8<T> q = *reinterpret_cast<const Pack8<T>*>(p);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = to_f32(q.v[k]);
}

template <class T>
__device__ __forceinline__ void store8(T* p, const float (&v)[8]) {
    Pack8<T> q;
#pragma unroll
    for (int k = 0; k < 8; ++k) q.v[k] = from_f32<T>(v[k]);
    *reinterpret_cast<Pack8<T>*>(p) = q;
}

// The column h of chunk `chunk` the thread's k-th element is, and whether it
// is one: a pack's k-th lane when VEC, otherwise every BLOCK-th column.
template <int BLOCK, bool VEC>
__device__ __forceinline__ int column(int chunk, int k) {
    return VEC ? (chunk * BLOCK + static_cast<int>(threadIdx.x)) * 8 + k
               : chunk * BLOCK * 8 + k * BLOCK + static_cast<int>(threadIdx.x);
}

// mixes[row][o] = Σ_d normed[row][d]·hc_fn[o][d]: one block per (row, o),
// the fallback for a contraction the tiled form does not take.
template <int BLOCK = 256>
__device__ __forceinline__ void hc_project_rows(Live live, const float* __restrict__ normed,
                                                const float* __restrict__ hc_fn,
                                                float* __restrict__ mixes, int fan_in, int mix_hc)
{
    __shared__ float smem[BLOCK / kWave];
    const int o = static_cast<int>(blockIdx.x) % mix_hc;
    const int n = static_cast<int>(blockIdx.x) / mix_hc;
    if (live.past<long long>(n)) return;
    const long long row = n;
    const float* src = normed + row * fan_in;
    const float* w = hc_fn + static_cast<long long>(o) * fan_in;

    float local = 0.f;
    if (fan_in % 4 == 0 && aligned16(src) && aligned16(w)) {
        for (int d = threadIdx.x; d < fan_in / 4; d += BLOCK) {
            const float4 a = reinterpret_cast<const float4*>(src)[d];
            const float4 b = reinterpret_cast<const float4*>(w)[d];
            local += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int d = threadIdx.x; d < fan_in; d += BLOCK) local += src[d] * w[d];
    }
    const float total = block_sum(local, smem);
    if (threadIdx.x == 0) mixes[row * mix_hc + o] = total;
}

template <int BLOCK = 256>
__global__ __launch_bounds__(BLOCK) void hc_project(const float* __restrict__ normed,
                                                    const float* __restrict__ hc_fn,
                                                    float* __restrict__ mixes, int fan_in,
                                                    int mix_hc, FireWindow win)
{
    windowed<&hc_project_rows<BLOCK>>(win, by_rows(normed, fan_in), hc_fn, by_rows(mixes, mix_hc),
                                      fan_in, mix_hc);
}

// The mix projection as a K-sliced f32 MFMA product: block (s, t) takes
// rows [16·NT·t, +16·NT) of K slice s, its wavefronts interleaved 64 k a
// step, A and B read alike so the product matches. The tiles add in wave
// order; a slice's sums land in part[s] for `hc_project_sum` (one slice:
// the mixes). K a multiple of 64, operands 16-byte aligned.
template <int O, int NT, int WAVES>
__device__ __forceinline__ void hc_project_tiled_rows(Live live, const float* __restrict__ normed,
                                                      const float* __restrict__ hc_fn,
                                                      float* __restrict__ part,
                                                      float* __restrict__ mixes, int N, int K,
                                                      int per)
{
    constexpr int OT = (O + 15) / 16;
    __shared__ mfma_cd tiles[WAVES - 1][NT][OT][kWave];
    const int n0 = static_cast<int>(blockIdx.y) * 16 * NT;
    if (live.past<long long>(n0)) return;
    const int l = lane(), w = static_cast<int>(threadIdx.x) / kWave, r = l % 16, g = l / 16;
    // A row past the launch or its live rows reads the tile's first row; its
    // sums are never landed.
    bool lands[NT];
    const float* x[NT];
#pragma unroll
    for (int b = 0; b < NT; ++b) {
        const int n = n0 + 16 * b + r;
        lands[b] = n < N && !live.past<long long>(n);
        x[b] = normed + static_cast<long long>(lands[b] ? n : n0) * K + 4 * g;
    }
    const float* a[OT];
#pragma unroll
    for (int t = 0; t < OT; ++t) a[t] = hc_fn + static_cast<long long>(min(16 * t + r, O - 1)) * K + 4 * g;

    mfma_cd acc[NT][OT];
#pragma unroll
    for (int b = 0; b < NT; ++b) {
#pragma unroll
        for (int t = 0; t < OT; ++t) acc[b][t] = mfma_zero();
    }
    const int begin = static_cast<int>(blockIdx.x) * per;
    const int end = min(K, begin + per);
    for (int kb = begin + 64 * w; kb < end; kb += 64 * WAVES) {
        float4 xv[NT][4];
        float4 av[OT][4];
#pragma unroll
        for (int b = 0; b < NT; ++b) {
#pragma unroll
            for (int u = 0; u < 4; ++u) xv[b][u] = *reinterpret_cast<const float4*>(x[b] + kb + 16 * u);
        }
#pragma unroll
        for (int t = 0; t < OT; ++t) {
#pragma unroll
            for (int u = 0; u < 4; ++u) av[t][u] = *reinterpret_cast<const float4*>(a[t] + kb + 16 * u);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int b = 0; b < NT; ++b) {
#pragma unroll
                for (int t = 0; t < OT; ++t) {
                    acc[b][t] = mfma4_f32(av[t][u].x, xv[b][u].x, acc[b][t]);
                    acc[b][t] = mfma4_f32(av[t][u].y, xv[b][u].y, acc[b][t]);
                    acc[b][t] = mfma4_f32(av[t][u].z, xv[b][u].z, acc[b][t]);
                    acc[b][t] = mfma4_f32(av[t][u].w, xv[b][u].w, acc[b][t]);
                }
            }
        }
    }
    if (w > 0) {
#pragma unroll
        for (int b = 0; b < NT; ++b) {
#pragma unroll
            for (int t = 0; t < OT; ++t) tiles[w - 1][b][t][l] = acc[b][t];
        }
    }
    lds_barrier();
    if (w > 0) return;
#pragma unroll
    for (int b = 0; b < NT; ++b) {
        if (!lands[b]) continue;
        const int n = n0 + 16 * b + r;
#pragma unroll
        for (int v = 0; v < WAVES - 1; ++v) {
#pragma unroll
            for (int t = 0; t < OT; ++t) acc[b][t] += tiles[v][b][t][l];
        }
        // The lane's cells: outputs 16t + 4g + e of row n.
        float* dst = part != nullptr
                         ? part + (static_cast<long long>(blockIdx.x) * N + n) * O
                         : mixes + static_cast<long long>(n) * O;
#pragma unroll
        for (int t = 0; t < OT; ++t) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int o = 16 * t + 4 * g + e;
                if (o < O) dst[o] = acc[b][t][e];
            }
        }
    }
}

template <int O, int NT, int WAVES>
__global__ __launch_bounds__(WAVES * 64) void hc_project_tiled(
    const float* __restrict__ normed, const float* __restrict__ hc_fn, float* __restrict__ part,
    float* __restrict__ mixes, int N, int K, int per, FireWindow win)
{
    windowed<&hc_project_tiled_rows<O, NT, WAVES>>(win, by_rows(normed, K), hc_fn, part,
                                                   by_rows(mixes, O), N, K, per);
}

// The K slices' sums in slice order: mixes[row][o] = Σ_s part[s][n][o],
// every slice's load in flight at once.
template <int O, int S>
__device__ __forceinline__ void hc_project_sum_rows(Live live, const float* __restrict__ part,
                                                    float* __restrict__ mixes, int N)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N * O) return;
    const int n = idx / O;
    if (live.past<long long>(n)) return;
    const long long stride = static_cast<long long>(N) * O;
    const float* p = part + idx;
    float v[S];
#pragma unroll
    for (int s = 0; s < S; ++s) v[s] = p[s * stride];
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < S; ++s) acc += v[s];
    mixes[static_cast<long long>(n) * O + (idx - n * O)] = acc;
}

template <int O, int S>
__global__ void hc_project_sum(const float* __restrict__ part, float* __restrict__ mixes, int N,
                               FireWindow win)
{
    windowed<&hc_project_sum_rows<O, S>>(win, part, by_rows(mixes, O), N);
}

// Every stream of a row starts as the row: output[row][m][h] = input[row][h],
// block (n, c) over chunk c of row n.
template <class T, int M, int BLOCK, bool VEC>
__device__ __forceinline__ void hc_expand_rows(Live live, const T* __restrict__ input,
                                               T* __restrict__ output, int H)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const int chunk = static_cast<int>(blockIdx.y);
    const T* src = input + row * H;
    T* dst = output + row * M * H;
    if constexpr (VEC) {
        const int h = column<BLOCK, VEC>(chunk, 0);
        if (h >= H) return;
        const b128 v = *reinterpret_cast<const b128*>(src + h);
#pragma unroll
        for (int m = 0; m < M; ++m) *reinterpret_cast<b128*>(dst + static_cast<long long>(m) * H + h) = v;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = column<BLOCK, VEC>(chunk, k);
            if (h >= H) continue;
            const T v = src[h];
#pragma unroll
            for (int m = 0; m < M; ++m) dst[static_cast<long long>(m) * H + h] = v;
        }
    }
}

template <class T, int M, int BLOCK, bool VEC>
__global__ __launch_bounds__(BLOCK) void hc_expand(const T* __restrict__ input,
                                                   T* __restrict__ output, int H, FireWindow win)
{
    windowed<&hc_expand_rows<T, M, BLOCK, VEC>>(win, by_rows(input, H),
                                                by_rows(output, M * H),
                                                H);
}

}  // namespace pie::elemwise
