#pragma once

// out[n] = act · weight[n] (+ beta·out[n]) (+ bias[n]): the one-row
// projection a decode step runs. Weight rows are K bf16, K a multiple of 8,
// loaded 16 bytes per lane; f32 accumulation.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::linear {

constexpr int kGemvUnroll = 4;

// The dot product of `vectors` 8-element packs starting at lane `first`,
// stepping `stride` packs: this lane's share of one row.
__device__ __forceinline__ float dot_packs(const Pack8<bf16>* __restrict__ w,
                                           const Pack8<bf16>* __restrict__ x, int vectors,
                                           int first, int stride) {
    float acc = 0.f;
    int i = first;
    for (; i + stride * (kGemvUnroll - 1) < vectors; i += stride * kGemvUnroll) {
        Pack8<bf16> wv[kGemvUnroll], xv[kGemvUnroll];
#pragma unroll
        for (int u = 0; u < kGemvUnroll; ++u) {
            wv[u] = w[i + stride * u];
            xv[u] = x[i + stride * u];
        }
#pragma unroll
        for (int u = 0; u < kGemvUnroll; ++u)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc += to_f32(wv[u].v[j]) * to_f32(xv[u].v[j]);
    }
    for (; i < vectors; i += stride) {
        const Pack8<bf16> wv = w[i], xv = x[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += to_f32(wv.v[j]) * to_f32(xv.v[j]);
    }
    return acc;
}

__device__ __forceinline__ void gemv_store(bf16* out, const bf16* bias, int row, float acc, float beta) {
    if (beta != 0.f) acc += beta * to_f32(out[row]);
    float v = to_f32(from_f32<bf16>(acc));
    if (bias != nullptr) v += to_f32(bias[row]);
    out[row] = from_f32<bf16>(v);
}

// Block (kWave, WAVES). SPLIT = false: each wavefront owns a row, WAVES rows
// a block. SPLIT = true: the block owns a row and its WAVES wavefronts split
// K, for a short N that would not fill the device a wavefront per row.
template <int WAVES, bool SPLIT>
__global__ __launch_bounds__(kWave* WAVES) void gemv_bf16(const bf16* __restrict__ weight,
                                                          const bf16* __restrict__ act,
                                                          const bf16* __restrict__ bias,
                                                          bf16* __restrict__ out, int N, int K,
                                                          float beta) {
    const int wave = threadIdx.y;
    const int row = SPLIT ? blockIdx.x : blockIdx.x * WAVES + wave;
    if (row >= N) return;
    const auto* w = reinterpret_cast<const Pack8<bf16>*>(weight + static_cast<long long>(row) * K);
    const auto* x = reinterpret_cast<const Pack8<bf16>*>(act);
    const int vectors = K / 8;
    if constexpr (SPLIT) {
        __shared__ float partial[WAVES];
        const float acc = wave_sum(dot_packs(w, x, vectors, wave * kWave + lane(), WAVES * kWave));
        if (lane() == 0) partial[wave] = acc;
        __syncthreads();
        if (wave == 0 && lane() == 0) {
            float total = 0.f;
#pragma unroll
            for (int i = 0; i < WAVES; ++i) total += partial[i];
            gemv_store(out, bias, row, total, beta);
        }
    } else {
        const float acc = wave_sum(dot_packs(w, x, vectors, lane(), kWave));
        if (lane() == 0) gemv_store(out, bias, row, acc, beta);
    }
}

// ------------------------------------------------------------- skinny --

// y = act · Wᵀ for ≤ 8 decode rows, streaming the weight once: the
// activation in LDS, the weight in non-temporal 16-byte reads UNRL deep, the
// products on the 4x4x4 core whose block diagonal holds each lane's dot.
// Persistent: a block a CU walks the weight rows.
typedef short skinny_ab __attribute__((ext_vector_type(4)));
typedef float skinny_cd __attribute__((ext_vector_type(4)));
typedef int skinny_v4 __attribute__((ext_vector_type(4)));

template <int CTRL>
__device__ __forceinline__ float dpp_add(float acc, float v) {
    return acc + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xf, 0xf, true));
}

// The sum of the lanes' diagonal cells, landed in lane 63.
__device__ __forceinline__ float skinny_reduce(skinny_cd d) {
    float a = d[0];
    a = dpp_add<0x101>(a, d[1]);  // row_shl:1
    a = dpp_add<0x102>(a, d[2]);  // row_shl:2
    a = dpp_add<0x103>(a, d[3]);  // row_shl:3  → lane 4b holds block b
    a = dpp_add<0x104>(a, a);     // row_shl:4
    a = dpp_add<0x108>(a, a);     // row_shl:8  → lane 16r holds row r
    a = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, a), 0x11f, 0xf, 0xf, true));  // row_shr:15
    a = dpp_add<0x142>(a, a);     // row_bcast:15
    a = dpp_add<0x143>(a, a);     // row_bcast:31
    return a;
}

// The skinny kernel's epilogue. SWIGLU and GEGLU read a packed [gate | up]
// bank of 2N rows, output column n being act(g)·u of rows n and N + n, each
// rounded to bf16 first as the unfused projection would store them;
// SOFTCAP lands cap·tanh(v / cap) of the rounded product; F32 the product
// unrounded into an f32 `out`.
constexpr int kSkinnyStore = 0;
constexpr int kSkinnySwiglu = 1;
constexpr int kSkinnyGeglu = 2;
constexpr int kSkinnySoftcap = 3;
constexpr int kSkinnyF32 = 4;  // the f32 product as it is (`out` an f32 plane)

template <int EPI>
__device__ __forceinline__ void skinny_put(bf16* out, long long at, float v) {
    if constexpr (EPI == kSkinnyF32) {
        reinterpret_cast<float*>(out)[at] = v;
    } else {
        out[at] = from_f32<bf16>(v);
    }
}

// The rows a NORM skinny kernel multiplies, normed where it stages them:
// `h = x + y` (landed in `y_out` by the first block, a plane of its own),
// then `h · rsqrt(mean(h²) + eps) · w` (w + 1 under `plus_one`; landed in
// `out` by the first block too, for the rows' other readers), each rounded
// to bf16 as `ResidualAddRmsnorm` lands them. Every block norms its own
// copy; none waits on another. A PRE stage norms `x` first,
// `x · rsqrt(mean(x²) + pre_eps) · pre_w` rounded to bf16 as `Rmsnorm` lands
// it (landed in `t_out` by the first block where given), and adds that.
struct SkinnyNorm {
    const bf16* x;
    const bf16* y;
    const bf16* w;
    bf16* y_out;
    bf16* out;
    float eps;
    int plus_one;
    const bf16* pre_w = nullptr;
    bf16* t_out = nullptr;
    float pre_eps = 0.f;
    int pre_plus_one = 0;
};

// Stages `ROWS` rows normed as `SkinnyNorm` says into `dst`, a row every
// `pitch` packs (K / 8, or past it to spread the rows over LDS banks): every
// row in one pass, each summed as
// `residual_add_rmsnorm`'s packed path sums it, so a product over them lands
// the unfused path's bits. `t` of `threads` is the calling thread; `sums`
// is LDS for ROWS x kNormGroups floats (a row's first then holds its inverse
// root). Ends past a barrier. Under PRE `pre` is `SkinnyNorm`'s pre-norm
// and `sums` holds ROWS floats more, the rows' pre-norm inverse roots.
constexpr int kNormBlock = 256, kNormPpt = 4, kNormGroups = kNormBlock / kWave;
template <int ROWS, bool WINDOWED = false, bool PRE = false>
__device__ __forceinline__ void skinny_norm_stage(const bf16* __restrict__ nx, const bf16* __restrict__ ny,
                                                  const bf16* __restrict__ nw, bf16* __restrict__ ny_out,
                                                  bf16* __restrict__ nout, float eps, int plus_one, int K, int pitch,
                                                  int t, int threads, b128* dst, float* sums, int live_rows = ROWS,
                                                  const SkinnyNorm pre = {}) {
    if constexpr (WINDOWED) {
        if (live_rows <= 0) return;
        if (live_rows > ROWS) live_rows = ROWS;
    }
    const int packs = K / 8, l = lane();
    const int pairs = ROWS * packs;
    const b128* xg = reinterpret_cast<const b128*>(nx);
    const b128* yg = reinterpret_cast<const b128*>(ny);
    const b128* wg = reinterpret_cast<const b128*>(nw);
    b128* og = reinterpret_cast<b128*>(ny_out);
    const int live = (min(packs, kNormBlock) + kWave - 1) / kWave, span = live * kWave;
    float* pre_inv = sums + ROWS * kNormGroups;
    if constexpr (PRE) {
        for (int i = t; i < ROWS * kNormGroups; i += threads)
            if (i % kNormGroups >= live) sums[i] = 0.f;
        for (int item = t; item < ROWS * span; item += threads) {
            int row = 0;
            int v = item;
            if constexpr (ROWS > 1) {
                row = item / span;
                v = item - row * span;
            }
            float local = 0.f;
            bool active = true;
            if constexpr (WINDOWED && ROWS > 1) {
                active = row < live_rows;
            }
            if (active) {
#pragma unroll
                for (int p = 0; p < kNormPpt; ++p) {
                    const int i = v + p * kNormBlock;
                    if (i < packs) {
                        const b128 xv = xg[row * packs + i];
                        const bf16* xe = reinterpret_cast<const bf16*>(&xv);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float h = to_f32(xe[e]);
                            local = fmaf(h, h, local);
                        }
                    }
                }
            }
            const float total = wave_sum(local);
            if (l == 0) sums[row * kNormGroups + v / kWave] = total;
        }
        __syncthreads();
        if (t < ROWS) {
            float total = 0.f;
            for (int w = 0; w < kNormGroups; ++w) total += sums[t * kNormGroups + w];
            pre_inv[t] = rsqrtf(total / static_cast<float>(K) + pre.pre_eps);
        }
        __syncthreads();
    }
    for (int i = t; i < ROWS * kNormGroups; i += threads)
        if (i % kNormGroups >= live) sums[i] = 0.f;
    for (int item = t; item < ROWS * span; item += threads) {
        int row = 0;
        int v = item;
        if constexpr (ROWS > 1) {
            row = item / span;
            v = item - row * span;
        }
        float local = 0.f;
        bool active = true;
        if constexpr (WINDOWED && ROWS > 1) {
            active = row < live_rows;
        }
        if (active) {
#pragma unroll
            for (int p = 0; p < kNormPpt; ++p) {
                const int i = v + p * kNormBlock;
                if (i < packs) {
                    const int g = row * packs + i;
                    b128 xv = xg[g];
                    const b128 yv = yg[g];
                    if constexpr (PRE) {
                        const float inv = pre_inv[row];
                        const b128 pv = reinterpret_cast<const b128*>(pre.pre_w)[i];
                        bf16* xm = reinterpret_cast<bf16*>(&xv);
                        const bf16* pe = reinterpret_cast<const bf16*>(&pv);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float w = to_f32(pe[e]) + (pre.pre_plus_one ? 1.f : 0.f);
                            xm[e] = from_f32<bf16>(to_f32(xm[e]) * inv * w);
                        }
                        if (blockIdx.x == 0 && pre.t_out != nullptr) reinterpret_cast<b128*>(pre.t_out)[g] = xv;
                    }
                    const bf16* xe = reinterpret_cast<const bf16*>(&xv);
                    const bf16* ye = reinterpret_cast<const bf16*>(&yv);
                    b128 hv;
                    bf16* he = reinterpret_cast<bf16*>(&hv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) he[e] = from_f32<bf16>(to_f32(ye[e]) + to_f32(xe[e]));
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float h = to_f32(he[e]);
                        local += h * h;
                    }
                    dst[row * pitch + i] = hv;
                    if (blockIdx.x == 0 && og != nullptr) og[g] = hv;
                }
            }
        }
        const float total = wave_sum(local);
        if (l == 0) sums[row * kNormGroups + v / kWave] = total;
    }
    __syncthreads();
    if (t < ROWS) {
        float total = 0.f;
        for (int w = 0; w < kNormGroups; ++w) total += sums[t * kNormGroups + w];
        sums[t * kNormGroups] = rsqrtf(total / static_cast<float>(K) + eps);
    }
    __syncthreads();
    for (int g = t; g < pairs; g += threads) {
        int row = 0;
        int i = g;
        if constexpr (ROWS > 1) {
            row = g / packs;
            i = g - row * packs;
        }
        const int at = row * pitch + i;
        bool active = true;
        if constexpr (WINDOWED && ROWS > 1) {
            active = row < live_rows;
        }
        if (active) {
            const float inv = sums[row * kNormGroups];
            b128 hv = dst[at];
            const b128 wv = wg[i];
            bf16* he = reinterpret_cast<bf16*>(&hv);
            const bf16* we = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float w = to_f32(we[e]) + (plus_one ? 1.f : 0.f);
                he[e] = from_f32<bf16>(to_f32(he[e]) * inv * w);
            }
            dst[at] = hv;
            if (blockIdx.x == 0 && nout != nullptr) reinterpret_cast<b128*>(nout)[g] = hv;
        } else {
            dst[at] = b128{};
        }
    }
    __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void skinny_norm_stage(const SkinnyNorm norm, int K, int pitch, int t, int threads, b128* dst,
                                                  float* sums) {
    skinny_norm_stage<ROWS, false>(norm.x, norm.y, norm.w, norm.y_out, norm.out, norm.eps, norm.plus_one, K, pitch, t,
                                   threads, dst, sums, ROWS);
}

template <int ROWS, int YT, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false, bool NORM = false,
          bool WINDOWED = false, bool PRE = false>
__device__ __forceinline__ void skinny_bf16_body(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                 bf16* __restrict__ out, int N, int K, int waves, float cap,
                                                 const bf16* __restrict__ nx, const bf16* __restrict__ ny,
                                                 const bf16* __restrict__ nw, bf16* __restrict__ ny_out,
                                                 bf16* __restrict__ nout, float eps, int plus_one, int live_rows,
                                                 const SkinnyNorm pre = {}) {
    constexpr bool SWIGLU = EPI == kSkinnySwiglu || EPI == kSkinnyGeglu;  // two weight rows a column
    constexpr int WR = SWIGLU ? 2 * YT : YT;  // weight rows a wavefront streams
    static_assert(!NORM || !ACT_G, "a normed activation stages in LDS");
    if constexpr (WINDOWED) {
        if (live_rows <= 0) return;
        if (live_rows > ROWS) live_rows = ROWS;
    }
    extern __shared__ b128 act_s[];
    const int wave = threadIdx.y, l = lane();
    const int packs = K / 8;
    const b128* act_g = reinterpret_cast<const b128*>(act);
    // A normed activation stages behind two barriers: put this wavefront's
    // first weight round in flight ahead of them, so the stream is not held
    // back by the norm. One row only: past it the held round spills (a
    // two-row GLU, four rows of anything).
    constexpr bool PREFETCH = NORM && ROWS == 1;
    const int n_first = (blockIdx.x * waves + wave) * YT;
    skinny_v4 wpre[WR][UNRL];
    if constexpr (PREFETCH) {
        if (wave < waves && n_first < N) {
#pragma unroll
            for (int u = 0; u < UNRL; ++u) {
                const int p = min(u * kWave + l, packs - 1);
#pragma unroll
                for (int y = 0; y < WR; ++y) {
                    const int row = min(n_first + y % YT, N - 1) + (y >= YT ? N : 0);
                    wpre[y][u] = __builtin_nontemporal_load(
                        reinterpret_cast<const skinny_v4*>(weight + static_cast<long long>(row) * K) + p);
                }
            }
        }
    }
    if constexpr (NORM) {
        __shared__ float sums[ROWS * kNormGroups + (PRE ? ROWS : 0)];
        skinny_norm_stage<ROWS, WINDOWED, PRE>(nx, ny, nw, ny_out, nout, eps, plus_one, K, packs, wave * kWave + l,
                                               blockDim.y * kWave, act_s, sums, live_rows, pre);
    } else if constexpr (!ACT_G) {
        if constexpr (WINDOWED && ROWS > 1) {
            const int live_packs = live_rows * packs;
            for (int i = wave * kWave + l; i < ROWS * packs; i += blockDim.y * kWave) {
                if (i < live_packs) {
                    act_s[i] = act_g[i];
                } else {
                    act_s[i] = b128{};
                }
            }
        } else {
            for (int i = wave * kWave + l; i < ROWS * packs; i += blockDim.y * kWave) act_s[i] = act_g[i];
        }
        __syncthreads();
    }
    if (wave >= waves) return;
    constexpr int STEP = kWave * UNRL;  // packs a wavefront walks a round
    for (int n0 = (blockIdx.x * waves + wave) * YT; n0 < N; n0 += gridDim.x * waves * YT) {
        skinny_cd acc[ROWS][WR];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int y = 0; y < WR; ++y) acc[r][y] = skinny_cd{0.f, 0.f, 0.f, 0.f};
        const skinny_v4* wr[WR];
#pragma unroll
        for (int y = 0; y < WR; ++y) {
            const int row = min(n0 + y % YT, N - 1) + (y >= YT ? N : 0);
            wr[y] = reinterpret_cast<const skinny_v4*>(weight + static_cast<long long>(row) * K);
        }
        for (int p0 = 0; p0 < packs; p0 += STEP) {
            skinny_v4 wv[WR][UNRL];
            b128 xv[ROWS][UNRL];
            if (PREFETCH && n0 == n_first && p0 == 0) {
#pragma unroll
                for (int u = 0; u < UNRL; ++u)
#pragma unroll
                    for (int y = 0; y < WR; ++y) wv[y][u] = wpre[y][u];
            } else {
#pragma unroll
                for (int u = 0; u < UNRL; ++u) {
                    const int p = min(p0 + u * kWave + l, packs - 1);
#pragma unroll
                    for (int y = 0; y < WR; ++y) wv[y][u] = __builtin_nontemporal_load(wr[y] + p);
                }
            }
#pragma unroll
            for (int u = 0; u < UNRL; ++u) {
                const int p = p0 + u * kWave + l;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if constexpr (ACT_G) {
                        if constexpr (WINDOWED && ROWS > 1) {
                            const int rr = min(r, live_rows - 1);
                            const b128 x = act_g[rr * packs + min(p, packs - 1)];
                            xv[r][u] = (p < packs && r < live_rows) ? x : b128{};
                        } else {
                            // The activation stays in L2: an unguarded load (clamped), zeroed past K.
                            const b128 x = act_g[r * packs + min(p, packs - 1)];
                            xv[r][u] = p < packs ? x : b128{};
                        }
                    } else {
                        xv[r][u] = p < packs ? act_s[r * packs + p] : b128{};
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < UNRL; ++u)
#pragma unroll
                for (int r = 0; r < ROWS; ++r)
#pragma unroll
                    for (int y = 0; y < WR; ++y) {
                        const skinny_ab* x4 = reinterpret_cast<const skinny_ab*>(&xv[r][u]);
                        const skinny_ab* w4 = reinterpret_cast<const skinny_ab*>(&wv[y][u]);
                        acc[r][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x4[0], w4[0], acc[r][y], 0, 0, 0);
                        acc[r][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x4[1], w4[1], acc[r][y], 0, 0, 0);
                    }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int y = 0; y < YT; ++y) {
                float v = skinny_reduce(acc[r][y]);
                if constexpr (SWIGLU) {
                    const float g = to_f32(from_f32<bf16>(v));
                    const float u = to_f32(from_f32<bf16>(skinny_reduce(acc[r][YT + y])));
                    if constexpr (EPI == kSkinnyGeglu) {
                        v = 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
                    } else {
                        v = g / (1.f + __expf(-g)) * u;
                    }
                } else if constexpr (EPI == kSkinnySoftcap) {
                    v = cap * tanhf(to_f32(from_f32<bf16>(v)) * (1.f / cap));
                }
                if constexpr (WINDOWED && ROWS > 1) {
                    if (l == kWave - 1 && r < live_rows && n0 + y < N) {
                        skinny_put<EPI>(out, static_cast<long long>(r) * N + n0 + y, v);
                    }
                } else {
                    if (l == kWave - 1 && n0 + y < N) {
                        skinny_put<EPI>(out, static_cast<long long>(r) * N + n0 + y, v);
                    }
                }
            }
    }
}

template <int ROWS, int YT, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false, bool NORM = false>
__global__ __launch_bounds__(1024) void skinny_bf16(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                    bf16* __restrict__ out, int N, int K, int waves, float cap,
                                                    const SkinnyNorm norm) {
    if constexpr (NORM) {
        skinny_bf16_body<ROWS, YT, UNRL, EPI, ACT_G, true, false>(
            weight, act, out, N, K, waves, cap,
            norm.x, norm.y, norm.w, norm.y_out, norm.out, norm.eps, norm.plus_one, ROWS);
    } else {
        skinny_bf16_body<ROWS, YT, UNRL, EPI, ACT_G, false, false>(
            weight, act, out, N, K, waves, cap,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, 0, ROWS);
    }
}

// Flat-arg Tier-1 `.poem` wrappers for fused residual_add + rmsnorm + skinny GEMV
// (with optional SwiGLU epilogue) and plain/SwiGLU skinny GEMV under `PieWindow`.
template <int ROWS, int YT, int UNRL, int EPI>
__device__ __forceinline__ void pie_skinny_norm_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ x,
    const bf16* __restrict__ y, const bf16* __restrict__ norm_w, bf16* __restrict__ y_out,
    bf16* __restrict__ norm_out, bf16* __restrict__ out, u32 host_live_rows, int N, int K,
    int waves, float eps, int plus_one, int out_uses_win) {
    const int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    skinny_bf16_body<ROWS, YT, UNRL, EPI, false, true, true>(
        weight, nullptr, out, N, K, waves, 0.f,
        x, y, norm_w,
        y_out,
        norm_out,
        eps, plus_one, lands);
}

template <int ROWS, int YT, int UNRL, int EPI = kSkinnyStore>
__global__ __launch_bounds__(1024) void pie_skinny_norm_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ x, const bf16* __restrict__ y,
        const bf16* __restrict__ norm_w, bf16* __restrict__ y_out, bf16* __restrict__ norm_out,
        bf16* __restrict__ out, FireWindow win, u32 host_live_rows, int N, int K, int waves,
        float eps, int plus_one, int out_uses_win) {
    windowed<&pie_skinny_norm_bf16_rows<ROWS, YT, UNRL, EPI>>(
        win, weight, by_rows(x, K), by_rows(y, K), norm_w, by_rows(y_out, K), by_rows(norm_out, K),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, waves, eps,
        plus_one, out_uses_win);
}

// `pie_skinny_norm_bf16` with `x` RMSNormed ahead of the residual add (by
// `pre_w`, `pre_eps`, `pre_plus_one`; the normed rows landed in `t_out` by
// the first block where given): one to four rows of an MLP's gate_up behind
// a post-norm residual.
template <int ROWS, int YT, int UNRL, int EPI>
__device__ __forceinline__ void pie_skinny_prenorm_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ x,
    const bf16* __restrict__ y, const bf16* __restrict__ pre_w, const bf16* __restrict__ norm_w,
    bf16* __restrict__ t_out, bf16* __restrict__ y_out, bf16* __restrict__ norm_out,
    bf16* __restrict__ out, u32 host_live_rows, int N, int K, int waves, float pre_eps,
    int pre_plus_one, float eps, int plus_one, int out_uses_win) {
    const int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    SkinnyNorm pre{};
    pre.pre_w = pre_w;
    pre.t_out = t_out;
    pre.pre_eps = pre_eps;
    pre.pre_plus_one = pre_plus_one;
    skinny_bf16_body<ROWS, YT, UNRL, EPI, false, true, true, true>(
        weight, nullptr, out, N, K, waves, 0.f,
        x, y, norm_w,
        y_out,
        norm_out,
        eps, plus_one, lands, pre);
}

template <int ROWS, int YT, int UNRL, int EPI = kSkinnyStore>
__global__ __launch_bounds__(1024) void pie_skinny_prenorm_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ x, const bf16* __restrict__ y,
        const bf16* __restrict__ pre_w, const bf16* __restrict__ norm_w, bf16* __restrict__ t_out,
        bf16* __restrict__ y_out, bf16* __restrict__ norm_out, bf16* __restrict__ out,
        FireWindow win, u32 host_live_rows, int N, int K, int waves, float pre_eps,
        int pre_plus_one, float eps, int plus_one, int out_uses_win) {
    windowed<&pie_skinny_prenorm_bf16_rows<ROWS, YT, UNRL, EPI>>(
        win, weight, by_rows(x, K), by_rows(y, K), pre_w, norm_w, by_rows(t_out, K),
        by_rows(y_out, K), by_rows(norm_out, K),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, waves, pre_eps,
        pre_plus_one, eps, plus_one, out_uses_win);
}

template <int ROWS, int YT, int UNRL, int EPI, bool ACT_G>
__device__ __forceinline__ void pie_skinny_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ act,
    bf16* __restrict__ out, u32 host_live_rows, int N, int K, int waves, float cap,
    int act_uses_win, int out_uses_win) {
    const int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    skinny_bf16_body<ROWS, YT, UNRL, EPI, ACT_G, false, true>(
        weight, act, out, N, K, waves, cap,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, 0, lands);
}

template <int ROWS, int YT, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false>
__global__ __launch_bounds__(1024) void pie_skinny_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ act, bf16* __restrict__ out,
        FireWindow win, u32 host_live_rows, int N, int K, int waves, float cap, int act_uses_win,
        int out_uses_win) {
    windowed<&pie_skinny_bf16_rows<ROWS, YT, UNRL, EPI, ACT_G>>(
        win, weight, by_rows(act, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, waves, cap,
        act_uses_win, out_uses_win);
}

// ------------------------------------------------------------ skinny4 --

// The skinny projection with the 4x4x4 core doing whole products: lane i of
// a block holds activation row i (A) and weight row n0 + i (B) at the
// block's chunk, so D[r][j] is a real partial dot; up to four rows an MFMA.
// KS wavefronts split a tile's K and meet in LDS in slice order. The
// activation sits in LDS (rows padded a chunk for the banks) or L2 (ACT_G).
// `live_rows` (at most ROWS) bounds the rows read and stored: the rest
// stage as zeros and store nothing. The unwindowed kernel passes ROWS.
// NORM stages the rows as `norm` says (residual add, then RMSNorm) in
// place of `act`, as the diagonal kernel's normed path stages them; the
// norm's sums sit past the staged rows (ROWS x kNormGroups floats).
template <int ROWS, int G, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false, int KS = 1, bool NORM = false>
__device__ __forceinline__ void skinny4_bf16_body(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                  bf16* __restrict__ out, int N, int K, int waves, float cap,
                                                  int live_rows, const SkinnyNorm norm = {}) {
    static_assert(!(NORM && ACT_G), "a normed activation stages in LDS");
    constexpr bool SWIGLU = EPI == kSkinnySwiglu || EPI == kSkinnyGeglu;
    constexpr int WG = SWIGLU ? 2 * G : G;  // four-row weight groups a wavefront streams
    constexpr int RB = (ROWS + 3) / 4;      // four-row activation blocks
    constexpr int CELLS = RB * WG * 4;      // a lane's sums
    extern __shared__ b128 act_s[];
    const int wave = threadIdx.y, l = lane();
    const int blk = l >> 2, i = l & 3;
    const int packs = K / 8;
    const int stride = packs + 1;  // LDS row stride in packs
    const b128* act_g = reinterpret_cast<const b128*>(act);
    if constexpr (NORM) {
        skinny_norm_stage<ROWS, true>(norm.x, norm.y, norm.w, norm.y_out, norm.out, norm.eps, norm.plus_one, K,
                                      stride, wave * kWave + l, blockDim.y * kWave, act_s,
                                      reinterpret_cast<float*>(act_s + ROWS * stride), live_rows);
    } else if constexpr (!ACT_G) {
        for (int e = wave * kWave + l; e < live_rows * packs; e += blockDim.y * kWave) {
            const int r = e / packs;
            act_s[r * stride + (e - r * packs)] = act_g[e];
        }
        for (int e = live_rows * packs + wave * kWave + l; e < ROWS * packs; e += blockDim.y * kWave) {
            const int r = e / packs;
            act_s[r * stride + (e - r * packs)] = b128{};
        }
        __syncthreads();
    }
    // The slices' sums, past the staged activation.
    float* red = reinterpret_cast<float*>(act_s + (ACT_G ? 0 : ROWS * stride));
    // This lane's activation row in each block, clamped (rows past ROWS are zeroed).
    int arow[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) arow[rb] = min(4 * rb + i, live_rows - 1);
    const int ks = KS == 1 ? 0 : wave % KS;
    const int tpb = waves / KS;  // tiles a block a round
    const int tw = wave / KS;
    // This slice's chunks: whole rounds of 16, the last slice short.
    const int per = ((packs + KS - 1) / KS + 15) / 16 * 16;
    const int cb = ks * per, ce = min(cb + per, packs);
    constexpr int STEP = 16 * UNRL;  // chunks a row walks a round
    constexpr int TROWS = 4 * G;
    // Tiles deal round the blocks first (a short bank still spreads over
    // every CU), then round each block's tile slots.
    const int tiles = (N + TROWS - 1) / TROWS;
    for (int t0 = 0; t0 < tiles; t0 += gridDim.x * tpb) {
        const int n0 = (t0 + tw * gridDim.x + blockIdx.x) * TROWS;
        const bool valid = n0 < N;
        skinny_cd acc[RB][WG];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int g = 0; g < WG; ++g) acc[rb][g] = skinny_cd{0.f, 0.f, 0.f, 0.f};
        if (valid) {
            const skinny_v4* wr[WG];
#pragma unroll
            for (int g = 0; g < WG; ++g) {
                const int row = min(n0 + 4 * (g % G) + i, N - 1) + (g >= G ? N : 0);
                wr[g] = reinterpret_cast<const skinny_v4*>(weight + static_cast<long long>(row) * K);
            }
            for (int c0 = cb; c0 < ce; c0 += STEP) {
                skinny_v4 wv[WG][UNRL];
                b128 xv[RB][UNRL];
#pragma unroll
                for (int u = 0; u < UNRL; ++u) {
                    const int c = min(c0 + u * 16 + blk, ce - 1);
#pragma unroll
                    for (int g = 0; g < WG; ++g) wv[g][u] = __builtin_nontemporal_load(wr[g] + c);
                }
#pragma unroll
                for (int u = 0; u < UNRL; ++u) {
                    const int c = c0 + u * 16 + blk;
                    const int cc = min(c, ce - 1);
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        b128 x;
                        if constexpr (ACT_G) {
                            x = act_g[arow[rb] * packs + cc];
                        } else {
                            x = act_s[arow[rb] * stride + cc];
                        }
                        const bool live = c < ce && 4 * rb + i < live_rows;
                        xv[rb][u] = live ? x : b128{};
                    }
                }
#pragma unroll
                for (int u = 0; u < UNRL; ++u)
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                        for (int g = 0; g < WG; ++g) {
                            const skinny_ab* x4 = reinterpret_cast<const skinny_ab*>(&xv[rb][u]);
                            const skinny_ab* w4 = reinterpret_cast<const skinny_ab*>(&wv[g][u]);
                            acc[rb][g] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x4[0], w4[0], acc[rb][g], 0, 0, 0);
                            acc[rb][g] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x4[1], w4[1], acc[rb][g], 0, 0, 0);
                        }
            }
            // Sum the 16 blocks: lanes j, j + 4, ..., j + 60 hold column j's cells.
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int g = 0; g < WG; ++g)
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float v = acc[rb][g][r];
                        v += __shfl_xor(v, 4, kWave);
                        v += __shfl_xor(v, 8, kWave);
                        v += __shfl_xor(v, 16, kWave);
                        v += __shfl_xor(v, 32, kWave);
                        acc[rb][g][r] = v;
                    }
        }
        if constexpr (KS > 1) {
            if (valid && blk == 0) {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                    for (int g = 0; g < WG; ++g)
#pragma unroll
                        for (int r = 0; r < 4; ++r) red[(wave * CELLS + (rb * WG + g) * 4 + r) * 4 + i] = acc[rb][g][r];
            }
            __syncthreads();
            if (valid && ks == 0 && blk == 0) {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                    for (int g = 0; g < WG; ++g)
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            float v = 0.f;
#pragma unroll
                            for (int s2 = 0; s2 < KS; ++s2) v += red[((wave + s2) * CELLS + (rb * WG + g) * 4 + r) * 4 + i];
                            acc[rb][g][r] = v;
                        }
            }
            __syncthreads();
        }
        if (valid && ks == 0 && blk == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int n = n0 + 4 * g + i;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = 4 * rb + r;
                        if (row >= live_rows) continue;
                        float v = acc[rb][g][r];
                        if constexpr (SWIGLU) {
                            const float gt = to_f32(from_f32<bf16>(v));
                            const float up = to_f32(from_f32<bf16>(acc[rb][G + g][r]));
                            if constexpr (EPI == kSkinnyGeglu) {
                                v = 0.5f * gt * (1.f + tanhf(0.7978845608028654f * (gt + 0.044715f * gt * gt * gt))) * up;
                            } else {
                                v = gt / (1.f + __expf(-gt)) * up;
                            }
                        } else if constexpr (EPI == kSkinnySoftcap) {
                            v = cap * tanhf(to_f32(from_f32<bf16>(v)) * (1.f / cap));
                        }
                        if (n < N) skinny_put<EPI>(out, static_cast<long long>(row) * N + n, v);
                    }
            }
        }
    }
}

template <int ROWS, int G, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false, int KS = 1>
__global__ __launch_bounds__(1024) void skinny4_bf16(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                     bf16* __restrict__ out, int N, int K, int waves, float cap) {
    skinny4_bf16_body<ROWS, G, UNRL, EPI, ACT_G, KS>(weight, act, out, N, K, waves, cap, ROWS);
}

// The `.poem` wrapper: the whole-product kernel under `PieWindow`, the
// window's live rows read and stored (past four rows, where the diagonal
// kernel's registers hold one round).
template <int ROWS, int G, int UNRL, int EPI, bool ACT_G, int KS>
__device__ __forceinline__ void pie_skinny4_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ act,
    bf16* __restrict__ out, u32 host_live_rows, int N, int K, int waves, float cap,
    int act_uses_win, int out_uses_win) {
    int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    if (lands > ROWS) lands = ROWS;
    skinny4_bf16_body<ROWS, G, UNRL, EPI, ACT_G, KS>(weight, act, out, N, K, waves, cap, lands);
}

template <int ROWS, int G, int UNRL, int EPI = kSkinnyStore, bool ACT_G = false, int KS = 1>
__global__ __launch_bounds__(1024) void pie_skinny4_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ act, bf16* __restrict__ out,
        FireWindow win, u32 host_live_rows, int N, int K, int waves, float cap, int act_uses_win,
        int out_uses_win) {
    windowed<&pie_skinny4_bf16_rows<ROWS, G, UNRL, EPI, ACT_G, KS>>(
        win, weight, by_rows(act, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, waves, cap,
        act_uses_win, out_uses_win);
}

// The `.poem` wrapper with the residual add and RMSNorm ahead of the
// product (`x + y` stored to `y_out`, the normed rows to `norm_out`, each
// when given, by the first block): five to eight rows of a normed MLP's
// gate_up, its gating in the store.
template <int ROWS, int G, int UNRL, int EPI, int KS>
__device__ __forceinline__ void pie_skinny4_norm_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ x,
    const bf16* __restrict__ y, const bf16* __restrict__ norm_w, bf16* __restrict__ y_out,
    bf16* __restrict__ norm_out, bf16* __restrict__ out, u32 host_live_rows, int N, int K,
    int waves, float eps, int plus_one, int out_uses_win) {
    int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    if (lands > ROWS) lands = ROWS;
    const SkinnyNorm norm{x, y, norm_w, y_out,
                          norm_out, eps, plus_one};
    skinny4_bf16_body<ROWS, G, UNRL, EPI, false, KS, true>(weight, nullptr, out, N, K, waves, 0.f, lands, norm);
}

template <int ROWS, int G, int UNRL, int EPI = kSkinnyStore, int KS = 1>
__global__ __launch_bounds__(1024) void pie_skinny4_norm_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ x, const bf16* __restrict__ y,
        const bf16* __restrict__ norm_w, bf16* __restrict__ y_out, bf16* __restrict__ norm_out,
        bf16* __restrict__ out, FireWindow win, u32 host_live_rows, int N, int K, int waves,
        float eps, int plus_one, int out_uses_win) {
    windowed<&pie_skinny4_norm_bf16_rows<ROWS, G, UNRL, EPI, KS>>(
        win, weight, by_rows(x, K), by_rows(y, K), norm_w, by_rows(y_out, K), by_rows(norm_out, K),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, waves, eps,
        plus_one, out_uses_win);
}

// A post-norm residual's rows ahead of a product, one block a row: `x`
// RMSNormed by `pre_w` (landed in `t_out` where given), added to `y` (landed
// in `y_out`), RMSNormed again by `norm_w` (landed in `norm_out` where
// given, and in `rows`, packed from row 0 for the product to read), each
// rounded to bf16 as the unfused ops land them. PPT packs a thread.
template <int BLOCK, int PPT>
__device__ __forceinline__ void pie_prenorm_rows_bf16_rows(
    Live live, const bf16* __restrict__ x, const bf16* __restrict__ y,
    const bf16* __restrict__ pre_w, const bf16* __restrict__ norm_w, bf16* __restrict__ t_out,
    bf16* __restrict__ y_out, bf16* __restrict__ norm_out, bf16* __restrict__ rows,
    u32 host_live_rows, int K, float pre_eps, int pre_plus_one, float eps, int plus_one) {
    __shared__ float part[2][BLOCK / kWave];
    const int lands = static_cast<int>(live.rows_or(host_live_rows));
    const int r = static_cast<int>(blockIdx.x);
    const int packs = K / 8, tid = static_cast<int>(threadIdx.x), w = tid / kWave;
    if (r >= lands) {
        // A row past the lands ones reads as zeros to a product that streams
        // its activation from memory.
        b128* zero = reinterpret_cast<b128*>(rows) + static_cast<long long>(r) * packs;
        for (int i = tid; i < packs; i += BLOCK) zero[i] = b128{};
        return;
    }
    const long long at = static_cast<long long>(r) * packs;
    const b128* xg = reinterpret_cast<const b128*>(x) + at;
    const b128* yg = reinterpret_cast<const b128*>(y) + at;
    auto block_sum = [&](float v, int slot) {
        v = wave_sum(v);
        if (lane() == 0) part[slot][w] = v;
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int i = 0; i < BLOCK / kWave; ++i) total += part[slot][i];
        return total;
    };
    b128 held[PPT];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = tid + p * BLOCK;
        if (i < packs) {
            held[p] = xg[i];
            const bf16* e = reinterpret_cast<const bf16*>(&held[p]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = to_f32(e[j]);
                ss = fmaf(v, v, ss);
            }
        }
    }
    const float inv1 = rsqrtf(block_sum(ss, 0) / static_cast<float>(K) + pre_eps);
    float hs = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = tid + p * BLOCK;
        if (i < packs) {
            const b128 pv = reinterpret_cast<const b128*>(pre_w)[i], yv = yg[i];
            bf16* e = reinterpret_cast<bf16*>(&held[p]);
            const bf16* pe = reinterpret_cast<const bf16*>(&pv);
            const bf16* ye = reinterpret_cast<const bf16*>(&yv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wt = to_f32(pe[j]) + (pre_plus_one ? 1.f : 0.f);
                e[j] = from_f32<bf16>(to_f32(e[j]) * inv1 * wt);
            }
            if (t_out != nullptr) reinterpret_cast<b128*>(t_out)[at + i] = held[p];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                e[j] = from_f32<bf16>(to_f32(ye[j]) + to_f32(e[j]));
                const float h = to_f32(e[j]);
                hs += h * h;
            }
            if (y_out != nullptr) reinterpret_cast<b128*>(y_out)[at + i] = held[p];
        }
    }
    const float inv2 = rsqrtf(block_sum(hs, 1) / static_cast<float>(K) + eps);
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = tid + p * BLOCK;
        if (i < packs) {
            const b128 wv = reinterpret_cast<const b128*>(norm_w)[i];
            bf16* e = reinterpret_cast<bf16*>(&held[p]);
            const bf16* we = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wt = to_f32(we[j]) + (plus_one ? 1.f : 0.f);
                e[j] = from_f32<bf16>(to_f32(e[j]) * inv2 * wt);
            }
            if (norm_out != nullptr) reinterpret_cast<b128*>(norm_out)[at + i] = held[p];
            reinterpret_cast<b128*>(rows)[static_cast<long long>(r) * packs + i] = held[p];
        }
    }
}

template <int BLOCK, int PPT>
__global__ __launch_bounds__(BLOCK) void pie_prenorm_rows_bf16(
        const bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ pre_w,
        const bf16* __restrict__ norm_w, bf16* __restrict__ t_out, bf16* __restrict__ y_out,
        bf16* __restrict__ norm_out, bf16* __restrict__ rows, FireWindow win, u32 host_live_rows,
        int K, float pre_eps, int pre_plus_one, float eps, int plus_one) {
    windowed<&pie_prenorm_rows_bf16_rows<BLOCK, PPT>>(
        win, by_rows(x, K), by_rows(y, K), pre_w, norm_w, by_rows(t_out, K), by_rows(y_out, K),
        by_rows(norm_out, K), rows, host_live_rows, K, pre_eps, pre_plus_one, eps, plus_one);
}

// ------------------------------------------------------------ skinnyt --

// y = act · Wᵀ for up to 32 decode rows (one or two 16-row activation
// blocks), the weight read in whole 512-byte row runs (two rows an
// instruction) and turned through LDS into the 16x16x16 core's operand
// order. A block of KS wavefronts walks 16-row
// tiles; wavefront w owns K's 256-element slices w, w + KS, ... (R of them),
// its activation slices held in registers for the whole walk and the next
// tile's weight in flight under this one's products. The slices' sums meet
// in LDS in wavefront order. Under a GLU a tile is eight gate rows of a
// packed [gate | up] bank and their eight up rows. Under NORM the rows are
// normed first as `SkinnyNorm` says (`act` unread), staged in the turn's LDS
// with their partial sums (M x K bf16 and M x kNormGroups floats within
// KS x 8 KB) and the activation slices loaded from there.
// WINDOWED (the `.poem` wrapper below): only the first `live_rows` rows are
// read, normed and stored; the rest stage as zeros. Unwindowed, all M are.
template <int M, int R, int KS, int EPI = kSkinnyStore, bool NORM = false, bool WINDOWED = false>
__device__ __forceinline__ void skinnyt_bf16_body(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                  bf16* __restrict__ out, int N, int K, float cap,
                                                  const bf16* __restrict__ nx, const bf16* __restrict__ ny,
                                                  const bf16* __restrict__ nw, bf16* __restrict__ ny_out,
                                                  bf16* __restrict__ nout, float eps, int plus_one, int live_rows) {
    if constexpr (WINDOWED) {
        if (live_rows <= 0) return;
        if (live_rows > M) live_rows = M;
    }
    constexpr int MB = (M + 15) / 16;
    static_assert(M >= 1 && MB <= 2, "one or two 16-row activation blocks");
    constexpr bool GLU = EPI == kSkinnySwiglu || EPI == kSkinnyGeglu;
    constexpr int COLS = GLU ? 8 : 16;  // output columns a tile
    // A wavefront's 16 x 256 turn (8 KB, 16-byte chunks swizzled by row), its
    // sums landing in the same place.
    __shared__ b128 turn[KS][16 * 32];
    const int wave = threadIdx.y, l = lane();
    const int r = l & 15, q = l >> 4;    // operand row, k quad
    const int lr = l >> 5, lc = l & 31;  // load row (of two), chunk
    const int slices = K / 256;
    const int tiles = (N + COLS - 1) / COLS;
    b128* mine = turn[wave];
    // This wavefront's activation: rows 16b + r at chunk 4s + q of each
    // slice, loaded once the first tile's weight is in flight.
    b128 xv[MB][R][8];
    auto load = [&](skinny_v4 (&wv)[R][8], int tile) {
        const int n0 = tile * COLS;
#pragma unroll
        for (int p = 0; p < R; ++p) {
            const int sl = min(wave + KS * p, slices - 1);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int i = 2 * t + lr;
                const int row = GLU ? min(n0 + (i & 7), N - 1) + (i >= 8 ? N : 0) : min(n0 + i, N - 1);
                wv[p][t] = __builtin_nontemporal_load(
                    reinterpret_cast<const skinny_v4*>(weight + static_cast<long long>(row) * K + sl * 256) + lc);
            }
        }
    };
    auto work = [&](skinny_v4 (&wv)[R][8], int tile) {
        skinny_cd acc[MB];
#pragma unroll
        for (int b = 0; b < MB; ++b) acc[b] = skinny_cd{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < R; ++p) {
            if (wave + KS * p >= slices) continue;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int row = 2 * t + lr;
                mine[row * 32 + (lc ^ (row & 7))] = __builtin_bit_cast(b128, wv[p][t]);
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int c = 4 * s + q;
                const b128 w = mine[r * 32 + (c ^ (r & 7))];
                const skinny_ab* w4 = reinterpret_cast<const skinny_ab*>(&w);
#pragma unroll
                for (int b = 0; b < MB; ++b) {
                    const skinny_ab* x4 = reinterpret_cast<const skinny_ab*>(&xv[b][p][s]);
                    acc[b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w4[0], x4[0], acc[b], 0, 0, 0);
                    acc[b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(w4[1], x4[1], acc[b], 0, 0, 0);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < MB; ++b) reinterpret_cast<skinny_cd*>(mine)[b * kWave + l] = acc[b];
        __syncthreads();
        if (wave == 0) {
#pragma unroll
            for (int w = 1; w < KS; ++w)
#pragma unroll
                for (int b = 0; b < MB; ++b) acc[b] += reinterpret_cast<const skinny_cd*>(turn[w])[b * kWave + l];
            // Lane (j, q) holds tile rows 4q..4q+3 against activation row
            // 16b + j (under a GLU, up rows from q = 2, each rounded as stored).
#pragma unroll
            for (int b = 0; b < MB; ++b)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                float x = acc[b][v];
                if constexpr (GLU) {
                    const float g = to_f32(from_f32<bf16>(x));
                    const float u = to_f32(from_f32<bf16>(__shfl(x, l + 32, kWave)));
                    x = EPI == kSkinnyGeglu
                            ? 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u
                            : g / (1.f + __expf(-g)) * u;
                } else if constexpr (EPI == kSkinnySoftcap) {
                    x = cap * tanhf(to_f32(from_f32<bf16>(x)) * (1.f / cap));
                }
                const int j = 16 * b + r, n = tile * COLS + 4 * q + v;
                bool row_live = j < M;
                if constexpr (WINDOWED) row_live = j < live_rows;
                if (row_live && n < N && 4 * q < COLS) skinny_put<EPI>(out, static_cast<long long>(j) * N + n, x);
            }
        }
        __syncthreads();
    };
    skinny_v4 wa[R][8], wb[R][8];
    int tile = blockIdx.x;
    if (tile >= tiles) return;
    // The first tile's weight is in flight under the rows' staging.
    load(wa, tile);
    // The activation's rows, a row every `pitch` packs. Staged normed in
    // the turn, a row is padded a pack: rows K * 2 bytes apart (a whole
    // number of the LDS's bank cycle) would put a slice's sixteen rows on
    // the same banks.
    const b128* rows = reinterpret_cast<const b128*>(act);
    int pitch = K / 8;
    if constexpr (NORM) {
        pitch = K / 8 + 1;
        // The rows' partial sums past them in the turn, so the block's LDS
        // stays the turn's alone (two blocks a compute unit).
        float* sums = reinterpret_cast<float*>(&turn[0][0]) + M * pitch * 4;
        skinny_norm_stage<M, WINDOWED>(nx, ny, nw, ny_out, nout, eps, plus_one, K, pitch, wave * kWave + l, KS * kWave,
                                       &turn[0][0], sums, live_rows);
        rows = &turn[0][0];
    }
#pragma unroll
    for (int b = 0; b < MB; ++b)
#pragma unroll
        for (int p = 0; p < R; ++p) {
            const int sl = wave + KS * p, j = 16 * b + r;
            bool row_live = j < M;
            if constexpr (WINDOWED) row_live = j < live_rows;
#pragma unroll
            for (int s = 0; s < 8; ++s)
                xv[b][p][s] = row_live && sl < slices
                                  ? rows[static_cast<long long>(j) * pitch + sl * 32 + 4 * s + q]
                                  : b128{};
        }
    // The turn is the staged rows' until every wavefront holds its slices.
    if constexpr (NORM) __syncthreads();
    for (;;) {
        const int t1 = tile + gridDim.x;
        if (t1 < tiles) load(wb, t1);
        work(wa, tile);
        if (t1 >= tiles) break;
        const int t2 = t1 + gridDim.x;
        if (t2 < tiles) load(wa, t2);
        work(wb, t1);
        if (t2 >= tiles) break;
        tile = t2;
    }
}

template <int M, int R, int KS, int EPI = kSkinnyStore, bool NORM = false>
__global__ __launch_bounds__(kWave* KS) void skinnyt_bf16(const bf16* __restrict__ weight, const bf16* __restrict__ act,
                                                         bf16* __restrict__ out, int N, int K, float cap,
                                                         const SkinnyNorm norm) {
    skinnyt_bf16_body<M, R, KS, EPI, NORM, false>(weight, act, out, N, K, cap, norm.x, norm.y, norm.w, norm.y_out,
                                                  norm.out, norm.eps, norm.plus_one, M);
}

// Flat-arg Tier-1 `.poem` wrapper of the turned kernel under `PieWindow`:
// under NORM the rows are residual_add + rmsnorm'd where they stage (`x` +
// `y` landed in `y_out`, the normed rows in `norm_out`; `act` unread), else
// `act` is read. The window (or `host_live_rows`) bounds the live rows and their
// offset; the activation planes and `out` take the offset as stated.
template <int M, int R, int KS, int EPI, bool NORM>
__device__ __forceinline__ void pie_skinnyt_bf16_rows(
    Live live, const bf16* __restrict__ weight, const bf16* __restrict__ act,
    const bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ norm_w,
    bf16* __restrict__ y_out, bf16* __restrict__ norm_out, bf16* __restrict__ out,
    u32 host_live_rows, int N, int K, float cap, float eps, int plus_one, int act_uses_win,
    int out_uses_win) {
    const int lands = static_cast<int>(live.rows_or(host_live_rows));
    if (lands <= 0) return;
    if constexpr (NORM) {
        skinnyt_bf16_body<M, R, KS, EPI, true, true>(
            weight, nullptr, out, N, K, cap, x, y, norm_w,
            y_out, norm_out, eps,
            plus_one, lands);
    } else {
        skinnyt_bf16_body<M, R, KS, EPI, false, true>(weight, act, out, N, K, cap, nullptr, nullptr,
                                                      nullptr, nullptr, nullptr, 0.f, 0, lands);
    }
}

template <int M, int R, int KS, int EPI = kSkinnyStore, bool NORM = false>
__global__ __launch_bounds__(kWave* KS) void pie_skinnyt_bf16(
        const bf16* __restrict__ weight, const bf16* __restrict__ act, const bf16* __restrict__ x,
        const bf16* __restrict__ y, const bf16* __restrict__ norm_w, bf16* __restrict__ y_out,
        bf16* __restrict__ norm_out, bf16* __restrict__ out, FireWindow win, u32 host_live_rows,
        int N, int K, float cap, float eps, int plus_one, int act_uses_win, int out_uses_win) {
    windowed<&pie_skinnyt_bf16_rows<M, R, KS, EPI, NORM>>(
        win, weight, by_rows(act, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(x, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(y, (act_uses_win != 0 ? 1ull * K : 0ull)), norm_w,
        by_rows(y_out, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(norm_out, (act_uses_win != 0 ? 1ull * K : 0ull)),
        by_rows(out, (out_uses_win != 0 ? 1ull * N : 0ull)), host_live_rows, N, K, cap, eps,
        plus_one, act_uses_win, out_uses_win);
}

// The rates step's probe of the on-chip read rate a normed skinny kernel's
// prologue meets (backend-cuda `rates`, `[rates] cached_gbps`): every block
// reads a whole set of `set_packs` packs once, block b the set b % `sets`,
// the sets together past a compute unit's first-level cache and within the
// last-level ones, as every block of a skinny product reads its rows.
__global__ __launch_bounds__(256) void cached_read_probe(const b128* __restrict__ sets_base, int set_packs, int sets,
                                                         float* __restrict__ sink) {
    const b128* set = sets_base + static_cast<long long>(blockIdx.x % sets) * set_packs;
    float acc = 0.f;
    for (int i = threadIdx.x; i < set_packs; i += blockDim.x) {
        const b128 v = set[i];
        const float* f = reinterpret_cast<const float*>(&v);
        acc += f[0] + f[1] + f[2] + f[3];
    }
    if (acc == 1234.5f) sink[blockIdx.x] = acc;
}

}  // namespace pie::linear
