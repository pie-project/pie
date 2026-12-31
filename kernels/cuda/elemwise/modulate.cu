#include "elemwise/row.cuh"
#include "window.cuh"

namespace pie::elemwise {

// A norm_gate row's tail, `u` its (scaled) values and `rv` its residual's:
// the norm, the gated sum (`gate_of(e, alpha, beta)` a channel's gate), `y`,
// and under NEXT the next norm into `z`.
template <class T, int BLOCK, bool NEXT, class Gate>
__device__ __forceinline__ void norm_gate_out(
    const float (&u)[8],
    const T (&rv)[8],
    bool gated,
    Gate gate_of,
    long long base,
    int at,
    T* __restrict__ y,
    float eps,
    const T* __restrict__ next_w,
    float next_eps,
    int plus_one,
    T* __restrict__ z,
    float* buf)
{
    constexpr int hidden = 8 * BLOCK;
    float local = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) local = fmaf(u[e], u[e], local);
    const float inv_rms = rsqrtf(block_reduce_sum_fast<BLOCK>(local, buf) / static_cast<float>(hidden) + eps);
    T out[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (!gated) {
            out[e] = Elem<T>::from_f32(u[e] * inv_rms);
        } else {
            const float n = Elem<T>::to_f32(Elem<T>::from_f32(u[e] * inv_rms));
            float alpha, beta;
            gate_of(e, alpha, beta);
            out[e] = Elem<T>::from_f32(alpha * Elem<T>::to_f32(rv[e]) + beta * n);
        }
    }
    *reinterpret_cast<uint4*>(y + base) = *reinterpret_cast<const uint4*>(out);
    if constexpr (NEXT) {
        T wt[8];
        *reinterpret_cast<uint4*>(wt) = *reinterpret_cast<const uint4*>(next_w + at);
        float sq = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = Elem<T>::to_f32(out[e]);
            sq += o * o;
        }
        __syncthreads();
        const float inv = rsqrtf(block_reduce_sum_fast<BLOCK>(sq, buf) / static_cast<float>(hidden) + next_eps);
        T zn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float wv = Elem<T>::to_f32(wt[e]);
            if (plus_one) wv += 1.f;
            zn[e] = Elem<T>::from_f32(Elem<T>::to_f32(out[e]) * inv * wv);
        }
        *reinterpret_cast<uint4*>(z + base) = *reinterpret_cast<const uint4*>(zn);
    }
}

// A gate's alpha and beta from its channel's `g`.
__device__ __forceinline__ void norm_gate_ab(float g, float temperature, float& alpha, float& beta)
{
    const float w = __fdividef(g, temperature);
    beta = __fdividef(1.f, 1.f + __expf(-w));
    const float a2 = fmaxf(__fdividef(1.f, 1.f + __expf(w)) * (1.f + beta), 1e-3f);
    alpha = a2 * rsqrtf(a2);
}

// `u = x * scale` rounded to T (`x` with no scale).
template <class T>
__device__ __forceinline__ void norm_gate_in(const T (&v)[8], const T* __restrict__ scale, int at, float (&u)[8])
{
    if (scale != nullptr) {
        T s[8];
        *reinterpret_cast<uint4*>(s) = *reinterpret_cast<const uint4*>(scale + at);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            u[e] = Elem<T>::to_f32(Elem<T>::from_f32(Elem<T>::to_f32(v[e]) * Elem<T>::to_f32(s[e])));
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) u[e] = Elem<T>::to_f32(v[e]);
    }
}

// Muse Spark's post-norm and residual gate, a block a row of `8 * BLOCK`, a
// 16-byte run a thread held in registers: `u = x * scale` rounded to T (`x`
// with no scale), `n = u / rms(u)` rounded to T, and with a residual `y =
// alpha * res + beta * n` in f32 (`w = gate / temperature`, `beta =
// sigmoid(w)`, `alpha = sqrt(max(sigmoid(-w) * (1 + beta), 1e-3))`), else
// `y = n`. Under `NEXT` the next sublayer's input norm over `y` too: `z =
// rmsnorm(y) * w` (`1 + w` where `plus_one`).
template <class T, int BLOCK, bool NEXT>
__device__ __forceinline__ void norm_gate_row(Live live, const T* __restrict__ x,
                                              const T* __restrict__ scale,
                                              const T* __restrict__ res,
                                              const float* __restrict__ gate, T* __restrict__ y,
                                              float eps, float temperature, int fan,
                                              const T* __restrict__ next_w, float next_eps,
                                              int plus_one, T* __restrict__ z)
{
    constexpr int hidden = 8 * BLOCK;
    // A routed plane holds `fan` rows a token; the window counts tokens.
    const int row = blockIdx.x;
    if (live.past<int>(row, fan)) return;
    const int at = threadIdx.x * 8;
    const long long base = static_cast<long long>(row) * hidden + at;
    T v[8];
    *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(x + base);
    float u[8];
    norm_gate_in(v, scale, at, u);
    T rv[8];
    float g[8];
    if (res != nullptr) {
        *reinterpret_cast<uint4*>(rv) = *reinterpret_cast<const uint4*>(res + base);
        *reinterpret_cast<float4*>(g) = *reinterpret_cast<const float4*>(gate + at);
        *reinterpret_cast<float4*>(g + 4) = *reinterpret_cast<const float4*>(gate + at + 4);
    }
    __shared__ float buf[BLOCK];
    norm_gate_out<T, BLOCK, NEXT>(
        u, rv, res != nullptr, [&](int e, float& a, float& b) { norm_gate_ab(g[e], temperature, a, b); },
        base, at, y, eps, next_w, next_eps, plus_one, z, buf);
}

template <class T, int BLOCK, bool NEXT>
__global__ void __launch_bounds__(BLOCK) norm_gate(const T* __restrict__ x, const T* __restrict__ scale,
                          const T* __restrict__ res, const float* __restrict__ gate,
                          T* __restrict__ y, float eps, float temperature, int fan,
                          const T* __restrict__ next_w, float next_eps, int plus_one,
                          T* __restrict__ z, FireWindow win)
{
    windowed<&norm_gate_row<T, BLOCK, NEXT>>(win,
                                             by_rows(x, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                             scale,
                                             by_rows(res, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                             gate,
                                             by_rows(y, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                             eps, temperature, fan, next_w, next_eps, plus_one,
                                             by_rows(z, static_cast<unsigned long long>(8 * BLOCK) * fan));
}

// norm_gate over a long fire, a block ROWS rows in turn: its channels' gate
// math taken once, and each row's loads out while the last is normed.
template <class T, int BLOCK, bool NEXT, int ROWS>
__device__ __forceinline__ void norm_gate_turns(Live live, const T* __restrict__ x,
                                                const T* __restrict__ scale,
                                                const T* __restrict__ res,
                                                const float* __restrict__ gate, T* __restrict__ y,
                                                float eps, float temperature, int fan,
                                                const T* __restrict__ next_w, float next_eps,
                                                int plus_one, T* __restrict__ z, int rows)
{
    constexpr int hidden = 8 * BLOCK;
    const int first = blockIdx.x * ROWS;
    const int end = static_cast<int>(live.rows(rows, fan));
    const int last = min(first + ROWS, end);
    const int at = threadIdx.x * 8;
    float alpha[8], beta[8];
    if (res != nullptr) {
        float g[8];
        *reinterpret_cast<float4*>(g) = *reinterpret_cast<const float4*>(gate + at);
        *reinterpret_cast<float4*>(g + 4) = *reinterpret_cast<const float4*>(gate + at + 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) norm_gate_ab(g[e], temperature, alpha[e], beta[e]);
    }
    __shared__ float buf[BLOCK];
    uint4 xn{}, rn{};
    if (first < last) {
        xn = *reinterpret_cast<const uint4*>(x + static_cast<long long>(first) * hidden + at);
        if (res != nullptr) rn = *reinterpret_cast<const uint4*>(res + static_cast<long long>(first) * hidden + at);
    }
    for (int row = first; row < last; ++row) {
        const long long base = static_cast<long long>(row) * hidden + at;
        T v[8], rv[8];
        *reinterpret_cast<uint4*>(v) = xn;
        *reinterpret_cast<uint4*>(rv) = rn;
        if (row + 1 < last) {
            xn = *reinterpret_cast<const uint4*>(x + base + hidden);
            if (res != nullptr) rn = *reinterpret_cast<const uint4*>(res + base + hidden);
        }
        float u[8];
        norm_gate_in(v, scale, at, u);
        if (row > first) __syncthreads();
        norm_gate_out<T, BLOCK, NEXT>(
            u, rv, res != nullptr, [&](int e, float& a, float& b) { a = alpha[e], b = beta[e]; },
            base, at, y, eps, next_w, next_eps, plus_one, z, buf);
    }
}

template <class T, int BLOCK, bool NEXT, int ROWS>
__global__ void __launch_bounds__(BLOCK) norm_gate_rows(const T* __restrict__ x, const T* __restrict__ scale,
                               const T* __restrict__ res, const float* __restrict__ gate,
                               T* __restrict__ y, float eps, float temperature, int fan,
                               const T* __restrict__ next_w, float next_eps, int plus_one,
                               T* __restrict__ z, int rows, FireWindow win)
{
    windowed<&norm_gate_turns<T, BLOCK, NEXT, ROWS>>(win,
                                                     by_rows(x, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                                     scale,
                                                     by_rows(res, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                                     gate,
                                                     by_rows(y, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                                     eps, temperature, fan, next_w, next_eps,
                                                     plus_one,
                                                     by_rows(z, static_cast<unsigned long long>(8 * BLOCK) * fan),
                                                     rows);
}

constexpr int kMaxBlocks = 32;

constexpr int kThreads = 256;

// The closed blocks a blend reads, each its own plane (`rows x H`), by value.
struct ResBlocks {
    const void* at[kMaxBlocks];
};

// A row's eight elements from 16 bytes, or its one element where the row is
// not read 16 bytes at a time.
template <class T>
__device__ __forceinline__ void res_load8(const T* v, i32 h, float (&x)[8]) {
    const uint4 w = *reinterpret_cast<const uint4*>(v + h);
    const T* e = reinterpret_cast<const T*>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = Elem<T>::to_f32(e[i]);
}

// AttnRes's blend of a token's closed blocks and its running prefix: each
// candidate's RMS-normed dot with the projection (one warp a candidate, its
// square sum and its dot in one pass), their softmax, and the blend of the
// candidates under it.
template <class T>
__device__ __forceinline__ void res_blend_body(
    Live live,
    const T* __restrict__ prefix,
    const ResBlocks& blocks,
    const T* __restrict__ norm_weight,
    const T* __restrict__ proj_weight,
    T* __restrict__ out,
    i32 B, i32 H, float eps)
{
    const i32 t = static_cast<i32>(blockIdx.x);

    if (live.past<i32>(t)) return;

    __shared__ float prob_s[kMaxBlocks + 1];

    const long long token_off = static_cast<long long>(t) * H;
    const i32 rows = B + 1;

    auto row_ptr = [&](i32 j) -> const T* {
        return (j < B) ? static_cast<const T*>(blocks.at[j]) + token_off : prefix + token_off;
    };
    // 16-byte runs where every t and both weights allow them.
    bool wide = (H % 8) == 0
        && (reinterpret_cast<unsigned long long>(norm_weight) & 15ull) == 0
        && (reinterpret_cast<unsigned long long>(proj_weight) & 15ull) == 0
        && (reinterpret_cast<unsigned long long>(out + token_off) & 15ull) == 0;
    for (i32 j = 0; j < rows; ++j) {
        wide = wide && (reinterpret_cast<unsigned long long>(row_ptr(j)) & 15ull) == 0;
    }

    // Each thread walks its columns of a group of candidates at once (their
    // loads independent of one another), its square sums and dots reduced
    // across the block a group at a time.
    constexpr int kGroup = 8;
    __shared__ float part[kThreads / 32][2 * kGroup];
    const i32 lane = static_cast<i32>(threadIdx.x) & 31;
    const i32 warp = static_cast<i32>(threadIdx.x) >> 5;
    const i32 warps = static_cast<i32>(blockDim.x) >> 5;
    for (i32 j0 = 0; j0 < rows; j0 += kGroup) {
        float ss[kGroup];
        float dot[kGroup];
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            ss[g] = 0.f;
            dot[g] = 0.f;
        }
        if (wide) {
            for (i32 h = static_cast<i32>(threadIdx.x) * 8; h < H;
                 h += static_cast<i32>(blockDim.x) * 8) {
                float nw[8], pw[8];
                res_load8(norm_weight, h, nw);
                res_load8(proj_weight, h, pw);
#pragma unroll
                for (int g = 0; g < kGroup; ++g) {
                    if (j0 + g < rows) {
                        float x[8];
                        res_load8(row_ptr(j0 + g), h, x);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            ss[g] += x[i] * x[i];
                            dot[g] += x[i] * nw[i] * pw[i];
                        }
                    }
                }
            }
        } else {
            for (i32 h = static_cast<i32>(threadIdx.x); h < H;
                 h += static_cast<i32>(blockDim.x)) {
                const float w = Elem<T>::to_f32(norm_weight[h]) * Elem<T>::to_f32(proj_weight[h]);
#pragma unroll
                for (int g = 0; g < kGroup; ++g) {
                    if (j0 + g < rows) {
                        const float x = Elem<T>::to_f32(row_ptr(j0 + g)[h]);
                        ss[g] += x * x;
                        dot[g] += x * w;
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss[g] += __shfl_xor_sync(0xffffffffu, ss[g], off);
                dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < kGroup; ++g) {
                part[warp][g] = ss[g];
                part[warp][kGroup + g] = dot[g];
            }
        }
        __syncthreads();
        if (threadIdx.x < kGroup && j0 + static_cast<i32>(threadIdx.x) < rows) {
            float s2 = 0.f;
            float d = 0.f;
            for (i32 w = 0; w < warps; ++w) {
                s2 += part[w][threadIdx.x];
                d += part[w][kGroup + threadIdx.x];
            }
            prob_s[j0 + threadIdx.x] = d * rsqrtf(s2 / static_cast<float>(H) + eps);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float m = prob_s[0];
        for (i32 j = 1; j < rows; ++j) m = fmaxf(m, prob_s[j]);
        float sum = 0.f;
        for (i32 j = 0; j < rows; ++j) {
            prob_s[j] = __expf(prob_s[j] - m);
            sum += prob_s[j];
        }
        const float inv = 1.f / sum;
        for (i32 j = 0; j < rows; ++j) prob_s[j] *= inv;
    }
    __syncthreads();

    if (wide) {
        for (i32 h = static_cast<i32>(threadIdx.x) * 8; h < H;
             h += static_cast<i32>(blockDim.x) * 8) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (i32 j = 0; j < rows; ++j) {
                float x[8];
                res_load8(row_ptr(j), h, x);
                const float p = prob_s[j];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += p * x[i];
            }
            uint4 w;
            T* e = reinterpret_cast<T*>(&w);
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = Elem<T>::from_f32(acc[i]);
            *reinterpret_cast<uint4*>(out + token_off + h) = w;
        }
    } else {
        for (i32 h = static_cast<i32>(threadIdx.x); h < H;
             h += static_cast<i32>(blockDim.x)) {
            float acc = 0.f;
            for (i32 j = 0; j < rows; ++j) {
                acc += prob_s[j] * Elem<T>::to_f32(row_ptr(j)[h]);
            }
            out[token_off + h] = Elem<T>::from_f32(acc);
        }
    }
}

// `B` closed blocks (`b0` up; the rest unread) and the running prefix blended,
// a row a CTA.
template <class T>
__device__ __forceinline__ void res_blend_rows(
    Live live,
    const T* __restrict__ prefix,
    const T* __restrict__ norm_weight,
    const T* __restrict__ proj_weight,
    T* __restrict__ out,
    i32 B, i32 H, float eps,
    const T* b0, const T* b1, const T* b2, const T* b3, const T* b4, const T* b5, const T* b6, const T* b7,
    const T* b8, const T* b9, const T* b10, const T* b11, const T* b12, const T* b13, const T* b14, const T* b15,
    const T* b16, const T* b17, const T* b18, const T* b19, const T* b20, const T* b21, const T* b22, const T* b23,
    const T* b24, const T* b25, const T* b26, const T* b27, const T* b28, const T* b29, const T* b30, const T* b31)
{
    const ResBlocks blocks = {{
        b0, b1, b2, b3, b4, b5, b6, b7,
        b8, b9, b10, b11, b12, b13, b14, b15,
        b16, b17, b18, b19, b20, b21, b22, b23,
        b24, b25, b26, b27, b28, b29, b30, b31,
    }};
    res_blend_body<T>(live, prefix, blocks, norm_weight, proj_weight, out, B, H, eps);
}

template <class T>
__global__ void res_blend(
    const T* __restrict__ prefix,
    const T* __restrict__ norm_weight,
    const T* __restrict__ proj_weight,
    T* __restrict__ out,
    i32 B, i32 H, float eps,
    FireWindow win,
    const T* b0, const T* b1, const T* b2, const T* b3, const T* b4, const T* b5, const T* b6, const T* b7,
    const T* b8, const T* b9, const T* b10, const T* b11, const T* b12, const T* b13, const T* b14, const T* b15,
    const T* b16, const T* b17, const T* b18, const T* b19, const T* b20, const T* b21, const T* b22, const T* b23,
    const T* b24, const T* b25, const T* b26, const T* b27, const T* b28, const T* b29, const T* b30, const T* b31)
{
    windowed<&res_blend_rows<T>>(
        win, by_rows(prefix, H), norm_weight, proj_weight, by_rows(out, H), B, H, eps,
        by_rows(b0, H), by_rows(b1, H), by_rows(b2, H), by_rows(b3, H),
        by_rows(b4, H), by_rows(b5, H), by_rows(b6, H), by_rows(b7, H),
        by_rows(b8, H), by_rows(b9, H), by_rows(b10, H), by_rows(b11, H),
        by_rows(b12, H), by_rows(b13, H), by_rows(b14, H), by_rows(b15, H),
        by_rows(b16, H), by_rows(b17, H), by_rows(b18, H), by_rows(b19, H),
        by_rows(b20, H), by_rows(b21, H), by_rows(b22, H), by_rows(b23, H),
        by_rows(b24, H), by_rows(b25, H), by_rows(b26, H), by_rows(b27, H),
        by_rows(b28, H), by_rows(b29, H), by_rows(b30, H), by_rows(b31, H));
}

constexpr int kModScaleShift = 0;
constexpr int kModScale = 1;
constexpr int kModTanhGate = 2;

__device__ __forceinline__ int modulation_row(
    const i32* __restrict__ lane_of_row, int row)
{
    return lane_of_row != nullptr ? lane_of_row[row] : row;
}

template <class T, class TM, int FORM>
__device__ __forceinline__ void modulate_rows(Live live, const T* __restrict__ x,
                                              const TM* __restrict__ m,
                                              const i32* __restrict__ lane_of_row,
                                              T* __restrict__ o, int width, int m_width)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const T* xr = x + static_cast<long long>(n) * width;
    T* orow = o + static_cast<long long>(n) * width;
    const TM* mr = m + static_cast<long long>(modulation_row(lane_of_row, n)) * m_width;

    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float xv = Elem<T>::to_f32(xr[i]);
        float v;
        if constexpr (FORM == kModScaleShift) {
            v = fmaf(xv, 1.f + Elem<TM>::to_f32(mr[i]), Elem<TM>::to_f32(mr[i + width]));
        } else if constexpr (FORM == kModScale) {
            v = xv * (1.f + Elem<TM>::to_f32(mr[i]));
        } else {
            v = tanhf(Elem<TM>::to_f32(mr[i])) * xv;
        }
        orow[i] = Elem<T>::from_f32(v);
    }
}

template <class T, class TM, int FORM>
__global__ void modulate(const T* __restrict__ x, const TM* __restrict__ m,
                         const i32* __restrict__ lane_of_row, T* __restrict__ o, int width,
                         int m_width, FireWindow win)
{
    windowed<&modulate_rows<T, TM, FORM>>(win, by_rows(x, width),
                                          by_rows(m, lane_of_row != nullptr ? 0 : m_width),
                                          by_rows(lane_of_row, 1), by_rows(o, width), width,
                                          m_width);
}

template <class T, class TM>
__device__ __forceinline__ void gated_residual_add_rows(Live live, const T* __restrict__ r,
                                                        const TM* __restrict__ g,
                                                        const T* __restrict__ y,
                                                        const i32* __restrict__ lane_of_row,
                                                        T* __restrict__ r_out, int width)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;

    const T* rr = r + static_cast<long long>(n) * width;
    const T* yr = y + static_cast<long long>(n) * width;
    T* orow = r_out + static_cast<long long>(n) * width;
    const TM* gr = g + static_cast<long long>(modulation_row(lane_of_row, n)) * width;

    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        orow[i] = Elem<T>::from_f32(fmaf(Elem<TM>::to_f32(gr[i]),
                                         Elem<T>::to_f32(yr[i]),
                                         Elem<T>::to_f32(rr[i])));
    }
}

template <class T, class TM>
__global__ void gated_residual_add(const T* __restrict__ r, const TM* __restrict__ g,
                                   const T* __restrict__ y, const i32* __restrict__ lane_of_row,
                                   T* __restrict__ r_out, int width, FireWindow win)
{
    windowed<&gated_residual_add_rows<T, TM>>(win, by_rows(r, width),
                                              by_rows(g, lane_of_row != nullptr ? 0 : width),
                                              by_rows(y, width), by_rows(lane_of_row, 1),
                                              by_rows(r_out, width), width);
}

}
