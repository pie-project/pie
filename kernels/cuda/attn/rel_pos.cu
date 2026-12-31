#include "prim/device.cuh"
#include "prim/voxels.cuh"

// `attn.rel_pos`: Transformer-XL relative-position attention within each clip
// of a voxel grid, all heads in one (NeMo's RelPositionMultiHeadAttention).
// Three passes over a scratch of two `[2·reach − 1, C]` f32 tables, `reach` the
// farthest a key lies from its query (a clip's rows, or a chunked window's):
//   1. `sinusoids`: P(r), r = rows − 1 − t, interleaved [sin(r·f_m), cos(r·f_m)];
//   2. `project`:   R(r) = rel_k · P(r) (rel_k `[C, C]`, out by in);
//   3. `attention`: one warp a (row, head), scoring key j as
//      ((q_i + u)·k_j + (q_i + v)·R(i − j)) · sm_scale, online softmax.

namespace pie::attn::rel_pos {

using namespace ::pie::voxels;

// Row t of `pe` (`span` rows, `c` wide) is the sinusoid of r = (span − 1)/2 − t.
// The angle is r·f in f32, as HF's Parakeet takes it, then a precise sin/cos.
__global__ void sinusoids(float* __restrict__ pe, int span, int c, float base)
{
    const int t = static_cast<int>(blockIdx.x);
    if (t >= span) return;
    const float r = static_cast<float>((span - 1) / 2 - t);
    float* row = pe + static_cast<size_t>(t) * c;
    for (int m = threadIdx.x; m < c / 2; m += blockDim.x) {
        const float f = 1.0f / powf(base, static_cast<float>(2 * m) / static_cast<float>(c));
        const float a = r * f;
        double s, co;
        sincos(static_cast<double>(a), &s, &co);
        row[2 * m] = static_cast<float>(s);
        row[2 * m + 1] = static_cast<float>(co);
    }
}

// out[t, o] = Σ_i w[o, i] · pe[t, i]: a 64 × 64 tile a block (t along x, whose
// grid holds a long table's tiles), 16 × 16 threads each holding 4 × 4.
constexpr int TILE = 64;
constexpr int KT = 16;

template <class W>
__global__ __launch_bounds__(256) void project(
    const float* __restrict__ pe,
    const W* __restrict__ w,
    float* __restrict__ out,
    int span,
    int c)
{
    __shared__ float a_s[KT][TILE + 4];
    __shared__ float b_s[KT][TILE + 4];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int t0 = blockIdx.x * TILE;
    const int o0 = blockIdx.y * TILE;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < c; k0 += KT) {
        for (int e = threadIdx.x; e < KT * TILE; e += 256) {
            const int kk = e % KT;
            const int rr = e / KT;
            const int t = t0 + rr;
            const int o = o0 + rr;
            const int k = k0 + kk;
            a_s[kk][rr] = (t < span && k < c) ? pe[static_cast<size_t>(t) * c + k] : 0.f;
            b_s[kk][rr] = (o < c && k < c) ? Elem<W>::to_f32(w[static_cast<size_t>(o) * c + k]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = a_s[kk][ty + 16 * i];
                b[i] = b_s[kk][tx + 16 * i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty + 16 * i;
        if (t >= span) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = o0 + tx + 16 * j;
            if (o < c) out[static_cast<size_t>(t) * c + o] = acc[i][j];
        }
    }
}

// One warp a (row, head): lane l holds the head's columns l, l + 32, ….
// `rel` is `project`'s table, its zero distance at row `reach − 1`.
template <int DPL, class T>
__global__ __launch_bounds__(128) void attention(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const int* __restrict__ grid,
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    const float* __restrict__ rel,
    T* __restrict__ y,
    int lanes,
    int rows,
    int reach,
    int heads,
    int chunk,
    int left,
    int base,
    float scale_log2)
{
    constexpr int D = DPL * 32;
    const int c = heads * D;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= heads) return;
    const int col = h * D + lane;
    T* yo = y + static_cast<size_t>(r) * c + col;

    Lane box;
    if (lane_of(grid, lanes, r + base, box) < 0) {
#pragma unroll
        for (int e = 0; e < DPL; ++e) yo[32 * e] = Elem<T>::from_f32(0.f);
        return;
    }
    box.off -= base;
    const int n = box.voxels();
    const int i = r - box.off;
    int begin = 0, end = n;
    if (chunk > 0) {
        const int ci = i / chunk;
        begin = max(ci - left, 0) * chunk;
        end = min((ci + 1) * chunk, n);
    }
    begin += box.off;
    end += box.off;

    float qu[DPL], qv[DPL], acc[DPL];
    const T* qr = q + static_cast<size_t>(r) * c + col;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
        const float x = Elem<T>::to_f32(qr[32 * e]);
        qu[e] = (x + bias_u[col + 32 * e]) * scale_log2;
        qv[e] = (x + bias_v[col + 32 * e]) * scale_log2;
        acc[e] = 0.f;
    }
    float m = neg_inf();
    float l = 0.f;
    for (int j = begin; j < end; ++j) {
        const T* kr = k + static_cast<size_t>(j) * c + col;
        const float* pr = rel + static_cast<size_t>(reach - 1 - (r - j)) * c + col;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < DPL; ++e) {
            s = fmaf(qu[e], Elem<T>::to_f32(kr[32 * e]), s);
            s = fmaf(qv[e], pr[32 * e], s);
        }
        s = warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float rescale = exp2f(m - m_new);
        const float p = exp2f(s - m_new);
        l = l * rescale + p;
        m = m_new;
        const T* vr = v + static_cast<size_t>(j) * c + col;
#pragma unroll
        for (int e = 0; e < DPL; ++e) acc[e] = fmaf(p, Elem<T>::to_f32(vr[32 * e]), acc[e] * rescale);
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) yo[32 * e] = Elem<T>::from_f32(acc[e] * inv);
}

}
