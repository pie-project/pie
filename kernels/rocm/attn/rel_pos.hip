#pragma once

// `attn.rel_pos`: Transformer-XL relative-position attention within each clip
// of a voxel grid, all heads in one (NeMo's RelPositionMultiHeadAttention).
// Three passes over a scratch of two `[2·reach − 1, C]` f32 tables, `reach` the
// farthest a key lies from its query (a clip's rows, or a chunked window's):
//   1. `sinusoids`: P(r), r = rows − 1 − t, interleaved [sin(r·f_m), cos(r·f_m)];
//   2. `project`:   R(r) = rel_k · P(r) (rel_k bf16 `[C, C]`, out by in);
//   3. `attention`: one wavefront a (row, head), scoring key j as
//      ((q_i + u)·k_j + (q_i + v)·R(i − j)) · sm_scale, online softmax.

#include "prim/device.hip"
#include "prim/voxels.hip"

namespace pie::attn::rel_pos {

using namespace ::pie::voxels;

// Row t of `pe` (`span` rows, `c` wide) is the sinusoid of r = (span − 1)/2 − t.
// The angle is r·f in f32, as HF's Parakeet takes it, then a precise sin/cos.
__global__ void sinusoids(float* __restrict__ pe, int span, int c, float base) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= span) return;
    const float r = static_cast<float>((span - 1) / 2 - t);
    float* row = pe + static_cast<usize>(t) * c;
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
constexpr int kTile = 64;
constexpr int kStep = 16;

__global__ __launch_bounds__(256) void project(const float* __restrict__ pe, const bf16* __restrict__ w,
                                               float* __restrict__ out, int span, int c) {
    __shared__ float a_s[kStep][kTile];
    __shared__ float b_s[kStep][kTile];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int t0 = blockIdx.x * kTile, o0 = blockIdx.y * kTile;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < c; k0 += kStep) {
        for (int e = threadIdx.x; e < kStep * kTile; e += 256) {
            const int kk = e % kStep, rr = e / kStep;
            const int t = t0 + rr, o = o0 + rr, k = k0 + kk;
            a_s[kk][rr] = (t < span && k < c) ? pe[static_cast<usize>(t) * c + k] : 0.f;
            b_s[kk][rr] = (o < c && k < c) ? to_f32(w[static_cast<usize>(o) * c + k]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kStep; ++kk) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_s[kk][ty + 16 * i], b_s[kk][tx + 16 * j], acc[i][j]);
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
            if (o < c) out[static_cast<usize>(t) * c + o] = acc[i][j];
        }
    }
}

// One wavefront a (row, head): lane l holds the head's columns l, l + kWave, ….
// `rel` is `project`'s table, its zero distance at row `reach − 1`.
template <int D>
__global__ void attention(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                          const int* __restrict__ grid, const float* __restrict__ bias_u,
                          const float* __restrict__ bias_v, const float* __restrict__ rel, bf16* __restrict__ y,
                          int lanes, int rows, int reach, int heads, int chunk, int left, int base,
                          float scale_log2) {
    constexpr int PER = (D + kWave - 1) / kWave;
    const int c = heads * D, waves = blockDim.x / kWave;
    const int l = threadIdx.x % kWave;
    const int r = static_cast<int>(blockIdx.x) * waves + static_cast<int>(threadIdx.x) / kWave;
    const int h = static_cast<int>(blockIdx.y);
    if (r >= rows || h >= heads) return;
    const int col = h * D + l;
    bf16* yo = y + static_cast<usize>(r) * c + col;

    Lane box;
    if (lane_of(grid, lanes, r + base, box) < 0) {
        for (int e = 0; l + kWave * e < D; ++e) yo[kWave * e] = from_f32<bf16>(0.f);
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

    float qu[PER], qv[PER], acc[PER];
    const bf16* qr = q + static_cast<usize>(r) * c + col;
#pragma unroll
    for (int e = 0; e < PER; ++e) {
        const bool held = l + kWave * e < D;
        const float x = held ? to_f32(qr[kWave * e]) : 0.f;
        qu[e] = held ? (x + bias_u[col + kWave * e]) * scale_log2 : 0.f;
        qv[e] = held ? (x + bias_v[col + kWave * e]) * scale_log2 : 0.f;
        acc[e] = 0.f;
    }
    float m = neg_inf(), sum = 0.f;
    for (int j = begin; j < end; ++j) {
        const bf16* kr = k + static_cast<usize>(j) * c + col;
        const float* pr = rel + static_cast<usize>(reach - 1 - (r - j)) * c + col;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            if (l + kWave * e >= D) break;
            s = fmaf(qu[e], to_f32(kr[kWave * e]), s);
            s = fmaf(qv[e], pr[kWave * e], s);
        }
        s = wave_sum(s);
        const float m_new = fmaxf(m, s);
        const float rescale = exp2f(m - m_new);
        const float p = exp2f(s - m_new);
        sum = sum * rescale + p;
        m = m_new;
        const bf16* vr = v + static_cast<usize>(j) * c + col;
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            if (l + kWave * e >= D) break;
            acc[e] = fmaf(p, to_f32(vr[kWave * e]), acc[e] * rescale);
        }
    }
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (int e = 0; l + kWave * e < D; ++e) yo[kWave * e] = from_f32<bf16>(acc[e] * inv);
}

}  // namespace pie::attn::rel_pos
