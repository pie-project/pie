/*
 * Pie CUDA Hyper-Connection, PLE Gate & AdaLN Modulate Kernels
 * (`kernels/cuda/elemwise/hc_k3.cu`).
 *
 * Phase K3: Tier-1 NVRTC kernels matching `models/lib/hyper.poem` & `elemwise.poem`.
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

__device__ __forceinline__ float load_val(const void* p, size_t idx, uint32_t is_f32) {
    return is_f32
        ? static_cast<const float*>(p)[idx]
        : pie::bf16_to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

__device__ __forceinline__ float hc_block_sum(float val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    __shared__ float warp_sums[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) warp_sums[warp] = val;
    __syncthreads();
    __shared__ float tot_s;
    if (threadIdx.x == 0u) {
        const uint32_t nw = (blockDim.x + 31u) >> 5;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += warp_sums[w];
        tot_s = tot;
    }
    __syncthreads();
    return tot_s;
}

// 1. fused.hc_rmsnorm_f32: row-wise unscaled RMSNorm returning F32
__device__ __forceinline__ void pie_hc_rmsnorm_f32_rows(pie::Live live,
                                                        const pie::bf16* __restrict__ streams,
                                                        float* __restrict__ y,
                                                        uint32_t live_rows_fallback, uint32_t width,
                                                        float eps)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const pie::bf16* sr = streams + base;
    float* yr = y + base;
    float ss = 0.0f;
    if ((width & 7u) == 0u && ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(sr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 v = sv[i];
            const pie::bf16* p = reinterpret_cast<const pie::bf16*>(&v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = pie::bf16_to_f32(p[e]);
                ss = fmaf(f, f, ss);
            }
        }
        const float inv_rms = rsqrtf(hc_block_sum(ss) / static_cast<float>(width) + eps);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 v = sv[i];
            const pie::bf16* p = reinterpret_cast<const pie::bf16*>(&v);
            const uint32_t c0 = i << 3;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                yr[c0 + e] = pie::bf16_to_f32(p[e]) * inv_rms;
            }
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float v = pie::bf16_to_f32(sr[c]);
            ss = fmaf(v, v, ss);
        }
        const float inv_rms = rsqrtf(hc_block_sum(ss) / static_cast<float>(width) + eps);
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            yr[c] = pie::bf16_to_f32(sr[c]) * inv_rms;
        }
    }
}

extern "C" __global__ void pie_hc_rmsnorm_f32(const pie::bf16* __restrict__ streams, float* __restrict__ y,
                                   pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                   float eps)
{
    pie::windowed<&pie_hc_rmsnorm_f32_rows>(win, pie::by_rows(streams, width),
                                            pie::by_rows(y, width), live_rows_fallback, width, eps);
}

// 2. fused.hc_mix: (sum_s normed[s, c] * sigmoid(gates[s, c])) / streams
__device__ __forceinline__ void pie_hc_mix_bf16_rows(pie::Live live,
                                                     const pie::bf16* __restrict__ gates,
                                                     const pie::bf16* __restrict__ normed,
                                                     pie::bf16* __restrict__ y,
                                                     uint32_t live_rows_fallback, uint32_t hidden,
                                                     uint32_t streams)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t r = static_cast<size_t>(row);
    const size_t sh = static_cast<size_t>(streams) * hidden;
    const pie::bf16* gr = gates + r * sh;
    const pie::bf16* nr = normed + r * sh;
    pie::bf16* orow = y + r * hidden;
    const float inv_s = 1.0f / static_cast<float>(streams);

    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        float acc = 0.0f;
        // Avoid CUDA 13.0 sm_120 ptxas 4x-unroll miscompile that hoists
        // `normed + 2 * hidden` via 32-bit `ULEA` without populating the high
        // half of the 64-bit uniform register pair before `IADD.64`.
        const pie::bf16* gp = gr + c;
        const pie::bf16* np = nr + c;
#pragma unroll 1
        for (uint32_t s = 0u; s < streams; ++s, gp += hidden, np += hidden) {
            const float gv = pie::bf16_to_f32(*gp);
            const float sig = 1.0f / (1.0f + expf(-gv));
            acc = fmaf(pie::bf16_to_f32(*np), sig, acc);
        }
        orow[c] = pie::f32_to_bf16(acc * inv_s);
    }
}

extern "C" __global__ void pie_hc_mix_bf16(const pie::bf16* __restrict__ gates,
                                const pie::bf16* __restrict__ normed, pie::bf16* __restrict__ y,
                                pie::FireWindow win, uint32_t live_rows_fallback, uint32_t hidden,
                                uint32_t streams)
{
    pie::windowed<&pie_hc_mix_bf16_rows>(win,
                                         pie::by_rows(gates, streams * hidden),
                                         pie::by_rows(normed, streams * hidden),
                                         pie::by_rows(y, hidden), live_rows_fallback, hidden,
                                         streams);
}

// 3. fused.hc_inject: hyper[s, c] + o[c] * (2 * sigmoid(gates[s] / streams))
__device__ __forceinline__ void pie_hc_inject_bf16_rows(pie::Live live,
                                                        const pie::bf16* __restrict__ o,
                                                        const pie::bf16* __restrict__ gates,
                                                        const pie::bf16* __restrict__ hyper,
                                                        pie::bf16* __restrict__ y,
                                                        uint32_t live_rows_fallback,
                                                        uint32_t hidden, uint32_t streams)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t r = static_cast<size_t>(row);
    const size_t sh = static_cast<size_t>(streams) * hidden;
    const pie::bf16* orow = o + r * hidden;
    const pie::bf16* grow = gates + r * streams;
    const pie::bf16* hrow = hyper + r * sh;
    pie::bf16* yrow = y + r * sh;
    const float inv_s = 1.0f / static_cast<float>(streams);

    for (uint32_t idx = threadIdx.x; idx < sh; idx += blockDim.x) {
        const uint32_t s = idx / hidden;
        const uint32_t c = idx % hidden;
        const float gv = pie::bf16_to_f32(grow[s]) * inv_s;
        const float g = 2.0f / (1.0f + expf(-gv));
        const float val = pie::bf16_to_f32(hrow[idx]) + pie::bf16_to_f32(orow[c]) * g;
        yrow[idx] = pie::f32_to_bf16(val);
    }
}

extern "C" __global__ void pie_hc_inject_bf16(const pie::bf16* __restrict__ o,
                                   const pie::bf16* __restrict__ gates,
                                   const pie::bf16* __restrict__ hyper, pie::bf16* __restrict__ y,
                                   pie::FireWindow win, uint32_t live_rows_fallback,
                                   uint32_t hidden, uint32_t streams)
{
    pie::windowed<&pie_hc_inject_bf16_rows>(win, pie::by_rows(o, hidden),
                                            pie::by_rows(gates, streams),
                                            pie::by_rows(hyper, streams * hidden),
                                            pie::by_rows(y, streams * hidden),
                                            live_rows_fallback, hidden, streams);
}

// 4. fused.ple_gate: dot_s = sum_c key[s,c]*query[s,c], d = dot_s/sqrt(h),
//    g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))), out[s,c] = value[c] * g
__device__ __forceinline__ void pie_ple_gate_bf16_rows(pie::Live live,
                                                       const pie::bf16* __restrict__ key,
                                                       const pie::bf16* __restrict__ query,
                                                       const pie::bf16* __restrict__ value,
                                                       pie::bf16* __restrict__ y,
                                                       uint32_t live_rows_fallback, uint32_t hidden,
                                                       uint32_t streams)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (row >= live_rows || s >= streams) return;

    const size_t r = static_cast<size_t>(row);
    const size_t base = (r * streams + s) * hidden;
    const size_t v_base = r * hidden;
    float dot = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        dot = fmaf(pie::bf16_to_f32(key[base + c]), pie::bf16_to_f32(query[base + c]), dot);
    }
    const float d = hc_block_sum(dot) * rsqrtf(static_cast<float>(hidden));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float sd = sgn * sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float g = 1.0f / (1.0f + expf(-sd));
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        y[base + c] = pie::f32_to_bf16(pie::bf16_to_f32(value[v_base + c]) * g);
    }
}

extern "C" __global__ void pie_ple_gate_bf16(const pie::bf16* __restrict__ key,
                                  const pie::bf16* __restrict__ query,
                                  const pie::bf16* __restrict__ value, pie::bf16* __restrict__ y,
                                  pie::FireWindow win, uint32_t live_rows_fallback, uint32_t hidden,
                                  uint32_t streams)
{
    pie::windowed<&pie_ple_gate_bf16_rows>(win,
                                           pie::by_rows(key, streams * hidden),
                                           pie::by_rows(query, streams * hidden),
                                           pie::by_rows(value, hidden),
                                           pie::by_rows(y, streams * hidden),
                                           live_rows_fallback, hidden, streams);
}

// 5. fused.modulate: form 0=scale_shift, 1=scale, 2=tanh_gate
__device__ __forceinline__ void pie_modulate_bf16_rows(pie::Live live,
                                                       const pie::bf16* __restrict__ x,
                                                       const void* __restrict__ m,
                                                       const uint32_t* __restrict__ lane_of_row,
                                                       pie::bf16* __restrict__ y,
                                                       uint32_t live_rows_fallback, uint32_t width,
                                                       uint32_t form, uint32_t m_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const uint32_t r = row;
    const uint32_t m_row = (lane_of_row != nullptr) ? lane_of_row[r] : r;
    const size_t x_base = static_cast<size_t>(r) * width;
    const size_t m_stride = (form == 0u) ? (2u * width) : width;
    const size_t m_base = static_cast<size_t>(m_row) * m_stride;

    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float xv = pie::bf16_to_f32(x[x_base + c]);
        float out = xv;
        if (form == 0u) {
            const float sc = load_val(m, m_base + c, m_is_f32);
            const float sh = load_val(m, m_base + width + c, m_is_f32);
            out = xv * (sc + 1.0f) + sh;
        } else if (form == 1u) {
            const float sc = load_val(m, m_base + c, m_is_f32);
            out = xv * (sc + 1.0f);
        } else {
            const float g = load_val(m, m_base + c, m_is_f32);
            out = xv * tanhf(g);
        }
        y[x_base + c] = pie::f32_to_bf16(out);
    }
}

extern "C" __global__ void pie_modulate_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ m,
                                  const uint32_t* __restrict__ lane_of_row,
                                  pie::bf16* __restrict__ y, pie::FireWindow win,
                                  uint32_t live_rows_fallback, uint32_t width, uint32_t form,
                                  uint32_t m_is_f32)
{
    pie::windowed<&pie_modulate_bf16_rows>(win, pie::by_rows(x, width),
                                           pie::by_rows(static_cast<const unsigned char*>(m), lane_of_row != nullptr ? 0u : (form == 0u ? 2u : 1u) * width * (m_is_f32 ? 4u : 2u)),
                                           pie::by_rows(lane_of_row, 1), pie::by_rows(y, width),
                                           live_rows_fallback, width, form, m_is_f32);
}
