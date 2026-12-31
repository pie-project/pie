/*
 * Pie ROCm/HIP Hyper-Connection, PLE Gate & AdaLN Modulate Kernels (`kernels/rocm/elemwise/hc_k3.hip`).
 */

#include "include/pie_layout.h"
#include "prim/device.hip"
#include "include/window.h"

__device__ __forceinline__ float hc_load_val(const void* p, size_t idx, uint32_t is_f32) {
    return is_f32 ? static_cast<const float*>(p)[idx] : pie::to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

__device__ __forceinline__ float hc_block_sum(float val) {
    val = pie::wave_sum(val);
    __shared__ float wave_sums[32];
    const uint32_t lane = static_cast<uint32_t>(pie::lane());
    const uint32_t wave = threadIdx.x / static_cast<uint32_t>(pie::kWave);
    if (lane == 0u) wave_sums[wave] = val;
    __syncthreads();
    __shared__ float tot_s;
    if (threadIdx.x == 0u) {
        const uint32_t nw = (blockDim.x + static_cast<uint32_t>(pie::kWave) - 1u)
            / static_cast<uint32_t>(pie::kWave);
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += wave_sums[w];
        tot_s = tot;
    }
    __syncthreads();
    return tot_s;
}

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
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = pie::to_f32(streams[base + c]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(hc_block_sum(ss) / static_cast<float>(width) + eps);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y[base + c] = pie::to_f32(streams[base + c]) * inv_rms;
    }
}

extern "C" __global__ void pie_hc_rmsnorm_f32(const pie::bf16* __restrict__ streams, float* __restrict__ y,
                                   pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                   float eps)
{
    pie::windowed<&pie_hc_rmsnorm_f32_rows>(win, pie::by_rows(streams, width),
                                            pie::by_rows(y, width), live_rows_fallback, width, eps);
}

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
        for (uint32_t s = 0u; s < streams; ++s) {
            const size_t idx = static_cast<size_t>(s) * hidden + c;
            const float sig = 1.0f / (1.0f + expf(-pie::to_f32(gr[idx])));
            acc = fmaf(pie::to_f32(nr[idx]), sig, acc);
        }
        orow[c] = pie::from_f32<pie::bf16>(acc * inv_s);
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
        const float g = 2.0f / (1.0f + expf(-pie::to_f32(grow[s]) * inv_s));
        yrow[idx] = pie::from_f32<pie::bf16>(pie::to_f32(hrow[idx]) + pie::to_f32(orow[c]) * g);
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
        dot = fmaf(pie::to_f32(key[base + c]), pie::to_f32(query[base + c]), dot);
    }
    const float d = hc_block_sum(dot) * rsqrtf(static_cast<float>(hidden));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + expf(-(sgn * sqrtf(fmaxf(fabsf(d), 1e-6f)))));
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        y[base + c] = pie::from_f32<pie::bf16>(pie::to_f32(value[v_base + c]) * g);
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
    const size_t m_base = static_cast<size_t>(m_row) * (form == 0u ? (2u * width) : width);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float xv = pie::to_f32(x[x_base + c]);
        float out_v = xv;
        if (form == 0u) {
            const float scale = hc_load_val(m, m_base + c, m_is_f32);
            const float shift = hc_load_val(m, m_base + width + c, m_is_f32);
            out_v = xv * (1.0f + scale) + shift;
        } else if (form == 1u) {
            out_v = xv * (1.0f + hc_load_val(m, m_base + c, m_is_f32));
        } else {
            out_v = xv * tanhf(hc_load_val(m, m_base + c, m_is_f32));
        }
        y[x_base + c] = pie::from_f32<pie::bf16>(out_v);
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
