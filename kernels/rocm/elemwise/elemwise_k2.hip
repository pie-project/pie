/*
 * Pie ROCm/HIP Single-Pass Elementwise, Norm, Activation & Merge Kernels
 * (`kernels/rocm/elemwise/elemwise_k2.hip`).
 *
 * Standalone v6 Tier-1 HIP source runtime-JIT'd by `backend-cuda::kernels_cuda::jit::hiprtc`
 * against `include/pie_layout.h` and `prim/device.hip` (supports both CDNA wavefront-64
 * and RDNA wavefront-32).
 */

#include "include/pie_layout.h"
#include "prim/device.hip"
#include "include/window.h"

__device__ __forceinline__ float load_bf16_or_f32(const void* p, size_t idx, uint32_t is_f32) {
    return is_f32
        ? static_cast<const float*>(p)[idx]
        : pie::to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

__device__ __forceinline__ float block_sum_f32(float val) {
    val = pie::wave_sum(val);
    __shared__ float wave_sums[32];
    const uint32_t lane = static_cast<uint32_t>(pie::lane());
    const uint32_t wave = threadIdx.x / static_cast<uint32_t>(pie::kWave);
    if (lane == 0u) wave_sums[wave] = val;
    __syncthreads();
    __shared__ float total_shared;
    if (threadIdx.x == 0u) {
        const uint32_t nw = (blockDim.x + static_cast<uint32_t>(pie::kWave) - 1u)
            / static_cast<uint32_t>(pie::kWave);
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += wave_sums[w];
        total_shared = tot;
    }
    __syncthreads();
    return total_shared;
}

__device__ __forceinline__ void pie_rmsnorm_bf16_rows(pie::Live live,
                                                      const pie::bf16* __restrict__ x,
                                                      const void* __restrict__ weight,
                                                      pie::bf16* __restrict__ y,
                                                      uint32_t live_rows_fallback, uint32_t width,
                                                      uint32_t head_dim, uint32_t weight_width,
                                                      float eps, uint32_t plus_one,
                                                      uint32_t has_weight, uint32_t weight_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t heads = width / head_dim;
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    if (row >= live_rows || head >= heads) return;
    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(head) * head_dim;
    const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);
    // Eight bf16 a 16-byte load, the row held in registers (one read of x):
    // a decode row of a few thousand columns is a handful of loads a lane.
    constexpr uint32_t kVecPerLane = 4u;
    if (head_dim % 8u == 0u && (base % 8u) == 0u && (w_base % 8u) == 0u
        && head_dim <= blockDim.x * 8u * kVecPerLane) {
        const uint32_t vecs = head_dim / 8u;
        const uint4* xv = reinterpret_cast<const uint4*>(x + base);
        uint4 held[kVecPerLane];
        float sq = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kVecPerLane; ++i) {
            const uint32_t v = threadIdx.x + i * blockDim.x;
            held[i] = (v < vecs) ? xv[v] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t words[4] = {held[i].x, held[i].y, held[i].z, held[i].w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float lo = __uint_as_float(words[j] << 16);
                const float hi = __uint_as_float(words[j] & 0xffff0000u);
                sq = fmaf(lo, lo, sq);
                sq = fmaf(hi, hi, sq);
            }
        }
        const float inv = rsqrtf(block_sum_f32(sq) / static_cast<float>(head_dim) + eps);
        uint4* yv = reinterpret_cast<uint4*>(y + base);
#pragma unroll
        for (uint32_t i = 0u; i < kVecPerLane; ++i) {
            const uint32_t v = threadIdx.x + i * blockDim.x;
            if (v >= vecs) continue;
            const uint32_t words[4] = {held[i].x, held[i].y, held[i].z, held[i].w};
            uint32_t out[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = v * 8u + j * 2u;
                float w0 = 1.0f, w1 = 1.0f;
                if (has_weight && weight != nullptr) {
                    w0 = load_bf16_or_f32(weight, w_base + c, weight_is_f32);
                    w1 = load_bf16_or_f32(weight, w_base + c + 1u, weight_is_f32);
                    if (plus_one) {
                        w0 += 1.0f;
                        w1 += 1.0f;
                    }
                }
                const pie::bf16 r0 = pie::from_f32<pie::bf16>(__uint_as_float(words[j] << 16) * inv * w0);
                const pie::bf16 r1 = pie::from_f32<pie::bf16>(__uint_as_float(words[j] & 0xffff0000u) * inv * w1);
                out[j] = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, r0))
                    | (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, r1)) << 16);
            }
            yv[v] = make_uint4(out[0], out[1], out[2], out[3]);
        }
        return;
    }
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float v = pie::to_f32(x[base + c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_f32(sum_sq) / static_cast<float>(head_dim) + eps);
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        float w = 1.0f;
        if (has_weight && weight != nullptr) {
            w = load_bf16_or_f32(weight, w_base + c, weight_is_f32);
            if (plus_one) w += 1.0f;
        }
        y[base + c] = pie::from_f32<pie::bf16>(pie::to_f32(x[base + c]) * inv_rms * w);
    }
}

extern "C" __global__ void pie_rmsnorm_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ weight,
                                 pie::bf16* __restrict__ y, pie::FireWindow win,
                                 uint32_t live_rows_fallback, uint32_t width, uint32_t head_dim,
                                 uint32_t weight_width, float eps, uint32_t plus_one,
                                 uint32_t has_weight, uint32_t weight_is_f32)
{
    pie::windowed<&pie_rmsnorm_bf16_rows>(win, pie::by_rows(x, width), weight,
                                          pie::by_rows(y, width), live_rows_fallback, width,
                                          head_dim, weight_width, eps, plus_one, has_weight,
                                          weight_is_f32);
}

__device__ __forceinline__ void pie_residual_add_bf16_rows(pie::Live live,
                                                           const pie::bf16* __restrict__ x,
                                                           const pie::bf16* __restrict__ y,
                                                           pie::bf16* __restrict__ y_out,
                                                           uint32_t live_rows_fallback,
                                                           uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = pie::from_f32<pie::bf16>(pie::to_f32(x[base + c]) + pie::to_f32(y[base + c]));
    }
}

extern "C" __global__ void pie_residual_add_bf16(const pie::bf16* __restrict__ x,
                                      const pie::bf16* __restrict__ y,
                                      pie::bf16* __restrict__ y_out, pie::FireWindow win,
                                      uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_residual_add_bf16_rows>(win, pie::by_rows(x, width), pie::by_rows(y, width),
                                               pie::by_rows(y_out, width), live_rows_fallback,
                                               width);
}

__device__ __forceinline__ void pie_residual_add_f32_rows(pie::Live live,
                                                          const float* __restrict__ x,
                                                          const float* __restrict__ y,
                                                          float* __restrict__ y_out,
                                                          uint32_t live_rows_fallback,
                                                          uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = x[base + c] + y[base + c];
    }
}

extern "C" __global__ void pie_residual_add_f32(const float* __restrict__ x, const float* __restrict__ y,
                                     float* __restrict__ y_out, pie::FireWindow win,
                                     uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_residual_add_f32_rows>(win, pie::by_rows(x, width), pie::by_rows(y, width),
                                              pie::by_rows(y_out, width), live_rows_fallback,
                                              width);
}

__device__ __forceinline__ void pie_gated_residual_add_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const pie::bf16* __restrict__ y,
    const void* __restrict__ g, const uint32_t* __restrict__ lane_of_row,
    pie::bf16* __restrict__ y_out, uint32_t live_rows_fallback, uint32_t width, uint32_t g_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const uint32_t r = row;
    const uint32_t g_row = (lane_of_row != nullptr) ? lane_of_row[r] : r;
    const size_t base = static_cast<size_t>(r) * width;
    const size_t g_base = static_cast<size_t>(g_row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float xv = pie::to_f32(x[base + c]);
        const float yv = pie::to_f32(y[base + c]);
        const float gv = load_bf16_or_f32(g, g_base + c, g_is_f32);
        y_out[base + c] = pie::from_f32<pie::bf16>(yv + gv * xv);
    }
}

extern "C" __global__ void pie_gated_residual_add_bf16(const pie::bf16* __restrict__ x,
                                            const pie::bf16* __restrict__ y,
                                            const void* __restrict__ g,
                                            const uint32_t* __restrict__ lane_of_row,
                                            pie::bf16* __restrict__ y_out, pie::FireWindow win,
                                            uint32_t live_rows_fallback, uint32_t width,
                                            uint32_t g_is_f32)
{
    pie::windowed<&pie_gated_residual_add_bf16_rows>(win, pie::by_rows(x, width),
                                                     pie::by_rows(y, width),
                                                     pie::by_rows(static_cast<const unsigned char*>(g), lane_of_row != nullptr ? 0u : width * (g_is_f32 ? 4u : 2u)),
                                                     pie::by_rows(lane_of_row, 1),
                                                     pie::by_rows(y_out, width), live_rows_fallback,
                                                     width, g_is_f32);
}

__device__ __forceinline__ void pie_gated_residual_add_f32_rows(
    pie::Live live, const float* __restrict__ x, const float* __restrict__ y,
    const void* __restrict__ g, const uint32_t* __restrict__ lane_of_row,
    float* __restrict__ y_out, uint32_t live_rows_fallback, uint32_t width, uint32_t g_is_f32)
{
    const uint32_t row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;
    const uint32_t g_row = (lane_of_row != nullptr) ? lane_of_row[row] : row;
    const size_t base = static_cast<size_t>(row) * width;
    const size_t g_base = static_cast<size_t>(g_row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float gv = load_bf16_or_f32(g, g_base + c, g_is_f32);
        y_out[base + c] = y[base + c] + gv * x[base + c];
    }
}

extern "C" __global__ void pie_gated_residual_add_f32(const float* __restrict__ x,
                                           const float* __restrict__ y,
                                           const void* __restrict__ g,
                                           const uint32_t* __restrict__ lane_of_row,
                                           float* __restrict__ y_out, pie::FireWindow win,
                                           uint32_t live_rows_fallback, uint32_t width,
                                           uint32_t g_is_f32)
{
    pie::windowed<&pie_gated_residual_add_f32_rows>(
        win, pie::by_rows(x, width), pie::by_rows(y, width),
        pie::by_rows(static_cast<const unsigned char*>(g),
                     lane_of_row != nullptr ? 0u : width * (g_is_f32 ? 4u : 2u)),
        pie::by_rows(lane_of_row, 1), pie::by_rows(y_out, width), live_rows_fallback, width,
        g_is_f32);
}

__device__ __forceinline__ void pie_residual_add_rmsnorm_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const pie::bf16* __restrict__ y,
    const void* __restrict__ weight, pie::bf16* __restrict__ y_out, pie::bf16* __restrict__ out,
    uint32_t live_rows_fallback, uint32_t width, float eps, uint32_t plus_one,
    uint32_t weight_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const pie::bf16 s_bf16 = pie::from_f32<pie::bf16>(pie::to_f32(x[base + c]) + pie::to_f32(y[base + c]));
        y_out[base + c] = s_bf16;
        const float s = pie::to_f32(s_bf16);
        sum_sq = fmaf(s, s, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_f32(sum_sq) / static_cast<float>(width) + eps);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float s = pie::to_f32(y_out[base + c]);
        float w = load_bf16_or_f32(weight, c, weight_is_f32);
        if (plus_one) w += 1.0f;
        out[base + c] = pie::from_f32<pie::bf16>(s * inv_rms * w);
    }
}

extern "C" __global__ void pie_residual_add_rmsnorm_bf16(const pie::bf16* __restrict__ x,
                                              const pie::bf16* __restrict__ y,
                                              const void* __restrict__ weight,
                                              pie::bf16* __restrict__ y_out,
                                              pie::bf16* __restrict__ out, pie::FireWindow win,
                                              uint32_t live_rows_fallback, uint32_t width,
                                              float eps, uint32_t plus_one, uint32_t weight_is_f32)
{
    pie::windowed<&pie_residual_add_rmsnorm_bf16_rows>(win, pie::by_rows(x, width),
                                                       pie::by_rows(y, width), weight,
                                                       pie::by_rows(y_out, width),
                                                       pie::by_rows(out, width), live_rows_fallback,
                                                       width, eps, plus_one, weight_is_f32);
}

__device__ __forceinline__ void pie_softcap_bf16_rows(pie::Live live,
                                                      const pie::bf16* __restrict__ x,
                                                      pie::bf16* __restrict__ y_out,
                                                      uint32_t live_rows_fallback, uint32_t width,
                                                      float cap)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const float inv_cap = 1.0f / cap;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = pie::from_f32<pie::bf16>(cap * tanhf(pie::to_f32(x[base + c]) * inv_cap));
    }
}

extern "C" __global__ void pie_softcap_bf16(const pie::bf16* __restrict__ x, pie::bf16* __restrict__ y_out,
                                 pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                 float cap)
{
    pie::windowed<&pie_softcap_bf16_rows>(win, pie::by_rows(x, width), pie::by_rows(y_out, width),
                                          live_rows_fallback, width, cap);
}

__device__ __forceinline__ void pie_softcap_f32_rows(pie::Live live, const float* __restrict__ x,
                                                     float* __restrict__ y_out,
                                                     uint32_t live_rows_fallback, uint32_t width,
                                                     float cap)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const float inv_cap = 1.0f / cap;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = cap * tanhf(x[base + c] * inv_cap);
    }
}

extern "C" __global__ void pie_softcap_f32(const float* __restrict__ x, float* __restrict__ y_out,
                                pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                float cap)
{
    pie::windowed<&pie_softcap_f32_rows>(win, pie::by_rows(x, width), pie::by_rows(y_out, width),
                                         live_rows_fallback, width, cap);
}

__device__ __forceinline__ void pie_relu2_bf16_rows(pie::Live live, const pie::bf16* __restrict__ x,
                                                    pie::bf16* __restrict__ y,
                                                    uint32_t live_rows_fallback, uint32_t width,
                                                    uint32_t fan)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback) * (fan > 0u ? fan : 1u);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = fmaxf(pie::to_f32(x[base + c]), 0.0f);
        y[base + c] = pie::from_f32<pie::bf16>(v * v);
    }
}

extern "C" __global__ void pie_relu2_bf16(const pie::bf16* __restrict__ x, pie::bf16* __restrict__ y,
                               pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                               uint32_t fan)
{
    pie::windowed<&pie_relu2_bf16_rows>(win, pie::by_rows(x, width * (fan > 0u ? fan : 1u)),
                                        pie::by_rows(y, width * (fan > 0u ? fan : 1u)),
                                        live_rows_fallback, width, fan);
}

__device__ __forceinline__ void pie_relu2_f32_rows(pie::Live live, const float* __restrict__ x,
                                                   float* __restrict__ y,
                                                   uint32_t live_rows_fallback, uint32_t width,
                                                   uint32_t fan)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback) * (fan > 0u ? fan : 1u);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = fmaxf(x[base + c], 0.0f);
        y[base + c] = v * v;
    }
}

extern "C" __global__ void pie_relu2_f32(const float* __restrict__ x, float* __restrict__ y,
                              pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                              uint32_t fan)
{
    pie::windowed<&pie_relu2_f32_rows>(win, pie::by_rows(x, width * (fan > 0u ? fan : 1u)),
                                       pie::by_rows(y, width * (fan > 0u ? fan : 1u)),
                                       live_rows_fallback, width, fan);
}

__device__ __forceinline__ void pie_clamp_fixed_bf16_rows(pie::Live live,
                                                          const pie::bf16* __restrict__ x,
                                                          pie::bf16* __restrict__ y,
                                                          uint32_t live_rows_fallback,
                                                          uint32_t width, float lo, float hi)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y[base + c] = pie::from_f32<pie::bf16>(fminf(fmaxf(pie::to_f32(x[base + c]), lo), hi));
    }
}

extern "C" __global__ void pie_clamp_fixed_bf16(const pie::bf16* __restrict__ x, pie::bf16* __restrict__ y,
                                     pie::FireWindow win, uint32_t live_rows_fallback,
                                     uint32_t width, float lo, float hi)
{
    pie::windowed<&pie_clamp_fixed_bf16_rows>(win, pie::by_rows(x, width), pie::by_rows(y, width),
                                              live_rows_fallback, width, lo, hi);
}

__device__ __forceinline__ void pie_clamp_learned_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const void* __restrict__ lo,
    const void* __restrict__ hi, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, uint32_t bounds_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float lv = load_bf16_or_f32(lo, c, bounds_is_f32);
        const float hv = load_bf16_or_f32(hi, c, bounds_is_f32);
        y[base + c] = pie::from_f32<pie::bf16>(fminf(fmaxf(pie::to_f32(x[base + c]), lv), hv));
    }
}

extern "C" __global__ void pie_clamp_learned_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ lo,
                                       const void* __restrict__ hi, pie::bf16* __restrict__ y,
                                       pie::FireWindow win, uint32_t live_rows_fallback,
                                       uint32_t width, uint32_t bounds_is_f32)
{
    pie::windowed<&pie_clamp_learned_bf16_rows>(win, pie::by_rows(x, width), lo, hi,
                                                pie::by_rows(y, width), live_rows_fallback, width,
                                                bounds_is_f32);
}

__device__ __forceinline__ void pie_add_bias_bf16_rows(pie::Live live,
                                                       const pie::bf16* __restrict__ x,
                                                       const void* __restrict__ bias,
                                                       pie::bf16* __restrict__ y_out,
                                                       uint32_t live_rows_fallback, uint32_t width,
                                                       uint32_t bias_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = pie::from_f32<pie::bf16>(
            pie::to_f32(x[base + c]) + load_bf16_or_f32(bias, c, bias_is_f32));
    }
}

extern "C" __global__ void pie_add_bias_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ bias,
                                  pie::bf16* __restrict__ y_out, pie::FireWindow win,
                                  uint32_t live_rows_fallback, uint32_t width, uint32_t bias_is_f32)
{
    pie::windowed<&pie_add_bias_bf16_rows>(win, pie::by_rows(x, width), bias,
                                           pie::by_rows(y_out, width), live_rows_fallback, width,
                                           bias_is_f32);
}

__device__ __forceinline__ void pie_add_bias_f32_rows(pie::Live live, const float* __restrict__ x,
                                                      const void* __restrict__ bias,
                                                      float* __restrict__ y_out,
                                                      uint32_t live_rows_fallback, uint32_t width,
                                                      uint32_t bias_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        y_out[base + c] = x[base + c] + load_bf16_or_f32(bias, c, bias_is_f32);
    }
}

extern "C" __global__ void pie_add_bias_f32(const float* __restrict__ x, const void* __restrict__ bias,
                                 float* __restrict__ y_out, pie::FireWindow win,
                                 uint32_t live_rows_fallback, uint32_t width, uint32_t bias_is_f32)
{
    pie::windowed<&pie_add_bias_f32_rows>(win, pie::by_rows(x, width), bias,
                                          pie::by_rows(y_out, width), live_rows_fallback, width,
                                          bias_is_f32);
}

__device__ __forceinline__ void pie_layernorm_bf16_rows(pie::Live live,
                                                        const pie::bf16* __restrict__ x,
                                                        const void* __restrict__ weight,
                                                        const void* __restrict__ bias,
                                                        pie::bf16* __restrict__ y,
                                                        uint32_t live_rows_fallback, uint32_t width,
                                                        float eps, uint32_t has_weight,
                                                        uint32_t has_bias, uint32_t weight_is_f32,
                                                        uint32_t bias_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    float local_sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        local_sum += pie::to_f32(x[base + c]);
    }
    const float mean = block_sum_f32(local_sum) / static_cast<float>(width);
    float local_var = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float d = pie::to_f32(x[base + c]) - mean;
        local_var = fmaf(d, d, local_var);
    }
    const float inv_std = rsqrtf(block_sum_f32(local_var) / static_cast<float>(width) + eps);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float v = (pie::to_f32(x[base + c]) - mean) * inv_std;
        if (has_weight && weight != nullptr) v *= load_bf16_or_f32(weight, c, weight_is_f32);
        if (has_bias && bias != nullptr) v += load_bf16_or_f32(bias, c, bias_is_f32);
        y[base + c] = pie::from_f32<pie::bf16>(v);
    }
}

extern "C" __global__ void pie_layernorm_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ weight,
                                   const void* __restrict__ bias, pie::bf16* __restrict__ y,
                                   pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                   float eps, uint32_t has_weight, uint32_t has_bias,
                                   uint32_t weight_is_f32, uint32_t bias_is_f32)
{
    pie::windowed<&pie_layernorm_bf16_rows>(win, pie::by_rows(x, width), weight, bias,
                                            pie::by_rows(y, width), live_rows_fallback, width, eps,
                                            has_weight, has_bias, weight_is_f32, bias_is_f32);
}

__device__ __forceinline__ void pie_rmsnorm_gated_bf16_rows(
    pie::Live live, const void* __restrict__ x, const pie::bf16* __restrict__ gate,
    const void* __restrict__ weight, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, uint32_t head_dim, float eps, uint32_t sigmoid_gate, uint32_t x_is_f32,
    uint32_t has_weight, uint32_t weight_is_f32, uint32_t weight_width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t heads = width / head_dim;
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    if (row >= live_rows || head >= heads) return;
    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(head) * head_dim;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float xv = load_bf16_or_f32(x, base + c, x_is_f32);
        sum_sq = fmaf(xv, xv, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_f32(sum_sq) / static_cast<float>(head_dim) + eps);
    const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float xv = load_bf16_or_f32(x, base + c, x_is_f32);
        const float gv = pie::to_f32(gate[base + c]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        const float g_act = sigmoid_gate ? sig : (gv * sig);
        float w = 1.0f;
        if (has_weight && weight != nullptr) w = load_bf16_or_f32(weight, w_base + c, weight_is_f32);
        y[base + c] = pie::from_f32<pie::bf16>(xv * inv_rms * w * g_act);
    }
}

extern "C" __global__ void pie_rmsnorm_gated_bf16(const void* __restrict__ x,
                                       const pie::bf16* __restrict__ gate,
                                       const void* __restrict__ weight, pie::bf16* __restrict__ y,
                                       pie::FireWindow win, uint32_t live_rows_fallback,
                                       uint32_t width, uint32_t head_dim, float eps,
                                       uint32_t sigmoid_gate, uint32_t x_is_f32,
                                       uint32_t has_weight, uint32_t weight_is_f32,
                                       uint32_t weight_width)
{
    pie::windowed<&pie_rmsnorm_gated_bf16_rows>(win,
                                                pie::by_rows(static_cast<const unsigned char*>(x), width * (x_is_f32 ? 4u : 2u)),
                                                pie::by_rows(gate, width), weight,
                                                pie::by_rows(y, width), live_rows_fallback, width,
                                                head_dim, eps, sigmoid_gate, x_is_f32, has_weight,
                                                weight_is_f32, weight_width);
}

__device__ __forceinline__ void pie_gate_sigmoid_mul_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const pie::bf16* __restrict__ gate,
    pie::bf16* __restrict__ y, uint32_t live_rows_fallback, uint32_t width, uint32_t gate_width,
    uint32_t per_head, float scale)
{
    // Flat over the live rows' elements, four (8 bytes) a thread where the
    // rows and planes allow: at decode rows a block a row left the
    // sigmoid's ALU too few threads in flight. Each element rounds as the
    // row-per-block walk rounded it.
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    if (width == 0u) return;
    const size_t ends = static_cast<size_t>(live_rows) * width;
    const uint32_t head_dim = (per_head && gate_width > 0u) ? (width / gate_width) : 1u;
    auto gated = [&](size_t row, uint32_t c, float xv) {
        const uint32_t gc = per_head ? (c / head_dim) : c;
        const float sig = 1.0f / (1.0f + expf(-pie::to_f32(gate[row * gate_width + gc])));
        return pie::from_f32<pie::bf16>(xv * (sig * scale));
    };
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t lies = reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(y);
    if (width % 4u == 0u && (lies & (4u * sizeof(pie::bf16) - 1u)) == 0u) {
        struct alignas(8) Pack {
            pie::bf16 v[4];
        };
        for (size_t p = first; p < ends / 4u; p += stride) {
            const size_t i = 4u * p;
            const size_t row = i / width;
            const uint32_t c = static_cast<uint32_t>(i - row * width);
            Pack v = reinterpret_cast<const Pack*>(x)[p];
#pragma unroll
            for (int e = 0; e < 4; ++e) v.v[e] = gated(row, c + e, pie::to_f32(v.v[e]));
            reinterpret_cast<Pack*>(y)[p] = v;
        }
        return;
    }
    for (size_t i = first; i < ends; i += stride) {
        const size_t row = i / width;
        const uint32_t c = static_cast<uint32_t>(i - row * width);
        y[i] = gated(row, c, pie::to_f32(x[i]));
    }
}

extern "C" __global__ void pie_gate_sigmoid_mul_bf16(const pie::bf16* __restrict__ x,
                                          const pie::bf16* __restrict__ gate,
                                          pie::bf16* __restrict__ y, pie::FireWindow win,
                                          uint32_t live_rows_fallback, uint32_t width,
                                          uint32_t gate_width, uint32_t per_head, float scale)
{
    pie::windowed<&pie_gate_sigmoid_mul_bf16_rows>(win, pie::by_rows(x, width),
                                                   pie::by_rows(gate, gate_width),
                                                   pie::by_rows(y, width), live_rows_fallback,
                                                   width, gate_width, per_head, scale);
}

__device__ __forceinline__ void pie_standardize_bf16_rows(pie::Live live,
                                                          const pie::bf16* __restrict__ x,
                                                          const void* __restrict__ bias,
                                                          const void* __restrict__ scale,
                                                          pie::bf16* __restrict__ y,
                                                          uint32_t live_rows_fallback,
                                                          uint32_t width, uint32_t param_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = (pie::to_f32(x[base + c]) - load_bf16_or_f32(bias, c, param_is_f32))
            * load_bf16_or_f32(scale, c, param_is_f32);
        y[base + c] = pie::from_f32<pie::bf16>(v);
    }
}

extern "C" __global__ void pie_standardize_bf16(const pie::bf16* __restrict__ x, const void* __restrict__ bias,
                                     const void* __restrict__ scale, pie::bf16* __restrict__ y,
                                     pie::FireWindow win, uint32_t live_rows_fallback,
                                     uint32_t width, uint32_t param_is_f32)
{
    pie::windowed<&pie_standardize_bf16_rows>(win, pie::by_rows(x, width), bias, scale,
                                              pie::by_rows(y, width), live_rows_fallback, width,
                                              param_is_f32);
}

__device__ __forceinline__ void pie_snake_bf16_rows(pie::Live live, const pie::bf16* __restrict__ x,
                                                    const float* __restrict__ alpha,
                                                    const float* __restrict__ beta,
                                                    pie::bf16* __restrict__ y,
                                                    uint32_t live_rows_fallback, uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = pie::to_f32(x[base + c]);
        const float s = sinf(v * expf(alpha[c]));
        y[base + c] = pie::from_f32<pie::bf16>(v + (s * s) / (expf(beta[c]) + 1e-9f));
    }
}

extern "C" __global__ void pie_snake_bf16(const pie::bf16* __restrict__ x, const float* __restrict__ alpha,
                               const float* __restrict__ beta, pie::bf16* __restrict__ y,
                               pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_snake_bf16_rows>(win, pie::by_rows(x, width), alpha, beta,
                                        pie::by_rows(y, width), live_rows_fallback, width);
}

__device__ __forceinline__ void pie_moe_sigmoid_gate_add_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ routed, const pie::bf16* __restrict__ shared,
    const pie::bf16* __restrict__ gate, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, uint32_t gate_stride)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const size_t g_base = static_cast<size_t>(row) * gate_stride;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const uint32_t gc = (gate_stride == 1u) ? 0u : c;
        const float s = 1.0f / (1.0f + expf(-pie::to_f32(gate[g_base + gc])));
        y[base + c] = pie::from_f32<pie::bf16>(
            pie::to_f32(routed[base + c]) + pie::to_f32(shared[base + c]) * s);
    }
}

extern "C" __global__ void pie_moe_sigmoid_gate_add_bf16(const pie::bf16* __restrict__ routed,
                                              const pie::bf16* __restrict__ shared,
                                              const pie::bf16* __restrict__ gate,
                                              pie::bf16* __restrict__ y, pie::FireWindow win,
                                              uint32_t live_rows_fallback, uint32_t width,
                                              uint32_t gate_stride)
{
    pie::windowed<&pie_moe_sigmoid_gate_add_bf16_rows>(win, pie::by_rows(routed, width),
                                                       pie::by_rows(shared, width),
                                                       pie::by_rows(gate, gate_stride),
                                                       pie::by_rows(y, width), live_rows_fallback,
                                                       width, gate_stride);
}

__device__ __forceinline__ void pie_merge_lse_bf16_rows(pie::Live live,
                                                        const pie::bf16* __restrict__ o1,
                                                        const float* __restrict__ lse1,
                                                        const pie::bf16* __restrict__ o2,
                                                        const float* __restrict__ lse2,
                                                        pie::bf16* __restrict__ o_out,
                                                        float* __restrict__ lse_out,
                                                        uint32_t live_rows_fallback,
                                                        uint32_t num_heads, uint32_t head_dim)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (row >= live_rows || h >= num_heads) return;
    const size_t l_idx = static_cast<size_t>(row) * num_heads + h;
    const size_t o_off = l_idx * head_dim;
    const float l1 = lse1[l_idx];
    const float l2 = lse2[l_idx];
    if (!isfinite(l2)) {
        if (o1 != o_out) {
            for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) o_out[o_off + d] = o1[o_off + d];
        }
        if (lse_out != nullptr && threadIdx.x == 0u) lse_out[l_idx] = l1;
        return;
    }
    if (!isfinite(l1)) {
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) o_out[o_off + d] = o2[o_off + d];
        if (lse_out != nullptr && threadIdx.x == 0u) lse_out[l_idx] = l2;
        return;
    }
    const float mx = fmaxf(l1, l2);
    const float w1 = exp2f(l1 - mx);
    const float w2 = exp2f(l2 - mx);
    const float inv_tot = 1.0f / (w1 + w2);
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_out[o_off + d] = pie::from_f32<pie::bf16>(
            (pie::to_f32(o1[o_off + d]) * w1 + pie::to_f32(o2[o_off + d]) * w2) * inv_tot);
    }
    if (lse_out != nullptr && threadIdx.x == 0u) lse_out[l_idx] = mx + log2f(w1 + w2);
}

extern "C" __global__ void pie_merge_lse_bf16(const pie::bf16* __restrict__ o1, const float* __restrict__ lse1,
                                   const pie::bf16* __restrict__ o2, const float* __restrict__ lse2,
                                   pie::bf16* __restrict__ o_out, float* __restrict__ lse_out,
                                   pie::FireWindow win, uint32_t live_rows_fallback,
                                   uint32_t num_heads, uint32_t head_dim)
{
    pie::windowed<&pie_merge_lse_bf16_rows>(win, pie::by_rows(o1, num_heads * head_dim),
                                            pie::by_rows(lse1, num_heads),
                                            pie::by_rows(o2, num_heads * head_dim),
                                            pie::by_rows(lse2, num_heads),
                                            pie::by_rows(o_out, num_heads * head_dim),
                                            pie::by_rows(lse_out, num_heads), live_rows_fallback,
                                            num_heads, head_dim);
}

__device__ __forceinline__ void pie_glu_bf16_rows(pie::Live live,
                                                  const pie::bf16* __restrict__ packed,
                                                  const pie::bf16* __restrict__ gate,
                                                  const pie::bf16* __restrict__ up,
                                                  const float* __restrict__ weights,
                                                  pie::bf16* __restrict__ y,
                                                  uint32_t live_rows_fallback, uint32_t fan,
                                                  uint32_t inter, uint32_t act_kind,
                                                  uint32_t is_packed, uint32_t has_limit,
                                                  float param, float up_cap, float limit)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback) * (fan > 0u ? fan : 1u);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t r = static_cast<size_t>(row);
    const pie::bf16* gr = is_packed ? (packed + r * (2u * inter)) : (gate + r * inter);
    const pie::bf16* ur = is_packed ? (packed + r * (2u * inter) + inter) : (up + r * inter);
    pie::bf16* orow = y + r * inter;
    const float row_w = (weights != nullptr) ? weights[r] : 1.0f;
    // A row's columns stride over the grid's y blocks: a decode row of a
    // wide MLP spreads across the CUs instead of one block walking it.
    for (uint32_t c = blockIdx.y * blockDim.x + threadIdx.x; c < inter; c += gridDim.y * blockDim.x) {
        float g = pie::to_f32(gr[c]);
        float u = pie::to_f32(ur[c]);
        if (has_limit) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        float act = 0.0f;
        if (act_kind == 0u) {
            act = (g / (1.0f + expf(-g))) * u;
        } else if (act_kind == 1u) {
            act = (g / (1.0f + expf(-param * g))) * (u + 1.0f);
        } else if (act_kind == 2u) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(inner)) * u;
        } else {
            // situ: beta * tanh(g / beta) * sigmoid(g) * cap * tanh(u / cap)
            if (up_cap > 0.0f) u = up_cap * tanhf(u / up_cap);
            act = (param * tanhf(g / param) / (1.0f + expf(-g))) * u;
        }
        orow[c] = pie::from_f32<pie::bf16>(act * row_w);
    }
}

extern "C" __global__ void pie_glu_bf16(const pie::bf16* __restrict__ packed,
                             const pie::bf16* __restrict__ gate, const pie::bf16* __restrict__ up,
                             const float* __restrict__ weights, pie::bf16* __restrict__ y,
                             pie::FireWindow win, uint32_t live_rows_fallback, uint32_t fan,
                             uint32_t inter, uint32_t act_kind, uint32_t is_packed,
                             uint32_t has_limit, float param, float up_cap, float limit)
{
    pie::windowed<&pie_glu_bf16_rows>(win, pie::by_rows(packed, 2u * inter * (fan > 0u ? fan : 1u)),
                                      pie::by_rows(gate, inter * (fan > 0u ? fan : 1u)),
                                      pie::by_rows(up, inter * (fan > 0u ? fan : 1u)),
                                      pie::by_rows(weights, (fan > 0u ? fan : 1u)),
                                      pie::by_rows(y, inter * (fan > 0u ? fan : 1u)),
                                      live_rows_fallback, fan, inter, act_kind, is_packed,
                                      has_limit, param, up_cap, limit);
}
