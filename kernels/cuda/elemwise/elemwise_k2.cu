/*
 * Pie CUDA Phase K2 Single-Pass Elementwise, Norm, Activation & Merge Kernels
 * (`kernels/cuda/elemwise/elemwise_k2.cu`).
 *
 * Standalone v6 Tier-1 CUDA source runtime-JIT'd by `backend-cuda::jit::compile_nvrtc`
 * against `pie_layout.cuh` and `device.cuh`. Every kernel accepts `const pie::PieWindow* win`
 * so CUDA Graph capture & moving-window replay work without recompilation.
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

__device__ __forceinline__ float load_bf16_or_f32(const void* p, size_t idx, uint32_t is_f32) {
    return is_f32
        ? static_cast<const float*>(p)[idx]
        : pie::bf16_to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

__device__ __forceinline__ float block_sum_f32(float val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    __shared__ float warp_sums[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) warp_sums[warp] = val;
    __syncthreads();
    __shared__ float total_shared;
    if (threadIdx.x == 0u) {
        const uint32_t nw = (blockDim.x + 31u) >> 5;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += warp_sums[w];
        total_shared = tot;
    }
    __syncthreads();
    return total_shared;
}

// ---------------------------------------------------------------------------
// 1. fused.residual_add (bf16 & f32, works both in-place and out-of-place)
// ---------------------------------------------------------------------------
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
    const pie::bf16* xr = x + base;
    const pie::bf16* yr = y + base;
    pie::bf16* orow = y_out + base;
    if ((width & 7u) == 0u
        && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* yv = reinterpret_cast<const uint4*>(yr);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const uint4 vy = yv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            const pie::bf16* py = reinterpret_cast<const pie::bf16*>(&vy);
            pie::bf16 out8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                out8[e] = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) + pie::bf16_to_f32(py[e]));
            }
            ov[i] = *reinterpret_cast<const uint4*>(out8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            orow[c] = pie::f32_to_bf16(pie::bf16_to_f32(xr[c]) + pie::bf16_to_f32(yr[c]));
        }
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
        const float xv = pie::bf16_to_f32(x[base + c]);
        const float yv = pie::bf16_to_f32(y[base + c]);
        const float gv = load_bf16_or_f32(g, g_base + c, g_is_f32);
        y_out[base + c] = pie::f32_to_bf16(yv + gv * xv);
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

// ---------------------------------------------------------------------------
// 2b. fused.layer_scale_add: y_out = bf16(y + bf16(x * ls)), ls f32 [width].
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pie_layer_scale_add_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const float* __restrict__ ls,
    const pie::bf16* __restrict__ y, pie::bf16* __restrict__ y_out, uint32_t live_rows_fallback,
    uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float scaled = pie::bf16_to_f32(pie::f32_to_bf16(pie::bf16_to_f32(x[base + c]) * ls[c]));
        y_out[base + c] = pie::f32_to_bf16(pie::bf16_to_f32(y[base + c]) + scaled);
    }
}

extern "C" __global__ void pie_layer_scale_add_bf16(const pie::bf16* __restrict__ x,
                                         const float* __restrict__ ls,
                                         const pie::bf16* __restrict__ y,
                                         pie::bf16* __restrict__ y_out, pie::FireWindow win,
                                         uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_layer_scale_add_bf16_rows>(win, pie::by_rows(x, width), ls,
                                                  pie::by_rows(y, width),
                                                  pie::by_rows(y_out, width), live_rows_fallback,
                                                  width);
}

// One warp a row, eight channels a lane a step (width % 8 == 0); a scalar
// walk where a row's base is not 16-byte aligned.
__device__ __forceinline__ void pie_layer_scale_add_bf16_v8_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const float* __restrict__ ls,
    const pie::bf16* __restrict__ y, pie::bf16* __restrict__ y_out, uint32_t live_rows_fallback,
    uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x + base) | reinterpret_cast<uintptr_t>(y + base)
                           | reinterpret_cast<uintptr_t>(y_out + base) | reinterpret_cast<uintptr_t>(ls)) & 15u) == 0;
    if (!aligned) {
        for (uint32_t c = lane; c < width; c += 32) {
            const float scaled = pie::bf16_to_f32(pie::f32_to_bf16(pie::bf16_to_f32(x[base + c]) * ls[c]));
            y_out[base + c] = pie::f32_to_bf16(pie::bf16_to_f32(y[base + c]) + scaled);
        }
        return;
    }
    for (uint32_t c = lane * 8; c < width; c += 256) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + base + c);
        const uint4 yv = *reinterpret_cast<const uint4*>(y + base + c);
        const float4 l0 = *reinterpret_cast<const float4*>(ls + c);
        const float4 l1 = *reinterpret_cast<const float4*>(ls + c + 4);
        const pie::bf16* xs = reinterpret_cast<const pie::bf16*>(&xv);
        const pie::bf16* ys = reinterpret_cast<const pie::bf16*>(&yv);
        const float lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        uint4 ov;
        pie::bf16* os = reinterpret_cast<pie::bf16*>(&ov);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float scaled = pie::bf16_to_f32(pie::f32_to_bf16(pie::bf16_to_f32(xs[k]) * lv[k]));
            os[k] = pie::f32_to_bf16(pie::bf16_to_f32(ys[k]) + scaled);
        }
        *reinterpret_cast<uint4*>(y_out + base + c) = ov;
    }
}

extern "C" __global__ void pie_layer_scale_add_bf16_v8(const pie::bf16* __restrict__ x,
                                            const float* __restrict__ ls,
                                            const pie::bf16* __restrict__ y,
                                            pie::bf16* __restrict__ y_out, pie::FireWindow win,
                                            uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_layer_scale_add_bf16_v8_rows>(win, pie::by_rows(x, width), ls,
                                                     pie::by_rows(y, width),
                                                     pie::by_rows(y_out, width), live_rows_fallback,
                                                     width);
}

// ---------------------------------------------------------------------------
// 2. fused.residual_add_rmsnorm (bf16, standard & plus_one, bf16/f32 weight)
// ---------------------------------------------------------------------------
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
    const pie::bf16* xr = x + base;
    const pie::bf16* yr = y + base;
    pie::bf16* yor = y_out + base;
    pie::bf16* orow = out + base;

    float sum_sq = 0.0f;
    const bool vec_xy = ((width & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(yor) & 15u) == 0u);
    if (vec_xy) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* yv = reinterpret_cast<const uint4*>(yr);
        uint4* yov = reinterpret_cast<uint4*>(yor);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const uint4 vy = yv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            const pie::bf16* py = reinterpret_cast<const pie::bf16*>(&vy);
            pie::bf16 s8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const pie::bf16 sb = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) + pie::bf16_to_f32(py[e]));
                s8[e] = sb;
                const float sf = pie::bf16_to_f32(sb);
                sum_sq = fmaf(sf, sf, sum_sq);
            }
            yov[i] = *reinterpret_cast<const uint4*>(s8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const pie::bf16 s_bf16 = pie::f32_to_bf16(pie::bf16_to_f32(xr[c]) + pie::bf16_to_f32(yr[c]));
            yor[c] = s_bf16;
            const float s = pie::bf16_to_f32(s_bf16);
            sum_sq = fmaf(s, s, sum_sq);
        }
    }
    const float total = block_sum_f32(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
    if (vec_xy && !weight_is_f32
        && ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* yov = reinterpret_cast<const uint4*>(yor);
        const uint4* wv = reinterpret_cast<const uint4*>(weight);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vs = yov[i];
            const uint4 vw = wv[i];
            const pie::bf16* ps = reinterpret_cast<const pie::bf16*>(&vs);
            const pie::bf16* pw = reinterpret_cast<const pie::bf16*>(&vw);
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float w = pie::bf16_to_f32(pw[e]);
                if (plus_one) w += 1.0f;
                o8[e] = pie::f32_to_bf16(pie::bf16_to_f32(ps[e]) * inv_rms * w);
            }
            ov[i] = *reinterpret_cast<const uint4*>(o8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float s = pie::bf16_to_f32(yor[c]);
            float w = load_bf16_or_f32(weight, c, weight_is_f32);
            if (plus_one) w += 1.0f;
            orow[c] = pie::f32_to_bf16(s * inv_rms * w);
        }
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

// ---------------------------------------------------------------------------
// 3. fused.softcap (bf16 & f32)
// ---------------------------------------------------------------------------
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
    const pie::bf16* xr = x + base;
    pie::bf16* orow = y_out + base;
    const float inv_cap = 1.0f / cap;
    if (((width & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o8[e] = pie::f32_to_bf16(cap * tanhf(pie::bf16_to_f32(px[e]) * inv_cap));
            }
            ov[i] = *reinterpret_cast<const uint4*>(o8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float v = pie::bf16_to_f32(xr[c]);
            orow[c] = pie::f32_to_bf16(cap * tanhf(v * inv_cap));
        }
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

// ---------------------------------------------------------------------------
// 4. fused.relu2 (bf16 & f32)
// ---------------------------------------------------------------------------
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
        const float v = fmaxf(pie::bf16_to_f32(x[base + c]), 0.0f);
        y[base + c] = pie::f32_to_bf16(v * v);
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

// ---------------------------------------------------------------------------
// 5. fused.clamp (fixed & learned, bf16 & f32)
// ---------------------------------------------------------------------------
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
        const float v = fminf(fmaxf(pie::bf16_to_f32(x[base + c]), lo), hi);
        y[base + c] = pie::f32_to_bf16(v);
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
        const float v = fminf(fmaxf(pie::bf16_to_f32(x[base + c]), lv), hv);
        y[base + c] = pie::f32_to_bf16(v);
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

// ---------------------------------------------------------------------------
// 6. fused.add_bias (bf16 & f32)
// ---------------------------------------------------------------------------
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
    const pie::bf16* xr = x + base;
    pie::bf16* orow = y_out + base;
    if (!bias_is_f32
        && ((width & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* bv = reinterpret_cast<const uint4*>(bias);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const uint4 vb = bv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            const pie::bf16* pb = reinterpret_cast<const pie::bf16*>(&vb);
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o8[e] = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) + pie::bf16_to_f32(pb[e]));
            }
            ov[i] = *reinterpret_cast<const uint4*>(o8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float v = pie::bf16_to_f32(xr[c]) + load_bf16_or_f32(bias, c, bias_is_f32);
            orow[c] = pie::f32_to_bf16(v);
        }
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

// ---------------------------------------------------------------------------
// 7. fused.layernorm (bf16, optional weight & bias)
// ---------------------------------------------------------------------------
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
    const pie::bf16* xr = x + base;
    pie::bf16* yr = y + base;

    const bool vec_x = ((width & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u);
    float local_sum = 0.0f;
    if (vec_x) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
#pragma unroll
            for (int e = 0; e < 8; ++e) local_sum += pie::bf16_to_f32(px[e]);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            local_sum += pie::bf16_to_f32(xr[c]);
        }
    }
    const float mean = block_sum_f32(local_sum) / static_cast<float>(width);

    float local_var = 0.0f;
    if (vec_x) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float d = pie::bf16_to_f32(px[e]) - mean;
                local_var = fmaf(d, d, local_var);
            }
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            const float d = pie::bf16_to_f32(xr[c]) - mean;
            local_var = fmaf(d, d, local_var);
        }
    }
    const float inv_std = rsqrtf(block_sum_f32(local_var) / static_cast<float>(width) + eps);

    if (vec_x && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        uint4* yv = reinterpret_cast<uint4*>(yr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            const uint32_t c0 = i << 3;
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = (pie::bf16_to_f32(px[e]) - mean) * inv_std;
                if (has_weight && weight != nullptr) {
                    v *= load_bf16_or_f32(weight, c0 + e, weight_is_f32);
                }
                if (has_bias && bias != nullptr) {
                    v += load_bf16_or_f32(bias, c0 + e, bias_is_f32);
                }
                o8[e] = pie::f32_to_bf16(v);
            }
            yv[i] = *reinterpret_cast<const uint4*>(o8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
            float v = (pie::bf16_to_f32(xr[c]) - mean) * inv_std;
            if (has_weight && weight != nullptr) {
                v *= load_bf16_or_f32(weight, c, weight_is_f32);
            }
            if (has_bias && bias != nullptr) {
                v += load_bf16_or_f32(bias, c, bias_is_f32);
            }
            yr[c] = pie::f32_to_bf16(v);
        }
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

// 7a. Warp-per-row fast path for `fused.layernorm`: bf16 rows of width % 8 == 0
// and width <= 8 * 8 * 32 (2048). One read of the row held in registers, two
// warp-shuffle reductions, no block barriers; a block carries blockDim.x / 32 rows.
// Narrow rows (vision towers at 144..1152 channels over tens of thousands of
// tokens) otherwise leave most of a 256-thread block idle behind two
// block-wide reductions per row.
__device__ __forceinline__ void pie_layernorm_warp_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const void* __restrict__ weight,
    const void* __restrict__ bias, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, float eps, uint32_t has_weight, uint32_t has_bias, uint32_t weight_is_f32,
    uint32_t bias_is_f32)
{
    constexpr int VMAX = 8;  // uint4 (8 x bf16) per lane
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const bool use_w = has_weight && weight != nullptr;
    const bool use_b = has_bias && bias != nullptr;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15u) != 0u) {
        // Unaligned planes: the same row, scalar, three reads.
        const pie::bf16* xr = x + base;
        pie::bf16* yr = y + base;
        float s = 0.0f;
        for (uint32_t c = lane; c < width; c += 32u) s += pie::bf16_to_f32(xr[c]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float m = s / static_cast<float>(width);
        float q = 0.0f;
        for (uint32_t c = lane; c < width; c += 32u) {
            const float d = pie::bf16_to_f32(xr[c]) - m;
            q = fmaf(d, d, q);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        const float is = rsqrtf(q / static_cast<float>(width) + eps);
        for (uint32_t c = lane; c < width; c += 32u) {
            float r = (pie::bf16_to_f32(xr[c]) - m) * is;
            if (use_w) r *= load_bf16_or_f32(weight, c, weight_is_f32);
            if (use_b) r += load_bf16_or_f32(bias, c, bias_is_f32);
            yr[c] = pie::f32_to_bf16(r);
        }
        return;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x + base);
    uint4* yv = reinterpret_cast<uint4*>(y + base);
    const uint32_t vecs = width >> 3;

    float v[VMAX][8];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < VMAX; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < vecs) {
            const uint4 q = xv[i];
            const pie::bf16* p = reinterpret_cast<const pie::bf16*>(&q);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[j][e] = pie::bf16_to_f32(p[e]);
                sum += v[j][e];
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / static_cast<float>(width);

    float var = 0.0f;
#pragma unroll
    for (int j = 0; j < VMAX; ++j) {
        if (lane + 32u * j < vecs) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float d = v[j][e] - mean;
                var = fmaf(d, d, var);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv_std = rsqrtf(var / static_cast<float>(width) + eps);

#pragma unroll
    for (int j = 0; j < VMAX; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < vecs) {
            const uint32_t c0 = i << 3;
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float r = (v[j][e] - mean) * inv_std;
                if (use_w) r *= load_bf16_or_f32(weight, c0 + e, weight_is_f32);
                if (use_b) r += load_bf16_or_f32(bias, c0 + e, bias_is_f32);
                o8[e] = pie::f32_to_bf16(r);
            }
            yv[i] = *reinterpret_cast<const uint4*>(o8);
        }
    }
}

extern "C" __global__ void pie_layernorm_warp_bf16(const pie::bf16* __restrict__ x,
                                        const void* __restrict__ weight,
                                        const void* __restrict__ bias, pie::bf16* __restrict__ y,
                                        pie::FireWindow win, uint32_t live_rows_fallback,
                                        uint32_t width, float eps, uint32_t has_weight,
                                        uint32_t has_bias, uint32_t weight_is_f32,
                                        uint32_t bias_is_f32)
{
    pie::windowed<&pie_layernorm_warp_bf16_rows>(win, pie::by_rows(x, width), weight, bias,
                                                 pie::by_rows(y, width), live_rows_fallback, width,
                                                 eps, has_weight, has_bias, weight_is_f32,
                                                 bias_is_f32);
}

// 7b. fused.layernorm, a warp a row: a row of `width` (a multiple of 256, at
// most 256 * LN_WARP_VECS) bf16 held in the warp's registers, read once, its
// mean and variance reduced by shuffles alone. Eight rows a 256-thread block.
#define LN_WARP_VECS 8
__device__ __forceinline__ void pie_layernorm_bf16_warp_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const void* __restrict__ weight,
    const void* __restrict__ bias, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, float eps, uint32_t has_weight, uint32_t has_bias, uint32_t weight_is_f32,
    uint32_t bias_is_f32)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    const uint4* xv = reinterpret_cast<const uint4*>(x + base);
    uint4* yv = reinterpret_cast<uint4*>(y + base);
    const uint32_t vecs = width >> 8;  // uint4s a lane

    uint4 held[LN_WARP_VECS];
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < LN_WARP_VECS; ++i) {
        if (i < vecs) {
            held[i] = xv[i * 32u + lane];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&held[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) sum += pie::bf16_to_f32(px[e]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float mean = sum / static_cast<float>(width);

    float var = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < LN_WARP_VECS; ++i) {
        if (i < vecs) {
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&held[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float d = pie::bf16_to_f32(px[e]) - mean;
                var = fmaf(d, d, var);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    const float inv_std = rsqrtf(var / static_cast<float>(width) + eps);

#pragma unroll
    for (uint32_t i = 0; i < LN_WARP_VECS; ++i) {
        if (i < vecs) {
            const uint32_t c0 = (i * 32u + lane) << 3;
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&held[i]);
            float wv[8], bv[8];
            if (has_weight && weight != nullptr && !weight_is_f32 && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)) {
                const uint4 w4 = reinterpret_cast<const uint4*>(weight)[c0 >> 3];
                const pie::bf16* pw = reinterpret_cast<const pie::bf16*>(&w4);
#pragma unroll
                for (int e = 0; e < 8; ++e) wv[e] = pie::bf16_to_f32(pw[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    wv[e] = (has_weight && weight != nullptr) ? load_bf16_or_f32(weight, c0 + e, weight_is_f32) : 1.0f;
            }
            if (has_bias && bias != nullptr && !bias_is_f32 && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u)) {
                const uint4 b4 = reinterpret_cast<const uint4*>(bias)[c0 >> 3];
                const pie::bf16* pb = reinterpret_cast<const pie::bf16*>(&b4);
#pragma unroll
                for (int e = 0; e < 8; ++e) bv[e] = pie::bf16_to_f32(pb[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    bv[e] = (has_bias && bias != nullptr) ? load_bf16_or_f32(bias, c0 + e, bias_is_f32) : 0.0f;
            }
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = (pie::bf16_to_f32(px[e]) - mean) * inv_std;
                v *= wv[e];
                v += bv[e];
                o8[e] = pie::f32_to_bf16(v);
            }
            yv[i * 32u + lane] = *reinterpret_cast<const uint4*>(o8);
        }
    }
}

extern "C" __global__ void pie_layernorm_bf16_warp(const pie::bf16* __restrict__ x,
                                        const void* __restrict__ weight,
                                        const void* __restrict__ bias, pie::bf16* __restrict__ y,
                                        pie::FireWindow win, uint32_t live_rows_fallback,
                                        uint32_t width, float eps, uint32_t has_weight,
                                        uint32_t has_bias, uint32_t weight_is_f32,
                                        uint32_t bias_is_f32)
{
    pie::windowed<&pie_layernorm_bf16_warp_rows>(win, pie::by_rows(x, width), weight, bias,
                                                 pie::by_rows(y, width), live_rows_fallback, width,
                                                 eps, has_weight, has_bias, weight_is_f32,
                                                 bias_is_f32);
}

// 8a. Multi-warp-per-block vectorized fast path for `fused.rmsnorm_gated`
// (head_dim <= 256, head_dim % 4 == 0): 8 warps (256 threads) per CTA, 1 warp
// per (row, head), float4/uint2 loads & stores, zero __syncthreads().
__device__ __forceinline__ void pie_rmsnorm_gated_warp_bf16_rows(
    pie::Live live, const void* __restrict__ x, const pie::bf16* __restrict__ gate,
    const void* __restrict__ weight, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, uint32_t head_dim, float eps, uint32_t sigmoid_gate, uint32_t x_is_f32,
    uint32_t has_weight, uint32_t weight_is_f32, uint32_t weight_width)
{
    pie::pdl_wait();
    pie::pdl_launch();
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t heads = width / head_dim;
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_cta = blockDim.x >> 5;
    const uint32_t global_warp = blockIdx.x * warps_per_cta + warp_in_cta;
    const uint32_t total_heads = live_rows * heads;
    if (global_warp >= total_heads) return;

    const uint32_t row = global_warp / heads;
    const uint32_t head = global_warp - row * heads;
    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(head) * head_dim;
    const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);

    const uint32_t vecs4 = head_dim >> 2;
    const uint2* gv4 = reinterpret_cast<const uint2*>(gate + base);
    uint2* yv4 = reinterpret_cast<uint2*>(y + base);
    const bool w_aligned = has_weight && weight != nullptr
        && (weight_is_f32
            ? ((reinterpret_cast<uintptr_t>(static_cast<const float*>(weight) + w_base) & 15u) == 0u)
            : ((reinterpret_cast<uintptr_t>(static_cast<const pie::bf16*>(weight) + w_base) & 7u) == 0u));

    float sum_sq = 0.0f;
    if (vecs4 <= 32u) {
        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < vecs4) {
            if (x_is_f32) {
                const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[lane];
                xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
            } else {
                const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[lane];
                const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
                for (int e = 0; e < 4; ++e) xv[e] = pie::bf16_to_f32(px[e]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) sum_sq = fmaf(xv[e], xv[e], sum_sq);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        if (lane < vecs4) {
            const uint2 vg = gv4[lane];
            const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
            float wv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (w_aligned) {
                if (weight_is_f32) {
                    const float4 wf = reinterpret_cast<const float4*>(static_cast<const float*>(weight) + w_base)[lane];
                    wv[0] = wf.x; wv[1] = wf.y; wv[2] = wf.z; wv[3] = wf.w;
                } else {
                    const uint2 wb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(weight) + w_base)[lane];
                    const pie::bf16* pw = reinterpret_cast<const pie::bf16*>(&wb);
#pragma unroll
                    for (int e = 0; e < 4; ++e) wv[e] = pie::bf16_to_f32(pw[e]);
                }
            } else if (has_weight && weight != nullptr) {
                const uint32_t c0 = lane << 2;
#pragma unroll
                for (int e = 0; e < 4; ++e) wv[e] = load_bf16_or_f32(weight, w_base + c0 + e, weight_is_f32);
            }
            pie::bf16 o4[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float gval = pie::bf16_to_f32(pg[e]);
                const float sig = 1.0f / (1.0f + expf(-gval));
                const float g_act = sigmoid_gate ? sig : (gval * sig);
                o4[e] = pie::f32_to_bf16(xv[e] * inv_rms * wv[e] * g_act);
            }
            yv4[lane] = *reinterpret_cast<const uint2*>(o4);
        }
        return;
    }

    for (uint32_t i = lane; i < vecs4; i += 32u) {
        if (x_is_f32) {
            const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[i];
            sum_sq = fmaf(xf.x, xf.x, sum_sq);
            sum_sq = fmaf(xf.y, xf.y, sum_sq);
            sum_sq = fmaf(xf.z, xf.z, sum_sq);
            sum_sq = fmaf(xf.w, xf.w, sum_sq);
        } else {
            const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float f = pie::bf16_to_f32(px[e]);
                sum_sq = fmaf(f, f, sum_sq);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    for (uint32_t i = lane; i < vecs4; i += 32u) {
        float xv[4];
        if (x_is_f32) {
            const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[i];
            xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
        } else {
            const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
            for (int e = 0; e < 4; ++e) xv[e] = pie::bf16_to_f32(px[e]);
        }
        const uint2 vg = gv4[i];
        const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
        const uint32_t c0 = i << 2;
        pie::bf16 o4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float gval = pie::bf16_to_f32(pg[e]);
            const float sig = 1.0f / (1.0f + expf(-gval));
            const float g_act = sigmoid_gate ? sig : (gval * sig);
            float w = 1.0f;
            if (has_weight && weight != nullptr) {
                w = load_bf16_or_f32(weight, w_base + c0 + e, weight_is_f32);
            }
            o4[e] = pie::f32_to_bf16(xv[e] * inv_rms * w * g_act);
        }
        yv4[i] = *reinterpret_cast<const uint2*>(o4);
    }
}

extern "C" __global__ void pie_rmsnorm_gated_warp_bf16(const void* __restrict__ x,
                                            const pie::bf16* __restrict__ gate,
                                            const void* __restrict__ weight,
                                            pie::bf16* __restrict__ y, pie::FireWindow win,
                                            uint32_t live_rows_fallback, uint32_t width,
                                            uint32_t head_dim, float eps, uint32_t sigmoid_gate,
                                            uint32_t x_is_f32, uint32_t has_weight,
                                            uint32_t weight_is_f32, uint32_t weight_width)
{
    pie::windowed<&pie_rmsnorm_gated_warp_bf16_rows>(win,
                                                     pie::by_rows(static_cast<const unsigned char*>(x), width * (x_is_f32 ? 4u : 2u)),
                                                     pie::by_rows(gate, width), weight,
                                                     pie::by_rows(y, width), live_rows_fallback,
                                                     width, head_dim, eps, sigmoid_gate, x_is_f32,
                                                     has_weight, weight_is_f32, weight_width);
}

// ---------------------------------------------------------------------------
// 8. fused.rmsnorm_gated (bf16/f32 x, bf16 gate, optional f32/bf16 weight)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pie_rmsnorm_gated_bf16_rows(
    pie::Live live, const void* __restrict__ x, const pie::bf16* __restrict__ gate,
    const void* __restrict__ weight, pie::bf16* __restrict__ y, uint32_t live_rows_fallback,
    uint32_t width, uint32_t head_dim, float eps, uint32_t sigmoid_gate, uint32_t x_is_f32,
    uint32_t has_weight, uint32_t weight_is_f32, uint32_t weight_width)
{
    pie::pdl_wait();
    pie::pdl_launch();
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t heads = width / head_dim;
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    if (row >= live_rows || head >= heads) return;

    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(head) * head_dim;
    const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);

    // Fast single-warp vectorized path for common head_dim (e.g. 64/128/256):
    // 1 warp (32 threads) per head, vec4 loads/stores, zero __syncthreads(),
    // register-caching x when head_dim <= 128 (vecs4 <= 32).
    const pie::bf16* gr = gate + base;
    pie::bf16* yr = y + base;
    if (blockDim.x == 32u
        && (head_dim & 3u) == 0u
        && ((reinterpret_cast<uintptr_t>(gr) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(yr) & 7u) == 0u)
        && (x_is_f32
            ? ((reinterpret_cast<uintptr_t>(static_cast<const float*>(x) + base) & 15u) == 0u)
            : ((reinterpret_cast<uintptr_t>(static_cast<const pie::bf16*>(x) + base) & 7u) == 0u))) {
        const uint32_t vecs4 = head_dim >> 2;
        const uint2* gv4 = reinterpret_cast<const uint2*>(gr);
        uint2* yv4 = reinterpret_cast<uint2*>(yr);
        float sum_sq = 0.0f;
        if (vecs4 <= 32u) {
            float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (threadIdx.x < vecs4) {
                if (x_is_f32) {
                    const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[threadIdx.x];
                    xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
                } else {
                    const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[threadIdx.x];
                    const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
                    for (int e = 0; e < 4; ++e) xv[e] = pie::bf16_to_f32(px[e]);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) sum_sq = fmaf(xv[e], xv[e], sum_sq);
            }
            for (int off = 16; off > 0; off >>= 1) {
                sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
            }
            const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
            if (threadIdx.x < vecs4) {
                const uint2 vg = gv4[threadIdx.x];
                const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
                const uint32_t c0 = threadIdx.x << 2;
                pie::bf16 o4[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float gval = pie::bf16_to_f32(pg[e]);
                    const float sig = 1.0f / (1.0f + expf(-gval));
                    const float g_act = sigmoid_gate ? sig : (gval * sig);
                    float w = 1.0f;
                    if (has_weight && weight != nullptr) {
                        w = load_bf16_or_f32(weight, w_base + c0 + e, weight_is_f32);
                    }
                    o4[e] = pie::f32_to_bf16(xv[e] * inv_rms * w * g_act);
                }
                yv4[threadIdx.x] = *reinterpret_cast<const uint2*>(o4);
            }
            return;
        }
        for (uint32_t i = threadIdx.x; i < vecs4; i += 32u) {
            if (x_is_f32) {
                const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[i];
                sum_sq = fmaf(xf.x, xf.x, sum_sq);
                sum_sq = fmaf(xf.y, xf.y, sum_sq);
                sum_sq = fmaf(xf.z, xf.z, sum_sq);
                sum_sq = fmaf(xf.w, xf.w, sum_sq);
            } else {
                const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[i];
                const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float f = pie::bf16_to_f32(px[e]);
                    sum_sq = fmaf(f, f, sum_sq);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
        for (uint32_t i = threadIdx.x; i < vecs4; i += 32u) {
            float xv[4];
            if (x_is_f32) {
                const float4 xf = reinterpret_cast<const float4*>(static_cast<const float*>(x) + base)[i];
                xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
            } else {
                const uint2 xb = reinterpret_cast<const uint2*>(static_cast<const pie::bf16*>(x) + base)[i];
                const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&xb);
#pragma unroll
                for (int e = 0; e < 4; ++e) xv[e] = pie::bf16_to_f32(px[e]);
            }
            const uint2 vg = gv4[i];
            const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
            const uint32_t c0 = i << 2;
            pie::bf16 o4[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float gval = pie::bf16_to_f32(pg[e]);
                const float sig = 1.0f / (1.0f + expf(-gval));
                const float g_act = sigmoid_gate ? sig : (gval * sig);
                float w = 1.0f;
                if (has_weight && weight != nullptr) {
                    w = load_bf16_or_f32(weight, w_base + c0 + e, weight_is_f32);
                }
                o4[e] = pie::f32_to_bf16(xv[e] * inv_rms * w * g_act);
            }
            yv4[i] = *reinterpret_cast<const uint2*>(o4);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float xv = load_bf16_or_f32(x, base + c, x_is_f32);
        sum_sq = fmaf(xv, xv, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_f32(sum_sq) / static_cast<float>(head_dim) + eps);

    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float xv = load_bf16_or_f32(x, base + c, x_is_f32);
        const float gv = pie::bf16_to_f32(gate[base + c]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        const float g_act = sigmoid_gate ? sig : (gv * sig);
        float w = 1.0f;
        if (has_weight && weight != nullptr) {
            w = load_bf16_or_f32(weight, w_base + c, weight_is_f32);
        }
        y[base + c] = pie::f32_to_bf16(xv * inv_rms * w * g_act);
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

// ---------------------------------------------------------------------------
// 9. fused.gate_sigmoid_mul (elementwise & per-head, bf16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pie_gate_sigmoid_mul_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ x, const pie::bf16* __restrict__ gate,
    pie::bf16* __restrict__ y, uint32_t live_rows_fallback, uint32_t width, uint32_t gate_width,
    uint32_t per_head, float scale)
{
    pie::pdl_wait();
    pie::pdl_launch();
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t x_base = static_cast<size_t>(row) * width;
    const size_t g_base = static_cast<size_t>(row) * gate_width;
    const pie::bf16* xr = x + x_base;
    const pie::bf16* gr = gate + g_base;
    pie::bf16* yr = y + x_base;
    if (!per_head
        && ((width & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u)) {
        const uint32_t vecs = width >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* gv = reinterpret_cast<const uint4*>(gr);
        uint4* yv = reinterpret_cast<uint4*>(yr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vx = xv[i];
            const uint4 vg = gv[i];
            const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
            const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gval = pie::bf16_to_f32(pg[e]);
                const float sig = 1.0f / (1.0f + expf(-gval));
                o8[e] = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) * (sig * scale));
            }
            yv[i] = *reinterpret_cast<const uint4*>(o8);
        }
        return;
    }
    const uint32_t head_dim = (per_head && gate_width > 0u) ? (width / gate_width) : 1u;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const uint32_t gc = per_head ? (c / head_dim) : c;
        const float gv = pie::bf16_to_f32(gr[gc]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        const float xv = pie::bf16_to_f32(xr[c]);
        yr[c] = pie::f32_to_bf16(xv * (sig * scale));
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

// ---------------------------------------------------------------------------
// 10. fused.standardize (`(x - bias) * scale`, bf16)
// ---------------------------------------------------------------------------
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
        const float v = (pie::bf16_to_f32(x[base + c]) - load_bf16_or_f32(bias, c, param_is_f32))
            * load_bf16_or_f32(scale, c, param_is_f32);
        y[base + c] = pie::f32_to_bf16(v);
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

// ---------------------------------------------------------------------------
// 11. fused.snake (`v + sin(v * exp(alpha))^2 / (exp(beta) + 1e-9)`, bf16)
// ---------------------------------------------------------------------------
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
        const float v = pie::bf16_to_f32(x[base + c]);
        const float s = sinf(v * expf(alpha[c]));
        y[base + c] = pie::f32_to_bf16(v + (s * s) / (expf(beta[c]) + 1e-9f));
    }
}

extern "C" __global__ void pie_snake_bf16(const pie::bf16* __restrict__ x, const float* __restrict__ alpha,
                               const float* __restrict__ beta, pie::bf16* __restrict__ y,
                               pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_snake_bf16_rows>(win, pie::by_rows(x, width), alpha, beta,
                                        pie::by_rows(y, width), live_rows_fallback, width);
}

// ---------------------------------------------------------------------------
// 12. fused.moe_sigmoid_gate_add (`routed + shared * sigmoid(gate)`, bf16)
// ---------------------------------------------------------------------------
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
        const float gv = pie::bf16_to_f32(gate[g_base + gc]);
        const float s = 1.0f / (1.0f + expf(-gv));
        const float v = pie::bf16_to_f32(routed[base + c]) + pie::bf16_to_f32(shared[base + c]) * s;
        y[base + c] = pie::f32_to_bf16(v);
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

// ---------------------------------------------------------------------------
// 13. fused.merge_lse (base-2 LSE merge with finite guards, bf16)
// ---------------------------------------------------------------------------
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
    const size_t n_row = static_cast<size_t>(row);
    const size_t l_idx = n_row * num_heads + h;
    const size_t o_off = l_idx * head_dim;
    const float l1 = lse1[l_idx];
    const float l2 = lse2[l_idx];

    if (!isfinite(l2)) {
        if (o1 != o_out) {
            for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
                o_out[o_off + d] = o1[o_off + d];
            }
        }
        if (lse_out != nullptr && threadIdx.x == 0u) lse_out[l_idx] = l1;
        return;
    }
    if (!isfinite(l1)) {
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_out[o_off + d] = o2[o_off + d];
        }
        if (lse_out != nullptr && threadIdx.x == 0u) lse_out[l_idx] = l2;
        return;
    }

    const float mx = fmaxf(l1, l2);
    const float w1 = exp2f(l1 - mx);
    const float w2 = exp2f(l2 - mx);
    const float inv_tot = 1.0f / (w1 + w2);
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v1 = pie::bf16_to_f32(o1[o_off + d]);
        const float v2 = pie::bf16_to_f32(o2[o_off + d]);
        o_out[o_off + d] = pie::f32_to_bf16((v1 * w1 + v2 * w2) * inv_tot);
    }
    if (lse_out != nullptr && threadIdx.x == 0u) {
        lse_out[l_idx] = mx + log2f(w1 + w2);
    }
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

// ---------------------------------------------------------------------------
// 14. fused.glu (swiglu=0, swiglu_alpha=1, geglu_tanh=2, situ=3; packed or split)
// ---------------------------------------------------------------------------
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
    const bool vec_ok = ((inter & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(gr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(ur) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t vecs = inter >> 3;
        const uint4* gv = reinterpret_cast<const uint4*>(gr);
        const uint4* uv = reinterpret_cast<const uint4*>(ur);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 vg = gv[i];
            const uint4 vu = uv[i];
            const pie::bf16* pg = reinterpret_cast<const pie::bf16*>(&vg);
            const pie::bf16* pu = reinterpret_cast<const pie::bf16*>(&vu);
            pie::bf16 o8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float g = pie::bf16_to_f32(pg[e]);
                float u = pie::bf16_to_f32(pu[e]);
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
                    if (up_cap > 0.0f) {
                        u = up_cap * tanhf(u / up_cap);
                    }
                    act = (param * tanhf(g / param) / (1.0f + expf(-g))) * u;
                }
                o8[e] = pie::f32_to_bf16(act * row_w);
            }
            ov[i] = *reinterpret_cast<const uint4*>(o8);
        }
    } else {
        for (uint32_t c = threadIdx.x; c < inter; c += blockDim.x) {
            float g = pie::bf16_to_f32(gr[c]);
            float u = pie::bf16_to_f32(ur[c]);
            if (has_limit) {
                g = fminf(g, limit);
                u = fminf(fmaxf(u, -limit), limit);
            }
            float act = 0.0f;
            if (act_kind == 0u) {
                // swiglu: g * sigmoid(g) * u
                act = (g / (1.0f + expf(-g))) * u;
            } else if (act_kind == 1u) {
                // swiglu_alpha: g * sigmoid(alpha * g) * (u + 1.0)
                act = (g / (1.0f + expf(-param * g))) * (u + 1.0f);
            } else if (act_kind == 2u) {
                // geglu_tanh: gelu_tanh(g) * u
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + tanhf(inner)) * u;
            } else {
                // situ: beta * tanh(g / beta) * sigmoid(g) * cap * tanh(u / cap)
                if (up_cap > 0.0f) {
                    u = up_cap * tanhf(u / up_cap);
                }
                act = (param * tanhf(g / param) / (1.0f + expf(-g))) * u;
            }
            orow[c] = pie::f32_to_bf16(act * row_w);
        }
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
                                      pie::by_rows(weights, fan > 0u ? fan : 1u),
                                      pie::by_rows(y, inter * (fan > 0u ? fan : 1u)),
                                      live_rows_fallback, fan, inter, act_kind, is_packed,
                                      has_limit, param, up_cap, limit);
}
