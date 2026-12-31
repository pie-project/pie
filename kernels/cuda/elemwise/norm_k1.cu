/*
 * Pie CUDA Vectorized RMSNorm (`kernels/cuda/elemwise/norm.cu`).
 *
 * Migrated from `crates/kernels-cuda` to standalone v6 Tier-1 CUDA source
 * runtime-JIT'd by `backend-cuda::jit::compile_nvrtc` against `pie_layout.cuh`
 * and `device.cuh`. Supports:
 * - Standard scale (`plus_one = 0`, `has_weight = 1`)
 * - Gemma-style `(1 + w)` scale (`plus_one = 1`, `has_weight = 1`)
 * - Weightless RMSNorm (`has_weight = 0`)
 * - Both BF16 and F32 weight planes (`weight_is_f32`)
 * - Row-wide (`head_dim == width`) and per-head / grouped (`head_dim < width`)
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

__device__ __forceinline__ float load_weight_f32(
    const void* weight, size_t idx, uint32_t weight_is_f32, uint32_t plus_one
) {
    float w = weight_is_f32
        ? static_cast<const float*>(weight)[idx]
        : pie::bf16_to_f32(static_cast<const pie::bf16*>(weight)[idx]);
    return plus_one ? (w + 1.0f) : w;
}

// Fast specialized single-pass BF16 RMSNorm (aligned BF16 x + BF16 weight,
// head_dim <= 2048, head_dim % 8 == 0): 1 uint4 per thread, single bf16->f32
// conversion cached in float[8], 1 __syncthreads() across warps, zero fallback
// branches.
__device__ __forceinline__ void pie_rmsnorm_fast_bf16_rows(pie::Live live,
                                                           const pie::bf16* __restrict__ x,
                                                           const pie::bf16* __restrict__ weight,
                                                           pie::bf16* __restrict__ y,
                                                           uint32_t live_rows_fallback,
                                                           uint32_t width, uint32_t head_dim,
                                                           uint32_t weight_width, float eps,
                                                           float plus_one_f)
{
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const uint32_t head = blockIdx.y;

    const size_t base = static_cast<size_t>(row) * width + static_cast<size_t>(head) * head_dim;
    const uint32_t vecs = head_dim >> 3;
    float xv[8];
    float sum_sq = 0.0f;
    if (threadIdx.x < vecs) {
        const uint4 vx = reinterpret_cast<const uint4*>(x + base)[threadIdx.x];
        const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float f = pie::bf16_to_f32(px[e]);
            xv[e] = f;
            sum_sq = fmaf(f, f, sum_sq);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    float inv_rms;
    if (blockDim.x <= 32u) {
        inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    } else {
        __shared__ float warp_sums[8];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        if (lane == 0u) warp_sums[warp] = sum_sq;
        __syncthreads();
        const uint32_t num_warps = blockDim.x >> 5;
        float total = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < num_warps) total += warp_sums[w];
        }
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    if (threadIdx.x < vecs) {
        const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);
        const uint4 vw = reinterpret_cast<const uint4*>(weight + w_base)[threadIdx.x];
        const pie::bf16* pw = reinterpret_cast<const pie::bf16*>(&vw);
        pie::bf16 out_arr[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float w = pie::bf16_to_f32(pw[e]) + plus_one_f;
            out_arr[e] = pie::f32_to_bf16(xv[e] * inv_rms * w);
        }
        reinterpret_cast<uint4*>(y + base)[threadIdx.x] = *reinterpret_cast<const uint4*>(out_arr);
    }
}

extern "C" __global__ void __launch_bounds__(256) pie_rmsnorm_fast_bf16(const pie::bf16* __restrict__ x,
                                      const pie::bf16* __restrict__ weight,
                                      pie::bf16* __restrict__ y, pie::FireWindow win,
                                      uint32_t live_rows_fallback, uint32_t width,
                                      uint32_t head_dim, uint32_t weight_width, float eps,
                                      float plus_one_f)
{
    pie::windowed<&pie_rmsnorm_fast_bf16_rows>(win, pie::by_rows(x, width), weight,
                                               pie::by_rows(y, width), live_rows_fallback, width,
                                               head_dim, weight_width, eps, plus_one_f);
}

// F32 rows (a VAE's norms, held in f32 as its reference holds them): one
// block a row's head, f32 or bf16 weight, scalar loads.
__device__ __forceinline__ void pie_rmsnorm_f32_rows(pie::Live live, const float* __restrict__ x,
                                                     const void* __restrict__ weight,
                                                     float* __restrict__ y,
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
    const float* xr = x + base;
    float* yr = y + base;

    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        sum_sq = fmaf(xr[c], xr[c], sum_sq);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    __shared__ float warp_sums[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    if (lane == 0u) warp_sums[warp] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0u; w < num_warps; ++w) total += warp_sums[w];
    const float inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);

    const size_t w_base = (weight_width == head_dim) ? 0u : (static_cast<size_t>(head) * head_dim);
    for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float w = (has_weight && weight != nullptr)
            ? load_weight_f32(weight, w_base + c, weight_is_f32, plus_one)
            : 1.0f;
        yr[c] = xr[c] * inv_rms * w;
    }
}

extern "C" __global__ void __launch_bounds__(256) pie_rmsnorm_f32(const float* __restrict__ x, const void* __restrict__ weight,
                                float* __restrict__ y, pie::FireWindow win,
                                uint32_t live_rows_fallback, uint32_t width, uint32_t head_dim,
                                uint32_t weight_width, float eps, uint32_t plus_one,
                                uint32_t has_weight, uint32_t weight_is_f32)
{
    pie::windowed<&pie_rmsnorm_f32_rows>(win, pie::by_rows(x, width), weight,
                                         pie::by_rows(y, width), live_rows_fallback, width,
                                         head_dim, weight_width, eps, plus_one, has_weight,
                                         weight_is_f32);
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
    const pie::bf16* xr = x + base;
    pie::bf16* yr = y + base;

    const bool vec_aligned = ((head_dim & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u);
    const uint32_t vecs = head_dim >> 3;
    const bool single_vec_per_thread = vec_aligned && (vecs <= blockDim.x);
    uint4 cached_vx = make_uint4(0u, 0u, 0u, 0u);

    float sum_sq = 0.0f;
    if (single_vec_per_thread) {
        if (threadIdx.x < vecs) {
            cached_vx = reinterpret_cast<const uint4*>(xr)[threadIdx.x];
            const pie::bf16* p = reinterpret_cast<const pie::bf16*>(&cached_vx);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = pie::bf16_to_f32(p[e]);
                sum_sq = fmaf(f, f, sum_sq);
            }
        }
    } else if (vec_aligned) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            const uint4 v = xv[i];
            const pie::bf16* p = reinterpret_cast<const pie::bf16*>(&v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = pie::bf16_to_f32(p[e]);
                sum_sq = fmaf(f, f, sum_sq);
            }
        }
    } else {
        for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
            const float f = pie::bf16_to_f32(xr[c]);
            sum_sq = fmaf(f, f, sum_sq);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }

    float inv_rms;
    if (blockDim.x <= 32u) {
        inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    } else {
        __shared__ float warp_sums[32];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        if (lane == 0u) warp_sums[warp] = sum_sq;
        __syncthreads();

        const uint32_t num_warps = (blockDim.x + 31u) >> 5;
        float total = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < num_warps) total += warp_sums[w];
        }
        for (uint32_t w = 8u; w < num_warps; ++w) {
            total += warp_sums[w];
        }
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }

    const bool tiled_weight = (weight_width == head_dim);
    const size_t w_base = tiled_weight ? 0u : (static_cast<size_t>(head) * head_dim);

    if (!weight_is_f32
        && vec_aligned
        && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u)
        && (!has_weight || weight == nullptr
            || ((reinterpret_cast<uintptr_t>(static_cast<const pie::bf16*>(weight) + w_base) & 15u) == 0u))) {
        const uint4* wv = (has_weight && weight != nullptr)
            ? reinterpret_cast<const uint4*>(static_cast<const pie::bf16*>(weight) + w_base)
            : nullptr;
        uint4* yv = reinterpret_cast<uint4*>(yr);
        if (single_vec_per_thread) {
            if (threadIdx.x < vecs) {
                const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&cached_vx);
                uint4 vw_val;
                const pie::bf16* pw = nullptr;
                if (wv != nullptr) {
                    vw_val = wv[threadIdx.x];
                    pw = reinterpret_cast<const pie::bf16*>(&vw_val);
                }
                pie::bf16 out_arr[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float w = 1.0f;
                    if (pw != nullptr) {
                        w = pie::bf16_to_f32(pw[e]) + (plus_one ? 1.0f : 0.0f);
                    }
                    out_arr[e] = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) * inv_rms * w);
                }
                yv[threadIdx.x] = *reinterpret_cast<const uint4*>(out_arr);
            }
        } else {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            for (uint32_t i = threadIdx.x; i < vecs; i += blockDim.x) {
                const uint4 vx = xv[i];
                const pie::bf16* px = reinterpret_cast<const pie::bf16*>(&vx);
                uint4 vw_val;
                const pie::bf16* pw = nullptr;
                if (wv != nullptr) {
                    vw_val = wv[i];
                    pw = reinterpret_cast<const pie::bf16*>(&vw_val);
                }
                pie::bf16 out_arr[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float w = 1.0f;
                    if (pw != nullptr) {
                        w = pie::bf16_to_f32(pw[e]) + (plus_one ? 1.0f : 0.0f);
                    }
                    out_arr[e] = pie::f32_to_bf16(pie::bf16_to_f32(px[e]) * inv_rms * w);
                }
                yv[i] = *reinterpret_cast<const uint4*>(out_arr);
            }
        }
    } else {
        for (uint32_t c = threadIdx.x; c < head_dim; c += blockDim.x) {
            float w = 1.0f;
            if (has_weight && weight != nullptr) {
                w = load_weight_f32(weight, w_base + c, weight_is_f32, plus_one);
            }
            yr[c] = pie::f32_to_bf16(pie::bf16_to_f32(xr[c]) * inv_rms * w);
        }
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
