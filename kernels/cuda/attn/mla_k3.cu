/*
 * Pie CUDA Macro Attention Kernels: MLA Latents
 * (`kernels/cuda/attn/mla_k3.cu`).
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

__device__ __forceinline__ float mla_block_sum(float val) {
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

// fused.mla_latents: splits `kv_a` [rows, kv_lora_rank + pe_dim] into
// RMS-normed `kv_c` [rows, kv_lora_rank] and `k_pe` [rows, pe_dim].
__device__ __forceinline__ void pie_mla_latents_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ kv_a, const void* __restrict__ weight,
    pie::bf16* __restrict__ kv_c, pie::bf16* __restrict__ k_pe, uint32_t live_rows_fallback,
    uint32_t total_width, uint32_t kv_lora_rank, float eps, uint32_t weight_is_f32) {
    const uint32_t row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;

    const size_t r = static_cast<size_t>(row);
    const uint32_t pe_dim = total_width - kv_lora_rank;
    const pie::bf16* src = kv_a + r * total_width;
    pie::bf16* dst_c = kv_c + r * kv_lora_rank;
    pie::bf16* dst_pe = k_pe + r * pe_dim;

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < kv_lora_rank; c += blockDim.x) {
        const float v = pie::bf16_to_f32(src[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(mla_block_sum(ss) / static_cast<float>(kv_lora_rank) + eps);
    for (uint32_t c = threadIdx.x; c < kv_lora_rank; c += blockDim.x) {
        const float w = weight_is_f32
            ? static_cast<const float*>(weight)[c]
            : pie::bf16_to_f32(static_cast<const pie::bf16*>(weight)[c]);
        dst_c[c] = pie::f32_to_bf16(pie::bf16_to_f32(src[c]) * inv_rms * w);
    }
    for (uint32_t c = threadIdx.x; c < pe_dim; c += blockDim.x) {
        dst_pe[c] = src[kv_lora_rank + c];
    }
}

extern "C" __global__ void pie_mla_latents_bf16(
        const pie::bf16* __restrict__ kv_a, const void* __restrict__ weight,
        pie::bf16* __restrict__ kv_c, pie::bf16* __restrict__ k_pe, pie::FireWindow win,
        uint32_t live_rows_fallback, uint32_t total_width, uint32_t kv_lora_rank, float eps,
        uint32_t weight_is_f32) {
    pie::windowed<&pie_mla_latents_bf16_rows>(
        win, pie::by_rows(kv_a, total_width), weight, pie::by_rows(kv_c, kv_lora_rank),
        pie::by_rows(k_pe, 1ull * (total_width - kv_lora_rank)), live_rows_fallback, total_width,
        kv_lora_rank, eps, weight_is_f32);
}

