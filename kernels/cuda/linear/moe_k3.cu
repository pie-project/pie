/*
 * Pie CUDA Macro Linear Kernels: LoRA Add & MoE Combine (`kernels/cuda/linear/moe_k3.cu`).
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

// linear.lora: adds low-rank adapter residual `y += scale * lora_out`
__device__ __forceinline__ void pie_lora_add_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ base_y, const pie::bf16* __restrict__ lora_y,
    pie::bf16* __restrict__ out, uint32_t live_rows_fallback, uint32_t width, float scale) {
    const uint32_t row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = pie::bf16_to_f32(base_y[base + c]) + scale * pie::bf16_to_f32(lora_y[base + c]);
        out[base + c] = pie::f32_to_bf16(v);
    }
}

extern "C" __global__ void pie_lora_add_bf16(
        const pie::bf16* __restrict__ base_y, const pie::bf16* __restrict__ lora_y,
        pie::bf16* __restrict__ out, pie::FireWindow win, uint32_t live_rows_fallback,
        uint32_t width, float scale) {
    pie::windowed<&pie_lora_add_bf16_rows>(
        win, pie::by_rows(base_y, width), pie::by_rows(lora_y, width), pie::by_rows(out, width),
        live_rows_fallback, width, scale);
}

// linear.moe_mega weighted expert combine across `top_k` routed rows
__device__ __forceinline__ void pie_moe_combine_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ routed, const float* __restrict__ weights,
    pie::bf16* __restrict__ out, uint32_t live_rows_fallback, uint32_t width, uint32_t top_k) {
    const uint32_t row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;
    const size_t r = static_cast<size_t>(row);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const float w = weights[r * top_k + k];
            acc = fmaf(w, pie::bf16_to_f32(routed[(r * top_k + k) * width + c]), acc);
        }
        out[r * width + c] = pie::f32_to_bf16(acc);
    }
}

extern "C" __global__ void pie_moe_combine_bf16(
        const pie::bf16* __restrict__ routed, const float* __restrict__ weights,
        pie::bf16* __restrict__ out, pie::FireWindow win, uint32_t live_rows_fallback,
        uint32_t width, uint32_t top_k) {
    pie::windowed<&pie_moe_combine_bf16_rows>(
        win, pie::by_rows(routed, 1ull * top_k * width), pie::by_rows(weights, top_k),
        pie::by_rows(out, width), live_rows_fallback, width, top_k);
}
