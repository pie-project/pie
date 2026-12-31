/*
 * Pie ROCm/HIP Macro Linear Kernels: LoRA Add & MoE Combine (`kernels/rocm/linear/moe_k3.hip`).
 */

#include "include/pie_layout.h"
#include "prim/device.hip"
#include "include/window.h"

__device__ __forceinline__ void pie_lora_add_bf16_rows(
    pie::Live live, const pie::bf16* __restrict__ base_y, const pie::bf16* __restrict__ lora_y,
    pie::bf16* __restrict__ out, uint32_t live_rows_fallback, uint32_t width, float scale) {
    const uint32_t row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        out[base + c] = pie::from_f32<pie::bf16>(
            pie::to_f32(base_y[base + c]) + pie::to_f32(lora_y[base + c]) * scale);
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
            acc = fmaf(w, pie::to_f32(routed[(r * top_k + k) * width + c]), acc);
        }
        out[r * width + c] = pie::from_f32<pie::bf16>(acc);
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
