/*
 * Inkling 2's elementwise composites (`kernels/cuda/elemwise/inkling.cu`):
 * `fused.l2_clip` and `fused.message_mix`. Runtime-JIT'd like
 * `elemwise_k2.cu`; each kernel reads the fire's moving row window.
 */

#include "pie_layout.cuh"
#include "device.cuh"

__device__ __forceinline__ void inkling_row_window(
    const pie::PieWindow* win, uint32_t live_rows_fallback, uint32_t& live_rows,
    uint32_t& row_offset) {
    live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    row_offset = (win != nullptr) ? win->row_offset : 0u;
}

// Each head's vector of `head_dim` (times its bf16 per-channel `scale` where
// `scaled`) scaled down to L2 norm `threshold` where longer: `x · min(1, t /
// (‖x‖ + 1e-6))`, in f32. One warp a head of a row: grid [rows, heads].
extern "C" __global__ void pie_l2_clip_bf16(
    const pie::bf16* __restrict__ x,
    const pie::bf16* __restrict__ scale,
    pie::bf16* __restrict__ y,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t width,
    uint32_t head_dim,
    float threshold,
    uint32_t scaled) {
    uint32_t live_rows, row_offset;
    inkling_row_window(win, live_rows_fallback, live_rows, row_offset);
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row + row_offset) * width + size_t(head) * head_dim;
    const size_t sbase = size_t(head) * head_dim;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < head_dim; c += 32u) {
        float v = pie::bf16_to_f32(x[base + c]);
        if (scaled) v *= pie::bf16_to_f32(scale[sbase + c]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float f = fminf(threshold * (1.0f / (sqrtf(ss) + 1e-6f)), 1.0f);
    for (uint32_t c = threadIdx.x; c < head_dim; c += 32u) {
        float v = pie::bf16_to_f32(x[base + c]);
        if (scaled) v *= pie::bf16_to_f32(scale[sbase + c]);
        y[base + c] = pie::f32_to_bf16(v * f);
    }
}

// The loop message gate `(1 - tanh(forget)) · h + tanh(gain) · m` in f32,
// bf16 in and out. One block a row.
extern "C" __global__ void pie_message_mix(
    const pie::bf16* __restrict__ h,
    const pie::bf16* __restrict__ m,
    const pie::bf16* __restrict__ forget,
    const pie::bf16* __restrict__ gain,
    pie::bf16* __restrict__ y,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t width) {
    uint32_t live_rows, row_offset;
    inkling_row_window(win, live_rows_fallback, live_rows, row_offset);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row + row_offset) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const size_t i = base + c;
        const float keep = tanhf(pie::bf16_to_f32(forget[i])) * -1.0f + 1.0f;
        y[i] = pie::f32_to_bf16(keep * pie::bf16_to_f32(h[i]) +
                                tanhf(pie::bf16_to_f32(gain[i])) * pie::bf16_to_f32(m[i]));
    }
}
