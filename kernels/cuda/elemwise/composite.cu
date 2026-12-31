/*
 * Elementwise composites (`kernels/cuda/elemwise/composite.cu`):
 * `fused.l2_clip` and `fused.message_mix`. Runtime-JIT'd like
 * `elemwise_k2.cu`; each kernel takes the fire's window.
 */

#include "pie_layout.cuh"
#include "device.cuh"
#include "window.cuh"

// Each head's vector of `head_dim` (times its bf16 per-channel `scale` where
// `scaled`) scaled down to L2 norm `threshold` where longer: `x · min(1, t /
// (‖x‖ + 1e-6))`, in f32. One warp a head of a row: grid [rows, heads].
__device__ __forceinline__ void pie_l2_clip_bf16_rows(pie::Live live,
                                                      const pie::bf16* __restrict__ x,
                                                      const pie::bf16* __restrict__ scale,
                                                      pie::bf16* __restrict__ y,
                                                      uint32_t live_rows_fallback, uint32_t width,
                                                      uint32_t head_dim, float threshold,
                                                      uint32_t scaled)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width + size_t(head) * head_dim;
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

extern "C" __global__ void pie_l2_clip_bf16(const pie::bf16* __restrict__ x,
                                 const pie::bf16* __restrict__ scale, pie::bf16* __restrict__ y,
                                 pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width,
                                 uint32_t head_dim, float threshold, uint32_t scaled)
{
    pie::windowed<&pie_l2_clip_bf16_rows>(win, pie::by_rows(x, width), scale,
                                          pie::by_rows(y, width), live_rows_fallback, width,
                                          head_dim, threshold, scaled);
}

// The loop message gate `(1 - tanh(forget)) · h + tanh(gain) · m` in f32,
// bf16 in and out. One block a row.
__device__ __forceinline__ void pie_message_mix_rows(pie::Live live,
                                                     const pie::bf16* __restrict__ h,
                                                     const pie::bf16* __restrict__ m,
                                                     const pie::bf16* __restrict__ forget,
                                                     const pie::bf16* __restrict__ gain,
                                                     pie::bf16* __restrict__ y,
                                                     uint32_t live_rows_fallback, uint32_t width)
{
    const uint32_t live_rows = live.rows_or(live_rows_fallback);
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const size_t i = base + c;
        const float keep = tanhf(pie::bf16_to_f32(forget[i])) * -1.0f + 1.0f;
        y[i] = pie::f32_to_bf16(keep * pie::bf16_to_f32(h[i]) +
                                tanhf(pie::bf16_to_f32(gain[i])) * pie::bf16_to_f32(m[i]));
    }
}

extern "C" __global__ void pie_message_mix(const pie::bf16* __restrict__ h, const pie::bf16* __restrict__ m,
                                const pie::bf16* __restrict__ forget,
                                const pie::bf16* __restrict__ gain, pie::bf16* __restrict__ y,
                                pie::FireWindow win, uint32_t live_rows_fallback, uint32_t width)
{
    pie::windowed<&pie_message_mix_rows>(win, pie::by_rows(h, width), pie::by_rows(m, width),
                                         pie::by_rows(forget, width), pie::by_rows(gain, width),
                                         pie::by_rows(y, width), live_rows_fallback, width);
}
