/*
 * Pie CUDA Macro Linear Kernels: LoRA Add & MoE Combine (`kernels/cuda/linear/moe_k3.cu`).
 */

#include "pie_layout.cuh"
#include "device.cuh"

// linear.lora: adds low-rank adapter residual `y += scale * lora_out`
extern "C" __global__ void pie_lora_add_bf16(
    const pie::bf16* __restrict__ base_y,
    const pie::bf16* __restrict__ lora_y,
    pie::bf16* __restrict__ out,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t width,
    float scale
) {
    const uint32_t live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    const uint32_t row_offset = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row + row_offset) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = pie::bf16_to_f32(base_y[base + c]) + scale * pie::bf16_to_f32(lora_y[base + c]);
        out[base + c] = pie::f32_to_bf16(v);
    }
}

// linear.moe_mega weighted expert combine across `top_k` routed rows
extern "C" __global__ void pie_moe_combine_bf16(
    const pie::bf16* __restrict__ routed,
    const float* __restrict__ weights,
    pie::bf16* __restrict__ out,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t width,
    uint32_t top_k
) {
    const uint32_t live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    const uint32_t row_offset = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t r = static_cast<size_t>(row + row_offset);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const float w = weights[r * top_k + k];
            acc = fmaf(w, pie::bf16_to_f32(routed[(r * top_k + k) * width + c]), acc);
        }
        out[r * width + c] = pie::f32_to_bf16(acc);
    }
}

// fused.matmul_moe_route: fused router GEMM + scoring (0=softmax, 1=sigmoid,
// 2=sqrt_softplus) + top-k selection (with optional bias/scale) + renormalize*scaling.
// With round_logits each sum rounds to bf16 before it is scored, as the bf16
// logits plane the unfused product writes and its pick reads.
extern "C" __global__ void pie_matmul_moe_route_bf16(
    const pie::bf16* __restrict__ act,
    const void* __restrict__ w,
    const void* __restrict__ bias,
    const void* __restrict__ scale_ptr,
    int32_t* __restrict__ routes,
    float* __restrict__ weights,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t hidden,
    uint32_t experts,
    uint32_t top_k,
    uint32_t score_kind,
    uint32_t renormalize,
    float scaling,
    uint32_t w_is_f32,
    uint32_t bias_is_f32,
    uint32_t scale_is_f32,
    uint32_t round_logits
) {
    const uint32_t live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    const uint32_t row_offset = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    if (experts > 1024u) return;

    __shared__ float logits[1024];
    __shared__ float unbiased[1024];
    __shared__ float ranked[1024];

    const size_t r = static_cast<size_t>(row + row_offset);
    const pie::bf16* x_row = act + r * hidden;

    // 1. Compute all expert logits in parallel across threads.
    for (uint32_t e = threadIdx.x; e < experts; e += blockDim.x) {
        float acc = 0.0f;
        const size_t w_base = static_cast<size_t>(e) * hidden;
        if (w_is_f32) {
            const float* wf = static_cast<const float*>(w) + w_base;
            for (uint32_t d = 0u; d < hidden; ++d) {
                acc = fmaf(pie::bf16_to_f32(x_row[d]), wf[d], acc);
            }
        } else {
            const pie::bf16* wb = static_cast<const pie::bf16*>(w) + w_base;
            for (uint32_t d = 0u; d < hidden; ++d) {
                acc = fmaf(pie::bf16_to_f32(x_row[d]), pie::bf16_to_f32(wb[d]), acc);
            }
        }
        logits[e] = round_logits ? pie::bf16_to_f32(pie::f32_to_bf16(acc)) : acc;
    }
    __syncthreads();

    // 2. Score & select top-k on thread 0 (experts <= 1024, top_k <= 16).
    if (threadIdx.x == 0u) {
        if (score_kind == 0u) {
            // Softmax router (with optional per-expert `gain`/`scale`).
            float mx = -1.0e38f;
            for (uint32_t e = 0u; e < experts; ++e) {
                float v = logits[e];
                if (scale_ptr != nullptr) {
                    const float g = scale_is_f32
                        ? static_cast<const float*>(scale_ptr)[e]
                        : pie::bf16_to_f32(static_cast<const pie::bf16*>(scale_ptr)[e]);
                    v *= g;
                }
                logits[e] = v;
                mx = fmaxf(mx, v);
            }
            float sum = 0.0f;
            for (uint32_t e = 0u; e < experts; ++e) {
                const float ex = expf(logits[e] - mx);
                unbiased[e] = ex;
                ranked[e] = ex;
                sum += ex;
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (uint32_t e = 0u; e < experts; ++e) {
                unbiased[e] *= inv;
                ranked[e] *= inv;
            }
        } else {
            // Sigmoid (1) or SqrtSoftplus (2), ranked by `score + bias`, weighted by `score`.
            for (uint32_t e = 0u; e < experts; ++e) {
                const float x = logits[e];
                float sc = 0.0f;
                if (score_kind == 1u) {
                    sc = 1.0f / (1.0f + expf(-x));
                } else {
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    sc = sqrtf(fmaxf(sp, 0.0f));
                }
                unbiased[e] = sc;
                float b = 0.0f;
                if (bias != nullptr) {
                    b = bias_is_f32
                        ? static_cast<const float*>(bias)[e]
                        : pie::bf16_to_f32(static_cast<const pie::bf16*>(bias)[e]);
                }
                ranked[e] = sc + b;
            }
        }

        int32_t* r_out = routes + r * top_k;
        float* w_out = weights + r * top_k;
        float picked_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t best_e = 0u;
            float best_v = -3.4e38f;
            for (uint32_t e = 0u; e < experts; ++e) {
                if (ranked[e] > best_v) {
                    best_v = ranked[e];
                    best_e = e;
                }
            }
            r_out[k] = static_cast<int32_t>(best_e);
            const float wv = unbiased[best_e];
            w_out[k] = wv;
            picked_sum += wv;
            ranked[best_e] = -3.4e38f;
        }
        if (score_kind == 0u) {
            // Softmax top-k weights renormalize to sum to 1.
            const float inv = (picked_sum > 0.0f) ? (1.0f / picked_sum) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                w_out[k] *= inv;
            }
        } else {
            const float factor = (renormalize != 0u && picked_sum > 0.0f)
                ? (scaling / picked_sum)
                : scaling;
            for (uint32_t k = 0u; k < top_k; ++k) {
                w_out[k] *= factor;
            }
        }
    }
}
