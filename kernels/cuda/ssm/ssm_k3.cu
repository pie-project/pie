/*
 * Pie CUDA SSM / Gated DeltaNet Kernels (`kernels/cuda/ssm/ssm_k3.cu`).
 *
 * Phase K3: `fused.gdn_gates` — computes `g = -exp(a_log) * softplus(a + dt_bias)`
 * and `beta = sigmoid(b)` in F32 into `[tokens, 2 * v_heads]`.
 */

#include "device.cuh"
#include "window.cuh"

__device__ __forceinline__ float load_val(const void* p, size_t idx, pie::u32 is_f32) {
    return is_f32
        ? static_cast<const float*>(p)[idx]
        : pie::bf16_to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

__device__ __forceinline__ void gdn_gates_rows(
    pie::Live live,
    const void* __restrict__ ba,
    const void* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    float* __restrict__ gates,
    pie::u32 live_rows_fallback,
    pie::u32 v_heads,
    pie::u32 ba_is_f32,
    pie::u32 dt_is_f32,
    pie::u32 alog_is_f32
) {
    const pie::u32 row = blockIdx.x;
    if (row >= live.rows_or(live_rows_fallback)) return;

    const size_t r = static_cast<size_t>(row);
    const size_t ba_base = r * (2u * v_heads);
    float* g_out = gates + ba_base;

    for (pie::u32 h = threadIdx.x; h < v_heads; h += blockDim.x) {
        const float b = load_val(ba, ba_base + h, ba_is_f32);
        const float a = load_val(ba, ba_base + v_heads + h, ba_is_f32);
        const float dt = load_val(dt_bias, h, dt_is_f32);
        const float al = load_val(a_log, h, alog_is_f32);
        const float z = a + dt;
        const float sp = (z > 20.0f) ? z : logf(expf(z) + 1.0f);
        g_out[h] = -(expf(al) * sp);
        g_out[v_heads + h] = 1.0f / (1.0f + expf(-b));
    }
}

extern "C" __global__ void pie_gdn_gates(
    const void* __restrict__ ba,
    const void* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    float* __restrict__ gates,
    pie::FireWindow win,
    pie::u32 live_rows_fallback,
    pie::u32 v_heads,
    pie::u32 ba_is_f32,
    pie::u32 dt_is_f32,
    pie::u32 alog_is_f32
) {
    pie::windowed<&gdn_gates_rows>(win, pie::by_rows(static_cast<const char*>(ba), (ba_is_f32 ? 8ull : 4ull) * v_heads),
                              dt_bias, a_log, pie::by_rows(gates, 2ull * v_heads), live_rows_fallback, v_heads, ba_is_f32,
                              dt_is_f32, alog_is_f32);
}
