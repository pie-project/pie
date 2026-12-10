/*
 * Pie ROCm/HIP SSM / Gated DeltaNet Gates Kernel (`kernels/rocm/ssm/ssm_k3.hip`).
 */

#include "include/pie_layout.h"
#include "prim/device.hip"

__device__ __forceinline__ float ssm_load_val(const void* p, size_t idx, uint32_t is_f32) {
    return is_f32 ? static_cast<const float*>(p)[idx] : pie::to_f32(static_cast<const pie::bf16*>(p)[idx]);
}

extern "C" __global__ void pie_gdn_gates(
    const void* __restrict__ ba,
    const void* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    float* __restrict__ gates,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t v_heads,
    uint32_t ba_is_f32,
    uint32_t dt_is_f32,
    uint32_t alog_is_f32
) {
    const uint32_t live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    const uint32_t row_offset = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t r = static_cast<size_t>(row + row_offset);
    const size_t base = r * (2u * v_heads);
    for (uint32_t h = threadIdx.x; h < v_heads; h += blockDim.x) {
        const float b = ssm_load_val(ba, base + h, ba_is_f32);
        const float a = ssm_load_val(ba, base + v_heads + h, ba_is_f32);
        const float dt = ssm_load_val(dt_bias, h, dt_is_f32);
        const float al = ssm_load_val(a_log, h, alog_is_f32);
        const float z = a + dt;
        const float sp = (z > 20.0f) ? z : logf(expf(z) + 1.0f);
        gates[base + h] = -(expf(al) * sp);
        gates[base + v_heads + h] = 1.0f / (1.0f + expf(-b));
    }
}
