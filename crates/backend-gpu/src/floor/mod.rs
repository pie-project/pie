//! Layer 0: Engine-owned Vulkan / WebGPU Reference Floor (`--no-kernels`).
//!
//! Portable non-optimized Slang reference shaders obeying the strict WebGPU
//! 8-storage-buffer binding budget and `kernels/include/slang_common/pie_layout.slang`.

/// Unified portable Slang Reference Floor source shared by `backend-vulkan` and
/// `backend-wgpu` under `--no-kernels`.
pub const FLOOR_SLANG_SOURCE: &str = r#"
// Portable Layer 0 Reference Floor for Vulkan (.spv) and WebGPU (.wgsl).
// Strictly <= 6 storage buffers per entry to stay inside WebGPU's 8-buffer cap.

struct FloorMatmulParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
};

struct FloorPagedAttnParams {
    uint num_seqs;
    uint total_rows;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint page_size;
    float sm_scale;
    float softcap;
    uint window_len;
    uint causal;
};

[[vk::binding(0)]] StructuredBuffer<float> g_a_f32;
[[vk::binding(1)]] StructuredBuffer<float> g_b_f32;
[[vk::binding(2)]] RWStructuredBuffer<float> g_c_f32;
[[vk::binding(3)]] ConstantBuffer<FloorMatmulParams> g_mm_params;

[shader("compute")]
[numthreads(16, 16, 1)]
void floor_matmul_f32(uint3 tid : SV_DispatchThreadID) {
    if (tid.y >= g_mm_params.m || tid.x >= g_mm_params.n) return;
    float acc = 0.0f;
    for (uint i = 0u; i < g_mm_params.k; ++i) {
        acc += g_a_f32[tid.y * g_mm_params.k + i] * g_b_f32[tid.x * g_mm_params.k + i];
    }
    g_c_f32[tid.y * g_mm_params.n + tid.x] = acc;
}

[[vk::binding(0)]] StructuredBuffer<uint> g_u4_a_bf16x2;
[[vk::binding(1)]] StructuredBuffer<uint> g_u4_codes;
[[vk::binding(2)]] StructuredBuffer<uint> g_u4_scales_bf16x2;
[[vk::binding(3)]] StructuredBuffer<uint> g_u4_biases_bf16x2;
[[vk::binding(4)]] RWStructuredBuffer<float> g_u4_out_f32;
[[vk::binding(5)]] ConstantBuffer<FloorMatmulParams> g_u4_params;

float unpack_bf16_u32(uint packed, uint lane) {
    uint bits = ((packed >> (lane * 16u)) & 0xffffu) << 16u;
    return asfloat(bits);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void floor_matmul_u4g64(uint3 tid : SV_DispatchThreadID) {
    if (tid.y >= g_u4_params.m || tid.x >= g_u4_params.n) return;
    uint k = g_u4_params.k;
    uint gs = g_u4_params.group_size;
    uint groups = k / gs;
    uint words_per_row = k / 8u;
    float acc = 0.0f;
    for (uint i = 0u; i < k; ++i) {
        uint a_idx = tid.y * k + i;
        float av = unpack_bf16_u32(g_u4_a_bf16x2[a_idx >> 1u], a_idx & 1u);
        uint word = g_u4_codes[tid.x * words_per_row + (i >> 3u)];
        float q = float((word >> ((i & 7u) * 4u)) & 0xfu);
        uint g_idx = tid.x * groups + (i / gs);
        float sc = unpack_bf16_u32(g_u4_scales_bf16x2[g_idx >> 1u], g_idx & 1u);
        float bi = unpack_bf16_u32(g_u4_biases_bf16x2[g_idx >> 1u], g_idx & 1u);
        acc += av * (q * sc + bi);
    }
    g_u4_out_f32[tid.y * g_u4_params.n + tid.x] = acc;
}
"#;

/// Canonical Vulkan/WebGPU Reference Floor entry points.
pub const FLOOR_ENTRIES: &[&str] = &["floor_matmul_f32", "floor_matmul_u4g64"];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_floor_entries_exist_in_slang_source() {
        for &entry in FLOOR_ENTRIES {
            assert!(
                FLOOR_SLANG_SOURCE.contains(&format!("void {entry}(")),
                "FLOOR_SLANG_SOURCE missing `{entry}`"
            );
        }
    }
}
