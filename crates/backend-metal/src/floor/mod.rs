//! Layer 0: Engine-owned Metal Reference Floor (`--no-kernels`).
//!
//! Pure non-optimized MSL reference shaders separated from `ane/` and optimized
//! `kernels/metal/` packs, matching `kernels/metal/include/pie_layout.h`.

/// Unified pure-reference MSL source for Metal Layer 0 Reference Floor.
pub const FLOOR_METAL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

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

kernel void floor_matmul_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant FloorMatmulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.m || gid.x >= p.n) return;
    float acc = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        acc = fma(a[gid.y * p.k + i], b[gid.x * p.k + i], acc);
    }
    c[gid.y * p.n + gid.x] = acc;
}

kernel void floor_matmul_bf16(
    const device bfloat* a [[buffer(0)]],
    const device bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant FloorMatmulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.m || gid.x >= p.n) return;
    float acc = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        acc = fma(float(a[gid.y * p.k + i]), float(b[gid.x * p.k + i]), acc);
    }
    c[gid.y * p.n + gid.x] = bfloat(acc);
}

kernel void floor_matmul_u4g64_bf16(
    const device bfloat* a [[buffer(0)]],
    const device uint* codes [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* c [[buffer(4)]],
    constant FloorMatmulParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.m || gid.x >= p.n) return;
    uint groups = p.k / p.group_size;
    uint words_per_row = p.k / 8u;
    float acc = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        uint word = codes[gid.x * words_per_row + (i >> 3)];
        float q = float((word >> ((i & 7u) * 4u)) & 0xfu);
        uint g = i / p.group_size;
        float w = q * float(scales[gid.x * groups + g]) + float(biases[gid.x * groups + g]);
        acc = fma(float(a[gid.y * p.k + i]), w, acc);
    }
    c[gid.y * p.n + gid.x] = bfloat(acc);
}

kernel void floor_paged_attn_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_pages [[buffer(1)]],
    const device bfloat* v_pages [[buffer(2)]],
    const device uint* qo_indptr [[buffer(3)]],
    const device uint* kv_page_indices [[buffer(4)]],
    const device uint* kv_page_indptr [[buffer(5)]],
    const device uint* kv_last_page_lens [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant FloorPagedAttnParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.x;
    uint qh = gid.y;
    if (r >= p.total_rows || qh >= p.q_heads) return;
    uint seq = 0u;
    for (uint s = 0; s < p.num_seqs; ++s) {
        if (r < qo_indptr[s + 1u]) { seq = s; break; }
    }
    uint q_start = qo_indptr[seq];
    uint q_len = qo_indptr[seq + 1u] - q_start;
    uint p_first = kv_page_indptr[seq];
    uint p_count = kv_page_indptr[seq + 1u] - p_first;
    uint kv_len = (p_count == 0u) ? 0u : ((p_count - 1u) * p.page_size + kv_last_page_lens[seq]);
    uint q_abs = (kv_len >= q_len) ? (kv_len - q_len + (r - q_start)) : (r - q_start);
    uint k_hi = p.causal ? min(q_abs + 1u, kv_len) : kv_len;
    uint k_lo = (p.window_len > 0u && k_hi > p.window_len) ? (k_hi - p.window_len) : 0u;
    uint kvh = qh / (p.q_heads / p.kv_heads);
    uint kv_width = p.kv_heads * p.head_dim;
    uint page_stride = p.page_size * kv_width;

    float m_max = -1.0e38f;
    float l_sum = 0.0f;
    for (uint kp = k_lo; kp < k_hi; ++kp) {
        uint page = kv_page_indices[p_first + (kp / p.page_size)];
        uint off = kp % p.page_size;
        float dot = 0.0f;
        for (uint d = 0; d < p.head_dim; ++d) {
            dot = fma(
                float(q[(r * p.q_heads + qh) * p.head_dim + d]),
                float(k_pages[page * page_stride + off * kv_width + kvh * p.head_dim + d]),
                dot
            );
        }
        float score = dot * p.sm_scale;
        if (p.softcap > 0.0f) score = p.softcap * tanh(score / p.softcap);
        float nm = max(m_max, score);
        l_sum = l_sum * exp(m_max - nm) + exp(score - nm);
        m_max = nm;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) {
        float acc = 0.0f;
        for (uint kp = k_lo; kp < k_hi; ++kp) {
            uint page = kv_page_indices[p_first + (kp / p.page_size)];
            uint off = kp % p.page_size;
            float dot = 0.0f;
            for (uint j = 0; j < p.head_dim; ++j) {
                dot = fma(
                    float(q[(r * p.q_heads + qh) * p.head_dim + j]),
                    float(k_pages[page * page_stride + off * kv_width + kvh * p.head_dim + j]),
                    dot
                );
            }
            float score = dot * p.sm_scale;
            if (p.softcap > 0.0f) score = p.softcap * tanh(score / p.softcap);
            float w = exp(score - m_max) * inv_l;
            acc = fma(w, float(v_pages[page * page_stride + off * kv_width + kvh * p.head_dim + d]), acc);
        }
        out[(r * p.q_heads + qh) * p.head_dim + d] = bfloat(acc);
    }
}
"#;

/// Canonical Metal Reference Floor entry names.
pub const FLOOR_ENTRIES: &[&str] = &[
    "floor_matmul_f32",
    "floor_matmul_bf16",
    "floor_matmul_u4g64_bf16",
    "floor_paged_attn_bf16",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_floor_entries_exist_in_msl_source() {
        for &entry in FLOOR_ENTRIES {
            assert!(
                FLOOR_METAL_SOURCE.contains(&format!("kernel void {entry}(")),
                "FLOOR_METAL_SOURCE missing `{entry}`"
            );
        }
    }
}
