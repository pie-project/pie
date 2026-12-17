//! Layer 0: Engine-owned pure non-optimized Reference Floor (`--no-kernels`).
//!
//! Separated from `synth/` (`poem-loop` fusion synthesizer) and `blas/`
//! (`cuBLAS`/`cuBLASLt`). Provides simple, self-contained CUDA C++ reference
//! kernels compiled directly by `crate::jit::compile_nvrtc` (zero dependency
//! on `crates/kernels-cuda`):
//! - `linear`: scalar dequant (`u4g64`, `e4m3`) + simple dot-product matmul
//! - `attn`: single-pass online-softmax paged attention + paged KV append
//! - `elemwise`: single-op reference `rope`, `rmsnorm`, `act`, `binary`, `cast`
//! - `gather`: `embed`, `gather_rows`
//! - `sampling`: `argmax`
//! - `conv` / `ssm`: reference `conv1d`, `conv3d`, `gdn_step`

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Unified pure-reference CUDA C++ source for Layer 0 Reference Floor.
/// Compiled via `crate::jit::compile_nvrtc` against `pie_layout.cuh` + `device.cuh`.
pub const FLOOR_CUDA_SOURCE: &str = r#"
#include "pie_layout.cuh"
#include "device.cuh"
#include <cuda_fp8.h>

extern "C" {

// ---------------------------------------------------------------------------
// 1. Gather Floor: embed & gather_rows
// ---------------------------------------------------------------------------

__global__ void floor_embed_bf16(
    const uint32_t* __restrict__ token_ids,
    const pie::bf16* __restrict__ table,
    pie::bf16* __restrict__ out,
    uint32_t rows,
    uint32_t width,
    uint32_t vocab_size
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tok = token_ids[r];
    if (tok >= vocab_size) tok = 0u;
    const pie::bf16* src = table + static_cast<size_t>(tok) * width;
    pie::bf16* dst = out + static_cast<size_t>(r) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// ---------------------------------------------------------------------------
// 2. Elemwise Floor: rmsnorm & rotary embedding (NeoX + interleaved)
// ---------------------------------------------------------------------------

__global__ void floor_rmsnorm_bf16(
    const pie::bf16* __restrict__ x,
    const pie::bf16* __restrict__ weight,
    pie::bf16* __restrict__ y,
    uint32_t rows,
    uint32_t width,
    float eps,
    uint32_t plus_one
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const pie::bf16* xr = x + static_cast<size_t>(r) * width;
    pie::bf16* yr = y + static_cast<size_t>(r) * width;

    __shared__ float sdata[256];
    float local = 0.0f;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float v = pie::bf16_to_f32(xr[c]);
        local += v * v;
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(sdata[0] / static_cast<float>(width) + eps);
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float w = pie::bf16_to_f32(weight[c]) + (plus_one ? 1.0f : 0.0f);
        float v = pie::bf16_to_f32(xr[c]) * inv_rms * w;
        yr[c] = pie::f32_to_bf16(v);
    }
}

__global__ void floor_rope_bf16(
    const pie::bf16* __restrict__ x,
    const int32_t* __restrict__ positions,
    pie::bf16* __restrict__ y,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    float theta,
    uint32_t interleaved
) {
    uint32_t r = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (r >= rows || h >= heads) return;
    float pos = static_cast<float>(positions[r]);
    size_t base = (static_cast<size_t>(r) * heads + h) * head_dim;
    uint32_t half = rope_dim / 2u;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i >= rope_dim) {
            y[base + i] = x[base + i];
            continue;
        }
        if (interleaved) {
            uint32_t pair = i / 2u;
            float freq = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_dim));
            float ang = pos * freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float a = pie::bf16_to_f32(x[base + pair * 2u]);
            float b = pie::bf16_to_f32(x[base + pair * 2u + 1u]);
            float out_v = ((i & 1u) == 0u) ? (a * c - b * s) : (b * c + a * s);
            y[base + i] = pie::f32_to_bf16(out_v);
        } else {
            uint32_t pair = (i < half) ? i : (i - half);
            float freq = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_dim));
            float ang = pos * freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float a = pie::bf16_to_f32(x[base + pair]);
            float b = pie::bf16_to_f32(x[base + pair + half]);
            float out_v = (i < half) ? (a * c - b * s) : (b * c + a * s);
            y[base + i] = pie::f32_to_bf16(out_v);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Linear Floor: simple dot-product matmul + scalar dequant (u4g64, e4m3)
// ---------------------------------------------------------------------------

__global__ void floor_matmul_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    const float* ar = a + static_cast<size_t>(row) * k;
    const float* br = b + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        acc = fmaf(ar[i], br[i], acc);
    }
    c[static_cast<size_t>(row) * n + col] = acc;
}

__global__ void floor_matmul_bf16(
    const pie::bf16* __restrict__ a,
    const pie::bf16* __restrict__ b,
    pie::bf16* __restrict__ c,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    const pie::bf16* ar = a + static_cast<size_t>(row) * k;
    const pie::bf16* br = b + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        acc = fmaf(pie::bf16_to_f32(ar[i]), pie::bf16_to_f32(br[i]), acc);
    }
    c[static_cast<size_t>(row) * n + col] = pie::f32_to_bf16(acc);
}

// Scalar u4g64 dequant + simple dot-product (`w = q * scale + bias`).
__global__ void floor_matmul_u4g64_bf16(
    const pie::bf16* __restrict__ a,
    const uint32_t* __restrict__ codes,
    const pie::bf16* __restrict__ scales,
    const pie::bf16* __restrict__ biases,
    pie::bf16* __restrict__ c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t group_size
) {
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    uint32_t groups = k / group_size;
    uint32_t words_per_row = k / 8u;
    const pie::bf16* ar = a + static_cast<size_t>(row) * k;
    const uint32_t* cr = codes + static_cast<size_t>(col) * words_per_row;
    const pie::bf16* sr = scales + static_cast<size_t>(col) * groups;
    const pie::bf16* br = biases ? (biases + static_cast<size_t>(col) * groups) : nullptr;
    float acc = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t word = cr[i >> 3];
        uint32_t shift = (i & 7u) * 4u;
        float q = static_cast<float>((word >> shift) & 0xfu);
        uint32_t g = i / group_size;
        float sc = pie::bf16_to_f32(sr[g]);
        float bi = br ? pie::bf16_to_f32(br[g]) : 0.0f;
        float w = q * sc + bi;
        acc = fmaf(pie::bf16_to_f32(ar[i]), w, acc);
    }
    c[static_cast<size_t>(row) * n + col] = pie::f32_to_bf16(acc);
}

// Scalar block-FP8 (e4m3) dequant + simple dot-product (`w = e4m3(code) * scale`).
__global__ void floor_matmul_e4m3_bf16(
    const pie::bf16* __restrict__ a,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    pie::bf16* __restrict__ c,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t block_n,
    uint32_t block_k
) {
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    uint32_t k_blocks = (k + block_k - 1u) / block_k;
    uint32_t nb = col / block_n;
    const pie::bf16* ar = a + static_cast<size_t>(row) * k;
    const uint8_t* cr = codes + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        __nv_fp8_e4m3 fp8;
        fp8.__x = cr[i];
        float w = static_cast<float>(fp8) * scales[static_cast<size_t>(nb) * k_blocks + (i / block_k)];
        acc = fmaf(pie::bf16_to_f32(ar[i]), w, acc);
    }
    c[static_cast<size_t>(row) * n + col] = pie::f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------
// 4. Attention Floor: paged KV append + single-pass online-softmax paged attn
// ---------------------------------------------------------------------------

__global__ void floor_kv_append_bf16(
    const pie::bf16* __restrict__ k_in,
    const pie::bf16* __restrict__ v_in,
    pie::bf16* __restrict__ k_pages,
    pie::bf16* __restrict__ v_pages,
    const int32_t* __restrict__ write_page,
    const int32_t* __restrict__ write_offset,
    uint32_t rows,
    uint32_t kv_width,
    uint32_t page_size,
    uint64_t k_page_stride_elems,
    uint64_t v_page_stride_elems
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    int32_t page = write_page[r];
    int32_t off = write_offset[r];
    if (page < 0 || off < 0 || static_cast<uint32_t>(off) >= page_size) return;
    size_t k_dst = static_cast<size_t>(page) * k_page_stride_elems + static_cast<size_t>(off) * kv_width;
    size_t v_dst = static_cast<size_t>(page) * v_page_stride_elems + static_cast<size_t>(off) * kv_width;
    const pie::bf16* kr = k_in + static_cast<size_t>(r) * kv_width;
    const pie::bf16* vr = v_in ? (v_in + static_cast<size_t>(r) * kv_width) : nullptr;
    for (uint32_t c = threadIdx.x; c < kv_width; c += blockDim.x) {
        k_pages[k_dst + c] = kr[c];
        if (vr != nullptr && v_pages != nullptr) {
            v_pages[v_dst + c] = vr[c];
        }
    }
}

// Single-pass online-softmax paged attention (1 thread per (row, q_head) for
// pure numerical clarity & exactness under Gate B).
__global__ void floor_paged_attn_bf16(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const uint32_t* __restrict__ qo_indptr,
    const uint32_t* __restrict__ kv_page_indices,
    const uint32_t* __restrict__ kv_page_indptr,
    const uint32_t* __restrict__ kv_last_page_lens,
    const float* __restrict__ sinks,
    pie::bf16* __restrict__ out,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t page_size,
    uint64_t k_page_stride_elems,
    uint64_t v_page_stride_elems,
    float sm_scale,
    float softcap,
    uint32_t window_len,
    uint32_t causal
) {
    uint32_t r = blockIdx.x;
    uint32_t qh = blockIdx.y;
    if (r >= total_rows || qh >= q_heads || threadIdx.x != 0) return;

    // Locate sequence owning query row `r`.
    uint32_t seq = 0u;
    for (uint32_t s = 0; s < num_seqs; ++s) {
        if (r < qo_indptr[s + 1u]) {
            seq = s;
            break;
        }
    }
    uint32_t q_start = qo_indptr[seq];
    uint32_t q_len = qo_indptr[seq + 1u] - q_start;
    uint32_t q_pos_in_seq = r - q_start;

    uint32_t p_first = kv_page_indptr[seq];
    uint32_t p_count = kv_page_indptr[seq + 1u] - p_first;
    uint32_t kv_len = (p_count == 0u) ? 0u : ((p_count - 1u) * page_size + kv_last_page_lens[seq]);
    uint32_t q_abs = (kv_len >= q_len) ? (kv_len - q_len + q_pos_in_seq) : q_pos_in_seq;
    uint32_t k_hi = causal ? (q_abs + 1u) : kv_len;
    if (k_hi > kv_len) k_hi = kv_len;
    uint32_t k_lo = 0u;
    if (window_len > 0u && k_hi > window_len) {
        k_lo = k_hi - window_len;
    }

    uint32_t kvh = qh / (q_heads / kv_heads);
    uint32_t kv_width = kv_heads * head_dim;
    const pie::bf16* qr = q + (static_cast<size_t>(r) * q_heads + qh) * head_dim;
    pie::bf16* orow = out + (static_cast<size_t>(r) * q_heads + qh) * head_dim;

    float m_max = -1.0e38f;
    float l_sum = 0.0f;
    if (sinks != nullptr) {
        m_max = sinks[qh];
        l_sum = 1.0f;
    }

    // Online softmax pass 1: compute max & denom, then accumulate weighted V.
    // (Using dynamic-dimension-free two-pass over the single sequence avoids
    // fixed head_dim register caps so arbitrary head_dim <= 1024 works!)
    for (uint32_t kp = k_lo; kp < k_hi; ++kp) {
        uint32_t page = kv_page_indices[p_first + (kp / page_size)];
        uint32_t off = kp % page_size;
        const pie::bf16* kr = k_pages
            + static_cast<size_t>(page) * k_page_stride_elems
            + static_cast<size_t>(off) * kv_width
            + static_cast<size_t>(kvh) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) {
            dot = fmaf(pie::bf16_to_f32(qr[d]), pie::bf16_to_f32(kr[d]), dot);
        }
        float score = dot * sm_scale;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        float new_max = fmaxf(m_max, score);
        l_sum = l_sum * expf(m_max - new_max) + expf(score - new_max);
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (uint32_t kp = k_lo; kp < k_hi; ++kp) {
            uint32_t page = kv_page_indices[p_first + (kp / page_size)];
            uint32_t off = kp % page_size;
            const pie::bf16* kr = k_pages
                + static_cast<size_t>(page) * k_page_stride_elems
                + static_cast<size_t>(off) * kv_width
                + static_cast<size_t>(kvh) * head_dim;
            const pie::bf16* vr = v_pages
                + static_cast<size_t>(page) * v_page_stride_elems
                + static_cast<size_t>(off) * kv_width
                + static_cast<size_t>(kvh) * head_dim;
            float dot = 0.0f;
            for (uint32_t j = 0; j < head_dim; ++j) {
                dot = fmaf(pie::bf16_to_f32(qr[j]), pie::bf16_to_f32(kr[j]), dot);
            }
            float score = dot * sm_scale;
            if (softcap > 0.0f) {
                score = softcap * tanhf(score / softcap);
            }
            float w = expf(score - m_max) * inv_l;
            acc = fmaf(w, pie::bf16_to_f32(vr[d]), acc);
        }
        orow[d] = pie::f32_to_bf16(acc);
    }
}

// ---------------------------------------------------------------------------
// 5. Sampling Floor: argmax
// ---------------------------------------------------------------------------

__global__ void floor_argmax_f32(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    uint32_t rows,
    uint32_t vocab_size
) {
    uint32_t r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* row = logits + static_cast<size_t>(r) * vocab_size;
    uint32_t best_i = 0u;
    float best_v = row[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (row[i] > best_v) {
            best_v = row[i];
            best_i = i;
        }
    }
    out_ids[r] = best_i;
}

// ---------------------------------------------------------------------------
// 6. Conv / SSM Floor: causal depthwise conv1d & GDN recurrent step
// ---------------------------------------------------------------------------

__global__ void floor_conv1d_bf16(
    const pie::bf16* __restrict__ x,
    const pie::bf16* __restrict__ weight,
    const pie::bf16* __restrict__ bias,
    pie::bf16* __restrict__ state,
    pie::bf16* __restrict__ y,
    uint32_t channels,
    uint32_t kernel_size
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // Shift state left by 1 and append x[c].
    pie::bf16* st = state + static_cast<size_t>(c) * kernel_size;
    for (uint32_t k = 0; k + 1u < kernel_size; ++k) {
        st[k] = st[k + 1u];
    }
    st[kernel_size - 1u] = x[c];
    float acc = bias ? pie::bf16_to_f32(bias[c]) : 0.0f;
    const pie::bf16* w = weight + static_cast<size_t>(c) * kernel_size;
    for (uint32_t k = 0; k < kernel_size; ++k) {
        acc = fmaf(pie::bf16_to_f32(st[k]), pie::bf16_to_f32(w[k]), acc);
    }
    y[c] = pie::f32_to_bf16(acc);
}

__global__ void floor_gdn_step_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t heads,
    uint32_t dk,
    uint32_t dv
) {
    uint32_t h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) return;
    const float* qh = q + static_cast<size_t>(h) * dk;
    const float* kh = k + static_cast<size_t>(h) * dk;
    const float* vh = v + static_cast<size_t>(h) * dv;
    float* sh = state + static_cast<size_t>(h) * dk * dv;
    float* oh = out + static_cast<size_t>(h) * dv;
    float g = decay[h];
    float b = beta[h];

    for (uint32_t j = 0; j < dv; ++j) {
        float pred = 0.0f;
        for (uint32_t i = 0; i < dk; ++i) {
            float s_ij = sh[i * dv + j] * g;
            sh[i * dv + j] = s_ij;
            pred = fmaf(s_ij, kh[i], pred);
        }
        float delta = (vh[j] - pred) * b;
        float y_j = 0.0f;
        for (uint32_t i = 0; i < dk; ++i) {
            float s_new = fmaf(kh[i], delta, sh[i * dv + j]);
            sh[i * dv + j] = s_new;
            y_j = fmaf(s_new, qh[i], y_j);
        }
        oh[j] = y_j;
    }
}

// ---------------------------------------------------------------------------
// 7. Generic Universal Elemwise Primitive Floor (Binary, Cast, Unary, Select,
//    Fill, Reduce, Iota, Peer) — ensures 0 `Unsupported` pure-math leaves under
//    `--no-kernels` even when `poem-loop` cannot absorb an op (e.g. `Reduce::Stride`).
// ---------------------------------------------------------------------------

// Dtype tag matching Rust `floor_dtype_tag`:
// 0 = f32, 1 = bf16, 2 = f16, 3 = i32, 4 = u32, 5 = i64
__device__ __forceinline__ float floor_load_as_f32(const void* ptr, uint32_t dt, size_t idx) {
    switch (dt) {
        case 0u: return static_cast<const float*>(ptr)[idx];
        case 1u: return pie::bf16_to_f32(static_cast<const pie::bf16*>(ptr)[idx]);
        case 2u: return pie::f16_to_f32(static_cast<const pie::f16*>(ptr)[idx]);
        case 3u: return static_cast<float>(static_cast<const int32_t*>(ptr)[idx]);
        case 4u: return static_cast<float>(static_cast<const uint32_t*>(ptr)[idx]);
        case 5u: return static_cast<float>(static_cast<const int64_t*>(ptr)[idx]);
        default: return 0.0f;
    }
}

__device__ __forceinline__ void floor_store_from_f32(void* ptr, uint32_t dt, size_t idx, float v) {
    switch (dt) {
        case 0u: static_cast<float*>(ptr)[idx] = v; break;
        case 1u: static_cast<pie::bf16*>(ptr)[idx] = pie::f32_to_bf16(v); break;
        case 2u: static_cast<pie::f16*>(ptr)[idx] = pie::f32_to_f16(v); break;
        case 3u: static_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(v); break;
        case 4u: static_cast<uint32_t*>(ptr)[idx] = static_cast<uint32_t>(v); break;
        case 5u: static_cast<int64_t*>(ptr)[idx] = static_cast<int64_t>(v); break;
        default: break;
    }
}

__device__ __forceinline__ uint32_t floor_bcast_col(
    uint32_t c, uint32_t out_cols, uint32_t is_weight, uint32_t in_cols
) {
    if (in_cols == 1u) return 0u;
    if (in_cols == out_cols) return c;
    if (is_weight != 0u) return c % in_cols;
    return c / (out_cols / in_cols);
}

// The rows a launch lands under a recorded body's staged window `win`
// (`[rows, row_offset, lanes, lane_offset]`): its first `win[0] * fan`,
// which sit from row `win[1] * fan` of every plane laid at its base (the
// result's, and each parameter's whose bit `follows` sets). Without a
// window a launch's planes are cut to its rows already.
__device__ __forceinline__ uint32_t floor_live_rows(const uint32_t* win, uint32_t fan, uint32_t rows) {
    return win == nullptr ? rows : min(rows, win[0] * fan);
}

__device__ __forceinline__ uint32_t floor_row_offset(const uint32_t* win, uint32_t fan) {
    return win == nullptr ? 0u : win[1] * fan;
}

// The result's row for the launch's row `r`: the window's (`r + off`) when
// it is laid at its plane's base (`follows` bit 31), else `r` (a scratch the
// launch lands from its first row).
__device__ __forceinline__ uint32_t floor_result_row(uint32_t follows, uint32_t r, uint32_t off) {
    return ((follows >> 31) & 1u) ? r + off : r;
}

// Parameter `k`'s row for the launch's row `r`: the window's (`r + off`)
// for a plane laid at its base, row 0 for one row every row reads, else `r`.
__device__ __forceinline__ uint32_t floor_param_row(
    uint32_t follows, uint32_t k, uint32_t r, uint32_t off, uint32_t is_weight, uint32_t rows
) {
    if ((follows >> k) & 1u) return r + off;
    return (is_weight != 0u || rows == 1u) ? 0u : r;
}

__global__ void floor_binary_op(
    const void* __restrict__ x,
    const void* __restrict__ y,
    void* __restrict__ z,
    uint32_t x_dt,
    uint32_t y_dt,
    uint32_t z_dt,
    uint32_t x_rows,
    uint32_t x_cols,
    uint32_t x_is_w,
    uint32_t y_rows,
    uint32_t y_cols,
    uint32_t y_is_w,
    uint32_t z_rows,
    uint32_t z_cols,
    uint32_t op_code,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(z_rows) * z_cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / z_cols);
    uint32_t c = static_cast<uint32_t>(tid % z_cols);
    if (r >= floor_live_rows(win, fan, z_rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    uint32_t xr = floor_param_row(follows, 0u, r, off, x_is_w, x_rows);
    uint32_t xc = floor_bcast_col(c, z_cols, x_is_w, x_cols);
    uint32_t yr = floor_param_row(follows, 1u, r, off, y_is_w, y_rows);
    uint32_t yc = floor_bcast_col(c, z_cols, y_is_w, y_cols);
    float a = floor_load_as_f32(x, x_dt, static_cast<size_t>(xr) * x_cols + xc);
    float b = floor_load_as_f32(y, y_dt, static_cast<size_t>(yr) * y_cols + yc);
    float out = 0.0f;
    switch (op_code) {
        case 0u: out = a + b; break;
        case 1u: out = a - b; break;
        case 2u: out = a * b; break;
        case 3u: out = a / b; break;
        case 4u: out = a - b * floorf(a / b); break;
        case 5u: out = fmaxf(a, b); break;
        case 6u: out = fminf(a, b); break;
        case 7u: out = powf(a, b); break;
        case 8u: out = (a > b) ? 1.0f : 0.0f; break;
        case 9u: out = (a >= b) ? 1.0f : 0.0f; break;
        case 10u: out = (a == b) ? 1.0f : 0.0f; break;
        case 11u: out = (a != b) ? 1.0f : 0.0f; break;
        case 12u: out = (a < b) ? 1.0f : 0.0f; break;
        case 13u: out = (a <= b) ? 1.0f : 0.0f; break;
        default: break;
    }
    floor_store_from_f32(z, z_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * z_cols + c, out);
}

__global__ void floor_cast_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    uint32_t x_dt,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t cols,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / cols);
    uint32_t c = static_cast<uint32_t>(tid % cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    uint32_t xr = floor_param_row(follows, 0u, r, off, 0u, 0u);
    float v = floor_load_as_f32(x, x_dt, static_cast<size_t>(xr) * cols + c);
    floor_store_from_f32(y, y_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * cols + c, v);
}

__global__ void floor_unary_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    uint32_t x_dt,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t cols,
    uint32_t op_code,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / cols);
    uint32_t c = static_cast<uint32_t>(tid % cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    uint32_t xr = floor_param_row(follows, 0u, r, off, 0u, 0u);
    float a = floor_load_as_f32(x, x_dt, static_cast<size_t>(xr) * cols + c);
    float out = a;
    switch (op_code) {
        case 0u: out = expf(a); break;
        case 1u: out = logf(a); break;
        case 2u: out = 1.0f / a; break;
        case 3u: out = sinf(a); break;
        case 4u: out = cosf(a); break;
        case 5u: out = sqrtf(a); break;
        case 6u: out = rsqrtf(a); break;
        case 7u: out = tanhf(a); break;
        case 8u: out = erff(a); break;
        case 9u: out = floorf(a); break;
        case 10u: out = -a; break;
        case 11u: out = fabsf(a); break;
        case 12u: out = (a > 0.0f) ? 1.0f : ((a < 0.0f) ? -1.0f : 0.0f); break;
        case 13u: out = 1.0f / (1.0f + expf(-a)); break;
        case 14u: out = a / (1.0f + expf(-a)); break;
        case 15u: out = 0.5f * a * (1.0f + erff(a * 0.7071067811865475f)); break;
        case 16u: out = 0.5f * a * (1.0f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a))); break;
        case 17u: out = atanf(a); break;
        default: break;
    }
    floor_store_from_f32(y, y_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * cols + c, out);
}

__global__ void floor_select_op(
    const void* __restrict__ cond,
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ y,
    uint32_t c_dt,
    uint32_t a_dt,
    uint32_t b_dt,
    uint32_t y_dt,
    uint32_t c_rows,
    uint32_t c_cols,
    uint32_t c_is_w,
    uint32_t a_rows,
    uint32_t a_cols,
    uint32_t a_is_w,
    uint32_t b_rows,
    uint32_t b_cols,
    uint32_t b_is_w,
    uint32_t y_rows,
    uint32_t y_cols,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(y_rows) * y_cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / y_cols);
    uint32_t c = static_cast<uint32_t>(tid % y_cols);
    if (r >= floor_live_rows(win, fan, y_rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    float cv = floor_load_as_f32(cond, c_dt, static_cast<size_t>(floor_param_row(follows, 0u, r, off, c_is_w, c_rows)) * c_cols + floor_bcast_col(c, y_cols, c_is_w, c_cols));
    float av = floor_load_as_f32(a, a_dt, static_cast<size_t>(floor_param_row(follows, 1u, r, off, a_is_w, a_rows)) * a_cols + floor_bcast_col(c, y_cols, a_is_w, a_cols));
    float bv = floor_load_as_f32(b, b_dt, static_cast<size_t>(floor_param_row(follows, 2u, r, off, b_is_w, b_rows)) * b_cols + floor_bcast_col(c, y_cols, b_is_w, b_cols));
    floor_store_from_f32(y, y_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * y_cols + c, (cv != 0.0f) ? av : bv);
}

__global__ void floor_fill_op(
    void* __restrict__ y,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t cols,
    float value,
    const uint32_t* __restrict__ win,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / cols);
    uint32_t c = static_cast<uint32_t>(tid % cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    floor_store_from_f32(y, y_dt, static_cast<size_t>(r + floor_row_offset(win, fan)) * cols + c, value);
}

__global__ void floor_iota_op(
    void* __restrict__ y,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t cols,
    const uint32_t* __restrict__ win,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / cols);
    uint32_t c = static_cast<uint32_t>(tid % cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    floor_store_from_f32(y, y_dt, static_cast<size_t>(r + floor_row_offset(win, fan)) * cols + c, static_cast<float>(c));
}

__global__ void floor_peer_op(
    const void* __restrict__ x,
    const void* __restrict__ at,
    void* __restrict__ y,
    uint32_t x_dt,
    uint32_t at_dt,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t x_cols,
    uint32_t y_cols,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * y_cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / y_cols);
    uint32_t c = static_cast<uint32_t>(tid % y_cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    uint32_t xr = floor_param_row(follows, 0u, r, off, 0u, 0u);
    uint32_t ar = floor_param_row(follows, 1u, r, off, 0u, 0u);
    uint32_t idx = static_cast<uint32_t>(floor_load_as_f32(at, at_dt, static_cast<size_t>(ar) * y_cols + c));
    if (idx >= x_cols) idx = 0u;
    float v = floor_load_as_f32(x, x_dt, static_cast<size_t>(xr) * x_cols + idx);
    floor_store_from_f32(y, y_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * y_cols + c, v);
}

// axis_kind: 0 = Row ([R, W] -> [R, 1]), 1 = Head(param) ([R, W] -> [R, W/param]),
//            2 = Stride(param) ([R, M*param] -> [R, param])
// op_code:   0 = Sum, 1 = Max, 2 = Min
__global__ void floor_reduce_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    uint32_t x_dt,
    uint32_t y_dt,
    uint32_t rows,
    uint32_t x_cols,
    uint32_t y_cols,
    uint32_t axis_kind,
    uint32_t axis_param,
    uint32_t op_code,
    const uint32_t* __restrict__ win,
    uint32_t follows,
    uint32_t fan
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * y_cols;
    if (tid >= total) return;
    uint32_t r = static_cast<uint32_t>(tid / y_cols);
    uint32_t oc = static_cast<uint32_t>(tid % y_cols);
    if (r >= floor_live_rows(win, fan, rows)) return;
    const uint32_t off = floor_row_offset(win, fan);
    size_t row_base = static_cast<size_t>(floor_param_row(follows, 0u, r, off, 0u, 0u)) * x_cols;

    float acc = (op_code == 0u) ? 0.0f : ((op_code == 1u) ? -3.402823466e38f : 3.402823466e38f);
    if (axis_kind == 0u) {
        for (uint32_t c = 0u; c < x_cols; ++c) {
            float v = floor_load_as_f32(x, x_dt, row_base + c);
            if (op_code == 0u) acc += v;
            else if (op_code == 1u) acc = fmaxf(acc, v);
            else acc = fminf(acc, v);
        }
    } else if (axis_kind == 1u) {
        uint32_t start = oc * axis_param;
        for (uint32_t k = 0u; k < axis_param; ++k) {
            float v = floor_load_as_f32(x, x_dt, row_base + start + k);
            if (op_code == 0u) acc += v;
            else if (op_code == 1u) acc = fmaxf(acc, v);
            else acc = fminf(acc, v);
        }
    } else {
        uint32_t count = x_cols / axis_param;
        for (uint32_t m = 0u; m < count; ++m) {
            float v = floor_load_as_f32(x, x_dt, row_base + m * axis_param + oc);
            if (op_code == 0u) acc += v;
            else if (op_code == 1u) acc = fmaxf(acc, v);
            else acc = fminf(acc, v);
        }
    }
    floor_store_from_f32(y, y_dt, static_cast<size_t>(floor_result_row(follows, r, off)) * y_cols + oc, acc);
}

}  // extern "C"
"#;

/// Canonical entry points exported by [`FLOOR_CUDA_SOURCE`].
pub const FLOOR_ENTRIES: &[&str] = &[
    "floor_embed_bf16",
    "floor_rmsnorm_bf16",
    "floor_rope_bf16",
    "floor_matmul_f32",
    "floor_matmul_bf16",
    "floor_matmul_u4g64_bf16",
    "floor_matmul_e4m3_bf16",
    "floor_kv_append_bf16",
    "floor_paged_attn_bf16",
    "floor_argmax_f32",
    "floor_conv1d_bf16",
    "floor_gdn_step_f32",
    "floor_binary_op",
    "floor_cast_op",
    "floor_unary_op",
    "floor_select_op",
    "floor_fill_op",
    "floor_iota_op",
    "floor_peer_op",
    "floor_reduce_op",
];

/// Compiled & loaded CUDA driver module for the Layer 0 Reference Floor.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub struct FloorModule {
    module: crate::device::dr::CUmodule,
    funcs: HashMap<String, crate::device::dr::CUfunction>,
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
// SAFETY: `CUmodule` and `CUfunction` handles belong to the device context and
// are immutable once loaded.
unsafe impl Send for FloorModule {}
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
// SAFETY: `CUmodule` and `CUfunction` handles are immutable once loaded and
// safe to launch concurrently across threads on the same device context.
unsafe impl Sync for FloorModule {}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
impl FloorModule {
    /// Compiles (via `crate::jit::compile_nvrtc` + BLAKE3 disk cache) and loads
    /// the Reference Floor module for `target_arch` on the current CUDA context.
    pub fn load(target_arch: &str) -> Result<Self, String> {
        use std::ffi::CString;

        let compiled = crate::jit::compile_nvrtc(
            "backend_cuda_floor.cu",
            FLOOR_CUDA_SOURCE,
            target_arch,
            &[],
            &[],
            FLOOR_ENTRIES,
        )?;

        let mut module: crate::device::dr::CUmodule = std::ptr::null_mut();
        // SAFETY: `compiled.cubin` is a valid NVRTC CUBIN buffer for the active context.
        let rc = unsafe {
            crate::device::dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast())
        };
        if rc != crate::device::dr::CUresult::CUDA_SUCCESS {
            return Err(format!("cuModuleLoadData(floor) failed: {}", rc as i32));
        }

        let mut funcs = HashMap::with_capacity(FLOOR_ENTRIES.len());
        for &entry in FLOOR_ENTRIES {
            let mangled = compiled
                .lowered_names
                .get(entry)
                .map(String::as_str)
                .unwrap_or(entry);
            let cname = CString::new(mangled).map_err(|e| e.to_string())?;
            let mut func: crate::device::dr::CUfunction = std::ptr::null_mut();
            // SAFETY: `module` was loaded above and `cname` is a valid NUL-terminated symbol.
            let frc = unsafe {
                crate::device::dr::cuModuleGetFunction(&raw mut func, module, cname.as_ptr())
            };
            if frc != crate::device::dr::CUresult::CUDA_SUCCESS {
                // SAFETY: `module` was loaded above and has not yet been unloaded.
                unsafe {
                    let _ = crate::device::dr::cuModuleUnload(module);
                }
                return Err(format!(
                    "cuModuleGetFunction(floor::{entry}) failed: {}",
                    frc as i32
                ));
            }
            funcs.insert(entry.to_owned(), func);
        }
        Ok(Self { module, funcs })
    }

    /// Returns the loaded `CUfunction` handle for a floor entry name.
    #[must_use]
    pub fn func(&self, name: &str) -> Option<crate::device::dr::CUfunction> {
        self.funcs.get(name).copied()
    }
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
impl Drop for FloorModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: `self.module` is owned exclusively by `FloorModule`.
            unsafe {
                let _ = crate::device::dr::cuModuleUnload(self.module);
            }
        }
    }
}

/// Process-wide per-(ordinal, arch) cache for loaded Layer 0 Reference Floor modules.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub fn floor_func(
    ordinal: i32,
    sm_major: u32,
    sm_minor: u32,
    entry: &str,
) -> Result<crate::device::dr::CUfunction, String> {
    static CACHE: OnceLock<Mutex<HashMap<(i32, String), &'static FloorModule>>> = OnceLock::new();
    let arch = crate::jit::gpu_arch_flag(sm_major, sm_minor, false);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("floor module cache poisoned");
    let key = (ordinal, arch.clone());
    if let Some(m) = guard.get(&key) {
        return m
            .func(entry)
            .ok_or_else(|| format!("missing floor entry `{entry}`"));
    }
    let loaded = Box::leak(Box::new(FloorModule::load(&arch)?));
    let func = loaded
        .func(entry)
        .ok_or_else(|| format!("missing floor entry `{entry}`"))?;
    guard.insert(key, loaded);
    Ok(func)
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn current_floor_func(
    entry: &str,
) -> Result<crate::device::dr::CUfunction, crate::kernels_cuda::Error> {
    use cudarc::runtime::sys::{self as rt, cudaDeviceAttr};

    let mut ord = 0i32;
    // SAFETY: `ord` is a valid stack `i32` out-pointer for `cudaGetDevice`.
    let rc = unsafe { rt::cudaGetDevice(&raw mut ord) };
    if rc != rt::cudaError::cudaSuccess {
        return Err(crate::kernels_cuda::Error::Backend {
            op: "floor",
            detail: format!("cudaGetDevice failed: {}", rc as i32),
        });
    }
    let mut major = 8i32;
    let mut minor = 0i32;
    // SAFETY: `major` is a valid stack `i32` out-pointer for `cudaDeviceGetAttribute`.
    let rc_maj = unsafe {
        rt::cudaDeviceGetAttribute(
            &raw mut major,
            cudaDeviceAttr::cudaDevAttrComputeCapabilityMajor,
            ord,
        )
    };
    // SAFETY: `minor` is a valid stack `i32` out-pointer for `cudaDeviceGetAttribute`.
    let rc_min = unsafe {
        rt::cudaDeviceGetAttribute(
            &raw mut minor,
            cudaDeviceAttr::cudaDevAttrComputeCapabilityMinor,
            ord,
        )
    };
    if rc_maj != rt::cudaError::cudaSuccess || rc_min != rt::cudaError::cudaSuccess {
        return Err(crate::kernels_cuda::Error::Backend {
            op: "floor",
            detail: format!(
                "cudaDeviceGetAttribute(compute capability) failed for device {ord}: major={} minor={}",
                rc_maj as i32, rc_min as i32
            ),
        });
    }
    floor_func(ord, major.max(0) as u32, minor.max(0) as u32, entry).map_err(|detail| {
        crate::kernels_cuda::Error::Backend {
            op: "floor",
            detail,
        }
    })
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn dtype_tag(dt: poem_ir::Dtype) -> Option<u32> {
    match dt {
        poem_ir::Dtype::F32 => Some(0),
        poem_ir::Dtype::Bf16 => Some(1),
        poem_ir::Dtype::F16 => Some(2),
        poem_ir::Dtype::I32 => Some(3),
        poem_ir::Dtype::U32 => Some(4),
        poem_ir::Dtype::I64 => Some(5),
        _ => None,
    }
}

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
fn launch_1d(
    ctx: &crate::kernels_cuda::Ctx,
    entry: &str,
    total_elems: u64,
    params: &mut [*mut core::ffi::c_void],
) -> Result<(), crate::kernels_cuda::Error> {
    // Pre-compile/load the FloorModule even during sizing dry-walks so CUDA
    // Graph capture never triggers NVRTC or `cuModuleLoadData` mid-capture.
    let func = current_floor_func(entry)?;
    if crate::sizing::active() || total_elems == 0 {
        return Ok(());
    }
    let block = 256u32;
    let grid = u32::try_from(total_elems.div_ceil(u64::from(block))).map_err(|_| {
        crate::kernels_cuda::Error::Backend {
            op: "floor",
            detail: format!("grid overflow for {total_elems} elements"),
        }
    })?;
    // SAFETY: `func` lives in the leaked `'static FloorModule`, `ctx.stream()` is
    // valid, and `params` points to properly typed scalar/pointer arguments.
    let rc = unsafe {
        crate::device::dr::cuLaunchKernel(
            func,
            grid,
            1,
            1,
            block,
            1,
            1,
            0,
            ctx.stream().cast(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != crate::device::dr::CUresult::CUDA_SUCCESS {
        return Err(crate::kernels_cuda::Error::Backend {
            op: "floor",
            detail: format!("cuLaunchKernel({entry}) failed: {}", rc as i32),
        });
    }
    Ok(())
}

/// Where a floor launch's rows sit under a recorded body's staged window
/// (`[rows, row_offset, lanes, lane_offset]`, at `win`): which of its
/// parameters lay their rows at the plane's base (bit `k` the launch's `k`th
/// parameter; [`Staged::RESULT`] its result, a fill's or an iota's always),
/// and the rows a token takes. The
/// floor's kernels are blind to the window otherwise, and would land a
/// recorded body's rows from the plane's first instead of the window's.
/// [`Staged::NONE`]: planes cut to the launch's rows already, as eager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Staged {
    pub win: u64,
    pub follows: u32,
    pub fan: u32,
}

impl Staged {
    /// The result's bit in `follows`.
    pub const RESULT: u32 = 1 << 31;

    pub const NONE: Self = Self {
        win: 0,
        follows: 0,
        fan: 1,
    };
}

/// Normalize operand `(rows, cols)` for Layer-0 floor broadcast kernels.
///
/// 1D parameter weights `[C]` are stored by `weights::rectangle` as
/// `(rows = C, width = 1)` and 2D per-group weights `[G, D]` as `(rows = G, width = D)`.
/// Because `floor_binary_op` / `floor_select_op` always broadcast weight operands across
/// rows (`r = 0`) and wrap across columns (`c % cols`), flatten any weight operand into
/// a single row `(1, rows * width)` so `floor_bcast_col` indexes every channel instead
/// of clamping to column 0.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[inline]
fn floor_operand_shape(t: crate::kernels_cuda::Tensor, is_weight: bool) -> (u32, u32) {
    if is_weight {
        (1, t.rows.saturating_mul(t.width))
    } else {
        (t.rows, t.width)
    }
}

/// Layer 0 Reference Floor dispatch for any `Elemwise::Binary`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_binary(
    ctx: &crate::kernels_cuda::Ctx,
    x: crate::kernels_cuda::Tensor,
    x_is_weight: bool,
    y: crate::kernels_cuda::Tensor,
    y_is_weight: bool,
    z: crate::kernels_cuda::Tensor,
    op: poem_ir::BinaryOp,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        use poem_ir::BinaryOp as B;
        let (Some(mut x_dt), Some(mut y_dt), Some(mut z_dt)) =
            (dtype_tag(x.dtype), dtype_tag(y.dtype), dtype_tag(z.dtype))
        else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.binary",
            });
        };
        let mut op_code: u32 = match op {
            B::Add => 0,
            B::Sub => 1,
            B::Mul => 2,
            B::Div => 3,
            B::Mod => 4,
            B::Max => 5,
            B::Min => 6,
            B::Pow => 7,
            B::Gt => 8,
            B::Ge => 9,
            B::Eq => 10,
            B::Ne => 11,
            B::Lt => 12,
            B::Le => 13,
        };
        let (mut px, mut py, mut pz) = (x.ptr, y.ptr, z.ptr);
        let (mut xr, mut xc) = floor_operand_shape(x, x_is_weight);
        let mut xw = u32::from(x_is_weight);
        let (mut yr, mut yc) = floor_operand_shape(y, y_is_weight);
        let mut yw = u32::from(y_is_weight);
        let (mut zr, mut zc) = (z.rows, z.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 18] = [
            (&raw mut px).cast(),
            (&raw mut py).cast(),
            (&raw mut pz).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut z_dt).cast(),
            (&raw mut xr).cast(),
            (&raw mut xc).cast(),
            (&raw mut xw).cast(),
            (&raw mut yr).cast(),
            (&raw mut yc).cast(),
            (&raw mut yw).cast(),
            (&raw mut zr).cast(),
            (&raw mut zc).cast(),
            (&raw mut op_code).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_binary_op",
            u64::from(zr) * u64::from(zc),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        use poem_ir::BinaryOp as B;
        let op_code: u32 = match op {
            B::Add => 0,
            B::Sub => 1,
            B::Mul => 2,
            B::Div => 3,
            B::Mod => 4,
            B::Max => 5,
            B::Min => 6,
            B::Pow => 7,
            B::Gt => 8,
            B::Ge => 9,
            B::Eq => 10,
            B::Ne => 11,
            B::Lt => 12,
            B::Le => 13,
        };
        let mut dst = z;
        let (xr, xc) = floor_operand_shape(x, x_is_weight);
        let (yr, yc) = floor_operand_shape(y, y_is_weight);
        let x = crate::kernels_cuda::Tensor::new(x.ptr, xr, xc, x.dtype);
        let y = crate::kernels_cuda::Tensor::new(y.ptr, yr, yc, y.dtype);
        crate::kernels_cuda::elemwise::pointwise::floor_binary(
            ctx,
            x,
            x_is_weight,
            y,
            y_is_weight,
            &mut dst,
            op_code,
            staged,
        )
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, x, x_is_weight, y, y_is_weight, z, op, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.binary",
        })
    }
}

/// Layer 0 Reference Floor dispatch for any `Elemwise::Cast`.
pub fn dispatch_cast(
    ctx: &crate::kernels_cuda::Ctx,
    x: crate::kernels_cuda::Tensor,
    y: crate::kernels_cuda::Tensor,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let (Some(mut x_dt), Some(mut y_dt)) = (dtype_tag(x.dtype), dtype_tag(y.dtype)) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.cast",
            });
        };
        let (mut px, mut py) = (x.ptr, y.ptr);
        let (mut rows, mut cols) = (y.rows, y.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 9] = [
            (&raw mut px).cast(),
            (&raw mut py).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut cols).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_cast_op",
            u64::from(rows) * u64::from(cols),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::floor_cast(ctx, x, &mut dst, staged)
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, x, y, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.cast",
        })
    }
}

/// Layer 0 Reference Floor dispatch for any `Elemwise::Unary`.
pub fn dispatch_unary(
    ctx: &crate::kernels_cuda::Ctx,
    x: crate::kernels_cuda::Tensor,
    y: crate::kernels_cuda::Tensor,
    op: poem_ir::UnaryOp,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        use poem_ir::UnaryOp as U;
        let (Some(mut x_dt), Some(mut y_dt)) = (dtype_tag(x.dtype), dtype_tag(y.dtype)) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.unary",
            });
        };
        let mut op_code: u32 = match op {
            U::Exp => 0,
            U::Log => 1,
            U::Recip => 2,
            U::Sin => 3,
            U::Cos => 4,
            U::Sqrt => 5,
            U::Rsqrt => 6,
            U::Tanh => 7,
            U::Erf => 8,
            U::Floor => 9,
            U::Neg => 10,
            U::Abs => 11,
            U::Sign => 12,
            U::Sigmoid => 13,
            U::Silu => 14,
            U::Gelu { tanh: false } => 15,
            U::Gelu { tanh: true } => 16,
            U::Atan => 17,
        };
        let (mut px, mut py) = (x.ptr, y.ptr);
        let (mut rows, mut cols) = (y.rows, y.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 10] = [
            (&raw mut px).cast(),
            (&raw mut py).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut cols).cast(),
            (&raw mut op_code).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_unary_op",
            u64::from(rows) * u64::from(cols),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        use poem_ir::UnaryOp as U;
        let op_code: u32 = match op {
            U::Exp => 0,
            U::Log => 1,
            U::Recip => 2,
            U::Sin => 3,
            U::Cos => 4,
            U::Sqrt => 5,
            U::Rsqrt => 6,
            U::Tanh => 7,
            U::Erf => 8,
            U::Floor => 9,
            U::Neg => 10,
            U::Abs => 11,
            U::Sign => 12,
            U::Sigmoid => 13,
            U::Silu => 14,
            U::Gelu { tanh: false } => 15,
            U::Gelu { tanh: true } => 16,
            U::Atan => 17,
        };
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::floor_unary(ctx, x, &mut dst, op_code, staged)
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, x, y, op, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.unary",
        })
    }
}

/// Layer 0 Reference Floor dispatch for `Elemwise::Select`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_select(
    ctx: &crate::kernels_cuda::Ctx,
    cond: crate::kernels_cuda::Tensor,
    c_is_weight: bool,
    a: crate::kernels_cuda::Tensor,
    a_is_weight: bool,
    b: crate::kernels_cuda::Tensor,
    b_is_weight: bool,
    y: crate::kernels_cuda::Tensor,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let (Some(mut c_dt), Some(mut a_dt), Some(mut b_dt), Some(mut y_dt)) = (
            dtype_tag(cond.dtype),
            dtype_tag(a.dtype),
            dtype_tag(b.dtype),
            dtype_tag(y.dtype),
        ) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.select",
            });
        };
        let (mut pc, mut pa, mut pb, mut py) = (cond.ptr, a.ptr, b.ptr, y.ptr);
        let (mut cr, mut cc) = floor_operand_shape(cond, c_is_weight);
        let mut cw = u32::from(c_is_weight);
        let (mut ar, mut ac) = floor_operand_shape(a, a_is_weight);
        let mut aw = u32::from(a_is_weight);
        let (mut br, mut bc) = floor_operand_shape(b, b_is_weight);
        let mut bw = u32::from(b_is_weight);
        let (mut yr, mut yc) = (y.rows, y.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 22] = [
            (&raw mut pc).cast(),
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut py).cast(),
            (&raw mut c_dt).cast(),
            (&raw mut a_dt).cast(),
            (&raw mut b_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut cr).cast(),
            (&raw mut cc).cast(),
            (&raw mut cw).cast(),
            (&raw mut ar).cast(),
            (&raw mut ac).cast(),
            (&raw mut aw).cast(),
            (&raw mut br).cast(),
            (&raw mut bc).cast(),
            (&raw mut bw).cast(),
            (&raw mut yr).cast(),
            (&raw mut yc).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_select_op",
            u64::from(yr) * u64::from(yc),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let mut dst = y;
        let (cr, cc) = floor_operand_shape(cond, c_is_weight);
        let (ar, ac) = floor_operand_shape(a, a_is_weight);
        let (br, bc) = floor_operand_shape(b, b_is_weight);
        let cond = crate::kernels_cuda::Tensor::new(cond.ptr, cr, cc, cond.dtype);
        let a = crate::kernels_cuda::Tensor::new(a.ptr, ar, ac, a.dtype);
        let b = crate::kernels_cuda::Tensor::new(b.ptr, br, bc, b.dtype);
        crate::kernels_cuda::elemwise::pointwise::floor_select(
            ctx,
            cond,
            c_is_weight,
            a,
            a_is_weight,
            b,
            b_is_weight,
            &mut dst,
            staged,
        )
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (
            ctx,
            cond,
            c_is_weight,
            a,
            a_is_weight,
            b,
            b_is_weight,
            y,
            staged,
        );
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.select",
        })
    }
}

/// Layer 0 Reference Floor dispatch for `Elemwise::Fill`.
pub fn dispatch_fill(
    ctx: &crate::kernels_cuda::Ctx,
    y: crate::kernels_cuda::Tensor,
    value: f32,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let mut value = value;
        let Some(mut y_dt) = dtype_tag(y.dtype) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.fill",
            });
        };
        let mut py = y.ptr;
        let (mut rows, mut cols) = (y.rows, y.width);
        let (mut pwin, mut fan) = (staged.win, staged.fan);
        let mut params: [*mut core::ffi::c_void; 7] = [
            (&raw mut py).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut cols).cast(),
            (&raw mut value).cast(),
            (&raw mut pwin).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_fill_op",
            u64::from(rows) * u64::from(cols),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::fill(ctx, value, &mut dst, staged)
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, y, value, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.fill",
        })
    }
}

/// Layer 0 Reference Floor dispatch for `Elemwise::Iota`.
pub fn dispatch_iota(
    ctx: &crate::kernels_cuda::Ctx,
    y: crate::kernels_cuda::Tensor,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let Some(mut y_dt) = dtype_tag(y.dtype) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.iota",
            });
        };
        let mut py = y.ptr;
        let (mut rows, mut cols) = (y.rows, y.width);
        let (mut pwin, mut fan) = (staged.win, staged.fan);
        let mut params: [*mut core::ffi::c_void; 6] = [
            (&raw mut py).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut cols).cast(),
            (&raw mut pwin).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_iota_op",
            u64::from(rows) * u64::from(cols),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::iota(ctx, &mut dst, staged)
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, y, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.iota",
        })
    }
}

/// Layer 0 Reference Floor dispatch for `Elemwise::Peer`.
pub fn dispatch_peer(
    ctx: &crate::kernels_cuda::Ctx,
    x: crate::kernels_cuda::Tensor,
    at: crate::kernels_cuda::Tensor,
    y: crate::kernels_cuda::Tensor,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let (Some(mut x_dt), Some(mut at_dt), Some(mut y_dt)) =
            (dtype_tag(x.dtype), dtype_tag(at.dtype), dtype_tag(y.dtype))
        else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.peer",
            });
        };
        let (mut px, mut pat, mut py) = (x.ptr, at.ptr, y.ptr);
        let (mut rows, mut xc, mut yc) = (y.rows, x.width, y.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 12] = [
            (&raw mut px).cast(),
            (&raw mut pat).cast(),
            (&raw mut py).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut at_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut xc).cast(),
            (&raw mut yc).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_peer_op",
            u64::from(rows) * u64::from(yc),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::floor_peer(ctx, x, at, &mut dst, staged)
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, x, at, y, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.peer",
        })
    }
}

/// Layer 0 Reference Floor dispatch for `Elemwise::Reduce` (`Row`, `Head`, `Stride`).
pub fn dispatch_reduce(
    ctx: &crate::kernels_cuda::Ctx,
    x: crate::kernels_cuda::Tensor,
    y: crate::kernels_cuda::Tensor,
    op: poem_ir::ReduceOp,
    axis: poem_ir::ReduceAxis,
    staged: Staged,
) -> Result<(), crate::kernels_cuda::Error> {
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    {
        let (Some(mut x_dt), Some(mut y_dt)) = (dtype_tag(x.dtype), dtype_tag(y.dtype)) else {
            return Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.reduce",
            });
        };
        let (mut axis_kind, mut axis_param): (u32, u32) = match axis {
            poem_ir::ReduceAxis::Row => (0, 0),
            poem_ir::ReduceAxis::Head(d) => (1, d),
            poem_ir::ReduceAxis::Stride(s) => (2, s),
        };
        let mut op_code: u32 = match op {
            poem_ir::ReduceOp::Sum => 0,
            poem_ir::ReduceOp::Max => 1,
            poem_ir::ReduceOp::Min => 2,
        };
        let (mut px, mut py) = (x.ptr, y.ptr);
        let (mut rows, mut xc, mut yc) = (y.rows, x.width, y.width);
        let Staged {
            win: mut pwin,
            mut follows,
            mut fan,
        } = staged;
        let mut params: [*mut core::ffi::c_void; 13] = [
            (&raw mut px).cast(),
            (&raw mut py).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rows).cast(),
            (&raw mut xc).cast(),
            (&raw mut yc).cast(),
            (&raw mut axis_kind).cast(),
            (&raw mut axis_param).cast(),
            (&raw mut op_code).cast(),
            (&raw mut pwin).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        launch_1d(
            ctx,
            "floor_reduce_op",
            u64::from(rows) * u64::from(yc),
            &mut params,
        )
    }
    #[cfg(feature = "rocm")]
    {
        let (axis_kind, axis_param): (u32, u32) = match axis {
            poem_ir::ReduceAxis::Row => (0, 0),
            poem_ir::ReduceAxis::Head(d) => (1, d),
            poem_ir::ReduceAxis::Stride(s) => (2, s),
        };
        let op_code: u32 = match op {
            poem_ir::ReduceOp::Sum => 0,
            poem_ir::ReduceOp::Max => 1,
            poem_ir::ReduceOp::Min => 2,
        };
        let mut dst = y;
        crate::kernels_cuda::elemwise::pointwise::floor_reduce(
            ctx, x, &mut dst, axis_kind, axis_param, op_code, staged,
        )
    }
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        let _ = (ctx, x, y, op, axis, staged);
        Err(crate::kernels_cuda::Error::Unsupported {
            op: "elemwise.reduce",
        })
    }
}

#[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
#[allow(dead_code)]
fn _keep_imports_used() {
    let _ = (HashMap::<String, ()>::new(), OnceLock::<Mutex<()>>::new());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_entries_all_exist_in_cuda_source() {
        for &entry in FLOOR_ENTRIES {
            assert!(
                FLOOR_CUDA_SOURCE.contains(&format!("void {entry}(")),
                "FLOOR_CUDA_SOURCE missing entry `{entry}`"
            );
        }
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn nvrtc_compiles_all_floor_reference_kernels() {
        if !crate::kernels_cuda::jit::nvrtc::nvrtc_is_here() {
            return;
        }
        let unit = crate::jit::compile_nvrtc(
            "backend_cuda_floor.cu",
            FLOOR_CUDA_SOURCE,
            "sm_80",
            &[],
            &[],
            FLOOR_ENTRIES,
        )
        .expect("NVRTC must compile all Layer 0 floor kernels cleanly");
        assert!(!unit.cubin.is_empty());
        for &entry in FLOOR_ENTRIES {
            assert!(
                unit.lowered_names.contains_key(entry),
                "missing lowered symbol for `{entry}`"
            );
        }
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn floor_kernels_pass_gate_b_on_gpu() {
        use cudarc::runtime::sys as rt;
        use std::ffi::c_void;

        if !crate::device::present() {
            return;
        }
        let dev = crate::device::Context::bind(0, None).expect("bind cuda device 0");
        let props = dev.device();
        let major = props.cc_major;
        let minor = 0u32;

        // Helper: bf16 <-> f32 conversion matching IEEE truncation/round-to-nearest.
        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let round = 0x7fffu32 + ((bits >> 16) & 1u32);
            ((bits.wrapping_add(round)) >> 16) as u16
        };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
        let row_cos = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        // 1. Verify `floor_matmul_f32`: Gate B `max_abs <= 1e-5`
        {
            let (m, n, k) = (4u32, 8u32, 16u32);
            let h_a: Vec<f32> = (0..(m * k)).map(|i| ((i as f32) * 0.13).sin()).collect();
            let h_b: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.29).cos()).collect();
            let mut h_c = vec![0.0f32; (m * n) as usize];

            let mut d_a: *mut c_void = std::ptr::null_mut();
            let mut d_b: *mut c_void = std::ptr::null_mut();
            let mut d_c: *mut c_void = std::ptr::null_mut();
            // SAFETY: CUDA device 0 is bound; host slices `h_a`/`h_b` live across the synchronous copies and match the allocated device buffer byte sizes.
            unsafe {
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_a, h_a.len() * 4),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_b, h_b.len() * 4),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_c, h_c.len() * 4),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMemcpy(
                        d_a,
                        h_a.as_ptr().cast(),
                        h_a.len() * 4,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice
                    ),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMemcpy(
                        d_b,
                        h_b.as_ptr().cast(),
                        h_b.len() * 4,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice
                    ),
                    rt::cudaError::cudaSuccess
                );
            }
            let func = floor_func(0, major, minor, "floor_matmul_f32").expect("floor_matmul_f32");
            let mut p_a = d_a as u64;
            let mut p_b = d_b as u64;
            let mut p_c = d_c as u64;
            let (mut mv, mut nv, mut kv) = (m, n, k);
            let mut params: [*mut c_void; 6] = [
                (&raw mut p_a).cast(),
                (&raw mut p_b).cast(),
                (&raw mut p_c).cast(),
                (&raw mut mv).cast(),
                (&raw mut nv).cast(),
                (&raw mut kv).cast(),
            ];
            // SAFETY: `func` is a valid loaded CUfunction for `floor_matmul_f32`; `params` points to live argument storage matching its ABI, and device pointers are freed after synchronizing.
            unsafe {
                assert_eq!(
                    crate::device::dr::cuLaunchKernel(
                        func,
                        n.div_ceil(16),
                        m.div_ceil(16),
                        1,
                        16,
                        16,
                        1,
                        0,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    crate::device::dr::CUresult::CUDA_SUCCESS
                );
                assert_eq!(rt::cudaDeviceSynchronize(), rt::cudaError::cudaSuccess);
                assert_eq!(
                    rt::cudaMemcpy(
                        h_c.as_mut_ptr().cast(),
                        d_c,
                        h_c.len() * 4,
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost
                    ),
                    rt::cudaError::cudaSuccess
                );
                let _ = rt::cudaFree(d_a);
                let _ = rt::cudaFree(d_b);
                let _ = rt::cudaFree(d_c);
            }
            let mut max_abs = 0.0f32;
            for r in 0..m {
                for c in 0..n {
                    let mut ref_v = 0.0f64;
                    for i in 0..k {
                        ref_v += f64::from(h_a[(r * k + i) as usize])
                            * f64::from(h_b[(c * k + i) as usize]);
                    }
                    let diff = (h_c[(r * n + c) as usize] - ref_v as f32).abs();
                    max_abs = max_abs.max(diff);
                }
            }
            assert!(
                max_abs <= 1e-5,
                "Gate B f32 matmul failed: max_abs={max_abs}"
            );
        }

        // 2. Verify `floor_rmsnorm_bf16`: Gate B `min_row_cos >= 0.9995`
        {
            let (rows, width) = (4u32, 64u32);
            let eps = 1e-5f32;
            let h_x: Vec<u16> = (0..(rows * width))
                .map(|i| f32_to_bf16(((i as f32) * 0.17).sin() * 2.0))
                .collect();
            let h_w: Vec<u16> = (0..width)
                .map(|i| f32_to_bf16(0.8 + 0.4 * ((i as f32) * 0.21).cos()))
                .collect();
            let mut h_y = vec![0u16; (rows * width) as usize];

            let mut d_x: *mut c_void = std::ptr::null_mut();
            let mut d_w: *mut c_void = std::ptr::null_mut();
            let mut d_y: *mut c_void = std::ptr::null_mut();
            // SAFETY: CUDA device 0 is bound; host slices `h_x`/`h_w` live across the synchronous copies and match the allocated device buffer byte sizes.
            unsafe {
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_x, h_x.len() * 2),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_w, h_w.len() * 2),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMalloc(&raw mut d_y, h_y.len() * 2),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMemcpy(
                        d_x,
                        h_x.as_ptr().cast(),
                        h_x.len() * 2,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice
                    ),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaMemcpy(
                        d_w,
                        h_w.as_ptr().cast(),
                        h_w.len() * 2,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice
                    ),
                    rt::cudaError::cudaSuccess
                );
            }
            let func =
                floor_func(0, major, minor, "floor_rmsnorm_bf16").expect("floor_rmsnorm_bf16");
            let mut p_x = d_x as u64;
            let mut p_w = d_w as u64;
            let mut p_y = d_y as u64;
            let (mut rv, mut wv, mut ev, mut po) = (rows, width, eps, 0u32);
            let mut params: [*mut c_void; 7] = [
                (&raw mut p_x).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_y).cast(),
                (&raw mut rv).cast(),
                (&raw mut wv).cast(),
                (&raw mut ev).cast(),
                (&raw mut po).cast(),
            ];
            // SAFETY: `func` is a valid loaded CUfunction for `floor_rmsnorm_bf16`; `params` points to live argument storage matching its ABI, and device pointers are freed after synchronizing.
            unsafe {
                assert_eq!(
                    crate::device::dr::cuLaunchKernel(
                        func,
                        rows,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    crate::device::dr::CUresult::CUDA_SUCCESS
                );
                assert_eq!(rt::cudaDeviceSynchronize(), rt::cudaError::cudaSuccess);
                assert_eq!(
                    rt::cudaMemcpy(
                        h_y.as_mut_ptr().cast(),
                        d_y,
                        h_y.len() * 2,
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost
                    ),
                    rt::cudaError::cudaSuccess
                );
                let _ = rt::cudaFree(d_x);
                let _ = rt::cudaFree(d_w);
                let _ = rt::cudaFree(d_y);
            }
            for r in 0..rows as usize {
                let mut ref_row = Vec::with_capacity(width as usize);
                let mut got_row = Vec::with_capacity(width as usize);
                let mut ss = 0.0f64;
                for c in 0..width as usize {
                    let v = f64::from(bf16_to_f32(h_x[r * width as usize + c]));
                    ss += v * v;
                }
                let inv = (ss / f64::from(width) + f64::from(eps)).sqrt().recip();
                for c in 0..width as usize {
                    let v = f64::from(bf16_to_f32(h_x[r * width as usize + c]));
                    let w = f64::from(bf16_to_f32(h_w[c]));
                    ref_row.push((v * inv * w) as f32);
                    got_row.push(bf16_to_f32(h_y[r * width as usize + c]));
                }
                let cos = row_cos(&ref_row, &got_row);
                assert!(
                    cos >= 0.9995,
                    "Gate B bf16 rmsnorm failed row {r}: cos={cos}"
                );
            }
        }
    }

    /// `floor_unary_op`'s arctangent (`UnaryOp::Atan`, op code 17) answers
    /// what the host's `atan` answers, f32 in and out, across its range.
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn floor_unary_atan_matches_the_host_on_gpu() {
        use cudarc::runtime::sys as rt;
        use std::ffi::c_void;

        if !crate::device::present() {
            return;
        }
        let dev = crate::device::Context::bind(0, None).expect("bind cuda device 0");
        let major = dev.device().cc_major;
        let (rows, cols) = (4u32, 64u32);
        let h_x: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32 - 128.0) * 0.37 * if i % 7 == 0 { 40.0 } else { 1.0 })
            .collect();
        let mut h_y = vec![0.0f32; h_x.len()];
        let mut d_x: *mut c_void = std::ptr::null_mut();
        let mut d_y: *mut c_void = std::ptr::null_mut();
        // SAFETY: CUDA device 0 is bound; `h_x` lives across the synchronous copy and matches the allocated device buffer's byte size.
        unsafe {
            assert_eq!(
                rt::cudaMalloc(&raw mut d_x, h_x.len() * 4),
                rt::cudaError::cudaSuccess
            );
            assert_eq!(
                rt::cudaMalloc(&raw mut d_y, h_y.len() * 4),
                rt::cudaError::cudaSuccess
            );
            assert_eq!(
                rt::cudaMemcpy(
                    d_x,
                    h_x.as_ptr().cast(),
                    h_x.len() * 4,
                    rt::cudaMemcpyKind::cudaMemcpyHostToDevice
                ),
                rt::cudaError::cudaSuccess
            );
        }
        let func = floor_func(0, major, 0, "floor_unary_op").expect("floor_unary_op");
        let (mut p_x, mut p_y) = (d_x as u64, d_y as u64);
        let (mut x_dt, mut y_dt) = (0u32, 0u32);
        let (mut rv, mut cv, mut op) = (rows, cols, 17u32);
        // An eager launch: no staged window, its planes cut to its rows.
        let Staged {
            win: mut p_win,
            mut follows,
            mut fan,
        } = Staged::NONE;
        let mut params: [*mut c_void; 10] = [
            (&raw mut p_x).cast(),
            (&raw mut p_y).cast(),
            (&raw mut x_dt).cast(),
            (&raw mut y_dt).cast(),
            (&raw mut rv).cast(),
            (&raw mut cv).cast(),
            (&raw mut op).cast(),
            (&raw mut p_win).cast(),
            (&raw mut follows).cast(),
            (&raw mut fan).cast(),
        ];
        // SAFETY: `func` is the loaded `floor_unary_op`; `params` points to live argument storage matching its ABI, and device pointers are freed after synchronizing.
        unsafe {
            assert_eq!(
                crate::device::dr::cuLaunchKernel(
                    func,
                    (rows * cols).div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                crate::device::dr::CUresult::CUDA_SUCCESS
            );
            assert_eq!(rt::cudaDeviceSynchronize(), rt::cudaError::cudaSuccess);
            assert_eq!(
                rt::cudaMemcpy(
                    h_y.as_mut_ptr().cast(),
                    d_y,
                    h_y.len() * 4,
                    rt::cudaMemcpyKind::cudaMemcpyDeviceToHost
                ),
                rt::cudaError::cudaSuccess
            );
            let _ = rt::cudaFree(d_x);
            let _ = rt::cudaFree(d_y);
        }
        for (&x, &got) in h_x.iter().zip(&h_y) {
            let want = x.atan();
            assert!(
                (got - want).abs() <= 2.0 * f32::EPSILON * want.abs().max(1.0),
                "atan({x}) = {got}, expected {want}"
            );
        }
    }

    /// Regression for Bug C (ROCm `elemwise.fill` and `elemwise.iota`): verify
    /// `floor::dispatch_fill` and `floor::dispatch_iota` dispatch through
    /// `kernels_rocm::elemwise::pointwise` (`elemwise/pointwise.hip`) rather than
    /// returning `Error::Unsupported` for all supported dtypes.
    #[cfg(feature = "rocm")]
    #[test]
    fn rocm_floor_fill_and_iota_dispatch_without_unsupported() {
        let hip_src = include_str!("../../../../kernels/rocm/elemwise/pointwise.hip");
        assert!(
            hip_src.contains("void fill("),
            "pointwise.hip missing `fill`"
        );
        assert!(
            hip_src.contains("void iota("),
            "pointwise.hip missing `iota`"
        );

        crate::sizing::begin();
        // SAFETY: sizing dry-walk (`sizing::active()`) only resolves the unit/symbol.
        let ctx = unsafe { crate::kernels_cuda::jit::Ctx::on(core::ptr::null_mut()) };
        let res: Result<(), String> = (|| {
            for dt in [
                dtype::Dtype::F32,
                dtype::Dtype::Bf16,
                dtype::Dtype::F16,
                dtype::Dtype::I32,
                dtype::Dtype::U32,
                dtype::Dtype::I64,
            ] {
                let t = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
                match dispatch_fill(&ctx, t, 1.0, Staged::NONE) {
                    Ok(()) => {}
                    Err(crate::kernels_cuda::Error::Unsupported { op }) => {
                        return Err(format!(
                            "rocm dispatch_fill({dt:?}) returned Unsupported({op})"
                        ));
                    }
                    Err(crate::kernels_cuda::Error::Backend { detail, .. }) => {
                        assert!(
                            detail.contains("elemwise/pointwise.hip")
                                && detail.contains("::pie::elemwise::fill<"),
                            "unexpected ROCm fill backend error for {dt:?}: {detail}"
                        );
                    }
                    Err(other) => {
                        return Err(format!(
                            "unexpected rocm dispatch_fill({dt:?}) error: {other:?}"
                        ));
                    }
                }
                match dispatch_iota(&ctx, t, Staged::NONE) {
                    Ok(()) => {}
                    Err(crate::kernels_cuda::Error::Unsupported { op }) => {
                        return Err(format!(
                            "rocm dispatch_iota({dt:?}) returned Unsupported({op})"
                        ));
                    }
                    Err(crate::kernels_cuda::Error::Backend { detail, .. }) => {
                        assert!(
                            detail.contains("elemwise/pointwise.hip")
                                && detail.contains("::pie::elemwise::iota<"),
                            "unexpected ROCm iota backend error for {dt:?}: {detail}"
                        );
                    }
                    Err(other) => {
                        return Err(format!(
                            "unexpected rocm dispatch_iota({dt:?}) error: {other:?}"
                        ));
                    }
                }
            }
            Ok(())
        })();
        let _fp = crate::sizing::end();
        res.expect("ROCm floor fill/iota must dispatch through pointwise.hip");
    }

    /// Canonical list of Layer-0 elemwise/gather floor operations that BOTH CUDA
    /// and ROCm must bind without returning `Error::Unsupported`.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    const CANONICAL_FLOOR_OPS: &[&str] = &[
        "elemwise.binary",
        "elemwise.cast",
        "elemwise.fill",
        "elemwise.gelu",
        "elemwise.iota",
        "elemwise.peer",
        "elemwise.reduce",
        "elemwise.select",
        "elemwise.unary",
        "gather.slice",
        "gather.transpose",
    ];

    /// Probe-level parity diff test (Addendum 3 items I & J): exercises EVERY
    /// Layer-0 elemwise/gather floor op on the active backend (`cuda` or `rocm`)
    /// under `sizing::begin()/end()`, collects the exact supported op set, and
    /// asserts zero diff against `CANONICAL_FLOOR_OPS` (plus verifies all
    /// referenced ROCm HIP kernel symbols exist in `pointwise.hip` / `rows.hip`).
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn floor_op_set_matches_canonical_cuda_rocm_parity() {
        #[cfg(feature = "rocm")]
        {
            let pw_src = include_str!("../../../../kernels/rocm/elemwise/pointwise.hip");
            for sym in [
                "void fill(",
                "void iota(",
                "void floor_binary_op(",
                "void floor_cast_op(",
                "void floor_unary_op(",
                "void floor_select_op(",
                "void floor_peer_op(",
                "void floor_reduce_op(",
                "kActGelu",
            ] {
                assert!(
                    pw_src.contains(sym),
                    "kernels/rocm/elemwise/pointwise.hip missing `{sym}`"
                );
            }
            let rows_src = include_str!("../../../../kernels/rocm/gather/rows.hip");
            for sym in ["void select(", "void transpose_row("] {
                assert!(
                    rows_src.contains(sym),
                    "kernels/rocm/gather/rows.hip missing `{sym}`"
                );
            }
        }

        // On CUDA probe/device runs without an active GPU, skip device-side
        // floor module launch; on ROCm probe or CUDA-with-GPU, exercise every
        // dispatcher under `sizing::begin()/end()`.
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        if !crate::device::present() {
            return;
        }
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        let _dev = crate::device::Context::bind(0, None).expect("bind cuda device 0");

        let dtypes = [
            dtype::Dtype::F32,
            dtype::Dtype::Bf16,
            dtype::Dtype::F16,
            dtype::Dtype::I32,
            dtype::Dtype::U32,
            dtype::Dtype::I64,
        ];
        let is_supported = |r: Result<(), crate::kernels_cuda::Error>| -> bool {
            !matches!(r, Err(crate::kernels_cuda::Error::Unsupported { .. }))
        };

        let mut supported = std::collections::BTreeSet::<&'static str>::new();
        crate::sizing::begin();
        // SAFETY: sizing dry-walk (`sizing::active()`) only validates op/dtype
        // dispatch and resolves kernel symbols without launching on a stream.
        let ctx = unsafe { crate::kernels_cuda::jit::Ctx::on(core::ptr::null_mut()) };

        let all_binary = [
            poem_ir::BinaryOp::Add,
            poem_ir::BinaryOp::Sub,
            poem_ir::BinaryOp::Mul,
            poem_ir::BinaryOp::Div,
            poem_ir::BinaryOp::Mod,
            poem_ir::BinaryOp::Max,
            poem_ir::BinaryOp::Min,
            poem_ir::BinaryOp::Pow,
            poem_ir::BinaryOp::Gt,
            poem_ir::BinaryOp::Ge,
            poem_ir::BinaryOp::Eq,
            poem_ir::BinaryOp::Ne,
            poem_ir::BinaryOp::Lt,
            poem_ir::BinaryOp::Le,
        ];
        if dtypes.iter().all(|&dt| {
            let t = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            all_binary.iter().all(|&op| {
                is_supported(dispatch_binary(
                    &ctx,
                    t,
                    false,
                    t,
                    false,
                    t,
                    op,
                    Staged::NONE,
                ))
            })
        }) {
            supported.insert("elemwise.binary");
        }

        if dtypes.iter().all(|&dt| {
            let src = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            let dst = crate::kernels_cuda::Tensor::new(0x2000, 4, 16, dtype::Dtype::F32);
            is_supported(dispatch_cast(&ctx, src, dst, Staged::NONE))
        }) {
            supported.insert("elemwise.cast");
        }

        if dtypes.iter().all(|&dt| {
            let t = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            is_supported(dispatch_fill(&ctx, t, 1.0, Staged::NONE))
        }) {
            supported.insert("elemwise.fill");
        }

        if [dtype::Dtype::Bf16, dtype::Dtype::F16, dtype::Dtype::F32]
            .iter()
            .all(|&dt| {
                let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
                let mut y = crate::kernels_cuda::Tensor::new(0x2000, 4, 16, dt);
                is_supported(crate::kernels_cuda::elemwise::pointwise::gelu(
                    &ctx, x, &mut y,
                ))
            })
        {
            supported.insert("elemwise.gelu");
        }

        if dtypes.iter().all(|&dt| {
            let t = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            is_supported(dispatch_iota(&ctx, t, Staged::NONE))
        }) {
            supported.insert("elemwise.iota");
        }

        if dtypes.iter().all(|&dt| {
            let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            let at = crate::kernels_cuda::Tensor::new(0x2000, 4, 8, dtype::Dtype::I32);
            let y = crate::kernels_cuda::Tensor::new(0x3000, 4, 8, dt);
            is_supported(dispatch_peer(&ctx, x, at, y, Staged::NONE))
        }) {
            supported.insert("elemwise.peer");
        }

        let all_reduce_ops = [
            poem_ir::ReduceOp::Sum,
            poem_ir::ReduceOp::Max,
            poem_ir::ReduceOp::Min,
        ];
        let all_reduce_axes = [
            (poem_ir::ReduceAxis::Row, 1u32),
            (poem_ir::ReduceAxis::Head(4), 4u32),
            (poem_ir::ReduceAxis::Stride(4), 4u32),
        ];
        if dtypes.iter().all(|&dt| {
            let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            all_reduce_ops.iter().all(|&op| {
                all_reduce_axes.iter().all(|&(axis, y_cols)| {
                    let y = crate::kernels_cuda::Tensor::new(0x2000, 4, y_cols, dt);
                    is_supported(dispatch_reduce(&ctx, x, y, op, axis, Staged::NONE))
                })
            })
        }) {
            supported.insert("elemwise.reduce");
        }

        if dtypes.iter().all(|&dt| {
            let c = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dtype::Dtype::I32);
            let a = crate::kernels_cuda::Tensor::new(0x2000, 4, 16, dt);
            let b = crate::kernels_cuda::Tensor::new(0x3000, 4, 16, dt);
            let y = crate::kernels_cuda::Tensor::new(0x4000, 4, 16, dt);
            is_supported(dispatch_select(
                &ctx,
                c,
                false,
                a,
                false,
                b,
                false,
                y,
                Staged::NONE,
            ))
        }) {
            supported.insert("elemwise.select");
        }

        let all_unary = [
            poem_ir::UnaryOp::Exp,
            poem_ir::UnaryOp::Log,
            poem_ir::UnaryOp::Recip,
            poem_ir::UnaryOp::Sin,
            poem_ir::UnaryOp::Cos,
            poem_ir::UnaryOp::Sqrt,
            poem_ir::UnaryOp::Rsqrt,
            poem_ir::UnaryOp::Tanh,
            poem_ir::UnaryOp::Erf,
            poem_ir::UnaryOp::Floor,
            poem_ir::UnaryOp::Neg,
            poem_ir::UnaryOp::Abs,
            poem_ir::UnaryOp::Sign,
            poem_ir::UnaryOp::Sigmoid,
            poem_ir::UnaryOp::Silu,
            poem_ir::UnaryOp::Gelu { tanh: false },
            poem_ir::UnaryOp::Gelu { tanh: true },
            poem_ir::UnaryOp::Atan,
        ];
        if dtypes.iter().all(|&dt| {
            let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
            let y = crate::kernels_cuda::Tensor::new(0x2000, 4, 16, dt);
            all_unary
                .iter()
                .all(|&op| is_supported(dispatch_unary(&ctx, x, y, op, Staged::NONE)))
        }) {
            supported.insert("elemwise.unary");
        }

        if [dtype::Dtype::Bf16, dtype::Dtype::F16, dtype::Dtype::F32]
            .iter()
            .all(|&dt| {
                let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
                let mut y = crate::kernels_cuda::Tensor::new(0x2000, 4, 8, dt);
                is_supported(crate::kernels_cuda::gather::slice(&ctx, x, 4, 8, &mut y))
            })
        {
            supported.insert("gather.slice");
        }

        if [dtype::Dtype::Bf16, dtype::Dtype::F16, dtype::Dtype::F32]
            .iter()
            .all(|&dt| {
                let x = crate::kernels_cuda::Tensor::new(0x1000, 4, 16, dt);
                let mut y = crate::kernels_cuda::Tensor::new(0x2000, 4, 16, dt);
                is_supported(crate::kernels_cuda::gather::transpose(
                    &ctx,
                    x,
                    &[4, 4],
                    &[1, 0],
                    &mut y,
                ))
            })
        {
            supported.insert("gather.transpose");
        }

        let _fp = crate::sizing::end();

        let expected: std::collections::BTreeSet<&'static str> =
            CANONICAL_FLOOR_OPS.iter().copied().collect();
        let missing: Vec<&str> = expected.difference(&supported).copied().collect();
        let extra: Vec<&str> = supported.difference(&expected).copied().collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "Layer-0 floor op set drift on `{}`: missing={missing:?}, extra={extra:?}",
            crate::KERNEL_TARGET
        );
    }
}
