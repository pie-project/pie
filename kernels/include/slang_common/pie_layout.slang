// Pie Vulkan / WebGPU Physical Memory Layout ABI Contract
// (`kernels/include/slang_common/pie_layout.slang`).
//
// Shared contract between `crates/backend-gpu` (`backend-vulkan`, `backend-wgpu`)
// and `kernels/vulkan/` + `kernels/wgpu/` Slang shaders.
// Verified against `crates/backend-gpu/src/layout_abi.rs`.

#pragma once

static const uint PIE_LAYOUT_ABI_VERSION = 1u;

// Maximum pool segments bound simultaneously (4 on Vulkan/desktop, 1 on strict
// 8-storage-buffer WebGPU adapters via `PIE_POOL_SEG_COUNT=1`).
static const uint PIE_GPU_MAX_POOL_SEGMENTS = 4u;

// Staged execution window passed via push constants / uniform block.
// Size: 16 bytes, alignment: 4 bytes.
struct PieWindow {
    uint live_rows;
    uint row_offset;
    uint lanes;
    uint lane_offset;
};

// Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`) using u32
// word offsets into a single packed metadata storage buffer (preserving the
// WebGPU 8-storage-buffer binding budget).
// Size: 32 bytes, alignment: 4 bytes.
struct PieSeqKvMeta {
    uint qo_indptr_off;
    uint page_indices_off;
    uint page_indptr_off;
    uint last_page_lens_off;
    uint num_seqs;
    uint page_size;
    uint window_len;
    uint flags;
};

// Sliding-ring KV page descriptor for `backend-gpu` windowed attention.
// Size: 32 bytes, alignment: 4 bytes.
struct PieKvRingMeta {
    uint seg_words;
    uint k_origin;
    uint v_origin;
    uint page_stride_words;
    uint page_size;
    uint ring_capacity;
    uint window_len;
    uint flags;
};
