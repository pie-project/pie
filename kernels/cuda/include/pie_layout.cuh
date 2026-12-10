/*
 * Pie CUDA Physical Memory Layout ABI Contract (`kernels/cuda/include/pie_layout.cuh`).
 *
 * Shared contract between `crates/backend-cuda` (host memory allocator, KV pool,
 * window staging, tile packing) and `kernels/cuda/` device kernels.
 * Exact byte sizes and field offsets are verified against Rust `#[repr(C)]`
 * counterparts in `crates/backend-cuda/src/layout_abi.rs`.
 */

#pragma once

#include <cstdint>

#define PIE_LAYOUT_ABI_VERSION 1u

namespace pie {

/* Staged device execution window updated once per fire before graph replay.
 * Size: 16 bytes, alignment: 4 bytes.
 * Layout:
 *   offset  0: live_rows   (uint32_t)
 *   offset  4: row_offset  (uint32_t)
 *   offset  8: lanes       (uint32_t)
 *   offset 12: lane_offset (uint32_t)
 */
struct PieWindow {
    uint32_t live_rows;
    uint32_t row_offset;
    uint32_t lanes;
    uint32_t lane_offset;
};

/* Paged KV slot location (page index + token offset within page).
 * Size: 8 bytes, alignment: 4 bytes.
 */
struct PieKvSlot {
    int32_t page;
    int32_t offset_in_page;
};

/* Fixed/recurrent state-row addressing across segmented chunk pools.
 * Binary-identical to `pie::StateRows` (`prim/state_rows.cuh`).
 * Size: 56 bytes, alignment: 8 bytes.
 * Layout:
 *   offset  0: base       (uint64_t)
 *   offset  8: segs       (const uint64_t*)
 *   offset 16: ids        (const int32_t*)
 *   offset 24: chunk      (int64_t)
 *   offset 32: off        (int64_t)
 *   offset 40: seg_chunks (int32_t)
 *   offset 44: pieces     (int32_t)
 *   offset 48: atoms      (int32_t)
 *   offset 52: pad_       (int32_t)
 */
struct PieStateRows {
    uint64_t base;
    const uint64_t* segs;
    const int32_t* ids;
    int64_t chunk;
    int64_t off;
    int32_t seg_chunks;
    int32_t pieces;
    int32_t atoms;
    int32_t pad_;
};

/* Output landing descriptor for row/contraction skeletons (`prim/store.cuh`).
 * Size: 56 bytes, alignment: 8 bytes.
 * Layout:
 *   offset  0: page        (const int32_t*)
 *   offset  8: slot        (const int32_t*)
 *   offset 16: valid       (const uint8_t*)
 *   offset 24: from        (int32_t)
 *   offset 28: to          (int32_t)
 *   offset 32: page_size   (int32_t)
 *   offset 36: e4m3        (int32_t)
 *   offset 40: scale       (float)
 *   offset 44: head        (int32_t)
 *   offset 48: stride      (int32_t)
 *   offset 52: page_stride (int32_t)
 */
struct PieStore {
    const int32_t* page;
    const int32_t* slot;
    const uint8_t* valid;
    int32_t from;
    int32_t to;
    int32_t page_size;
    int32_t e4m3;
    float scale;
    int32_t head;
    int32_t stride;
    int32_t page_stride;
};

/* Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`) uploaded once
 * per step and shared across `step_prepare` device tile planners and attention
 * kernels.
 * Size: 80 bytes, alignment: 8 bytes.
 * Layout:
 *   offset  0: qo_indptr         (uint64_t -> const uint32_t*)
 *   offset  8: kv_page_indices   (uint64_t -> const uint32_t*)
 *   offset 16: kv_page_indptr    (uint64_t -> const uint32_t*)
 *   offset 24: kv_last_page_lens (uint64_t -> const uint32_t*)
 *   offset 32: kv_len            (uint64_t -> const uint32_t*)
 *   offset 40: mask_indptr       (uint64_t -> const int64_t*)
 *   offset 48: mask_origin       (uint64_t -> const uint32_t*)
 *   offset 56: mask_bits         (uint64_t -> const uint8_t*)
 *   offset 64: num_seqs          (uint32_t)
 *   offset 68: page_size         (uint32_t)
 *   offset 72: max_pages_per_seq (uint32_t)
 *   offset 76: flags             (uint32_t)
 */
struct PieSeqKvMeta {
    uint64_t qo_indptr;
    uint64_t kv_page_indices;
    uint64_t kv_page_indptr;
    uint64_t kv_last_page_lens;
    uint64_t kv_len;
    uint64_t mask_indptr;
    uint64_t mask_origin;
    uint64_t mask_bits;
    uint32_t num_seqs;
    uint32_t page_size;
    uint32_t max_pages_per_seq;
    uint32_t flags;
};

/* Quantized weight tile layout constants (`u4g64` tiled). */
static constexpr uint32_t PIE_U4G64_GROUP_SIZE = 64u;
static constexpr uint32_t PIE_U4G64_CODES_PER_U32 = 8u;
static constexpr uint32_t PIE_U4G64_WORDS_PER_GROUP = 8u;

/* DeepSeek compressed MLA KV row physical layout constants (`prim/kv_rows.cuh`). */
static constexpr uint32_t PIE_DS_MLA_DIM = 512u;
static constexpr uint32_t PIE_DS_MLA_NOPE = 448u;
static constexpr uint32_t PIE_DS_MLA_SCALE_TILE = 64u;
static constexpr uint32_t PIE_DS_MLA_DATA_BYTES = 576u;
static constexpr uint32_t PIE_DS_MLA_SCALE_BYTES = 8u;
static constexpr uint32_t PIE_DS_MLA_ROW_BYTES = 584u;

/* Static size & offset assertions checked by NVRTC / NVCC whenever included. */
static_assert(sizeof(PieWindow) == 16u, "PieWindow size mismatch");
static_assert(sizeof(PieKvSlot) == 8u, "PieKvSlot size mismatch");
static_assert(sizeof(PieStateRows) == 56u, "PieStateRows size mismatch");
static_assert(sizeof(PieStore) == 56u, "PieStore size mismatch");
static_assert(sizeof(PieSeqKvMeta) == 80u, "PieSeqKvMeta size mismatch");

}  // namespace pie
