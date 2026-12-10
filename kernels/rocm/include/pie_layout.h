/*
 * Pie ROCm/HIP Physical Memory Layout ABI Contract (`kernels/rocm/include/pie_layout.h`).
 *
 * Binary-identical to `kernels/cuda/include/pie_layout.cuh` and verified
 * against `crates/backend-cuda/src/layout_abi.rs`.
 */

#pragma once

#include <stdint.h>

#define PIE_LAYOUT_ABI_VERSION 1u

#ifdef __cplusplus
namespace pie {
#endif

struct PieWindow {
    uint32_t live_rows;
    uint32_t row_offset;
    uint32_t lanes;
    uint32_t lane_offset;
};

struct PieKvSlot {
    int32_t page;
    int32_t offset_in_page;
};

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

#ifdef __cplusplus
static_assert(sizeof(PieWindow) == 16u, "PieWindow size mismatch");
static_assert(sizeof(PieKvSlot) == 8u, "PieKvSlot size mismatch");
static_assert(sizeof(PieStateRows) == 56u, "PieStateRows size mismatch");
static_assert(sizeof(PieStore) == 56u, "PieStore size mismatch");
static_assert(sizeof(PieSeqKvMeta) == 80u, "PieSeqKvMeta size mismatch");
}  // namespace pie
#endif
