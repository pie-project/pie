/*
 * Pie Metal Physical Memory Layout ABI Contract (`kernels/metal/include/pie_layout.h`).
 *
 * Shared contract between `crates/backend-metal` (KV pool, q8 KV pages,
 * multi-buffer pool split function constants, window staging) and
 * `kernels/metal/` `.metal` shaders.
 * Verified against `crates/backend-metal/src/layout_abi.rs`.
 */

#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef ulong pie_u64;
typedef uint  pie_u32;
typedef int   pie_i32;
#else
#include <stdint.h>
typedef uint64_t pie_u64;
typedef uint32_t pie_u32;
typedef int32_t  pie_i32;
#endif

#define PIE_LAYOUT_ABI_VERSION 1u

/* Metal KV page layout descriptor (`prim/kv_page.h`).
 * Size: 32 bytes, alignment: 8 bytes.
 */
struct PieKvLayout {
    pie_u64 k_page;
    pie_u64 v_page;
    pie_u64 k_offset;
    pie_u64 v_offset;
};

/* Staged device execution window (`PieWindow`).
 * Size: 16 bytes, alignment: 4 bytes.
 */
struct PieWindow {
    pie_u32 live_rows;
    pie_u32 row_offset;
    pie_u32 lanes;
    pie_u32 lane_offset;
};

/* Unified per-step sequence KV metadata buffer (`SeqKvMetaBuf`).
 * Size: 80 bytes, alignment: 8 bytes.
 */
struct PieSeqKvMeta {
    pie_u64 qo_indptr;
    pie_u64 kv_page_indices;
    pie_u64 kv_page_indptr;
    pie_u64 kv_last_page_lens;
    pie_u64 kv_len;
    pie_u64 mask_indptr;
    pie_u64 mask_origin;
    pie_u64 mask_bits;
    pie_u32 num_seqs;
    pie_u32 page_size;
    pie_u32 max_pages_per_seq;
    pie_u32 flags;
};

/* Reserved Metal `[[function_constant(n)]]` indices for KV pool layout. */
#define PIE_METAL_FC_K_PAGE       0u
#define PIE_METAL_FC_V_PAGE       1u
#define PIE_METAL_FC_POOL_SPLIT   2u
#define PIE_METAL_FC_PART_SHIFT   3u
#define PIE_METAL_FC_PART_TABLE   4u
#define PIE_METAL_FC_PART_BASE    5u
#define PIE_METAL_FC_SLOT_SPLIT   6u
#define PIE_METAL_FC_SLOT_SHIFT   7u
#define PIE_METAL_FC_CHUNK_BYTES  8u
#define PIE_METAL_FC_PART_1       9u
#define PIE_METAL_FC_PART_2       10u
#define PIE_METAL_FC_PART_3       11u

/* Metal q8 KV page quantization group size. */
#define PIE_METAL_KV_Q8_GROUP     32u

#ifdef __cplusplus
static_assert(sizeof(PieKvLayout) == 32u, "PieKvLayout size mismatch");
static_assert(sizeof(PieWindow) == 16u, "PieWindow size mismatch");
static_assert(sizeof(PieSeqKvMeta) == 80u, "PieSeqKvMeta size mismatch");
#endif
