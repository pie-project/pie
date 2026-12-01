#pragma once

#include <cstddef>
#include <cstdint>

namespace pie::attn::fa2 {

__host__ __device__ __forceinline__ size_t pie_align16(size_t n) {
    return (n + 15u) & ~static_cast<size_t>(15u);
}

// Fixed 32-byte header written at offset 0 of `STEP_PLAN` by `pie_fa2_decode_prepare`.
struct PieFa2DecodePlan {
    int32_t new_batch_size;
    int32_t kv_chunk_size_tokens;
    uint32_t partition_kv;
    uint32_t num_seqs;
    uint32_t lane_offset;
    uint32_t row_offset;
    uint32_t padded_batch_size;
    uint32_t max_lanes;
};
static_assert(sizeof(PieFa2DecodePlan) == 32u, "PieFa2DecodePlan size");

// Fixed 32-byte header written at offset 0 of `STEP_PLAN` by `pie_fa2_prefill_prepare`.
struct PieFa2PrefillPlan {
    int32_t new_batch_size;
    int32_t kv_chunk_size_tokens;
    uint32_t total_num_rows;
    uint32_t partition_kv;
    uint32_t lane_offset;
    uint32_t num_seqs;
    uint32_t row_offset;
    uint32_t padded_batch_size;
};
static_assert(sizeof(PieFa2PrefillPlan) == 32u, "PieFa2PrefillPlan size");

// Decode `STEP_PLAN` fixed-offset array accessors:
//   [0..32)                    PieFa2DecodePlan
//   [off_req..)                int32_t request_indices[padded_batch_size]
//   [off_kvt..)                int32_t kv_tile_indices[padded_batch_size]
//   [off_oind..)               int32_t o_indptr[max_lanes + 1]
//   [off_bvm..)                bool    block_valid_mask[padded_batch_size]
__host__ __device__ __forceinline__ size_t pie_fa2_decode_off_req() {
    return sizeof(PieFa2DecodePlan);
}
__host__ __device__ __forceinline__ size_t pie_fa2_decode_off_kvt(uint32_t padded_batch_size) {
    return pie_align16(pie_fa2_decode_off_req() + static_cast<size_t>(padded_batch_size) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_decode_off_oind(uint32_t padded_batch_size) {
    return pie_align16(pie_fa2_decode_off_kvt(padded_batch_size) +
                       static_cast<size_t>(padded_batch_size) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_decode_off_bvm(uint32_t padded_batch_size,
                                                                  uint32_t max_lanes) {
    return pie_align16(pie_fa2_decode_off_oind(padded_batch_size) +
                       static_cast<size_t>(max_lanes + 1u) * 4u);
}

__device__ __forceinline__ int32_t* pie_fa2_decode_request_indices(void* slab) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) + pie_fa2_decode_off_req());
}
__device__ __forceinline__ const int32_t* pie_fa2_decode_request_indices(const void* slab) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_decode_off_req());
}
__device__ __forceinline__ int32_t* pie_fa2_decode_kv_tile_indices(void* slab,
                                                                   uint32_t padded_batch_size) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_decode_off_kvt(padded_batch_size));
}
__device__ __forceinline__ const int32_t* pie_fa2_decode_kv_tile_indices(
    const void* slab, uint32_t padded_batch_size) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_decode_off_kvt(padded_batch_size));
}
__device__ __forceinline__ int32_t* pie_fa2_decode_o_indptr(void* slab,
                                                            uint32_t padded_batch_size) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_decode_off_oind(padded_batch_size));
}
__device__ __forceinline__ const int32_t* pie_fa2_decode_o_indptr(const void* slab,
                                                                  uint32_t padded_batch_size) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_decode_off_oind(padded_batch_size));
}
__device__ __forceinline__ bool* pie_fa2_decode_block_valid_mask(void* slab,
                                                                 uint32_t padded_batch_size,
                                                                 uint32_t max_lanes) {
    return reinterpret_cast<bool*>(reinterpret_cast<uint8_t*>(slab) +
                                   pie_fa2_decode_off_bvm(padded_batch_size, max_lanes));
}
__device__ __forceinline__ const bool* pie_fa2_decode_block_valid_mask(const void* slab,
                                                                       uint32_t padded_batch_size,
                                                                       uint32_t max_lanes) {
    return reinterpret_cast<const bool*>(reinterpret_cast<const uint8_t*>(slab) +
                                         pie_fa2_decode_off_bvm(padded_batch_size, max_lanes));
}

// Prefill `STEP_PLAN` fixed-offset array accessors:
//   [0..32)                    PieFa2PrefillPlan
//   [off_req..)                int32_t request_indices[padded_batch_size]
//   [off_qot..)                int32_t qo_tile_indices[padded_batch_size]
//   [off_kvt..)                int32_t kv_tile_indices[padded_batch_size]
//   [off_oind..)               int32_t o_indptr_local[max_lanes + 1]
//   [off_mind..)               int32_t merge_indptr[max_rows + 1]
//   [off_bvm..)                bool    block_valid_mask[padded_batch_size]
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_req() {
    return sizeof(PieFa2PrefillPlan);
}
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_qot(uint32_t padded_batch_size) {
    return pie_align16(pie_fa2_prefill_off_req() + static_cast<size_t>(padded_batch_size) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_kvt(uint32_t padded_batch_size) {
    return pie_align16(pie_fa2_prefill_off_qot(padded_batch_size) +
                       static_cast<size_t>(padded_batch_size) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_oind(uint32_t padded_batch_size) {
    return pie_align16(pie_fa2_prefill_off_kvt(padded_batch_size) +
                       static_cast<size_t>(padded_batch_size) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_mind(uint32_t padded_batch_size,
                                                                    uint32_t max_lanes) {
    return pie_align16(pie_fa2_prefill_off_oind(padded_batch_size) +
                       static_cast<size_t>(max_lanes + 1u) * 4u);
}
__host__ __device__ __forceinline__ size_t pie_fa2_prefill_off_bvm(uint32_t padded_batch_size,
                                                                   uint32_t max_lanes,
                                                                   uint32_t max_rows) {
    return pie_align16(pie_fa2_prefill_off_mind(padded_batch_size, max_lanes) +
                       static_cast<size_t>(max_rows + 1u) * 4u);
}

__device__ __forceinline__ int32_t* pie_fa2_prefill_request_indices(void* slab) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) + pie_fa2_prefill_off_req());
}
__device__ __forceinline__ const int32_t* pie_fa2_prefill_request_indices(const void* slab) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_prefill_off_req());
}
__device__ __forceinline__ int32_t* pie_fa2_prefill_qo_tile_indices(void* slab,
                                                                    uint32_t padded_batch_size) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_prefill_off_qot(padded_batch_size));
}
__device__ __forceinline__ const int32_t* pie_fa2_prefill_qo_tile_indices(
    const void* slab, uint32_t padded_batch_size) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_prefill_off_qot(padded_batch_size));
}
__device__ __forceinline__ int32_t* pie_fa2_prefill_kv_tile_indices(void* slab,
                                                                    uint32_t padded_batch_size) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_prefill_off_kvt(padded_batch_size));
}
__device__ __forceinline__ const int32_t* pie_fa2_prefill_kv_tile_indices(
    const void* slab, uint32_t padded_batch_size) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_prefill_off_kvt(padded_batch_size));
}
__device__ __forceinline__ int32_t* pie_fa2_prefill_o_indptr(void* slab,
                                                             uint32_t padded_batch_size) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_prefill_off_oind(padded_batch_size));
}
__device__ __forceinline__ const int32_t* pie_fa2_prefill_o_indptr(const void* slab,
                                                                   uint32_t padded_batch_size) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_prefill_off_oind(padded_batch_size));
}
__device__ __forceinline__ int32_t* pie_fa2_prefill_merge_indptr(void* slab,
                                                                 uint32_t padded_batch_size,
                                                                 uint32_t max_lanes) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slab) +
                                      pie_fa2_prefill_off_mind(padded_batch_size, max_lanes));
}
__device__ __forceinline__ const int32_t* pie_fa2_prefill_merge_indptr(const void* slab,
                                                                       uint32_t padded_batch_size,
                                                                       uint32_t max_lanes) {
    return reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(slab) +
                                            pie_fa2_prefill_off_mind(padded_batch_size, max_lanes));
}
__device__ __forceinline__ bool* pie_fa2_prefill_block_valid_mask(void* slab,
                                                                  uint32_t padded_batch_size,
                                                                  uint32_t max_lanes,
                                                                  uint32_t max_rows) {
    return reinterpret_cast<bool*>(
        reinterpret_cast<uint8_t*>(slab) +
        pie_fa2_prefill_off_bvm(padded_batch_size, max_lanes, max_rows));
}
__device__ __forceinline__ const bool* pie_fa2_prefill_block_valid_mask(
    const void* slab, uint32_t padded_batch_size, uint32_t max_lanes, uint32_t max_rows) {
    return reinterpret_cast<const bool*>(
        reinterpret_cast<const uint8_t*>(slab) +
        pie_fa2_prefill_off_bvm(padded_batch_size, max_lanes, max_rows));
}

// Split-KV `SCRATCH` offset of `tmp_s` (f32) after `tmp_v` (bf16[partial_rows_cap * num_qo_heads * head_dim]).
__host__ __device__ __forceinline__ size_t pie_fa2_tmp_s_offset(uint32_t partial_rows_cap,
                                                                uint32_t num_qo_heads,
                                                                uint32_t head_dim) {
    return pie_align16(static_cast<size_t>(partial_rows_cap) * static_cast<size_t>(num_qo_heads) *
                       static_cast<size_t>(head_dim) * 2u);
}

}  // namespace pie::attn::fa2
