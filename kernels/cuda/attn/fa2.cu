#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include "pie_layout.cuh"
#include "prim/device.cuh"
#include "attn/fa2/cascade.cuh"
#include "attn/fa2/decode.cuh"
#include "attn/fa2/default_decode_params.cuh"
#include "attn/fa2/default_prefill_params.cuh"
#include "attn/fa2/mask.cuh"
#include "attn/fa2/plan_abi.cuh"
#include "attn/fa2/prefill.cuh"
#include "attn/fa2/variants.cuh"

namespace pie::attn {

using f32 = float;

namespace fa2 {

using DTypeQ = __nv_bfloat16;
using DTypeKV = __nv_bfloat16;
using DTypeO = __nv_bfloat16;
using IdType = std::int32_t;

inline constexpr auto POS_ENC = ::pie::attn::fa2::PosEncodingMode::kNone;

using VariantWindow = ::pie::attn::fa2::DefaultAttention<false, true, false, false>;

using VariantWindowSoftcap = ::pie::attn::fa2::DefaultAttention<false, true, true, false>;

using VariantFull = ::pie::attn::fa2::DefaultAttention<false, false, false, false>;

using VariantFullSoftcap = ::pie::attn::fa2::DefaultAttention<false, false, true, false>;

using VariantCustom = ::pie::attn::fa2::DefaultAttention<true, true, false, false>;

using VariantCustomSoftcap = ::pie::attn::fa2::DefaultAttention<true, true, true, false>;

// PIE: a decode variant reading each request's mask as data, over the plain
// arm `Base` it would run unmasked: a request's word (`maybe_mask_origin`)
// puts its boundary past every key where it states none, so it reads no bit
// and loads no offset; past its boundary key j is read where bit
// `j - origin` of its row is set (`variants.cuh`'s layout, one query row).
template <class Base>
struct MaskData : Base {
    const std::uint8_t* masks = nullptr;
    const std::int64_t* offset = nullptr;
    std::uint32_t origin = 0x7fffffffu;

    // The word's one load issues here and is first read at a key's mask,
    // after the key tiles' loads; the offset is read only by a key past the
    // boundary.
    template <typename Params>
    __device__ __host__ MaskData(const Params& params, uint32_t batch_idx, uint8_t* smem_ptr)
        : Base(params, batch_idx, smem_ptr) {
        origin = params.maybe_mask_origin[batch_idx] & 0x7fffffffu;
        masks = params.maybe_custom_mask;
        offset = params.maybe_mask_indptr + batch_idx;
    }

    REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
        bool keep =
            Base::template LogitsMask<Params>(params, batch_idx, qo_idx, kv_idx, qo_head_idx,
                                              kv_head_idx);
        if (kv_idx >= origin) {
            const std::uint32_t at = kv_idx - origin;
            keep = keep && ((masks[*offset + (at >> 3)] >> (at & 7)) & 1) != 0;
        }
        return keep;
    })
};

using MaskedFull = MaskData<VariantFull>;
using MaskedWindow = MaskData<VariantWindow>;
using MaskedWindowSoftcap = MaskData<VariantWindowSoftcap>;

using DecodeParams = ::pie::attn::fa2::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
using PrefillParams = ::pie::attn::fa2::BatchPrefillPagedParams<DTypeQ, DTypeKV, DTypeO, IdType>;

// An e4m3 pool's (vLLM's `fp8` KV, a unit scale): its pages read as they
// are, the queries bf16.
using DTypeKV8 = __nv_fp8_e4m3;
using DecodeParams8 = ::pie::attn::fa2::BatchDecodeParams<DTypeQ, DTypeKV8, DTypeO, IdType>;
using PrefillParams8 = ::pie::attn::fa2::BatchPrefillPagedParams<DTypeQ, DTypeKV8, DTypeO, IdType>;

template <typename Base>
struct RelBiasParams : Base {
    const float* rel_bias = nullptr;
    std::uint32_t rel_extent = 0;
    std::uint32_t rel_heads = 0;
    std::uint32_t log_floor = 0;
    float log_alpha = 0.f;
};

template <bool use_sliding_window>
struct VariantRelBias
    : ::pie::attn::fa2::DefaultAttention<false, use_sliding_window, false, false> {
    using Base = ::pie::attn::fa2::DefaultAttention<false, use_sliding_window, false, false>;

    const float* bias_rows = nullptr;
    std::uint32_t extent = 0;
    std::uint32_t heads = 0;
    float scale = 1.f;
    std::uint32_t log_floor = 0;
    float log_alpha = 0.f;

    template <typename Params>
    __device__ __host__ VariantRelBias(
        const Params& params, uint32_t batch_idx, uint8_t* smem_ptr)
        : Base(params, batch_idx, smem_ptr) {
        this->sm_scale_log2 = ::pie::attn::fa2::math::log2e;
        scale = params.sm_scale;
        extent = params.rel_extent;
        heads = params.rel_heads;
        log_floor = params.log_floor;
        log_alpha = params.log_alpha;
        bias_rows = params.rel_bias +
                    static_cast<std::size_t>(params.q_indptr[batch_idx]) * heads * extent;
    }

    REGISTER_LOGITS_TRANSFORM(
        params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
            float out = static_cast<float>(logits) * scale;
            if (qo_idx < this->qo_len && kv_idx < this->kv_len) {
                const int d = static_cast<int>(this->kv_len) - static_cast<int>(this->qo_len) +
                              static_cast<int>(qo_idx) - static_cast<int>(kv_idx);
                if (d >= 0 && d < static_cast<int>(extent)) {
                    out += bias_rows[(static_cast<std::size_t>(qo_idx) * heads + qo_head_idx) *
                                         extent +
                                     static_cast<std::size_t>(d)];
                }
                if (log_alpha != 0.f && log_floor != 0) {

                    const float n = static_cast<float>(this->kv_len - this->qo_len + qo_idx + 1);
                    const float ratio = n / static_cast<float>(log_floor);
                    if (ratio > 1.f) out *= 1.f + log_alpha * __logf(ratio);
                }
            }
            return static_cast<T>(out);
        })
};

using VariantRelBiasFull = VariantRelBias<false>;
using VariantRelBiasWindow = VariantRelBias<true>;
using DecodeRelParams = RelBiasParams<DecodeParams>;
using PrefillRelParams = RelBiasParams<PrefillParams>;
using DecodeRelParams8 = RelBiasParams<DecodeParams8>;
using PrefillRelParams8 = RelBiasParams<PrefillParams8>;

template <::pie::attn::fa2::MaskMode MASK, std::uint32_t CTA_TILE_Q, std::uint32_t NUM_MMA_Q,
          std::uint32_t NUM_MMA_KV, std::uint32_t NUM_MMA_D_QK, std::uint32_t NUM_MMA_D_VO,
          std::uint32_t NUM_WARPS_Q, std::uint32_t NUM_WARPS_KV, class Variant,
          class Params = PrefillParams, class KV = DTypeKV>
using PagedTraits =
    ::pie::attn::fa2::KernelTraits<MASK, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, NUM_MMA_D_QK, NUM_MMA_D_VO,
                              NUM_WARPS_Q, NUM_WARPS_KV, POS_ENC, DTypeQ, KV, DTypeO, float,
                              IdType, Variant>;

template <class KTraits>
__device__ unsigned smem_bytes_paged =
    static_cast<unsigned>(sizeof(typename KTraits::SharedStoragePaged));

using RaggedParams = ::pie::attn::fa2::BatchPrefillRaggedParams<DTypeQ, DTypeKV, DTypeO, IdType>;

static_assert(sizeof(RaggedParams) == 312,
              "fa2_abi::PrefillRaggedParams mirrors a 312-byte BatchPrefillRaggedParams");
static_assert(alignof(RaggedParams) == 8,
              "fa2_abi::PrefillRaggedParams mirrors an 8-byte-aligned BatchPrefillRaggedParams");

// A ragged attention over f16 rows, as torch's half attention reads them
// (`scaled_dot_product_attention`'s flash kernel on `at::Half`): the scores
// summed and softmaxed in f32, the probabilities taken to f16 for the value
// product, which sums in f32, and each output rounded to f16 once.
template <::pie::attn::fa2::MaskMode MASK, std::uint32_t CTA_TILE_Q, std::uint32_t NUM_MMA_Q,
          std::uint32_t NUM_MMA_KV, std::uint32_t NUM_MMA_D_QK, std::uint32_t NUM_MMA_D_VO,
          std::uint32_t NUM_WARPS_Q, std::uint32_t NUM_WARPS_KV, class Variant>
using HalfTraits =
    ::pie::attn::fa2::KernelTraits<MASK, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, NUM_MMA_D_QK, NUM_MMA_D_VO,
                              NUM_WARPS_Q, NUM_WARPS_KV, POS_ENC, __half, __half, __half, float,
                              IdType, Variant>;

using RaggedHalfParams = ::pie::attn::fa2::BatchPrefillRaggedParams<__half, __half, __half, IdType>;

static_assert(sizeof(RaggedHalfParams) == sizeof(RaggedParams),
              "an f16 ragged attention's parameters are a bf16 one's");

struct RaggedBiasParams : RaggedParams {
    const float* bias = nullptr;
    std::uint32_t max_len = 0;
    // `[query rows, query heads]`, each what its row's biases are times; or none.
    const float* gate = nullptr;
};

static_assert(sizeof(RaggedBiasParams) == 336,
              "fa2_abi::PrefillRaggedBiasParams mirrors a 336-byte RaggedBiasParams");

struct RelativeBias : VariantFull {
    const float* bias = nullptr;

    // The group's first query row's gates.
    const float* gate = nullptr;

    std::uint32_t span = 1;

    std::uint32_t centre = 0;

    template <typename Params>
    __device__ __host__ RelativeBias(
        const Params& params, uint32_t batch_idx, uint8_t* smem_ptr)
        : VariantFull(params, batch_idx, smem_ptr) {
        bias = params.bias;
        if (params.gate != nullptr) {
            gate = params.gate + static_cast<std::size_t>(params.q_indptr[batch_idx]) *
                                     params.num_qo_heads;
        }
        centre = params.max_len - 1;
        span = 2 * params.max_len - 1;
        sm_scale_log2 = ::pie::attn::fa2::math::log2e;
    }

    REGISTER_LOGITS_TRANSFORM(
        params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {

            const long long d = static_cast<long long>(kv_idx) -
                                static_cast<long long>(qo_idx) +
                                static_cast<long long>(centre);
            const std::uint32_t at =
                d < 0 ? 0u
                      : (d >= static_cast<long long>(span) ? span - 1
                                                           : static_cast<std::uint32_t>(d));
            float b = bias[static_cast<std::size_t>(qo_head_idx) * span + at];
            if (gate != nullptr) {
                b *= gate[static_cast<std::size_t>(qo_idx) * params.num_qo_heads + qo_head_idx];
            }
            return static_cast<T>(static_cast<float>(logits) * params.sm_scale + b);
        })
};

// ---------------------------------------------------------------------------
// Tier-1 `.poem` 1-CTA GPU `step_prepare` planners + thin flat-arg adapters
// calling the untouched `BatchDecodeWithPagedKVCacheDevice` and
// `BatchPrefillWithPagedKVCacheDevice` Tensor Core MMA bodies.
// ---------------------------------------------------------------------------

template <PosEncodingMode POS_ENCODING_MODE, uint32_t num_stages_smem, uint32_t tile_size_per_bdx,
          uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t bdz, typename AttentionVariant,
          typename Params>
__global__ void pie_fa2_decode_paged(
    const typename Params::DTypeQ* __restrict__ q,
    const typename Params::DTypeKV* __restrict__ k_data,
    const typename Params::DTypeKV* __restrict__ v_data,
    const ::pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    void* __restrict__ scratch,
    typename Params::DTypeO* __restrict__ out,
    float* __restrict__ lse,
    uint32_t padded_batch_size,
    uint32_t max_lanes,
    uint32_t num_qo_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t kv_stride_page,
    int32_t window_left,
    float sm_scale,
    float softcap,
    uint32_t has_mask) {
    extern __shared__ uint8_t smem[];
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; launch dependents only at tail so persistent merge /
    // o_proj CTAs do not contend for SMs while attention waves are active.
    pie::pdl_wait();
    const auto* hdr = reinterpret_cast<const PieFa2DecodePlan*>(step_plan_slab);
    const bool split = hdr->partition_kv != 0u;
    const uint32_t page_size = meta->page_size > 0u ? meta->page_size : 16u;
    const bool hnd = (meta->flags & 1u) != 0u;
    const uint32_t stride_page =
        kv_stride_page > 0u ? kv_stride_page : (page_size * num_kv_heads * head_dim);
    const uint32_t stride_n = hnd ? head_dim : (num_kv_heads * head_dim);
    const uint32_t stride_h = hnd ? (page_size * head_dim) : head_dim;
    const float eff_scale = (sm_scale > 0.0f) ? sm_scale : rsqrtf(static_cast<float>(head_dim));

    using DTypeQ_ = typename Params::DTypeQ;
    using DTypeKV_ = typename Params::DTypeKV;
    using DTypeO_ = typename Params::DTypeO;
    using IdType_ = typename Params::IdType;

    Params params;
    params.q = const_cast<DTypeQ_*>(q);
    params.q_rope_offset = nullptr;
    params.paged_kv.page_size = uint_fastdiv(page_size);
    params.paged_kv.num_heads = num_kv_heads;
    params.paged_kv.head_dim = head_dim;
    params.paged_kv.batch_size = hdr->lane_offset + hdr->num_seqs;
    params.paged_kv.stride_page = stride_page;
    params.paged_kv.stride_n = stride_n;
    params.paged_kv.stride_h = stride_h;
    params.paged_kv.k_data = const_cast<DTypeKV_*>(k_data);
    params.paged_kv.v_data = const_cast<DTypeKV_*>(v_data);
    params.paged_kv.indices = reinterpret_cast<IdType_*>(meta->kv_page_indices);
    params.paged_kv.indptr = reinterpret_cast<IdType_*>(meta->kv_page_indptr);
    params.paged_kv.last_page_len = reinterpret_cast<IdType_*>(meta->kv_last_page_lens);
    params.paged_kv.rope_pos_offset = nullptr;

    if (split) {
        params.o = reinterpret_cast<DTypeO_*>(scratch);
        params.lse = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(scratch) +
            pie_fa2_tmp_s_offset(padded_batch_size, num_qo_heads, head_dim));
    } else {
        const size_t row_off = static_cast<size_t>(hdr->row_offset);
        params.o = out + row_off * static_cast<size_t>(num_qo_heads) * head_dim;
        params.lse = lse != nullptr ? (lse + row_off * static_cast<size_t>(num_qo_heads)) : nullptr;
    }
    params.maybe_alibi_slopes = nullptr;
    params.padded_batch_size = padded_batch_size;
    params.num_qo_heads = num_qo_heads;
    params.q_stride_n = static_cast<IdType_>(num_qo_heads * head_dim);
    params.q_stride_h = static_cast<IdType_>(head_dim);
    params.window_left = window_left;
    params.logits_soft_cap = softcap;
    params.sm_scale = eff_scale;
    params.rope_rcp_scale = 1.0f;
    params.rope_rcp_theta = 1.0f;

    params.request_indices =
        const_cast<IdType_*>(pie_fa2_decode_request_indices(step_plan_slab));
    params.kv_tile_indices =
        const_cast<IdType_*>(pie_fa2_decode_kv_tile_indices(step_plan_slab, padded_batch_size));
    params.o_indptr =
        const_cast<IdType_*>(pie_fa2_decode_o_indptr(step_plan_slab, padded_batch_size));
    params.kv_chunk_size_ptr = const_cast<IdType_*>(&hdr->kv_chunk_size_tokens);
    params.block_valid_mask = const_cast<bool*>(
        pie_fa2_decode_block_valid_mask(step_plan_slab, padded_batch_size, max_lanes));
    params.partition_kv = split;
    params.q_indptr = reinterpret_cast<IdType_*>(meta->qo_indptr);
    if (has_mask != 0u) {
        params.maybe_custom_mask = reinterpret_cast<uint8_t*>(meta->mask_bits);
        params.maybe_mask_indptr = reinterpret_cast<int64_t*>(meta->mask_indptr);
        params.maybe_mask_origin = reinterpret_cast<uint32_t*>(meta->mask_origin);
    } else {
        params.maybe_custom_mask = nullptr;
        params.maybe_mask_indptr = nullptr;
        params.maybe_mask_origin = nullptr;
    }

    BatchDecodeWithPagedKVCacheDevice<POS_ENCODING_MODE, num_stages_smem, tile_size_per_bdx,
                                      vec_size, bdx, bdy, bdz, AttentionVariant>(params, smem);
    pie::pdl_launch();
}

template <typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void pie_fa2_prefill_paged(
    const typename Params::DTypeQ* __restrict__ q,
    const typename Params::DTypeKV* __restrict__ k_data,
    const typename Params::DTypeKV* __restrict__ v_data,
    const ::pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    void* __restrict__ scratch,
    typename Params::DTypeO* __restrict__ out,
    float* __restrict__ lse,
    const typename Params::DTypeO* __restrict__ sinks,
    uint32_t padded_batch_size,
    uint32_t max_lanes,
    uint32_t max_rows,
    uint32_t partial_rows_cap,
    uint32_t num_qo_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t kv_stride_page,
    int32_t window_left,
    float sm_scale,
    float softcap,
    const int32_t* __restrict__ ceiling) {
    extern __shared__ uint8_t smem[];
    auto& smem_storage = reinterpret_cast<typename KTraits::SharedStoragePaged&>(smem);
    const auto* hdr = reinterpret_cast<const PieFa2PrefillPlan*>(step_plan_slab);
    const bool split = hdr->partition_kv != 0u;
    const uint32_t page_size = meta->page_size > 0u ? meta->page_size : 16u;
    const bool hnd = (meta->flags & 1u) != 0u;
    const uint32_t stride_page =
        kv_stride_page > 0u ? kv_stride_page : (page_size * num_kv_heads * head_dim);
    const uint32_t stride_n = hnd ? head_dim : (num_kv_heads * head_dim);
    const uint32_t stride_h = hnd ? (page_size * head_dim) : head_dim;
    const uint32_t group = num_qo_heads / num_kv_heads;
    const float eff_scale = (sm_scale > 0.0f) ? sm_scale : rsqrtf(static_cast<float>(head_dim));

    using DTypeQ_ = typename Params::DTypeQ;
    using DTypeKV_ = typename Params::DTypeKV;
    using DTypeO_ = typename Params::DTypeO;
    using IdType_ = typename Params::IdType;

    Params params{};
    params.q = const_cast<DTypeQ_*>(q);
    params.paged_kv.page_size = uint_fastdiv(page_size);
    params.paged_kv.num_heads = num_kv_heads;
    params.paged_kv.head_dim = head_dim;
    params.paged_kv.batch_size = hdr->lane_offset + hdr->num_seqs;
    params.paged_kv.stride_page = stride_page;
    params.paged_kv.stride_n = stride_n;
    params.paged_kv.stride_h = stride_h;
    params.paged_kv.k_data = const_cast<DTypeKV_*>(k_data);
    params.paged_kv.v_data = const_cast<DTypeKV_*>(v_data);
    params.paged_kv.indices = reinterpret_cast<IdType_*>(meta->kv_page_indices);
    params.paged_kv.indptr = reinterpret_cast<IdType_*>(meta->kv_page_indptr);
    params.paged_kv.last_page_len = reinterpret_cast<IdType_*>(meta->kv_last_page_lens);
    params.paged_kv.rope_pos_offset = nullptr;

    params.maybe_custom_mask = reinterpret_cast<uint8_t*>(meta->mask_bits);
    params.q_indptr = reinterpret_cast<IdType_*>(meta->qo_indptr);
    params.maybe_mask_indptr = reinterpret_cast<int64_t*>(meta->mask_indptr);
    params.maybe_mask_origin = reinterpret_cast<uint32_t*>(meta->mask_origin);
    params.maybe_ceiling = const_cast<int32_t*>(ceiling);
    params.maybe_q_rope_offset = nullptr;
    params.maybe_alibi_slopes = nullptr;
    params.group_size = uint_fastdiv(group);
    params.num_qo_heads = num_qo_heads;
    params.q_stride_n = static_cast<IdType_>(num_qo_heads * head_dim);
    params.q_stride_h = static_cast<IdType_>(head_dim);
    params.window_left = window_left;
    params.logits_soft_cap = softcap;
    params.sm_scale = eff_scale;
    params.rope_rcp_scale = 1.0f;
    params.rope_rcp_theta = 1.0f;

    params.request_indices =
        const_cast<IdType_*>(pie_fa2_prefill_request_indices(step_plan_slab));
    params.qo_tile_indices =
        const_cast<IdType_*>(pie_fa2_prefill_qo_tile_indices(step_plan_slab, padded_batch_size));
    params.kv_tile_indices =
        const_cast<IdType_*>(pie_fa2_prefill_kv_tile_indices(step_plan_slab, padded_batch_size));
    const IdType_* o_ind_local = pie_fa2_prefill_o_indptr(step_plan_slab, padded_batch_size);
    params.o_indptr = reinterpret_cast<IdType_*>(
        reinterpret_cast<uintptr_t>(o_ind_local) -
        static_cast<uintptr_t>(hdr->lane_offset) * sizeof(IdType_));
    params.merge_indptr = const_cast<IdType_*>(
        pie_fa2_prefill_merge_indptr(step_plan_slab, padded_batch_size, max_lanes));
    params.block_valid_mask = const_cast<bool*>(
        pie_fa2_prefill_block_valid_mask(step_plan_slab, padded_batch_size, max_lanes, max_rows));
    params.kv_chunk_size_ptr = const_cast<IdType_*>(&hdr->kv_chunk_size_tokens);
    params.max_total_num_rows = max_rows;
    params.total_num_rows = const_cast<uint32_t*>(&hdr->total_num_rows);
    params.padded_batch_size = padded_batch_size;
    params.partition_kv = split;

    if (split) {
        params.o = reinterpret_cast<DTypeO_*>(scratch);
        params.lse = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(scratch) +
            pie_fa2_tmp_s_offset(partial_rows_cap, num_qo_heads, head_dim));
        params.maybe_sinks = nullptr;
    } else {
        params.o = out;
        params.lse = lse;
        params.maybe_sinks = const_cast<DTypeO_*>(sinks);
    }

    BatchPrefillWithPagedKVCacheDevice<KTraits>(params, smem_storage);
}

}

}

extern "C" __global__ void pie_fa2_decode_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t padded_batch_size,
    uint32_t max_lanes,
    int32_t window_left,
    uint32_t whole_mode,
    uint32_t force_split,
    uint32_t* __restrict__ prepare_counter) {
    using namespace pie::attn::fa2;
    __shared__ uint32_t s_reduce[256];
    __shared__ uint32_t s_max_pages;
    __shared__ uint32_t s_chunk_pages;
    __shared__ uint32_t s_cursor;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    const uint32_t row_off = (win != nullptr) ? win->row_offset : 0u;
    if (num_seqs > max_lanes) num_seqs = max_lanes;
    const uint32_t page_size = meta->page_size > 0u ? meta->page_size : 16u;
    const int32_t* kv_page_indptr = reinterpret_cast<const int32_t*>(meta->kv_page_indptr);

    auto* hdr = reinterpret_cast<PieFa2DecodePlan*>(step_plan_slab);
    int32_t* req_idx = pie_fa2_decode_request_indices(step_plan_slab);
    int32_t* kvt_idx = pie_fa2_decode_kv_tile_indices(step_plan_slab, padded_batch_size);
    int32_t* o_indptr = pie_fa2_decode_o_indptr(step_plan_slab, padded_batch_size);
    bool* bvm = pie_fa2_decode_block_valid_mask(step_plan_slab, padded_batch_size, max_lanes);

    if (num_seqs == 0u || padded_batch_size == 0u) {
        for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
            bvm[i] = false;
        }
        if (tid == 0u) {
            o_indptr[0] = 0;
            hdr->new_batch_size = 0;
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(page_size);
            hdr->partition_kv = 0u;
            hdr->num_seqs = 0u;
            hdr->lane_offset = lane_off;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            hdr->max_lanes = max_lanes;
            if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
        }
        pie::pdl_launch();
        return;
    }

    const uint32_t seen_pages =
        (window_left >= 0) ? ((static_cast<uint32_t>(window_left) + 1u + page_size - 1u) / page_size)
                           : 0xffffffffu;

    uint32_t local_max = 1u;
    for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
        const uint32_t lane = lane_off + s;
        const int32_t diff = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
        uint32_t eff = diff > 0 ? static_cast<uint32_t>(diff) : 0u;
        if (eff > seen_pages) eff = seen_pages;
        if (eff > local_max) local_max = eff;
    }
    s_reduce[tid] = local_max;
    __syncthreads();
    for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
        if (tid < st && s_reduce[tid + st] > s_reduce[tid]) s_reduce[tid] = s_reduce[tid + st];
        __syncthreads();
    }
    if (tid == 0u) s_max_pages = s_reduce[0];
    __syncthreads();

    if (whole_mode != 0u || num_seqs >= padded_batch_size) {
        const uint32_t count = num_seqs < padded_batch_size ? num_seqs : padded_batch_size;
        for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
            if (i < count) {
                req_idx[i] = static_cast<int32_t>(lane_off + i);
                kvt_idx[i] = 0;
                o_indptr[i] = static_cast<int32_t>(i);
                bvm[i] = true;
            } else {
                bvm[i] = false;
            }
        }
        if (tid == 0u) {
            o_indptr[count] = static_cast<int32_t>(count);
            hdr->new_batch_size = static_cast<int32_t>(count);
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(s_max_pages * page_size);
            hdr->partition_kv = (whole_mode != 0u) ? 0u : ((force_split != 0u) ? 1u : 0u);
            hdr->num_seqs = count;
            hdr->lane_offset = lane_off;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            hdr->max_lanes = max_lanes;
            if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
        }
        pie::pdl_launch();
        return;
    }

    uint32_t lo = 1u;
    uint32_t hi = s_max_pages;
    for (int iter = 0; iter < 24; ++iter) {
        if (lo >= hi) break;
        const uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t local_sum = 0u;
        for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
            const uint32_t lane = lane_off + s;
            const int32_t diff = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            uint32_t eff = diff > 0 ? static_cast<uint32_t>(diff) : 0u;
            if (eff > seen_pages) eff = seen_pages;
            const uint32_t p = eff > 0u ? eff : 1u;
            local_sum += (p + mid - 1u) / mid;
        }
        s_reduce[tid] = local_sum;
        __syncthreads();
        for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
            if (tid < st) s_reduce[tid] += s_reduce[tid + st];
            __syncthreads();
        }
        if (s_reduce[0] > padded_batch_size) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_chunk_pages = lo;
        uint32_t cursor = 0u;
        o_indptr[0] = 0;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const uint32_t lane = lane_off + s;
            const int32_t diff = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            uint32_t eff = diff > 0 ? static_cast<uint32_t>(diff) : 0u;
            if (eff > seen_pages) eff = seen_pages;
            const uint32_t p = eff > 0u ? eff : 1u;
            const uint32_t chunks = (p + lo - 1u) / lo;
            for (uint32_t t = 0u; t < chunks && cursor < padded_batch_size; ++t) {
                req_idx[cursor] = static_cast<int32_t>(lane);
                kvt_idx[cursor] = static_cast<int32_t>(t);
                ++cursor;
            }
            o_indptr[s + 1u] = static_cast<int32_t>(cursor);
        }
        s_cursor = cursor;
        hdr->new_batch_size = static_cast<int32_t>(cursor);
        hdr->kv_chunk_size_tokens = static_cast<int32_t>(s_chunk_pages * page_size);
        hdr->partition_kv = (force_split != 0u || cursor > num_seqs) ? 1u : 0u;
        hdr->num_seqs = num_seqs;
        hdr->lane_offset = lane_off;
        hdr->row_offset = row_off;
        hdr->padded_batch_size = padded_batch_size;
        hdr->max_lanes = max_lanes;
        if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
    }
    __syncthreads();
    const uint32_t live = s_cursor;
    for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
        bvm[i] = i < live;
    }
    pie::pdl_launch();
}

// Causal multi-row verify planner sharing `PieFa2DecodePlan`'s exact slab
// layout (`hdr->max_lanes = max_rows`, `hdr->num_seqs = total_rows`). Each
// live lane `s` with `q_len = qo_indptr[lane+1] - qo_indptr[lane]` expands
// into `q_len` virtual decode rows packing `lane | (q_off << 20)` into
// `req_idx` with causal KV length `kv_len - (q_len - 1 - q_off)`, so
// `pie_decode_gqa_verify_paged` + `pie_fa2_merge_persistent` match `w=1`
// `pie_decode_gqa_paged` tile-for-tile.
extern "C" __global__ void pie_fa2_verify_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t padded_batch_size,
    uint32_t max_lanes,
    uint32_t max_rows,
    int32_t window_left,
    uint32_t whole_mode,
    uint32_t force_split,
    uint32_t has_mask,
    uint32_t* __restrict__ prepare_counter) {
    using namespace pie::attn::fa2;
    __shared__ uint32_t s_cursor;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    if (num_seqs > max_lanes) num_seqs = max_lanes;
    const uint32_t page_size = meta->page_size > 0u ? meta->page_size : 16u;
    const int32_t* kv_page_indptr = reinterpret_cast<const int32_t*>(meta->kv_page_indptr);
    const int32_t* kv_last_page_lens = reinterpret_cast<const int32_t*>(meta->kv_last_page_lens);
    const int32_t* qo_indptr = reinterpret_cast<const int32_t*>(meta->qo_indptr);
    const int64_t* mask_indptr =
        (has_mask != 0u && meta->mask_bits != 0u)
            ? reinterpret_cast<const int64_t*>(meta->mask_indptr)
            : nullptr;
    const uint32_t* mask_origin =
        (has_mask != 0u && meta->mask_bits != 0u)
            ? reinterpret_cast<const uint32_t*>(meta->mask_origin)
            : nullptr;
    auto row_kv_len = [&](uint32_t lane, int32_t kv_full, int32_t q_len, int32_t d) -> int32_t {
        const bool has_lane_mask = (mask_indptr != nullptr) && (mask_indptr[lane] >= 0);
        const bool lane_wide = has_lane_mask && (mask_origin == nullptr || ((mask_origin[lane] >> 31) != 0u));
        return lane_wide ? kv_full : (kv_full - (q_len - 1 - d));
    };
    const uint32_t row_off =
        (win != nullptr) ? win->row_offset
                         : (num_seqs > 0u ? static_cast<uint32_t>(qo_indptr[lane_off]) : 0u);

    auto* hdr = reinterpret_cast<PieFa2DecodePlan*>(step_plan_slab);
    int32_t* req_idx = pie_fa2_decode_request_indices(step_plan_slab);
    int32_t* kvt_idx = pie_fa2_decode_kv_tile_indices(step_plan_slab, padded_batch_size);
    int32_t* o_indptr = pie_fa2_decode_o_indptr(step_plan_slab, padded_batch_size);
    bool* bvm = pie_fa2_decode_block_valid_mask(step_plan_slab, padded_batch_size, max_rows);

    if (tid == 0u) {
        const uint32_t seen_pages =
            (window_left >= 0) ? ((static_cast<uint32_t>(window_left) + 1u + page_size - 1u) / page_size)
                               : 0xffffffffu;
        uint32_t total_rows = 0u;
        uint32_t max_pages = 1u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const uint32_t lane = lane_off + s;
            const int32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
            if (q_len <= 0) continue;
            const int32_t pages = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const int32_t kv_full =
                pages > 0 ? (pages - 1) * static_cast<int32_t>(page_size) + kv_last_page_lens[lane] : 0;
            for (int32_t d = 0; d < q_len && total_rows < max_rows; ++d) {
                const int32_t kv_row = row_kv_len(lane, kv_full, q_len, d);
                uint32_t eff = kv_row > 0
                    ? static_cast<uint32_t>((kv_row + static_cast<int32_t>(page_size) - 1) / static_cast<int32_t>(page_size))
                    : 0u;
                if (eff > seen_pages) eff = seen_pages;
                if (eff > max_pages) max_pages = eff;
                ++total_rows;
            }
        }
        if (total_rows == 0u || padded_batch_size == 0u) {
            o_indptr[0] = 0;
            s_cursor = 0u;
            hdr->new_batch_size = 0;
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(page_size);
            hdr->partition_kv = 0u;
            hdr->num_seqs = 0u;
            hdr->lane_offset = lane_off;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            hdr->max_lanes = max_rows;
        } else if (whole_mode != 0u || total_rows >= padded_batch_size) {
            uint32_t cursor = 0u;
            o_indptr[0] = 0;
            for (uint32_t s = 0u; s < num_seqs && cursor < total_rows && cursor < padded_batch_size; ++s) {
                const uint32_t lane = lane_off + s;
                const int32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
                for (int32_t d = 0; d < q_len && cursor < total_rows && cursor < padded_batch_size; ++d) {
                    req_idx[cursor] = static_cast<int32_t>(lane | (static_cast<uint32_t>(d) << 20));
                    kvt_idx[cursor] = 0;
                    ++cursor;
                    o_indptr[cursor] = static_cast<int32_t>(cursor);
                }
            }
            s_cursor = cursor;
            hdr->new_batch_size = static_cast<int32_t>(cursor);
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(max_pages * page_size);
            hdr->partition_kv = (whole_mode != 0u) ? 0u : ((force_split != 0u) ? 1u : 0u);
            hdr->num_seqs = cursor;
            hdr->lane_offset = lane_off;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            hdr->max_lanes = max_rows;
        } else {
            uint32_t lo = 1u;
            uint32_t hi = max_pages;
            for (int iter = 0; iter < 24 && lo < hi; ++iter) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                uint32_t sum = 0u;
                uint32_t row_seen = 0u;
                for (uint32_t s = 0u; s < num_seqs; ++s) {
                    const uint32_t lane = lane_off + s;
                    const int32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
                    if (q_len <= 0) continue;
                    const int32_t pages = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
                    const int32_t kv_full =
                        pages > 0 ? (pages - 1) * static_cast<int32_t>(page_size) + kv_last_page_lens[lane] : 0;
                    for (int32_t d = 0; d < q_len && row_seen < total_rows; ++d) {
                        const int32_t kv_row = row_kv_len(lane, kv_full, q_len, d);
                        uint32_t eff = kv_row > 0
                            ? static_cast<uint32_t>((kv_row + static_cast<int32_t>(page_size) - 1) / static_cast<int32_t>(page_size))
                            : 0u;
                        if (eff > seen_pages) eff = seen_pages;
                        const uint32_t p = eff > 0u ? eff : 1u;
                        sum += (p + mid - 1u) / mid;
                        ++row_seen;
                    }
                }
                if (sum > padded_batch_size) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            uint32_t cursor = 0u;
            uint32_t row_idx = 0u;
            o_indptr[0] = 0;
            for (uint32_t s = 0u; s < num_seqs; ++s) {
                const uint32_t lane = lane_off + s;
                const int32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
                if (q_len <= 0) continue;
                const int32_t pages = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
                const int32_t kv_full =
                    pages > 0 ? (pages - 1) * static_cast<int32_t>(page_size) + kv_last_page_lens[lane] : 0;
                for (int32_t d = 0; d < q_len && row_idx < total_rows; ++d) {
                    const int32_t kv_row = row_kv_len(lane, kv_full, q_len, d);
                    uint32_t eff = kv_row > 0
                        ? static_cast<uint32_t>((kv_row + static_cast<int32_t>(page_size) - 1) / static_cast<int32_t>(page_size))
                        : 0u;
                    if (eff > seen_pages) eff = seen_pages;
                    const uint32_t p = eff > 0u ? eff : 1u;
                    const uint32_t chunks = (p + lo - 1u) / lo;
                    for (uint32_t t = 0u; t < chunks && cursor < padded_batch_size; ++t) {
                        req_idx[cursor] = static_cast<int32_t>(lane | (static_cast<uint32_t>(d) << 20));
                        kvt_idx[cursor] = static_cast<int32_t>(t);
                        ++cursor;
                    }
                    ++row_idx;
                    o_indptr[row_idx] = static_cast<int32_t>(cursor);
                }
            }
            s_cursor = cursor;
            hdr->new_batch_size = static_cast<int32_t>(cursor);
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(lo * page_size);
            hdr->partition_kv = (force_split != 0u || cursor > total_rows) ? 1u : 0u;
            hdr->num_seqs = total_rows;
            hdr->lane_offset = lane_off;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            hdr->max_lanes = max_rows;
        }
        if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
    }
    __syncthreads();
    const uint32_t live = s_cursor;
    for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
        bvm[i] = i < live;
    }
    pie::pdl_launch();
}

extern "C" __global__ void pie_fa2_prefill_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t padded_batch_size,
    uint32_t max_lanes,
    uint32_t max_rows,
    uint32_t cta_tile_q,
    uint32_t group_size,
    int32_t window_left,
    uint32_t allow_split,
    uint32_t force_split,
    uint32_t* __restrict__ prepare_counter) {
    using namespace pie::attn::fa2;
    __shared__ uint32_t s_reduce[256];
    __shared__ uint32_t s_max_pages;
    __shared__ uint32_t s_total_tiles_q;
    __shared__ uint32_t s_total_rows;
    __shared__ uint32_t s_cursor;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    const uint32_t row_off = (win != nullptr) ? win->row_offset : 0u;
    if (num_seqs > max_lanes) num_seqs = max_lanes;
    const uint32_t page_size = meta->page_size > 0u ? meta->page_size : 16u;
    const int32_t* qo_indptr = reinterpret_cast<const int32_t*>(meta->qo_indptr);
    const int32_t* kv_page_indptr = reinterpret_cast<const int32_t*>(meta->kv_page_indptr);
    const int32_t* kv_last_page_lens = reinterpret_cast<const int32_t*>(meta->kv_last_page_lens);

    auto* hdr = reinterpret_cast<PieFa2PrefillPlan*>(step_plan_slab);
    int32_t* req_idx = pie_fa2_prefill_request_indices(step_plan_slab);
    int32_t* qot_idx = pie_fa2_prefill_qo_tile_indices(step_plan_slab, padded_batch_size);
    int32_t* kvt_idx = pie_fa2_prefill_kv_tile_indices(step_plan_slab, padded_batch_size);
    int32_t* o_ind_local = pie_fa2_prefill_o_indptr(step_plan_slab, padded_batch_size);
    int32_t* merge_indptr =
        pie_fa2_prefill_merge_indptr(step_plan_slab, padded_batch_size, max_lanes);
    bool* bvm =
        pie_fa2_prefill_block_valid_mask(step_plan_slab, padded_batch_size, max_lanes, max_rows);

    if (num_seqs == 0u || padded_batch_size == 0u) {
        for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
            bvm[i] = false;
        }
        if (tid == 0u) {
            o_ind_local[0] = 0;
            merge_indptr[0] = 0;
            hdr->new_batch_size = 0;
            hdr->kv_chunk_size_tokens = static_cast<int32_t>(page_size);
            hdr->total_num_rows = 0u;
            hdr->partition_kv = 0u;
            hdr->lane_offset = lane_off;
            hdr->num_seqs = 0u;
            hdr->row_offset = row_off;
            hdr->padded_batch_size = padded_batch_size;
            if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
        }
        pie::pdl_launch();
        return;
    }

    const uint32_t win_pages =
        (window_left >= 0)
            ? ((static_cast<uint32_t>(window_left) + cta_tile_q + page_size - 1u) / page_size)
            : 0xffffffffu;

    uint32_t local_max_p = 1u;
    uint32_t local_tiles_q = 0u;
    uint32_t local_rows = 0u;
    for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
        const uint32_t lane = lane_off + s;
        const int32_t qd = qo_indptr[lane + 1u] - qo_indptr[lane];
        const uint32_t qo_len = qd > 0 ? static_cast<uint32_t>(qd) : 0u;
        const int32_t kd = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
        uint32_t eff = kd > 0 ? static_cast<uint32_t>(kd) : 0u;
        if (eff > win_pages) eff = win_pages;
        if (eff > local_max_p) local_max_p = eff;
        if (qo_len > 0u) {
            local_tiles_q += (qo_len * group_size + cta_tile_q - 1u) / cta_tile_q;
            local_rows += qo_len;
        }
    }

    s_reduce[tid] = local_max_p;
    __syncthreads();
    for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
        if (tid < st && s_reduce[tid + st] > s_reduce[tid]) s_reduce[tid] = s_reduce[tid + st];
        __syncthreads();
    }
    if (tid == 0u) s_max_pages = s_reduce[0];
    __syncthreads();

    s_reduce[tid] = local_tiles_q;
    __syncthreads();
    for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
        if (tid < st) s_reduce[tid] += s_reduce[tid + st];
        __syncthreads();
    }
    if (tid == 0u) s_total_tiles_q = s_reduce[0];
    __syncthreads();

    s_reduce[tid] = local_rows;
    __syncthreads();
    for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
        if (tid < st) s_reduce[tid] += s_reduce[tid + st];
        __syncthreads();
    }
    if (tid == 0u) s_total_rows = s_reduce[0];
    __syncthreads();

    uint32_t chosen_chunk_pages = s_max_pages;
    uint32_t split_kv = 0u;
    if (allow_split != 0u && (force_split != 0u || (s_total_tiles_q * 2u <= padded_batch_size))) {
        const uint32_t min_chunk = (128u / page_size > 1u) ? (128u / page_size) : 1u;
        uint32_t lo = min_chunk < s_max_pages ? min_chunk : s_max_pages;
        uint32_t hi = s_max_pages;
        for (int iter = 0; iter < 24; ++iter) {
            if (lo >= hi) break;
            const uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t local_wi = 0u;
            for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
                const uint32_t lane = lane_off + s;
                const int32_t qd = qo_indptr[lane + 1u] - qo_indptr[lane];
                const uint32_t qo_len = qd > 0 ? static_cast<uint32_t>(qd) : 0u;
                if (qo_len == 0u) continue;
                const uint32_t tq = (qo_len * group_size + cta_tile_q - 1u) / cta_tile_q;
                const int32_t kd = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
                uint32_t eff = kd > 0 ? static_cast<uint32_t>(kd) : 0u;
                if (eff > win_pages) eff = win_pages;
                const uint32_t p = eff > 0u ? eff : 1u;
                local_wi += tq * ((p + mid - 1u) / mid);
            }
            s_reduce[tid] = local_wi;
            __syncthreads();
            for (uint32_t st = blockDim.x >> 1; st > 0u; st >>= 1) {
                if (tid < st) s_reduce[tid] += s_reduce[tid + st];
                __syncthreads();
            }
            if (s_reduce[0] > padded_batch_size) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
            __syncthreads();
        }
        chosen_chunk_pages = lo;
        split_kv = (force_split != 0u || chosen_chunk_pages < s_max_pages) ? 1u : 0u;
    }

    if (tid == 0u) {
        const uint32_t kv_chunk_tokens = chosen_chunk_pages * page_size;
        uint32_t cursor = 0u;
        uint32_t o_acc = 0u;
        uint32_t m_cursor = 0u;
        if (split_kv != 0u) {
            o_ind_local[0] = 0;
            merge_indptr[0] = 0;
        }
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const uint32_t lane = lane_off + s;
            const int32_t qo_start = qo_indptr[lane];
            const int32_t qo_end = qo_indptr[lane + 1u];
            const uint32_t qo_len = qo_end > qo_start ? static_cast<uint32_t>(qo_end - qo_start) : 0u;
            const int32_t kd = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t p_cnt = kd > 0 ? static_cast<uint32_t>(kd) : 0u;
            const uint32_t kv_len =
                (p_cnt == 0u)
                    ? 0u
                    : ((p_cnt - 1u) * page_size + static_cast<uint32_t>(kv_last_page_lens[lane]));
            const uint32_t kv_len_safe = kv_len > 0u ? kv_len : 1u;
            const uint32_t wl_eff =
                (window_left >= 0) ? static_cast<uint32_t>(window_left) : kv_len;
            const uint32_t wl_span = wl_eff + cta_tile_q;
            const uint32_t eff_toks = kv_len_safe < wl_span ? kv_len_safe : wl_span;
            const uint32_t num_chunks_kv =
                (split_kv != 0u) ? ((eff_toks + kv_chunk_tokens - 1u) / kv_chunk_tokens) : 1u;
            const uint32_t num_tiles_q =
                (qo_len == 0u) ? 0u : ((qo_len * group_size + cta_tile_q - 1u) / cta_tile_q);

            for (uint32_t qt = 0u; qt < num_tiles_q; ++qt) {
                for (uint32_t kvt = 0u; kvt < num_chunks_kv; ++kvt) {
                    if (cursor < padded_batch_size) {
                        req_idx[cursor] = static_cast<int32_t>(lane);
                        qot_idx[cursor] = static_cast<int32_t>(qt);
                        kvt_idx[cursor] = static_cast<int32_t>(kvt);
                        ++cursor;
                    }
                }
            }
            if (split_kv != 0u) {
                o_acc += qo_len * num_chunks_kv;
                o_ind_local[s + 1u] = static_cast<int32_t>(o_acc);
                for (uint32_t r = 0u; r < qo_len && m_cursor < max_rows; ++r) {
                    merge_indptr[m_cursor + 1u] =
                        merge_indptr[m_cursor] + static_cast<int32_t>(num_chunks_kv);
                    ++m_cursor;
                }
            } else {
                o_ind_local[s] = qo_start;
                if (s + 1u == num_seqs) {
                    o_ind_local[s + 1u] = qo_end;
                }
            }
        }
        s_cursor = cursor;
        hdr->new_batch_size = static_cast<int32_t>(cursor);
        hdr->kv_chunk_size_tokens = static_cast<int32_t>(kv_chunk_tokens);
        hdr->total_num_rows = s_total_rows;
        hdr->partition_kv = split_kv;
        hdr->lane_offset = lane_off;
        hdr->num_seqs = num_seqs;
        hdr->row_offset = row_off;
        hdr->padded_batch_size = padded_batch_size;
        if (prepare_counter != nullptr) atomicAdd(prepare_counter, 1u);
    }
    __syncthreads();
    const uint32_t live = s_cursor;
    for (uint32_t i = tid; i < padded_batch_size; i += blockDim.x) {
        bvm[i] = i < live;
    }
    pie::pdl_launch();
}
