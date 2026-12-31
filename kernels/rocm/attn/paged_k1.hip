/*
 * Pie ROCm/HIP Paged Attention (`kernels/rocm/attn/paged_k1.hip`).
 * Standalone hiprtc Tier-1 kernels matching `kernels/cuda/attn/paged.cu`.
 */

#include "include/pie_layout.h"
#include "prim/device.hip"
#include "attn/paged.hip"

namespace pie::attn {

struct PagedWorkItem {
    uint32_t seq_idx;
    uint32_t q_row;
    uint32_t k_lo;
    uint32_t k_hi;
    uint32_t split_idx;
    uint32_t num_splits;
    uint32_t row_off;
    uint32_t _pad1;
};

struct PagedStepPlanHeader {
    uint32_t num_work_items;
    uint32_t kv_chunk;
    uint32_t max_splits;
    uint32_t prepare_seq_counter;
};

static_assert(sizeof(PagedWorkItem) == 32u, "PagedWorkItem size");
static_assert(sizeof(PagedStepPlanHeader) == 16u, "PagedStepPlanHeader size");

}  // namespace pie::attn

__device__ __forceinline__ float paged_block_sum(float val) {
    val = pie::wave_sum(val);
    __shared__ float wave_sums[32];
    const uint32_t lane = static_cast<uint32_t>(pie::lane());
    const uint32_t wave = threadIdx.x / static_cast<uint32_t>(pie::kWave);
    if (lane == 0u) wave_sums[wave] = val;
    __syncthreads();
    __shared__ float tot_s;
    if (threadIdx.x == 0u) {
        const uint32_t nw = (blockDim.x + static_cast<uint32_t>(pie::kWave) - 1u)
            / static_cast<uint32_t>(pie::kWave);
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += wave_sums[w];
        tot_s = tot;
    }
    __syncthreads();
    return tot_s;
}

extern "C" __global__ void pie_paged_step_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t max_work_items,
    uint32_t window_len,
    uint32_t causal,
    int32_t ahead,  // a row that is not causal: the keys past its own it reads (-1: every one)
    uint32_t max_splits_cap,
    uint32_t* __restrict__ prepare_counter,
    const int32_t* __restrict__ ceiling,  // each q row's last key outright, below or past its own (null, or a row's -1: none)
    const int32_t* __restrict__ floor_   // each q row's first key (null: none)
) {
    // The most keys a row reads (0: every one its lane holds).
    const uint32_t reach = (ceiling != nullptr || floor_ != nullptr) ? 0u
        : causal != 0u ? window_len
        : (window_len > 0u && ahead >= 0 ? window_len + static_cast<uint32_t>(ahead) : 0u);
    __shared__ uint32_t s_max_kv;
    __shared__ uint32_t s_reduce[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    const uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    const uint32_t row_off = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t page_size = meta->page_size;
    const uint32_t* qo_indptr = reinterpret_cast<const uint32_t*>(meta->qo_indptr);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t* kv_last_page_lens = reinterpret_cast<const uint32_t*>(meta->kv_last_page_lens);

    if (num_seqs == 0u) {
        if (tid == 0u) {
            auto* hdr = reinterpret_cast<pie::attn::PagedStepPlanHeader*>(step_plan_slab);
            hdr->num_work_items = 0u;
            hdr->kv_chunk = 1u;
            hdr->max_splits = 1u;
            if (prepare_counter != nullptr) {
                hdr->prepare_seq_counter = atomicAdd(prepare_counter, 1u) + 1u;
            }
        }
        return;
    }

    const uint32_t total_q = qo_indptr[lane_off + num_seqs] - qo_indptr[lane_off];
    uint32_t local_max_kv = 1u;
    for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
        const uint32_t lane = lane_off + s;
        const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
        const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);
        const uint32_t eff = (reach > 0u && kv_len > reach) ? reach : kv_len;
        if (eff > local_max_kv) local_max_kv = eff;
    }
    s_reduce[tid] = local_max_kv;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride && s_reduce[tid + stride] > s_reduce[tid]) {
            s_reduce[tid] = s_reduce[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) s_max_kv = s_reduce[0];
    __syncthreads();

    const uint32_t cap = (max_splits_cap == 0u) ? 1u : max_splits_cap;
    const uint32_t min_for_splits = (s_max_kv + cap - 1u) / cap;
    uint32_t lo = (total_q >= 16u) ? s_max_kv : 64u;
    if (min_for_splits > lo) lo = min_for_splits;
    uint32_t hi = s_max_kv;
    if (lo > hi) lo = hi;
    for (int iter = 0; iter < 24 && lo < hi; ++iter) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t local_sum = 0u;
        for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
            const uint32_t lane = lane_off + s;
            const uint32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
            const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);
            const uint32_t eff = (reach > 0u && kv_len > reach) ? reach : kv_len;
            const uint32_t splits = (eff == 0u) ? 1u : ((eff + mid - 1u) / mid);
            local_sum += q_len * splits;
        }
        s_reduce[tid] = local_sum;
        __syncthreads();
        for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
            if (tid < stride) s_reduce[tid] += s_reduce[tid + stride];
            __syncthreads();
        }
        if (s_reduce[0] <= max_work_items) hi = mid;
        else lo = mid + 1u;
        __syncthreads();
    }

    if (tid == 0u) {
        auto* hdr = reinterpret_cast<pie::attn::PagedStepPlanHeader*>(step_plan_slab);
        auto* items = reinterpret_cast<pie::attn::PagedWorkItem*>(hdr + 1);
        const uint32_t* mask_origin_arr = reinterpret_cast<const uint32_t*>(meta->mask_origin);
        const int64_t* mask_indptr_arr = reinterpret_cast<const int64_t*>(meta->mask_indptr);
        uint32_t cursor = 0u;
        uint32_t max_sp = 1u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const uint32_t lane = lane_off + s;
            const uint32_t q_start = qo_indptr[lane];
            const uint32_t q_len = qo_indptr[lane + 1u] - q_start;
            const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);
            bool seq_wide = false;
            if (meta->mask_bits != 0u) {
                seq_wide = true;
                if (mask_origin_arr != nullptr) seq_wide = (mask_origin_arr[lane] >> 31) != 0u;
                if (mask_indptr_arr != nullptr && mask_indptr_arr[lane] < 0) seq_wide = false;
            }
            const uint32_t eff_causal = (causal != 0u && !seq_wide) ? 1u : 0u;
            for (uint32_t qi = 0u; qi < q_len; ++qi) {
                const uint32_t q_row = q_start + qi;
                const uint32_t q_abs = (kv_len >= q_len) ? (kv_len - q_len + qi) : qi;
                uint32_t k_hi_all = eff_causal ? (q_abs + 1u) : kv_len;
                if (causal == 0u && ahead >= 0) k_hi_all = q_abs + 1u + static_cast<uint32_t>(ahead);
                if (ceiling != nullptr && ceiling[q_row] >= 0) {
                    k_hi_all = static_cast<uint32_t>(ceiling[q_row]) + 1u;
                }
                if (k_hi_all > kv_len) k_hi_all = kv_len;
                const uint32_t win_ref = q_abs + 1u;
                uint32_t k_lo_all =
                    (window_len > 0u && win_ref > window_len) ? (win_ref - window_len) : 0u;
                if (floor_ != nullptr && floor_[q_row] > 0 &&
                    static_cast<uint32_t>(floor_[q_row]) > k_lo_all) {
                    k_lo_all = static_cast<uint32_t>(floor_[q_row]);
                }
                const uint32_t span = (k_hi_all > k_lo_all) ? (k_hi_all - k_lo_all) : 0u;
                const uint32_t splits = (span == 0u) ? 1u : ((span + lo - 1u) / lo);
                if (splits > max_sp) max_sp = splits;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    if (cursor < max_work_items) {
                        const uint32_t klo = k_lo_all + sp * lo;
                        const uint32_t khi = (klo + lo < k_hi_all) ? (klo + lo) : k_hi_all;
                        items[cursor] = pie::attn::PagedWorkItem{lane, q_row, klo, khi, sp, splits, row_off, qi};
                        ++cursor;
                    }
                }
            }
        }
        hdr->num_work_items = cursor;
        hdr->kv_chunk = lo;
        hdr->max_splits = max_sp;
        if (prepare_counter != nullptr) {
            hdr->prepare_seq_counter = atomicAdd(prepare_counter, 1u) + 1u;
        }
    }
}

extern "C" __global__ void pie_paged_attn_bf16(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ sinks,
    float* __restrict__ partial_buf,
    pie::bf16* __restrict__ out,
    uint32_t bucket_rows,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint64_t k_page_stride_elems,
    uint64_t v_page_stride_elems,
    float sm_scale,
    float softcap,
    uint32_t max_splits_cap
) {
    const auto* hdr = reinterpret_cast<const pie::attn::PagedStepPlanHeader*>(step_plan_slab);
    const uint32_t wi = blockIdx.x;
    const uint32_t qh = blockIdx.y;
    if (wi >= hdr->num_work_items || qh >= q_heads) return;

    const auto* items = reinterpret_cast<const pie::attn::PagedWorkItem*>(hdr + 1);
    const pie::attn::PagedWorkItem item = items[wi];
    const uint32_t page_size = meta->page_size;
    const uint32_t* kv_page_indices = reinterpret_cast<const uint32_t*>(meta->kv_page_indices);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t p_first = kv_page_indptr[item.seq_idx];
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t kv_width = kv_heads * head_dim;
    const uint64_t k_pstride = (k_page_stride_elems == 0u) ? (static_cast<uint64_t>(page_size) * kv_width) : k_page_stride_elems;
    const uint64_t v_pstride = (v_page_stride_elems == 0u) ? (static_cast<uint64_t>(page_size) * kv_width) : v_page_stride_elems;
    const pie::bf16* qr = q + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;

    float q_reg[8];
    float acc_reg[8];
    int n_regs = 0;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_reg[n_regs] = pie::to_f32(qr[d]);
        acc_reg[n_regs] = 0.0f;
        ++n_regs;
    }

    float m_max = -1.0e38f;
    float l_sum = 0.0f;
    if (sinks != nullptr && item.split_idx == 0u) {
        m_max = sinks[qh];
        l_sum = 1.0f;
    }
    const uint8_t* custom_mask_ptr = nullptr;
    uint32_t mask_origin = 0x7fffffffu;
    uint64_t mask_row_width = 0u;
    if (meta->mask_bits != 0u) {
        const uint32_t* kv_last_page_lens = reinterpret_cast<const uint32_t*>(meta->kv_last_page_lens);
        const uint32_t p_cnt = kv_page_indptr[item.seq_idx + 1u] - p_first;
        const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[item.seq_idx]);
        mask_origin = 0u;
        if (meta->mask_origin != 0u) {
            mask_origin = reinterpret_cast<const uint32_t*>(meta->mask_origin)[item.seq_idx] & 0x7fffffffu;
        }
        int64_t at = 0;
        if (meta->mask_indptr != 0u) {
            at = reinterpret_cast<const int64_t*>(meta->mask_indptr)[item.seq_idx];
            if (at < 0) mask_origin = 0x7fffffffu;
        }
        if (mask_origin < kv_len) {
            custom_mask_ptr = reinterpret_cast<const uint8_t*>(meta->mask_bits) + at;
            mask_row_width = static_cast<uint64_t>(kv_len - mask_origin);
        }
    }
    const uint32_t is_hnd = meta->flags & 1u;

    for (uint32_t kp = item.k_lo; kp < item.k_hi; ++kp) {
        if (custom_mask_ptr != nullptr && kp >= mask_origin) {
            const uint64_t bit_off = static_cast<uint64_t>(item._pad1) * mask_row_width + (kp - mask_origin);
            if (((custom_mask_ptr[bit_off >> 3] >> (bit_off & 7u)) & 1u) == 0u) {
                continue;
            }
        }
        const uint32_t page = kv_page_indices[p_first + (kp / page_size)];
        const uint32_t off = kp % page_size;
        const size_t kv_off = is_hnd
            ? (static_cast<size_t>(kvh) * page_size + off) * head_dim
            : (static_cast<size_t>(off) * kv_width + static_cast<size_t>(kvh) * head_dim);
        const pie::bf16* kr = k_pages + static_cast<size_t>(page) * k_pstride + kv_off;
        const pie::bf16* vr = v_pages + static_cast<size_t>(page) * v_pstride + kv_off;
        float dot = 0.0f;
        int ri = 0;
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot = fmaf(q_reg[ri++], pie::to_f32(kr[d]), dot);
        }
        float score = paged_block_sum(dot) * sm_scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
        ri = 0;
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            acc_reg[ri] = fmaf(p, pie::to_f32(vr[d]), acc_reg[ri] * alpha);
            ++ri;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (item.num_splits == 1u) {
        pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;
        int ri = 0;
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            orow[d] = pie::from_f32<pie::bf16>(acc_reg[ri++] * inv_l);
        }
    } else if (item.split_idx < max_splits_cap) {
        float* partial_o = partial_buf;
        float* partial_lse = partial_buf + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
        const uint32_t scratch_row = item.q_row - item.row_off;
        const size_t slot = (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
        float* po = partial_o + slot * head_dim;
        int ri = 0;
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) po[d] = acc_reg[ri++] * inv_l;
        if (threadIdx.x == 0u) partial_lse[slot] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1.0e38f;
    }
}

extern "C" __global__ void pie_paged_merge_bf16(
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ partial_buf,
    pie::bf16* __restrict__ out,
    uint32_t bucket_rows,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t max_splits_cap
) {
    const auto* hdr = reinterpret_cast<const pie::attn::PagedStepPlanHeader*>(step_plan_slab);
    if (hdr->max_splits <= 1u) return;
    const uint32_t row = blockIdx.x;
    const uint32_t qh = blockIdx.y;
    if (row >= bucket_rows || qh >= q_heads) return;

    const auto* items = reinterpret_cast<const pie::attn::PagedWorkItem*>(hdr + 1);
    uint32_t num_splits = 0u;
    uint32_t out_row = row;
    for (uint32_t i = 0u; i < hdr->num_work_items; ++i) {
        if ((items[i].q_row - items[i].row_off) == row && items[i].split_idx == 0u) {
            num_splits = items[i].num_splits;
            out_row = items[i].q_row;
            break;
        }
    }
    if (num_splits <= 1u) return;
    if (num_splits > max_splits_cap) num_splits = max_splits_cap;

    const float* partial_o = partial_buf;
    const float* partial_lse = partial_buf + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
    const size_t base_slot = (static_cast<size_t>(row) * q_heads + qh) * max_splits_cap;
    float m_max = -1.0e38f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) m_max = fmaxf(m_max, partial_lse[base_slot + sp]);
    float l_tot = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const float lse = partial_lse[base_slot + sp];
        if (lse > -1.0e37f) l_tot += expf(lse - m_max);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    pie::bf16* orow = out + (static_cast<size_t>(out_row) * q_heads + qh) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            const float lse = partial_lse[base_slot + sp];
            if (lse > -1.0e37f) acc = fmaf(expf(lse - m_max) * inv_l, partial_o[(base_slot + sp) * head_dim + d], acc);
        }
        orow[d] = pie::from_f32<pie::bf16>(acc);
    }
}

// ---------------------------------------------------------------------------
// Tier-1 MFMA Decode (`paged_decode_mfma_body` + `merge_partials_body`) and
// MFMA Prefill (`paged_prefill_body` / `paged_prefill_wide_body`) entries
// backed by `kernels/rocm/attn/paged.hip` for `kernels/rocm/attn/attn.poem`.
// ---------------------------------------------------------------------------

namespace pie::attn {

struct MfmaDecodeHeader {
    i32 kv_chunk_size;
    i32 partition;
    u32 live_rows;
    u32 row_offset;
};

struct MfmaPrefillHeader {
    i32 kv_chunk_size;
    i32 partition;
    i32 block_live;
    u32 _pad;
};

static_assert(sizeof(MfmaDecodeHeader) == 16u, "MfmaDecodeHeader size");
static_assert(sizeof(MfmaPrefillHeader) == 16u, "MfmaPrefillHeader size");

template <int D, int G, bool HND, int WAVES, bool PVM, bool MASK>
__global__ __launch_bounds__(64 * WAVES) void pie_paged_decode_mfma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k_pages,
    const bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    float* __restrict__ scratch,
    bf16* __restrict__ out,
    u32 padded_batch,
    u32 max_lanes,
    u32 qh,
    u32 kvh,
    u32 window_len,
    u64 k_stride,
    float scale_log2
) {
    const auto* hdr = reinterpret_cast<const MfmaDecodeHeader*>(step_plan_slab);
    const i32* req_idx = reinterpret_cast<const i32*>(hdr + 1);
    const i32* kv_tile = req_idx + padded_batch;
    const i32* o_indptr = kv_tile + padded_batch;
    const u8* valid = reinterpret_cast<const u8*>(o_indptr + (max_lanes + 1u));

    Paged p{};
    p.q = q;
    p.k = k_pages;
    p.v = v_pages;
    p.page_indices = reinterpret_cast<const i32*>(meta->kv_page_indices);
    p.page_indptr = reinterpret_cast<const i32*>(meta->kv_page_indptr);
    p.last_page_len = reinterpret_cast<const i32*>(meta->kv_last_page_lens);
    p.q_indptr = reinterpret_cast<const i32*>(meta->qo_indptr);
    p.o_indptr = o_indptr;
    p.request_indices = req_idx;
    p.kv_tile_indices = kv_tile;
    p.kv_chunk_size = &hdr->kv_chunk_size;
    p.block_valid = valid;
    p.block_live = nullptr;
    const i32 partition = hdr->partition;
    const long long parts_elems = static_cast<long long>(padded_batch) * static_cast<long long>(qh) * D;
    p.o = partition ? static_cast<void*>(scratch) : static_cast<void*>(out);
    p.lse = partition ? (scratch + parts_elems) : nullptr;
    p.num_qo_heads = static_cast<i32>(qh);
    p.num_kv_heads = static_cast<i32>(kvh);
    p.page_size = static_cast<i32>(meta->page_size > 0u ? meta->page_size : 1u);
    p.q_stride_n = static_cast<i32>(qh * static_cast<u32>(D));
    p.q_stride_h = D;
    p.window_left = window_len > 0u ? static_cast<i32>(window_len) - 1 : -1;
    p.scale_log2 = scale_log2;
    p.partition = partition;
    p.stride_page = k_stride > 0u
        ? static_cast<i64>(k_stride)
        : static_cast<i64>(p.page_size) * static_cast<i64>(kvh) * D;

    DecodeMask dm{};
    if constexpr (MASK) {
        dm.bits = reinterpret_cast<const u8*>(meta->mask_bits);
        dm.indptr = reinterpret_cast<const i64*>(meta->mask_indptr);
        dm.origin = reinterpret_cast<const u32*>(meta->mask_origin);
    }
    paged_decode_mfma_body<D, G, HND, WAVES, true, PVM, false, MASK>(p, dm);
}

template <int D>
__global__ __launch_bounds__(256) void pie_paged_merge_partials(
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ scratch,
    bf16* __restrict__ out,
    const pie::PieWindow* __restrict__ win,
    u32 padded_batch,
    u32 max_lanes,
    u32 max_rows,
    u32 qh
) {
    (void)max_lanes;
    (void)max_rows;
    const auto* hdr = reinterpret_cast<const MfmaDecodeHeader*>(step_plan_slab);
    if (hdr->partition == 0) return;
    const i32* o_indptr = reinterpret_cast<const i32*>(hdr + 1) + 2u * padded_batch;
    const float* parts = scratch;
    const float* part_lse = scratch + static_cast<long long>(padded_batch) * static_cast<long long>(qh) * D;
    const u32 rows = win != nullptr ? min(hdr->live_rows, win->live_rows) : hdr->live_rows;
    merge_partials_body<D>(
        parts,
        part_lse,
        o_indptr,
        out,
        nullptr,
        static_cast<int>(rows),
        win != nullptr ? win->row_offset : hdr->row_offset,
        static_cast<int>(qh)
    );
}

template <int D, bool HND, bool CAUSAL, bool MASK, int FRONT = -1>
__global__ __launch_bounds__(512) void pie_paged_prefill_mfma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k_pages,
    const bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    bf16* __restrict__ out,
    u32 max_work_items,
    u32 qh,
    u32 kvh,
    u32 window_len,
    u64 k_stride,
    float sm_scale
) {
    const auto* hdr = reinterpret_cast<const MfmaPrefillHeader*>(step_plan_slab);
    const i32* req_idx = reinterpret_cast<const i32*>(hdr + 1);
    const i32* qo_tile = req_idx + max_work_items;
    const i32* kv_tile = qo_tile + max_work_items;
    const u8* valid = reinterpret_cast<const u8*>(kv_tile + max_work_items);

    Paged p{};
    p.q = q;
    p.k = k_pages;
    p.v = v_pages;
    p.page_indices = reinterpret_cast<const i32*>(meta->kv_page_indices);
    p.page_indptr = reinterpret_cast<const i32*>(meta->kv_page_indptr);
    p.last_page_len = reinterpret_cast<const i32*>(meta->kv_last_page_lens);
    p.q_indptr = reinterpret_cast<const i32*>(meta->qo_indptr);
    p.o_indptr = p.q_indptr;
    p.request_indices = req_idx;
    p.qo_tile_indices = qo_tile;
    p.kv_tile_indices = kv_tile;
    p.kv_chunk_size = &hdr->kv_chunk_size;
    p.block_valid = valid;
    p.block_live = &hdr->block_live;
    p.o = static_cast<void*>(out);
    p.lse = nullptr;
    p.num_qo_heads = static_cast<i32>(qh);
    p.num_kv_heads = static_cast<i32>(kvh);
    p.page_size = static_cast<i32>(meta->page_size > 0u ? meta->page_size : 1u);
    p.q_stride_n = static_cast<i32>(qh * static_cast<u32>(D));
    p.q_stride_h = D;
    p.window_left = window_len > 0u ? static_cast<i32>(window_len) - 1 : -1;
    const float eff_scale = sm_scale > 0.f ? sm_scale : rsqrtf(static_cast<float>(D));
    p.scale_log2 = eff_scale * 1.4426950408889634f;
    p.partition = 0;
    p.stride_page = k_stride > 0u
        ? static_cast<i64>(k_stride)
        : static_cast<i64>(p.page_size) * static_cast<i64>(kvh) * D;

    PrefillMask pm{};
    if constexpr (MASK) {
        pm.bits = reinterpret_cast<const u8*>(meta->mask_bits);
        pm.indptr = reinterpret_cast<const i64*>(meta->mask_indptr);
        pm.origin = reinterpret_cast<const u32*>(meta->mask_origin);
    }
    paged_prefill_body<D, HND, CAUSAL, false, MASK, false>(p, PrefillSel{}, pm, FRONT);
}

template <int D, bool HND, bool CAUSAL, bool MASK, int FRONT = -1>
__global__ __launch_bounds__(512) void pie_paged_prefill_wide_mfma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k_pages,
    const bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    bf16* __restrict__ out,
    u32 max_work_items,
    u32 qh,
    u32 kvh,
    u32 window_len,
    u64 k_stride,
    float sm_scale
) {
    const auto* hdr = reinterpret_cast<const MfmaPrefillHeader*>(step_plan_slab);
    const i32* req_idx = reinterpret_cast<const i32*>(hdr + 1);
    const i32* qo_tile = req_idx + max_work_items;
    const i32* kv_tile = qo_tile + max_work_items;
    const u8* valid = reinterpret_cast<const u8*>(kv_tile + max_work_items);

    Paged p{};
    p.q = q;
    p.k = k_pages;
    p.v = v_pages;
    p.page_indices = reinterpret_cast<const i32*>(meta->kv_page_indices);
    p.page_indptr = reinterpret_cast<const i32*>(meta->kv_page_indptr);
    p.last_page_len = reinterpret_cast<const i32*>(meta->kv_last_page_lens);
    p.q_indptr = reinterpret_cast<const i32*>(meta->qo_indptr);
    p.o_indptr = p.q_indptr;
    p.request_indices = req_idx;
    p.qo_tile_indices = qo_tile;
    p.kv_tile_indices = kv_tile;
    p.kv_chunk_size = &hdr->kv_chunk_size;
    p.block_valid = valid;
    p.block_live = &hdr->block_live;
    p.o = static_cast<void*>(out);
    p.lse = nullptr;
    p.num_qo_heads = static_cast<i32>(qh);
    p.num_kv_heads = static_cast<i32>(kvh);
    p.page_size = static_cast<i32>(meta->page_size > 0u ? meta->page_size : 1u);
    p.q_stride_n = static_cast<i32>(qh * static_cast<u32>(D));
    p.q_stride_h = D;
    p.window_left = window_len > 0u ? static_cast<i32>(window_len) - 1 : -1;
    const float eff_scale = sm_scale > 0.f ? sm_scale : rsqrtf(static_cast<float>(D));
    p.scale_log2 = eff_scale * 1.4426950408889634f;
    p.partition = 0;
    p.stride_page = k_stride > 0u
        ? static_cast<i64>(k_stride)
        : static_cast<i64>(p.page_size) * static_cast<i64>(kvh) * D;

    PrefillMask pm{};
    if constexpr (MASK) {
        pm.bits = reinterpret_cast<const u8*>(meta->mask_bits);
        pm.indptr = reinterpret_cast<const i64*>(meta->mask_indptr);
        pm.origin = reinterpret_cast<const u32*>(meta->mask_origin);
    }
    paged_prefill_wide_body<D, HND, CAUSAL, MASK, false>(p, pm, FRONT);
}

}  // namespace pie::attn

__device__ __forceinline__ uint32_t paged_wave_max_u32(uint32_t v) {
    for (int o = pie::kWave / 2; o > 0; o >>= 1) {
        const uint32_t w = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), o));
        v = (w > v) ? w : v;
    }
    return v;
}

__device__ __forceinline__ uint32_t paged_wave_sum_u32(uint32_t v) {
    for (int o = pie::kWave / 2; o > 0; o >>= 1) {
        v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), o));
    }
    return v;
}

// One wavefront plans the step: its reductions are shuffles, so the chunk
// search runs no block barrier (a 256-thread block's 24 rounds of them
// cost ~13 us a call on MI300X). Lanes past the first wave leave.
extern "C" __global__ void pie_paged_mfma_decode_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t padded_batch,
    uint32_t max_lanes,
    uint32_t window_len,
    uint32_t max_splits_cap,
    uint32_t chunk_floor_tokens
) {
    (void)window_len;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = static_cast<uint32_t>(pie::kWave);
    if (tid >= wave) return;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    if (num_seqs > max_lanes) num_seqs = max_lanes;
    const uint32_t* qo_indptr = reinterpret_cast<const uint32_t*>(meta->qo_indptr);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t row_off = (win != nullptr)
        ? win->row_offset
        : ((num_seqs > 0u) ? qo_indptr[lane_off] : 0u);
    const uint32_t page_size = (meta->page_size > 0u) ? meta->page_size : 1u;

    auto* hdr = reinterpret_cast<pie::attn::MfmaDecodeHeader*>(step_plan_slab);
    int32_t* req_idx = reinterpret_cast<int32_t*>(hdr + 1);
    int32_t* kv_tile = req_idx + padded_batch;
    int32_t* o_indptr = kv_tile + padded_batch;
    uint8_t* valid = reinterpret_cast<uint8_t*>(o_indptr + (max_lanes + 1u));

    if (num_seqs == 0u) {
        for (uint32_t bx = tid; bx < padded_batch; bx += wave) {
            req_idx[bx] = static_cast<int32_t>(lane_off);
            kv_tile[bx] = 0;
            valid[bx] = 0u;
        }
        if (tid == 0u) {
            hdr->kv_chunk_size = static_cast<int32_t>(page_size);
            hdr->partition = 0;
            hdr->live_rows = 0u;
            hdr->row_offset = row_off;
            o_indptr[0] = 0;
        }
        return;
    }

    // Every lane's page count once: the first kPrepStaged in LDS, where the
    // chunk search's rounds re-read them (each round's global re-read was a
    // memory latency, ~1 us of the step's critical path), the rest re-read.
    constexpr uint32_t kPrepStaged = 2048u;
    __shared__ uint32_t staged[kPrepStaged];
    auto pages_of = [&](uint32_t s) -> uint32_t {
        if (s < kPrepStaged) return staged[s];
        const uint32_t lane = lane_off + s;
        const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
        return (p_cnt > 0u) ? p_cnt : 1u;
    };
    uint32_t local_max_p = 1u;
    for (uint32_t s = tid; s < num_seqs; s += wave) {
        const uint32_t lane = lane_off + s;
        const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
        const uint32_t eff = (p_cnt > 0u) ? p_cnt : 1u;
        if (s < kPrepStaged) staged[s] = eff;
        if (eff > local_max_p) local_max_p = eff;
    }
    const uint32_t max_pages = paged_wave_max_u32(local_max_p);
    __syncthreads();

    const uint32_t cap = (max_splits_cap == 0u) ? 1u : max_splits_cap;
    const uint32_t eff_floor_toks = (chunk_floor_tokens > 0u) ? chunk_floor_tokens : 64u;
    const uint32_t floor_pages = (eff_floor_toks >= page_size) ? (eff_floor_toks / page_size) : 1u;
    const uint32_t min_for_splits = (max_pages + cap - 1u) / cap;
    uint32_t lo = (floor_pages > min_for_splits) ? floor_pages : min_for_splits;
    if (num_seqs >= padded_batch) lo = max_pages;
    uint32_t hi = (max_pages > lo) ? max_pages : lo;
    // The smallest chunk in [lo, hi] whose chunks fit `padded_batch` (`hi`'s
    // do). Few sequences: every wave lane tests its own candidate, 64 a
    // round, and the first that fits bounds the next round (a few rounds
    // in place of a bisection's dozen, each a reduction). Many: bisection,
    // its sums spread over the wave. Both land the bisection's chunk: the
    // fit only loosens as the chunk grows.
    if (num_seqs <= 2u * wave && hi - lo < (1u << 20)) {
        while (lo < hi) {
            const uint32_t span = hi - lo;
            const uint32_t c = lo + static_cast<uint32_t>((static_cast<uint64_t>(span) * (tid + 1u)) / wave);
            uint32_t sum = 0u;
            for (uint32_t s = 0u; s < num_seqs && sum <= padded_batch; ++s) sum += (pages_of(s) + c - 1u) / c;
            const unsigned long long fit = __ballot(sum <= padded_batch);
            const uint32_t first = static_cast<uint32_t>(__ffsll(static_cast<long long>(fit)) - 1);
            const uint32_t below =
                first == 0u ? lo
                            : lo + static_cast<uint32_t>((static_cast<uint64_t>(span) * first) / wave) + 1u;
            hi = lo + static_cast<uint32_t>((static_cast<uint64_t>(span) * (first + 1u)) / wave);
            lo = below;
        }
    } else {
        for (int iter = 0; iter < 24 && lo < hi; ++iter) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t local_sum = 0u;
            for (uint32_t s = tid; s < num_seqs; s += wave) local_sum += (pages_of(s) + mid - 1u) / mid;
            if (paged_wave_sum_u32(local_sum) <= padded_batch) hi = mid;
            else lo = mid + 1u;
        }
    }

    // The work items in lane order, as the serial walk laid them: a
    // sequence's first item is the scan of the chunks before it, the items
    // and the offsets clamped at `padded_batch`. The sequences' ends staged,
    // every wave lane fills its own items (a sequence's run of them, written
    // by one lane, was most of the pass at a few long sequences).
    __shared__ uint32_t ends[kPrepStaged];
    const bool staged_ends = num_seqs <= kPrepStaged;
    if (tid == 0u) o_indptr[0] = 0;
    uint32_t base = 0u;
    for (uint32_t s0 = 0u; s0 < num_seqs; s0 += wave) {
        const uint32_t s = s0 + tid;
        uint32_t chunks = 0u;
        if (s < num_seqs) {
            chunks = (pages_of(s) + lo - 1u) / lo;
            if (chunks == 0u) chunks = 1u;
        }
        uint32_t incl = chunks;
        for (uint32_t o = 1u; o < wave; o <<= 1) {
            const uint32_t v = static_cast<uint32_t>(__shfl_up(static_cast<int>(incl), o));
            if (tid >= o) incl += v;
        }
        if (s < num_seqs) {
            const uint32_t end = base + incl;
            o_indptr[s + 1u] = static_cast<int32_t>(end < padded_batch ? end : padded_batch);
            if (staged_ends) {
                ends[s] = end;
            } else {
                const uint32_t first = end - chunks;
                const uint32_t lane = lane_off + s;
                for (uint32_t c = 0u; c < chunks && first + c < padded_batch; ++c) {
                    req_idx[first + c] = static_cast<int32_t>(lane);
                    kv_tile[first + c] = static_cast<int32_t>(c);
                    valid[first + c] = 1u;
                }
            }
        }
        base += static_cast<uint32_t>(__shfl(static_cast<int>(incl), static_cast<int>(wave - 1u)));
    }
    const uint32_t cursor = (base < padded_batch) ? base : padded_batch;
    if (staged_ends) {
        __syncthreads();
        for (uint32_t bx = tid; bx < cursor; bx += wave) {
            // The sequence whose items cover bx: the first end past it.
            uint32_t a = 0u, z = num_seqs - 1u;
            while (a < z) {
                const uint32_t m = (a + z) >> 1;
                if (ends[m] > bx) z = m;
                else a = m + 1u;
            }
            const uint32_t first = (a == 0u) ? 0u : ends[a - 1u];
            req_idx[bx] = static_cast<int32_t>(lane_off + a);
            kv_tile[bx] = static_cast<int32_t>(bx - first);
            valid[bx] = 1u;
        }
    }
    for (uint32_t bx = cursor + tid; bx < padded_batch; bx += wave) {
        req_idx[bx] = static_cast<int32_t>(lane_off);
        kv_tile[bx] = 0;
        valid[bx] = 0u;
    }
    if (tid == 0u) {
        hdr->kv_chunk_size = static_cast<int32_t>(lo * page_size);
        hdr->partition = (cursor > num_seqs) ? 1 : 0;
        hdr->live_rows = num_seqs;
        hdr->row_offset = row_off;
    }
}

extern "C" __global__ void pie_paged_mfma_prefill_prepare(
    const pie::PieSeqKvMeta* __restrict__ meta,
    void* __restrict__ step_plan_slab,
    const pie::PieWindow* __restrict__ win,
    uint32_t max_work_items,
    uint32_t group_size,
    uint32_t window_len
) {
    (void)window_len;
    if (threadIdx.x != 0u) return;
    const uint32_t lane_off = (win != nullptr) ? win->lane_offset : 0u;
    const uint32_t num_seqs = (win != nullptr) ? win->lanes : meta->num_seqs;
    const uint32_t* qo_indptr = reinterpret_cast<const uint32_t*>(meta->qo_indptr);

    auto* hdr = reinterpret_cast<pie::attn::MfmaPrefillHeader*>(step_plan_slab);
    int32_t* req_idx = reinterpret_cast<int32_t*>(hdr + 1);
    int32_t* qo_tile = req_idx + max_work_items;
    int32_t* kv_tile = qo_tile + max_work_items;
    uint8_t* valid = reinterpret_cast<uint8_t*>(kv_tile + max_work_items);

    uint32_t cursor = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const uint32_t lane = lane_off + s;
        const uint32_t q_len = qo_indptr[lane + 1u] - qo_indptr[lane];
        const uint32_t tiles = (q_len * group_size + 127u) / 128u;
        for (uint32_t qt = 0u; qt < tiles && cursor < max_work_items; ++qt) {
            req_idx[cursor] = static_cast<int32_t>(lane);
            qo_tile[cursor] = static_cast<int32_t>(qt);
            kv_tile[cursor] = 0;
            valid[cursor] = 1u;
            ++cursor;
        }
    }
    for (uint32_t bx = cursor; bx < max_work_items; ++bx) {
        req_idx[bx] = static_cast<int32_t>(lane_off);
        qo_tile[bx] = 0;
        kv_tile[bx] = 0;
        valid[bx] = 0u;
    }
    hdr->kv_chunk_size = 1;
    hdr->partition = 0;
    hdr->block_live = static_cast<int32_t>(cursor);
    hdr->_pad = 0u;
}
