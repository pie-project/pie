/*
 * Pie CUDA Paged Attention (`kernels/cuda/attn/paged.cu`) — v6 §2.3.
 *
 * Implements:
 * 1. `pie_paged_step_prepare`: Bounded 1-CTA (256 threads) shared-memory
 *    monotonic binary-search device tile planner executed STRICTLY ONCE PER
 *    STEP per shared `key` group right after `SeqKvMetaBuf` upload.
 *    Finds the minimum `kv_chunk` C >= 1 satisfying:
 *        sum_i q_i * ceil(min(kv_i, window) / C) <= max_work_items
 *    with `max_work_items >= bucket_rows + max_lanes`, guaranteeing overflow
 *    is structurally impossible across Decode, Ragged Prefill, MLA, and
 *    Sliding Window.
 * 2. `pie_paged_attn_bf16`: Online-softmax split-KV paged attention worker
 *    consuming `STEP_PLAN` work items (Decode, Ragged Prefill, Sliding Window,
 *    Causal / Non-Causal, GQA, Logit Softcap, Sinks).
 * 3. `pie_paged_merge_bf16`: Split-KV LSE merge landing final BF16 output.
 */

#include "pie_layout.cuh"
#include "device.cuh"

namespace pie::attn {

__device__ __forceinline__ float pie_exp2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float pie_log2_fast(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float4 pie_ldcg_f4(const float* p) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p));
    return v;
}

struct PagedWorkItem {
    uint32_t seq_idx;
    uint32_t q_row;
    uint32_t k_lo;
    uint32_t k_hi;
    uint32_t split_idx;
    uint32_t num_splits;
    uint32_t _pad0;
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
    // The most keys a row reads (0: every one its lane holds). A lane whose
    // mask is wide reads past its own key to its lane's end, so a window
    // bounds none of its rows' keys there.
    const uint32_t reach = (meta->mask_bits != 0u || ceiling != nullptr || floor_ != nullptr) ? 0u
        : causal != 0u ? window_len
        : (window_len > 0u && ahead >= 0 ? window_len + static_cast<uint32_t>(ahead) : 0u);
    __shared__ uint32_t s_max_kv;
    __shared__ uint32_t s_chosen_chunk;
    __shared__ uint32_t s_total_items;
    __shared__ uint32_t s_max_splits;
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
    const uint32_t cap = (max_splits_cap == 0u) ? 1u : max_splits_cap;
    const uint32_t* mask_origin_arr = reinterpret_cast<const uint32_t*>(meta->mask_origin);
    const int64_t* mask_indptr_arr = reinterpret_cast<const int64_t*>(meta->mask_indptr);

    // Rows bounded one by one take the general plan.
    const bool bounded = ceiling != nullptr || floor_ != nullptr;
    // Fast path 1: single-sequence 1-token decode (zero binary search, zero barriers).
    if (!bounded && num_seqs == 1u && total_q == 1u) {
        if (tid == 0u) {
            auto* hdr = reinterpret_cast<pie::attn::PagedStepPlanHeader*>(step_plan_slab);
            auto* items = reinterpret_cast<pie::attn::PagedWorkItem*>(hdr + 1);
            const uint32_t lane = lane_off;
            const uint32_t q_row = qo_indptr[lane];
            const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);
            const uint32_t k_hi_all = kv_len;
            const uint32_t k_lo_all =
                (window_len > 0u && kv_len > window_len) ? (kv_len - window_len) : 0u;
            const uint32_t span = (k_hi_all > k_lo_all) ? (k_hi_all - k_lo_all) : 0u;
            // Fan out 1 page (16 tokens) per CTA for single-sequence decode so
            // all SMs execute in parallel with 1 page per CTA and merge in-kernel.
            const uint32_t max_sp_cap = (cap < max_work_items) ? cap : max_work_items;
            const uint32_t min_for_cap = (span + max_sp_cap - 1u) / (max_sp_cap > 0u ? max_sp_cap : 1u);
            const uint32_t floor_chunk = (page_size >= 16u) ? page_size : 16u;
            uint32_t chunk = (floor_chunk > min_for_cap) ? floor_chunk : min_for_cap;
            if (chunk == 0u) chunk = 1u;
            const uint32_t splits = (span == 0u) ? 1u : ((span + chunk - 1u) / chunk);
            for (uint32_t sp = 0u; sp < splits && sp < max_work_items; ++sp) {
                const uint32_t klo = k_lo_all + sp * chunk;
                const uint32_t khi = (klo + chunk < k_hi_all) ? (klo + chunk) : k_hi_all;
                items[sp] = pie::attn::PagedWorkItem{lane, q_row, klo, khi, sp, splits, row_off, 0u};
            }
            hdr->num_work_items = (splits < max_work_items) ? splits : max_work_items;
            hdr->kv_chunk = chunk;
            hdr->max_splits = splits;
            if (prepare_counter != nullptr) {
                hdr->prepare_seq_counter = atomicAdd(prepare_counter, 1u) + 1u;
            }
        }
        return;
    }

    // Fast path 2: medium/large batch decode (`total_q > 16`, 1 token/seq):
    // SMs are already saturated across sequences so `splits = 1` always;
    // populate all work items in parallel across all 256 threads (zero serial loop).
    if (!bounded && total_q == num_seqs && total_q > 16u) {
        auto* hdr = reinterpret_cast<pie::attn::PagedStepPlanHeader*>(step_plan_slab);
        auto* items = reinterpret_cast<pie::attn::PagedWorkItem*>(hdr + 1);
        const uint32_t count = (num_seqs < max_work_items) ? num_seqs : max_work_items;
        for (uint32_t s = tid; s < count; s += blockDim.x) {
            const uint32_t lane = lane_off + s;
            const uint32_t q_row = qo_indptr[lane];
            const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);
            const uint32_t k_lo_all =
                (window_len > 0u && kv_len > window_len) ? (kv_len - window_len) : 0u;
            items[s] = pie::attn::PagedWorkItem{lane, q_row, k_lo_all, kv_len, 0u, 1u, row_off, 0u};
        }
        if (tid == 0u) {
            hdr->num_work_items = count;
            hdr->kv_chunk = 1u;
            hdr->max_splits = 1u;
            if (prepare_counter != nullptr) {
                hdr->prepare_seq_counter = atomicAdd(prepare_counter, 1u) + 1u;
            }
        }
        return;
    }

    // 1. Find maximum effective KV length across all active sequences.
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
        if (tid < stride) {
            if (s_reduce[tid + stride] > s_reduce[tid]) s_reduce[tid] = s_reduce[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) s_max_kv = s_reduce[0];
    __syncthreads();

    // 2. Monotonic binary search over chunk size C in [lo, s_max_kv] for minimum
    //    C such that sum_i q_i * ceil(eff_kv_i / C) <= max_work_items and
    //    ceil(s_max_kv / C) <= max_splits_cap.
    //    Keep `splits = 1` up to 256 tokens for small batches (`<= 16`), and
    //    always `splits = 1` for larger batches / prefill (`> 16`).
    const uint32_t min_for_splits = (s_max_kv + cap - 1u) / cap;
    uint32_t lo = (total_q <= 4u) ? 32u : ((total_q <= 16u) ? 128u : s_max_kv);
    if (min_for_splits > lo) lo = min_for_splits;
    uint32_t hi = s_max_kv;
    if (lo > hi) lo = hi;
    for (int iter = 0; iter < 24; ++iter) {
        if (lo >= hi) break;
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
        if (s_reduce[0] <= max_work_items) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_chosen_chunk = lo;
        auto* hdr = reinterpret_cast<pie::attn::PagedStepPlanHeader*>(step_plan_slab);
        auto* items = reinterpret_cast<pie::attn::PagedWorkItem*>(hdr + 1);
        uint32_t cursor = 0u;
        uint32_t max_sp = 1u;
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            const uint32_t lane = lane_off + s;
            const uint32_t q_start = qo_indptr[lane];
            const uint32_t q_end = qo_indptr[lane + 1u];
            const uint32_t q_len = q_end - q_start;
            const uint32_t p_cnt = kv_page_indptr[lane + 1u] - kv_page_indptr[lane];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[lane]);

            bool seq_wide = false;
            if (meta->mask_bits != 0u) {
                seq_wide = true;
                if (mask_origin_arr != nullptr) {
                    seq_wide = (mask_origin_arr[lane] >> 31) != 0u;
                }
                if (mask_indptr_arr != nullptr && mask_indptr_arr[lane] < 0) {
                    seq_wide = false;
                }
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
                const uint32_t splits = (span == 0u) ? 1u : ((span + s_chosen_chunk - 1u) / s_chosen_chunk);
                if (splits > max_sp) max_sp = splits;
                // No split is ever dropped, so a merge that counts its
                // splits always finishes: a row's span lies within its lane's
                // keys, or within its reach where one is set (a causal row's
                // window, or a window and its keys ahead; none where a mask
                // could widen a row or a bound move it), so its splits are at most
                // ceil(eff / chunk), whose sum over the rows the search held
                // to max_work_items (the whole lane, one split a row, fits:
                // the bucket's rows are at most max_work_items), and the
                // chunk is at least ceil(s_max_kv / cap), so none passes the
                // cap either.
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    if (cursor < max_work_items) {
                        const uint32_t klo = k_lo_all + sp * s_chosen_chunk;
                        const uint32_t khi = (klo + s_chosen_chunk < k_hi_all) ? (klo + s_chosen_chunk) : k_hi_all;
                        items[cursor] = pie::attn::PagedWorkItem{lane, q_row, klo, khi, sp, splits, row_off, qi};
                        ++cursor;
                    }
                }
            }
        }
        s_total_items = cursor;
        s_max_splits = max_sp;
        hdr->num_work_items = cursor;
        hdr->kv_chunk = s_chosen_chunk;
        hdr->max_splits = max_sp;
        if (prepare_counter != nullptr) {
            hdr->prepare_seq_counter = atomicAdd(prepare_counter, 1u) + 1u;
        }
    }
}

// Worker pass: each block processes one (work_item, q_head) pair using online
// softmax into split-KV scratch (`partial_buf` holds `partial_o` followed by
// `partial_lse`), or directly to `out` when `num_splits == 1`.
extern "C" __global__ void pie_paged_attn_bf16(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ sinks,
    float* __restrict__ partial_buf,
    uint32_t* __restrict__ split_counters,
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
    const uint64_t k_pstride = (k_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : k_page_stride_elems;
    const uint64_t v_pstride = (v_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : v_page_stride_elems;
    const pie::bf16* qr = q + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;

    // Cooperative warp/block online softmax over [item.k_lo, item.k_hi).
    // Each thread owns strided head_dim elements (fits in registers for head_dim <= 512).
    const uint32_t tid = threadIdx.x;
    float q_reg[8];
    float acc_reg[8];
    int n_regs = 0;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        q_reg[n_regs] = pie::bf16_to_f32(qr[d]);
        acc_reg[n_regs] = 0.0f;
        ++n_regs;
    }

    float m_max = -1.0e38f;
    float l_sum = 0.0f;
    if (sinks != nullptr && item.split_idx == 0u) {
        m_max = sinks[qh];
        l_sum = 1.0f;
    }

    __shared__ float s_dot_buf[32];
    __shared__ float s_score;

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
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            dot = fmaf(q_reg[ri++], pie::bf16_to_f32(kr[d]), dot);
        }
        for (int s = 16; s > 0; s >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, s);
        }
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5;
        if (lane == 0u) s_dot_buf[warp] = dot;
        __syncthreads();
        if (tid == 0u) {
            const uint32_t nw = (blockDim.x + 31u) >> 5;
            float tot = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) tot += s_dot_buf[w];
            float sc = tot * sm_scale;
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            s_score = sc;
        }
        __syncthreads();

        const float score = s_score;
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        ri = 0;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            acc_reg[ri] = fmaf(p, pie::bf16_to_f32(vr[d]), acc_reg[ri] * alpha);
            ++ri;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (item.num_splits == 1u) {
        pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;
        int ri = 0;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            orow[d] = pie::f32_to_bf16(acc_reg[ri++] * inv_l);
        }
    } else if (item.split_idx < max_splits_cap) {
        float* partial_o = partial_buf;
        float* partial_lse = partial_buf
            + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
        const uint32_t scratch_row = item.q_row - item._pad0;
        const size_t slot = (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
        float* po = partial_o + slot * head_dim;
        int ri = 0;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            po[d] = acc_reg[ri++] * inv_l;
        }
        if (tid == 0u) {
            partial_lse[slot] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1.0e38f;
        }
    }
}

// Fast 1-warp (32-thread) vectorized paged attention worker for `head_dim == 64`
// or `head_dim == 128`. Uses 32-bit/64-bit coalesced BF16 loads (`uint32_t` / `uint2`)
// and pure warp-shuffle `__shfl_xor_sync` reductions — ZERO `__syncthreads()` and
// ZERO shared memory traffic per KV token.
extern "C" __global__ void pie_paged_attn_bf16_warp(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ sinks,
    float* __restrict__ partial_buf,
    uint32_t* __restrict__ split_counters,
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
    const uint64_t k_pstride = (k_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : k_page_stride_elems;
    const uint64_t v_pstride = (v_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : v_page_stride_elems;
    const pie::bf16* qr = q + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;

    const uint32_t lane = threadIdx.x;
    const uint32_t elems_per_lane = head_dim >> 5;  // 2 for hd=64, 4 for hd=128
    const uint32_t d0 = lane * elems_per_lane;

    float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_reg[4] = {0.f, 0.f, 0.f, 0.f};
    if (elems_per_lane == 4u) {
        const uint2 qv = reinterpret_cast<const uint2*>(qr)[lane];
        const pie::bf16* qp = reinterpret_cast<const pie::bf16*>(&qv);
#pragma unroll
        for (int e = 0; e < 4; ++e) q_reg[e] = pie::bf16_to_f32(qp[e]);
    } else {
        const uint32_t qv = reinterpret_cast<const uint32_t*>(qr)[lane];
        const pie::bf16* qp = reinterpret_cast<const pie::bf16*>(&qv);
        q_reg[0] = pie::bf16_to_f32(qp[0]);
        q_reg[1] = pie::bf16_to_f32(qp[1]);
    }

    float m_max = -1.0e38f;
    float l_sum = 0.0f;
    if (sinks != nullptr && item.split_idx == 0u) {
        m_max = sinks[qh];
        l_sum = 1.0f;
    }

    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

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
        if (elems_per_lane == 4u) {
            const uint2 kv = reinterpret_cast<const uint2*>(kr)[lane];
            const pie::bf16* kp_b = reinterpret_cast<const pie::bf16*>(&kv);
#pragma unroll
            for (int e = 0; e < 4; ++e) dot = fmaf(q_reg[e], pie::bf16_to_f32(kp_b[e]), dot);
        } else {
            const uint32_t kv = reinterpret_cast<const uint32_t*>(kr)[lane];
            const pie::bf16* kp_b = reinterpret_cast<const pie::bf16*>(&kv);
            dot = fmaf(q_reg[0], pie::bf16_to_f32(kp_b[0]), dot);
            dot = fmaf(q_reg[1], pie::bf16_to_f32(kp_b[1]), dot);
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, s);
        }
        float score = dot * sm_scale;
        if (softcap > 0.0f) score = softcap * tanhf(score * inv_softcap);

        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        if (elems_per_lane == 4u) {
            const uint2 vv = reinterpret_cast<const uint2*>(vr)[lane];
            const pie::bf16* vp_b = reinterpret_cast<const pie::bf16*>(&vv);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_reg[e] = fmaf(p, pie::bf16_to_f32(vp_b[e]), acc_reg[e] * alpha);
            }
        } else {
            const uint32_t vv = reinterpret_cast<const uint32_t*>(vr)[lane];
            const pie::bf16* vp_b = reinterpret_cast<const pie::bf16*>(&vv);
            acc_reg[0] = fmaf(p, pie::bf16_to_f32(vp_b[0]), acc_reg[0] * alpha);
            acc_reg[1] = fmaf(p, pie::bf16_to_f32(vp_b[1]), acc_reg[1] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (item.num_splits == 1u) {
        pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;
        if (elems_per_lane == 4u) {
            pie::bf16 out4[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) out4[e] = pie::f32_to_bf16(acc_reg[e] * inv_l);
            reinterpret_cast<uint2*>(orow)[lane] = *reinterpret_cast<const uint2*>(out4);
        } else {
            pie::bf16 out2[2];
            out2[0] = pie::f32_to_bf16(acc_reg[0] * inv_l);
            out2[1] = pie::f32_to_bf16(acc_reg[1] * inv_l);
            reinterpret_cast<uint32_t*>(orow)[lane] = *reinterpret_cast<const uint32_t*>(out2);
        }
    } else if (item.split_idx < max_splits_cap) {
        float* partial_o = partial_buf;
        float* partial_lse = partial_buf
            + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
        const uint32_t scratch_row = item.q_row - item._pad0;
        const size_t slot = (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
        float* po = partial_o + slot * head_dim;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            po[d0 + e] = acc_reg[e] * inv_l;
        }
        if (lane == 0u) {
            partial_lse[slot] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1.0e38f;
        }
    }
}

namespace pie::attn {

// The in-kernel atomic split-KV merge (`use_gqa`) counts a row's finished
// splits in `split_counters`, a slab of its own that starts at zero and that
// the last split of each row leaves at zero again: no other kernel's scratch
// can leave a count there that no split then reaches.

// Compile-time specialized 4-warp (128-thread) KV-parallel + GQA-shared paged
// attention body. Template-parameterizing `GROUP` and `ELEMS` guarantees every
// `q_reg`, `acc_reg`, `m_max`, and `l_sum` stays 100% in GPU registers with
// ZERO local-memory stack spills.
template <uint32_t GROUP, uint32_t ELEMS>
__device__ __forceinline__ void paged_attn_bf16_gqa_impl(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ sinks,
    float* __restrict__ partial_buf,
    uint32_t* __restrict__ split_counters,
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
    const auto* hdr = reinterpret_cast<const PagedStepPlanHeader*>(step_plan_slab);
    const uint32_t wi = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    if (wi >= hdr->num_work_items || kvh >= kv_heads) return;

    const auto* items = reinterpret_cast<const PagedWorkItem*>(hdr + 1);
    const PagedWorkItem item = items[wi];
    const uint32_t page_size = meta->page_size;
    const uint32_t* kv_page_indices = reinterpret_cast<const uint32_t*>(meta->kv_page_indices);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t p_first = kv_page_indptr[item.seq_idx];

    const uint32_t qh0 = kvh * GROUP;
    const uint32_t kv_width = kv_heads * head_dim;
    const uint64_t k_pstride = (k_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : k_page_stride_elems;
    const uint64_t v_pstride = (v_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : v_page_stride_elems;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t d0 = lane * ELEMS;

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float sm_scale_log2 = sm_scale * kLog2E;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float q_reg[GROUP][ELEMS];
    float acc_reg[GROUP][ELEMS];
    const bool has_softcap = softcap > 0.0f;
    const float q_pre_scale = has_softcap ? 1.0f : sm_scale_log2;

    float m_max[GROUP];
    float l_sum[GROUP];
#pragma unroll
    for (uint32_t g = 0u; g < GROUP; ++g) {
        const pie::bf16* qr = q + (static_cast<size_t>(item.q_row) * q_heads + (qh0 + g)) * head_dim;
        if constexpr (ELEMS == 4u) {
            const uint2 qv = reinterpret_cast<const uint2*>(qr)[lane];
            const pie::bf16* qp = reinterpret_cast<const pie::bf16*>(&qv);
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                q_reg[g][e] = pie::bf16_to_f32(qp[e]) * q_pre_scale;
                acc_reg[g][e] = 0.0f;
            }
        } else {
            const uint32_t qv = reinterpret_cast<const uint32_t*>(qr)[lane];
            const pie::bf16* qp = reinterpret_cast<const pie::bf16*>(&qv);
            q_reg[g][0] = pie::bf16_to_f32(qp[0]) * q_pre_scale;
            q_reg[g][1] = pie::bf16_to_f32(qp[1]) * q_pre_scale;
            acc_reg[g][0] = 0.0f;
            acc_reg[g][1] = 0.0f;
        }
        if (sinks != nullptr && item.split_idx == 0u && warp == 0u) {
            m_max[g] = sinks[qh0 + g] * kLog2E;
            l_sum[g] = 1.0f;
        } else {
            m_max[g] = -1.0e38f;
            l_sum[g] = 0.0f;
        }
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
    const size_t head_base_off = is_hnd
        ? (static_cast<size_t>(kvh) * page_size * head_dim)
        : (static_cast<size_t>(kvh) * head_dim);
    const size_t tok_stride = is_hnd ? static_cast<size_t>(head_dim) : static_cast<size_t>(kv_width);

    if (item.k_lo < item.k_hi) {
        uint32_t p_idx = item.k_lo / page_size;
        uint32_t off = item.k_lo % page_size;
        uint32_t kp_base = item.k_lo - off;
        while (kp_base + off < item.k_hi) {
            const uint32_t page = kv_page_indices[p_first + p_idx];
            const uint32_t page_end =
                (kp_base + page_size < item.k_hi) ? page_size : (item.k_hi - kp_base);
            const pie::bf16* k_pbase = k_pages + static_cast<size_t>(page) * k_pstride + head_base_off;
            const pie::bf16* v_pbase = v_pages + static_cast<size_t>(page) * v_pstride + head_base_off;

            for (uint32_t t = off + warp; t < page_end; t += 4u) {
                const uint32_t kp = kp_base + t;
                if (custom_mask_ptr != nullptr && kp >= mask_origin) {
                    const uint64_t bit_off =
                        static_cast<uint64_t>(item._pad1) * mask_row_width + (kp - mask_origin);
                    if (((custom_mask_ptr[bit_off >> 3] >> (bit_off & 7u)) & 1u) == 0u) {
                        continue;
                    }
                }
                const pie::bf16* kr = k_pbase + static_cast<size_t>(t) * tok_stride;
                const pie::bf16* vr = v_pbase + static_cast<size_t>(t) * tok_stride;

                float kf[ELEMS];
                float vf[ELEMS];
                if constexpr (ELEMS == 4u) {
                    const uint2 kv_u = reinterpret_cast<const uint2*>(kr)[lane];
                    const uint2 vv_u = reinterpret_cast<const uint2*>(vr)[lane];
                    const pie::bf16* kb = reinterpret_cast<const pie::bf16*>(&kv_u);
                    const pie::bf16* vb = reinterpret_cast<const pie::bf16*>(&vv_u);
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        kf[e] = pie::bf16_to_f32(kb[e]);
                        vf[e] = pie::bf16_to_f32(vb[e]);
                    }
                } else {
                    const uint32_t kv_u = reinterpret_cast<const uint32_t*>(kr)[lane];
                    const uint32_t vv_u = reinterpret_cast<const uint32_t*>(vr)[lane];
                    const pie::bf16* kb = reinterpret_cast<const pie::bf16*>(&kv_u);
                    const pie::bf16* vb = reinterpret_cast<const pie::bf16*>(&vv_u);
                    kf[0] = pie::bf16_to_f32(kb[0]);
                    kf[1] = pie::bf16_to_f32(kb[1]);
                    vf[0] = pie::bf16_to_f32(vb[0]);
                    vf[1] = pie::bf16_to_f32(vb[1]);
                }

#pragma unroll
                for (uint32_t g = 0u; g < GROUP; ++g) {
                    float dot = fmaf(q_reg[g][0], kf[0], q_reg[g][1] * kf[1]);
                    if constexpr (ELEMS == 4u) {
                        dot = fmaf(q_reg[g][2], kf[2], dot);
                        dot = fmaf(q_reg[g][3], kf[3], dot);
                    }
#pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, s);
                    }
                    const float sc = has_softcap
                        ? (softcap * tanhf(dot * sm_scale * inv_softcap) * kLog2E)
                        : dot;
                    const float new_max = fmaxf(m_max[g], sc);
                    const float alpha = pie_exp2_fast(m_max[g] - new_max);
                    const float p = pie_exp2_fast(sc - new_max);
                    l_sum[g] = l_sum[g] * alpha + p;
                    m_max[g] = new_max;
                    acc_reg[g][0] = fmaf(p, vf[0], acc_reg[g][0] * alpha);
                    acc_reg[g][1] = fmaf(p, vf[1], acc_reg[g][1] * alpha);
                    if constexpr (ELEMS == 4u) {
                        acc_reg[g][2] = fmaf(p, vf[2], acc_reg[g][2] * alpha);
                        acc_reg[g][3] = fmaf(p, vf[3], acc_reg[g][3] * alpha);
                    }
                }
            }
            ++p_idx;
            kp_base += page_size;
            off = 0u;
        }
    }

    __shared__ float s_m[4][GROUP];
    __shared__ float s_l[4][GROUP];
    __shared__ float s_acc[4][ELEMS * 32u];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < GROUP; ++g) {
            s_m[warp][g] = m_max[g];
            s_l[warp][g] = l_sum[g];
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t g = 0u; g < GROUP; ++g) {
#pragma unroll
        for (uint32_t e = 0u; e < ELEMS; ++e) {
            s_acc[warp][d0 + e] = acc_reg[g][e];
        }
        __syncthreads();
        if (warp == 0u) {
            float mg = -1.0e38f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][g] > 0.0f && s_m[w][g] > mg) mg = s_m[w][g];
            }
            float w_scale[4];
            float l_tot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][g] > 0.0f) {
                    const float sc = exp2f(s_m[w][g] - mg);
                    w_scale[w] = sc;
                    l_tot += s_l[w][g] * sc;
                } else {
                    w_scale[w] = 0.0f;
                }
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float out_f[ELEMS];
#pragma unroll
            for (uint32_t e = 0u; e < ELEMS; ++e) out_f[e] = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float sc = w_scale[w];
                if (sc != 0.0f) {
#pragma unroll
                    for (uint32_t e = 0u; e < ELEMS; ++e) {
                        out_f[e] = fmaf(sc, s_acc[w][d0 + e], out_f[e]);
                    }
                }
            }
            const uint32_t qh = qh0 + g;
            if (item.num_splits == 1u) {
                pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;
                if constexpr (ELEMS == 4u) {
                    pie::bf16 out4[4];
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) out4[e] = pie::f32_to_bf16(out_f[e] * inv_l);
                    reinterpret_cast<uint2*>(orow)[lane] = *reinterpret_cast<const uint2*>(out4);
                } else {
                    pie::bf16 out2[2];
                    out2[0] = pie::f32_to_bf16(out_f[0] * inv_l);
                    out2[1] = pie::f32_to_bf16(out_f[1] * inv_l);
                    reinterpret_cast<uint32_t*>(orow)[lane] = *reinterpret_cast<const uint32_t*>(out2);
                }
            } else if (item.split_idx < max_splits_cap) {
                float* partial_o = partial_buf;
                float* partial_lse = partial_o
                    + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
                const uint32_t scratch_row = item.q_row - item._pad0;
                const size_t slot =
                    (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
                float* po = partial_o + slot * head_dim;
#pragma unroll
                for (uint32_t e = 0u; e < ELEMS; ++e) {
                    po[d0 + e] = out_f[e] * inv_l;
                }
                if (lane == 0u) {
                    partial_lse[slot] = (l_tot > 0.0f) ? (mg * kLn2 + logf(l_tot)) : -1.0e38f;
                }
            }
        }
        __syncthreads();
    }

    if (item.num_splits > 1u && item.split_idx < max_splits_cap) {
        const uint32_t scratch_row = item.q_row - item._pad0;
        const size_t total_slots = static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap;
        float* partial_o = partial_buf;
        float* partial_lse = partial_o + total_slots * head_dim;
        __threadfence();
        __shared__ uint32_t s_is_last;
        if (threadIdx.x == 0u) {
            const size_t cidx = static_cast<size_t>(scratch_row) * kv_heads + kvh;
            const uint32_t done = atomicAdd(&split_counters[cidx], 1u) + 1u;
            if (done == item.num_splits) {
                split_counters[cidx] = 0u;
                s_is_last = 1u;
            } else {
                s_is_last = 0u;
            }
        }
        __syncthreads();
        if (s_is_last && warp == 0u) {
            const uint32_t nsp = (item.num_splits < max_splits_cap) ? item.num_splits : max_splits_cap;
#pragma unroll
            for (uint32_t g = 0u; g < GROUP; ++g) {
                const uint32_t qh = qh0 + g;
                const size_t base_slot = (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap;
                float m = -1.0e38f;
                for (uint32_t sp = 0u; sp < nsp; ++sp) {
                    const float lse = __ldcg(&partial_lse[base_slot + sp]);
                    if (lse > m) m = lse;
                }
                float denom = 0.0f;
                float acc[ELEMS];
#pragma unroll
                for (uint32_t e = 0u; e < ELEMS; ++e) acc[e] = 0.0f;
                for (uint32_t sp = 0u; sp < nsp; ++sp) {
                    const float lse = __ldcg(&partial_lse[base_slot + sp]);
                    if (lse > -1.0e37f) {
                        const float w = expf(lse - m);
                        denom += w;
                        const float* po = partial_o + (base_slot + sp) * head_dim;
#pragma unroll
                        for (uint32_t e = 0u; e < ELEMS; ++e) {
                            acc[e] = fmaf(w, __ldcg(&po[d0 + e]), acc[e]);
                        }
                    }
                }
                const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * head_dim;
                if constexpr (ELEMS == 4u) {
                    pie::bf16 out4[4];
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) out4[e] = pie::f32_to_bf16(acc[e] * inv_d);
                    reinterpret_cast<uint2*>(orow)[lane] = *reinterpret_cast<const uint2*>(out4);
                } else {
                    pie::bf16 out2[2];
                    out2[0] = pie::f32_to_bf16(acc[0] * inv_d);
                    out2[1] = pie::f32_to_bf16(acc[1] * inv_d);
                    reinterpret_cast<uint32_t*>(orow)[lane] = *reinterpret_cast<const uint32_t*>(out2);
                }
            }
        }
    }
}

// 16-subwarp (256-thread, 16 threads/token, `uint4` 128-bit coalesced loads)
// GQA-shared paged attention for `head_dim == 128`. Processes a full 16-token
// KV page per iteration with 4-step half-warp shuffles, single-barrier parallel
// per-head epilogue merge (for `GROUP <= 4`), in-kernel atomic split-KV merge,
// and zero local-memory register spills.
template <uint32_t GROUP>
__device__ __forceinline__ void paged_attn_bf16_gqa_d128_impl(
    const pie::bf16* __restrict__ q,
    const pie::bf16* __restrict__ k_pages,
    const pie::bf16* __restrict__ v_pages,
    const pie::PieSeqKvMeta* __restrict__ meta,
    const void* __restrict__ step_plan_slab,
    const float* __restrict__ sinks,
    float* __restrict__ partial_buf,
    uint32_t* __restrict__ split_counters,
    pie::bf16* __restrict__ out,
    uint32_t bucket_rows,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint64_t k_page_stride_elems,
    uint64_t v_page_stride_elems,
    float sm_scale,
    float softcap,
    uint32_t max_splits_cap
) {
    const auto* hdr = reinterpret_cast<const PagedStepPlanHeader*>(step_plan_slab);
    const uint32_t wi = blockIdx.x;
    const uint32_t kvh = blockIdx.y;
    if (wi >= hdr->num_work_items || kvh >= kv_heads) return;

    const auto* items = reinterpret_cast<const PagedWorkItem*>(hdr + 1);
    const PagedWorkItem item = items[wi];
    const uint32_t page_size = meta->page_size;
    const uint32_t* kv_page_indices = reinterpret_cast<const uint32_t*>(meta->kv_page_indices);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t p_first = kv_page_indptr[item.seq_idx];

    const uint32_t qh0 = kvh * GROUP;
    const uint32_t kv_width = kv_heads * 128u;
    const uint64_t k_pstride = (k_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : k_page_stride_elems;
    const uint64_t v_pstride = (v_page_stride_elems == 0u)
        ? (static_cast<uint64_t>(page_size) * kv_width)
        : v_page_stride_elems;

    const uint32_t slane = threadIdx.x & 15u;  // 0..15 (each owns 8 BF16 = 16 bytes)
    const uint32_t sw = threadIdx.x >> 4;      // 0..15 (16 tokens = 1 full page!)
    const uint32_t d0 = slane * 8u;
    const uint32_t half_mask = (sw & 1u) ? 0xffff0000u : 0x0000ffffu;

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float sm_scale_log2 = sm_scale * kLog2E;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    const bool has_softcap = softcap > 0.0f;
    const float q_pre_scale = has_softcap ? 1.0f : sm_scale_log2;

    float q_reg[GROUP][8];
    float acc_reg[GROUP][8];
    float m_max[GROUP];
    float l_sum[GROUP];
#pragma unroll
    for (uint32_t g = 0u; g < GROUP; ++g) {
        const pie::bf16* qr = q + (static_cast<size_t>(item.q_row) * q_heads + (qh0 + g)) * 128u;
        const uint4 qv = reinterpret_cast<const uint4*>(qr)[slane];
        const pie::bf16* qp = reinterpret_cast<const pie::bf16*>(&qv);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            q_reg[g][e] = pie::bf16_to_f32(qp[e]) * q_pre_scale;
            acc_reg[g][e] = 0.0f;
        }
        if (sinks != nullptr && item.split_idx == 0u && sw == 0u) {
            m_max[g] = sinks[qh0 + g] * kLog2E;
            l_sum[g] = 1.0f;
        } else {
            m_max[g] = -1.0e38f;
            l_sum[g] = 0.0f;
        }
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
    const size_t head_base_off = is_hnd
        ? (static_cast<size_t>(kvh) * page_size * 128u)
        : (static_cast<size_t>(kvh) * 128u);
    const size_t tok_stride = is_hnd ? 128u : static_cast<size_t>(kv_width);

    if (item.k_lo < item.k_hi) {
        uint32_t p_idx = item.k_lo / page_size;
        uint32_t off = item.k_lo % page_size;
        uint32_t kp_base = item.k_lo - off;
        while (kp_base + off < item.k_hi) {
            const uint32_t page = kv_page_indices[p_first + p_idx];
            const uint32_t page_end =
                (kp_base + page_size < item.k_hi) ? page_size : (item.k_hi - kp_base);
            const pie::bf16* k_pbase = k_pages + static_cast<size_t>(page) * k_pstride + head_base_off;
            const pie::bf16* v_pbase = v_pages + static_cast<size_t>(page) * v_pstride + head_base_off;

            for (uint32_t t = off + sw; t < page_end; t += 16u) {
                const uint32_t kp = kp_base + t;
                if (custom_mask_ptr != nullptr && kp >= mask_origin) {
                    const uint64_t bit_off =
                        static_cast<uint64_t>(item._pad1) * mask_row_width + (kp - mask_origin);
                    if (((custom_mask_ptr[bit_off >> 3] >> (bit_off & 7u)) & 1u) == 0u) {
                        continue;
                    }
                }
                const pie::bf16* kr = k_pbase + static_cast<size_t>(t) * tok_stride;
                const pie::bf16* vr = v_pbase + static_cast<size_t>(t) * tok_stride;

                const uint4 kv_u = reinterpret_cast<const uint4*>(kr)[slane];
                const uint4 vv_u = reinterpret_cast<const uint4*>(vr)[slane];
                const pie::bf16* kb = reinterpret_cast<const pie::bf16*>(&kv_u);
                const pie::bf16* vb = reinterpret_cast<const pie::bf16*>(&vv_u);
                float kf[8];
                float vf[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    kf[e] = pie::bf16_to_f32(kb[e]);
                    vf[e] = pie::bf16_to_f32(vb[e]);
                }

#pragma unroll
                for (uint32_t g = 0u; g < GROUP; ++g) {
                    float dot = q_reg[g][0] * kf[0];
#pragma unroll
                    for (uint32_t e = 1u; e < 8u; ++e) {
                        dot = fmaf(q_reg[g][e], kf[e], dot);
                    }
#pragma unroll
                    for (int s = 8; s > 0; s >>= 1) {
                        dot += __shfl_xor_sync(half_mask, dot, s);
                    }
                    const float sc = has_softcap
                        ? (softcap * tanhf(dot * sm_scale * inv_softcap) * kLog2E)
                        : dot;
                    const float new_max = fmaxf(m_max[g], sc);
                    const float alpha = pie_exp2_fast(m_max[g] - new_max);
                    const float p = pie_exp2_fast(sc - new_max);
                    l_sum[g] = l_sum[g] * alpha + p;
                    m_max[g] = new_max;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        acc_reg[g][e] = fmaf(p, vf[e], acc_reg[g][e] * alpha);
                    }
                }
            }
            ++p_idx;
            kp_base += page_size;
            off = 0u;
        }
    }

    __shared__ float s_m[16][GROUP];
    __shared__ float s_l[16][GROUP];
    if constexpr (GROUP <= 4u) {
        // Single-barrier parallel per-head merge (`GROUP <= 4`: 8..32 KiB SMEM).
        __shared__ float s_acc[16][GROUP][128];
#pragma unroll
        for (uint32_t g = 0u; g < GROUP; ++g) {
            if (slane == 0u) {
                s_m[sw][g] = m_max[g];
                s_l[sw][g] = l_sum[g];
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_acc[sw][g][d0 + e] = acc_reg[g][e];
            }
        }
        __syncthreads();

        if (sw < GROUP) {
            const uint32_t g = sw;
            float mg = -1.0e38f;
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                if (s_l[w][g] > 0.0f && s_m[w][g] > mg) mg = s_m[w][g];
            }
            float l_tot = 0.0f;
            float out_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                if (s_l[w][g] > 0.0f) {
                    const float sc = pie_exp2_fast(s_m[w][g] - mg);
                    l_tot += s_l[w][g] * sc;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        out_f[e] = fmaf(sc, s_acc[w][g][d0 + e], out_f[e]);
                    }
                }
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const uint32_t qh = qh0 + g;
            if (item.num_splits == 1u) {
                pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * 128u;
                pie::bf16 out8[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) out8[e] = pie::f32_to_bf16(out_f[e] * inv_l);
                reinterpret_cast<uint4*>(orow)[slane] = *reinterpret_cast<const uint4*>(out8);
            } else if (item.split_idx < max_splits_cap) {
                float* partial_o = partial_buf;
                float* partial_lse = partial_o
                    + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * 128u;
                const uint32_t scratch_row = item.q_row - item._pad0;
                const size_t slot =
                    (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
                float* po = partial_o + slot * 128u + d0;
                reinterpret_cast<float4*>(po)[0] = make_float4(
                    out_f[0] * inv_l, out_f[1] * inv_l, out_f[2] * inv_l, out_f[3] * inv_l);
                reinterpret_cast<float4*>(po)[1] = make_float4(
                    out_f[4] * inv_l, out_f[5] * inv_l, out_f[6] * inv_l, out_f[7] * inv_l);
                if (slane == 0u) {
                    partial_lse[slot] = (l_tot > 0.0f) ? (mg + pie_log2_fast(l_tot)) : -1.0e38f;
                }
            }
        }
    } else {
        // `GROUP == 8`: reuse 8 KiB accumulator buffer across heads to stay well
        // under the 48 KiB default static SMEM limit.
        __shared__ float s_acc[16][128];
        if (slane == 0u) {
#pragma unroll
            for (uint32_t g = 0u; g < GROUP; ++g) {
                s_m[sw][g] = m_max[g];
                s_l[sw][g] = l_sum[g];
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t g = 0u; g < GROUP; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s_acc[sw][d0 + e] = acc_reg[g][e];
            }
            __syncthreads();
            if (sw == 0u) {
                float mg = -1.0e38f;
#pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    if (s_l[w][g] > 0.0f && s_m[w][g] > mg) mg = s_m[w][g];
                }
                float l_tot = 0.0f;
                float out_f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    if (s_l[w][g] > 0.0f) {
                        const float sc = pie_exp2_fast(s_m[w][g] - mg);
                        l_tot += s_l[w][g] * sc;
#pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            out_f[e] = fmaf(sc, s_acc[w][d0 + e], out_f[e]);
                        }
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                const uint32_t qh = qh0 + g;
                if (item.num_splits == 1u) {
                    pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * 128u;
                    pie::bf16 out8[8];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) out8[e] = pie::f32_to_bf16(out_f[e] * inv_l);
                    reinterpret_cast<uint4*>(orow)[slane] = *reinterpret_cast<const uint4*>(out8);
                } else if (item.split_idx < max_splits_cap) {
                    float* partial_o = partial_buf;
                    float* partial_lse = partial_o
                        + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * 128u;
                    const uint32_t scratch_row = item.q_row - item._pad0;
                    const size_t slot =
                        (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap + item.split_idx;
                    const float* po = partial_o + slot * 128u;
                    (void)po;
                    float* po_w = partial_o + slot * 128u + d0;
                    reinterpret_cast<float4*>(po_w)[0] = make_float4(
                        out_f[0] * inv_l, out_f[1] * inv_l, out_f[2] * inv_l, out_f[3] * inv_l);
                    reinterpret_cast<float4*>(po_w)[1] = make_float4(
                        out_f[4] * inv_l, out_f[5] * inv_l, out_f[6] * inv_l, out_f[7] * inv_l);
                    if (slane == 0u) {
                        partial_lse[slot] = (l_tot > 0.0f) ? (mg + pie_log2_fast(l_tot)) : -1.0e38f;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (item.num_splits > 1u && item.split_idx < max_splits_cap) {
        __syncthreads();
        const uint32_t scratch_row = item.q_row - item._pad0;
        const size_t total_slots = static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap;
        float* partial_o = partial_buf;
        float* partial_lse = partial_o + total_slots * 128u;
        __threadfence();
        __shared__ uint32_t s_is_last;
        if (threadIdx.x == 0u) {
            const size_t cidx = static_cast<size_t>(scratch_row) * kv_heads + kvh;
            const uint32_t done = atomicAdd(&split_counters[cidx], 1u) + 1u;
            if (done == item.num_splits) {
                split_counters[cidx] = 0u;
                s_is_last = 1u;
            } else {
                s_is_last = 0u;
            }
        }
        __syncthreads();
        if (s_is_last && sw < GROUP) {
            const uint32_t g = sw;
            const uint32_t nsp = (item.num_splits < max_splits_cap) ? item.num_splits : max_splits_cap;
            const uint32_t qh = qh0 + g;
            const size_t base_slot = (static_cast<size_t>(scratch_row) * q_heads + qh) * max_splits_cap;
            float m = -1.0e38f;
            for (uint32_t sp = 0u; sp < nsp; ++sp) {
                const float lse = __ldcg(&partial_lse[base_slot + sp]);
                if (lse > m) m = lse;
            }
            float denom = 0.0f;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t sp = 0u; sp < nsp; ++sp) {
                const float lse = __ldcg(&partial_lse[base_slot + sp]);
                if (lse > -1.0e37f) {
                    const float w = pie_exp2_fast(lse - m);
                    denom += w;
                    const float* po = partial_o + (base_slot + sp) * 128u + d0;
                    const float4 v0 = pie_ldcg_f4(po);
                    const float4 v1 = pie_ldcg_f4(po + 4);
                    acc[0] = fmaf(w, v0.x, acc[0]);
                    acc[1] = fmaf(w, v0.y, acc[1]);
                    acc[2] = fmaf(w, v0.z, acc[2]);
                    acc[3] = fmaf(w, v0.w, acc[3]);
                    acc[4] = fmaf(w, v1.x, acc[4]);
                    acc[5] = fmaf(w, v1.y, acc[5]);
                    acc[6] = fmaf(w, v1.z, acc[6]);
                    acc[7] = fmaf(w, v1.w, acc[7]);
                }
            }
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            pie::bf16* orow = out + (static_cast<size_t>(item.q_row) * q_heads + qh) * 128u;
            pie::bf16 out8[8];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) out8[e] = pie::f32_to_bf16(acc[e] * inv_d);
            reinterpret_cast<uint4*>(orow)[slane] = *reinterpret_cast<const uint4*>(out8);
        }
    }
}

}  // namespace pie::attn

// Specialized KV-parallel + GQA-shared paged attention entry points for
// `head_dim in {64, 128}` and `group_size in {1, 2, 4, 8}`, selected at
// `load()` time by `attn.poem` so each variant gets its exact minimal register
// count and shared-memory footprint (no cross-case register/SMEM bloat).
#define PIE_PAGED_GQA_ARGS                                                            \
    const pie::bf16* __restrict__ q,                                                  \
    const pie::bf16* __restrict__ k_pages,                                            \
    const pie::bf16* __restrict__ v_pages,                                            \
    const pie::PieSeqKvMeta* __restrict__ meta,                                       \
    const void* __restrict__ step_plan_slab,                                          \
    const float* __restrict__ sinks,                                                  \
    float* __restrict__ partial_buf,                                                  \
    uint32_t* __restrict__ split_counters,                                            \
    pie::bf16* __restrict__ out,                                                      \
    uint32_t bucket_rows,                                                             \
    uint32_t q_heads,                                                                 \
    uint32_t kv_heads,                                                                \
    uint32_t head_dim,                                                                \
    uint64_t k_page_stride_elems,                                                     \
    uint64_t v_page_stride_elems,                                                     \
    float sm_scale,                                                                   \
    float softcap,                                                                    \
    uint32_t max_splits_cap

extern "C" __global__ __launch_bounds__(256) void pie_paged_attn_bf16_gqa_d128_g1(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    (void)head_dim;
    pie::attn::paged_attn_bf16_gqa_d128_impl<1u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(256) void pie_paged_attn_bf16_gqa_d128_g2(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    (void)head_dim;
    pie::attn::paged_attn_bf16_gqa_d128_impl<2u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(256) void pie_paged_attn_bf16_gqa_d128_g4(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    (void)head_dim;
    pie::attn::paged_attn_bf16_gqa_d128_impl<4u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(256) void pie_paged_attn_bf16_gqa_d128_g8(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    (void)head_dim;
    pie::attn::paged_attn_bf16_gqa_d128_impl<8u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(128) void pie_paged_attn_bf16_gqa_d64_g1(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    pie::attn::paged_attn_bf16_gqa_impl<1u, 2u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, head_dim, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(128) void pie_paged_attn_bf16_gqa_d64_g2(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    pie::attn::paged_attn_bf16_gqa_impl<2u, 2u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, head_dim, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(128) void pie_paged_attn_bf16_gqa_d64_g4(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    pie::attn::paged_attn_bf16_gqa_impl<4u, 2u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, head_dim, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}
extern "C" __global__ __launch_bounds__(128) void pie_paged_attn_bf16_gqa_d64_g8(PIE_PAGED_GQA_ARGS) {
    // A programmatic dependent (`kernel.pdl`): touch nothing until the
    // producer is done; this kernel's own dependents may launch from here.
    pie::pdl_wait();
    pie::pdl_launch();
    pie::attn::paged_attn_bf16_gqa_impl<8u, 2u>(q, k_pages, v_pages, meta, step_plan_slab, sinks, partial_buf, split_counters, out, bucket_rows, q_heads, kv_heads, head_dim, k_page_stride_elems, v_page_stride_elems, sm_scale, softcap, max_splits_cap);
}

#undef PIE_PAGED_GQA_ARGS

// Merge pass: combines split-KV partials for rows whose `num_splits > 1`.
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

    // Find num_splits and fire-wide `out_row` for scratch row `row` by scanning
    // work items with `split_idx == 0`.
    const auto* items = reinterpret_cast<const pie::attn::PagedWorkItem*>(hdr + 1);
    uint32_t num_splits = 0u;
    uint32_t out_row = row;
    for (uint32_t i = 0u; i < hdr->num_work_items; ++i) {
        if ((items[i].q_row - items[i]._pad0) == row && items[i].split_idx == 0u) {
            num_splits = items[i].num_splits;
            out_row = items[i].q_row;
            break;
        }
    }
    if (num_splits <= 1u) return;
    if (num_splits > max_splits_cap) num_splits = max_splits_cap;

    const float* partial_o = partial_buf;
    const float* partial_lse = partial_buf
        + static_cast<size_t>(bucket_rows) * q_heads * max_splits_cap * head_dim;
    const size_t base_slot = (static_cast<size_t>(row) * q_heads + qh) * max_splits_cap;
    float m_max = -1.0e38f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        m_max = fmaxf(m_max, partial_lse[base_slot + sp]);
    }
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
            if (lse > -1.0e37f) {
                const float w = expf(lse - m_max) * inv_l;
                acc = fmaf(w, partial_o[(base_slot + sp) * head_dim + d], acc);
            }
        }
        orow[d] = pie::f32_to_bf16(acc);
    }
}
