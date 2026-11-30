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
    uint32_t max_work_items,
    uint32_t window_len,
    uint32_t causal,
    uint32_t max_splits_cap,
    uint32_t* __restrict__ prepare_counter
) {
    __shared__ uint32_t s_max_kv;
    __shared__ uint32_t s_chosen_chunk;
    __shared__ uint32_t s_total_items;
    __shared__ uint32_t s_max_splits;
    __shared__ uint32_t s_reduce[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t num_seqs = meta->num_seqs;
    const uint32_t page_size = meta->page_size;
    const uint32_t* qo_indptr = reinterpret_cast<const uint32_t*>(meta->qo_indptr);
    const uint32_t* kv_page_indptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t* kv_last_page_lens = reinterpret_cast<const uint32_t*>(meta->kv_last_page_lens);

    // 1. Find maximum effective KV length across all sequences.
    uint32_t local_max_kv = 1u;
    for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
        const uint32_t p_cnt = kv_page_indptr[s + 1u] - kv_page_indptr[s];
        const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[s]);
        const uint32_t eff = (window_len > 0u && kv_len > window_len) ? window_len : kv_len;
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
    const uint32_t cap = (max_splits_cap == 0u) ? 1u : max_splits_cap;
    const uint32_t min_for_splits = (s_max_kv + cap - 1u) / cap;
    uint32_t lo = (s_max_kv < 64u) ? 1u : 64u;
    if (min_for_splits > lo) lo = min_for_splits;
    uint32_t hi = s_max_kv;
    if (lo > hi) lo = hi;
    for (int iter = 0; iter < 24; ++iter) {
        if (lo >= hi) break;
        const uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t local_sum = 0u;
        for (uint32_t s = tid; s < num_seqs; s += blockDim.x) {
            const uint32_t q_len = qo_indptr[s + 1u] - qo_indptr[s];
            const uint32_t p_cnt = kv_page_indptr[s + 1u] - kv_page_indptr[s];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[s]);
            const uint32_t eff = (window_len > 0u && kv_len > window_len) ? window_len : kv_len;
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
            const uint32_t q_start = qo_indptr[s];
            const uint32_t q_end = qo_indptr[s + 1u];
            const uint32_t q_len = q_end - q_start;
            const uint32_t p_cnt = kv_page_indptr[s + 1u] - kv_page_indptr[s];
            const uint32_t kv_len = (p_cnt == 0u) ? 0u : ((p_cnt - 1u) * page_size + kv_last_page_lens[s]);

            for (uint32_t qi = 0u; qi < q_len; ++qi) {
                const uint32_t q_row = q_start + qi;
                const uint32_t q_abs = (kv_len >= q_len) ? (kv_len - q_len + qi) : qi;
                uint32_t k_hi_all = causal ? (q_abs + 1u) : kv_len;
                if (k_hi_all > kv_len) k_hi_all = kv_len;
                const uint32_t k_lo_all =
                    (window_len > 0u && k_hi_all > window_len) ? (k_hi_all - window_len) : 0u;
                const uint32_t span = (k_hi_all > k_lo_all) ? (k_hi_all - k_lo_all) : 0u;
                const uint32_t splits = (span == 0u) ? 1u : ((span + s_chosen_chunk - 1u) / s_chosen_chunk);
                if (splits > max_sp) max_sp = splits;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    if (cursor < max_work_items) {
                        const uint32_t klo = k_lo_all + sp * s_chosen_chunk;
                        const uint32_t khi = (klo + s_chosen_chunk < k_hi_all) ? (klo + s_chosen_chunk) : k_hi_all;
                        items[cursor] = pie::attn::PagedWorkItem{s, q_row, klo, khi, sp, splits, 0u, 0u};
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

    for (uint32_t kp = item.k_lo; kp < item.k_hi; ++kp) {
        const uint32_t page = kv_page_indices[p_first + (kp / page_size)];
        const uint32_t off = kp % page_size;
        const pie::bf16* kr = k_pages
            + static_cast<size_t>(page) * k_pstride
            + static_cast<size_t>(off) * kv_width
            + static_cast<size_t>(kvh) * head_dim;
        const pie::bf16* vr = v_pages
            + static_cast<size_t>(page) * v_pstride
            + static_cast<size_t>(off) * kv_width
            + static_cast<size_t>(kvh) * head_dim;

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
        const size_t slot = (static_cast<size_t>(item.q_row) * q_heads + qh) * max_splits_cap + item.split_idx;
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

    for (uint32_t kp = item.k_lo; kp < item.k_hi; ++kp) {
        const uint32_t page = kv_page_indices[p_first + (kp / page_size)];
        const uint32_t off = kp % page_size;
        const size_t kv_off = static_cast<size_t>(off) * kv_width + static_cast<size_t>(kvh) * head_dim;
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
        const size_t slot = (static_cast<size_t>(item.q_row) * q_heads + qh) * max_splits_cap + item.split_idx;
        float* po = partial_o + slot * head_dim;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            po[d0 + e] = acc_reg[e] * inv_l;
        }
        if (lane == 0u) {
            partial_lse[slot] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1.0e38f;
        }
    }
}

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

    // Find num_splits for `row` by scanning work items with `split_idx == 0`.
    const auto* items = reinterpret_cast<const pie::attn::PagedWorkItem*>(hdr + 1);
    uint32_t num_splits = 0u;
    for (uint32_t i = 0u; i < hdr->num_work_items; ++i) {
        if (items[i].q_row == row && items[i].split_idx == 0u) {
            num_splits = items[i].num_splits;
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

    pie::bf16* orow = out + (static_cast<size_t>(row) * q_heads + qh) * head_dim;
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
