// The native entry of `attn.poem`'s FA3 arm: causal paged prefill on Hopper
// through FlashAttention-3's forward kernel (vendored under `vendor/fa3`,
// BSD-3), bf16, 256-wide heads, grouped-query heads packed, pie's pages
// (NHD, any page size: FA3's cp.async paged path).
//
// The launch pass's arguments arrive packed as a kernel launch would take
// them (`params[i]` points at argument i), in this order:
//   0 q          [token][qo head][256], rows as the step's qo_indptr counts them
//   1 k, 2 v     pages [page][cell][kv head][256], `page_stride` elements apart
//   3 meta       PieSeqKvMeta (device)
//   4 win        PieWindow (device, may be null: every lane)
//   5 out        as q
//   6 scratch    the pass's scratch: fa3_scratch_bytes(lanes, max_pages)
//   7 i32 qo heads   8 i32 kv heads   9 i32 lanes (the bucket's most)
//  10 i32 max pages per request      11 i32 page size
//  12 u64 page stride (elements; 0: packed)   13 f32 softmax scale
//  14 i32 has_mask: the step may carry a mask plane; its lanes that read
//     one (bits, or rows both ways) are left to `attn/prefill_sm90.cu`,
//     launched beside this with `masked_lanes_only`
//  15 i32 the pool's pages (k and v span them; FA3 shapes its K and V by it)
//
// Everything the step varies (lanes, lengths, pages) is read on the device:
// the host side is the same at every replay of a captured graph.
#include "flash.h"
#include "cutlass/numeric_types.h"
#include <cuda_runtime.h>
#include <cstdint>

template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA>
void run_mha_fwd_(Flash_fwd_params &params, cudaStream_t stream);

namespace {

struct SeqKvMeta {  // pie_layout.cuh's PieSeqKvMeta
    uint64_t qo_indptr, kv_page_indices, kv_page_indptr, kv_last_page_lens, kv_len;
    uint64_t mask_indptr, mask_origin, mask_bits;
    uint32_t num_seqs, page_size, max_pages_per_seq, flags;
};
struct Window {  // pie_layout.cuh's PieWindow
    uint32_t live_rows, row_offset, lanes, lane_offset;
};

constexpr int round4(int n) { return (n + 3) / 4 * 4; }

// The scratch: FA3's scheduler vectors and tile semaphore, then the
// batch's q offsets, its q and key counts and its page table, lanes x max_pages.
struct Layout {
    int sched_ints, cu_q, used_q, used_k, table;
    long long bytes;
    Layout(int lanes, int max_pages) {
        const int b4 = round4(lanes);
        sched_ints = 4 * b4 + 4;
        cu_q = sched_ints;
        used_q = cu_q + round4(lanes + 1);
        used_k = used_q + b4;
        table = used_k + b4;
        bytes = (static_cast<long long>(table) + static_cast<long long>(lanes) * max_pages) * 4;
    }
};

// pie's step metadata as FA3 reads a varlen paged batch: lane b of the
// window is batch b; past the window's lanes, and a lane a mask plane
// shapes (as `prefill_sm90.cu` reads it), empty batches.
__global__ void fa3_batch(const SeqKvMeta* __restrict__ meta, const Window* __restrict__ win,
                          int lanes_cap, int max_pages, int has_mask, int* __restrict__ cu_q,
                          int* __restrict__ used_q, int* __restrict__ used_k, int* __restrict__ table) {
    const uint32_t* qo = reinterpret_cast<const uint32_t*>(meta->qo_indptr);
    const uint32_t* idx = reinterpret_cast<const uint32_t*>(meta->kv_page_indices);
    const uint32_t* ptr = reinterpret_cast<const uint32_t*>(meta->kv_page_indptr);
    const uint32_t* last = reinterpret_cast<const uint32_t*>(meta->kv_last_page_lens);
    const int lo = win != nullptr ? static_cast<int>(win->lane_offset) : 0;
    const int lanes = min(lanes_cap, win != nullptr ? static_cast<int>(win->lanes) : static_cast<int>(meta->num_seqs));
    const int ps = static_cast<int>(meta->page_size);
    for (int b = blockIdx.x; b < lanes_cap; b += gridDim.x) {
        const int r = lo + min(b, lanes);
        bool plain = b < lanes;
        int kv_len = 0;
        if (plain) {
            const int pages = static_cast<int>(ptr[r + 1] - ptr[r]);
            kv_len = pages > 0 ? (pages - 1) * ps + static_cast<int>(last[r]) : 0;
        }
        if (plain && has_mask != 0) {
            // Plain: causal rows, and no bit of a plane at a key it has (its
            // origin, where the plane's keys start, at or past the last).
            const uint32_t word = meta->mask_origin != 0 ? reinterpret_cast<const uint32_t*>(meta->mask_origin)[r] : 0x80000000u;
            const long long at = meta->mask_indptr != 0 ? reinterpret_cast<const long long*>(meta->mask_indptr)[r] : -1;
            const bool wide = (word >> 31) != 0;
            plain = !wide && (at < 0 || static_cast<int>(word & 0x7fffffffu) >= kv_len);
        }
        if (threadIdx.x == 0) {
            cu_q[b] = static_cast<int>(qo[r]);
            if (b == lanes_cap - 1) cu_q[lanes_cap] = static_cast<int>(qo[lo + lanes]);
            used_q[b] = plain ? static_cast<int>(qo[r + 1] - qo[r]) : 0;
            used_k[b] = plain ? kv_len : 0;
        }
        if (plain) {
            const int first = static_cast<int>(ptr[r]);
            const int pages = min(static_cast<int>(ptr[r + 1]) - first, max_pages);
            for (int j = threadIdx.x; j < pages; j += blockDim.x) {
                table[static_cast<long long>(b) * max_pages + j] = static_cast<int>(idx[first + j]);
            }
        }
    }
}

int sm_count() {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n;
}

}  // namespace

extern "C" long long pie_fa3_scratch_bytes(int lanes, int max_pages) {
    return Layout(lanes, max_pages).bytes;
}

extern "C" int pie_fa3_prefill_hd256(void** params, unsigned count, void* stream_v) {
    if (count != 16) return static_cast<int>(cudaErrorInvalidValue);
    auto ptr = [&](int i) { return *static_cast<void**>(params[i]); };
    auto i32 = [&](int i) { return *static_cast<int*>(params[i]); };
    cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
    const int qh = i32(7), kvh = i32(8), lanes = i32(9), max_pages = i32(10), page_size = i32(11);
    const long long stated_stride = *static_cast<long long*>(params[12]);
    const float scale = *static_cast<float*>(params[13]);
    const int has_mask = i32(14);
    const int pool_pages = i32(15);
    // The rows q and out span, as FA3 shapes them: a bound, never read past
    // (each batch's rows come from cu_q; q and o load and store without TMA).
    constexpr int total_q = 1 << 24;
    if (lanes <= 0 || max_pages <= 0 || page_size <= 0 || pool_pages <= 0 || qh % kvh != 0) return static_cast<int>(cudaErrorInvalidValue);
    // A stride of 0: pages packed, one after another.
    const long long page_stride = stated_stride != 0 ? stated_stride : static_cast<long long>(page_size) * kvh * 256;
    const Layout lay(lanes, max_pages);
    int* ws = static_cast<int*>(ptr(6));
    int* cu_q = ws + lay.cu_q;
    int* used_q = ws + lay.used_q;
    int* used_k = ws + lay.used_k;
    int* table = ws + lay.table;

    fa3_batch<<<min(lanes, 1024), 128, 0, stream>>>(static_cast<const SeqKvMeta*>(ptr(3)), static_cast<const Window*>(ptr(4)),
                                                   lanes, max_pages, has_mask, cu_q, used_q, used_k, table);

    static const int num_sm = sm_count();
    Flash_fwd_params p{};
    p.is_bf16 = true;
    p.q_ptr = ptr(0); p.k_ptr = ptr(1); p.v_ptr = ptr(2); p.o_ptr = ptr(5);
    p.q_row_stride = static_cast<long long>(qh) * 256; p.q_head_stride = 256;
    p.o_row_stride = p.q_row_stride; p.o_head_stride = 256;
    p.k_batch_stride = page_stride; p.v_batch_stride = page_stride;
    p.k_row_stride = static_cast<long long>(kvh) * 256; p.v_row_stride = p.k_row_stride;
    p.k_head_stride = 256; p.v_head_stride = 256; p.v_dim_stride = 1;
    p.cu_seqlens_q = cu_q;
    p.seqused_q = used_q;
    p.seqused_k = used_k;
    p.softmax_lse_ptr = nullptr;
    p.b = lanes; p.b_k = lanes; p.h = qh; p.h_k = kvh;
    // Static bounds: rows (above) and the table's width in keys.
    p.seqlen_q = total_q; p.seqlen_k = max_pages * page_size;
    p.seqlen_q_rounded = (total_q + 127) / 128 * 128; p.seqlen_k_rounded = (p.seqlen_k + 127) / 128 * 128;
    p.d = 256; p.d_rounded = 256; p.dv = 256; p.dv_rounded = 256;
    p.total_q = total_q; p.total_k = 0;
    p.scale_softmax = scale; p.softcap = 0.f;
    p.p_dropout = 1.f; p.p_dropout_in_uint8_t = 255; p.rp_dropout = 1.f;
    p.is_causal = true; p.is_local = false;
    p.window_size_left = p.seqlen_k - 1; p.window_size_right = 0;
    p.attention_chunk = 0;
    p.arch = 90; p.num_sm = num_sm;
    p.page_table = table; p.page_table_batch_stride = max_pages;
    p.page_size = page_size; p.num_pages = pool_pages; p.pagedkv_tma = false;
    p.num_splits = 1; p.pack_gqa = true;
    // Varlen scheduling: FA3's prepare kernel fills the per-batch vectors
    // and zeroes the tile semaphore, every launch.
    const int b4 = round4(lanes);
    p.prepare_varlen_pdl = false;
    p.varlen_sort_batches = true;
    p.head_swizzle = true;
    p.num_splits_dynamic_ptr = ws;
    p.num_m_blocks_ptr = ws + b4;
    p.varlen_batch_idx_ptr = ws + 2 * b4;
    p.num_nheads_in_l2_ptr = ws + 3 * b4;
    p.tile_count_semaphore_offset = 4 * b4;
    p.tile_count_semaphore = ws + 4 * b4;
    p.skip_scheduler_metadata_computation = false;
    run_mha_fwd_<90, cutlass::bfloat16_t, 256, 256, false, true, false, true>(p, stream);
    return static_cast<int>(cudaGetLastError());
}
