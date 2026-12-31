#pragma once

// Compressed KV pools (DeepSeek-V4's CSA/HCA, GLM's pooled index keys): a
// pool keeps one entry per `ratio` tokens, at the cell of the block's last
// token (position (c + 1)·ratio − 1 for entry c). The step finds its block
// boundaries, folds the block's per-token state into the entry (a gated
// softmax pool, or a plain mean of index keys), stores it, and attends over
// the pool: every entry, or the top-k an indexer selected.

#include "prim/device.hip"
#include "include/window.h"
#include "attn/mla.hip"

namespace pie::attn {

// Row `off` of page `page`, as an element offset: rows `pitch` elements
// apart, a page's rows starting `stride` elements after the page before's
// (0: right after its `page_size` rows).
__device__ __forceinline__ long long state_at(long long page, int off, int page_size, int pitch,
                                              long long stride) {
    const long long pages = stride != 0 ? stride : static_cast<long long>(page_size) * pitch;
    return page * pages + static_cast<long long>(off) * pitch;
}

// Position `pos`'s row of request `req`'s pages, as `state_at` places it.
__device__ __forceinline__ long long pool_row(const i32* __restrict__ page_indices,
                                              const i32* __restrict__ page_indptr, int req, int pos, int page_size,
                                              int pitch, long long stride) {
    return state_at(page_indices[page_indptr[req] + pos / page_size], pos % page_size, page_size, pitch, stride);
}

// --------------------------------------------------------- boundaries --

// Token t closes a block when (p + 1) % ratio == 0: its boundary position
// is p (−1 otherwise), its request its lane in the fire as the fire's table
// names it (`req_of_token`), wherever the window starts, its entry's rope
// position the block's first token. A padded row (`row_valid` 0) closes
// nothing.
__device__ __forceinline__ void boundary_row(const i32* __restrict__ positions,
                                             const i32* __restrict__ req_of_token, i32* __restrict__ out_pos,
                                             i32* __restrict__ out_req, i32* __restrict__ out_rope, int n,
                                             int ratio, const u8* __restrict__ row_valid) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int p = positions[t];
    const int req = req_of_token[t];
    const bool boundary = req >= 0 && (row_valid == nullptr || row_valid[t] != 0) && (p + 1) % ratio == 0;
    out_pos[t] = boundary ? p : -1;
    out_req[t] = req;
    out_rope[t] = boundary ? (p / ratio) * ratio : 0;
}

template <class T = i32>
__global__ void pool_boundary_decode(const i32* __restrict__ positions, const i32* __restrict__ req_of_token,
                                     i32* __restrict__ out_pos, i32* __restrict__ out_req,
                                     i32* __restrict__ out_rope, int n, int ratio,
                                     const u8* __restrict__ row_valid) {
    boundary_row(positions, req_of_token, out_pos, out_req, out_rope, n, ratio, row_valid);
}

// A prefill's rows as a decode's: no row's request is searched for in the
// window's indptr.
template <class T = i32>
__global__ void pool_boundary_prefill(const i32* __restrict__ positions, const i32* __restrict__ req_of_token,
                                      i32* __restrict__ out_pos, i32* __restrict__ out_req,
                                      i32* __restrict__ out_rope, int n, int ratio,
                                      const u8* __restrict__ row_valid) {
    boundary_row(positions, req_of_token, out_pos, out_req, out_rope, n, ratio, row_valid);
}

// ------------------------------------------------------------- state --

// Row i's compressor projections (kv and score, `width` each) into the
// state slot its write page and offset name, the state's pages
// `state_stride` elements apart (0: packed). One block per row.
template <class T, class S>
__global__ void pool_state_write(const T* __restrict__ kv, const T* __restrict__ score, S* __restrict__ state_kv,
                                 S* __restrict__ state_score, const i32* __restrict__ w_page,
                                 const i32* __restrict__ w_off, int width, int page_size, int state_pitch,
                                 long long state_stride) {
    const int i = blockIdx.x;
    const int page = w_page[i], off = w_off[i];
    if (page < 0 || off < 0 || off >= page_size) return;
    const long long dst = state_at(page, off, page_size, state_pitch, state_stride);
    const long long src = static_cast<long long>(i) * width;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        state_kv[dst + d] = from_f32<S>(to_f32(kv[src + d]));
        state_score[dst + d] = from_f32<S>(to_f32(score[src + d]));
    }
}

// A boundary's entry from the state of its window: coff·ratio tokens ending
// at the boundary (two overlapping blocks when coff is 2, the earlier one
// in the upper half of the projections), softmax-gated per column by the
// scores (plus the absolute position embedding, when given). Positions
// before 0 are skipped; a row that is no boundary gets zeros. The state's
// pages lie `state_stride` elements apart (0: packed).
template <class T>
__device__ __forceinline__ void pool_gather_paged_rows(
    Live live, const T* __restrict__ state_kv, const T* __restrict__ state_score,
    const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
    const i32* __restrict__ boundary_req, const i32* __restrict__ page_indices,
    const i32* __restrict__ page_indptr, T* __restrict__ out, int head_dim, int ratio, int coff,
    int page_size, int state_pitch, long long state_stride) {
    // a replayed body's padded rows past the live window hold stale boundaries (a c1024 fire faulted reading them)
    if (live.past<long long>(blockIdx.x)) return;
    const long long c = blockIdx.x;
    const int window = coff * ratio, width = coff * head_dim;
    const int bpos = boundary_pos[c], req = boundary_req[c];
    T* orow = out + c * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if (bpos < 0) {
            orow[d] = from_f32<T>(0.f);
            continue;
        }
        float m = neg_inf(), sum = 0.f, acc = 0.f;
        for (int i = 0; i < window; ++i) {
            const int pos = bpos + i - (window - 1);
            if (pos < 0) continue;
            const int col = (i >= ratio ? head_dim : 0) + d;
            const long long at =
                pool_row(page_indices, page_indptr, req, pos, page_size, state_pitch, state_stride) + col;
            float s = to_f32(state_score[at]);
            if (ape != nullptr) s += ape[static_cast<long long>(pos % ratio) * width + col];
            const float v = to_f32(state_kv[at]);
            const float m_new = fmaxf(m, s);
            const float a = expf(m - m_new), e = expf(s - m_new);
            sum = sum * a + e;
            acc = acc * a + e * v;
            m = m_new;
        }
        orow[d] = from_f32<T>(sum > 0.f ? acc / sum : 0.f);
    }
}

template <class T>
__global__ void pool_gather_paged(
        const T* __restrict__ state_kv, const T* __restrict__ state_score,
        const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
        const i32* __restrict__ boundary_req, const i32* __restrict__ page_indices,
        const i32* __restrict__ page_indptr, T* __restrict__ out, int head_dim, int ratio,
        int coff, int page_size, int state_pitch, long long state_stride, FireWindow win) {
    windowed<&pool_gather_paged_rows<T>>(
        win, state_kv, state_score, ape, by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        page_indices, page_indptr, by_rows(out, head_dim), head_dim, ratio, coff, page_size,
        state_pitch, state_stride);
}

// The mean of the index keys of a boundary's block (ratio cells ending at
// it; cells before position 0 count as zero). A row that is no boundary
// gets zeros. One block per row; the keys' pages lie `stride` elements apart.
template <class T, class KV>
__device__ __forceinline__ void index_block_mean_paged_rows(
    Live live, const KV* __restrict__ key_pages, T* __restrict__ out,
    const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
    const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr, int head_dim,
    int ratio, int page_size, long long stride) {
    if (live.past<long long>(blockIdx.x)) return;
    const long long c = blockIdx.x;
    const int bpos = boundary_pos[c], req = boundary_req[c];
    T* orow = out + c * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.f;
        if (bpos >= 0) {
            for (int i = 0; i < ratio; ++i) {
                const int pos = bpos + i - (ratio - 1);
                if (pos < 0) continue;
                acc += to_f32(key_pages[pool_row(page_indices, page_indptr, req, pos, page_size, head_dim, stride) + d]);
            }
        }
        orow[d] = from_f32<T>(bpos >= 0 ? acc / static_cast<float>(ratio) : 0.f);
    }
}

template <class T, class KV>
__global__ void index_block_mean_paged(
        const KV* __restrict__ key_pages, T* __restrict__ out,
        const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
        const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr, int head_dim,
        int ratio, int page_size, long long stride, FireWindow win) {
    windowed<&index_block_mean_paged_rows<T, KV>>(
        win, key_pages, by_rows(out, head_dim), by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        page_indices, page_indptr, head_dim, ratio, page_size, stride);
}

// A boundary row's entry into the pool cell of its position, the pool's
// pages `stride` elements apart.
template <class T, class KV>
__device__ __forceinline__ void pool_store_entries_rows(
    Live live, const T* __restrict__ entries, KV* __restrict__ pages,
    const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
    const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr, int head_dim,
    int page_size, int div, long long stride) {
    if (live.past<long long>(blockIdx.x)) return;
    const long long c = blockIdx.x;
    if (boundary_pos[c] < 0) return;
    // A compact pool (`div` its ratio): the entry at its index, `page_size /
    // div` a page; else at the boundary's position.
    const long long at = pool_row(page_indices, page_indptr, boundary_req[c], boundary_pos[c] / div,
                                  page_size / div, head_dim, stride);
    if constexpr (is_same<T, KV>::value && sizeof(T) == 2) {
        copy_row(entries + c * head_dim, pages + at, head_dim);
    } else {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
            pages[at + d] = from_f32<KV>(to_f32(entries[c * head_dim + d]));
    }
}

template <class T, class KV>
__global__ void pool_store_entries(
        const T* __restrict__ entries, KV* __restrict__ pages,
        const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
        const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr, int head_dim,
        int page_size, int div, long long stride, FireWindow win) {
    windowed<&pool_store_entries_rows<T, KV>>(
        win, by_rows(entries, head_dim), pages, by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        page_indices, page_indptr, head_dim, page_size, div, stride);
}

// --------------------------------------------------------- attention --
//
// A token at position q, request r, sees the (q + 1) / ratio entries of
// r's pool before it, each one row that is both key and value (MQA over the
// pool). The 512-wide entries take the latent walk of attn/mla.hip
// (`latent_gather` with positions); this is the walk for any other width,
// a block per (token, G heads), with or without a selection of entries.
template <class T, class KV>
__device__ __forceinline__ void pool_lse_paged_rows(
    Live live, const T* __restrict__ q, const KV* __restrict__ entries, T* __restrict__ o,
    float* __restrict__ lse, const i32* __restrict__ positions,
    const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr,
    const i32* __restrict__ req_of_token, const i32* __restrict__ selection, int top_k, int heads,
    int head_dim, int ratio, int page_size, long long stride, float sm_scale, int G, int compact) {
    extern __shared__ float pool_smem[];
    if (live.past<long long>(blockIdx.x)) return;
    const long long t = blockIdx.x;
    const int K = mla_naive::kWaves / G;
    const int h = blockIdx.y * G + (threadIdx.x / kWave) / K;
    const int req = req_of_token[t];
    const int visible = (positions[t] + 1) / ratio;
    const LatentKeys keys{selection != nullptr ? selection + t * top_k : nullptr,
                          page_indices + page_indptr[req],
                          compact ? page_size / ratio : page_size,
                          stride,
                          0,
                          compact ? 1 : ratio,
                          0,
                          selection != nullptr ? min(top_k, max(visible, 0)) : visible,
                          visible - 1};
    const long long head0 = t * heads + static_cast<long long>(blockIdx.y) * G;
    mla_naive::attend(
        q + (t * heads + h) * head_dim, static_cast<const T*>(nullptr), entries,
        static_cast<const KV*>(nullptr), head_dim, 0, keys,
        sm_scale * 1.4426950408889634f, G, pool_smem,
        [&](int g, int d, float v) { o[(head0 + g) * head_dim + d] = from_f32<T>(v); },
        [&](int g, float v) {
            if (lse != nullptr) lse[head0 + g] = v;
        });
}

template <class T, class KV>
__global__ __launch_bounds__(mla_naive::kBlock) void pool_lse_paged(
        const T* __restrict__ q, const KV* __restrict__ entries, T* __restrict__ o,
        float* __restrict__ lse, const i32* __restrict__ positions,
        const i32* __restrict__ page_indices, const i32* __restrict__ page_indptr,
        const i32* __restrict__ req_of_token, const i32* __restrict__ selection, int top_k,
        int heads, int head_dim, int ratio, int page_size, long long stride, float sm_scale, int G,
        int compact, FireWindow win) {
    windowed<&pool_lse_paged_rows<T, KV>>(
        win, by_rows(q, 1ull * heads * head_dim), entries, by_rows(o, 1ull * heads * head_dim),
        by_rows(lse, heads), by_rows(positions, 1), page_indices, page_indptr,
        by_rows(req_of_token, 1), by_rows(selection, top_k), top_k, heads, head_dim, ratio,
        page_size, stride, sm_scale, G, compact);
}

}  // namespace pie::attn
