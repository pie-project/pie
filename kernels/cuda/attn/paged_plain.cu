// `attn.paged` over f32 rows, or an f32 cache: a block a (row, head), its
// keys walked whole. It takes every form the op has: a window, keys ahead,
// a floor, a ceiling, a fire's masks, picked blocks of keys, a relative
// bias, and a row's log-sum-exp beside it.

#include "pie_layout.cuh"
#include "prim/device.cuh"
#include "prim/head_walk.cuh"
#include "window.cuh"
#include <cuda_fp8.h>

namespace pie::attn {

template <class T, class KV>
__device__ __forceinline__ void paged_plain_rows(
    Live live,
    const T* __restrict__ q,
    const KV* __restrict__ k_pages,
    const KV* __restrict__ v_pages,
    const ::pie::PieSeqKvMeta* __restrict__ meta,
    const u32* __restrict__ qo,             // a lane's first row, one past the last
    const u32* __restrict__ page_at,        // and its first page
    const u32* __restrict__ last_lens,
    const u32* __restrict__ mask_origin,
    const i64* __restrict__ mask_indptr,
    const i32* __restrict__ ceiling,    // a row's last key outright (-1: none stated)
    const i32* __restrict__ floors,     // a row's first key
    const i32* __restrict__ selection,  // a row's picked blocks (-1: none), one run or one a kv head
    const float* __restrict__ bias,     // [row, head, extent]: a key's by its distance behind
    T* __restrict__ o,
    float* __restrict__ lse,
    int heads, int kv_heads, int head_dim,
    u64 k_stride, u64 v_stride,
    float sm_scale,
    int window, int causal, int ahead,
    int picks, int ratio, int per_head,
    int extent, int log_floor, float log_alpha)
{
    extern __shared__ float shared[];
    const int head = static_cast<int>(blockIdx.y);
    const u32* pages = reinterpret_cast<const u32*>(meta->kv_page_indices);
    const int page_size = static_cast<int>(meta->page_size);
    const int lanes = static_cast<int>(live.lanes(meta->num_seqs));
    if (lanes <= 0) return;
    const u32 row = blockIdx.x;
    // (the lanes' rows are told by the fire's own)
    const u32 of_fire = qo[0] + row;
    if (of_fire >= qo[lanes]) return;

    // The last lane whose rows start at or before this one.
    int lane = 0, past = lanes;
    while (past - lane > 1) {
        const int mid = (lane + past) >> 1;
        if (qo[mid] <= of_fire) lane = mid;
        else past = mid;
    }
    const int of_lane = static_cast<int>(of_fire - qo[lane]);
    const int rows = static_cast<int>(qo[lane + 1] - qo[lane]);
    const u32* own = pages + page_at[lane];
    const int held_pages = static_cast<int>(page_at[lane + 1] - page_at[lane]);
    const int held = held_pages == 0 ? 0 : (held_pages - 1) * page_size + static_cast<int>(last_lens[lane]);
    const int at = max(held - rows, 0) + of_lane;

    // The lane's mask, a bit a (row, key) from its origin on.
    const u8* bits = nullptr;
    int origin = 0;
    bool wide = false;
    if (meta->mask_bits != 0) {
        u32 word = 0;
        i64 start = 0;
        if (mask_origin != nullptr) word = mask_origin[lane];
        if (mask_indptr != nullptr) start = mask_indptr[lane];
        origin = static_cast<int>(word & 0x7fffffffu);
        wide = start >= 0 && (mask_origin == nullptr || (word >> 31) != 0);
        if (start >= 0 && origin < held) bits = reinterpret_cast<const u8*>(meta->mask_bits) + start;
    }

    int end = causal && !wide ? at + 1 : held;
    if (!causal && ahead >= 0) end = at + 1 + ahead;
    if (ceiling != nullptr && ceiling[row] >= 0) end = ceiling[row] + 1;
    end = min(end, held);
    int begin = window > 0 ? max(at + 1 - window, 0) : 0;
    if (floors != nullptr) begin = max(begin, static_cast<int>(floors[row]));

    const int kv_head = head / (heads / kv_heads);
    const bool by_head = (meta->flags & 1u) != 0;
    auto cell = [&](const KV* plane, u64 stride, int key) {
        const u64 slot = static_cast<u64>(key % page_size);
        const u64 in_page = by_head
            ? (static_cast<u64>(kv_head) * page_size + slot) * head_dim
            : (slot * kv_heads + kv_head) * head_dim;
        return plane + own[key / page_size] * stride + in_page;
    };

    const u64 cells = static_cast<u64>(row) * heads + head;
    const float* rel = bias != nullptr ? bias + cells * extent : nullptr;
    const float grown = log_alpha != 0.f && log_floor > 0 && at + 1 > log_floor
        ? 1.f + log_alpha * logf(static_cast<float>(at + 1) / static_cast<float>(log_floor))
        : 1.f;

    // Picked blocks, then the keys of the block the row has not closed.
    const i32* picked = selection == nullptr ? nullptr
        : selection + (per_head ? (static_cast<u64>(row) * kv_heads + kv_head) : static_cast<u64>(row)) * picks;
    const int closed = picked != nullptr ? (at + 1) / ratio : 0;
    auto key_of = [&](int j) -> int {
        if (picked == nullptr) return begin + j;
        if (j >= picks * ratio) return closed * ratio + (j - picks * ratio);
        const int block = picked[j / ratio];
        return block >= 0 && block < closed ? block * ratio + j % ratio : -1;
    };
    const int n = picked != nullptr ? picks * ratio + (at + 1 - closed * ratio) : end - begin;

    HeadWalk walk;
    walk.begin(shared, head_dim, q + cells * head_dim);
    walk.keys(
        n,
        [&](int j) -> float {
            const int key = key_of(j);
            if (key < 0) return __int_as_float(0xff800000u);
            if (bits != nullptr && key >= origin) {
                const u64 bit = static_cast<u64>(of_lane) * static_cast<u64>(held - origin) + static_cast<u64>(key - origin);
                if (((bits[bit >> 3] >> (bit & 7u)) & 1u) == 0u) return __int_as_float(0xff800000u);
            }
            float s = walk.dot(cell(k_pages, k_stride, key)) * sm_scale;
            if (rel != nullptr && at - key >= 0 && at - key < extent) s += rel[at - key];
            return s * grown;
        },
        [&](int j) { return cell(v_pages, v_stride, max(key_of(j), 0)); });
    walk.land(o + cells * head_dim, lse != nullptr ? lse + cells : nullptr);
}

template <class T, class KV>
__global__ void paged_plain(
    const T* __restrict__ q,
    const KV* __restrict__ k_pages,
    const KV* __restrict__ v_pages,
    const ::pie::PieSeqKvMeta* __restrict__ meta,
    FireWindow win,
    const i32* __restrict__ ceiling,
    const i32* __restrict__ floors,
    const i32* __restrict__ selection,
    const float* __restrict__ bias,
    T* __restrict__ o,
    float* __restrict__ lse,
    int heads, int kv_heads, int head_dim,
    u64 k_stride, u64 v_stride,
    float sm_scale,
    int window, int causal, int ahead,
    int picks, int ratio, int per_head,
    int extent, int log_floor, float log_alpha)
{
    windowed<&paged_plain_rows<T, KV>>(
        win, by_rows(q, heads * head_dim), k_pages, v_pages, meta,
        by_lanes(reinterpret_cast<const u32*>(meta->qo_indptr)),
        by_lanes(reinterpret_cast<const u32*>(meta->kv_page_indptr)),
        by_lanes(reinterpret_cast<const u32*>(meta->kv_last_page_lens)),
        by_lanes(reinterpret_cast<const u32*>(meta->mask_origin)),
        by_lanes(reinterpret_cast<const i64*>(meta->mask_indptr)), by_rows(ceiling, 1),
        by_rows(floors, 1), by_rows(selection, picks * (per_head ? kv_heads : 1)),
        by_rows(bias, heads * extent), by_rows(o, heads * head_dim), by_rows(lse, heads), heads,
        kv_heads, head_dim, k_stride, v_stride, sm_scale, window, causal, ahead, picks, ratio,
        per_head, extent, log_floor, log_alpha);
}

// `attn.window_sink` over f32 rows, or an f32 cache: a row reads the `window`
// keys that end at its `positions`, of one plane that is every head's keys and
// values, and its head's sink, one more key of score `sinks[head]` and no
// value. A block a (row, head).
template <class T, class KV, class S>
__device__ __forceinline__ void window_sink_plain_rows(
    Live live,
    const T* __restrict__ q,
    const KV* __restrict__ keys,
    const u32* __restrict__ indices,
    const u32* __restrict__ indptr,
    int page_size, u64 page_stride, int window,
    const i32* __restrict__ positions,
    const i32* __restrict__ req_of_token,
    const S* __restrict__ sinks,
    T* __restrict__ o,
    float scale, int heads, int head_dim)
{
    extern __shared__ float shared[];
    if (live.past(blockIdx.x)) return;
    const u64 row = blockIdx.x;
    const int head = static_cast<int>(blockIdx.y);
    const u64 cell = (row * heads + head) * head_dim;
    const int last = positions[row];
    const int n = max(0, min(last + 1, window));
    const int first = last + 1 - n;
    const u32* pages = indices + indptr[req_of_token[row]];
    auto key = [&](int j) {
        const int at = first + j;
        return keys + pages[at / page_size] * page_stride + static_cast<u64>(at % page_size) * head_dim;
    };

    HeadWalk walk;
    walk.begin(shared, head_dim, q + cell);
    walk.keys(n, [&](int j) { return scale * walk.dot(key(j)); }, key);
    walk.valueless(as_f32(sinks[head]));
    walk.land(o + cell);
}

template <class T, class KV, class S>
__global__ void window_sink_plain(
    const T* __restrict__ q,
    const KV* __restrict__ keys,
    const u32* __restrict__ indices,
    const u32* __restrict__ indptr,
    int page_size, u64 page_stride, int window,
    const i32* __restrict__ positions,
    const i32* __restrict__ req_of_token,
    const S* __restrict__ sinks,
    T* __restrict__ o,
    float scale, int heads, int head_dim,
    FireWindow win)
{
    windowed<&window_sink_plain_rows<T, KV, S>>(
        win, by_rows(q, heads * head_dim), keys, indices, indptr, page_size, page_stride, window,
        by_rows(positions, 1), by_rows(req_of_token, 1), sinks, by_rows(o, heads * head_dim), scale,
        heads, head_dim);
}

// A row's key and value landed in its page at its slot, each rounded once
// where the cache keeps less than the rows hold.
template <class T, class KV>
__device__ __forceinline__ void kv_append_plain_rows(
    Live live,
    const T* __restrict__ k,
    const T* __restrict__ v,
    KV* __restrict__ k_pages,
    KV* __restrict__ v_pages,
    const u32* __restrict__ page_of,
    const u32* __restrict__ slot_of,
    const u8* __restrict__ row_valid,
    int rows, int page_size, int heads, int head_dim,
    u64 k_stride, u64 v_stride,
    int by_head)
{
    const int block = static_cast<int>(blockIdx.x);
    if (block >= rows || live.past(block)) return;
    const u64 row = static_cast<u64>(block);
    if (row_valid != nullptr && row_valid[row] == 0) return;
    const int slot = static_cast<int>(slot_of[row]);
    if (slot < 0 || slot >= page_size) return;
    const u64 page = page_of[row];
    const int width = heads * head_dim;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const u64 at = by_head
            ? (static_cast<u64>(i / head_dim) * page_size + slot) * head_dim + i % head_dim
            : static_cast<u64>(slot) * width + i;
        k_pages[page * k_stride + at] = static_cast<KV>(as_f32(k[row * width + i]));
        v_pages[page * v_stride + at] = static_cast<KV>(as_f32(v[row * width + i]));
    }
}

template <class T, class KV>
__global__ void kv_append_plain(
    const T* __restrict__ k,
    const T* __restrict__ v,
    KV* __restrict__ k_pages,
    KV* __restrict__ v_pages,
    const u32* __restrict__ page_of,
    const u32* __restrict__ slot_of,
    const u8* __restrict__ row_valid,
    int rows, int page_size, int heads, int head_dim,
    u64 k_stride, u64 v_stride,
    int by_head,
    FireWindow win)
{
    windowed<&kv_append_plain_rows<T, KV>>(
        win, by_rows(k, heads * head_dim), by_rows(v, heads * head_dim), k_pages, v_pages,
        by_rows(page_of, 1), by_rows(slot_of, 1), by_rows(row_valid, 1), rows, page_size, heads,
        head_dim, k_stride, v_stride, by_head);
}

}  // namespace pie::attn
