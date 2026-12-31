#include "prim/params.slang"
#include "prim/u64.slang"
#include "prim/pool.slang"

// Per-layer embedding n-gram ids: each token hashes the window of itself and
// the `ngram - 1` ids before it (from the batch, or from the lane's recurrent
// state, which holds `id + 1` with 0 for "none yet") into one table row per
// head: for each order, `xor_p window[p] * mults[p]` modulo the head's prime
// plus its offset, in 64-bit arithmetic. A window is cut at the first
// end-of-sequence id. The hash plane is `mults | primes | offsets`, u64s as
// (lo, hi) words. `PIE_UPDATE`: one decoded token a lane; `PIE_CHUNKED`: a
// request's run of tokens a lane (an i32 CSR). Both roll the state forward.
// `PIE_COMMITTED`: a request's rows of a speculative window, a lane: its rows
// are the CSR's plus `replay[lane0 + r]` buffered ones before them (`ids` is
// the extended rows), its own rows hashed into the CSR's rows of
// `ngram_ids`, and the window kept as of row `commit[lane0 + r]` (left as it
// was when that is zero; no slot when `slots[lane0 + r] < 0`).
// `PIE_MAP` (with any): each id of a cut window is read through the i64 table
// `map` before it is hashed; the state keeps the ids as they came.

#define MAX_NGRAM 4
#define MAX_HEADS 32

[[vk::binding(0)]] StructuredBuffer<int> ids;

#if defined(PIE_UPDATE)
[[vk::binding(1)]] StructuredBuffer<uint> slots;
[[vk::binding(2)]] StructuredBuffer<uint> hash;
[[vk::binding(3)]] RWStructuredBuffer<int> ngram_ids;
#define NGRAM_BOUND 4
#elif defined(PIE_COMMITTED)
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<int> replay;
[[vk::binding(3)]] StructuredBuffer<int> commit;
[[vk::binding(4)]] StructuredBuffer<int> slots;
[[vk::binding(5)]] StructuredBuffer<uint> hash;
[[vk::binding(6)]] RWStructuredBuffer<int> ngram_ids;
#define NGRAM_BOUND 7
#elif defined(PIE_CHUNKED)
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<uint> slots;
[[vk::binding(3)]] StructuredBuffer<uint> hash;
[[vk::binding(4)]] RWStructuredBuffer<int> ngram_ids;
#define NGRAM_BOUND 5
#else
#error "gather/ngram.slang: no kernel selected"
#endif
#if defined(PIE_MAP)
[[vk::binding(NGRAM_BOUND)]] StructuredBuffer<uint> map;
#define NGRAM_SEGMENTS_AT (NGRAM_BOUND + 1)
#else
#define NGRAM_SEGMENTS_AT NGRAM_BOUND
#endif
// The id windows, in the chunk pool's segments (`prim/pool.slang`).
PIE_POOL_SEGMENTS(RWStructuredBuffer, int, NGRAM_SEGMENTS_AT)
#define PIE_PARAMS_AT (NGRAM_SEGMENTS_AT + 4)

struct Params {
    uint seg_words;
    uint state_origin;
    uint slot_stride;
    uint pieces;
    uint piece_first;
    uint piece_atoms;
#if defined(PIE_COMMITTED)
    int lane0;
#endif
    int ngram;
    int heads;
    int heads_per_ngram;
    int eos;
    int lanes;
#if !defined(PIE_COMMITTED)
    // The row of the bound slot table the window's row 0 is.
    uint row0;
#endif
    // The window's first row in the bound rows (the fire's whole).
    uint first;
};
PIE_PARAMS_FIRED(PIE_PARAMS_AT, Params, params);
PIE_POOL_READ(int, params.seg_words)
PIE_POOL_WRITE(int, params.seg_words)
PIE_POOL_VIEW(state, int, params.state_origin)
PIE_STATE_PIECES

U64 hash_at(uint i) {
    return u64_of(hash[2u * i], hash[2u * i + 1u]);
}

int cell(int held) {
    return held == 0 ? params.eos : held - 1;
}

// Every id after the first end-of-sequence in the window becomes one.
void mask_window(inout int window[MAX_NGRAM]) {
    bool crossed = false;
    for (int p = 1; p < params.ngram; p++) {
        if (crossed) {
            window[p] = params.eos;
        }
        if (window[p] == params.eos) {
            crossed = true;
        }
    }
}

// Hash `window` into row `row` of the ids.
void hash_row(int window[MAX_NGRAM], uint row) {
#if defined(PIE_MAP)
    for (int p = 0; p < params.ngram; p++) {
        window[p] = int(map[2u * uint(window[p])]);
    }
#endif
    for (int order = 2; order <= params.ngram; order++) {
        U64 mixed = u64_mul(u64_from_i32(window[0]), hash_at(0u));
        for (int p = 1; p < order; p++) {
            mixed = u64_xor(mixed, u64_mul(u64_from_i32(window[p]), hash_at(uint(p))));
        }
        int base = (order - 2) * params.heads_per_ngram;
        for (int k = 0; k < params.heads_per_ngram; k++) {
            int head = base + k;
            U64 prime = hash_at(uint(params.ngram + head));
            U64 offset = hash_at(uint(params.ngram + params.heads + head));
            ngram_ids[(PIE_FIRE(first) + row) * uint(params.heads) + uint(head)] = int(u64_add(u64_mod(mixed, prime), offset).lo);
        }
    }
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint r = gid.x;
    if (r >= uint(PIE_FIRE(lanes))) {
        return;
    }
    int span = params.ngram - 1;
#if defined(PIE_UPDATE)
    uint slab = pie_piece_unit(PIE_FIRE(row0) + r, 0u) * params.slot_stride;
    int window[MAX_NGRAM] = { 0, 0, 0, 0 };
    int fresh = ids[PIE_FIRE(first) + r];
    window[0] = fresh;
    for (int p = 1; p <= span; p++) {
        window[p] = cell(state[slab + uint(span - p)]);
    }
    mask_window(window);
    hash_row(window, r);
    for (int p = 0; p + 1 < span; p++) {
        state[slab + uint(p)] = state[slab + uint(p + 1)];
    }
    state[slab + uint(span - 1)] = fresh + 1;
#elif defined(PIE_COMMITTED)
    uint lane = uint(PIE_FIRE(lane0)) + r;
    int begin = indptr[r];
    for (uint j = 0; j < r; j++) {
        begin += replay[uint(PIE_FIRE(lane0)) + j];
    }
    int replayed = replay[lane];
    int rows = (indptr[r + 1u] - indptr[r]) + replayed;
    if (rows <= 0 || pie_state_none(lane)) {
        return;
    }
    uint slab = pie_piece_unit(lane, 0u) * params.slot_stride;
    for (int t = replayed; t < rows; t++) {
        int window[MAX_NGRAM] = { 0, 0, 0, 0 };
        window[0] = ids[uint(begin + t)];
        for (int p = 1; p <= span; p++) {
            window[p] = t >= p ? ids[uint(begin + t - p)] : cell(state[slab + uint(span - (p - t))]);
        }
        mask_window(window);
        hash_row(window, uint(indptr[r] + (t - replayed)));
    }
    int keep = min(commit[lane], rows);
    if (keep <= 0) {
        return;
    }
    int next[MAX_NGRAM] = { 0, 0, 0, 0 };
    for (int p = 0; p < span; p++) {
        int src = keep - span + p;
        next[p] = src >= 0 ? ids[uint(begin + src)] + 1 : state[slab + uint(p + keep)];
    }
    for (int p = 0; p < span; p++) {
        state[slab + uint(p)] = next[p];
    }
#else
    int begin = indptr[r];
    int rows = indptr[r + 1u] - begin;
    if (rows <= 0) {
        return;
    }
    uint own = PIE_FIRE(first) + uint(begin);
    uint slab = pie_piece_unit(PIE_FIRE(row0) + uint(begin), 0u) * params.slot_stride;
    for (int t = 0; t < rows; t++) {
        int window[MAX_NGRAM] = { 0, 0, 0, 0 };
        window[0] = ids[own + uint(t)];
        for (int p = 1; p <= span; p++) {
            window[p] = t >= p ? ids[own + uint(t - p)] : cell(state[slab + uint(span - (p - t))]);
        }
        mask_window(window);
        hash_row(window, uint(begin + t));
    }
    int next[MAX_NGRAM] = { 0, 0, 0, 0 };
    for (int p = 0; p < span; p++) {
        int src = rows - span + p;
        next[p] = src >= 0 ? ids[own + uint(src)] + 1 : state[slab + uint(p + rows)];
    }
    for (int p = 0; p < span; p++) {
        state[slab + uint(p)] = next[p];
    }
#endif
}

// pie:instantiate gather_ngram_update PIE_UPDATE=1 PIE_GROUP_X=64
// pie:instantiate gather_ngram_chunked PIE_CHUNKED=1 PIE_GROUP_X=64
// pie:instantiate gather_ngram_committed PIE_COMMITTED=1 PIE_GROUP_X=64
// pie:instantiate gather_ngram_update_mapped PIE_UPDATE=1 PIE_MAP=1 PIE_GROUP_X=64
// pie:instantiate gather_ngram_chunked_mapped PIE_CHUNKED=1 PIE_MAP=1 PIE_GROUP_X=64
// pie:instantiate gather_ngram_committed_mapped PIE_COMMITTED=1 PIE_MAP=1 PIE_GROUP_X=64
