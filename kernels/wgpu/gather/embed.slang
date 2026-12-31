#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/params.slang"

// Embedding lookups into bf16 rows, a word (two columns) a lane and a landed
// row a grid row: a table row by token id (an out-of-range id reads row 0),
// one run of a table's rows (`PIE_ROWS`), table rows side by side
// (`PIE_CONCAT`, an out-of-range id lands zeros), an affine-quantized bank's
// rows (`PIE_AFFINE`, zeros out of range), and a weighted sum of taps
// (`PIE_WEIGHTED`). `PIE_<KERNEL>` picks the kernel.
//
// The ids and the landed rows are bound whole, a launch's from row `row0` on:
// an id a row starts at no offset a binding may. `per` table rows lie side by
// side in a landed row.
//
// `PIE_HALVES`, of the gathers by id: rows of an odd count of 16-bit values,
// whose rows start or end mid-word, landed flat, a word (two values, of one
// row or of two) an invocation, so no two write one word; a value outside the
// `count` rows landed is kept as it was. `landed` says what a value is.

#if defined(PIE_HALVES)
#define PIE_LAND_HALVES \
    [shader("compute")] \
    [numthreads(PIE_GROUP_X, 1, 1)] \
    void main(uint3 gid : SV_DispatchThreadID) { \
        uint hidden = uint(max(params.hidden, 0)); \
        uint lead = PIE_FIRE(row0) * hidden; \
        uint end = lead + PIE_FIRE(count) * hidden; \
        uint lane = (lead >> 1u) + PIE_FLAT_LANE(gid); \
        uint lo = 2u * lane; \
        uint low = 0u; \
        uint high = 0u; \
        bool lands_low = lo >= lead && lo < end && landed(lo - lead, hidden, low); \
        bool lands_high = lo + 1u < end && landed(lo + 1u - lead, hidden, high); \
        if (!lands_low && !lands_high) { \
            return; \
        } \
        if (!lands_low || !lands_high) { \
            uint was = y[lane]; \
            low = lands_low ? low : was & 0xffffu; \
            high = lands_high ? high : was >> 16u; \
        } \
        y[lane] = low | (high << 16u); \
    }

uint half_of(uint word, uint at) {
    return (word >> ((at & 1u) * 16u)) & 0xffffu;
}
#endif

#if defined(PIE_EMBED) || defined(PIE_ROWS) || defined(PIE_CONCAT)

[[vk::binding(0)]] StructuredBuffer<int> ids;
[Words] [[vk::binding(1)]] StructuredBuffer<uint> table;
[Words] [[vk::binding(2)]] RWStructuredBuffer<uint> y;

struct Params {
    int hidden;
    int vocab;
#if defined(PIE_ROWS)
    // The run's first row, and its rows.
    int first;
    int rows;
#endif
    uint row0;
    uint per;
#if defined(PIE_HALVES)
    uint count;
#endif
};
PIE_PARAMS_FIRED(3, Params, params);

#if defined(PIE_HALVES)

bool landed(uint at, uint hidden, out uint v) {
    v = 0u;
    uint n = at / hidden;
    int raw = ids[PIE_FIRE(row0) + n];
    uint row = (raw >= 0 && raw < params.vocab) ? uint(raw) : 0u;
#if defined(PIE_ROWS)
    if (row < uint(PIE_FIRE(first)) || row - uint(PIE_FIRE(first)) >= uint(PIE_FIRE(rows))) {
        return false;
    }
    row -= uint(PIE_FIRE(first));
#endif
    uint from = row * hidden + (at - n * hidden);
    v = half_of(table[from >> 1u], from);
    return true;
}

PIE_LAND_HALVES

#else

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint words = uint(max(params.hidden, 0)) / 2u;
    uint c = gid.x;
    uint n = PIE_FIRE(row0) * params.per + gid.y;
    if (c >= words) {
        return;
    }
    int raw = ids[n];
    bool inside = raw >= 0 && raw < params.vocab;
#if defined(PIE_CONCAT)
    y[n * words + c] = inside ? table[uint(raw) * words + c] : 0u;
#elif defined(PIE_ROWS)
    int row = (inside ? raw : 0) - PIE_FIRE(first);
    if (row >= 0 && row < PIE_FIRE(rows)) {
        y[n * words + c] = table[uint(row) * words + c];
    }
#else
    y[n * words + c] = table[(inside ? uint(raw) : 0u) * words + c];
#endif
}

#endif

#elif defined(PIE_AFFINE)

#include "prim/affine.slang"

[[vk::binding(0)]] StructuredBuffer<uint> w;
[[vk::binding(1)]] StructuredBuffer<uint> scales;
[[vk::binding(2)]] StructuredBuffer<uint> biases;
[[vk::binding(3)]] StructuredBuffer<int> ids;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;

// The bank may hold a run of a table's rows, its rows `first ..`: an id
// outside it lands zeros from the first run alone, which a later run leaves.
struct Params {
    int hidden;
    int vocab;
    int first;
    uint row0;
    uint per;
};
PIE_PARAMS_FIRED(5, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint hidden = uint(max(params.hidden, 0));
    uint k = 2u * gid.x;
    uint m = PIE_FIRE(row0) * params.per + gid.y;
    if (k >= hidden) {
        return;
    }
    int id = ids[m] - PIE_FIRE(first);
    uint at = (m * hidden + k) >> 1;
    if (id < 0 || id >= params.vocab) {
        if (PIE_FIRE(first) == 0) {
            y[at] = 0u;
        }
        return;
    }
    uint row = uint(id);
    uint word = w[affine_word_of(row, hidden, k)];
    uint g = affine_scale_of(row, hidden, k);
    float s = bf16_at(scales, g);
    float b = bf16_at(biases, g);
    uint c = affine_code_of(k);
    y[at] = pack_bf16(affine_value(word, c, s, b), affine_value(word, c + 1u, s, b));
}

#elif defined(PIE_TABLED)

#include "prim/pool.slang"

// A bf16 table streamed by its rows (the weight cache, SPEC "Weight
// cache"): row `id` lies in block `id / block_rows`, which `blocks` names
// the pool unit of (its slot) or `NOT_HELD`. A held block's rows lie in
// its slot, `atom_words` a row apart from word `origin` (a token id's rows
// of every table sharing the slot side by side); a row of a block not
// held was staged for this fire, `staged[first + n]` its row of `stage`
// (a stage laid by the fire's rows, this gather reading those from
// `first`, its ids from `ids0` and its landed rows from `row0`: an id a landed
// row, so several of each where a token has several ids). Each row read counts
// one use of its block in `hits`. A staged row starts on a word. Under
// `PIE_HALVES` `origin` and `atom_words` count 16-bit values.

#define NOT_HELD 0xffffffffu

[[vk::binding(0)]] StructuredBuffer<int> ids;
[[vk::binding(1)]] StructuredBuffer<uint> blocks;
[[vk::binding(2)]] StructuredBuffer<uint> staged;
[[vk::binding(3)]] StructuredBuffer<uint> stage;
[[vk::binding(4)]] RWStructuredBuffer<Atomic<uint>> hits;
[[vk::binding(5)]] RWStructuredBuffer<uint> y;
PIE_POOL_SEGMENTS(StructuredBuffer, uint, 6)

struct Params {
    int hidden;
    int vocab;
    uint block_rows;
    uint seg_words;
    uint unit_words;
    uint origin;
    uint atom_words;
    uint first;
    uint row0;
    uint ids0;
#if defined(PIE_HALVES)
    uint count;
#endif
};
PIE_PARAMS_FIRED(10, Params, params);
PIE_POOL_READ(uint, params.seg_words)

#if defined(PIE_HALVES)

bool landed(uint at, uint hidden, out uint v) {
    v = 0u;
    uint n = at / hidden;
    uint c = at - n * hidden;
    int raw = ids[PIE_FIRE(ids0) + n];
    uint id = (raw >= 0 && raw < params.vocab) ? uint(raw) : 0u;
    uint block = id / params.block_rows;
    if (c == 0u) {
        hits[block].add(1u);
    }
    uint unit = blocks[block];
    if (unit != NOT_HELD) {
        // (the values counted from the slot: a pool holds more than a u32 counts)
        uint from = params.origin + (id % params.block_rows) * params.atom_words + c;
        v = half_of(pie_pool_get(unit * params.unit_words + (from >> 1u)), from);
    } else {
        uint row = staged[PIE_FIRE(first) + n];
        v = row != NOT_HELD ? half_of(stage[row * ((hidden + 1u) >> 1u) + (c >> 1u)], c) : 0u;
    }
    return true;
}

PIE_LAND_HALVES

#else

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint words = uint(max(params.hidden, 0)) / 2u;
    uint c = gid.x;
    uint n = gid.y;
    if (c >= words) {
        return;
    }
    uint at_row = PIE_FIRE(row0) + n;
    int raw = ids[PIE_FIRE(ids0) + n];
    uint id = (raw >= 0 && raw < params.vocab) ? uint(raw) : 0u;
    uint block = id / params.block_rows;
    if (c == 0u) {
        hits[block].add(1u);
    }
    uint unit = blocks[block];
    if (unit != NOT_HELD) {
        y[at_row * words + c] = pie_pool_get(
            unit * params.unit_words + params.origin + (id % params.block_rows) * params.atom_words + c);
    } else {
        uint at = staged[PIE_FIRE(first) + n];
        y[at_row * words + c] = at != NOT_HELD ? stage[at * words + c] : 0u;
    }
}

#endif

#elif defined(PIE_WEIGHTED)

[[vk::binding(0)]] StructuredBuffer<int> ids;
[[vk::binding(1)]] StructuredBuffer<float> weights;
[[vk::binding(2)]] StructuredBuffer<uint> table;
[[vk::binding(3)]] RWStructuredBuffer<uint> y;

struct Params {
    int hidden;
    int vocab;
    int taps;
    int rows;
    uint row0;
};
PIE_PARAMS_FIRED(4, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint hidden = uint(max(params.hidden, 0));
    uint c = 2u * gid.x;
    uint n = gid.y;
    if (c >= hidden || n >= uint(max(PIE_FIRE(rows), 0))) {
        return;
    }
    n += PIE_FIRE(row0);
    uint taps = uint(max(params.taps, 0));
    float2 acc = float2(0.0, 0.0);
    for (uint t = 0u; t < taps; t++) {
        int raw = ids[n * taps + t];
        uint at = (raw >= 0 && raw < params.vocab) ? uint(raw) : 0u;
        uint word = table[(at * hidden + c) >> 1];
        acc += weights[n * taps + t] * float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
    }
    y[(n * hidden + c) >> 1] = pack_bf16(acc.x, acc.y);
}

#else
#error "gather/embed.slang: no kernel selected"
#endif

// pie:instantiate gather_embed_bf16 PIE_EMBED=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_halves PIE_EMBED=1 PIE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_rows_bf16 PIE_ROWS=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_rows_halves PIE_ROWS=1 PIE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_concat_bf16 PIE_CONCAT=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_tabled_bf16 PIE_TABLED=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_tabled_halves PIE_TABLED=1 PIE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_weighted_bf16 PIE_WEIGHTED=1 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_32_b_2 PIE_AFFINE=1 PIE_GROUP=32 PIE_BITS=2 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_32_b_4 PIE_AFFINE=1 PIE_GROUP=32 PIE_BITS=4 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_32_b_8 PIE_AFFINE=1 PIE_GROUP=32 PIE_BITS=8 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_64_b_2 PIE_AFFINE=1 PIE_GROUP=64 PIE_BITS=2 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_64_b_4 PIE_AFFINE=1 PIE_GROUP=64 PIE_BITS=4 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_64_b_8 PIE_AFFINE=1 PIE_GROUP=64 PIE_BITS=8 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_128_b_2 PIE_AFFINE=1 PIE_GROUP=128 PIE_BITS=2 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_128_b_4 PIE_AFFINE=1 PIE_GROUP=128 PIE_BITS=4 PIE_GROUP_X=256
// pie:instantiate gather_embed_affine_bf16_gs_128_b_8 PIE_AFFINE=1 PIE_GROUP=128 PIE_BITS=8 PIE_GROUP_X=256
