#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/params.slang"

// Row movement, in 32-bit words: a bf16 row moves two values a word, an f32
// or i32 row one, so every mover but the pool is blind to the element and
// the host states widths in words. A word a lane, a row a grid row (`y`).
// `PIE_<KERNEL>` picks the kernel. A row-shaped value is bound whole, a
// launch's rows of it from `row0` on (a mover of halves counts the values
// before them): a row of a number or two starts at no offset a binding may.
//
// - `PIE_COPY`: a flat run of words.
// - `PIE_COPY_RUNS`: runs of words between the pool's segments and two arena
//   buffers, the runs in the fire block.
//   `PIE_HALVES`: runs of 16-bit values.
// - `PIE_COPY_REGIONS`: runs of words, each `(from, to, words)` of a table
//   that lies in backend-vulkan's fire block, a run a grid row (`y`): a fire's
//   readout moves by values the host writes, under commands that stay.
// - `PIE_GATHER`: `out[i] = in[rows[i]]`; `PIE_SCATTER`: `out[rows[i]] =
//   in[i]`; `PIE_SCATTER_LIVE`: the same, skipping a negative row.
//   `PIE_GATHER_HALVES`: the gather over rows of an odd count of 16-bit
//   values, landed flat a word an invocation; a value past them is kept.
// - `PIE_POOL`: bf16 rows averaged in blocks of `block` (a word a lane, two
//   values); `x` and `y` are bound whole, `<plane>_from` the value of one its
//   window starts at.
// - `PIE_SEGMENT_POOL`: one f32 row a lane of its seat's `bounds` (fire
//   rows of `x`, bound whole): their first (`pooling` 0), their last (1) or
//   their mean (2), zeros for a lane of none; an element a lane (`x` bf16, or
//   f32 under `PIE_F32`).
// - `PIE_SELECT`: a `width`-word slice at `offset` of each `stride`-word row.
// - `PIE_PLACE`: a `width`-word row landed at `offset` of each `stride`-word row.
// - `PIE_PLACE_HALVES`: a `part`-wide row of 16-bit values landed at column
//   `offset` of each `width`-wide row, the output read flat: a word of it
//   (two values, of one row or of two) an invocation, so no two write one
//   word; a value of another part, or past the output, is kept as it was.
//   For widths or offsets a bf16 row cannot move as whole words.
// - `PIE_TAKE_HALVES`: its inverse, the 16-bit values at columns `[offset,
//   offset + width)` of each `stride`-wide row, landed flat a word an
//   invocation; a value past the output is kept as it was.
// - `PIE_SPLIT`: each row cut into a left and a right part; `PIE_SPLIT_QKV`:
//   into q, k and v; `PIE_SPLIT_Q_GATE`: each `2 * head`-word head into its
//   query half and its gate half.

#if defined(PIE_COPY)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> src;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> dst;

// `src` and `dst` are bound whole, the run at word `src_at` of one and
// `dst_at` of the other: one group a pair of buffers, wherever the run lies.
struct Params {
    int words;
    uint src_at;
    uint dst_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    // The run is a fire's (a lane's buffered rows, where its fold leaves
    // them): read from the fire block, so a recording serves every run.
    uint lane = PIE_FLAT_LANE(gid);
    if (lane < uint(max(PIE_FIRE(words), 0))) {
        dst[PIE_FIRE(dst_at) + lane] = src[PIE_FIRE(src_at) + lane];
    }
}

#elif defined(PIE_COPY_RUNS)

// Runs of words between the state pool (its four segments, `pie_seg*`) and
// two arena buffers (`arena_a`, `arena_b`, each bound whole), each run a grid
// row (`y`): `(spaces, from, to, words)`, `spaces` the source's space in its
// high half and the destination's in its low (0..3 a segment, 4 `arena_a`, 5
// `arena_b`), `from` / `to` words in them. The runs and their count lie in
// the fire block: a lane's buffered rows move however its pages lie, under
// one dispatch whose commands stay.
//
// `PIE_HALVES`: runs of 16-bit values, `words` the values. Bit 8 of a space
// says its run starts at its word's second half. A run may end in the word
// another starts in, so a word one covers half of is landed through atomics.
#if defined(PIE_HALVES)
#define WORD Atomic<uint>
#define LOADED(word_) word_.load()
#define STORED(word_, v_) word_.store(v_)
#else
#define WORD uint
#define LOADED(word_) word_
#define STORED(word_, v_) word_ = v_
#endif
[[vk::binding(0)]] RWStructuredBuffer<WORD> arena_a;
[[vk::binding(1)]] RWStructuredBuffer<WORD> arena_b;
[[vk::binding(2)]] RWStructuredBuffer<WORD> pie_seg0;
#if defined(PIE_POOL_SEG_COUNT) && PIE_POOL_SEG_COUNT == 1
// One segment (`prim/pool.slang`'s one-segment form): the others name it.
#define pie_seg1 pie_seg0
#define pie_seg2 pie_seg0
#define pie_seg3 pie_seg0
#else
[[vk::binding(3)]] RWStructuredBuffer<WORD> pie_seg1;
[[vk::binding(4)]] RWStructuredBuffer<WORD> pie_seg2;
[[vk::binding(5)]] RWStructuredBuffer<WORD> pie_seg3;
#endif

#ifndef PIE_RUNS
#define PIE_RUNS 512
#endif

struct Params {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
    uint4 runs[PIE_RUNS];
};
PIE_PARAMS_FIRE_ONLY(6, Params, params);

uint read_space(uint space, uint at) {
    switch (space) {
    case 0u: return LOADED(pie_seg0[at]);
    case 1u: return LOADED(pie_seg1[at]);
    case 2u: return LOADED(pie_seg2[at]);
    case 3u: return LOADED(pie_seg3[at]);
    case 4u: return LOADED(arena_a[at]);
    default: return LOADED(arena_b[at]);
    }
}

void write_space(uint space, uint at, uint word) {
    switch (space) {
    case 0u: STORED(pie_seg0[at], word); break;
    case 1u: STORED(pie_seg1[at], word); break;
    case 2u: STORED(pie_seg2[at], word); break;
    case 3u: STORED(pie_seg3[at], word); break;
    case 4u: STORED(arena_a[at], word); break;
    default: STORED(arena_b[at], word); break;
    }
}

#if defined(PIE_HALVES)
void write_half(uint space, uint at, uint half, uint v) {
    uint kept = half != 0u ? 0xffffu : 0xffff0000u;
    uint laid = v << (16u * half);
    switch (space) {
    case 0u: pie_seg0[at].and(kept); pie_seg0[at].or(laid); break;
    case 1u: pie_seg1[at].and(kept); pie_seg1[at].or(laid); break;
    case 2u: pie_seg2[at].and(kept); pie_seg2[at].or(laid); break;
    case 3u: pie_seg3[at].and(kept); pie_seg3[at].or(laid); break;
    case 4u: arena_a[at].and(kept); arena_a[at].or(laid); break;
    default: arena_b[at].and(kept); arena_b[at].or(laid); break;
    }
}

uint read_half(uint space, uint at, uint i) {
    return (read_space(space, at + (i >> 1)) >> (16u * (i & 1u))) & 0xffffu;
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.y >= PIE_FIRE(count)) {
        return;
    }
    uint4 run = PIE_FIRE(runs[gid.y]);
#if defined(PIE_HALVES)
    uint from_space = (run.x >> 16u) & 0xffu;
    uint to_space = run.x & 0xffu;
    uint from_half = (run.x >> 24u) & 1u;
    uint to_half = (run.x >> 8u) & 1u;
    for (uint w = gid.x; run.w > 0u && 2u * w < run.w + to_half; w += PIE_GROUP_X * 65535u) {
        // The run's values the word holds: from `first`, one or two.
        uint first = max(2u * w, to_half) - to_half;
        uint half = (first + to_half) & 1u;
        uint v = read_half(from_space, run.y, from_half + first);
        if (half == 0u && first + 1u < run.w) {
            write_space(to_space, run.z + w, v | read_half(from_space, run.y, from_half + first + 1u) << 16u);
        } else {
            write_half(to_space, run.z + w, half, v);
        }
    }
#else
    uint from_space = run.x >> 16u;
    uint to_space = run.x & 0xffffu;
    for (uint w = gid.x; w < run.w; w += PIE_GROUP_X * 65535u) {
        write_space(to_space, run.z + w, read_space(from_space, run.y + w));
    }
#endif
}

#elif defined(PIE_COPY_REGIONS)

// `src` may be a pair's score room, which an unpark or an evacuation moves:
// named `pie_room_*`, backend-vulkan lays it update-after-bind and a replay
// binds the fire's room there.
[[vk::binding(0)]] StructuredBuffer<uint> pie_room_src;
[[vk::binding(1)]] RWStructuredBuffer<uint> dst;
[[vk::binding(2)]] StructuredBuffer<uint4> regions;

struct Params {
    uint count;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.y >= PIE_FIRE(count)) {
        return;
    }
    uint4 run = regions[gid.y];
    for (uint w = gid.x; w < run.z; w += PIE_GROUP_X * 65535u) {
        dst[run.y + w] = pie_room_src[run.x + w];
    }
}

#elif defined(PIE_GATHER) || defined(PIE_SCATTER) || defined(PIE_SCATTER_LIVE)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> in_;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> out_;
[[vk::binding(2)]] StructuredBuffer<int> rows;

struct Params {
    uint pitch;
    uint count;
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint i = gid.y;
    uint pitch = params.pitch;
    if (c >= pitch || i >= PIE_FIRE(count)) {
        return;
    }
    i += PIE_FIRE(row0);
#if defined(PIE_GATHER)
    out_[i * pitch + c] = in_[uint(rows[i]) * pitch + c];
#else
    int at = rows[i];
#if defined(PIE_SCATTER_LIVE)
    if (at < 0) {
        return;
    }
#endif
    out_[uint(at) * pitch + c] = in_[i * pitch + c];
#endif
}

#elif defined(PIE_GATHER_HALVES)

[[vk::binding(0)]] StructuredBuffer<uint> in_;
[[vk::binding(1)]] RWStructuredBuffer<uint> out_;
[[vk::binding(2)]] StructuredBuffer<int> rows;

struct Params {
    uint pitch;
    uint count;
    // The halves before `out_`'s first, and the first of `rows`.
    uint lead;
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

uint gathered(uint at) {
    uint i = at / params.pitch;
    uint from = uint(rows[PIE_FIRE(row0) + i]) * params.pitch + (at - i * params.pitch);
    return (in_[from >> 1u] >> ((from & 1u) * 16u)) & 0xffffu;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint lead = PIE_FIRE(lead);
    uint end = lead + PIE_FIRE(count) * params.pitch;
    uint lane = (lead >> 1u) + PIE_FLAT_LANE(gid);
    uint lo = 2u * lane;
    if (lo >= end) {
        return;
    }
    bool ours_lo = lo >= lead;
    bool ours_hi = lo + 1u < end;
    uint was = (ours_lo && ours_hi) ? 0u : out_[lane];
    uint low = ours_lo ? gathered(lo - lead) : (was & 0xffffu);
    uint high = ours_hi ? gathered(lo + 1u - lead) : (was >> 16u);
    out_[lane] = low | (high << 16u);
}

#elif defined(PIE_POOL)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint words;
    uint block;
    uint rows;
    uint x_from;
    uint y_from;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint o = gid.y;
    if (c >= params.words || o >= PIE_FIRE(rows)) {
        return;
    }
    float2 acc = float2(0.0, 0.0);
    for (uint r = 0u; r < params.block; r++) {
        uint word = x[(PIE_FIRE(x_from) >> 1) + (o * params.block + r) * params.words + c];
        acc += float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
    }
    acc /= float(params.block);
    y[(PIE_FIRE(y_from) >> 1) + o * params.words + c] = pack_bf16(acc.x, acc.y);
}

#elif defined(PIE_SEGMENT_POOL)

#if defined(PIE_F32)
[Floats]
#endif
[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> bounds;
[[vk::binding(2)]] RWStructuredBuffer<float> y;

struct Params {
    uint width;
    int x_rows;
    uint lanes;
    uint pooling;
    // The row of `y`, bound whole, that answers the first of `bounds`.
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

float x_at(uint i) {
#if defined(PIE_F32)
    return asfloat(x[i]);
#else
    return bf16_at(x, i);
#endif
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint lane = gid.y;
    if (c >= params.width || lane >= PIE_FIRE(lanes)) {
        return;
    }
    int lo = clamp(bounds[2u * lane], 0, PIE_FIRE(x_rows));
    int hi = clamp(bounds[2u * lane + 1u], 0, PIE_FIRE(x_rows));
    float v = 0.0;
    if (hi > lo) {
        int first = params.pooling == 1u ? hi - 1 : lo;
        int last = params.pooling == 0u ? lo + 1 : hi;
        for (int r = first; r < last; r++) {
            v += x_at(uint(r) * params.width + c);
        }
        v /= float(last - first);
    }
    y[(PIE_FIRE(row0) + lane) * params.width + c] = v;
}

#elif defined(PIE_SELECT)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> table;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint stride;
    uint offset;
    uint width;
    uint row0;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint row = PIE_FIRE(row0) + gid.y;
    if (c < params.width) {
        y[row * params.width + c] = table[row * params.stride + params.offset + c];
    }
}

#elif defined(PIE_PLACE)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> x;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint stride;
    uint offset;
    uint width;
    // Each its own first row: a part may be a scratch of the launch's rows.
    uint x_row0;
    uint row0;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    if (c < params.width) {
        y[(PIE_FIRE(row0) + gid.y) * params.stride + params.offset + c] =
            x[(PIE_FIRE(x_row0) + gid.y) * params.width + c];
    }
}

#elif defined(PIE_TAKE_HALVES)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint rows;
    uint width;
    uint offset;
    uint stride;
    // The halves before `y`'s first.
    uint lead;
};
PIE_PARAMS_FIRED(2, Params, params);

uint taken(uint at) {
    uint row = at / params.width;
    uint from = row * params.stride + PIE_FIRE(offset) + (at - row * params.width);
    return (x[from >> 1u] >> ((from & 1u) * 16u)) & 0xffffu;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint lead = PIE_FIRE(lead);
    uint end = lead + PIE_FIRE(rows) * params.width;
    uint lane = (lead >> 1u) + PIE_FLAT_LANE(gid);
    uint lo = 2u * lane;
    if (lo >= end) {
        return;
    }
    bool ours_lo = lo >= lead;
    bool ours_hi = lo + 1u < end;
    uint was = (ours_lo && ours_hi) ? 0u : y[lane];
    uint low = ours_lo ? taken(lo - lead) : (was & 0xffffu);
    uint high = ours_hi ? taken(lo + 1u - lead) : (was >> 16u);
    y[lane] = low | (high << 16u);
}

#elif defined(PIE_PLACE_HALVES)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint rows;
    uint width;
    uint offset;
    uint part;
    // The halves before the part's first value, and before `y`'s.
    uint from;
    uint lead;
};
PIE_PARAMS_FIRED(2, Params, params);

uint x_half(uint at) {
    return (x[at >> 1u] >> ((at & 1u) * 16u)) & 0xffffu;
}

// Whether output value `at` (of `total`) is this part's, and the input
// value it takes where it is.
bool placed(uint at, uint total, out uint from) {
    from = 0u;
    if (at >= total) {
        return false;
    }
    uint row = at / params.width;
    uint col = at - row * params.width;
    if (col < params.offset || col - params.offset >= params.part) {
        return false;
    }
    from = PIE_FIRE(from) + row * params.part + (col - params.offset);
    return true;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    // The rows are a fire's: read from the fire block, so a recording
    // serves every row count.
    uint total = PIE_FIRE(rows) * params.width;
    uint lead = PIE_FIRE(lead);
    uint lane = (lead >> 1u) + PIE_FLAT_LANE(gid);
    uint lo = 2u * lane;
    if (lo >= lead + total) {
        return;
    }
    // (before the first value `lo - lead` wraps past every total)
    uint from_lo;
    uint from_hi;
    bool ours_lo = placed(lo - lead, total, from_lo);
    bool ours_hi = placed(lo + 1u - lead, total, from_hi);
    if (!ours_lo && !ours_hi) {
        return;
    }
    uint was = (ours_lo && ours_hi) ? 0u : y[lane];
    uint low = ours_lo ? x_half(from_lo) : (was & 0xffffu);
    uint high = ours_hi ? x_half(from_hi) : (was >> 16u);
    y[lane] = low | (high << 16u);
}

#elif defined(PIE_SPLIT)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> src;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> left;
[Words] [[vk::binding(2)]] RWStructuredBuffer<uint> right;

struct Params {
    uint left_width;
    uint right_width;
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint row = PIE_FIRE(row0) + gid.y;
    uint lw = params.left_width;
    uint rw = params.right_width;
    if (c >= lw + rw) {
        return;
    }
    uint v = src[row * (lw + rw) + c];
    if (c < lw) {
        left[row * lw + c] = v;
    } else {
        right[row * rw + c - lw] = v;
    }
}

#elif defined(PIE_SPLIT_QKV)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> packed;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> q;
[Words] [[vk::binding(2)]] RWStructuredBuffer<uint> k;
[Words] [[vk::binding(3)]] RWStructuredBuffer<uint> v;

struct Params {
    uint q_width;
    uint kv_width;
    uint row0;
};
PIE_PARAMS_FIRED(4, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint qw = params.q_width;
    uint kvw = params.kv_width;
    uint pw = qw + 2u * kvw;
    uint c = gid.x;
    uint row = PIE_FIRE(row0) + gid.y;
    if (c >= pw) {
        return;
    }
    uint value = packed[row * pw + c];
    if (c < qw) {
        q[row * qw + c] = value;
    } else if (c < qw + kvw) {
        k[row * kvw + c - qw] = value;
    } else {
        v[row * kvw + c - qw - kvw] = value;
    }
}

#elif defined(PIE_SPLIT_Q_GATE)

[Words] [[vk::binding(0)]] StructuredBuffer<uint> qg;
[Words] [[vk::binding(1)]] RWStructuredBuffer<uint> q;
[Words] [[vk::binding(2)]] RWStructuredBuffer<uint> gate;

struct Params {
    uint head;
    uint qg_width;
    uint q_width;
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

// The grid is (head words, heads, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint hd = params.head;
    uint i = gid.x;
    uint h = gid.y;
    if (i >= hd) {
        return;
    }
    uint row = PIE_FIRE(row0) + gid.z;
    uint out_at = row * params.q_width + h * hd + i;
    uint in_at = row * params.qg_width + 2u * h * hd + i;
    q[out_at] = qg[in_at];
    gate[out_at] = qg[in_at + hd];
}

#else
#error "gather/rows.slang: no kernel selected"
#endif

// pie:instantiate gather_rows_copy_words PIE_COPY=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_regions_words PIE_COPY_REGIONS=1 PIE_GROUP_X=256 PIE_TARGET=spirv
// pie:instantiate gather_rows_copy_runs_16_words PIE_COPY_RUNS=1 PIE_RUNS=16 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_16_halves PIE_COPY_RUNS=1 PIE_HALVES=1 PIE_RUNS=16 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_128_words PIE_COPY_RUNS=1 PIE_RUNS=128 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_128_halves PIE_COPY_RUNS=1 PIE_HALVES=1 PIE_RUNS=128 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_1024_words PIE_COPY_RUNS=1 PIE_RUNS=1024 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_1024_halves PIE_COPY_RUNS=1 PIE_HALVES=1 PIE_RUNS=1024 PIE_GROUP_X=256
// pie:instantiate gather_rows_words PIE_GATHER=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_halves PIE_GATHER_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_scatter_words PIE_SCATTER=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_scatter_live_words PIE_SCATTER_LIVE=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_pool_bf16 PIE_POOL=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_segment_pool_bf16 PIE_SEGMENT_POOL=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_segment_pool_f32 PIE_SEGMENT_POOL=1 PIE_F32=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_select_words PIE_SELECT=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_place_words PIE_PLACE=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_place_halves PIE_PLACE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_take_halves PIE_TAKE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_split_words PIE_SPLIT=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_split_qkv_words PIE_SPLIT_QKV=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_split_q_gate_words PIE_SPLIT_Q_GATE=1 PIE_GROUP_X=256
