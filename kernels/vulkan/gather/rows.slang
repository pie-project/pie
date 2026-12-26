#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/params.slang"

// Row movement, in 32-bit words: a bf16 row moves two values a word, an f32
// or i32 row one, so every mover but the pool is blind to the element and
// the host states widths in words. A word a lane, a row a grid row (`y`).
// `PIE_<KERNEL>` picks the kernel:
//
// - `PIE_COPY`: a flat run of words.
// - `PIE_COPY_RUNS`: runs of words between the pool's segments and two arena
//   buffers, the runs in the fire block.
// - `PIE_COPY_REGIONS`: runs of words, each `(from, to, words)` of a table
//   that lies in backend-vulkan's fire block, a run a grid row (`y`): a fire's
//   readout moves by values the host writes, under commands that stay.
// - `PIE_GATHER`: `out[i] = in[rows[i]]`; `PIE_SCATTER`: `out[rows[i]] =
//   in[i]`; `PIE_SCATTER_LIVE`: the same, skipping a negative row.
//   `PIE_GATHER_HALVES`: the gather over rows of an odd count of 16-bit
//   values, landed flat a word an invocation; a value past them is kept.
// - `PIE_POOL`: bf16 rows averaged in blocks of `block` (a word a lane, two
//   values).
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

[[vk::binding(0)]] StructuredBuffer<uint> src;
[[vk::binding(1)]] RWStructuredBuffer<uint> dst;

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
    if (gid.x < uint(max(PIE_FIRE(words), 0))) {
        dst[PIE_FIRE(dst_at) + gid.x] = src[PIE_FIRE(src_at) + gid.x];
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
[[vk::binding(0)]] RWStructuredBuffer<uint> arena_a;
[[vk::binding(1)]] RWStructuredBuffer<uint> arena_b;
[[vk::binding(2)]] RWStructuredBuffer<uint> pie_seg0;
#if defined(PIE_POOL_SEG_COUNT) && PIE_POOL_SEG_COUNT == 1
// One segment (`prim/pool.slang`'s one-segment form): the others name it.
#define pie_seg1 pie_seg0
#define pie_seg2 pie_seg0
#define pie_seg3 pie_seg0
#else
[[vk::binding(3)]] RWStructuredBuffer<uint> pie_seg1;
[[vk::binding(4)]] RWStructuredBuffer<uint> pie_seg2;
[[vk::binding(5)]] RWStructuredBuffer<uint> pie_seg3;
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
    case 0u: return pie_seg0[at];
    case 1u: return pie_seg1[at];
    case 2u: return pie_seg2[at];
    case 3u: return pie_seg3[at];
    case 4u: return arena_a[at];
    default: return arena_b[at];
    }
}

void write_space(uint space, uint at, uint word) {
    switch (space) {
    case 0u: pie_seg0[at] = word; break;
    case 1u: pie_seg1[at] = word; break;
    case 2u: pie_seg2[at] = word; break;
    case 3u: pie_seg3[at] = word; break;
    case 4u: arena_a[at] = word; break;
    default: arena_b[at] = word; break;
    }
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.y >= PIE_FIRE(count)) {
        return;
    }
    uint4 run = PIE_FIRE(runs[gid.y]);
    uint from_space = run.x >> 16u;
    uint to_space = run.x & 0xffffu;
    for (uint w = gid.x; w < run.w; w += PIE_GROUP_X * 65535u) {
        write_space(to_space, run.z + w, read_space(from_space, run.y + w));
    }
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

[[vk::binding(0)]] StructuredBuffer<uint> in_;
[[vk::binding(1)]] RWStructuredBuffer<uint> out_;
[[vk::binding(2)]] StructuredBuffer<int> rows;

struct Params {
    uint pitch;
    uint count;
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
    // The halves of another window before `out_`'s first in its first word.
    uint lead;
};
PIE_PARAMS_FIRED(3, Params, params);

uint gathered(uint at) {
    uint i = at / params.pitch;
    uint from = uint(rows[i]) * params.pitch + (at - i * params.pitch);
    return (in_[from >> 1u] >> ((from & 1u) * 16u)) & 0xffffu;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint lead = PIE_FIRE(lead);
    uint end = lead + PIE_FIRE(count) * params.pitch;
    uint lane = PIE_FLAT_LANE(gid);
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
        uint word = x[(o * params.block + r) * params.words + c];
        acc += float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
    }
    acc /= float(params.block);
    y[o * params.words + c] = pack_bf16(acc.x, acc.y);
}

#elif defined(PIE_SEGMENT_POOL)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> bounds;
[[vk::binding(2)]] RWStructuredBuffer<float> y;

struct Params {
    uint width;
    int x_rows;
    uint lanes;
    uint pooling;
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
    y[lane * params.width + c] = v;
}

#elif defined(PIE_SELECT)

[[vk::binding(0)]] StructuredBuffer<uint> table;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint stride;
    uint offset;
    uint width;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    if (c < params.width) {
        y[gid.y * params.width + c] = table[gid.y * params.stride + params.offset + c];
    }
}

#elif defined(PIE_PLACE)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint stride;
    uint offset;
    uint width;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    if (c < params.width) {
        y[gid.y * params.stride + params.offset + c] = x[gid.y * params.width + c];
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
    // The halves of another window before `y`'s first in its first word.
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
    uint lane = PIE_FLAT_LANE(gid);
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
    // The halves of another window before the part's first value in its
    // first word, and before `y`'s in its.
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
    uint lane = PIE_FLAT_LANE(gid);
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

[[vk::binding(0)]] StructuredBuffer<uint> src;
[[vk::binding(1)]] RWStructuredBuffer<uint> left;
[[vk::binding(2)]] RWStructuredBuffer<uint> right;

struct Params {
    uint left_width;
    uint right_width;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint row = gid.y;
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

[[vk::binding(0)]] StructuredBuffer<uint> packed;
[[vk::binding(1)]] RWStructuredBuffer<uint> q;
[[vk::binding(2)]] RWStructuredBuffer<uint> k;
[[vk::binding(3)]] RWStructuredBuffer<uint> v;

struct Params {
    uint q_width;
    uint kv_width;
};
PIE_PARAMS_FIRED(4, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint qw = params.q_width;
    uint kvw = params.kv_width;
    uint pw = qw + 2u * kvw;
    uint c = gid.x;
    uint row = gid.y;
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

[[vk::binding(0)]] StructuredBuffer<uint> qg;
[[vk::binding(1)]] RWStructuredBuffer<uint> q;
[[vk::binding(2)]] RWStructuredBuffer<uint> gate;

struct Params {
    uint head;
    uint qg_width;
    uint q_width;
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
    uint out_at = gid.z * params.q_width + h * hd + i;
    uint in_at = gid.z * params.qg_width + 2u * h * hd + i;
    q[out_at] = qg[in_at];
    gate[out_at] = qg[in_at + hd];
}

#else
#error "gather/rows.slang: no kernel selected"
#endif

// pie:instantiate gather_rows_copy_words PIE_COPY=1 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_regions_words PIE_COPY_REGIONS=1 PIE_GROUP_X=256 PIE_TARGET=spirv
// pie:instantiate gather_rows_copy_runs_16_words PIE_COPY_RUNS=1 PIE_RUNS=16 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_128_words PIE_COPY_RUNS=1 PIE_RUNS=128 PIE_GROUP_X=256
// pie:instantiate gather_rows_copy_runs_1024_words PIE_COPY_RUNS=1 PIE_RUNS=1024 PIE_GROUP_X=256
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
