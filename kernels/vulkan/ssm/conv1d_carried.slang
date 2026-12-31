#if defined(PIE_ODD)
#define PIE_POOL_LOAD(word_) word_.load()
#define PIE_POOL_STORE(word_, x_) word_.store(x_)
#endif
#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/pool.slang"

// The causal depthwise conv's decode step over a lane's buffered rows then
// its own (`prim/carry.slang`), SiLU after (or a short conv's epilogue,
// `PIE_SHORT` and `PIE_ADDS_INPUT` as `ssm/conv1d.slang`'s, `PIE_BIAS` too), a pair of
// channels (one bf16 word) a lane, a lane of the fire a grid row. Position `t` of the lane's
// run is a buffered row (`t < n`, its input read from the lane's rs buffer
// pages where it lies) or its own (`t = n`); positions below 0 are the
// committed history's rows (`ssm/conv1d.slang` keeps `hist = (conv_width -
// 1) * dilation + 1` of them, f32). The own row's output is its window's
// sum, from at most `(conv_width - 1) * dilation` buffered rows; the history
// is kept as it stands after `commit` rows of the run (none moved where
// that is zero), never past a row the lane has not committed. The own row's
// input lands in its buffer (`x_at`), whatever its state.
//
// `PIE_ODD`: an odd channel count (`ssm/conv1d.slang`'s): a row, a fire's or
// a buffered one, may start in the word the one before it ends in, and a lane
// lands each half through atomics on its word.

#define HIST_MAX 64

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<uint> weight;
[[vk::binding(2)]] StructuredBuffer<int> slots;
[[vk::binding(3)]] StructuredBuffer<int> carry;
#if defined(PIE_ODD)
#define WORD Atomic<uint>
#else
#define WORD uint
#endif
[[vk::binding(4)]] RWStructuredBuffer<WORD> y;
// The history bank and the rs list, in the chunk pool's segments, as words.
#if defined(PIE_BIAS)
[[vk::binding(5)]] StructuredBuffer<uint> bias;
#define POOL_AT 6
#else
#define POOL_AT 5
#endif
PIE_POOL_SEGMENTS(RWStructuredBuffer, WORD, POOL_AT)

struct Params {
    uint seg_words;
    uint state_origin;
    uint slot_stride;
    uint pieces;
    uint piece_first;
    uint piece_atoms;
    // The window's first lane in the fire's tables (`slots`, `carry`).
    int lane0;
    int channels;
    int conv_width;
    int dilation;
    // The fire row the window's row 0 is.
    uint row0;
    uint page_tokens;
    uint stride_words;
    // Where the input plane lies in a page, and the words a token of it
    // (`PIE_ODD`: the halves).
    uint x_at;
    uint x_row;
};
PIE_PARAMS_FIRED(POOL_AT + 4, Params, params);

PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_WRITE(uint, params.seg_words)
PIE_STATE_PIECES

#include "prim/carry.slang"

float silu(float z) {
    return z / (1.0 + exp(-z));
}

float2 pair(uint word) {
    return float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
}

// A run-ahead's carried positions a workgroup resolves once (each to its
// row's first word in the pool) for every lane's taps to read in one load.
#define PMAX 16
groupshared uint srow[PMAX];

#if defined(PIE_ODD)
// Whether the row starts at its word's second half.
groupshared uint shalf[PMAX];

void land(__ref Atomic<uint> word, uint half, float v) {
    word.and(half != 0u ? 0xffffu : 0xffff0000u);
    word.or(f32_to_bf16(v) << (16u * half));
}

void y_half(uint at, float v) {
    land(y[at >> 1], at & 1u, v);
}

void pool_half(uint word, uint half, float v) {
    uint seg, at;
    pie_pool_find(word, seg, at);
#define CONV_CARRIED_HALF(buf_) land(buf_[at], half, v);
    PIE_POOL_BRANCH(seg, CONV_CARRIED_HALF)
}

// The halves before buffer token `t`'s row in its page's plane.
uint row_halves(uint t) {
    return (t % params.page_tokens) * params.x_row;
}
#endif

// The word buffer token `t`'s input row starts in, and whether at its half.
uint2 input_row(CarryLane l, uint t) {
#if defined(PIE_ODD)
    uint halves = row_halves(t);
    return uint2(carry_page(l, t) * params.stride_words + params.x_at + (halves >> 1), halves & 1u);
#else
    return uint2(carry_word(l, t, params.x_at, params.x_row), 0u);
#endif
}

// Channels `c` and `c + 1` of the buffered row at `row`; the second is 0
// where the lane has one.
float2 input_at(uint2 row, uint c, bool both) {
#if defined(PIE_ODD)
    uint word = pie_pool_get(row.x + (c >> 1));
    if (row.y == 0u) {
        float2 v = pair(word);
        return both ? v : float2(v.x, 0.0);
    }
    return float2(bf16_to_f32(word >> 16), both ? bf16_to_f32(pie_pool_get(row.x + (c >> 1) + 1u) & 0xffffu) : 0.0);
#else
    return pair(pie_pool_get(row.x + (c >> 1)));
#endif
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 local : SV_GroupThreadID) {
    uint c = 2u * gid.x;
    uint r = gid.y;
    uint tid = local.x;
    uint chans = uint(params.channels);
    // A workgroup's lanes are one lane's channels: none returns before its
    // barrier.
    bool active = c < chans;
#if defined(PIE_ODD)
    bool both = c + 1u < chans;
#else
    bool both = true;
#endif
    uint lane = uint(PIE_FIRE(lane0)) + r;
    uint row = PIE_FIRE(row0) + r;
    int width = params.conv_width;
    int dil = params.dilation;
    int hist = (width - 1) * dil + 1;
    bool none = pie_state_none(lane);
    // Channel `c`'s history in the record (`ssm/conv1d.slang`'s column),
    // found once (a slot's history lies in one segment) and loaded first,
    // its loads overlapping the buffered rows' lookups.
    uint pitch = min(params.piece_atoms, chans);
    uint col = c % params.piece_atoms;
    uint seg = 0u;
    uint first = 0u;
    float2 past[HIST_MAX];
    if (active && !none) {
        uint slab = pie_piece_unit(lane, c) * params.slot_stride;
        pie_pool_find(params.state_origin + slab, seg, first);
#define CONV_CARRIED_LOAD(buf_) \
        for (int s = 0; s < hist; s++) { \
            uint i = first + uint(s) * pitch + col; \
            past[s] = float2(asfloat(PIE_POOL_LOAD(buf_[i])), both ? asfloat(PIE_POOL_LOAD(buf_[i + 1u])) : 0.0); \
        }
        PIE_POOL_BRANCH(seg, CONV_CARRIED_LOAD)
    }
    CarryLane cl = carry_lane(lane);
    int n = cl.n;
    int commit = min(cl.commit, n + 1);
    // The carried positions the step reads: its window's and the kept
    // history's, from `lo` to the own row; the last `PMAX` of them resolved
    // a lane a position.
    int lo = n - (width - 1) * dil;
    if (commit > 0) {
        lo = min(lo, commit - hist);
    }
    lo = max(max(lo, 0), n - int(PMAX));
    if (int(tid) < n - lo) {
        uint2 at = input_row(cl, carry_tok(cl, uint(lo) + tid));
        srow[tid] = at.x;
#if defined(PIE_ODD)
        shalf[tid] = at.y;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) {
        return;
    }
#if defined(PIE_FOLD_ONLY)
    // A group's fold (BEAM-PAGE-LISTS §11.3): the lane is a beam group's
    // set, its carried rows the ones every live beam shares, all committed;
    // it has no own row, reads no input and writes no output.
    if (none) {
        return;
    }
    float2 own = float2(0.0);
#else
    uint own_at = row * chans + c;
#if defined(PIE_ODD)
    float2 own = float2(bf16_at(x, own_at), both ? bf16_at(x, own_at + 1u) : 0.0);
    if (cl.at >= 0) {
        uint2 into = input_row(cl, uint(cl.at));
        uint half = into.y + c;
        pool_half(into.x + (half >> 1), half & 1u, own.x);
        if (both) {
            pool_half(into.x + ((half + 1u) >> 1), (half + 1u) & 1u, own.y);
        }
    }
#else
    uint own_word = x[own_at >> 1];
    if (cl.at >= 0) {
        pie_pool_set(input_row(cl, uint(cl.at)).x + (c >> 1), own_word);
    }
    float2 own = pair(own_word);
#endif
    if (none) {
        return;
    }
#endif

    // Run position `t`'s input pair: a resolved carried row in one load, an
    // earlier one through the lane's tables.
#if defined(PIE_ODD)
#define CONV_ROW(i_) uint2(srow[i_], shalf[i_])
#else
#define CONV_ROW(i_) uint2(srow[i_], 0u)
#endif
#define CONV_AT(t_, out_) \
    { \
        int t = (t_); \
        if (t < 0) { \
            out_ = past[hist + t]; \
        } else if (t >= n) { \
            out_ = own; \
        } else if (t >= lo) { \
            out_ = input_at(CONV_ROW(t - lo), c, both); \
        } else { \
            out_ = input_at(input_row(cl, carry_tok(cl, uint(t))), c, both); \
        } \
    }

#if !defined(PIE_FOLD_ONLY)
    uint tap0 = c * uint(width);
    // (a lane of one channel reads it twice: its second is landed nowhere)
    uint tap1 = both ? tap0 + uint(width) : tap0;
#if defined(PIE_BIAS)
    float2 acc = float2(bf16_at(bias, c), bf16_at(bias, both ? c + 1u : c));
#else
    float2 acc = float2(0.0);
#endif
    for (int k = 0; k < width; k++) {
        float2 tap;
        CONV_AT(n - (width - 1 - k) * dil, tap)
        float2 w = float2(bf16_at(weight, tap0 + uint(k)), bf16_at(weight, tap1 + uint(k)));
        acc += tap * w;
    }
#if defined(PIE_SHORT)
#if defined(PIE_ADDS_INPUT)
    acc += own;
#endif
#else
    acc = float2(silu(acc.x), silu(acc.y));
#endif
#if defined(PIE_ODD)
    y_half(own_at, acc.x);
    if (both) {
        y_half(own_at + 1u, acc.y);
    }
#else
    y[own_at >> 1] = pack_bf16(acc.x, acc.y);
#endif
#endif
    if (commit <= 0) {
        return;
    }
    // Every position read before any is written: the window as of `commit`.
    float2 kept[HIST_MAX];
    for (int s = 0; s < hist; s++) {
        CONV_AT(commit - hist + s, kept[s])
    }
#define CONV_CARRIED_STORE(buf_) \
    for (int s = 0; s < hist; s++) { \
        uint i = first + uint(s) * pitch + col; \
        PIE_POOL_STORE(buf_[i], asuint(kept[s].x)); \
        if (both) { \
            PIE_POOL_STORE(buf_[i + 1u], asuint(kept[s].y)); \
        } \
    }
    PIE_POOL_BRANCH(seg, CONV_CARRIED_STORE)
}

// pie:instantiate ssm_conv1d_carried_bf16 PIE_GROUP_X=128
// pie:instantiate ssm_conv1d_carried_short_add_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_carried_short_bf16 PIE_GROUP_X=128 PIE_SHORT=1
// pie:instantiate ssm_conv1d_carried_fold_bf16 PIE_GROUP_X=128 PIE_FOLD_ONLY=1
// pie:instantiate ssm_conv1d_carried_biased_bf16 PIE_GROUP_X=128 PIE_BIAS=1
// pie:instantiate ssm_conv1d_carried_odd_bf16 PIE_GROUP_X=128 PIE_ODD=1
// pie:instantiate ssm_conv1d_carried_odd_short_add_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_carried_odd_short_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_carried_odd_fold_bf16 PIE_GROUP_X=128 PIE_FOLD_ONLY=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_carried_odd_biased_bf16 PIE_GROUP_X=128 PIE_BIAS=1 PIE_ODD=1
