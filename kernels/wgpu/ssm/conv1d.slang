#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/pool.slang"

// The causal depthwise conv over a recurrent slot's history, SiLU after, a
// pair of channels (one bf16 word) a lane. `PIE_SHORT` lands the conv with no
// SiLU (a short conv): its input row added back where `PIE_ADDS_INPUT`
// (`ConvOut::Residual`), else the conv alone (`ConvOut::Plain`). A slot keeps the last `hist =
// (conv_width - 1) * dilation + 1` input rows of its request in f32, `hist`
// rows of `channels`, and the conv rolls them in place.
//
// The default form is one decode step a row (`slots[row]`). `PIE_CHUNKED`
// walks a request's rows of the query CSR `indptr` (its slot at its first
// row). `PIE_COMMITTED` walks a request's rows of a speculative window: its
// rows are the CSR's plus `replay[lane0 + r]` replayed ones before them, and
// the slot keeps the history as of row `commit[lane0 + r]` (none when that is
// zero; no slot when `slots[lane0 + r] < 0`).
//
// `PIE_SNAPS` (with either): a request's lane also lands the history as of
// up to `PIE_RS_SNAPSHOTS` rows inside it in records of their own
// (`prim/pool.slang`, CONTRACT-BC 16).
//
// `PIE_OWN` (a short conv's step and chunked walk): each row's own taps, a run
// of `conv_width` for each of `groups` equal runs of channels, are added to
// the weight's.
//
// `PIE_BIAS`: a bias a channel, added to the sum before the SiLU.
//
// Weights are `[channels, conv_width]`, the taps of channel `c` at
// `c * conv_width`. The grid is (channel pairs, rows or requests).
//
// `PIE_ODD`: an odd channel count. The last
// lane has one channel, and a row may start in the word the one before it
// ends in: a lane lands each half through atomics on its word, whose other
// half keeps what another lane lands there.

#define HIST_MAX 64

#if defined(PIE_ODD)
#define Y_WORD Atomic<uint>
#else
#define Y_WORD uint
#endif

#if defined(PIE_COMMITTED)
[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<int> replay;
[[vk::binding(3)]] StructuredBuffer<int> commit;
[[vk::binding(4)]] StructuredBuffer<int> slots;
[[vk::binding(5)]] StructuredBuffer<uint> weight;
[[vk::binding(6)]] RWStructuredBuffer<Y_WORD> y;
#if defined(PIE_SNAPS)
[[vk::binding(7)]] StructuredBuffer<int> pie_snaps;
#define SEGMENTS_AT 8
#else
#define SEGMENTS_AT 7
#endif
#elif defined(PIE_CHUNKED)
[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<uint> weight;
[[vk::binding(3)]] StructuredBuffer<uint> slots;
[[vk::binding(4)]] RWStructuredBuffer<Y_WORD> y;
#if defined(PIE_OWN)
[[vk::binding(5)]] StructuredBuffer<uint> own_taps;
#define SEGMENTS_AT 6
#elif defined(PIE_SNAPS)
[[vk::binding(5)]] StructuredBuffer<int> pie_snaps;
#define SEGMENTS_AT 6
#else
#define SEGMENTS_AT 5
#endif
#else
[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<uint> weight;
[[vk::binding(2)]] StructuredBuffer<uint> slots;
[[vk::binding(3)]] RWStructuredBuffer<Y_WORD> y;
#if defined(PIE_OWN)
[[vk::binding(4)]] StructuredBuffer<uint> own_taps;
#define SEGMENTS_AT 5
#else
#define SEGMENTS_AT 4
#endif
#endif
#if defined(PIE_BIAS)
[[vk::binding(SEGMENTS_AT)]] StructuredBuffer<uint> bias;
#define POOL_AT (SEGMENTS_AT + 1)
#else
#define POOL_AT SEGMENTS_AT
#endif
// The history bank, in the chunk pool's segments (`prim/pool.slang`).
PIE_POOL_SEGMENTS(RWStructuredBuffer, float, POOL_AT)
#define PARAMS_AT (POOL_AT + 4)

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
    int channels;
    int conv_width;
    int dilation;
    // The fire row a window's row 0 is: `x`, `y` and the slots table are the
    // fire's whole, bound once whatever window a fire cuts (0 for the
    // committed form, whose extended planes are the window's).
    uint row0;
#if defined(PIE_CHUNKED) || defined(PIE_COMMITTED)
    // The window's CSR lies at int `indptr_at` of the fire's packed windows
    // table, which is bound whole: one view whatever window a fire cuts.
    int indptr_at;
#endif
#if defined(PIE_SNAPS)
    int snap_lane0;
#endif
#if defined(PIE_OWN)
    int groups;
#endif
};
PIE_PARAMS_FIRED(PARAMS_AT, Params, params);

#if defined(PIE_CHUNKED) || defined(PIE_COMMITTED)
// The window's CSR boundary `i`.
int csr(uint i) {
    return indptr[uint(PIE_FIRE(indptr_at)) + i];
}
#endif
PIE_POOL_READ(float, params.seg_words)
PIE_POOL_WRITE(float, params.seg_words)
PIE_POOL_VIEW(state, float, params.state_origin)
PIE_STATE_PIECES
#if defined(PIE_SNAPS)
PIE_STATE_SNAPSHOTS
#endif

// Where channel `c`'s history lies in the record of `slots` entry `at`: a
// piece is `[hist][min(piece_atoms, chans)]`, the channel axis innermost.
struct Column {
    uint slab;
    uint pitch;
    uint col;
    // Whether the lane's second channel is there.
    bool both;
};

Column column(uint at, uint chans, uint c) {
    Column out;
    out.slab = pie_piece_unit(at, c) * params.slot_stride;
    out.pitch = min(params.piece_atoms, chans);
    out.col = c % params.piece_atoms;
    out.both = paired(chans, c);
    return out;
}

float silu(float z) {
    return z / (1.0 + exp(-z));
}

// Whether a lane whose first channel is `c` has a second.
bool paired(uint chans, uint c) {
#if defined(PIE_ODD)
    return c + 1u < chans;
#else
    return true;
#endif
}

// Channels `c` and `c + 1` of row `row`.
float2 x_at(uint row, uint chans, uint c) {
#if defined(PIE_ODD)
    uint at = (PIE_FIRE(row0) + row) * chans + c;
    return float2(bf16_at(x, at), paired(chans, c) ? bf16_at(x, at + 1u) : 0.0);
#else
    uint word = x[((PIE_FIRE(row0) + row) * chans + c) >> 1];
    return float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
#endif
}

#if defined(PIE_ODD)
void y_half(uint at, float v) {
    uint shift = (at & 1u) * 16u;
    y[at >> 1].and(~(0xffffu << shift));
    y[at >> 1].or(f32_to_bf16(v) << shift);
}
#endif

// Channels `c` and `c + 1` of row `row` of the output.
void y_land(uint row, uint chans, uint c, float2 v) {
    uint at = (PIE_FIRE(row0) + row) * chans + c;
#if defined(PIE_ODD)
    y_half(at, v.x);
    if (paired(chans, c)) {
        y_half(at + 1u, v.y);
    }
#else
    y[at >> 1] = pack_bf16(v.x, v.y);
#endif
}

// Tap `k` of channels `c` and `c + 1` at row `row`.
float2 tap_at(uint row, uint chans, uint c, int k) {
    uint width = uint(params.conv_width);
    // (a lane of one channel reads it twice: its second is landed nowhere)
    uint d = paired(chans, c) ? c + 1u : c;
    float2 w = float2(bf16_at(weight, c * width + uint(k)), bf16_at(weight, d * width + uint(k)));
#if defined(PIE_OWN)
    uint groups = uint(params.groups);
    uint each = chans / groups;
    uint first = (PIE_FIRE(row0) + row) * groups * width + uint(k);
    w += float2(bf16_at(own_taps, first + c / each * width), bf16_at(own_taps, first + d / each * width));
#endif
    return w;
}

void y_put(uint row, uint chans, uint c, float2 v) {
#if defined(PIE_BIAS)
    v += float2(bf16_at(bias, c), bf16_at(bias, paired(chans, c) ? c + 1u : c));
#endif
#if defined(PIE_SHORT)
#if defined(PIE_ADDS_INPUT)
    v += x_at(row, chans, c);
#endif
    y_land(row, chans, c, v);
#else
    y_land(row, chans, c, float2(silu(v.x), silu(v.y)));
#endif
}

// The slot's `hist` rows of channels `c`, `c + 1` (column `at.col`).
// A slot's history lies in the slot, so in one segment: found once.
void past_load(Column at, int hist, out float2 past[HIST_MAX]) {
    uint seg, first;
    pie_pool_find(params.state_origin + at.slab, seg, first);
#define CONV_PAST_LOAD(buf_) \
    for (int s = 0; s < hist; s++) { \
        uint i = first + uint(s) * at.pitch + at.col; \
        past[s] = float2(buf_[i], at.both ? buf_[i + 1u] : 0.0); \
    }
    PIE_POOL_BRANCH(seg, CONV_PAST_LOAD)
}

void past_put(Column at, int s, float2 v) {
    uint seg, first;
    pie_pool_find(params.state_origin + at.slab, seg, first);
    uint i = first + uint(s) * at.pitch + at.col;
#define CONV_PAST_PUT(buf_) \
    buf_[i] = v.x; \
    if (at.both) { \
        buf_[i + 1u] = v.y; \
    }
    PIE_POOL_BRANCH(seg, CONV_PAST_PUT)
}

#if defined(PIE_COMMITTED) || defined(PIE_CHUNKED)
// Rows `begin .. begin + span` convolved over the slot's history, which then
// rolls to the history as of row `keep` (none when `keep <= 0`); snapshot
// lane `snap`'s records (none when negative) take the history as of their
// rows.
void walk(Column slab, int begin, int span, int keep, uint chans, uint c, int snap) {
    int width = params.conv_width;
    int dil = params.dilation;
    int hist = (width - 1) * dil + 1;
    float2 past[HIST_MAX];
    past_load(slab, hist, past);
    for (int t = 0; t < span; t++) {
        float2 acc = float2(0.0);
        for (int k = 0; k < width; k++) {
            int src = t - (width - 1 - k) * dil;
            float2 tap = src < 0 ? past[hist + src] : x_at(uint(begin + src), chans, c);
            acc += tap * tap_at(uint(begin + t), chans, c, k);
        }
        y_put(uint(begin + t), chans, c, acc);
    }
#if defined(PIE_SNAPS)
    for (uint n = 0u; n < PIE_RS_SNAPSHOTS; n++) {
        int at = pie_snap_row(snap, n);
        if (at <= 0 || at > span) {
            break;
        }
        Column into;
        into.slab = pie_snap_unit(uint(snap), n, c) * params.slot_stride;
        into.pitch = slab.pitch;
        into.col = slab.col;
        into.both = slab.both;
        for (int s = 0; s < hist; s++) {
            int src = at - hist + s;
            past_put(into, s, src < 0 ? past[hist + src] : x_at(uint(begin + src), chans, c));
        }
    }
#endif
    if (keep <= 0) {
        return;
    }
    for (int s = 0; s < hist; s++) {
        int src = keep - hist + s;
        past_put(slab, s, src < 0 ? past[hist + src] : x_at(uint(begin + src), chans, c));
    }
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = 2u * gid.x;
    uint r = gid.y;
    uint chans = uint(params.channels);
    if (c >= chans) {
        return;
    }
    int width = params.conv_width;
    int hist = (width - 1) * params.dilation + 1;

#if defined(PIE_COMMITTED)
    uint lane = uint(PIE_FIRE(lane0)) + r;
    int begin = csr(r);
    for (uint j = 0; j < r; j++) {
        begin += replay[uint(PIE_FIRE(lane0)) + j];
    }
    int span = (csr(r + 1) - csr(r)) + replay[lane];
    if (span <= 0 || pie_state_none(lane)) {
        return;
    }
#if defined(PIE_SNAPS)
    int snap = pie_snap_lane(r);
#else
    int snap = -1;
#endif
    walk(column(lane, chans, c), begin, span, min(commit[lane], span), chans, c, snap);
#elif defined(PIE_CHUNKED)
    int begin = csr(r);
    int span = csr(r + 1) - begin;
    if (span <= 0) {
        return;
    }
#if defined(PIE_SNAPS)
    int snap = pie_snap_lane(r);
#else
    int snap = -1;
#endif
    walk(column(PIE_FIRE(row0) + uint(begin), chans, c), begin, span, span, chans, c, snap);
#else
    // A padding row holds no record (its slot -1): it folds nothing.
    if (pie_state_none(PIE_FIRE(row0) + r)) {
        return;
    }
    Column slab = column(PIE_FIRE(row0) + r, chans, c);
    float2 past[HIST_MAX];
    past_load(slab, hist, past);
    float2 fresh = x_at(r, chans, c);
    float2 acc = float2(0.0);
    for (int k = 0; k + 1 < width; k++) {
        acc += past[k * params.dilation + 1] * tap_at(r, chans, c, k);
    }
    acc += fresh * tap_at(r, chans, c, width - 1);
    y_put(r, chans, c, acc);
    for (int s = 0; s + 1 < hist; s++) {
        past_put(slab, s, past[s + 1]);
    }
    past_put(slab, hist - 1, fresh);
#endif
}

// pie:instantiate ssm_conv1d_bf16 PIE_GROUP_X=128
// pie:instantiate ssm_conv1d_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1
// pie:instantiate ssm_conv1d_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1
// pie:instantiate ssm_conv1d_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1
// pie:instantiate ssm_conv1d_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1
// pie:instantiate ssm_conv1d_short_add_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_short_add_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_short_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SHORT=1
// pie:instantiate ssm_conv1d_short_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_SHORT=1
// pie:instantiate ssm_conv1d_short_add_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_short_add_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_short_add_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ADDS_INPUT=1
// pie:instantiate ssm_conv1d_short_bf16 PIE_GROUP_X=128 PIE_SHORT=1
// pie:instantiate ssm_conv1d_short_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1
// pie:instantiate ssm_conv1d_short_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_SHORT=1
// pie:instantiate ssm_conv1d_short_add_own_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_OWN=1
// pie:instantiate ssm_conv1d_short_own_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_OWN=1
// pie:instantiate ssm_conv1d_short_add_own_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_OWN=1
// pie:instantiate ssm_conv1d_short_own_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_OWN=1
// pie:instantiate ssm_conv1d_biased_bf16 PIE_GROUP_X=128 PIE_BIAS=1
// pie:instantiate ssm_conv1d_biased_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_BIAS=1
// pie:instantiate ssm_conv1d_biased_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_BIAS=1
// pie:instantiate ssm_conv1d_biased_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_BIAS=1
// pie:instantiate ssm_conv1d_biased_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_BIAS=1
// pie:instantiate ssm_conv1d_odd_bf16 PIE_GROUP_X=128 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_own_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_OWN=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_own_bf16 PIE_GROUP_X=128 PIE_SHORT=1 PIE_OWN=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_own_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_OWN=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_own_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SHORT=1 PIE_OWN=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_biased_bf16 PIE_GROUP_X=128 PIE_BIAS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_biased_chunked_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_BIAS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_biased_chunked_snap_bf16 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1 PIE_BIAS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_add_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ADDS_INPUT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_short_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_SHORT=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_biased_committed_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_BIAS=1 PIE_ODD=1
// pie:instantiate ssm_conv1d_odd_biased_committed_snap_bf16 PIE_GROUP_X=128 PIE_COMMITTED=1 PIE_SNAPS=1 PIE_BIAS=1 PIE_ODD=1
