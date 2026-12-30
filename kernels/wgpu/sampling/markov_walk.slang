#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"

// A Markov head over a drafted block's readouts: the readout at depth `i` of
// its block adds the bias `head . embed[t]` of the token `t` the readout at
// depth `i - 1` picked (at depth 0, its own token; none where `t` lies
// outside the embeddings), and picks its biased row's first largest value,
// NaNs skipped. `PIE_PICK` is a dispatch a depth, a workgroup a row, and
// takes the pick off the biased values in f32, before they are rounded to the
// logits' element; a readout outside its block, or of NaNs alone, picks -1.
// `PIE_LAND` then lands every biased row, a readout outside its block as it
// was: an invocation a word, so two rows that share one (bf16 rows of odd
// width) are one invocation's, and a half past the rows is kept. A NaN is
// read off the logit's own bits: a driver may take a sum for no NaN, and drop
// the test of its bits.

// Rows an x axis of workgroups carries before they ride y (`fold` in
// `sampling.rs`).
#define FOLD 32768u
#define NONE 0xffffffffu

#ifdef PIE_F32
[[vk::binding(0)]] StructuredBuffer<float> logits;
#else
[[vk::binding(0)]] StructuredBuffer<uint> logits;
#endif
[[vk::binding(1)]] StructuredBuffer<int> tokens;
[[vk::binding(2)]] StructuredBuffer<int> positions;
[[vk::binding(3)]] StructuredBuffer<int> ends;
[[vk::binding(4)]] StructuredBuffer<uint> embed;
[[vk::binding(5)]] StructuredBuffer<uint> head;
#if defined(PIE_PICK)
[[vk::binding(6)]] RWStructuredBuffer<int> picks;
#define PARAMS_AT 7
#else
[[vk::binding(6)]] StructuredBuffer<int> picks;
#ifdef PIE_F32
[[vk::binding(7)]] RWStructuredBuffer<float> biased;
#else
[[vk::binding(7)]] RWStructuredBuffer<uint> biased;
#endif
#define PARAMS_AT 8
#endif

struct Params {
    uint vocab;
    uint rank;
    int embeds;
    int steps;
#if defined(PIE_PICK)
    int step;
#endif
    uint rows;
    // The element of each plane, bound whole, the launch's rows start at.
    uint logits_from;
    uint tokens_from;
    uint positions_from;
    uint ends_from;
    uint picks_from;
#if !defined(PIE_PICK)
    uint biased_from;
#endif
};
PIE_PARAMS_FIRED(PARAMS_AT, Params, params);

float logit(uint i) {
#ifdef PIE_F32
    return logits[PIE_FIRE(logits_from) + i];
#else
    return bf16_at(logits, PIE_FIRE(logits_from) + i);
#endif
}

int end_of(uint r) {
    return ends[PIE_FIRE(ends_from) + r];
}

int token_of(uint r) {
    return tokens[PIE_FIRE(tokens_from) + r];
}

int pick_of(uint r) {
    return picks[PIE_FIRE(picks_from) + r];
}

// Row `r`'s place past its block's first (`ends - steps + 1`), -1 outside it.
int place_of(uint r) {
    int d = positions[PIE_FIRE(positions_from) + r] - (end_of(r) - params.steps + 1);
    return d >= 0 && d < params.steps ? d : -1;
}

// Row `r`'s depth: its place, or 0 where the row before it is not its
// block's previous one (it reads its own token, as a block's first does).
int depth_of(uint r) {
    int d = place_of(r);
    if (d > 0 && (r == 0u || place_of(r - 1u) != d - 1 || end_of(r - 1u) != end_of(r))) {
        return 0;
    }
    return d;
}

float bias(int token, uint v) {
    if (token < 0 || token >= params.embeds) {
        return 0.0;
    }
    float sum = 0.0;
    for (uint d = 0u; d < params.rank; d++) {
        sum += bf16_at(head, v * params.rank + d) * bf16_at(embed, uint(token) * params.rank + d);
    }
    return sum;
}

#if defined(PIE_PICK)

groupshared float best_v[PIE_GROUP_X];
groupshared uint best_i[PIE_GROUP_X];
groupshared int walk_depth;

bool beats(float v, uint i, float bv, uint bi) {
    return i != NONE && (bi == NONE || v > bv || (v == bv && i < bi));
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint row = group.x + group.y * FOLD;
    if (row >= PIE_FIRE(rows)) {
        return;
    }
    uint lid = local.x;
    // Read uniformly: WGSL lets a barrier follow only workgroup-uniform
    // control flow.
    if (lid == 0u) {
        walk_depth = depth_of(row);
    }
    GroupMemoryBarrierWithGroupSync();
    int depth = workgroupUniformLoad(walk_depth);
    if (depth < 0) {
        if (params.step == 0 && lid == 0u) {
            picks[PIE_FIRE(picks_from) + row] = -1;
        }
        return;
    }
    if (depth != params.step) {
        return;
    }
    int token = depth == 0 ? token_of(row) : pick_of(row - 1u);
    float bv = 0.0;
    uint bi = NONE;
    for (uint v = lid; v < params.vocab; v += uint(PIE_GROUP_X)) {
        float x = logit(row * params.vocab + v);
        float y = x + bias(token, v);
        if (!ieee_is_nan(x) && !ieee_is_nan(y) && beats(y, v, bv, bi)) {
            bv = y;
            bi = v;
        }
    }
    best_v[lid] = bv;
    best_i[lid] = bi;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = uint(PIE_GROUP_X) >> 1; stride > 0u; stride >>= 1) {
        if (lid < stride && beats(best_v[lid + stride], best_i[lid + stride], best_v[lid], best_i[lid])) {
            best_v[lid] = best_v[lid + stride];
            best_i[lid] = best_i[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        picks[PIE_FIRE(picks_from) + row] = best_i[0] == NONE ? -1 : int(best_i[0]);
    }
}

#else

float landed(uint at) {
    uint row = at / params.vocab;
    uint v = at - row * params.vocab;
    int depth = depth_of(row);
    float y = logit(at);
    if (depth < 0 || ieee_is_nan(y)) {
        return y;
    }
    return y + bias(depth == 0 ? token_of(row) : pick_of(row - 1u), v);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint lane = PIE_FLAT_LANE(gid);
    uint total = PIE_FIRE(rows) * params.vocab;
#ifdef PIE_F32
    if (lane < total) {
        biased[PIE_FIRE(biased_from) + lane] = landed(lane);
    }
#else
    uint skip = PIE_FIRE(biased_from) & 1u;
    uint word = (PIE_FIRE(biased_from) >> 1) + lane;
    uint lo = 2u * lane;
    if (lo >= skip + total) {
        return;
    }
    uint held = biased[word];
    uint low = lo >= skip ? f32_to_bf16(landed(lo - skip)) : held & 0xffffu;
    uint high = lo + 1u < skip + total ? f32_to_bf16(landed(lo + 1u - skip)) : held >> 16u;
    biased[word] = low | (high << 16u);
#endif
}

#endif

// pie:instantiate sampling_markov_walk_pick_bf16 PIE_PICK=1 PIE_GROUP_X=256
// pie:instantiate sampling_markov_walk_pick_f32 PIE_PICK=1 PIE_GROUP_X=256 PIE_F32=1
// pie:instantiate sampling_markov_walk_land_bf16 PIE_GROUP_X=256
// pie:instantiate sampling_markov_walk_land_f32 PIE_GROUP_X=256 PIE_F32=1
