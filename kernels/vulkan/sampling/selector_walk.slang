#include "prim/bf16.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"

// A block draft's greedy walk over each lane's rows of `k` candidates, one
// workgroup a lane, an invocation a candidate: a candidate scores its unary
// logit plus `sum(pred[prev] * hp[row] * succ[candidate])` (`hp` 1 where the
// call has none; no sum where either id lies outside the vocabulary), the
// first largest is the row's pick, and the pick is the next row's `prev`,
// the lane's own token the first's. A NaN is picked at candidate 0 alone.
// With `first` 1 the lane's anchor row takes its first candidate unscored.

// Lanes an x axis of workgroups carries before they ride y (`fold` in
// `sampling.rs`).
#define FOLD 32768u

[[vk::binding(0)]] StructuredBuffer<int> cand;
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<float> unary;
[[vk::binding(3)]] StructuredBuffer<uint> hp;
[[vk::binding(4)]] StructuredBuffer<int> tokens;
[[vk::binding(5)]] StructuredBuffer<uint> pred;
[[vk::binding(6)]] StructuredBuffer<uint> succ;
[[vk::binding(7)]] RWStructuredBuffer<int> picks;

struct Params {
    uint k;
    uint rank;
    int vocab;
    uint has_hp;
    uint first;
    // The window's CSR lies at int `indptr_at` of the fire's packed windows
    // table, which is bound whole.
    uint indptr_at;
    uint lanes;
    uint rows;
    // The element of each plane, bound whole, the launch's rows start at.
    uint cand_from;
    uint unary_from;
    uint hp_from;
    uint tokens_from;
    uint picks_from;
};
PIE_PARAMS_FIRED(8, Params, params);

int cand_at(uint row, uint c) {
    return cand[PIE_FIRE(cand_from) + row * params.k + c];
}

groupshared int walk_begin;
groupshared int walk_end;
groupshared float score[PIE_GROUP_X];
groupshared int prev;

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint lane = group.x + group.y * FOLD;
    if (lane >= PIE_FIRE(lanes)) {
        return;
    }
    uint c = local.x;
    uint k = params.k;
    uint rank = params.rank;
    // Read uniformly: WGSL lets a barrier follow only workgroup-uniform
    // control flow.
    if (c == 0u) {
        walk_begin = indptr[PIE_FIRE(indptr_at) + lane];
        walk_end = min(indptr[PIE_FIRE(indptr_at) + lane + 1u], int(PIE_FIRE(rows)));
    }
    GroupMemoryBarrierWithGroupSync();
    int begin = workgroupUniformLoad(walk_begin);
    int end = workgroupUniformLoad(walk_end);
    if (end <= begin) {
        return;
    }
    if (c == 0u) {
        if (params.first > 0u) {
            picks[PIE_FIRE(picks_from) + uint(begin)] = cand_at(uint(begin), 0u);
        }
        prev = tokens[PIE_FIRE(tokens_from) + uint(begin)];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint row = uint(begin) + params.first; row < uint(end); row++) {
        if (c < k) {
            int from = prev;
            int to = cand_at(row, c);
            float sum = 0.0;
            if (from >= 0 && from < params.vocab && to >= 0 && to < params.vocab) {
                for (uint d = 0u; d < rank; d++) {
                    float a = bf16_at(pred, uint(from) * rank + d);
                    if (params.has_hp != 0u) {
                        a *= bf16_at(hp, PIE_FIRE(hp_from) + row * rank + d);
                    }
                    sum += a * bf16_at(succ, uint(to) * rank + d);
                }
            }
            score[c] = unary[PIE_FIRE(unary_from) + row * k + c] + sum;
        }
        GroupMemoryBarrierWithGroupSync();
        if (c == 0u) {
            uint best = 0u;
            for (uint j = 1u; j < k; j++) {
                if (!ieee_is_nan(score[j]) && !ieee_is_nan(score[best]) && score[j] > score[best]) {
                    best = j;
                }
            }
            prev = cand_at(row, best);
            picks[PIE_FIRE(picks_from) + row] = prev;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// pie:instantiate sampling_selector_walk_bf16 PIE_GROUP_X=16
