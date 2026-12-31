#include "prim/bf16.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"

// Each row's `k` largest values and their columns, best first, one workgroup
// a row: the earlier column of two equal values first, NaNs skipped by their
// bits, a slot past the row's values 0 at column 0. Each invocation keeps the
// best `k` of its columns in order; `k` rounds of a reduction through
// workgroup memory then take the best of their heads. Rows are bf16 two a
// word, or f32 with `PIE_F32`. The planes are bound whole, the launch's rows
// from the element each states on.

#define NONE 0xffffffffu
#define MOST 16
// Rows an x axis of workgroups carries before they ride y (`fold` in
// `sampling.rs`).
#define FOLD 32768u

#ifdef PIE_F32
[[vk::binding(0)]] StructuredBuffer<float> x;
#else
[[vk::binding(0)]] StructuredBuffer<uint> x;
#endif
[[vk::binding(1)]] RWStructuredBuffer<float> values;
[[vk::binding(2)]] RWStructuredBuffer<int> indices;

struct Params {
    uint width;
    uint k;
    uint rows;
    uint x_from;
    uint values_from;
    uint indices_from;
};
PIE_PARAMS_FIRED(3, Params, params);

float x_at(uint i) {
#ifdef PIE_F32
    return x[PIE_FIRE(x_from) + i];
#else
    return bf16_at(x, PIE_FIRE(x_from) + i);
#endif
}

groupshared float best_v[PIE_GROUP_X];
groupshared uint best_i[PIE_GROUP_X];

// Whether candidate (`v`, `i`) beats (`bv`, `bi`): any index beats none,
// then the larger value, then the earlier index.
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
    uint k = min(params.k, uint(MOST));
    float kept_v[MOST];
    uint kept_i[MOST];
    for (uint j = 0u; j < uint(MOST); j++) {
        kept_v[j] = 0.0;
        kept_i[j] = NONE;
    }
    for (uint c = lid; c < params.width; c += uint(PIE_GROUP_X)) {
        float v = x_at(row * params.width + c);
        if (ieee_is_nan(v) || !beats(v, c, kept_v[k - 1u], kept_i[k - 1u])) {
            continue;
        }
        uint at = k - 1u;
        while (at > 0u && beats(v, c, kept_v[at - 1u], kept_i[at - 1u])) {
            kept_v[at] = kept_v[at - 1u];
            kept_i[at] = kept_i[at - 1u];
            at--;
        }
        kept_v[at] = v;
        kept_i[at] = c;
    }
    uint head = 0u;
    for (uint slot = 0u; slot < k; slot++) {
        uint mine = head < k ? kept_i[head] : NONE;
        best_v[lid] = head < k ? kept_v[head] : 0.0;
        best_i[lid] = mine;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = uint(PIE_GROUP_X) >> 1; stride > 0u; stride >>= 1) {
            if (lid < stride && beats(best_v[lid + stride], best_i[lid + stride], best_v[lid], best_i[lid])) {
                best_v[lid] = best_v[lid + stride];
                best_i[lid] = best_i[lid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        uint top = best_i[0];
        if (lid == 0u) {
            values[PIE_FIRE(values_from) + row * params.k + slot] = top == NONE ? 0.0 : best_v[0];
            indices[PIE_FIRE(indices_from) + row * params.k + slot] = int(top == NONE ? 0u : top);
        }
        if (mine != NONE && mine == top) {
            head++;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// pie:instantiate sampling_topk_bf16 PIE_GROUP_X=256
// pie:instantiate sampling_topk_f32 PIE_GROUP_X=256 PIE_F32=1
