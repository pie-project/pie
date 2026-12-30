#include "prim/bf16.slang"
#include "prim/pair.slang"
#include "prim/params.slang"

// What follows an attention read, on bf16 outputs a word (two head
// columns) a lane. `PIE_MERGE`: two readings of the same rows folded by
// their base-2 log-sum-exps into one, with the merged LSE; a reading whose
// LSE is not finite gives way to the other. Every plane is bound whole, the
// launch's rows from its element `<plane>_from`. `PIE_SINK`: each head rescaled
// in place by `sigmoid(lse ln2 - sink)`, its learned sink's share.
// `PIE_SOFTCAP`: logits capped in place, `cap * tanh(x / cap)`, over a flat
// run folded onto two grid axes. `PIE_<KERNEL>` picks the kernel.

float2 word_pair(uint w) {
    return float2(bf16_to_f32(w & 0xffffu), bf16_to_f32(w >> 16));
}

bool finite(float v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

#if defined(PIE_MERGE)

[[vk::binding(0)]] StructuredBuffer<uint> o1;
[[vk::binding(1)]] StructuredBuffer<float> lse1;
[[vk::binding(2)]] StructuredBuffer<uint> o2;
[[vk::binding(3)]] StructuredBuffer<float> lse2;
[[vk::binding(4)]] RWStructuredBuffer<uint> o;
[[vk::binding(5)]] RWStructuredBuffer<float> lse;

struct Params {
    int head_dim;
    int heads;
    uint o1_from;
    uint lse1_from;
    uint o2_from;
    uint lse2_from;
    uint o_from;
    uint lse_from;
};
PIE_PARAMS_FIRED(6, Params, params);

// The grid is (head words, heads, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint d = 2u * gid.x;
    if (d >= uint(params.head_dim)) {
        return;
    }
    uint col = gid.z * uint(params.heads) + gid.y;
    uint at = col * uint(params.head_dim) + d;
    uint a = o1[(PIE_FIRE(o1_from) + at) >> 1];
    uint b = o2[(PIE_FIRE(o2_from) + at) >> 1];
    uint i = (PIE_FIRE(o_from) + at) >> 1;
    uint to = PIE_FIRE(lse_from) + col;
    float l1 = lse1[PIE_FIRE(lse1_from) + col];
    float l2 = lse2[PIE_FIRE(lse2_from) + col];
    if (!finite(l2) || !finite(l1)) {
        bool first = !finite(l2);
        o[i] = first ? a : b;
        if (d == 0u) {
            lse[to] = first ? l1 : l2;
        }
        return;
    }
    float top = max(l1, l2);
    float w1 = exp2(l1 - top);
    float w2 = exp2(l2 - top);
    float2 v = (word_pair(a) * w1 + word_pair(b) * w2) / (w1 + w2);
    o[i] = pack_bf16(v.x, v.y);
    if (d == 0u) {
        lse[to] = top + log2(w1 + w2);
    }
}

#elif defined(PIE_SINK)

[[vk::binding(0)]] RWStructuredBuffer<uint> o;
[[vk::binding(1)]] StructuredBuffer<float> lse;
[[vk::binding(2)]] StructuredBuffer<uint> sinks;

struct Params {
    int head_dim;
    int heads;
};
PIE_PARAMS_FIRED(3, Params, params);

// The grid is (head words, heads, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint d = 2u * gid.x;
    if (d >= uint(params.head_dim)) {
        return;
    }
    uint h = gid.y;
    uint th = gid.z * uint(params.heads) + h;
    float r = 1.0;
    float l = lse[th];
    if (finite(l)) {
        r = 1.0 / (1.0 + exp(-(l * 0.69314718055994530942 - bf16_at(sinks, h))));
    }
    uint w = (th * uint(params.head_dim) + d) >> 1;
    float2 v = word_pair(o[w]) * r;
    o[w] = pack_bf16(v.x, v.y);
}

#elif defined(PIE_SOFTCAP)

[[vk::binding(0)]] RWStructuredBuffer<uint> logits;

struct Params {
    float cap;
    int n;
    uint row_groups;
    // The element of `logits`, bound whole, the launch's rows start at.
    uint from;
};
PIE_PARAMS_FIRED(1, Params, params);

float softcap(float v) {
    float t = 1.0 - 2.0 / (exp(2.0 * abs(v / params.cap)) + 1.0);
    return params.cap * (v < 0.0 ? -t : t);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint n = uint(max(PIE_FIRE(n), 0));
    uint w = (group.y * PIE_FIRE(row_groups) + group.x) * uint(PIE_GROUP_X) + local.x;
    Duo d = duo_of(w, PIE_FIRE(from), n);
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = duo_in(logits, PIE_FIRE(from), d);
    duo_put(logits, PIE_FIRE(from), d, float2(softcap(v.x), softcap(v.y)));
}

#else
#error "attn/merge.slang: no kernel selected"
#endif

// pie:instantiate attn_merge_lse_bf16 PIE_MERGE=1 PIE_GROUP_X=256
// pie:instantiate attn_merge_sink_bf16 PIE_SINK=1 PIE_GROUP_X=64
// pie:instantiate attn_merge_softcap_bf16 PIE_SOFTCAP=1 PIE_GROUP_X=256
