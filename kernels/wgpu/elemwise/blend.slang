#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/reduce.slang"

// A residual blend over candidates that lie anywhere, one workgroup a row
// and a pair of elements a lane: each candidate is RMS-normed, weighted and
// dotted with a projection to a logit; the row is the softmax-weighted sum
// of the raw candidates (`elemwise/norm.slang`'s, whose blocks are stacked).
// A dispatch takes up to four of them into a running sum of the row, scaled
// by the largest logit so far, which `acc` holds between dispatches: a row
// of it is `hidden` values, then that logit, then the weights' sum. The
// first dispatch starts the sum and the last lands the row. Rows are bf16
// and an even width; a plane is bound whole, the launch's rows from its
// element `<plane>_from`.

[[vk::binding(0)]] StructuredBuffer<uint> cand0;
[[vk::binding(1)]] StructuredBuffer<uint> cand1;
[[vk::binding(2)]] StructuredBuffer<uint> cand2;
[[vk::binding(3)]] StructuredBuffer<uint> cand3;
[[vk::binding(4)]] StructuredBuffer<uint> norm_w;
[[vk::binding(5)]] StructuredBuffer<uint> proj_w;
[[vk::binding(6)]] RWStructuredBuffer<float> acc;
[[vk::binding(7)]] RWStructuredBuffer<uint> y;

struct Params {
    int cands;
    int hidden;
    float eps;
    int first;
    int last;
    uint cand0_from;
    uint cand1_from;
    uint cand2_from;
    uint cand3_from;
    uint y_from;
};
PIE_PARAMS_FIRED(8, Params, params);

groupshared float blend_logit[4];

float2 pair(uint word) {
    return float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
}

// Candidate `j`'s pair at element `i` of the plane.
float2 candidate(uint j, uint i) {
    if (j == 0u) {
        return pair(cand0[(PIE_FIRE(cand0_from) + i) >> 1]);
    } else if (j == 1u) {
        return pair(cand1[(PIE_FIRE(cand1_from) + i) >> 1]);
    } else if (j == 2u) {
        return pair(cand2[(PIE_FIRE(cand2_from) + i) >> 1]);
    }
    return pair(cand3[(PIE_FIRE(cand3_from) + i) >> 1]);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint hidden = uint(params.hidden);
    uint cands = uint(params.cands);
    uint lid = local.x;
    uint stride = 2u * uint(PIE_GROUP_X);
    uint row = group.x * hidden;
    uint run = group.x * (hidden + 2u);
    bool fresh = params.first != 0;
    float top = fresh ? 0.0 : acc[run + hidden];
    float total = fresh ? 0.0 : acc[run + hidden + 1u];

    for (uint j = 0u; j < cands; j++) {
        float ss = 0.0;
        for (uint c = 2u * lid; c < hidden; c += stride) {
            float2 v = candidate(j, row + c);
            ss += dot(v, v);
        }
        float inv = pie_inv_rms(ss, lid, hidden, params.eps);
        float logit = 0.0;
        for (uint c = 2u * lid; c < hidden; c += stride) {
            logit += dot(candidate(j, row + c) * inv * pair(norm_w[c >> 1]), pair(proj_w[c >> 1]));
        }
        logit = pie_workgroup_sum(logit, lid);
        if (lid == 0u) {
            blend_logit[j] = logit;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float most = fresh ? blend_logit[0] : top;
    for (uint j = 0u; j < cands; j++) {
        most = max(most, blend_logit[j]);
    }
    float kept = fresh ? 0.0 : exp(top - most);
    float weight[4];
    float sum = total * kept;
    for (uint j = 0u; j < cands; j++) {
        weight[j] = exp(blend_logit[j] - most);
        sum += weight[j];
    }
    for (uint c = 2u * lid; c < hidden; c += stride) {
        float2 v = fresh ? float2(0.0) : kept * float2(acc[run + c], acc[run + c + 1u]);
        for (uint j = 0u; j < cands; j++) {
            v += weight[j] * candidate(j, row + c);
        }
        if (params.last != 0) {
            y[(PIE_FIRE(y_from) + row + c) >> 1] = pack_bf16(v.x / sum, v.y / sum);
        } else {
            acc[run + c] = v.x;
            acc[run + c + 1u] = v.y;
        }
    }
    if (lid == 0u && params.last == 0) {
        acc[run + hidden] = most;
        acc[run + hidden + 1u] = sum;
    }
}

// pie:instantiate elemwise_blend_run_bf16 PIE_GROUP_X=256
