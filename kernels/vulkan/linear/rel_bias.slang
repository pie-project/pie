#include "prim/bf16.slang"
#include "prim/params.slang"

// The relative-position bias (`linear.rel_bias`, Inkling's): `bias[row, h, d]
// = sum_j r[row, h, j] * proj[j, d]`, f32, over each head's `d_rel` relative
// features and a `[d_rel, extent]` bank. A lane a distance of a row, over all
// its heads: it holds the bank's column at its distance, so the bank is read
// once a row and not once a head.

#define REL_D_MAX 32

[[vk::binding(0)]] StructuredBuffer<uint> r;
[[vk::binding(1)]] StructuredBuffer<uint> proj;
[[vk::binding(2)]] RWStructuredBuffer<float> bias;

struct Params {
    uint heads;
    uint d_rel;
    uint extent;
    uint rows;
    // The first element of the window's in each plane, bound whole.
    uint r0;
    uint bias0;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint d = gid.x;
    uint row = gid.y;
    if (d >= params.extent || row >= PIE_FIRE(rows)) {
        return;
    }
    float column[REL_D_MAX];
    for (uint j = 0; j < params.d_rel; j++) {
        column[j] = bf16_at(proj, j * params.extent + d);
    }
    for (uint h = 0; h < params.heads; h++) {
        uint from = PIE_FIRE(r0) + (row * params.heads + h) * params.d_rel;
        float acc = 0.0;
        for (uint j = 0; j < params.d_rel; j++) {
            acc += bf16_at(r, from + j) * column[j];
        }
        bias[PIE_FIRE(bias0) + (row * params.heads + h) * params.extent + d] = acc;
    }
}

// pie:instantiate linear_rel_bias_bf16 PIE_GROUP_X=128
