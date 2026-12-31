#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/params.slang"

// Attention over the channels of each group of `dim` within each clip, in two
// passes over a `[clips, channels, dim]` f32 table of weights:
// `PIE_SCORES`: a workgroup a (clip, channel i), a thread a channel j of its
// group, landing the softmax over j of sum_r q[r, i] k[r, j] / sqrt(n) over
// the clip's `n` rows;
// `PIE_MIX`: a thread a pair of output channels (one bf16 word) of a row,
// sum_j weight[i, j] v[r, j]. A row no clip holds is another lane's:
// unwritten.

struct Params {
    int clips;
    int rows;
    int channels;
    int dim;
    // The rectangles' row 0 in `grid`'s fire-wide rows.
    int base;
#if defined(PIE_MIX)
    uint row_span;
#endif
    // The first element of the window's in each plane, bound whole.
    uint grid0;
#if defined(PIE_MIX)
    uint v0;
    uint o0;
#else
    uint q0;
    uint k0;
#endif
};

#if defined(PIE_SCORES)

[[vk::binding(0)]] StructuredBuffer<uint> q;
[[vk::binding(1)]] StructuredBuffer<uint> k;
[[vk::binding(2)]] StructuredBuffer<int> grid;
[[vk::binding(3)]] RWStructuredBuffer<float> weights;
PIE_PARAMS_FIRED(4, Params, params);

groupshared float channel_score[PIE_DIM_MAX];

[shader("compute")]
[numthreads(PIE_DIM_MAX, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    int i = int(group.x);
    int j = int(local.x);
    int dim = params.dim;
    Clip g = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + int(group.y));
    int n = clip_voxels(g);
    int first = g.off - PIE_FIRE(base);
    bool held = n > 0 && first >= 0 && first + n <= PIE_FIRE(rows);

    float score = 0.0;
    if (held && j < dim) {
        int other = i / dim * dim + j;
        for (int r = first; r < first + n; r++) {
            uint row = uint(r) * uint(params.channels);
            score += bf16_at(q, PIE_FIRE(q0) + row + uint(i)) * bf16_at(k, PIE_FIRE(k0) + row + uint(other));
        }
        score /= sqrt(float(n));
    }
    channel_score[j] = score;
    GroupMemoryBarrierWithGroupSync();
    if (!held || j >= dim) {
        return;
    }
    float most = channel_score[0];
    for (int s = 1; s < dim; s++) {
        most = max(most, channel_score[s]);
    }
    float sum = 0.0;
    for (int s = 0; s < dim; s++) {
        sum += exp(channel_score[s] - most);
    }
    uint cell = (group.y * uint(params.channels) + group.x) * uint(dim) + local.x;
    weights[cell] = exp(score - most) / sum;
}

#elif defined(PIE_MIX)

[[vk::binding(0)]] StructuredBuffer<float> weights;
[[vk::binding(1)]] StructuredBuffer<uint> v;
[[vk::binding(2)]] StructuredBuffer<int> grid;
[[vk::binding(3)]] RWStructuredBuffer<uint> o;
PIE_PARAMS_FIRED(4, Params, params);

float mixed(int clip, uint row, uint i) {
    uint dim = uint(params.dim);
    uint w = (uint(clip) * uint(params.channels) + i) * dim;
    uint from = PIE_FIRE(v0) + row + i / dim * dim;
    float sum = 0.0;
    for (uint j = 0u; j < dim; j++) {
        sum += weights[w + j] * bf16_at(v, from + j);
    }
    return sum;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    int r = int(clip_row(group, PIE_FIRE(row_span)));
    uint i = 2u * (group.x * uint(PIE_GROUP_X) + local.x);
    if (r >= PIE_FIRE(rows) || i >= uint(params.channels)) {
        return;
    }
    Clip g;
    int clip = clip_from(grid, int(PIE_FIRE(grid0) / 4u), PIE_FIRE(clips), r + PIE_FIRE(base), g);
    if (clip < 0) {
        return;
    }
    uint row = uint(r) * uint(params.channels);
    o[(PIE_FIRE(o0) + row + i) >> 1] = pack_bf16(mixed(clip, row, i), mixed(clip, row, i + 1u));
}

#else
#error "attn/channel.slang: no kernel selected"
#endif

// pie:instantiate attn_channel_scores_bf16_d_64 PIE_SCORES=1 PIE_DIM_MAX=64
// pie:instantiate attn_channel_scores_bf16_d_256 PIE_SCORES=1 PIE_DIM_MAX=256
// pie:instantiate attn_channel_mix_bf16 PIE_MIX=1 PIE_GROUP_X=64
