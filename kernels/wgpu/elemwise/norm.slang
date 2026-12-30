#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/pair.slang"
#include "prim/params.slang"
#include "prim/reduce.slang"

// The norms, one workgroup a normed run: RMS (with a weight, a grouped
// weight, or none), gated RMS, layer norm, the residual blend's RMS-normed
// logits, and the per-column standardize. `PIE_<KERNEL>` picks the kernel.

// A learned plane (a weight, a bias, a scale) rides the row's element, or is
// f32 (`PIE_PLANES_F32`).
#ifdef PIE_PLANES_F32
#define PIE_PLANE float
float plane_one(StructuredBuffer<float> plane, uint c) {
    return plane[c];
}
float2 plane_at(StructuredBuffer<float> plane, uint c, bool both) {
    return float2(plane[c], both ? plane[c + 1u] : 0.0);
}
#else
#define PIE_PLANE PIE_ACT
#define plane_one act_at
#define plane_at pair_at
#endif

// The workgroups an RMS norm's x axis carries before its runs ride y.
#ifndef PIE_NORM_FOLD
#define PIE_NORM_FOLD 32768
#endif

#if defined(PIE_RMS)

// RMS norm over a row's `axis_size`-wide runs, one workgroup a run:
// `y = gain * x / rms(x) * (plus_one ? 1 + w : w)`, the weight read every
// `w_stride` (1: a bank as wide as the run; 0: one scalar). Grouped, each run
// reads its own slice of a bank as wide as the row; unscaled
// (`PIE_UNSCALED`), there is no weight at all. Rows land two values a word,
// so a run is an even number wide.

#ifndef N_READS
#define N_READS 4
#endif

[[vk::binding(0)]] StructuredBuffer<uint> x;
#ifdef PIE_UNSCALED
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    float eps;
    int axis_size;
    // The runs a row holds.
    uint groups;
    // The runs the fire's rows hold, the workgroups past them idle: the
    // fire's data, so a recording's commands carry no row count.
    uint runs;
    // The window's first row in the bound rows (the fire's whole, bound
    // once whatever window a fire cuts): the fire's data.
    uint first;
};
PIE_PARAMS_FIRED(2, Params, params);

float gain_at(uint i, uint plane) {
    return 1.0;
}
#else
[[vk::binding(1)]] StructuredBuffer<PIE_PLANE> w;
[[vk::binding(2)]] RWStructuredBuffer<uint> y;

struct Params {
    float eps;
    int axis_size;
    uint w_stride;
    uint plus_one;
    float gain;
    // The runs a row holds; grouped, each reads its own slice of the bank.
    uint groups;
    // The runs the fire's rows hold, the workgroups past them idle: the
    // fire's data, so a recording's commands carry no row count.
    uint runs;
    // The window's first row in the bound rows (the fire's whole, bound
    // once whatever window a fire cuts): the fire's data.
    uint first;
};
PIE_PARAMS_FIRED(3, Params, params);

float gain_at(uint i, uint plane) {
    float wv = plane_one(w, plane + params.w_stride * i);
    return params.gain * (params.plus_one != 0u ? 1.0 + wv : wv);
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    // A run past `PIE_NORM_FOLD` workgroups rides y (the host's `grid`).
    uint run = group.x + group.y * uint(PIE_NORM_FOLD);
    if (run >= PIE_FIRE(runs)) {
        return;
    }
    uint axis_size = uint(max(params.axis_size, 0));
    uint base = (PIE_FIRE(first) * max(params.groups, 1u) + run) * axis_size;
#ifdef PIE_GROUPED
    uint plane = (run % max(params.groups, 1u)) * axis_size * params.w_stride;
#else
    uint plane = 0u;
#endif
    uint span = uint(PIE_GROUP_X) * uint(N_READS);
    uint lid = local.x;

    float acc = 0.0;
    for (uint start = lid * uint(N_READS); start < axis_size; start += span) {
        for (uint i = 0u; i < uint(N_READS); i++) {
            if (start + i < axis_size) {
                float xi = bf16_at(x, base + start + i);
                acc += xi * xi;
            }
        }
    }
    float inv = pie_inv_rms(acc, lid, axis_size, params.eps);

    for (uint start = lid * uint(N_READS); start < axis_size; start += span) {
        for (uint i = 0u; i < uint(N_READS); i += 2u) {
            uint at = start + i;
            if (at < axis_size) {
                uint word = x[(base + at) >> 1];
                float lo = gain_at(at, plane) * (bf16_to_f32(word & 0xffffu) * inv);
                float hi = gain_at(at + 1u, plane) * (bf16_to_f32(word >> 16) * inv);
                y[(base + at) >> 1] = pack_bf16(lo, hi);
            }
        }
    }
}

#elif defined(PIE_GATED_RMS)

// A gated RMS norm over f32 rows (bf16 ones under `PIE_ROWS_BF16`), one
// workgroup a `vd`-wide head:
// `y = x / rms(x) * w * gate(z)`, the gate `z * sigmoid(z)` (SiLU) or, with
// `PIE_SIGMOID`, `sigmoid(z)`; with `PIE_UNSCALED` no weight `w`. The weight
// is f32, the gate and the landing bf16 two a word, so a head is an even
// number wide.

#if defined(PIE_ROWS_BF16)
[[vk::binding(0)]] StructuredBuffer<uint> x;
float row_at(uint i) {
    uint word = x[i >> 1];
    return bf16_to_f32((i & 1u) != 0u ? (word >> 16) : (word & 0xffffu));
}
#else
[[vk::binding(0)]] StructuredBuffer<float> x;
float row_at(uint i) {
    return x[i];
}
#endif
[[vk::binding(1)]] StructuredBuffer<uint> z;
#if defined(PIE_UNSCALED)
[[vk::binding(2)]] RWStructuredBuffer<uint> y;
#define PIE_PARAMS_AT 3
#define WEIGHT(i) 1.0
#else
[[vk::binding(2)]] StructuredBuffer<float> w;
[[vk::binding(3)]] RWStructuredBuffer<uint> y;
#define PIE_PARAMS_AT 4
#define WEIGHT(i) w[i]
#endif

struct Params {
    float eps;
    int vd;
    // The heads a row holds.
    uint groups;
    // The heads the fire's rows hold, the workgroups past them idle: the
    // fire's data, so a recording's commands carry no row count.
    uint runs;
    // The window's first row in the bound rows (the fire's whole, bound
    // once whatever window a fire cuts): the fire's data.
    uint first;
};
PIE_PARAMS_FIRED(PIE_PARAMS_AT, Params, params);

float gate(float zr) {
    float e = 1.0 / (1.0 + exp(-abs(zr)));
    float sig = zr < 0.0 ? 1.0 - e : e;
#ifdef PIE_SIGMOID
    return sig;
#else
    return zr * sig;
#endif
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    // A run past `PIE_NORM_FOLD` workgroups rides y (the host's `grid`).
    uint run = group.x + group.y * uint(PIE_NORM_FOLD);
    if (run >= PIE_FIRE(runs)) {
        return;
    }
    uint vd = uint(max(params.vd, 0));
    uint base = (PIE_FIRE(first) * max(params.groups, 1u) + run) * vd;
    uint lid = local.x;
    float acc = 0.0;
    for (uint i = lid; i < vd; i += uint(PIE_GROUP_X)) {
        float xi = row_at(base + i);
        acc += xi * xi;
    }
    float inv = pie_inv_rms(acc, lid, vd, params.eps);
    for (uint i = 2u * lid; i < vd; i += 2u * uint(PIE_GROUP_X)) {
        uint word = z[(base + i) >> 1];
        float lo = (row_at(base + i) * inv) * WEIGHT(i) * gate(bf16_to_f32(word & 0xffffu));
        float hi = (row_at(base + i + 1u) * inv) * WEIGHT(i + 1u) * gate(bf16_to_f32(word >> 16));
        y[(base + i) >> 1] = pack_bf16(lo, hi);
    }
}

#elif defined(PIE_LAYERNORM)

// Layer norm over whole rows, one workgroup a row and a pair of elements a
// lane: `y = (x - mean) / sqrt(var + eps) * w + b`, or with `PIE_UNSCALED`
// no weight and no bias.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
#ifdef PIE_UNSCALED
[[vk::binding(1)]] RWStructuredBuffer<PIE_ACT> y;
#define PIE_PARAMS_AT 2
#else
[[vk::binding(1)]] StructuredBuffer<PIE_PLANE> w;
[[vk::binding(2)]] StructuredBuffer<PIE_PLANE> b;
[[vk::binding(3)]] RWStructuredBuffer<PIE_ACT> y;
#define PIE_PARAMS_AT 4
#endif

struct Params {
    float eps;
    int axis_size;
    // The window's first row in the bound rows (the fire's whole, bound
    // once whatever window a fire cuts): the fire's data.
    uint first;
};
PIE_PARAMS_FIRED(PIE_PARAMS_AT, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint n = uint(max(params.axis_size, 0));
    uint base = (PIE_FIRE(first) + group.x) * n;
    uint lid = local.x;
    uint stride = 2u * uint(PIE_GROUP_X);

    float acc = 0.0;
    for (uint c = 2u * lid; c < n; c += stride) {
        float2 v = pair_at(x, base + c, c + 1u < n);
        acc += v.x + v.y;
    }
    float mean = pie_workgroup_sum(acc, lid) / float(n);

    float spread = 0.0;
    for (uint c = 2u * lid; c < n; c += stride) {
        bool both = c + 1u < n;
        float2 d = pair_at(x, base + c, both) - mean;
        spread += d.x * d.x + (both ? d.y * d.y : 0.0);
    }
    float inv = rsqrt(pie_workgroup_sum(spread, lid) / float(n) + params.eps);

    for (uint c = 2u * lid; c < n; c += stride) {
        bool both = c + 1u < n;
        float2 v = (pair_at(x, base + c, both) - mean) * inv;
#ifndef PIE_UNSCALED
        v = v * plane_at(w, c, both) + plane_at(b, c, both);
#endif
        pair_put(y, base + c, both, v);
    }
}

#elif defined(PIE_RES_BLEND)

// A residual blend, one workgroup a row and a pair of elements a lane: each
// candidate (the stacked blocks, then the prefix) is RMS-normed, weighted and
// dotted with a projection to a logit; the row is the softmax-weighted sum of
// the raw candidates. The blocks sit as stacked planes,
// `blocks[(j * rows + row) * hidden]`; rows are bf16 and an even width.

#define PIE_MAX_BLOCKS 32

[[vk::binding(0)]] StructuredBuffer<uint> prefix;
[[vk::binding(1)]] StructuredBuffer<uint> blocks;
[[vk::binding(2)]] StructuredBuffer<uint> norm_w;
[[vk::binding(3)]] StructuredBuffer<uint> proj_w;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;

struct Params {
    int blocks_n;
    int hidden;
    int rows;
    float eps;
    uint prefix_from;
    uint blocks_from;
    uint y_from;
};
PIE_PARAMS_FIRED(5, Params, params);

groupshared float pie_prob[PIE_MAX_BLOCKS + 1];

// Candidate `j`'s pair at column `c` of `row`.
float2 candidate(uint j, uint n_blocks, uint row, uint c) {
    uint hidden = uint(max(params.hidden, 0));
    if (j < n_blocks) {
        return pair_at(blocks, PIE_FIRE(blocks_from) + (j * uint(max(PIE_FIRE(rows), 0)) + row) * hidden + c, true);
    }
    return pair_at(prefix, PIE_FIRE(prefix_from) + row * hidden + c, true);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint row = group.x;
    uint hidden = uint(max(params.hidden, 0));
    uint n_blocks = uint(max(params.blocks_n, 0));
    uint cands = n_blocks + 1u;
    uint lid = local.x;
    uint stride = 2u * uint(PIE_GROUP_X);

    for (uint j = 0u; j < cands; j++) {
        float ss = 0.0;
        for (uint c = 2u * lid; c < hidden; c += stride) {
            float2 v = candidate(j, n_blocks, row, c);
            ss += dot(v, v);
        }
        float inv = pie_inv_rms(ss, lid, hidden, params.eps);

        float logit = 0.0;
        for (uint c = 2u * lid; c < hidden; c += stride) {
            float2 v = candidate(j, n_blocks, row, c) * inv;
            logit += dot(v * pair_at(norm_w, c, true), pair_at(proj_w, c, true));
        }
        logit = pie_workgroup_sum(logit, lid);
        if (lid == 0u) {
            pie_prob[j] = logit;
        }
    }

    if (lid == 0u) {
        float m = pie_prob[0];
        for (uint j = 1u; j < cands; j++) {
            m = max(m, pie_prob[j]);
        }
        float sum = 0.0;
        for (uint j = 0u; j < cands; j++) {
            pie_prob[j] = exp(pie_prob[j] - m);
            sum += pie_prob[j];
        }
        for (uint j = 0u; j < cands; j++) {
            pie_prob[j] /= sum;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint c = 2u * lid; c < hidden; c += stride) {
        float2 acc = float2(0.0, 0.0);
        for (uint j = 0u; j < cands; j++) {
            acc += pie_prob[j] * candidate(j, n_blocks, row, c);
        }
        pair_put(y, PIE_FIRE(y_from) + row * hidden + c, true, acc);
    }
}

#elif defined(PIE_STANDARDIZE)

// `out[r, c] = (out[r, c] - bias[c]) * scale[c]` in place, a pair of columns
// a lane and a row a grid row.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> out_;
[[vk::binding(1)]] StructuredBuffer<PIE_PLANE> bias;
[[vk::binding(2)]] StructuredBuffer<PIE_PLANE> scale;

struct Params {
    int width;
    int rows;
    // The element of `out_`, bound whole, the rows start at.
    uint from;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint width = uint(max(params.width, 0));
    uint c = 2u * gid.x;
    if (c >= width || gid.y >= uint(max(PIE_FIRE(rows), 0))) {
        return;
    }
    bool both = c + 1u < width;
    uint i = PIE_FIRE(from) + gid.y * width + c;
    float2 v = (pair_at(out_, i, both) - plane_at(bias, c, both)) * plane_at(scale, c, both);
    pair_put(out_, i, both, v);
}

#elif defined(PIE_STANDARDIZE_HALVES)

// The same over bf16 rows of odd width, which start or end mid-word: the rows
// read flat, a word of them a lane, each value by its own column. `out_` is
// bound whole, the rows from its element `from`, and a half that is none of
// these rows' is kept (as `elemwise/pointwise.slang`'s bias by halves).

[[vk::binding(0)]] RWStructuredBuffer<uint> out_;
[[vk::binding(1)]] StructuredBuffer<PIE_PLANE> bias;
[[vk::binding(2)]] StructuredBuffer<PIE_PLANE> scale;

struct Params {
    uint rows;
    uint width;
    uint from;
};
PIE_PARAMS_FIRED(3, Params, params);

// The rows' value `at`, held in `half_`, standardized.
uint standardized(uint half_, uint at) {
    uint c = at % params.width;
    return f32_to_bf16((bf16_to_f32(half_) - plane_one(bias, c)) * plane_one(scale, c));
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint w = PIE_FLAT_LANE(gid);
    uint lead = PIE_FIRE(from) & 1u;
    uint end = lead + PIE_FIRE(rows) * params.width;
    uint h = 2u * w;
    if (h >= end) {
        return;
    }
    w += PIE_FIRE(from) >> 1;
    uint was = out_[w];
    uint lo = h >= lead ? standardized(was & 0xffffu, h - lead) : (was & 0xffffu);
    uint hi = h + 1u < end ? standardized(was >> 16u, h + 1u - lead) : (was >> 16u);
    out_[w] = lo | (hi << 16u);
}

#else
#error "elemwise/norm.slang: no kernel selected"
#endif

// pie:instantiate elemwise_norm_rms_bf16 PIE_RMS=1 PIE_GROUP_X=256 N_READS=4
// pie:instantiate elemwise_norm_rms_grouped_bf16 PIE_RMS=1 PIE_GROUP_X=256 N_READS=4 PIE_GROUPED=1
// pie:instantiate elemwise_norm_rms_f32_planes_bf16 PIE_RMS=1 PIE_GROUP_X=256 N_READS=4 PIE_PLANES_F32=1
// pie:instantiate elemwise_norm_rms_grouped_f32_planes_bf16 PIE_RMS=1 PIE_GROUP_X=256 N_READS=4 PIE_GROUPED=1 PIE_PLANES_F32=1
// pie:instantiate elemwise_norm_rms_unscaled_bf16 PIE_RMS=1 PIE_GROUP_X=256 N_READS=4 PIE_UNSCALED=1
// pie:instantiate elemwise_norm_gated_rms_bf16 PIE_GATED_RMS=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_gated_rms_sigmoid_bf16 PIE_GATED_RMS=1 PIE_GROUP_X=256 PIE_SIGMOID=1
// pie:instantiate elemwise_norm_gated_rms_unscaled_bf16 PIE_GATED_RMS=1 PIE_GROUP_X=256 PIE_UNSCALED=1
// pie:instantiate elemwise_norm_gated_rms_unscaled_sigmoid_bf16 PIE_GATED_RMS=1 PIE_GROUP_X=256 PIE_UNSCALED=1 PIE_SIGMOID=1
// pie:instantiate elemwise_norm_gated_rms_rows_bf16 PIE_GATED_RMS=1 PIE_ROWS_BF16=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_gated_rms_sigmoid_rows_bf16 PIE_GATED_RMS=1 PIE_ROWS_BF16=1 PIE_GROUP_X=256 PIE_SIGMOID=1
// pie:instantiate elemwise_norm_gated_rms_unscaled_rows_bf16 PIE_GATED_RMS=1 PIE_ROWS_BF16=1 PIE_GROUP_X=256 PIE_UNSCALED=1
// pie:instantiate elemwise_norm_gated_rms_unscaled_sigmoid_rows_bf16 PIE_GATED_RMS=1 PIE_ROWS_BF16=1 PIE_GROUP_X=256 PIE_UNSCALED=1 PIE_SIGMOID=1
// pie:instantiate elemwise_norm_layernorm_bf16 PIE_LAYERNORM=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_layernorm_f32_planes_bf16 PIE_LAYERNORM=1 PIE_GROUP_X=256 PIE_PLANES_F32=1
// pie:instantiate elemwise_norm_layernorm_unscaled_bf16 PIE_LAYERNORM=1 PIE_GROUP_X=256 PIE_UNSCALED=1
// pie:instantiate elemwise_norm_layernorm_unscaled_f32 PIE_LAYERNORM=1 PIE_GROUP_X=256 PIE_UNSCALED=1 PIE_ACT_F32=1
// pie:instantiate elemwise_norm_res_blend_bf16 PIE_RES_BLEND=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_standardize_bf16 PIE_STANDARDIZE=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_standardize_f32_planes_bf16 PIE_STANDARDIZE=1 PIE_GROUP_X=256 PIE_PLANES_F32=1
// pie:instantiate elemwise_norm_standardize_halves_bf16 PIE_STANDARDIZE_HALVES=1 PIE_GROUP_X=256
// pie:instantiate elemwise_norm_standardize_halves_f32_planes_bf16 PIE_STANDARDIZE_HALVES=1 PIE_GROUP_X=256 PIE_PLANES_F32=1
