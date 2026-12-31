#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/reduce.slang"

// Hyper-connections: a row carried as `m` bf16 streams of `h` each, side by
// side. Expand copies a row into every stream; the per-row RMS norm widens a
// stream row to f32; gates turn a row's mix logits into pre, post and
// Sinkhorn-balanced combination weights and land the layer input; fold mixes
// the layer output back into the streams; collapse sums the streams under
// sigmoid gates; mix, inject and the PLE gate are the trunk's per-stream
// gates. Streams land two values a word, so `h` is even; `m` is at most
// `HC_MAX_MULT`. A plane is bound whole, the launch's rows from its element
// `<plane>_from`. `PIE_<KERNEL>` picks the kernel.

#define HC_MAX_MULT 8u

float sigmoid(float v) {
    return 1.0 / (1.0 + exp(-v));
}

float2 word_at(StructuredBuffer<uint> buf, uint i) {
    uint w = buf[i >> 1];
    return float2(bf16_to_f32(w & 0xffffu), bf16_to_f32(w >> 16));
}

#if defined(PIE_EXPAND)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    int n_rows;
    int m;
    int h;
    uint x_from;
    uint y_from;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint words = uint(max(params.h, 0)) / 2u;
    uint w = gid.x;
    uint n = gid.y;
    if (w >= words || n >= uint(max(PIE_FIRE(n_rows), 0))) {
        return;
    }
    uint m = uint(max(params.m, 0));
    uint v = x[(PIE_FIRE(x_from) >> 1) + n * words + w];
    for (uint s = 0u; s < m; s++) {
        y[(PIE_FIRE(y_from) >> 1) + (n * m + s) * words + w] = v;
    }
}

#elif defined(PIE_RMSNORM)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<float> y;

struct Params {
    int dim;
    float eps;
    uint x_from;
    uint y_from;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint dim = uint(max(params.dim, 0));
    uint base = PIE_FIRE(x_from) + group.x * dim;
    uint to = PIE_FIRE(y_from) + group.x * dim;
    uint lid = local.x;
    float acc = 0.0;
    for (uint d = lid; d < dim; d += uint(PIE_GROUP_X)) {
        float v = bf16_at(x, base + d);
        acc += v * v;
    }
    float inv = pie_inv_rms(acc, lid, dim, params.eps);
    for (uint d = lid; d < dim; d += uint(PIE_GROUP_X)) {
        y[to + d] = bf16_at(x, base + d) * inv;
    }
}

#elif defined(PIE_GATES)

[[vk::binding(0)]] StructuredBuffer<float> mixes;
[[vk::binding(1)]] StructuredBuffer<float> scale;
[[vk::binding(2)]] StructuredBuffer<float> base;
[[vk::binding(3)]] StructuredBuffer<uint> residual;
[[vk::binding(4)]] RWStructuredBuffer<float> post_mix;
[[vk::binding(5)]] RWStructuredBuffer<float> comb_mix;
[[vk::binding(6)]] RWStructuredBuffer<uint> layer_input;

struct Params {
    int m;
    int h;
    float hc_eps;
    float alpha;
    int sinkhorn;
    // 1: a row's mixes end in the combine's `m * m` logits. 0: they are the
    // pre and post logits alone, and the combine is the identity.
    int combined;
    uint mixes_from;
    uint residual_from;
    uint post_from;
    uint comb_from;
    uint layer_from;
};
PIE_PARAMS_FIRED(7, Params, params);

groupshared float pre[HC_MAX_MULT];
groupshared float comb[HC_MAX_MULT * HC_MAX_MULT];

// Each of the first `m` lanes divides its row (`by_row`) or column of `comb`
// by that row's or column's sum plus `eps`.
void normalize(uint tid, uint m, bool by_row) {
    if (tid < m) {
        float sum = params.hc_eps;
        for (uint k = 0u; k < m; k++) {
            sum += by_row ? comb[tid * m + k] : comb[k * m + tid];
        }
        for (uint k = 0u; k < m; k++) {
            uint at = by_row ? tid * m + k : k * m + tid;
            comb[at] = comb[at] / sum;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint n = group.x;
    uint tid = local.x;
    uint m = uint(max(params.m, 0));
    uint h = uint(max(params.h, 0));
    bool combined = params.combined != 0;
    uint row = PIE_FIRE(mixes_from) + n * (2u * m + (combined ? m * m : 0u));

    if (tid < m) {
        pre[tid] = sigmoid(mixes[row + tid] * scale[0] + base[tid]) + params.hc_eps;
        float post = sigmoid(mixes[row + m + tid] * scale[1] + base[m + tid]) * params.alpha;
        post_mix[PIE_FIRE(post_from) + n * m + tid] = combined ? post : post + params.hc_eps;
    }
    if (combined && tid < m * m) {
        comb[tid] = mixes[row + 2u * m + tid] * scale[2] + base[2u * m + tid];
    }
    GroupMemoryBarrierWithGroupSync();

    // A softmax along each row, then Sinkhorn: columns, then rows and
    // columns `sinkhorn - 1` more times.
    if (combined && tid < m) {
        float top = -1e30;
        for (uint j = 0u; j < m; j++) {
            top = max(top, comb[tid * m + j]);
        }
        float sum = 0.0;
        for (uint j = 0u; j < m; j++) {
            float e = exp(comb[tid * m + j] - top);
            comb[tid * m + j] = e;
            sum += e;
        }
        for (uint j = 0u; j < m; j++) {
            comb[tid * m + j] = comb[tid * m + j] / sum + params.hc_eps;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    normalize(tid, m, false);
    for (int iter = 0; iter < params.sinkhorn - 1; iter++) {
        normalize(tid, m, true);
        normalize(tid, m, false);
    }

    if (tid < m * m) {
        comb_mix[PIE_FIRE(comb_from) + n * m * m + tid] = combined ? comb[tid] : (tid / m == tid % m ? 1.0 : 0.0);
    }

    uint res = PIE_FIRE(residual_from) + n * m * h;
    for (uint k = 2u * tid; k < h; k += 2u * uint(PIE_GROUP_X)) {
        float2 acc = float2(0.0, 0.0);
        for (uint i = 0u; i < m; i++) {
            acc += pre[i] * word_at(residual, res + i * h + k);
        }
        layer_input[(PIE_FIRE(layer_from) + n * h + k) >> 1] = pack_bf16(acc.x, acc.y);
    }
}

#elif defined(PIE_FOLD)

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<uint> residual;
[[vk::binding(2)]] StructuredBuffer<float> post_mix;
[[vk::binding(3)]] StructuredBuffer<float> comb_mix;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;

struct Params {
    int n_rows;
    int m;
    int h;
    uint x_from;
    uint residual_from;
    uint post_from;
    uint comb_from;
    uint y_from;
};
PIE_PARAMS_FIRED(5, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint m = uint(max(params.m, 0));
    uint h = uint(max(params.h, 0));
    uint k = 2u * gid.x;
    uint n = gid.y;
    if (m > HC_MAX_MULT || k >= h || n >= uint(max(PIE_FIRE(n_rows), 0))) {
        return;
    }
    float2 xv = word_at(x, PIE_FIRE(x_from) + n * h + k);
    uint res = n * m * h + k;
    float2 r[HC_MAX_MULT];
    for (uint i = 0u; i < m; i++) {
        r[i] = word_at(residual, PIE_FIRE(residual_from) + res + i * h);
    }
    for (uint j = 0u; j < m; j++) {
        float2 acc = post_mix[PIE_FIRE(post_from) + n * m + j] * xv;
        for (uint i = 0u; i < m; i++) {
            acc += comb_mix[PIE_FIRE(comb_from) + n * m * m + i * m + j] * r[i];
        }
        y[(PIE_FIRE(y_from) + res + j * h) >> 1] = pack_bf16(acc.x, acc.y);
    }
}

#elif defined(PIE_COLLAPSE)

[[vk::binding(0)]] StructuredBuffer<float> mixes;
[[vk::binding(1)]] StructuredBuffer<float> scale;
[[vk::binding(2)]] StructuredBuffer<float> base;
[[vk::binding(3)]] StructuredBuffer<uint> residual;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;

struct Params {
    int m;
    int h;
    float hc_eps;
    uint mixes_from;
    uint residual_from;
    uint y_from;
};
PIE_PARAMS_FIRED(5, Params, params);

groupshared float gates[HC_MAX_MULT];

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint n = group.x;
    uint tid = local.x;
    uint m = uint(max(params.m, 0));
    uint h = uint(max(params.h, 0));
    if (tid < m) {
        gates[tid] = sigmoid(mixes[PIE_FIRE(mixes_from) + n * m + tid] * scale[0] + base[tid]) + params.hc_eps;
    }
    GroupMemoryBarrierWithGroupSync();
    uint res = PIE_FIRE(residual_from) + n * m * h;
    for (uint k = 2u * tid; k < h; k += 2u * uint(PIE_GROUP_X)) {
        float2 acc = float2(0.0, 0.0);
        for (uint i = 0u; i < m; i++) {
            acc += gates[i] * word_at(residual, res + i * h + k);
        }
        y[(PIE_FIRE(y_from) + n * h + k) >> 1] = pack_bf16(acc.x, acc.y);
    }
}

#elif defined(PIE_MIX)

[[vk::binding(0)]] StructuredBuffer<uint> gates;
[[vk::binding(1)]] StructuredBuffer<uint> normed;
[[vk::binding(2)]] RWStructuredBuffer<uint> y;

struct Params {
    int n_rows;
    int m;
    int h;
    uint gates_from;
    uint normed_from;
    uint y_from;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint m = uint(max(params.m, 0));
    uint h = uint(max(params.h, 0));
    uint k = 2u * gid.x;
    uint n = gid.y;
    if (k >= h || n >= uint(max(PIE_FIRE(n_rows), 0))) {
        return;
    }
    uint at = n * m * h + k;
    float2 acc = float2(0.0, 0.0);
    for (uint s = 0u; s < m; s++) {
        float2 g = word_at(gates, PIE_FIRE(gates_from) + at + s * h);
        acc += word_at(normed, PIE_FIRE(normed_from) + at + s * h) * float2(sigmoid(g.x), sigmoid(g.y));
    }
    acc /= float(max(m, 1u));
    y[(PIE_FIRE(y_from) + n * h + k) >> 1] = pack_bf16(acc.x, acc.y);
}

#elif defined(PIE_INJECT)

[[vk::binding(0)]] StructuredBuffer<uint> o;
[[vk::binding(1)]] StructuredBuffer<uint> gates;
[[vk::binding(2)]] RWStructuredBuffer<uint> hyper;

struct Params {
    int n_rows;
    int m;
    int h;
    uint o_from;
    uint gates_from;
    uint hyper_from;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint m = uint(max(params.m, 0));
    uint h = uint(max(params.h, 0));
    uint k = 2u * gid.x;
    uint n = gid.y;
    if (m > HC_MAX_MULT || k >= h || n >= uint(max(PIE_FIRE(n_rows), 0))) {
        return;
    }
    float2 ov = word_at(o, PIE_FIRE(o_from) + n * h + k);
    for (uint s = 0u; s < m; s++) {
        float g = 2.0 * sigmoid(bf16_at(gates, PIE_FIRE(gates_from) + n * m + s) / float(m));
        uint at = (PIE_FIRE(hyper_from) + (n * m + s) * h + k) >> 1;
        uint word = hyper[at];
        hyper[at] = pack_bf16(bf16_to_f32(word & 0xffffu) + g * ov.x, bf16_to_f32(word >> 16) + g * ov.y);
    }
}

#elif defined(PIE_PLE_GATE)

[[vk::binding(0)]] StructuredBuffer<uint> key;
[[vk::binding(1)]] StructuredBuffer<uint> query;
[[vk::binding(2)]] StructuredBuffer<uint> value;
[[vk::binding(3)]] RWStructuredBuffer<uint> y;

struct Params {
    int m;
    int h;
    uint key_from;
    uint query_from;
    uint value_from;
    uint y_from;
};
PIE_PARAMS_FIRED(4, Params, params);

// One workgroup a (row, stream), a row a grid row (`y`): the stream scales the row's value by
// `sigmoid(sign(d) * sqrt(|d|))`, `d` its key-query dot over `sqrt(h)`.
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint m = uint(max(params.m, 1));
    uint h = uint(max(params.h, 0));
    uint n = group.y;
    uint stream = (n * m + group.x) * h;
    uint lid = local.x;
    float acc = 0.0;
    for (uint i = lid; i < h; i += uint(PIE_GROUP_X)) {
        acc += bf16_at(key, PIE_FIRE(key_from) + stream + i) * bf16_at(query, PIE_FIRE(query_from) + stream + i);
    }
    float d = pie_workgroup_sum(acc, lid) * rsqrt(float(max(h, 1u)));
    float magnitude = sqrt(max(abs(d), 1e-6));
    float gate = sigmoid(d > 0.0 ? magnitude : (d < 0.0 ? -magnitude : 0.0));
    for (uint i = 2u * lid; i < h; i += 2u * uint(PIE_GROUP_X)) {
        float2 v = gate * word_at(value, PIE_FIRE(value_from) + n * h + i);
        y[(PIE_FIRE(y_from) + stream + i) >> 1] = pack_bf16(v.x, v.y);
    }
}

#else
#error "elemwise/hc.slang: no kernel selected"
#endif

// pie:instantiate elemwise_hc_expand_bf16 PIE_EXPAND=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_rmsnorm_f32_bf16 PIE_RMSNORM=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_gates_bf16 PIE_GATES=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_fold_bf16 PIE_FOLD=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_collapse_bf16 PIE_COLLAPSE=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_mix_bf16 PIE_MIX=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_inject_bf16 PIE_INJECT=1 PIE_GROUP_X=256
// pie:instantiate elemwise_hc_ple_gate_bf16 PIE_PLE_GATE=1 PIE_GROUP_X=256
