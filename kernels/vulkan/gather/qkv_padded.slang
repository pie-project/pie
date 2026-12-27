#include "prim/params.slang"

// A packed bf16 row of query, key and value heads cut into three rows of
// `head_dim`-wide heads (`gather.split_qkv_padded`), each head zero past its
// own width: the queries and keys `qk` wide, the values `vw`. Every width is
// even, so a lane moves a word (two columns) of each output.

[[vk::binding(0)]] StructuredBuffer<uint> packed;
[[vk::binding(1)]] RWStructuredBuffer<uint> q;
[[vk::binding(2)]] RWStructuredBuffer<uint> k;
[[vk::binding(3)]] RWStructuredBuffer<uint> v;

struct Params {
    uint q_heads;
    uint kv_heads;
    uint qk;
    uint vw;
    uint head_dim;
    uint rows;
};
PIE_PARAMS_FIRED(4, Params, params);

// Word `c` of heads `width` wide, packed from word `from`: padded to
// `head_dim`.
uint cell(uint from, uint c, uint width) {
    uint span = params.head_dim / 2u;
    uint e = c % span;
    return e < width / 2u ? packed[from + c / span * (width / 2u) + e] : 0u;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint c = gid.x;
    uint row = gid.y;
    if (row >= PIE_FIRE(rows)) {
        return;
    }
    uint span = params.head_dim / 2u;
    uint qs = params.q_heads * params.qk / 2u;
    uint ks = params.kv_heads * params.qk / 2u;
    uint from = row * (qs + ks + params.kv_heads * params.vw / 2u);
    if (c < params.q_heads * span) {
        q[row * params.q_heads * span + c] = cell(from, c, params.qk);
    }
    if (c < params.kv_heads * span) {
        k[row * params.kv_heads * span + c] = cell(from + qs, c, params.qk);
        v[row * params.kv_heads * span + c] = cell(from + qs + ks, c, params.vw);
    }
}

// pie:instantiate gather_qkv_padded_bf16 PIE_GROUP_X=128
