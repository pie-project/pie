#include "prim/bf16.slang"
#include "prim/params.slang"

// Products over an attention's heads, bf16, each element accumulated in f32
// and rounded once:
//
// - `linear.batched_matmul`, one within each head:
//   `y[t, h, o] = sum_i act[t, h, i] * w[h, o, i]`, `i` below `inner`;
// - `PIE_MIX`, `linear.mix_heads`, across them:
//   `y[t, o, i] = sum_h act[t, h, i] * w[o, h]`, `i` below `inner`.
//
// `transposed` is 1 where `w` lies as written here, 0 where its last two
// axes are the other way round. The tensors are read flat, an invocation a
// word of `y` (two elements); the last word's half past `y` is kept.

[[vk::binding(0)]] StructuredBuffer<uint> act;
[[vk::binding(1)]] StructuredBuffer<uint> w;
[[vk::binding(2)]] RWStructuredBuffer<uint> y;

struct Params {
    uint rows;
    uint heads;
    uint inner;
    uint n;
    uint transposed;
};
PIE_PARAMS_FIRED(3, Params, params);

float element(uint at) {
    uint a, a_step, b, b_step, terms;
#if defined(PIE_MIX)
    uint width = params.n * params.inner;
    uint row = at / width;
    uint o = (at - row * width) / params.inner;
    uint i = at % params.inner;
    a = row * params.heads * params.inner + i;
    a_step = params.inner;
    terms = params.heads;
    b = params.transposed != 0u ? o * params.heads : o;
#else
    uint head = at / params.n;
    uint o = at - head * params.n;
    a = head * params.inner;
    a_step = 1u;
    terms = params.inner;
    b = (head % params.heads) * params.n * params.inner
        + (params.transposed != 0u ? o * params.inner : o);
#endif
    b_step = params.transposed != 0u ? 1u : params.n;
    float sum = 0.0;
    for (uint t = 0u; t < terms; t++) {
        sum += bf16_at(act, a + t * a_step) * bf16_at(w, b + t * b_step);
    }
    return sum;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
#if defined(PIE_MIX)
    uint total = PIE_FIRE(rows) * params.n * params.inner;
#else
    uint total = PIE_FIRE(rows) * params.heads * params.n;
#endif
    uint lo = 2u * gid.x;
    if (lo >= total) {
        return;
    }
    uint low = f32_to_bf16(element(lo));
    if (lo + 1u < total) {
        y[gid.x] = low | (f32_to_bf16(element(lo + 1u)) << 16u);
    } else {
        y[gid.x] = (y[gid.x] & 0xffff0000u) | low;
    }
}

// pie:instantiate linear_heads_within PIE_GROUP_X=256
// pie:instantiate linear_heads_mix PIE_MIX=1 PIE_GROUP_X=256
