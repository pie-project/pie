#include "prim/flat.slang"
#include "prim/params.slang"

// `gather.transpose`: the axes of each row permuted, the rows kept. A row
// of `width` elements is up to four axes, `dims` the output's (the leading
// ones 1 where a row has fewer) and `strides` the input elements a step on
// each takes, as CUDA states them: output element `i` of a row reads input
// element `sum(coord(i, a) * strides[a])` of the same row. Bits move as
// they are. The tensor is read flat: a row of 16-bit elements of odd width
// ends mid-word.
//
// - `PIE_HALF`: 16-bit elements, a word of the output (two of them) an
//   invocation; the last word's other half, past the tensor, is kept.
// - else 32-bit elements, one an invocation.

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;

struct Params {
    uint rows;
    uint width;
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint s0;
    uint s1;
    uint s2;
    uint s3;
};
PIE_PARAMS_FIRED(2, Params, params);

// The input element output element `at` of the flat tensor reads.
uint source(uint at) {
    uint row = at / params.width;
    uint rem = at - row * params.width;
    uint c3 = rem % params.d3;
    rem = rem / params.d3;
    uint c2 = rem % params.d2;
    rem = rem / params.d2;
    uint c1 = rem % params.d1;
    uint c0 = rem / params.d1;
    return row * params.width + c0 * params.s0 + c1 * params.s1 + c2 * params.s2 + c3 * params.s3;
}

#if defined(PIE_HALF)
uint half_at(uint at) {
    return (x[at >> 1u] >> ((at & 1u) * 16u)) & 0xffffu;
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    // The rows are a fire's: read from the fire block, so a recording
    // serves every row count.
    uint total = PIE_FIRE(rows) * params.width;
    uint lane = PIE_FLAT_LANE(gid);
#if defined(PIE_HALF)
    uint lo = 2u * lane;
    if (lo >= total) {
        return;
    }
    uint low = half_at(source(lo));
    if (lo + 1u < total) {
        y[lane] = low | (half_at(source(lo + 1u)) << 16u);
    } else {
        y[lane] = (y[lane] & 0xffff0000u) | low;
    }
#else
    if (lane >= total) {
        return;
    }
    y[lane] = x[source(lane)];
#endif
}

// pie:instantiate gather_transpose_words PIE_GROUP_X=256
// pie:instantiate gather_transpose_halves PIE_HALF=1 PIE_GROUP_X=256
