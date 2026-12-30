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
//   invocation; a half past the rows moved, or before them, is kept.
// - else 32-bit elements, one an invocation.

#if !defined(PIE_HALF)
#define PIE_MOVED [Words]
#else
#define PIE_MOVED
#endif
PIE_MOVED [[vk::binding(0)]] StructuredBuffer<uint> x;
PIE_MOVED [[vk::binding(1)]] RWStructuredBuffer<uint> y;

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
    // The elements before `x`'s first value, and before `y`'s: each is
    // bound whole.
    uint from;
    uint lead;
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
uint half_at(uint i) {
    uint at = PIE_FIRE(from) + source(i);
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
    uint lead = PIE_FIRE(lead);
#if defined(PIE_HALF)
    lane += lead >> 1u;
    uint lo = 2u * lane;
    if (lo >= lead + total) {
        return;
    }
    bool ours_lo = lo >= lead;
    bool ours_hi = lo + 1u < lead + total;
    uint was = (ours_lo && ours_hi) ? 0u : y[lane];
    uint low = ours_lo ? half_at(lo - lead) : (was & 0xffffu);
    uint high = ours_hi ? half_at(lo + 1u - lead) : (was >> 16u);
    y[lane] = low | (high << 16u);
#else
    if (lane >= total) {
        return;
    }
    y[lead + lane] = x[PIE_FIRE(from) + source(lane)];
#endif
}

// pie:instantiate gather_transpose_words PIE_GROUP_X=256
// pie:instantiate gather_transpose_halves PIE_HALF=1 PIE_GROUP_X=256
