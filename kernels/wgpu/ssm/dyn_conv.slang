#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/params.slang"

// A depthwise causal conv whose taps are a row's own: channel `c` of a row
// sums, over the `taps` rows of its lane ending at it (none before the
// lane's first), `base[side * taps + k][c] + coeff[row][side * taps + k][c /
// group]` times the row `k` back. `coeff` holds both sides' taps, a run of
// `channels / group` a tap. An invocation a word of the output: two rows that
// share one (bf16 rows of odd width) are one invocation's, and a half outside
// the window's rows is kept.

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<uint> coeff;
[[vk::binding(3)]] StructuredBuffer<uint> base;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;

struct Params {
    uint channels;
    uint side;
    uint taps;
    uint group;
    // The row of `x`, `coeff` and `y`, bound whole, the window's first is.
    uint row0;
    uint rows;
    // The window's CSR lies at int `indptr_at` of the fire's packed windows
    // table, which is bound whole.
    uint indptr_at;
    uint lanes;
};
PIE_PARAMS_FIRED(5, Params, params);

int bound(uint lane) {
    return indptr[PIE_FIRE(indptr_at) + lane];
}

// Value `at` of the window's rows.
float convolved(uint at) {
    uint channels = params.channels;
    uint row = at / channels;
    uint c = at - row * channels;
    // The last lane that starts at or before the row: its own, past any
    // empty one.
    uint lo = 0u;
    uint hi = PIE_FIRE(lanes);
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (bound(mid) <= int(row)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint behind = row - uint(bound(lo));
    uint groups = channels / params.group;
    uint whole = PIE_FIRE(row0) + row;
    float sum = 0.0;
    for (uint k = 0u; k < params.taps && k <= behind; k++) {
        uint tap = params.side * params.taps + k;
        float own = bf16_at(coeff, (whole * 2u * params.taps + tap) * groups + c / params.group);
        sum += (bf16_at(base, tap * channels + c) + own) * bf16_at(x, (whole - k) * channels + c);
    }
    return sum;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint first = PIE_FIRE(row0) * params.channels;
    uint end = first + PIE_FIRE(rows) * params.channels;
    uint word = first / 2u + PIE_FLAT_LANE(gid);
    uint lo = 2u * word;
    if (lo >= end) {
        return;
    }
    uint held = y[word];
    uint low = lo >= first ? f32_to_bf16(convolved(lo - first)) : held & 0xffffu;
    uint high = lo + 1u < end ? f32_to_bf16(convolved(lo + 1u - first)) : held >> 16u;
    y[word] = low | (high << 16u);
}

// pie:instantiate ssm_dyn_conv_bf16 PIE_GROUP_X=256
