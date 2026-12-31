#include "prim/flat.slang"
#include "prim/params.slang"
#include "prim/pool.slang"

// Bounded replay's floors: a lane's least position whose window keys the
// layers that skip rows hold. With `mark` the rows are ones those layers
// skip, an invocation a lane: its state takes the position past its last row,
// and each of its rows reads it. Without, an invocation a row, which reads
// the floor its lane's state holds. A lane of no record holds none: 0.

[[vk::binding(0)]] StructuredBuffer<int> positions;
[[vk::binding(1)]] StructuredBuffer<int> indptr;
[[vk::binding(2)]] StructuredBuffer<uint> slots;
[[vk::binding(3)]] RWStructuredBuffer<int> floors;
PIE_POOL_SEGMENTS(RWStructuredBuffer, int, 4)

struct Params {
    uint seg_words;
    uint state_origin;
    uint slot_stride;
    uint pieces;
    uint piece_first;
    uint piece_atoms;
    uint mark;
    // The lanes, or the rows, the window holds.
    uint count;
    // The row of the slot table, bound whole, the window's first is.
    uint row0;
    // The window's first row in the bound rows (the fire's whole).
    uint first;
};
PIE_PARAMS_FIRED(8, Params, params);
PIE_POOL_READ(int, params.seg_words)
PIE_POOL_WRITE(int, params.seg_words)
PIE_POOL_VIEW(state, int, params.state_origin)
PIE_STATE_PIECES

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint at = PIE_FLAT_LANE(gid);
    if (at >= PIE_FIRE(count)) {
        return;
    }
    if (params.mark == 0u) {
        uint entry = PIE_FIRE(row0) + at;
        floors[PIE_FIRE(first) + at] = pie_state_none(entry) ? 0 : state[pie_state_atom(entry, 0u, 1u)];
        return;
    }
    int begin = indptr[at];
    int end = indptr[at + 1u];
    if (end <= begin) {
        return;
    }
    int past = positions[PIE_FIRE(first) + uint(end - 1)] + 1;
    for (int row = begin; row < end; row++) {
        floors[PIE_FIRE(first) + uint(row)] = past;
    }
    uint entry = PIE_FIRE(row0) + uint(begin);
    if (!pie_state_none(entry)) {
        state[pie_state_atom(entry, 0u, 1u)] = past;
    }
}

// pie:instantiate attn_replay_floor PIE_GROUP_X=256
