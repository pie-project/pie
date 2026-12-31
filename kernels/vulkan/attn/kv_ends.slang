#include "prim/flat.slang"
#include "prim/params.slang"

// Each row's lane's last key position: the keys its lane holds once the
// fire's rows land (`kv_len`, a lane of the fire each), less one; -1 for a
// row of no lane, and for a lane of no key. A row an invocation.

[[vk::binding(0)]] StructuredBuffer<int> request_of_token;
[[vk::binding(1)]] StructuredBuffer<int> kv_len;
[[vk::binding(2)]] RWStructuredBuffer<int> ends;

struct Params {
    // The row of the two planes, bound whole, the window's first is.
    uint row0;
    uint rows;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint row = PIE_FLAT_LANE(gid);
    if (row >= PIE_FIRE(rows)) {
        return;
    }
    uint at = PIE_FIRE(row0) + row;
    int lane = request_of_token[at];
    ends[at] = lane < 0 ? -1 : kv_len[lane] - 1;
}

// pie:instantiate attn_kv_ends PIE_GROUP_X=256
