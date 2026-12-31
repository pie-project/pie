#include "prim/clip.slang"
#include "prim/params.slang"

// `PIE_CELLS`: a row of a `tgrid` clip gets its patch's (t, h, w) and the clip's size in the
// last three columns, any other row positions[row] in column `axis`.
// `PIE_GROUP_FIRST`: packed row csr[g] of `x` for the row's lane's group `g`, zeros where the
// group packs none. `csr` counts fire rows, so `x` is read fire-wide, whatever window `y`'s rows
// are run in.

#if defined(PIE_CELLS)
[[vk::binding(0)]] StructuredBuffer<int> tgrid;
[[vk::binding(1)]] StructuredBuffer<int> positions;
[[vk::binding(2)]] RWStructuredBuffer<float> y;

struct Params {
    uint clips;
    uint axis;
    uint width;
    uint rows;
    // The launch's first row in `tgrid`'s fire-wide rows: a segmented fire's window starts later.
    uint base;
    // That row in `positions` and `y`, and the launch's first clip in `tgrid`: each bound whole.
    uint row0;
    uint clip0;
};
PIE_PARAMS_FIRED(3, Params, params);
#elif defined(PIE_GROUP_FIRST)
[[vk::binding(0)]] StructuredBuffer<float> x;
[[vk::binding(1)]] StructuredBuffer<int> csr;
[[vk::binding(2)]] StructuredBuffer<int> groups;
[[vk::binding(3)]] StructuredBuffer<int> lanes;
[[vk::binding(4)]] RWStructuredBuffer<float> y;

struct Params {
    uint width;
    uint lane_count;
    uint group_count;
    uint rows;
    // The first element of the window's rows in `lanes` and `y`, each bound whole.
    uint lanes0;
    uint y0;
};
PIE_PARAMS_FIRED(5, Params, params);
#else
[[vk::binding(0)]] StructuredBuffer<int> csr;
[[vk::binding(1)]] StructuredBuffer<int> groups;
[[vk::binding(2)]] StructuredBuffer<int> lanes;
[[vk::binding(3)]] RWStructuredBuffer<float> y;

struct Params {
    uint lane_count;
    uint group_count;
    uint rows;
    // The first element of the window's rows in `lanes` and `y`, each bound whole.
    uint lanes0;
    uint y0;
};
PIE_PARAMS_FIRED(4, Params, params);
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint row = gid.x;
    if (row >= PIE_FIRE(rows)) {
        return;
    }
#if defined(PIE_CELLS)
    uint held = PIE_FIRE(row0) + row;
    uint at = params.width * held;
    for (uint c = 0u; c < params.width; ++c) {
        y[at + c] = 0.0;
    }
    Clip g;
    int fire_row = int(row) + int(PIE_FIRE(base));
    if (clip_from(tgrid, int(PIE_FIRE(clip0)), int(PIE_FIRE(clips)), fire_row, g) < 0) {
        y[at + params.axis] = float(positions[held]);
        return;
    }
    Voxel v = unravel(g, fire_row - g.off);
    y[at] = float(v.t);
    y[at + 1u] = float(v.h);
    y[at + 2u] = float(v.w);
    y[at + params.width - 3u] = float(g.t);
    y[at + params.width - 2u] = float(g.h);
    y[at + params.width - 1u] = float(g.w);
#elif defined(PIE_GROUP_FIRST)
    int l = lanes[PIE_FIRE(lanes0) + row];
    int g = (l >= 0 && uint(l) < PIE_FIRE(lane_count)) ? groups[l] : -1;
    int first = (g >= 0 && uint(g) < PIE_FIRE(group_count) && csr[g + 1] > csr[g]) ? csr[g] : -1;
    uint at = PIE_FIRE(y0) + params.width * row;
    for (uint c = 0u; c < params.width; ++c) {
        y[at + c] = first >= 0 ? x[params.width * uint(first) + c] : 0.0;
    }
#else
    int l = lanes[PIE_FIRE(lanes0) + row];
    int g = (l >= 0 && uint(l) < PIE_FIRE(lane_count)) ? groups[l] : -1;
    y[PIE_FIRE(y0) + row] = (g >= 0 && uint(g) < PIE_FIRE(group_count)) ? float(csr[g + 1] - csr[g]) : 0.0;
#endif
}

// pie:instantiate conv_cells_rows PIE_CELLS=1
// pie:instantiate conv_cells_group_rows PIE_GROUP_ROWS=1
// pie:instantiate conv_cells_group_first PIE_GROUP_FIRST=1
