#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/params.slang"

// Each frame's plane tiled into `wh x ww` windows (an axis of 0: one window
// across it), padded with zeros at its bottom and right to whole windows. The
// window-major rows run clip by clip, frame by frame, window by window, each
// window's rows in raster order, from the first clip's.
// `PIE_WINDOWS`: raster rows laid window-major, a thread a pair of columns.
// `PIE_UNWINDOWS`: its inverse, the padding dropped; a row no clip holds is
// another lane's: unwritten. `PIE_BOUNDS`: each window's first row, then the
// end of the last, repeated to the table's end.

struct Tiles {
    int wh;
    int ww;
    int nh;
    int nw;
};

Tiles tiles_of(Clip g, int wh, int ww) {
    Tiles s;
    s.wh = wh > 0 ? wh : g.h;
    s.ww = ww > 0 ? ww : g.w;
    s.nh = s.wh > 0 ? (g.h + s.wh - 1) / s.wh : 0;
    s.nw = s.ww > 0 ? (g.w + s.ww - 1) / s.ww : 0;
    return s;
}

int windows_in(Clip g, Tiles s) {
    return g.t * s.nh * s.nw;
}

int rows_in(Clip g, Tiles s) {
    return windows_in(g, s) * s.wh * s.ww;
}

#if defined(PIE_BOUNDS)

[[vk::binding(0)]] StructuredBuffer<int> grid;
[[vk::binding(1)]] RWStructuredBuffer<int> indptr;

struct Params {
    int clips;
    int wh;
    int ww;
    int rows;
    // The first element of the window's in each plane, bound whole.
    uint grid0;
    uint indptr0;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int left = int(gid.x);
    if (left >= PIE_FIRE(rows)) {
        return;
    }
    int row = 0;
    for (int l = 0; l < PIE_FIRE(clips); l++) {
        Clip g = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + l);
        Tiles s = tiles_of(g, params.wh, params.ww);
        int here = min(left, windows_in(g, s));
        row += here * s.wh * s.ww;
        left -= here;
    }
    indptr[PIE_FIRE(indptr0) + gid.x] = row;
}

#else

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> grid;
[[vk::binding(2)]] RWStructuredBuffer<uint> y;

struct Params {
    uint channels;
    int clips;
    int wh;
    int ww;
    uint rows;
    uint row_span;
    // The raster rows' row 0 in `grid`'s fire-wide rows.
    int base;
    // The first element of the window's in each plane, bound whole.
    uint x0;
    uint grid0;
    uint y0;
};
PIE_PARAMS_FIRED(3, Params, params);

// The row of `x` output row `row` is; -1, a padding row; -2, one no clip
// holds.
int source_of(int row) {
#if defined(PIE_WINDOWS)
    int left = row;
    for (int l = 0; l < PIE_FIRE(clips); l++) {
        Clip g = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + l);
        Tiles s = tiles_of(g, params.wh, params.ww);
        int held = rows_in(g, s);
        if (left < held) {
            int per = s.wh * s.ww;
            int window = left / per;
            int within = left % per;
            int at = window % (s.nh * s.nw);
            int h = at / s.nw * s.wh + within / s.ww;
            int w = at % s.nw * s.ww + within % s.ww;
            return h < g.h && w < g.w ? ravel(g, window / (s.nh * s.nw), h, w) - PIE_FIRE(base) : -1;
        }
        left -= held;
    }
    return -2;
#else
    Clip g;
    int clip = clip_from(grid, int(PIE_FIRE(grid0) / 4u), PIE_FIRE(clips), row + PIE_FIRE(base), g);
    if (clip < 0) {
        return -2;
    }
    int first = 0;
    for (int l = 0; l < clip; l++) {
        Clip before = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + l);
        first += rows_in(before, tiles_of(before, params.wh, params.ww));
    }
    Tiles s = tiles_of(g, params.wh, params.ww);
    Voxel v = unravel(g, row + PIE_FIRE(base) - g.off);
    int window = (v.t * s.nh + v.h / s.wh) * s.nw + v.w / s.ww;
    return first + window * s.wh * s.ww + v.h % s.wh * s.ww + v.w % s.ww;
#endif
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 group : SV_GroupID) {
    uint row = clip_row(group, PIE_FIRE(row_span));
    uint words = params.channels / 2u;
    if (row >= PIE_FIRE(rows) || gid.x >= words) {
        return;
    }
    int from = source_of(int(row));
    if (from == -2) {
        return;
    }
    // (rows are even: a window starts on a word)
    y[PIE_FIRE(y0) / 2u + row * words + gid.x] = from < 0 ? 0u : x[PIE_FIRE(x0) / 2u + uint(from) * words + gid.x];
}

#endif

// pie:instantiate conv_windows_bf16 PIE_WINDOWS=1 PIE_GROUP_X=64
// pie:instantiate conv_windows_inverse_bf16 PIE_UNWINDOWS=1 PIE_GROUP_X=64
// pie:instantiate conv_windows_bounds PIE_BOUNDS=1 PIE_GROUP_X=64
