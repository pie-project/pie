#include "prim/bf16.slang"
#include "prim/params.slang"

// Image input. `PIE_PIXELS`: raw RGB patch bytes (HWC, four a word) to
// normalized bf16 rows (`PIE_F32`: f32), channel-major (order 0) or
// pixel-major (order 1), the frame repeated `width / (3 patch^2)` times; a
// word a lane.
// `PIE_GRID_TAPS`: position-table taps per patch, corners (kind 0), bilinear over its
// image's grid stretched onto a `side x side` table, axes (kind 1), one
// unit tap on the column and one on the row offset by `side`, or centres,
// bilinear at each patch's centre with a tap off the table weighing nothing
// (kind 2) or reading its edge (kind 3); a patch a lane.

#if defined(PIE_PIXELS)

[[vk::binding(0)]] StructuredBuffer<uint> x;
#if defined(PIE_F32)
[[vk::binding(1)]] RWStructuredBuffer<float> y;
#else
[[vk::binding(1)]] RWStructuredBuffer<uint> y;
#endif

struct Params {
    int side_px;
    int width;
    int order;
    float mean0;
    float mean1;
    float mean2;
    float sd0;
    float sd1;
    float sd2;
    int rows;
    // The first byte and the first element of the window's rows, bound whole.
    uint x0;
    uint y0;
};
PIE_PARAMS_FIRED(2, Params, params);

float pixel(uint n, uint c_out) {
    uint pixels = uint(params.side_px * params.side_px);
    uint in_width = 3u * pixels;
    uint temporal = uint(params.width) / in_width;
    uint ch;
    uint at;
    if (params.order == 0) {
        ch = c_out / (temporal * pixels);
        at = (c_out % pixels) * 3u + ch;
    } else {
        at = c_out % in_width;
        ch = at % 3u;
    }
    float mean = ch == 0u ? params.mean0 : (ch == 1u ? params.mean1 : params.mean2);
    float sd = ch == 0u ? params.sd0 : (ch == 1u ? params.sd1 : params.sd2);
    uint byte = PIE_FIRE(x0) + n * in_width + at;
    float v = float((x[byte >> 2] >> ((byte & 3u) * 8u)) & 0xffu) / 255.0;
    return (v - mean) / sd;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
#if defined(PIE_F32)
    uint c = gid.x;
#else
    uint c = 2u * gid.x;
#endif
    uint n = gid.y;
    if (c >= uint(params.width) || n >= uint(PIE_FIRE(rows))) {
        return;
    }
    uint at = PIE_FIRE(y0) + n * uint(params.width) + c;
#if defined(PIE_F32)
    y[at] = pixel(n, c);
#else
    y[at >> 1] = pack_bf16(pixel(n, c), pixel(n, c + 1u));
#endif
}

#elif defined(PIE_GRID_TAPS)

[[vk::binding(0)]] StructuredBuffer<int> positions;
[[vk::binding(1)]] StructuredBuffer<int> grids;
[[vk::binding(2)]] StructuredBuffer<int> segments;
[[vk::binding(3)]] RWStructuredBuffer<int> ids;
[[vk::binding(4)]] RWStructuredBuffer<float> weights;

struct Params {
    int kind;
    int side;
    int images;
    int rows;
    // The first element of the window's rows, images and boundaries in each
    // plane, bound whole.
    uint positions0;
    uint grids0;
    uint segments0;
    uint ids0;
    uint weights0;
};
PIE_PARAMS_FIRED(5, Params, params);

// The two table rows (or columns) an index of a `size`-long grid axis falls
// between, stretched onto the table's side or, of centres, sampled at the
// index's centre (`(index + 0.5) side / size - 0.5`, a tap off the table
// weighing nothing at kind 2), and their linear weights.
void axis_taps(int index, int size, out int2 taps, out float2 w) {
    int side = params.side;
    float src = params.kind >= 2
        ? (float(index) + 0.5) * float(side) / float(size) - 0.5
        : float(index) * float(side - 1) / float(max(size - 1, 1));
    float fl = floor(src);
    int raw = int(fl);
    taps = int2(clamp(raw, 0, side - 1), clamp(raw + 1, 0, side - 1));
    w = float2(max(1.0 - abs(src - fl), 0.0), max(1.0 - abs(src - fl - 1.0), 0.0));
    if (params.kind == 2) {
        if (raw < 0 || raw > side - 1) {
            w.x = 0.0;
        }
        if (raw + 1 < 0 || raw + 1 > side - 1) {
            w.y = 0.0;
        }
    }
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int n = int(gid.x);
    if (n >= PIE_FIRE(rows)) {
        return;
    }
    int side = params.side;
    uint from = PIE_FIRE(positions0) + uint(n) * 3u;
    int row = positions[from + 1u];
    int col = positions[from + 2u];
    uint taps = params.kind == 1 ? 2u : 4u;
    uint id0 = PIE_FIRE(ids0) + uint(n) * taps;
    uint weight0 = PIE_FIRE(weights0) + uint(n) * taps;
    if (params.kind == 1) {
        ids[id0] = min(col, side - 1);
        ids[id0 + 1u] = side + min(row, side - 1);
        weights[weight0] = 1.0;
        weights[weight0 + 1u] = 1.0;
        return;
    }
    // The image this patch belongs to: the last segment start at or before it.
    // The segments count the fire's patches, the first the window's first row.
    uint segment0 = PIE_FIRE(segments0);
    int lo = 0;
    int hi = PIE_FIRE(images);
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (segments[segment0 + uint(mid)] - segments[segment0] <= n) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int2 ht;
    float2 hw;
    int2 wt;
    float2 ww;
    uint image = PIE_FIRE(grids0) + uint(lo) * 3u;
    axis_taps(row, grids[image + 1u], ht, hw);
    axis_taps(col, grids[image + 2u], wt, ww);
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            ids[id0 + uint(a * 2 + b)] = ht[a] * side + wt[b];
            weights[weight0 + uint(a * 2 + b)] = hw[a] * ww[b];
        }
    }
}

#else
#error "gather/pixels.slang: no kernel selected"
#endif

// pie:instantiate gather_pixels_bf16 PIE_PIXELS=1 PIE_GROUP_X=256
// pie:instantiate gather_pixels_f32 PIE_PIXELS=1 PIE_F32=1 PIE_GROUP_X=256
// pie:instantiate gather_pixels_grid_taps PIE_GRID_TAPS=1 PIE_GROUP_X=256
