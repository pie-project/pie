#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/flat.slang"
#include "prim/params.slang"
#include "prim/pool.slang"

// The last `frames` frames of each clip, kept in the clip's record for the
// next fire (`conv.cache_store`): bf16 voxels, frame after frame of its
// plane. A clip shorter than `frames` moves the ones it keeps down in place,
// the earliest first, so a lane that walks a word through the frames reads
// each before it is written. Where a frame holds an odd number of values its
// words do not line up with the next one's, and a clip's first lane walks
// them all.

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] StructuredBuffer<int> grid;
[[vk::binding(2)]] StructuredBuffer<int> slots;
PIE_POOL_SEGMENTS(RWStructuredBuffer, uint, 3)

struct Params {
    uint seg_words;
    uint state_origin;
    uint slot_stride;
    uint pieces;
    uint piece_first;
    uint piece_atoms;
    // The voxels a record holds.
    int held;
    // The window's first clip in `slots`, bound whole.
    uint kept_row;
    int channels;
    int frames;
    int clips;
    // `x`'s row 0 in the grid's fire-wide rows.
    int x_base;
    // The first element of the window in `x` and `grid`, bound whole.
    uint x0;
    uint grid0;
};
PIE_PARAMS_FIRED(7, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_WRITE(uint, params.seg_words)
PIE_STATE_PIECES
#include "prim/frames.slang"

// Value `e` of the frames clip `l` keeps after this fire: `moved` values on
// in the clip's old frames, then its own.
float value_of(uint l, Clip g, uint e, uint moved, uint total) {
    uint width = uint(params.channels);
    uint from = e + moved;
    if (from < total) {
        return kept_at(l, from / width, width, from % width);
    }
    int first = (g.off - PIE_FIRE(x_base) + (g.t - params.frames) * clip_plane(g)) * params.channels;
    return bf16_at(x, PIE_FIRE(x0) + uint(first + int(e)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint lane = tid.x + tid.y * PIE_FLAT_SPAN;
    uint width = uint(params.channels);
    for (int l = 0; l < PIE_FIRE(clips); ++l) {
        Clip g = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + l);
        uint per = uint(clip_plane(g)) * width;
        bool odd = (per & 1u) != 0u;
        // A lane a word of a frame; an odd frame's clip, one.
        uint lanes = odd ? 1u : per / 2u;
        if (lane >= lanes) {
            lane -= lanes;
            continue;
        }
        if (g.t <= 0 || kept_none(uint(l))) {
            return;
        }
        uint total = per * uint(params.frames);
        uint moved = per * uint(g.t);
        uint step = odd ? 2u : per;
        for (uint e = 2u * lane; e < total; e += step) {
            uint voxel = e / width;
            if (!kept_holds(uint(l), voxel)) {
                return;
            }
            float lo = value_of(uint(l), g, e, moved, total);
            float hi = e + 1u < total ? value_of(uint(l), g, e + 1u, moved, total) : 0.0;
            pie_pool_set(kept_word(uint(l), voxel, width, e % width), pack_bf16(lo, hi));
        }
        return;
    }
}

// pie:instantiate conv_cache_store_bf16
