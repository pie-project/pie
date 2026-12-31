#include "prim/clip.slang"
#include "prim/flat.slang"
#include "prim/pair.slang"
#include "prim/params.slang"

// Resampling over clip tables, a pair of output columns a lane and an output
// row a grid row: each output row's voxel is read from `o_grid` and its
// source from the input clip `grid` names at the same index; a row no clip
// holds is another lane's: unwritten. `PIE_UPSAMPLE`: nearest by `(r1, r2, r3)`, the first
// frame kept alone when `p3` (`(t - 1) * r1 + 1` frames). `PIE_SHUFFLE`:
// channel blocks of `r1 r2 r3` spread into space and time, the first `p3`
// frames trimmed. `PIE_UNSHUFFLE`: the inverse, space and time folded into
// channels. `PIE_AVG_DOWN`: the unshuffle averaged over runs of `p3`
// channels, time front-padded to a multiple of `r1` (padding frames not
// counted, the run still divided by `p3`). `PIE_MAX_DOWN`: each channel's
// largest value over its `(r1, r2, r3)` block, time padded as the average's
// is, a padding frame holding nothing. `PIE_BILINEAR`: each frame's plane
// resampled onto the output clip's, torch's `interpolate`, corners aligned
// where `p3`. `channels` is the row the kernel indexes (the input's for the
// unshuffle and the average, the output's otherwise).
// A bf16 row is even wide; an f32 one may be odd. `PIE_FLAT`: bf16 rows of
// odd width, which start or end mid-word, read flat, a word of them (two
// values, of one row or of two) a lane; a value of no clip's row, or past
// the output, is kept as it was.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] StructuredBuffer<int> grid;
[[vk::binding(2)]] RWStructuredBuffer<PIE_ACT> y;
[[vk::binding(3)]] StructuredBuffer<int> o_grid;

struct Params {
    uint channels;
    uint clips;
    uint r1;
    uint r2;
    uint r3;
#if !defined(PIE_UNSHUFFLE)
    uint p3;
#endif
    uint rows;
    uint row_span;
    // `x`'s and `y`'s row 0 in the grids' fire-wide rows (a segmented fire's window starts later).
    uint x_base;
    uint y_base;
    // The first element of the window's rows and clips in `x`, `grid`, `y` and `o_grid`, each
    // bound whole.
    uint x0;
    uint grid0;
    uint y0;
    uint o_grid0;
};
PIE_PARAMS_FIRED(4, Params, params);

#if defined(PIE_BILINEAR)
// The two input rows (or columns) output `o` of `n_out` reads, and the far
// one's share.
void taps(int n_in, int n_out, int o, out int lo, out int hi, out float share) {
    float src;
    if (params.p3 != 0u) {
        src = n_out > 1 ? float(o) * float(n_in - 1) / float(n_out - 1) : 0.0;
    } else {
        src = max((float(o) + 0.5) * float(n_in) / float(n_out) - 0.5, 0.0);
    }
    lo = min(int(src), n_in - 1);
    hi = min(lo + 1, n_in - 1);
    share = src - float(lo);
}
#endif

// Output column `col` of the voxel `o` of clip `og` from input clip `ig`.
float sample(Clip ig, Clip og, Voxel o, uint col) {
#if defined(PIE_UPSAMPLE)
    int ti = params.p3 != 0u ? (o.t == 0 ? 0 : (o.t - 1) / int(params.r1) + 1) : o.t / int(params.r1);
    int src = ravel(ig, ti, o.h / int(params.r2), o.w / int(params.r3));
    return act_at(x, PIE_FIRE(x0) + uint(src) * params.channels + col);
#elif defined(PIE_SHUFFLE)
    int r1 = int(params.r1);
    int r2 = int(params.r2);
    int r3 = int(params.r3);
    int ot = o.t + int(params.p3);
    int src = ravel(ig, ot / r1, o.h / r2, o.w / r3);
    int block = ((ot % r1) * r2 + (o.h % r2)) * r3 + (o.w % r3);
    uint r = params.r1 * params.r2 * params.r3;
    return act_at(x, PIE_FIRE(x0) + uint(src) * params.channels * r + col * r + uint(block));
#elif defined(PIE_UNSHUFFLE)
    uint r = params.r1 * params.r2 * params.r3;
    uint cin = col / r;
    uint block = col - cin * r;
    uint i1 = block / (params.r2 * params.r3);
    uint i2 = (block / params.r3) % params.r2;
    uint i3 = block % params.r3;
    int src = ravel(ig, o.t * int(params.r1) + int(i1), o.h * int(params.r2) + int(i2), o.w * int(params.r3) + int(i3));
    return act_at(x, PIE_FIRE(x0) + uint(src) * params.channels + cin);
#elif defined(PIE_AVG_DOWN)
    uint r = params.r1 * params.r2 * params.r3;
    int pad_t = (int(params.r1) - ig.t % int(params.r1)) % int(params.r1);
    float acc = 0.0;
    for (uint j = 0u; j < params.p3; ++j) {
        uint q = col * params.p3 + j;
        uint cin = q / r;
        uint block = q - cin * r;
        uint i1 = block / (params.r2 * params.r3);
        uint i2 = (block / params.r3) % params.r2;
        uint i3 = block % params.r3;
        int ti = o.t * int(params.r1) + int(i1) - pad_t;
        if (ti < 0) {
            continue;
        }
        int src = ravel(ig, ti, o.h * int(params.r2) + int(i2), o.w * int(params.r3) + int(i3));
        acc += act_at(x, PIE_FIRE(x0) + uint(src) * params.channels + cin);
    }
    return acc / float(params.p3);
#elif defined(PIE_MAX_DOWN)
    int pad_t = (int(params.r1) - ig.t % int(params.r1)) % int(params.r1);
    float best = 0.0;
    bool held = false;
    for (int i1 = max(0, pad_t - o.t * int(params.r1)); i1 < int(params.r1); ++i1) {
        for (int i2 = 0; i2 < int(params.r2); ++i2) {
            for (int i3 = 0; i3 < int(params.r3); ++i3) {
                int src = ravel(ig, o.t * int(params.r1) + i1 - pad_t, o.h * int(params.r2) + i2,
                                o.w * int(params.r3) + i3);
                float v = act_at(x, PIE_FIRE(x0) + uint(src) * params.channels + col);
                best = held ? max(best, v) : v;
                held = true;
            }
        }
    }
    return best;
#elif defined(PIE_BILINEAR)
    // (frames alike on both grids, as the trace holds them: a bound, no more)
    if (ig.h <= 0 || ig.w <= 0 || og.t > ig.t) {
        return 0.0;
    }
    int h0, h1, w0, w1;
    float a, b;
    taps(ig.h, og.h, o.h, h0, h1, a);
    taps(ig.w, og.w, o.w, w0, w1, b);
    float x00 = act_at(x, PIE_FIRE(x0) + uint(ravel(ig, o.t, h0, w0)) * params.channels + col);
    float x01 = act_at(x, PIE_FIRE(x0) + uint(ravel(ig, o.t, h0, w1)) * params.channels + col);
    float x10 = act_at(x, PIE_FIRE(x0) + uint(ravel(ig, o.t, h1, w0)) * params.channels + col);
    float x11 = act_at(x, PIE_FIRE(x0) + uint(ravel(ig, o.t, h1, w1)) * params.channels + col);
    float top = x00 + (x01 - x00) * b;
    float bottom = x10 + (x11 - x10) * b;
    return top + (bottom - top) * a;
#endif
}

uint width_of() {
#if defined(PIE_UNSHUFFLE)
    return params.channels * params.r1 * params.r2 * params.r3;
#elif defined(PIE_AVG_DOWN)
    return params.channels * params.r1 * params.r2 * params.r3 / params.p3;
#else
    return params.channels;
#endif
}

// The voxel output row `row` holds, its clip `og` and the input's `ig`;
// false where no clip holds it.
bool voxel_of(uint row, out Clip ig, out Clip og, out Voxel o) {
    int fire_row = int(row) + int(PIE_FIRE(y_base));
    int l = clip_from(o_grid, int(PIE_FIRE(o_grid0) / 4u), int(PIE_FIRE(clips)), fire_row, og);
    ig = clip_at(grid, int(PIE_FIRE(grid0) / 4u) + max(l, 0));
    ig.off -= int(PIE_FIRE(x_base));
    o = unravel(og, fire_row - og.off);
    return l >= 0;
}

#if defined(PIE_FLAT)
// Output value `at` as its 16 bits in the low half, or `was`; one before the
// window's first lies past its last here.
uint landed(uint at, uint width, uint was) {
    uint row = at / width;
    Clip ig, og;
    Voxel o;
    if (row >= PIE_FIRE(rows) || !voxel_of(row, ig, og, o)) {
        return was;
    }
    return f32_to_bf16(sample(ig, og, o, at - row * width));
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 group : SV_GroupID) {
    uint width = width_of();
#if defined(PIE_FLAT)
    uint lane = PIE_FLAT_LANE(gid);
    // The window's first value may be its word's second.
    uint before = PIE_FIRE(y0) & 1u;
    if (2u * lane >= PIE_FIRE(rows) * width + before) {
        return;
    }
    uint word = (PIE_FIRE(y0) >> 1) + lane;
    uint was = y[word];
    uint low = landed(2u * lane - before, width, was & 0xffffu);
    y[word] = low | (landed(2u * lane + 1u - before, width, was >> 16) << 16);
#else
    uint col = 2u * gid.x;
    uint row = clip_row(group, PIE_FIRE(row_span));
    if (row >= PIE_FIRE(rows) || col >= width) {
        return;
    }
    bool both = col + 1u < width;
    Clip ig, og;
    Voxel o;
    if (!voxel_of(row, ig, og, o)) {
        return;
    }
    float2 v = float2(sample(ig, og, o, col), both ? sample(ig, og, o, col + 1u) : 0.0);
    pair_put(y, PIE_FIRE(y0) + row * width + col, both, v);
#endif
}

// pie:instantiate conv_resample_upsample_bf16 PIE_UPSAMPLE=1
// pie:instantiate conv_resample_upsample_f32 PIE_UPSAMPLE=1 PIE_ACT_F32=1
// pie:instantiate conv_resample_shuffle_bf16 PIE_SHUFFLE=1
// pie:instantiate conv_resample_shuffle_f32 PIE_SHUFFLE=1 PIE_ACT_F32=1
// pie:instantiate conv_resample_unshuffle_bf16 PIE_UNSHUFFLE=1
// pie:instantiate conv_resample_unshuffle_f32 PIE_UNSHUFFLE=1 PIE_ACT_F32=1
// pie:instantiate conv_resample_avg_down_bf16 PIE_AVG_DOWN=1
// pie:instantiate conv_resample_max_down_bf16 PIE_MAX_DOWN=1
// pie:instantiate conv_resample_max_down_f32 PIE_MAX_DOWN=1 PIE_ACT_F32=1
// pie:instantiate conv_resample_bilinear_bf16 PIE_BILINEAR=1
// pie:instantiate conv_resample_bilinear_f32 PIE_BILINEAR=1 PIE_ACT_F32=1
// pie:instantiate conv_resample_upsample_flat_bf16 PIE_UPSAMPLE=1 PIE_FLAT=1
// pie:instantiate conv_resample_shuffle_flat_bf16 PIE_SHUFFLE=1 PIE_FLAT=1
// pie:instantiate conv_resample_unshuffle_flat_bf16 PIE_UNSHUFFLE=1 PIE_FLAT=1
// pie:instantiate conv_resample_avg_down_flat_bf16 PIE_AVG_DOWN=1 PIE_FLAT=1
// pie:instantiate conv_resample_max_down_flat_bf16 PIE_MAX_DOWN=1 PIE_FLAT=1
// pie:instantiate conv_resample_bilinear_flat_bf16 PIE_BILINEAR=1 PIE_FLAT=1
