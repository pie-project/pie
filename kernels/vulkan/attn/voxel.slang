#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/params.slang"

// Attention over a clip's voxels, one head the whole channel row: a
// workgroup a query row, four 32-lane strips walking the keys of its
// segment (the clip, or its run of `seg_frames` frames) four at a time, each
// strip with its own running max and sum, folded at the end. A lane holds
// `PIE_C_MAX / 32` channels of its strip's accumulator; the answer lands a
// pair of channels (one bf16 word) a lane, so `channels` is even and at most
// `PIE_C_MAX`, in rounds of the `PIE_FOLD` channels the strips share at once.
// A row no clip holds is another lane's: unwritten.

#define STRIPS 4
#define LANES 32
#define THREADS (STRIPS * LANES)
#define VPT (PIE_C_MAX / LANES)
#if PIE_C_MAX > 1024 || (defined(PIE_WGSL) && PIE_C_MAX > 512)
// WGSL's workgroup memory (16 KiB by default) holds four 1024-wide strips of
// accumulators but not the query beside them; four of 1536 take near all of
// the 32 KiB many devices hold.
#define PIE_FOLD 512
#else
#define PIE_FOLD PIE_C_MAX
#endif

[[vk::binding(0)]] StructuredBuffer<uint> q;
#if defined(PIE_VOXEL_SELF)
// Self-attention over one view (`q`, `k` and `v` one value): read through
// its one binding, where a host refuses two views of a buffer that overlap.
#define k q
#define v q
#else
[[vk::binding(1)]] StructuredBuffer<uint> k;
[[vk::binding(2)]] StructuredBuffer<uint> v;
#endif
[[vk::binding(3)]] RWStructuredBuffer<uint> y;
[[vk::binding(4)]] StructuredBuffer<int> grid;

struct Params {
    uint channels;
    uint clips;
    int seg_frames;
    float sm_scale;
    uint rows;
    uint row_span;
    // The rectangles' row 0 in `grid`'s fire-wide rows (a segmented fire's window starts later).
    int base;
    // The first element of the window's in each plane, bound whole.
    uint q0;
    uint k0;
    uint v0;
    uint y0;
    uint grid0;
};
PIE_PARAMS_FIRED(5, Params, params);

groupshared float voxel_q[PIE_C_MAX];
groupshared float voxel_fold[STRIPS][LANES];
groupshared float voxel_acc[STRIPS * PIE_FOLD];
groupshared float voxel_m[STRIPS];
groupshared float voxel_l[STRIPS];
groupshared int voxel_begin;
groupshared int voxel_end;

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    int row = int(clip_row(group, PIE_FIRE(row_span)));
    if (uint(row) >= PIE_FIRE(rows)) {
        return;
    }
    int tid = int(local.x);
    int strip = tid / LANES;
    int lane = tid % LANES;
    uint c = params.channels;

    if (tid == 0) {
        Clip g;
        int l = clip_from(grid, int(PIE_FIRE(grid0) / 4u), int(PIE_FIRE(clips)), row + PIE_FIRE(base), g);
        int begin = 0;
        int end = 0;
        if (l >= 0) {
            g.off -= PIE_FIRE(base);
            segment_of(g, row - g.off, params.seg_frames, begin, end);
        }
        voxel_begin = begin;
        voxel_end = end;
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: WGSL lets a barrier follow only workgroup-uniform
    // control flow, and the segment bounds the key loop.
    int begin = workgroupUniformLoad(voxel_begin);
    int end = workgroupUniformLoad(voxel_end);

    uint out_row = uint(row) * c;
    if (end <= begin) {
        return;
    }
    for (uint i = uint(tid); i < c; i += THREADS) {
        voxel_q[i] = bf16_at(q, PIE_FIRE(q0) + out_row + i);
    }
    GroupMemoryBarrierWithGroupSync();

    float acc[VPT];
    for (int u = 0; u < VPT; u++) {
        acc[u] = 0.0;
    }
    float running_max = -3.0e38;
    float running_sum = 0.0;

    int steps = (end - begin + STRIPS - 1) / STRIPS;
    for (int n = 0; n < steps; n++) {
        int j = begin + n * STRIPS + strip;
        bool live = j < end;
        uint kv_row = live ? uint(j) * c : 0u;
        float dot = 0.0;
        if (live) {
            for (int u = 0; u < VPT; u++) {
                uint i = uint(lane + u * LANES);
                if (i < c) {
                    dot += voxel_q[i] * bf16_at(k, PIE_FIRE(k0) + kv_row + i);
                }
            }
        }
        voxel_fold[strip][lane] = dot;
        GroupMemoryBarrierWithGroupSync();
        for (int half_ = LANES >> 1; half_ > 0; half_ >>= 1) {
            if (lane < half_) {
                voxel_fold[strip][lane] += voxel_fold[strip][lane + half_];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        dot = voxel_fold[strip][0];
        GroupMemoryBarrierWithGroupSync();
        if (live) {
            float score = dot * params.sm_scale;
            float widened = max(running_max, score);
            float rescale = exp(running_max - widened);
            float weight = exp(score - widened);
            for (int u = 0; u < VPT; u++) {
                uint i = uint(lane + u * LANES);
                if (i < c) {
                    acc[u] = acc[u] * rescale + weight * bf16_at(v, PIE_FIRE(v0) + kv_row + i);
                }
            }
            running_sum = running_sum * rescale + weight;
            running_max = widened;
        }
    }

    if (lane == 0) {
        voxel_m[strip] = running_max;
        voxel_l[strip] = running_sum;
    }
    for (int from = 0; from < PIE_C_MAX; from += PIE_FOLD) {
        for (int u = 0; u < PIE_FOLD / LANES; u++) {
            uint i = uint(from + lane + u * LANES);
            if (i < c) {
                voxel_acc[strip * PIE_FOLD + lane + u * LANES] = acc[from / LANES + u];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        float folded_max = -3.0e38;
        for (int s = 0; s < STRIPS; s++) {
            folded_max = max(folded_max, voxel_m[s]);
        }
        float denominator = 0.0;
        for (int s = 0; s < STRIPS; s++) {
            denominator += voxel_l[s] * exp(voxel_m[s] - folded_max);
        }
        float inv = denominator > 0.0 ? 1.0 / denominator : 0.0;
        uint end_ = min(c, uint(from + PIE_FOLD));
        for (uint i = uint(from) + 2u * uint(tid); i < end_; i += 2u * THREADS) {
            float2 sum = float2(0.0);
            int at = int(i) - from;
            for (int s = 0; s < STRIPS; s++) {
                float scale = exp(voxel_m[s] - folded_max);
                sum += float2(voxel_acc[s * PIE_FOLD + at], voxel_acc[s * PIE_FOLD + at + 1]) * scale;
            }
            y[(PIE_FIRE(y0) + out_row + i) >> 1] = pack_bf16(sum.x * inv, sum.y * inv);
        }
#if PIE_FOLD < PIE_C_MAX
        // The next round writes what this one reads.
        GroupMemoryBarrierWithGroupSync();
#endif
    }
}

// pie:instantiate attn_voxel_bf16_c_256 PIE_C_MAX=256
// pie:instantiate attn_voxel_bf16_c_512 PIE_C_MAX=512
// pie:instantiate attn_voxel_bf16_c_1024 PIE_C_MAX=1024
// pie:instantiate attn_voxel_bf16_c_1536 PIE_C_MAX=1536
// The self forms, for the tab (`Encode::binds_overlap` false there).
// pie:instantiate attn_voxel_self_bf16_c_256 PIE_C_MAX=256 PIE_VOXEL_SELF=1 PIE_TARGET=wgsl
// pie:instantiate attn_voxel_self_bf16_c_512 PIE_C_MAX=512 PIE_VOXEL_SELF=1 PIE_TARGET=wgsl
// pie:instantiate attn_voxel_self_bf16_c_1024 PIE_C_MAX=1024 PIE_VOXEL_SELF=1 PIE_TARGET=wgsl
// pie:instantiate attn_voxel_self_bf16_c_1536 PIE_C_MAX=1536 PIE_VOXEL_SELF=1 PIE_TARGET=wgsl
