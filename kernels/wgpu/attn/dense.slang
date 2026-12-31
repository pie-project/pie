#include "prim/pair.slang"
#include "prim/params.slang"

// Dense attention over segments, one workgroup a (query head, row): the row
// attends every key of its segment, bidirectionally. The segment is the
// row's own (`segments`, a patch window's images) or, with `PIE_RAGGED`, the
// keys `kv_segments` names for it. With `PIE_CUSTOM` too, segment `s`'s
// (query, key) pair `(qo, kv)` (each within the segment) is kept where bit
// `qo * kv_len + kv` of `mask_bits`, from byte `mask_indptr[s]`, is set; with
// `PIE_BIASED`, a pair's scaled score adds `bias[head, kv - qo + max_len - 1]`
// (clamped to its row), times `gate[row, head]` where `gated`. Four strips of 32 lanes walk the keys,
// each keeping an online softmax; the strips fold at the end. Rows are
// `PIE_ACT` (bf16, or f32); a lane lands two head columns. No subgroup
// operation: the dot products reduce through workgroup memory. A row of no
// segment is another lane's, whose memory this may be: unwritten. A row
// whose segment has no keys lands zero.

#ifndef PIE_HEAD_DIM_MAX
#error "attn/dense.slang is compiled at a head width bound: -DPIE_HEAD_DIM_MAX"
#endif
#define PIE_STRIPS 4
#define PIE_LANES 32
#define PIE_THREADS (PIE_STRIPS * PIE_LANES)
#define PIE_VPT (PIE_HEAD_DIM_MAX / PIE_LANES)

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> q;
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> k;
[[vk::binding(2)]] StructuredBuffer<PIE_ACT> v;
[[vk::binding(3)]] RWStructuredBuffer<PIE_ACT> o;
[[vk::binding(4)]] StructuredBuffer<int> segments;
#ifdef PIE_RAGGED
[[vk::binding(5)]] StructuredBuffer<int> kv_segments;
#ifdef PIE_CUSTOM
[[vk::binding(6)]] StructuredBuffer<uint> mask_bits;
[[vk::binding(7)]] StructuredBuffer<int> mask_indptr;
#define PIE_PARAMS_AT 8
#elif defined(PIE_BIASED)
[[vk::binding(6)]] StructuredBuffer<float> bias;
[[vk::binding(7)]] StructuredBuffer<float> gate;
#define PIE_PARAMS_AT 8
#else
#define PIE_PARAMS_AT 6
#endif
#else
#define PIE_PARAMS_AT 5
#endif

struct Params {
    int num_segments;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    float sm_scale;
    // The key CSR is the query's (self-attention): `kv_segments` is a stand-in.
    int self_kv;
    // The row `segments` counts the launch's first at: a fire table counts
    // the fire's rows, an op's its window's.
    int seg_base;
    // The launch answers rows `row0` on, `rows` of them, by the boundaries
    // from `seg0` on: every operand is bound whole.
    uint row0;
    uint rows;
    uint seg0;
#ifdef PIE_BIASED
    int max_len;
    int gated;
#endif
};
PIE_PARAMS_FIRED(PIE_PARAMS_AT, Params, params);

// Boundary `i` of the query CSR, as a row of `q`.
int q_seg(uint i) {
    return segments[PIE_FIRE(seg0) + i] - PIE_FIRE(seg_base) + int(PIE_FIRE(row0));
}

#ifdef PIE_RAGGED
// Boundary `i` of the key CSR.
int kv_seg(uint i) {
    return params.self_kv != 0 ? q_seg(i) : kv_segments[i];
}
#endif

groupshared float dense_q[PIE_HEAD_DIM_MAX];
groupshared float dense_fold[PIE_STRIPS][PIE_LANES];
groupshared float dense_acc[PIE_STRIPS * PIE_HEAD_DIM_MAX];
groupshared float dense_m[PIE_STRIPS];
groupshared float dense_l[PIE_STRIPS];
groupshared int dense_begin;
groupshared int dense_end;
groupshared int dense_segment;

#ifdef PIE_CUSTOM
bool mask_keeps(int seg, int row, int j) {
    uint qo = uint(row - q_seg(uint(seg)));
    uint kv = uint(j - kv_seg(uint(seg)));
    uint kv_len = uint(kv_seg(uint(seg) + 1u) - kv_seg(uint(seg)));
    uint bit = uint(mask_indptr[uint(seg)]) * 8u + qo * kv_len + kv;
    return ((mask_bits[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}
#endif

[shader("compute")]
[numthreads(PIE_THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    int head = int(group.x);
    // (rows past the groups one axis launches ride z; one past the last lies
    // in no segment)
    int row = int(PIE_FIRE(row0) + group.y + group.z * 65535u);
    uint tid = local.x;
    uint strip = tid / uint(PIE_LANES);
    uint lane = tid % uint(PIE_LANES);
    uint head_dim = uint(params.head_dim);

    // The key span of this row's segment, by bisection over the boundaries.
    if (tid == 0u) {
        int begin = -1;
        int end = -1;
        int seg = -1;
        if (row < int(PIE_FIRE(row0) + PIE_FIRE(rows)) && row >= q_seg(0u) && row < q_seg(uint(PIE_FIRE(num_segments)))) {
            int lo = 0;
            int hi = PIE_FIRE(num_segments) - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (q_seg(uint(mid)) <= row) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            seg = lo;
#ifdef PIE_RAGGED
            begin = kv_seg(uint(lo));
            end = kv_seg(uint(lo + 1));
#else
            begin = q_seg(uint(lo));
            end = q_seg(uint(lo + 1));
#endif
        }
        dense_begin = begin;
        dense_end = end;
        dense_segment = seg;
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: WGSL lets a barrier follow only workgroup-uniform
    // control flow, and the span bounds the key loop.
    int begin = workgroupUniformLoad(dense_begin);
    int end = workgroupUniformLoad(dense_end);
    int segment = workgroupUniformLoad(dense_segment);
    if (segment < 0) {
        return;
    }

    uint out_row = (uint(row) * uint(params.num_q_heads) + uint(head)) * head_dim;
    if (end <= begin) {
        for (uint d = 2u * tid; d < head_dim; d += 2u * uint(PIE_THREADS)) {
            pair_put(o, out_row + d, true, float2(0.0, 0.0));
        }
        return;
    }
    for (uint d = tid; d < head_dim; d += uint(PIE_THREADS)) {
        dense_q[d] = act_at(q, out_row + d);
    }
    GroupMemoryBarrierWithGroupSync();

    uint kv_head = uint(head / (params.num_q_heads / params.num_kv_heads));
    float acc[PIE_VPT];
    for (uint u = 0u; u < uint(PIE_VPT); u++) {
        acc[u] = 0.0;
    }
    float running_max = -3.0e38;
    float running_sum = 0.0;

    int steps = (end - begin + PIE_STRIPS - 1) / PIE_STRIPS;
    for (int n = 0; n < steps; n++) {
        int j = begin + n * PIE_STRIPS + int(strip);
        bool live = j < end;
#ifdef PIE_CUSTOM
        if (live) {
            live = mask_keeps(segment, row, j);
        }
#endif
        uint k_row = live ? (uint(j) * uint(params.num_kv_heads) + kv_head) * head_dim : 0u;
        float dot = 0.0;
        if (live) {
            for (uint u = 0u; u < uint(PIE_VPT); u++) {
                uint d = lane + u * uint(PIE_LANES);
                if (d < head_dim) {
                    dot += dense_q[d] * act_at(k, k_row + d);
                }
            }
        }
        dense_fold[strip][lane] = dot;
        GroupMemoryBarrierWithGroupSync();
        for (uint half_ = uint(PIE_LANES) >> 1; half_ > 0u; half_ >>= 1) {
            if (lane < half_) {
                dense_fold[strip][lane] += dense_fold[strip][lane + half_];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        dot = dense_fold[strip][0];
        GroupMemoryBarrierWithGroupSync();
        if (live) {
            float score = dot * params.sm_scale;
#ifdef PIE_BIASED
            int apart = (j - begin) - (row - q_seg(uint(segment)));
            int span = 2 * params.max_len - 1;
            uint bias_at = uint(clamp(apart + params.max_len - 1, 0, span - 1));
            float b = bias[uint(head) * uint(span) + bias_at];
            if (params.gated != 0) {
                b *= gate[uint(row) * uint(params.num_q_heads) + uint(head)];
            }
            score += b;
#endif
            float widened = max(running_max, score);
            float rescale = exp(running_max - widened);
            float weight = exp(score - widened);
            for (uint u = 0u; u < uint(PIE_VPT); u++) {
                uint d = lane + u * uint(PIE_LANES);
                if (d < head_dim) {
                    acc[u] = acc[u] * rescale + weight * act_at(v, k_row + d);
                }
            }
            running_sum = running_sum * rescale + weight;
            running_max = widened;
        }
    }

    if (lane == 0u) {
        dense_m[strip] = running_max;
        dense_l[strip] = running_sum;
    }
    for (uint u = 0u; u < uint(PIE_VPT); u++) {
        uint d = lane + u * uint(PIE_LANES);
        if (d < head_dim) {
            dense_acc[strip * uint(PIE_HEAD_DIM_MAX) + d] = acc[u];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float folded_max = -3.0e38;
    for (uint w = 0u; w < uint(PIE_STRIPS); w++) {
        folded_max = max(folded_max, dense_m[w]);
    }
    float denominator = 0.0;
    for (uint w = 0u; w < uint(PIE_STRIPS); w++) {
        denominator += dense_l[w] * exp(dense_m[w] - folded_max);
    }
    float inv = denominator > 0.0 ? 1.0 / denominator : 0.0;
    for (uint d = 2u * tid; d < head_dim; d += 2u * uint(PIE_THREADS)) {
        float2 sum = float2(0.0, 0.0);
        for (uint w = 0u; w < uint(PIE_STRIPS); w++) {
            float scale = exp(dense_m[w] - folded_max);
            uint at = w * uint(PIE_HEAD_DIM_MAX) + d;
            sum += float2(dense_acc[at], dense_acc[at + 1u]) * scale;
        }
        pair_put(o, out_row + d, true, sum * inv);
    }
}

// pie:instantiate attn_dense_bf16_d_64 PIE_HEAD_DIM_MAX=64
// pie:instantiate attn_dense_bf16_d_128 PIE_HEAD_DIM_MAX=128
// pie:instantiate attn_dense_bf16_d_256 PIE_HEAD_DIM_MAX=256
// pie:instantiate attn_dense_ragged_bf16_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1
// pie:instantiate attn_dense_ragged_bf16_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1
// pie:instantiate attn_dense_ragged_bf16_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1
// pie:instantiate attn_dense_ragged_f32_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_f32_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_f32_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_custom_bf16_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1 PIE_CUSTOM=1
// pie:instantiate attn_dense_ragged_custom_bf16_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1 PIE_CUSTOM=1
// pie:instantiate attn_dense_ragged_custom_bf16_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1 PIE_CUSTOM=1
// pie:instantiate attn_dense_ragged_custom_f32_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1 PIE_CUSTOM=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_custom_f32_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1 PIE_CUSTOM=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_custom_f32_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1 PIE_CUSTOM=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_biased_bf16_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1 PIE_BIASED=1
// pie:instantiate attn_dense_ragged_biased_bf16_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1 PIE_BIASED=1
// pie:instantiate attn_dense_ragged_biased_bf16_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1 PIE_BIASED=1
// pie:instantiate attn_dense_ragged_biased_f32_d_64 PIE_HEAD_DIM_MAX=64 PIE_RAGGED=1 PIE_BIASED=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_biased_f32_d_128 PIE_HEAD_DIM_MAX=128 PIE_RAGGED=1 PIE_BIASED=1 PIE_ACT_F32=1
// pie:instantiate attn_dense_ragged_biased_f32_d_256 PIE_HEAD_DIM_MAX=256 PIE_RAGGED=1 PIE_BIASED=1 PIE_ACT_F32=1
