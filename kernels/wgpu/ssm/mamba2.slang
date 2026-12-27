#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/pool.slang"

// Mamba-2's selective scan: a workgroup a head of a row (or of a request),
// its f32 state `[head_dim = PIE_P][state_dim = 128]` walked a token at a
// time, two lanes a state row, each 64 of its columns in registers. A row of
// `xbc` is `x`, then the groups' `B`, then their `C`; a step's decay is
// `exp(-exp(a_log) dt)`, `dt` a head's softplus. Lands `(C S + D x) *
// silu(z)`.
//
// The default form is one decode step a row (`slots[row]`); `PIE_CHUNKED`
// walks a request's rows of the query CSR `indptr`; `PIE_SNAPS` (with it)
// also lands the state as of up to `PIE_RS_SNAPSHOTS` rows inside it in
// records of their own (`prim/pool.slang`, CONTRACT-BC 16).
//
// `PIE_NORM` is the pass after either: each group of heads of a landed row
// RMS-normed in place and scaled by the weight.

#if defined(PIE_NORM)

#include "prim/reduce.slang"

[[vk::binding(0)]] RWStructuredBuffer<uint> y;
[[vk::binding(1)]] StructuredBuffer<uint> weight;

struct Params {
    int inner;
    int groups;
    float eps;
    uint row0;
};
PIE_PARAMS_FIRED(2, Params, params);

// The grid is (lanes, groups, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint width = uint(params.inner) / uint(params.groups);
    uint from = group.y * width;
    uint row = (PIE_FIRE(row0) + group.z) * uint(params.inner) + from;
    float sum = 0.0;
    for (uint i = 2u * local.x; i < width; i += 2u * uint(PIE_GROUP_X)) {
        uint word = y[(row + i) >> 1];
        float a = bf16_to_f32(word & 0xffffu);
        float b = bf16_to_f32(word >> 16);
        sum += a * a + b * b;
    }
    float inv = rsqrt(pie_workgroup_sum(sum, local.x) / float(width) + params.eps);
    for (uint i = 2u * local.x; i < width; i += 2u * uint(PIE_GROUP_X)) {
        uint word = y[(row + i) >> 1];
        uint w = weight[(from + i) >> 1];
        y[(row + i) >> 1] = pack_bf16(
            bf16_to_f32(word & 0xffffu) * inv * bf16_to_f32(w & 0xffffu),
            bf16_to_f32(word >> 16) * inv * bf16_to_f32(w >> 16));
    }
}

#else

#define M2_N 128
#define M2_PER 64

[[vk::binding(0)]] StructuredBuffer<uint> xbc;
[[vk::binding(1)]] StructuredBuffer<uint> dt;
[[vk::binding(2)]] StructuredBuffer<uint> z;
[[vk::binding(3)]] StructuredBuffer<float> a_log;
[[vk::binding(4)]] StructuredBuffer<float> dt_bias;
[[vk::binding(5)]] StructuredBuffer<float> skip_d;
[[vk::binding(6)]] StructuredBuffer<uint> slots;
[[vk::binding(7)]] RWStructuredBuffer<uint> y;
#if defined(PIE_CHUNKED)
[[vk::binding(8)]] StructuredBuffer<int> indptr;
#if defined(PIE_SNAPS)
[[vk::binding(9)]] StructuredBuffer<int> pie_snaps;
#define SEGMENTS_AT 10
#else
#define SEGMENTS_AT 9
#endif
#else
#define SEGMENTS_AT 8
#endif
// The state bank, in the chunk pool's segments (`prim/pool.slang`).
PIE_POOL_SEGMENTS(RWStructuredBuffer, float, SEGMENTS_AT)

struct Params {
    uint seg_words;
    uint state_origin;
    uint slot_stride;
    uint pieces;
    uint piece_first;
    uint piece_atoms;
    int heads;
    int groups;
    // The fire row a window's row 0 is: the planes and the slots table are
    // the fire's whole, bound once whatever window a fire cuts.
    uint row0;
#if defined(PIE_CHUNKED)
    // The window's CSR lies at int `indptr_at` of the fire's packed windows
    // table, which is bound whole.
    int indptr_at;
#endif
#if defined(PIE_SNAPS)
    int snap_lane0;
#endif
};
PIE_PARAMS_FIRED(SEGMENTS_AT + 4, Params, params);
PIE_POOL_READ(float, params.seg_words)
PIE_STATE_PIECES
#if defined(PIE_SNAPS)
PIE_STATE_SNAPSHOTS

// The row into the lane that snapshot `n` lands at, `-1` past its last.
int snap_next(int snap, uint n) {
    int row = pie_snap_row(snap, n);
    return row > 0 ? row : -1;
}
#endif

groupshared float m2_b[M2_N];
groupshared float m2_c[M2_N];
groupshared float m2_part[PIE_GROUP_X];
groupshared int m2_lo;
groupshared int m2_hi;

static float st[M2_PER];

// A lane's run of a state row lies in one slot, so in one segment.
void cells_load(uint cell) {
    uint seg, at;
    pie_pool_find(params.state_origin + cell, seg, at);
#define M2_LOAD(buf_) \
    for (uint i = 0; i < M2_PER; i++) { \
        st[i] = buf_[at + i]; \
    }
    PIE_POOL_BRANCH(seg, M2_LOAD)
}

void cells_store(uint cell) {
    uint seg, at;
    pie_pool_find(params.state_origin + cell, seg, at);
#define M2_STORE(buf_) \
    for (uint i = 0; i < M2_PER; i++) { \
        buf_[at + i] = st[i]; \
    }
    PIE_POOL_BRANCH(seg, M2_STORE)
}

// Channel `e` of row `row`'s output, its state's reading `cs`.
float landed(uint row, uint e, float cs, float skip) {
    uint inner = uint(params.heads) * uint(PIE_P);
    float x = bf16_at(xbc, row * (inner + 2u * uint(params.groups) * M2_N) + e);
    float gate = bf16_at(z, row * inner + e);
    return (cs + skip * x) * (gate / (1.0 + exp(-gate)));
}

// The grid is (lanes, heads, rows or requests).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint tid = local.x;
    uint p = tid >> 1;
    uint q = tid & 1u;
    uint h = group.y;
    uint r = group.z;
    uint row0 = PIE_FIRE(row0);
    if (tid == 0u) {
#if defined(PIE_CHUNKED)
        m2_lo = indptr[uint(PIE_FIRE(indptr_at)) + r];
        m2_hi = indptr[uint(PIE_FIRE(indptr_at)) + r + 1u];
#else
        // A padding row holds no record: it steps nothing.
        m2_lo = int(r);
        m2_hi = pie_state_none(row0 + r) ? int(r) : int(r) + 1;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: they bound the loop of barriers below.
    int lo = workgroupUniformLoad(m2_lo);
    int hi = workgroupUniformLoad(m2_hi);
    if (hi <= lo) {
        return;
    }
    uint heads = uint(params.heads);
    uint inner = heads * uint(PIE_P);
    uint width = inner + 2u * uint(params.groups) * M2_N;
    uint g = h / (heads / uint(params.groups));
    uint cell = p * M2_N + q * M2_PER;
    uint bank = pie_state_atom(row0 + uint(lo), h, uint(PIE_P) * M2_N) + cell;
    cells_load(bank);
    float neg_a = -exp(a_log[h]);
    float bias = dt_bias[h];
    float skip = skip_d[h];
#if defined(PIE_SNAPS)
    int snap = pie_snap_lane(r);
    uint snapped = 0u;
    int snap_at = snap_next(snap, 0u);
#endif
    for (int t = lo; t < hi; t++) {
        uint row = row0 + uint(t);
        for (uint i = tid; i < M2_N; i += uint(PIE_GROUP_X)) {
            m2_b[i] = bf16_at(xbc, row * width + inner + g * M2_N + i);
            m2_c[i] = bf16_at(xbc, row * width + inner + (uint(params.groups) + g) * M2_N + i);
        }
        GroupMemoryBarrierWithGroupSync();
        float raw = bf16_at(dt, row * heads + h) + bias;
        float step = raw > 20.0 ? raw : log(1.0 + exp(raw));
        float decay = exp(neg_a * step);
        float dx = step * bf16_at(xbc, row * width + h * uint(PIE_P) + p);
        float acc = 0.0;
        for (uint i = 0; i < M2_PER; i++) {
            uint n = q * M2_PER + i;
            st[i] = st[i] * decay + dx * m2_b[n];
            acc += st[i] * m2_c[n];
        }
        m2_part[tid] = acc;
        GroupMemoryBarrierWithGroupSync();
        // Two channels, one bf16 word, a lane in four.
        if ((tid & 3u) == 0u) {
            uint e = h * uint(PIE_P) + p;
            y[(row * inner + e) >> 1] = pack_bf16(
                landed(row, e, m2_part[tid] + m2_part[tid + 1u], skip),
                landed(row, e + 1u, m2_part[tid + 2u] + m2_part[tid + 3u], skip));
        }
#if defined(PIE_SNAPS)
        if (t - lo + 1 == snap_at) {
            cells_store(pie_snap_atom(uint(snap), snapped, h, uint(PIE_P) * M2_N) + cell);
            snapped++;
            snap_at = snap_next(snap, snapped);
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }
    cells_store(bank);
}

#endif

// pie:instantiate ssm_mamba2_p64_bf16 PIE_P=64 PIE_GROUP_X=128
// pie:instantiate ssm_mamba2_p80_bf16 PIE_P=80 PIE_GROUP_X=160
// pie:instantiate ssm_mamba2_p64_chunked_bf16 PIE_P=64 PIE_GROUP_X=128 PIE_CHUNKED=1
// pie:instantiate ssm_mamba2_p80_chunked_bf16 PIE_P=80 PIE_GROUP_X=160 PIE_CHUNKED=1
// pie:instantiate ssm_mamba2_p64_chunked_snap_bf16 PIE_P=64 PIE_GROUP_X=128 PIE_CHUNKED=1 PIE_SNAPS=1
// pie:instantiate ssm_mamba2_p80_chunked_snap_bf16 PIE_P=80 PIE_GROUP_X=160 PIE_CHUNKED=1 PIE_SNAPS=1
// pie:instantiate ssm_mamba2_norm_bf16 PIE_NORM=1 PIE_GROUP_X=128
