#include "prim/bf16.slang"
#include "prim/params.slang"
#if defined(PIE_BF16_MATRIX)
#include "prim/shuffle.slang"
#endif

// Dense attention over segments, tiled: 32 query rows of one head a workgroup, four
// lanes a row each holding a quarter of the head, keys streamed four at a
// time through workgroup memory. Query row `r` of segment `s` attends keys
// `kv_seg(s)..kv_seg(s + 1)` (its own segment's where `self_kv`); with `PIE_CUSTOM`, only where bit
// `qo * kv_len + kv` (each within the segment) of `mask_bits`, from byte
// `mask_indptr[s]`, is set. bf16 rows; a lane's quarter is an even number of
// columns, so it lands whole words. A row of no segment is another lane's,
// whose memory this may be: unwritten. A row whose segment has no keys
// lands zero.

#ifndef PIE_D
#error "attn/dense_tiled.slang is compiled at a head width: -DPIE_D"
#endif
#define PIE_BQ 32
#define PIE_PARTS 4
#define PIE_BKEY 4
#define PIE_THREADS (PIE_BQ * PIE_PARTS)
#define PIE_DPT (PIE_D / PIE_PARTS)

#if defined(PIE_BF16_MATRIX)
#define PIE_WORDS uint4
#else
#define PIE_WORDS uint
#endif
[[vk::binding(0)]] StructuredBuffer<PIE_WORDS> q;
[[vk::binding(1)]] StructuredBuffer<PIE_WORDS> k;
[[vk::binding(2)]] StructuredBuffer<PIE_WORDS> v;
[[vk::binding(3)]] RWStructuredBuffer<PIE_WORDS> o;
[[vk::binding(4)]] StructuredBuffer<int> segments;
[[vk::binding(5)]] StructuredBuffer<int> kv_segments;
#ifdef PIE_CUSTOM
[[vk::binding(6)]] StructuredBuffer<uint> mask_bits;
[[vk::binding(7)]] StructuredBuffer<int> mask_indptr;
#define PIE_PARAMS_AT 8
#else
#define PIE_PARAMS_AT 6
#endif

struct Params {
    int num_segments;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    float sm_scale;
    // The key CSR is the query's (self-attention): `kv_segments` is a stand-in.
    int self_kv;
    // The row `segments` counts the launch's first at.
    int seg_base;
    // The launch answers rows `row0` on, `rows` of them, by the boundaries
    // from `seg0` on: every operand is bound whole.
    uint row0;
    uint rows;
    uint seg0;
};
PIE_PARAMS_FIRED(PIE_PARAMS_AT, Params, params);

// Boundary `i` of the query CSR, as a row of `q`.
int q_seg(uint i) {
    return segments[PIE_FIRE(seg0) + i] - PIE_FIRE(seg_base) + int(PIE_FIRE(row0));
}

// Boundary `i` of the key CSR.
int kv_seg(uint i) {
    return params.self_kv != 0 ? q_seg(i) : kv_segments[i];
}

// (none for a row past the launch's, whose tile may hold another window's)
int segment_of(int row) {
    if (row >= int(PIE_FIRE(row0) + PIE_FIRE(rows)) || row < q_seg(0u) || row >= q_seg(uint(PIE_FIRE(num_segments)))) {
        return -1;
    }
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
    return lo;
}

#ifdef PIE_CUSTOM
bool mask_keeps(int seg, int row, int j) {
    uint qo = uint(row - q_seg(uint(seg)));
    uint kv = uint(j - kv_seg(uint(seg)));
    uint kv_len = uint(kv_seg(uint(seg) + 1u) - kv_seg(uint(seg)));
    uint bit = uint(mask_indptr[uint(seg)]) * 8u + qo * kv_len + kv;
    return ((mask_bits[bit >> 5u] >> (bit & 31u)) & 1u) != 0u;
}
#endif

#if defined(PIE_BF16_MATRIX)

// Cooperative matrices of bf16, every sum in f32: a workgroup answers 32
// query rows of one head, `CM_KEYS` keys a round. Its rows, and a round's
// keys and then values, lie in workgroup memory, copied whole words; each
// subgroup scores 16 rows against half the round's keys, and sums the
// values of its rows over half the head. Between the two each score is
// weighed, `exp(score - base)`, in two bf16 parts: one alone keeps 8 bits,
// and a row whose few large weights cancel shows it. A row's base is the top score of
// its first round, and stands while no later one climbs `CM_CLIMB` past
// it: bf16 has f32's range, so a weight that far over one is held as well
// as one under it.
//
// A tile's segments are answered one after another, each by sums of its own
// that its rows alone land, and its rounds start at its own first key,
// whatever shares its tile.

using namespace linalg;
typealias MatA = CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatAcc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

#define CM_KEYS 64u
// A head's row in 128-bit words.
#define CM_D8 (uint(PIE_D) / 8u)
// The tiles of keys, and of the head, a subgroup sums.
#define CM_KT (CM_KEYS / 32u)
#define CM_DT (uint(PIE_D) / 32u)
#define CM_PART (CM_KEYS / 4u)
#define CM_CLIMB 40.0
#define CM_LOW -3.0e38

// (A matrix is loaded from and stored to 16 byte boundaries, which an array
// keeps by its elements alone.)
groupshared uint4 rows_[32u * CM_D8];
groupshared uint4 keys_[CM_KEYS * CM_D8];
groupshared float4 scores[32u * CM_KEYS / 4u];
groupshared uint4 weights[32u * CM_KEYS / 8u];
groupshared uint4 rests[32u * CM_KEYS / 8u];
groupshared float eases[32];
groupshared int2 spans[4];

// A round's rows of `plane` from `t`, those before `hi`.
void fill(StructuredBuffer<uint4> plane, uint flat, int t, int hi, uint stride, uint col) {
    [ForceUnroll] for (uint i = 0u; i < CM_KEYS * CM_D8 / 128u; i++) {
        uint e = flat + i * 128u;
        int j = t + int(e / CM_D8);
        keys_[e] = j < hi ? plane[uint(j) * stride + col + e % CM_D8] : uint4(0u);
    }
}

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint head = group.x;
    uint lane = local.x;
    uint sg = local.y;
    uint flat = lane + 32u * sg;
    uint q_stride = uint(params.num_q_heads) * CM_D8;
    uint k_stride = uint(params.num_kv_heads) * CM_D8;
    uint q_col = head * CM_D8;
    uint k_col = head / uint(params.num_q_heads / params.num_kv_heads) * CM_D8;

    // Four lanes a row weigh its scores.
    uint r = flat >> 2u;
    uint part = flat & 3u;
    int row = int(PIE_FIRE(row0) + group.y * 32u + r);
    int seg = segment_of(row);
    int2 reach = int2(WaveActiveMin(seg < 0 ? 0x7fffffff : seg), WaveActiveMax(seg));
    if (lane == 0u) {
        spans[sg] = reach;
    }
    [ForceUnroll] for (uint i = 0u; i < 32u * CM_D8 / 128u; i++) {
        uint e = flat + i * 128u;
        // A row of no segment may be past the plane's last.
        int at = int(PIE_FIRE(row0) + group.y * 32u + e / CM_D8);
        rows_[e] = segment_of(at) < 0 ? uint4(0u) : q[uint(at) * q_stride + q_col + e % CM_D8];
    }
    GroupMemoryBarrierWithGroupSync();
    int seg_lo = min(min(spans[0].x, spans[1].x), min(spans[2].x, spans[3].x));
    int seg_hi = max(max(spans[0].y, spans[1].y), max(spans[2].y, spans[3].y));

    // The subgroup's 16 rows, and which half of a round's keys it scores and
    // of the head it sums.
    uint tile = sg >> 1u;
    uint half_ = sg & 1u;
    for (int at = seg_lo; at <= seg_hi; at++) {
        bool live = seg == at;
        int lo = kv_seg(uint(at));
        int hi = kv_seg(uint(at + 1));
        MatAcc sum[CM_DT];
        [ForceUnroll] for (uint d = 0u; d < CM_DT; d++) {
            sum[d] = MatAcc(0.0);
        }
        float base = CM_LOW;
        float total = 0.0;
        for (int t = lo; t < hi; t += int(CM_KEYS)) {
            GroupMemoryBarrierWithGroupSync();
            fill(k, flat, t, hi, k_stride, k_col);
            GroupMemoryBarrierWithGroupSync();
            {
                MatAcc s[CM_KT];
                [ForceUnroll] for (uint c = 0u; c < CM_KT; c++) {
                    s[c] = MatAcc(0.0);
                }
                [ForceUnroll] for (uint d = 0u; d < CM_D8; d += 2u) {
                    MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(rows_, tile * 16u * CM_D8 + d, CM_D8);
                    [ForceUnroll] for (uint c = 0u; c < CM_KT; c++) {
                        MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(
                            keys_, (half_ * CM_KT + c) * 16u * CM_D8 + d, CM_D8);
                        s[c] = coopMatMulAdd<float, false>(a, b, s[c]);
                    }
                }
                [ForceUnroll] for (uint c = 0u; c < CM_KT; c++) {
                    s[c].Store<CoopMatMatrixLayout.RowMajor>(
                        scores, tile * 4u * CM_KEYS + (half_ * CM_KT + c) * 4u, CM_KEYS / 4u);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            float mine[CM_PART];
            float top = CM_LOW;
            [ForceUnroll] for (uint i = 0u; i < CM_PART; i++) {
                uint e = part * CM_PART + i;
                int j = t + int(e);
                bool in_ = live && j < hi;
#ifdef PIE_CUSTOM
                if (in_) {
                    in_ = mask_keeps(seg, row, j);
                }
#endif
                mine[i] = in_ ? scores[(r * CM_KEYS + e) / 4u][e % 4u] * params.sm_scale : CM_LOW;
                top = max(top, mine[i]);
            }
            top = max(top, pie_shuffle_xor(top, 1u));
            top = max(top, pie_shuffle_xor(top, 2u));
            float ease = 1.0;
            if (base == CM_LOW) {
                base = top;
            } else if (top > base + CM_CLIMB) {
                ease = exp(base - top);
                base = top;
                total *= ease;
            }
            if (part == 0u) {
                eases[r] = ease;
            }
            [ForceUnroll] for (uint i = 0u; i < CM_PART; i += 2u) {
                float2 w = float2(mine[i] > CM_LOW ? exp(mine[i] - base) : 0.0,
                                  mine[i + 1u] > CM_LOW ? exp(mine[i + 1u] - base) : 0.0);
                uint at = (r * CM_KEYS + part * CM_PART + i) >> 1u;
                uint pair = pack_bf16(w.x, w.y);
                float2 held = float2(bf16_to_f32(pair & 0xffffu), bf16_to_f32(pair >> 16u));
                weights[at / 4u][at % 4u] = pair;
                uint rest = pack_bf16(w.x - held.x, w.y - held.y);
                rests[at / 4u][at % 4u] = rest;
                held += float2(bf16_to_f32(rest & 0xffffu), bf16_to_f32(rest >> 16u));
                // The weights as they are read back: a row's divide by their own sum.
                total += held.x + held.y;
            }
            fill(v, flat, t, hi, k_stride, k_col);
            GroupMemoryBarrierWithGroupSync();

            float mine_ease = eases[tile * 16u + (lane >> 1u)];
            if (WaveActiveMin(mine_ease) < 1.0) {
                [ForceUnroll] for (uint d = 0u; d < CM_DT; d++) {
                    sum[d].Store<CoopMatMatrixLayout.RowMajor>(scores, sg * 64u, 4u);
                    GroupMemoryBarrierWithWaveSync();
                    [ForceUnroll] for (uint i = 0u; i < 2u; i++) {
                        scores[sg * 64u + lane * 2u + i] *= mine_ease;
                    }
                    GroupMemoryBarrierWithWaveSync();
                    sum[d] = MatAcc.Load<CoopMatMatrixLayout.RowMajor>(scores, sg * 64u, 4u);
                    GroupMemoryBarrierWithWaveSync();
                }
            }
            [ForceUnroll] for (uint c = 0u; c < CM_KEYS / 16u; c++) {
                MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(
                    weights, tile * 2u * CM_KEYS + c * 2u, CM_KEYS / 8u);
                MatA a_rest = MatA.Load<CoopMatMatrixLayout.RowMajor>(
                    rests, tile * 2u * CM_KEYS + c * 2u, CM_KEYS / 8u);
                [ForceUnroll] for (uint d = 0u; d < CM_DT; d++) {
                    MatB b = MatB.Load<CoopMatMatrixLayout.RowMajor>(
                        keys_, c * 16u * CM_D8 + (half_ * CM_DT + d) * 2u, CM_D8);
                    sum[d] = coopMatMulAdd<float, false>(a, b, sum[d]);
                    sum[d] = coopMatMulAdd<float, false>(a_rest, b, sum[d]);
                }
            }
        }

        total += pie_shuffle_xor(total, 1u);
        total += pie_shuffle_xor(total, 2u);
        if (part == 0u) {
            // A row of another segment, or of none, is not written.
            eases[r] = !live ? -1.0 : total > 0.0 ? 1.0 / total : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        float inv = eases[tile * 16u + (lane >> 1u)];
        uint out_row = PIE_FIRE(row0) + group.y * 32u + tile * 16u + (lane >> 1u);
        [ForceUnroll] for (uint d = 0u; d < CM_DT; d++) {
            GroupMemoryBarrierWithWaveSync();
            sum[d].Store<CoopMatMatrixLayout.RowMajor>(scores, sg * 64u, 4u);
            GroupMemoryBarrierWithWaveSync();
            if (inv >= 0.0) {
                uint4 words;
                [ForceUnroll] for (uint i = 0u; i < 2u; i++) {
                    float4 four = scores[sg * 64u + lane * 2u + i] * inv;
                    words[2u * i] = pack_bf16(four.x, four.y);
                    words[2u * i + 1u] = pack_bf16(four.z, four.w);
                }
                o[out_row * q_stride + q_col + (half_ * CM_DT + d) * 2u + (lane & 1u)] = words;
            }
        }
        if (at < seg_hi) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

#else

groupshared float kt[PIE_BKEY * PIE_D];
groupshared float vt[PIE_BKEY * PIE_D];
groupshared float partial[PIE_BQ * PIE_BKEY * PIE_PARTS];
groupshared int2 spans[PIE_BQ];
groupshared int segs[PIE_BQ];
groupshared int tile_lo;
groupshared int tile_hi;

[shader("compute")]
[numthreads(PIE_THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint head = group.x;
    uint tid = local.x;
    uint qi = tid / uint(PIE_PARTS);
    uint part = tid % uint(PIE_PARTS);
    int row = int(PIE_FIRE(row0)) + int(group.y) * PIE_BQ + int(qi);
    uint kv_head = head / uint(params.num_q_heads / params.num_kv_heads);
    uint d0 = part * uint(PIE_DPT);

    if (part == 0u) {
        int seg = segment_of(row);
        segs[qi] = seg;
        spans[qi] = seg < 0 ? int2(0, 0)
                            : int2(kv_seg(uint(seg)), kv_seg(uint(seg + 1)));
    }
    GroupMemoryBarrierWithGroupSync();
    // The keys any row of the tile reads, folded once and read uniformly:
    // they bound the loop of barriers below.
    if (tid == 0u) {
        int lo = 0x7fffffff;
        int hi = 0;
        for (uint i = 0u; i < uint(PIE_BQ); i++) {
            int2 s = spans[i];
            if (s.y > s.x) {
                lo = min(lo, s.x);
                hi = max(hi, s.y);
            }
        }
        tile_lo = lo;
        tile_hi = hi;
    }
    GroupMemoryBarrierWithGroupSync();
    int2 span = spans[qi];
    int seg = segs[qi];
    int lo = workgroupUniformLoad(tile_lo);
    int hi = workgroupUniformLoad(tile_hi);

    bool live = span.y > span.x;
    uint q_row = (uint(max(row, 0)) * uint(params.num_q_heads) + head) * uint(PIE_D);
    float qv[PIE_DPT];
    float acc[PIE_DPT];
    [ForceUnroll] for (uint d = 0u; d < uint(PIE_DPT); d++) {
        qv[d] = live ? bf16_at(q, q_row + d0 + d) * params.sm_scale : 0.0;
        acc[d] = 0.0;
    }
    float m = -3.0e38;
    float l = 0.0;

    for (int t = lo; t < hi; t += PIE_BKEY) {
        GroupMemoryBarrierWithGroupSync();
        for (uint e = tid; e < uint(PIE_BKEY * PIE_D); e += uint(PIE_THREADS)) {
            int j = t + int(e / uint(PIE_D));
            uint d = e % uint(PIE_D);
            bool in_ = j < hi;
            uint at = (uint(in_ ? j : 0) * uint(params.num_kv_heads) + kv_head) * uint(PIE_D) + d;
            kt[e] = in_ ? bf16_at(k, at) : 0.0;
            vt[e] = in_ ? bf16_at(v, at) : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint jj = 0u; jj < uint(PIE_BKEY); jj++) {
            float dot = 0.0;
            [ForceUnroll] for (uint d = 0u; d < uint(PIE_DPT); d++) {
                dot += qv[d] * kt[jj * uint(PIE_D) + d0 + d];
            }
            partial[(qi * uint(PIE_BKEY) + jj) * uint(PIE_PARTS) + part] = dot;
        }
        GroupMemoryBarrierWithGroupSync();
        float s[PIE_BKEY];
        float top = m;
        [ForceUnroll] for (uint jj = 0u; jj < uint(PIE_BKEY); jj++) {
            int j = t + int(jj);
            uint at = (qi * uint(PIE_BKEY) + jj) * uint(PIE_PARTS);
            float sum = partial[at] + partial[at + 1u] + partial[at + 2u] + partial[at + 3u];
            bool in_ = live && j >= span.x && j < span.y;
#ifdef PIE_CUSTOM
            if (in_) {
                in_ = mask_keeps(seg, row, j);
            }
#endif
            s[jj] = in_ ? sum : -3.0e38;
            top = max(top, s[jj]);
        }
        // A row with no live key in this block skips it without leaving
        // the loop body: every lane reaches the next block's barriers.
        if (top > -3.0e38) {
            float rescale = exp(m - top);
            l *= rescale;
            [ForceUnroll] for (uint d = 0u; d < uint(PIE_DPT); d++) {
                acc[d] *= rescale;
            }
            [ForceUnroll] for (uint jj = 0u; jj < uint(PIE_BKEY); jj++) {
                if (s[jj] > -3.0e38) {
                    float p = exp(s[jj] - top);
                    l += p;
                    [ForceUnroll] for (uint d = 0u; d < uint(PIE_DPT); d++) {
                        acc[d] += p * vt[jj * uint(PIE_D) + d0 + d];
                    }
                }
            }
            m = top;
        }
    }

    if (seg < 0) {
        return;
    }
    float inv = l > 0.0 ? 1.0 / l : 0.0;
    [ForceUnroll] for (uint d = 0u; d < uint(PIE_DPT); d += 2u) {
        o[(q_row + d0 + d) >> 1] = pack_bf16(acc[d] * inv, acc[d + 1u] * inv);
    }
}

#endif

// pie:instantiate attn_dense_tiled_ragged_bf16_d_64 PIE_D=64
// pie:instantiate attn_dense_tiled_ragged_bf16_d_72 PIE_D=72
// pie:instantiate attn_dense_tiled_ragged_bf16_d_80 PIE_D=80
// pie:instantiate attn_dense_tiled_ragged_bf16_d_96 PIE_D=96
// pie:instantiate attn_dense_tiled_ragged_bf16_d_128 PIE_D=128
// pie:instantiate attn_dense_tiled_ragged_custom_bf16_d_64 PIE_D=64 PIE_CUSTOM=1
// pie:instantiate attn_dense_tiled_ragged_custom_bf16_d_128 PIE_D=128 PIE_CUSTOM=1
// pie:instantiate attn_dense_tiled_ragged_bf16_d_64 PIE_D=64 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate attn_dense_tiled_ragged_bf16_d_128 PIE_D=128 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate attn_dense_tiled_ragged_custom_bf16_d_64 PIE_D=64 PIE_CUSTOM=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate attn_dense_tiled_ragged_custom_bf16_d_128 PIE_D=128 PIE_CUSTOM=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
