#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/shuffle.slang"

// Dense attention over segments for WGSL on subgroups of 32, a block of keys a
// round: 32 query rows of one head a workgroup of 128, `PIE_RPL` rows of a
// `PIE_PARTS`th of the head an invocation, its rows' queries and sums in
// registers. A round's `PIE_BKEY` keys and values lie in workgroup memory as
// they are stored, two values a word, each read once and scored against every
// row. A row's columns are `PIE_PARTS` invocations', which add their parts of a
// score by shuffles.
//
// Query row `r` of segment `s` attends keys `kv_seg(s)..kv_seg(s + 1)` (its
// own segment's where `self_kv`). A tile's segments are answered one after
// another, each by rounds counted from its own first key and sums its rows
// alone land: a row comes out the same whatever shares its tile. A row of no
// segment is another lane's, whose memory this may be: unwritten. A row whose
// segment has no keys lands zero.

#ifndef PIE_D
#error "attn/dense_block.slang is compiled at a head width: -DPIE_D"
#endif
#define PIE_BQ 32u
#define PIE_THREADS 128u
#define PIE_RPL 2u
#define PIE_BKEY 16u
#define PIE_PARTS (4u * PIE_RPL)
#define PIE_D4 (uint(PIE_D) / 4u)
#define PIE_DPT4 (PIE_D4 / PIE_PARTS)

[[vk::binding(0)]] StructuredBuffer<uint> q;
[[vk::binding(1)]] StructuredBuffer<uint> k;
[[vk::binding(2)]] StructuredBuffer<uint> v;
[[vk::binding(3)]] RWStructuredBuffer<uint> o;
[[vk::binding(4)]] StructuredBuffer<int> segments;
[[vk::binding(5)]] StructuredBuffer<int> kv_segments;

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
PIE_PARAMS_FIRED(6, Params, params);

int q_seg(uint i) {
    return segments[PIE_FIRE(seg0) + i] - PIE_FIRE(seg_base) + int(PIE_FIRE(row0));
}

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

// Four bf16 values, two a word.
float4 unpack4(uint2 w) {
    return float4(asfloat(w.x << 16), asfloat(w.x & 0xffff0000u), asfloat(w.y << 16), asfloat(w.y & 0xffff0000u));
}

groupshared uint2 keys_[PIE_BKEY * PIE_D4];
groupshared uint2 values_[PIE_BKEY * PIE_D4];
// The tile's segments, then the keys of the one answered.
groupshared int2 bound_;

[shader("compute")]
[Lanes(32)]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint head = group.x;
    uint tid = local.x;
    uint part = tid % PIE_PARTS;
    uint mine0 = (tid / PIE_PARTS) * PIE_RPL;
    int tile0 = int(PIE_FIRE(row0) + group.y * PIE_BQ);
    uint q_heads = uint(params.num_q_heads);
    uint kv_heads = uint(params.num_kv_heads);
    uint kv_head = head / (q_heads / kv_heads);
    uint d0 = part * PIE_DPT4;

    int seg[PIE_RPL];
    float4 qv[PIE_RPL * PIE_DPT4];
    float4 acc[PIE_RPL * PIE_DPT4];
    float top[PIE_RPL];
    float total[PIE_RPL];
    [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
        int row = tile0 + int(mine0 + r);
        seg[r] = segment_of(row);
        uint at = ((uint(max(row, 0)) * q_heads + head) * uint(PIE_D)) >> 1u;
        [ForceUnroll] for (uint d = 0u; d < PIE_DPT4; d++) {
            uint2 w = uint2(0u);
            if (seg[r] >= 0) {
                w = uint2(q[at + 2u * (d0 + d)], q[at + 2u * (d0 + d) + 1u]);
            }
            qv[r * PIE_DPT4 + d] = unpack4(w) * params.sm_scale;
            acc[r * PIE_DPT4 + d] = float4(0.0);
        }
        top[r] = -3.0e38;
        total[r] = 0.0;
    }
    // A tile's rows are in the order of their segments: its first and last of
    // one name them all.
    if (tid == 0u) {
        int2 found = int2(0, -1);
        for (uint i = 0u; i < PIE_BQ; i++) {
            int s = segment_of(tile0 + int(i));
            if (s >= 0) {
                if (found.y < found.x) {
                    found.x = s;
                }
                found.y = s;
            }
        }
        bound_ = found;
    }
    int2 answered = workgroupUniformLoad(bound_);
    for (int at = answered.x; at <= answered.y; at++) {
        if (tid == 0u) {
            bound_ = int2(kv_seg(uint(at)), kv_seg(uint(at) + 1u));
        }
        int2 span = workgroupUniformLoad(bound_);
        for (int t = span.x; t < span.y; t += int(PIE_BKEY)) {
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll] for (uint i = 0u; i < (PIE_BKEY * PIE_D4 + PIE_THREADS - 1u) / PIE_THREADS; i++) {
                uint e = tid + i * PIE_THREADS;
                if (e < PIE_BKEY * PIE_D4) {
                    int j = t + int(e / PIE_D4);
                    uint2 kw = uint2(0u);
                    uint2 vw = uint2(0u);
                    if (j < span.y) {
                        uint from = (((uint(j) * kv_heads + kv_head) * uint(PIE_D)) >> 1u) + 2u * (e % PIE_D4);
                        kw = uint2(k[from], k[from + 1u]);
                        vw = uint2(v[from], v[from + 1u]);
                    }
                    keys_[e] = kw;
                    values_[e] = vw;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            float s[PIE_RPL * PIE_BKEY];
            [ForceUnroll] for (uint jj = 0u; jj < PIE_BKEY; jj++) {
                float sum[PIE_RPL];
                [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
                    sum[r] = 0.0;
                }
                [ForceUnroll] for (uint d = 0u; d < PIE_DPT4; d++) {
                    float4 kv = unpack4(keys_[jj * PIE_D4 + d0 + d]);
                    [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
                        sum[r] += dot(qv[r * PIE_DPT4 + d], kv);
                    }
                }
                [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
                    [ForceUnroll] for (uint off = 1u; off < PIE_PARTS; off <<= 1u) {
                        sum[r] += pie_shuffle_xor(sum[r], off);
                    }
                    s[r * PIE_BKEY + jj] = sum[r];
                }
            }
            [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
                if (seg[r] != at) {
                    continue;
                }
                float high = top[r];
                [ForceUnroll] for (uint jj = 0u; jj < PIE_BKEY; jj++) {
                    if (t + int(jj) < span.y) {
                        high = max(high, s[r * PIE_BKEY + jj]);
                    }
                }
                float rescale = exp(top[r] - high);
                top[r] = high;
                total[r] *= rescale;
                [ForceUnroll] for (uint d = 0u; d < PIE_DPT4; d++) {
                    acc[r * PIE_DPT4 + d] *= rescale;
                }
                [ForceUnroll] for (uint jj = 0u; jj < PIE_BKEY; jj++) {
                    s[r * PIE_BKEY + jj] = t + int(jj) < span.y ? exp(s[r * PIE_BKEY + jj] - high) : 0.0;
                    total[r] += s[r * PIE_BKEY + jj];
                }
            }
            [ForceUnroll] for (uint jj = 0u; jj < PIE_BKEY; jj++) {
                [ForceUnroll] for (uint d = 0u; d < PIE_DPT4; d++) {
                    float4 vv = unpack4(values_[jj * PIE_D4 + d0 + d]);
                    [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
                        if (seg[r] == at) {
                            acc[r * PIE_DPT4 + d] += s[r * PIE_BKEY + jj] * vv;
                        }
                    }
                }
            }
        }
    }
    [ForceUnroll] for (uint r = 0u; r < PIE_RPL; r++) {
        if (seg[r] < 0) {
            continue;
        }
        float inv = total[r] > 0.0 ? 1.0 / total[r] : 0.0;
        uint at = (((uint(tile0) + mine0 + r) * q_heads + head) * uint(PIE_D)) >> 1u;
        [ForceUnroll] for (uint d = 0u; d < PIE_DPT4; d++) {
            float4 x = acc[r * PIE_DPT4 + d] * inv;
            o[at + 2u * (d0 + d)] = pack_bf16(x.x, x.y);
            o[at + 2u * (d0 + d) + 1u] = pack_bf16(x.z, x.w);
        }
    }
}

// pie:instantiate attn_dense_block_bf16_d_64 PIE_D=64 PIE_TIER=subgroup PIE_TARGET=wgsl
// pie:instantiate attn_dense_block_bf16_d_128 PIE_D=128 PIE_TIER=subgroup PIE_TARGET=wgsl
