#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/reduce.slang"
#include "prim/ieee.slang"
#include "prim/pool.slang"

// The compressed KV pool, bf16 two a word. A row closes a block when its
// position + 1 is a multiple of `ratio`; `PIE_BOUNDARY` lands each row's
// block position (or -1), its rope position and its request.
// `PIE_STATE_WRITE` files a row's kv and gate-score planes into its state
// pages; `PIE_GATHER` pools each closed block, a softmax over the gate scores
// of its window (`coff` blocks back, an optional learned position bias)
// weighting the state kv; `PIE_BLOCK_MEAN` averages a block's index keys;
// `PIE_STORE` files the pooled entries into the compressed pages. Without a
// kernel define, the attention over pooled entries, causal or over a
// selection (`PIE_SELECTED`), landing the reading and its base-2 LSE; one
// workgroup a (row, head), reductions through workgroup memory.

// The window's row `t` is row `row0 + t` of every row-shaped value, each bound
// whole: a value of a number a row starts at no offset a binding may.

#if defined(PIE_BOUNDARY)

[[vk::binding(0)]] StructuredBuffer<int> positions;
[[vk::binding(1)]] RWStructuredBuffer<int> out_pos;
[[vk::binding(2)]] RWStructuredBuffer<int> out_req;
[[vk::binding(3)]] RWStructuredBuffer<int> out_rope;
[[vk::binding(4)]] StructuredBuffer<uint> row_valid;
[[vk::binding(5)]] StructuredBuffer<int> req_of_token;

struct Params {
    int n;
    int ratio;
    uint row0;
};
PIE_PARAMS_FIRED(6, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int t = int(gid.x);
    if (t >= PIE_FIRE(n)) {
        return;
    }
    uint r = PIE_FIRE(row0) + uint(t);
    int p = positions[r];
    bool valid = ((row_valid[r >> 2] >> ((r & 3u) * 8u)) & 0xffu) != 0u;
    bool boundary = valid && ((p + 1) % params.ratio) == 0;
    out_pos[r] = boundary ? p : -1;
    out_rope[r] = boundary ? (p / params.ratio) * params.ratio : 0;
    // The fire's request: the pages a block files into are the fire's.
    out_req[r] = req_of_token[r];
}

#elif defined(PIE_STATE_WRITE)

[[vk::binding(0)]] StructuredBuffer<uint> kv;
[[vk::binding(1)]] StructuredBuffer<uint> score;
[[vk::binding(2)]] StructuredBuffer<uint> w_page;
[[vk::binding(3)]] StructuredBuffer<uint> w_off;
// The state planes, rows of the list slots they describe, in the chunk
// pool's segments: page `p`'s projection rows from word `kv_origin + p *
// page_stride`, its score rows from `score_origin + p * page_stride`.
PIE_POOL_SEGMENTS(RWStructuredBuffer, uint, 4)

struct Params {
    uint seg_words;
    uint kv_origin;
    uint score_origin;
    uint page_stride;
    int width;
    int page_size;
    int state_pitch;
    int rows;
    uint row0;
    // The window's first row in the write tables, bound whole: a token's row,
    // where the projections may hold a row a readout.
    uint tables;
};
PIE_PARAMS_FIRED(8, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_WRITE(uint, params.seg_words)

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int d = int(gid.x) * 2;
    uint i = gid.y;
    if (d >= params.width || i >= uint(PIE_FIRE(rows))) {
        return;
    }
    int page = int(w_page[PIE_FIRE(tables) + i]);
    int off = int(w_off[PIE_FIRE(tables) + i]);
    i += PIE_FIRE(row0);
    if (page < 0 || off < 0 || off >= params.page_size) {
        return;
    }
    uint dst = uint(page) * params.page_stride
        + ((uint(off) * uint(params.state_pitch) + uint(d)) >> 1);
    uint src = (i * uint(params.width) + uint(d)) >> 1;
    pie_pool_set(params.kv_origin + dst, kv[src]);
    pie_pool_set(params.score_origin + dst, score[src]);
}

#elif defined(PIE_BLOCK_MEAN) || defined(PIE_GATHER) || defined(PIE_STORE)

#if defined(PIE_BLOCK_MEAN)
[[vk::binding(0)]] RWStructuredBuffer<uint> o;
[[vk::binding(1)]] StructuredBuffer<int> boundary_pos;
[[vk::binding(2)]] StructuredBuffer<int> boundary_req;
[[vk::binding(3)]] StructuredBuffer<uint> page_indices;
[[vk::binding(4)]] StructuredBuffer<uint> page_indptr;
// The index key pages, in the chunk pool's segments.
PIE_POOL_SEGMENTS(StructuredBuffer, uint, 5)

struct Params {
    uint seg_words;
    uint k_origin;
    uint page_stride;
    int head_dim;
    int ratio;
    int page_size;
    int rows;
    uint row0;
};
PIE_PARAMS_FIRED(9, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_VIEW_RO(key_pages, uint, params.k_origin)
#elif defined(PIE_GATHER)
[[vk::binding(0)]] StructuredBuffer<float> ape;
[[vk::binding(1)]] StructuredBuffer<int> boundary_pos;
[[vk::binding(2)]] StructuredBuffer<int> boundary_req;
[[vk::binding(3)]] StructuredBuffer<uint> page_indices;
[[vk::binding(4)]] StructuredBuffer<uint> page_indptr;
[[vk::binding(5)]] RWStructuredBuffer<uint> o;
// The state planes, rows of the list slots they describe, in the chunk
// pool's segments (as `PIE_STATE_WRITE` lays them). Beside a windowed kv row
// (`PIE_RING`) they lie as its rows do (`attn/sdpa.slang`'s `ring_lanes`):
// a lane's folded rows in the ring in its record, the rest in its buffer's
// slots and the fire's.
#if defined(PIE_RING)
[[vk::binding(6)]] StructuredBuffer<int> ring_lanes;
#define PIE_STATE_AT 7
#else
#define PIE_STATE_AT 6
#endif
PIE_POOL_SEGMENTS(StructuredBuffer, uint, PIE_STATE_AT)

struct Params {
    uint seg_words;
    uint kv_origin;
    uint score_origin;
    uint page_stride;
    int head_dim;
    int ratio;
    int coff;
    int page_size;
    int has_ape;
    int state_pitch;
    int rows;
    uint row0;
#if defined(PIE_RING)
    uint ring_rows;
    uint ring_piece;
    uint ring_piece_score;
    uint pieces;
    uint ring_kv;
    uint ring_score;
    uint slot_stride;
#endif
};
PIE_PARAMS_FIRED((PIE_STATE_AT + 4), Params, params);
PIE_POOL_READ(uint, params.seg_words)

// The bf16 element `e` of the state row from word `row` on.
float state_at(uint row, uint e) {
    uint word = pie_pool_get(row + (e >> 1));
    return bf16_to_f32((e & 1u) != 0u ? (word >> 16) : (word & 0xffffu));
}
#else
[[vk::binding(0)]] StructuredBuffer<uint> entries;
[[vk::binding(1)]] StructuredBuffer<int> boundary_pos;
[[vk::binding(2)]] StructuredBuffer<int> boundary_req;
[[vk::binding(3)]] StructuredBuffer<uint> page_indices;
[[vk::binding(4)]] StructuredBuffer<uint> page_indptr;
// The compressed pages, in the chunk pool's segments.
PIE_POOL_SEGMENTS(RWStructuredBuffer, uint, 5)

struct Params {
    uint seg_words;
    uint k_origin;
    uint page_stride;
    int head_dim;
    int page_size;
    int rows;
    int pack;
    uint row0;
};
PIE_PARAMS_FIRED(9, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_WRITE(uint, params.seg_words)
PIE_POOL_VIEW(comp_kv_pages, uint, params.k_origin)
#endif

#if defined(PIE_BLOCK_MEAN) || defined(PIE_STORE)
// The positions a row of the pool stands for: the mean's keys lie one a
// position, the entries a store packs one every `pack`.
#if defined(PIE_STORE)
#define PACK params.pack
#else
#define PACK 1
#endif
// The bf16 element position `pos` of request `req`'s `width`-wide pool row
// starts at: its page, `page_stride` words a page, then the row in it.
uint pool_row(int req, int pos, uint width) {
    uint page = page_indices[page_indptr[uint(req)] + uint(pos / params.page_size)];
    return page * (2u * params.page_stride) + uint(pos % params.page_size / PACK) * width;
}
#endif

#if defined(PIE_GATHER)
// The words request `req`'s projection and score rows start at, the row
// `back` behind its row `bpos`: the row's page, `page_stride` words a page,
// then the row in it. False where the request has no such row.
bool state_row(int req, int bpos, int back, out uint kv, out uint score) {
    int pos = bpos - back;
    uint row_words = uint(params.state_pitch) >> 1;
    kv = 0u;
    score = 0u;
#if defined(PIE_RING)
    uint lane = (7u + params.pieces) * uint(req);
    int folded = ring_lanes[lane];
    int first = ring_lanes[lane + 2u];
    if (pos < first) {
        // Below the fire's rows, counted along the lane's lineage.
        pos -= ring_lanes[lane + 4u];
        if (pos >= folded) {
            pos = ring_lanes[lane + 5u] + (pos - folded);
        }
    }
    if (pos < 0) {
        return false;
    }
    if (pos < folded) {
        uint at = (uint(pos) % params.ring_rows) * row_words;
        kv = uint(ring_lanes[lane + 7u + params.ring_piece]) * params.slot_stride + params.ring_kv + at;
        score = uint(ring_lanes[lane + 7u + params.ring_piece_score]) * params.slot_stride
            + params.ring_score + at;
        return true;
    }
    int base = ring_lanes[lane + 1u];
    if (pos >= first) {
        // Past the buffer's whole pages, the fire's own.
        pos += ring_lanes[lane + 6u] - first;
    } else {
        pos -= base;
    }
#endif
    if (pos < 0) {
        return false;
    }
    uint page = page_indices[page_indptr[uint(req)] + uint(pos / params.page_size)];
    uint at = page * params.page_stride + uint(pos % params.page_size) * row_words;
    kv = params.kv_origin + at;
    score = params.score_origin + at;
    return true;
}
#endif

#if defined(PIE_BLOCK_MEAN)
float block_value(int d, int bpos, int req) {
    float acc = 0.0;
    for (int i = 0; i < params.ratio; i++) {
        int pos = bpos + i - (params.ratio - 1);
        if (pos >= 0) {
            uint i = pool_row(req, pos, uint(params.head_dim)) + uint(d);
            uint word = key_pages[i >> 1];
            acc += bf16_to_f32((i & 1u) != 0u ? (word >> 16) : (word & 0xffffu));
        }
    }
    return acc / float(params.ratio);
}
#elif defined(PIE_GATHER)
// A closed block pooled: a softmax over the gate scores of its window,
// `coff` blocks back (the earlier blocks' columns `head_dim` along), plus the
// learned position bias when there is one, weighting the state kv.
float block_value(int d, int bpos, int req) {
    int window = params.coff * params.ratio;
    uint width = uint(params.coff * params.head_dim);
    float max_s = neg_inf();
    for (int i = 0; i < window; i++) {
        int pos = bpos + i - (window - 1);
        uint kv, score;
        if (state_row(req, bpos, window - 1 - i, kv, score)) {
            uint col = uint((i >= params.ratio ? params.head_dim : 0) + d);
            float sc = state_at(score, col);
            if (params.has_ape != 0) {
                sc += ape[uint(pos % params.ratio) * width + col];
            }
            max_s = max(max_s, sc);
        }
    }
    if (!(max_s > -3.0e38)) {
        return 0.0;
    }
    float sum_e = 0.0;
    float acc = 0.0;
    for (int i = 0; i < window; i++) {
        int pos = bpos + i - (window - 1);
        uint kv, score;
        if (state_row(req, bpos, window - 1 - i, kv, score)) {
            uint col = uint((i >= params.ratio ? params.head_dim : 0) + d);
            float sc = state_at(score, col);
            if (params.has_ape != 0) {
                sc += ape[uint(pos % params.ratio) * width + col];
            }
            float ex = exp(sc - max_s);
            sum_e += ex;
            acc += ex * state_at(kv, col);
        }
    }
    return sum_e > 0.0 ? acc / sum_e : 0.0;
}
#endif

// Two head columns a lane; the grid is (head words, blocks).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int d = int(gid.x) * 2;
    uint c = gid.y;
    if (d >= params.head_dim || c >= uint(PIE_FIRE(rows))) {
        return;
    }
    c += PIE_FIRE(row0);
    int bpos = boundary_pos[c];
    int req = boundary_req[c];
    uint at = (c * uint(params.head_dim) + uint(d)) >> 1;
#if defined(PIE_STORE)
    if (bpos >= 0) {
        comp_kv_pages[(pool_row(req, bpos, uint(params.head_dim)) + uint(d)) >> 1] = entries[at];
    }
#else
    o[at] = bpos < 0 ? 0u : pack_bf16(block_value(d, bpos, req), block_value(d + 1, bpos, req));
#endif
}

#else

#define POOL_HEAD_MAX 512
#define PAIRS_PER_THREAD (POOL_HEAD_MAX / (2 * PIE_GROUP_X))

[[vk::binding(0)]] StructuredBuffer<uint> q;
#if defined(PIE_SELECTED)
[[vk::binding(1)]] StructuredBuffer<int> selection;
#define PIE_AFTER 2
#else
#define PIE_AFTER 1
#endif
[[vk::binding(PIE_AFTER)]] RWStructuredBuffer<uint> o;
[[vk::binding(PIE_AFTER + 1)]] RWStructuredBuffer<float> lse_out;
[[vk::binding(PIE_AFTER + 2)]] StructuredBuffer<int> positions;
[[vk::binding(PIE_AFTER + 3)]] StructuredBuffer<uint> page_indices;
[[vk::binding(PIE_AFTER + 4)]] StructuredBuffer<uint> page_indptr;
[[vk::binding(PIE_AFTER + 5)]] StructuredBuffer<int> req_of_token;
// The compressed pages, in the chunk pool's segments.
PIE_POOL_SEGMENTS(StructuredBuffer, uint, PIE_AFTER + 6)

struct Params {
    uint seg_words;
    uint k_origin;
    uint page_stride;
    int num_q_heads;
    int head_dim;
    int ratio;
#if defined(PIE_SELECTED)
    int top_k;
#endif
    int page_size;
    float scale;
    int pack;
    uint row0;
};
PIE_PARAMS_FIRED(PIE_AFTER + 10, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_VIEW_RO(comp_kv_pages, uint, params.k_origin)

groupshared float pool_q[POOL_HEAD_MAX];
groupshared int pool_visible;

// The bf16 element position `pos` of request `req`'s pool row starts at, its
// pages an entry every `pack` positions.
uint pool_row(int req, int pos, uint width) {
    uint page = page_indices[page_indptr[uint(req)] + uint(pos / params.page_size)];
    return page * (2u * params.page_stride) + uint(pos % params.page_size / params.pack) * width;
}

// The pooled entry step `n` reads, or -1.
int key_of(int n, uint qi, int num_visible) {
#if defined(PIE_SELECTED)
    int c = selection[qi * uint(params.top_k) + uint(n)];
    return c < 0 || c >= num_visible ? -1 : c;
#else
    return n;
#endif
}

// The grid is (lanes, rows, heads): one workgroup a (row, head).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint qi = PIE_FIRE(row0) + group.y;
    uint q_head = group.z;
    int tid = int(local.x);
    uint lanes = uint(PIE_GROUP_X);
    uint head_dim = uint(params.head_dim);
    int req = req_of_token[qi];
    if (tid == 0) {
        pool_visible = (positions[qi] + 1) / params.ratio;
    }
    uint q_row = (qi * uint(params.num_q_heads) + q_head) * head_dim;
    for (uint d = 2u * uint(tid); d < head_dim; d += 2u * lanes) {
        uint word = q[(q_row + d) >> 1];
        pool_q[d] = bf16_to_f32(word & 0xffffu);
        pool_q[d + 1u] = bf16_to_f32(word >> 16);
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: it bounds the loop of barriers below.
    int num_visible = workgroupUniformLoad(pool_visible);
#if defined(PIE_SELECTED)
    int steps = num_visible <= 0 ? 0 : params.top_k;
#else
    int steps = max(num_visible, 0);
#endif

    // The row's maximum score, a key a lane.
    float local_max = neg_inf();
    for (int n = tid; n < steps; n += PIE_GROUP_X) {
        int c = key_of(n, qi, num_visible);
        if (c >= 0) {
            uint k_row = pool_row(req, (c + 1) * params.ratio - 1, head_dim);
            float dot_ = 0.0;
            for (uint d = 0u; d < head_dim; d += 2u) {
                uint word = comp_kv_pages[(k_row + d) >> 1];
                dot_ += pool_q[d] * bf16_to_f32(word & 0xffffu) + pool_q[d + 1u] * bf16_to_f32(word >> 16);
            }
            local_max = max(local_max, dot_ * params.scale);
        }
    }
    float row_max = pie_workgroup_max(local_max, uint(tid));
    bool dead = !(row_max > -3.0e38);

    // The reading, a key at a time across the workgroup.
    float acc[2 * PAIRS_PER_THREAD];
    for (uint i = 0u; i < uint(2 * PAIRS_PER_THREAD); i++) {
        acc[i] = 0.0;
    }
    float local_z = 0.0;
    for (int n = 0; n < steps; n++) {
        int c = key_of(n, qi, num_visible);
        bool live = c >= 0;
        uint k_row = 0u;
        float dot_ = 0.0;
        if (live) {
            k_row = pool_row(req, (c + 1) * params.ratio - 1, head_dim);
            for (uint d = 2u * uint(tid); d < head_dim; d += 2u * lanes) {
                uint word = comp_kv_pages[(k_row + d) >> 1];
                dot_ += pool_q[d] * bf16_to_f32(word & 0xffffu) + pool_q[d + 1u] * bf16_to_f32(word >> 16);
            }
        }
        float s = pie_workgroup_sum(dot_, uint(tid));
        if (live) {
            float w = exp(s * params.scale - row_max);
            local_z += w;
            for (uint i = 0u; i < uint(PAIRS_PER_THREAD); i++) {
                uint d = (uint(tid) + i * lanes) * 2u;
                if (d < head_dim) {
                    uint word = comp_kv_pages[(k_row + d) >> 1];
                    acc[2u * i] += w * bf16_to_f32(word & 0xffffu);
                    acc[2u * i + 1u] += w * bf16_to_f32(word >> 16);
                }
            }
        }
    }
    bool empty = !(local_z > 0.0) || dead || num_visible <= 0;
    float inv_z = empty ? 0.0 : 1.0 / local_z;
    if (tid == 0) {
        lse_out[qi * uint(params.num_q_heads) + q_head] = empty ? neg_inf() : (log(local_z) + row_max) * 1.44269504088896340736;
    }
    for (uint i = 0u; i < uint(PAIRS_PER_THREAD); i++) {
        uint d = (uint(tid) + i * lanes) * 2u;
        if (d < head_dim) {
            o[(q_row + d) >> 1] = pack_bf16(acc[2u * i] * inv_z, acc[2u * i + 1u] * inv_z);
        }
    }
}

#endif

// pie:instantiate attn_pool_boundary PIE_BOUNDARY=1 PIE_GROUP_X=128
// pie:instantiate attn_pool_state_write_bf16 PIE_STATE_WRITE=1 PIE_GROUP_X=256
// pie:instantiate attn_pool_gather_bf16 PIE_GATHER=1 PIE_GROUP_X=256
// pie:instantiate attn_pool_gather_ring_bf16 PIE_GATHER=1 PIE_GROUP_X=256 PIE_RING=1
// pie:instantiate attn_pool_block_mean_bf16 PIE_BLOCK_MEAN=1 PIE_GROUP_X=256
// pie:instantiate attn_pool_store_bf16 PIE_STORE=1 PIE_GROUP_X=256
// pie:instantiate attn_pool_lse_bf16 PIE_GROUP_X=128
// pie:instantiate attn_pool_lse_selected_bf16 PIE_SELECTED=1 PIE_GROUP_X=128
