#include "prim/barrier.slang"
#include "prim/bf16.slang"
#include "prim/params.slang"
#include "prim/reduce.slang"
#include "prim/pool.slang"

// The sparse-attention indexer, bf16 two a word. `PIE_KNORM`: each index
// key row layer-normed in place, then its rotated prefix turned by its
// position (interleaved pairs). `PIE_Q_ROPE`: each index query head's
// rotated prefix turned. Without either, the top-k: each query row scores
// every `ratio`-th cached key of its request, `sum_h w_h relu(q_h . k)`, into
// an f32 slab, then selects the `topk` best (the k-th largest found
// exactly, bit by bit of an ordered key; every score above it, then the
// earliest of those equal to it until `topk` are taken) and lands their
// indices, earliest first, -1 past the end; or, `tokens`, the `ratio` rows each stands for, then the
// row's own open block's. `PIE_BLOCK_MAX`: each head ranks the blocks of `ratio` keys
// its row sees by the best `q_h . k` among them, the row's own block always
// taken, and lands its `topk` ascending, -1 past the end. Reductions run
// through workgroup memory.

// Pair `i` of a rotated prefix turned by `pos * theta^(-2i / rope_dim)`.
uint rope_word(uint word, int i, int rope_dim, int pos, float theta) {
    float ang = float(pos) * pow(theta, -2.0 * float(i) / float(rope_dim));
    float c = cos(ang);
    float s = sin(ang);
    float a = bf16_to_f32(word & 0xffffu);
    float b = bf16_to_f32(word >> 16);
    return pack_bf16(a * c - b * s, b * c + a * s);
}

// A score's key, ordered as the scores are: its sign bit flipped where it
// is not negative, every bit where it is (both zeros one key: they are
// equal). An unordered score (NaN) keys 0, below every other, and is never
// taken.
uint ordered(float s) {
    if (isnan(s)) {
        return 0u;
    }
    uint b = s == 0.0 ? 0u : asuint(s);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

float2 word_pair(uint w) {
    return float2(bf16_to_f32(w & 0xffffu), bf16_to_f32(w >> 16));
}

#if defined(PIE_KNORM)

[[vk::binding(0)]] RWStructuredBuffer<uint> idx_k;
[[vk::binding(1)]] StructuredBuffer<uint> w;
[[vk::binding(2)]] StructuredBuffer<uint> b;
[[vk::binding(3)]] StructuredBuffer<int> positions;

struct Params {
    int head_dim;
    int rope_dim;
    float theta;
    float eps;
    uint k_from;
    uint positions_from;
};
PIE_PARAMS_FIRED(4, Params, params);

// One workgroup a key row.
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint n = group.x;
    uint tid = local.x;
    uint head_dim = uint(params.head_dim);
    uint base = PIE_FIRE(k_from) + n * head_dim;
    uint span = 2u * uint(PIE_GROUP_X);

    float s = 0.0;
    for (uint d = 2u * tid; d < head_dim; d += span) {
        float2 v = word_pair(idx_k[(base + d) >> 1]);
        s += v.x + v.y;
    }
    float mean = pie_workgroup_sum(s, tid) / float(head_dim);
    float vv = 0.0;
    for (uint d = 2u * tid; d < head_dim; d += span) {
        float2 v = word_pair(idx_k[(base + d) >> 1]) - mean;
        vv += dot(v, v);
    }
    float inv = rsqrt(pie_workgroup_sum(vv, tid) / float(head_dim) + params.eps);
    for (uint d = 2u * tid; d < head_dim; d += span) {
        uint at = (base + d) >> 1;
        float2 v = (word_pair(idx_k[at]) - mean) * inv * word_pair(w[d >> 1]) + word_pair(b[d >> 1]);
        idx_k[at] = pack_bf16(v.x, v.y);
    }
    // The normed row is in device memory; its rotated words are read back
    // by other lanes.
    pie_storage_barrier();

    int pos = positions[PIE_FIRE(positions_from) + n];
    for (int i = int(tid); i < params.rope_dim / 2; i += PIE_GROUP_X) {
        uint at = (base >> 1) + uint(i);
        idx_k[at] = rope_word(idx_k[at], i, params.rope_dim, pos, params.theta);
    }
}

#elif defined(PIE_Q_ROPE)

[[vk::binding(0)]] RWStructuredBuffer<uint> idx_q;
[[vk::binding(1)]] StructuredBuffer<int> positions;

struct Params {
    int n_heads;
    int head_dim;
    int rope_dim;
    float theta;
    uint q_from;
    uint positions_from;
};
PIE_PARAMS_FIRED(2, Params, params);

// A head a lane; the grid is (heads, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int h = int(gid.x);
    if (h >= params.n_heads) {
        return;
    }
    uint n = gid.y;
    uint base = (PIE_FIRE(q_from) + (n * uint(params.n_heads) + uint(h)) * uint(params.head_dim)) >> 1;
    int pos = positions[PIE_FIRE(positions_from) + n];
    for (int i = 0; i < params.rope_dim / 2; i++) {
        uint at = base + uint(i);
        idx_q[at] = rope_word(idx_q[at], i, params.rope_dim, pos, params.theta);
    }
}

#elif defined(PIE_BLOCK_MAX)

#define MAX_TOPK 64

[[vk::binding(0)]] StructuredBuffer<uint> idx_q;
[[vk::binding(1)]] StructuredBuffer<int> positions;
[[vk::binding(2)]] StructuredBuffer<int> req_of_token;
[[vk::binding(3)]] StructuredBuffer<uint> kv_page_indices;
[[vk::binding(4)]] StructuredBuffer<uint> kv_page_indptr;
[[vk::binding(5)]] RWStructuredBuffer<float> scores;
[[vk::binding(6)]] RWStructuredBuffer<int> selection;
// The index key pages, in the chunk pool's segments (`prim/pool.slang`).
PIE_POOL_SEGMENTS(StructuredBuffer, uint, 7)

struct Params {
    uint seg_words;
    uint k_origin;
    uint page_stride;
    int heads;
    int head_dim;
    int page_size;
    // The blocks a head's scores hold.
    int score_stride;
    int topk;
    int ratio;
    // The window's first row in the bound rows (the fire's whole).
    uint first;
    // The window's first row in the fire's positions and requests, bound whole: a token's
    // row, where the other planes may hold a row a readout.
    uint tables;
};
PIE_PARAMS_FIRED(11, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_VIEW_RO(key_pages, uint, params.k_origin)

static const float NEG = -3.0e38;

groupshared int block_total;
groupshared float lane_best[PIE_GROUP_X];
groupshared int lane_at[PIE_GROUP_X];
groupshared int picks[MAX_TOPK];

// One workgroup a head of a query row; a lane scores every
// `PIE_GROUP_X`-th block from its own and alone reads those scores back.
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint t = group.x;
    uint h = group.y;
    int tid = int(local.x);
    uint own_row = PIE_FIRE(first) + t;
    uint table_row = PIE_FIRE(tables) + t;
    uint run = own_row * uint(params.heads) + h;
    uint srow = run * uint(params.topk);
    uint frow = (t * uint(params.heads) + h) * uint(params.score_stride);
    int topk = params.topk;
    int last = positions[table_row];
    if (tid == 0) {
        block_total = last < 0 ? 0 : min(last / params.ratio + 1, params.score_stride);
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: it decides the early return below.
    int blocks = workgroupUniformLoad(block_total);
    if (blocks <= topk) {
        for (int n = tid; n < topk; n += PIE_GROUP_X) {
            selection[srow + uint(n)] = n < blocks ? n : -1;
        }
        return;
    }

    uint pages_first = kv_page_indptr[uint(req_of_token[table_row])];
    uint hd = uint(params.head_dim);
    uint qh = run * hd;
    int own = blocks - 1;
    for (int b = tid; b < own; b += PIE_GROUP_X) {
        float best = NEG;
        for (int cell = b * params.ratio; cell < (b + 1) * params.ratio; cell++) {
            uint page = kv_page_indices[pages_first + uint(cell / params.page_size)];
            uint kj = page * (2u * params.page_stride) + uint(cell % params.page_size) * hd;
            float s = 0.0;
            for (uint d = 0u; d < hd; d += 2u) {
                s += dot(word_pair(idx_q[(qh + d) >> 1]), word_pair(key_pages[(kj + d) >> 1]));
            }
            best = max(best, s);
        }
        scores[frow + uint(b)] = best;
    }

    // The best left, the earliest of equals, a round.
    for (int n = 0; n < topk - 1; n++) {
        float best = NEG;
        int at = own;
        for (int b = tid; b < own; b += PIE_GROUP_X) {
            float s = scores[frow + uint(b)];
            if (s > best) {
                best = s;
                at = b;
            }
        }
        lane_best[tid] = best;
        lane_at[tid] = at;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0) {
            for (int l = 1; l < PIE_GROUP_X; l++) {
                if (lane_best[l] > best || (lane_best[l] == best && lane_at[l] < at)) {
                    best = lane_best[l];
                    at = lane_at[l];
                }
            }
            picks[n] = at;
        }
        GroupMemoryBarrierWithGroupSync();
        int taken = picks[n];
        if (taken < own && taken % PIE_GROUP_X == tid) {
            scores[frow + uint(taken)] = NEG;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        // Ascending, the row's own block last.
        for (int a = 1; a < topk - 1; a++) {
            int key = picks[a];
            int c = a - 1;
            while (c >= 0 && picks[c] > key) {
                picks[c + 1] = picks[c];
                c--;
            }
            picks[c + 1] = key;
        }
        for (int n = 0; n < topk - 1; n++) {
            selection[srow + uint(n)] = picks[n] < own ? picks[n] : -1;
        }
        selection[srow + uint(topk - 1)] = own;
    }
}

#else

#define LANES_PER_KEY 64
#define KEYS_PER_PASS (PIE_GROUP_X / LANES_PER_KEY)

[[vk::binding(0)]] StructuredBuffer<uint> idx_q;
[[vk::binding(1)]] StructuredBuffer<uint> idx_w;
[[vk::binding(2)]] StructuredBuffer<int> positions;
[[vk::binding(3)]] StructuredBuffer<int> req_of_token;
[[vk::binding(4)]] StructuredBuffer<uint> kv_page_indices;
[[vk::binding(5)]] StructuredBuffer<uint> kv_page_indptr;
[[vk::binding(6)]] RWStructuredBuffer<float> scores;
[[vk::binding(7)]] RWStructuredBuffer<int> selection;
// The index key pages, in the chunk pool's segments (`prim/pool.slang`), a
// key every `pack` positions.
PIE_POOL_SEGMENTS(StructuredBuffer, uint, 8)

struct Params {
    uint seg_words;
    uint k_origin;
    uint page_stride;
    int heads;
    int head_dim;
    int page_size;
    int score_stride;
    int topk;
    int ratio;
    int has_weights;
    int tokens;
    int pack;
    // The window's first row in the bound rows (the fire's whole).
    uint first;
    // The window's first row in the fire's positions and requests, bound whole: a token's
    // row, where the other planes may hold a row a readout.
    uint tables;
};
PIE_PARAMS_FIRED(12, Params, params);
PIE_POOL_READ(uint, params.seg_words)
PIE_POOL_VIEW_RO(key_pages, uint, params.k_origin)

// Lands `key` (-1 none) as the `n`-th pick of the row whose picks start at
// `srow`: itself, or the rows it stands for.
void land(uint srow, int n, int key) {
    if (params.tokens == 0) {
        selection[srow + uint(n)] = key;
        return;
    }
    for (int r = 0; r < params.ratio; r++) {
        selection[srow + uint(n * params.ratio + r)] = key < 0 ? -1 : key * params.ratio + r;
    }
}

groupshared float key_acc[PIE_GROUP_X];
groupshared int key_total;

// One workgroup a query row.
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint t = group.x;
    int tid = int(local.x);
    int topk = params.topk;
    int width = params.tokens != 0 ? topk * params.ratio + params.ratio - 1 : topk;
    uint own_row = PIE_FIRE(first) + t;
    uint table_row = PIE_FIRE(tables) + t;
    uint srow = own_row * uint(width);
    uint pages_first = kv_page_indptr[uint(req_of_token[table_row])];
    int stride = params.ratio > 0 ? params.ratio : 1;

    if (tid == 0) {
        key_total = positions[table_row] + 1;
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: it bounds the loops of barriers below.
    int total = workgroupUniformLoad(key_total);
    int nkeys = min(total > 0 ? total / stride : 0, params.score_stride);
    if (params.tokens != 0) {
        for (int n = tid; n < stride - 1; n += PIE_GROUP_X) {
            int row = max(total, 0) / stride * stride + n;
            selection[srow + uint(topk * stride + n)] = row < total ? row : -1;
        }
    }

    uint frow = t * uint(params.score_stride);
    uint heads = uint(params.heads);
    uint hd = uint(params.head_dim);
    uint qi = own_row * heads * hd;
    uint wi = own_row * heads;
    int slot = tid / LANES_PER_KEY;
    int hh = tid % LANES_PER_KEY;
    for (int j0 = 0; j0 < nkeys; j0 += KEYS_PER_PASS) {
        int j = j0 + slot;
        float acc = 0.0;
        if (j < nkeys) {
            int cell = (j + 1) * stride - 1;
            uint page = kv_page_indices[pages_first + uint(cell / params.page_size)];
            uint kj = page * (2u * params.page_stride) + uint(cell % params.page_size / params.pack) * hd;
            for (uint h = uint(hh); h < heads; h += uint(LANES_PER_KEY)) {
                uint qh = qi + h * hd;
                float d_ = 0.0;
                for (uint d = 0u; d < hd; d += 2u) {
                    d_ += dot(word_pair(idx_q[(qh + d) >> 1]), word_pair(key_pages[(kj + d) >> 1]));
                }
                float weight = params.has_weights != 0 ? bf16_at(idx_w, wi + h) : 1.0;
                acc += max(d_, 0.0) * weight;
            }
        }
        key_acc[tid] = acc;
        GroupMemoryBarrierWithGroupSync();
        if (tid < KEYS_PER_PASS && j0 + tid < nkeys) {
            float sum = 0.0;
            for (int g = 0; g < LANES_PER_KEY; g++) {
                sum += key_acc[tid * LANES_PER_KEY + g];
            }
            scores[frow + uint(j0 + tid)] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // The scores are in device memory, read back by every lane.
    pie_storage_barrier();

    if (nkeys <= topk) {
        for (int n = tid; n < topk; n += PIE_GROUP_X) {
            land(srow, n, n < nkeys ? n : -1);
        }
        return;
    }

    // The k-th largest score's key: the widest whose count at or above it
    // is still `topk` or more, set bit by bit.
    uint kth = 0u;
    for (int bit = 31; bit >= 0; bit--) {
        uint cand = kth | (1u << uint(bit));
        float c = 0.0;
        for (int j = tid; j < nkeys; j += PIE_GROUP_X) {
            if (ordered(scores[frow + uint(j)]) >= cand) {
                c += 1.0;
            }
        }
        if (int(pie_workgroup_sum(c, uint(tid))) >= topk) {
            kth = cand;
        }
    }

    // Every key above it, and the earliest of its equals until `topk` are
    // taken (a tie at the cut is broken by index, as every engine does).
    float a = 0.0;
    for (int j = tid; j < nkeys; j += PIE_GROUP_X) {
        if (ordered(scores[frow + uint(j)]) > kth) {
            a += 1.0;
        }
    }
    int above = int(pie_workgroup_sum(a, uint(tid)));
    if (tid == 0) {
        int ties = topk - above;
        int n = 0;
        for (int j = 0; j < nkeys && n < topk; j++) {
            uint key = ordered(scores[frow + uint(j)]);
            if (key != 0u && (key > kth || (key == kth && ties > 0))) {
                if (key == kth) {
                    ties--;
                }
                land(srow, n, j);
                n++;
            }
        }
        for (; n < topk; n++) {
            land(srow, n, -1);
        }
    }
}

#endif

// pie:instantiate attn_index_knorm_rope_bf16 PIE_KNORM=1 PIE_GROUP_X=256
// pie:instantiate attn_index_q_rope_bf16 PIE_Q_ROPE=1 PIE_GROUP_X=32
// pie:instantiate attn_index_topk_bf16 PIE_GROUP_X=256
// pie:instantiate attn_index_block_max_bf16 PIE_BLOCK_MAX=1 PIE_GROUP_X=256
