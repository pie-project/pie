#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"

// Transformer-XL relative-position attention within each clip of a grid
// (`attn.rel_pos`), in two passes over a `[2 reach - 1, C]` f32 table, `reach`
// the farthest a key lies from its query and one:
// `PIE_TABLE`: a workgroup a distance `r = reach - 1 - t`, landing `rel_k *
// P(r)`, `P(r)` the interleaved sinusoid `[sin(r f_m), cos(r f_m)]`, `f_m =
// base^(-2m / C)` (`rel_k` is bf16 `[C, C]`, out by in);
// `PIE_ATTEND`: a workgroup a (row, head), scoring key `j` of the row's clip
// (or of its chunk and the `left` before it) as `((q_i + u) k_j + (q_i + v)
// table(i - j)) * scale`, a key a lane, a tile of keys at a time. A row no
// clip holds is another lane's: unwritten.

#if defined(PIE_TABLE)

#define C_MAX 2048
#define TWO_PI 6.28318530717958647693

[[vk::binding(0)]] StructuredBuffer<uint> rel_k;
[[vk::binding(1)]] RWStructuredBuffer<float> table;

struct Params {
    int reach;
    int channels;
    float base;
};
PIE_PARAMS_FIRED(2, Params, params);

groupshared float wave[C_MAX];

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint c = uint(params.channels);
    int t = int(group.x);
    float r = float(params.reach - 1 - t);
    for (uint m = local.x; m < c / 2u; m += uint(PIE_GROUP_X)) {
        float angle = r / pow(params.base, float(2u * m) / float(c));
        // Within a turn: a shader's sine is held to its precision there.
        angle -= TWO_PI * round(angle / TWO_PI);
        wave[2u * m] = sin(angle);
        wave[2u * m + 1u] = cos(angle);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint o = local.x; o < c; o += uint(PIE_GROUP_X)) {
        float sum = 0.0;
        for (uint i = 0u; i < c; i += 2u) {
            uint word = rel_k[(o * c + i) >> 1];
            sum += bf16_to_f32(word & 0xffffu) * wave[i] + bf16_to_f32(word >> 16) * wave[i + 1u];
        }
        table[uint(t) * c + o] = sum;
    }
}

#elif defined(PIE_ATTEND)

#define HEAD_MAX 256
#define PAIRS (HEAD_MAX / (2 * PIE_GROUP_X))

[[vk::binding(0)]] StructuredBuffer<uint> q;
[[vk::binding(1)]] StructuredBuffer<uint> k;
[[vk::binding(2)]] StructuredBuffer<uint> v;
[[vk::binding(3)]] StructuredBuffer<int> grid;
[[vk::binding(4)]] StructuredBuffer<float> bias_u;
[[vk::binding(5)]] StructuredBuffer<float> bias_v;
[[vk::binding(6)]] StructuredBuffer<float> table;
[[vk::binding(7)]] RWStructuredBuffer<uint> y;

struct Params {
    int clips;
    int rows;
    int reach;
    int heads;
    int head_dim;
    // A chunk's rows (0: a row reads its whole clip) and the chunks before
    // a row's own it reads.
    int chunk;
    int left;
    // The rectangles' row 0 in `grid`'s fire-wide rows.
    int base;
    float scale;
    // The first element of the window's in each plane, bound whole.
    uint q0;
    uint k0;
    uint v0;
    uint grid0;
    uint y0;
};
PIE_PARAMS_FIRED(8, Params, params);

groupshared float qu[HEAD_MAX];
groupshared float qv[HEAD_MAX];
groupshared float scores[PIE_GROUP_X];
groupshared int key_lo;
groupshared int key_hi;

// The grid is (lanes, heads, rows).
[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint tid = local.x;
    int r = int(group.z);
    uint dim = uint(params.head_dim);
    uint c = uint(params.heads) * dim;
    uint col = group.y * dim;
    if (tid == 0u) {
        Clip g;
        int base = PIE_FIRE(base);
        key_lo = 0;
        key_hi = 0;
        if (r < PIE_FIRE(rows) && clip_from(grid, int(PIE_FIRE(grid0) / 4u), PIE_FIRE(clips), r + base, g) >= 0) {
            int first = g.off - base;
            int n = clip_voxels(g);
            int lo = 0;
            int hi = n;
            if (params.chunk > 0) {
                int own = (r - first) / params.chunk;
                lo = max(own - params.left, 0) * params.chunk;
                hi = min((own + 1) * params.chunk, n);
            }
            key_lo = first + lo;
            key_hi = first + hi;
        }
    }
    for (uint e = tid; e < dim; e += uint(PIE_GROUP_X)) {
        float x = bf16_at(q, PIE_FIRE(q0) + uint(r) * c + col + e);
        qu[e] = (x + bias_u[col + e]) * params.scale;
        qv[e] = (x + bias_v[col + e]) * params.scale;
    }
    GroupMemoryBarrierWithGroupSync();
    // Read uniformly: they bound the loop of barriers below.
    int lo = workgroupUniformLoad(key_lo);
    int hi = workgroupUniformLoad(key_hi);
    if (hi <= lo) {
        return;
    }
    float acc[2 * PAIRS];
    for (uint i = 0u; i < uint(2 * PAIRS); i++) {
        acc[i] = 0.0;
    }
    float most = neg_inf();
    float sum = 0.0;
    for (int tile = lo; tile < hi; tile += PIE_GROUP_X) {
        int j = tile + int(tid);
        float s = neg_inf();
        if (j < hi) {
            uint key = PIE_FIRE(k0) + uint(j) * c + col;
            uint far = uint(params.reach - 1 - (r - j)) * c + col;
            s = 0.0;
            for (uint e = 0u; e < dim; e += 2u) {
                uint word = k[(key + e) >> 1];
                s += qu[e] * bf16_to_f32(word & 0xffffu) + qu[e + 1u] * bf16_to_f32(word >> 16);
                s += qv[e] * table[far + e] + qv[e + 1u] * table[far + e + 1u];
            }
        }
        scores[tid] = s;
        GroupMemoryBarrierWithGroupSync();
        int keys = min(hi - tile, PIE_GROUP_X);
        float top = most;
        for (int n = 0; n < keys; n++) {
            top = max(top, scores[n]);
        }
        float rescale = sum > 0.0 ? exp(most - top) : 0.0;
        sum *= rescale;
        for (uint i = 0u; i < uint(2 * PAIRS); i++) {
            acc[i] *= rescale;
        }
        for (int n = 0; n < keys; n++) {
            float p = exp(scores[n] - top);
            sum += p;
            uint value = PIE_FIRE(v0) + uint(tile + n) * c + col;
            for (uint i = 0u; i < uint(PAIRS); i++) {
                uint e = 2u * (tid + i * uint(PIE_GROUP_X));
                if (e < dim) {
                    uint word = v[(value + e) >> 1];
                    acc[2u * i] += p * bf16_to_f32(word & 0xffffu);
                    acc[2u * i + 1u] += p * bf16_to_f32(word >> 16);
                }
            }
        }
        most = top;
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = 0u; i < uint(PAIRS); i++) {
        uint e = 2u * (tid + i * uint(PIE_GROUP_X));
        if (e < dim) {
            y[(PIE_FIRE(y0) + uint(r) * c + col + e) >> 1] = pack_bf16(acc[2u * i] / sum, acc[2u * i + 1u] / sum);
        }
    }
}

#else
#error "attn/rel_pos.slang: no kernel selected"
#endif

// pie:instantiate attn_rel_pos_table_bf16 PIE_TABLE=1 PIE_GROUP_X=128
// pie:instantiate attn_rel_pos_bf16 PIE_ATTEND=1 PIE_GROUP_X=64
