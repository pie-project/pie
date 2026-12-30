#include "prim/bf16.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"
#if defined(PIE_MXFP4)
#include "prim/mxfp4.slang"
#else
#include "prim/affine.slang"
#endif
#if !defined(PIE_WGSL)
#include "prim/slot16.slang"
#endif
#if defined(PIE_TABLED)
#include "prim/experts.slang"
#endif

// Routed matmuls over sorted expert tiles (the batched form of
// `linear.moe_select` and `_bias`): `route_sort` lays the
// routes out a `PIE_BM`-row tile an expert, and a workgroup lands one tile's
// `PIE_BN` columns from its expert's plane (MXFP4 or affine), the
// contraction in 32-code blocks through workgroup memory; a tile past the
// last expert lands nothing. SPIR-V: kernels-vulkan's kernel, 32 columns a
// tile, or 64 at the cooperative-matrix tier, a value a 16-bit slot. WGSL:
// kernels-wgpu's, four columns of four rows an invocation in k-major
// float4 tiles, a column pair a word, so its host refuses an odd width.
// `PIE_TABLED`: the tile's expert is read through the weight cache's
// expert table (`prim/experts.slang`), each plane `origin_*` words into its
// slot, the same elements as the contiguous bank's; a tile counts a use.

#if defined(PIE_TABLED)
#define TW(i) pie_xt_word(params.origin_w + (i))
#define TS_BYTE(i) pie_xt_byte(params.origin_s, (i))
#define TS_BF16(i) pie_xt_bf16(params.origin_s, (i))
#define TB_BF16(i) pie_xt_bf16(params.origin_b, (i))
#define TBIAS(i) pie_xt_bf16(params.origin_bias, (i))
#endif

#if !defined(PIE_WGSL)

#define CM_BK 32u

#if defined(PIE_TABLED)
#if defined(PIE_COOPMAT) || defined(PIE_BF16_MATRIX)
[[vk::binding(0)]] StructuredBuffer<uint4> x8;
#else
PIE_SLOTS_RO(0, x);
#endif
PIE_SLOTS_RW(1, y);
[[vk::binding(2)]] StructuredBuffer<int> tile_expert;
PIE_EXPERT_TABLE(3)

struct Params {
    int k;
    int n;
    uint seg_words;
    uint unit_words;
    uint atom_words;
    uint atom_first;
    uint origin_w;
    uint origin_s;
    uint origin_b;
    uint origin_bias;
    uint count;
};
PIE_PARAMS(11, Params, params);
#else
[[vk::binding(0)]] StructuredBuffer<uint> w;
#if defined(PIE_MXFP4)
[[vk::binding(1)]] StructuredBuffer<uint8_t> scales;
#else
PIE_SLOTS_RO(1, scales);
PIE_SLOTS_RO(2, biases);
#endif
#if defined(PIE_COOPMAT) || defined(PIE_BF16_MATRIX)
[[vk::binding(3)]] StructuredBuffer<uint4> x8;
#else
PIE_SLOTS_RO(3, x);
#endif
PIE_SLOTS_RW(4, y);
#if defined(PIE_BIASED)
PIE_SLOTS_RO(5, bias);
#endif
[[vk::binding(6)]] StructuredBuffer<int> tile_expert;

struct Params {
    int k;
    int n;
};
PIE_PARAMS(7, Params, params);
#endif

#if defined(PIE_COOPMAT) || defined(PIE_BF16_MATRIX)
// Both sides are copied through workgroup memory a block of 32 codes at a
// time, a packed word of eight values an entry. `PIE_BF16_MATRIX`: MXFP4
// multiplied as bf16, which holds a code times its block's scale, and a row,
// as they are. Else as halves: a tile notes its rows' largest value as it
// fills, and one past a half's range is done again with those rows scaled.
using namespace linalg;
#if defined(PIE_BF16_MATRIX)
typealias CmValue = BFloat16;
#else
typealias CmValue = half;
#endif
typealias MatA = CoopMat<CmValue, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<CmValue, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatAcc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

#define PIE_BN 64u
#define CM_THREADS 128u
#define CM_SG_ROWS (uint(PIE_BM) / 16u)
#define CM_SG_COLS (4u / CM_SG_ROWS)
#define CM_STRIP (PIE_BN / CM_SG_COLS)
#define CM_NACC (CM_STRIP / 16u)
// The entries of a line's block, eight values each, and an invocation's.
#define CM_WORDS 4u
#define CM_X_EACH ((uint(PIE_BM) * CM_WORDS + CM_THREADS - 1u) / CM_THREADS)
#define CM_W_EACH (PIE_BN * CM_WORDS / CM_THREADS)

// (a matrix is loaded from and stored to 16 byte boundaries, which an array
// keeps by its elements alone)
groupshared uint4 sa[uint(PIE_BM) * CM_WORDS];
groupshared uint4 sb[PIE_BN * CM_WORDS];
groupshared float4 sc[4u * 64u];
#if !defined(PIE_BF16_MATRIX)
// The bits of 32768 as a float: past it a value may round out of a half.
#define CM_FAR 0x47000000u
groupshared uint row_max[uint(PIE_BM) * CM_WORDS];
groupshared float row_scale[uint(PIE_BM)];
groupshared uint again;

uint largest(uint4 pairs) {
    uint4 t = max((pairs << 16u) & 0x7fff0000u, pairs & 0x7fff0000u);
    return max(max(t.x, t.y), max(t.z, t.w));
}

uint4 as_halves(float4 low, float4 high) {
    return uint4(packHalf2x16(float2(low.x, high.x)), packHalf2x16(float2(low.y, high.y)),
                 packHalf2x16(float2(low.z, high.z)), packHalf2x16(float2(low.w, high.w)));
}
#endif

#if defined(PIE_MXFP4)
// E2M1 codes times their block's scale `2^(scale - 127)`, as bf16 bits: the
// code's exponent added to the block's.
uint4 mxfp4_scaled(uint4 code, uint scale) {
    uint4 e = (code >> 1u) & 3u;
    int4 field = int4(e) + int(scale) - 1;
    uint4 bits = (uint4(field) << 7u) | (select(e != 0u, code & 1u, uint4(0u)) << 6u);
    bits = select(field >= 255, uint4(0x7f80u), bits);
    bits = select((code & 7u) == 0u || field <= 0, uint4(0u), bits);
    return scale == 0xffu ? uint4(0x7fc0u) : (bits | ((code & 8u) << 12u));
}
#endif

// Eight values of the expert's row `row`, from code `at` of it.
uint4 weight_words(uint row, uint at, uint k) {
#if defined(PIE_MXFP4)
    uint i = row * (k / 8u) + at / 8u, b = row * (k / 32u) + at / 32u;
#if defined(PIE_TABLED)
    uint word = TW(i), scale = TS_BYTE(b);
#else
    uint word = w[i], scale = uint(scales[b]);
#endif
    uint4 low = mxfp4_scaled((word >> uint4(0u, 8u, 16u, 24u)) & 15u, scale);
    uint4 high = mxfp4_scaled((word >> uint4(4u, 12u, 20u, 28u)) & 15u, scale);
#if defined(PIE_BF16_MATRIX)
    return low | (high << 16u);
#else
    return as_halves(asfloat(low << 16u), asfloat(high << 16u));
#endif
#else
    uint cpw = uint(PIE_CODES_PER_WORD);
    uint i = row * (k / cpw) + at / cpw, g = row * (k / uint(PIE_GROUP)) + at / uint(PIE_GROUP);
#if defined(PIE_TABLED)
    float s = TS_BF16(g), b = TB_BF16(g);
#define CM_CODES(i) TW(i)
#else
    float s = slot_at(scales, g), b = slot_at(biases, g);
#define CM_CODES(i) w[i]
#endif
    uint2 words = CM_CODES(i);
    if (cpw < 8u) words.y = CM_CODES(i + 1u);
    uint from = at % cpw;
    float v[8];
    [ForceUnroll] for (uint q = 0u; q < 8u; q++) {
        v[q] = affine_code(q < cpw ? words.x : words.y, from + (q < cpw ? q : q - cpw)) * s + b;
    }
    return as_halves(float4(v[0], v[2], v[4], v[6]), float4(v[1], v[3], v[5], v[7]));
#endif
}

#if defined(PIE_BF16_MATRIX)
[Lanes(32)]
#endif
[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint lane = local.x;
    uint sg = local.y;
    uint flat = lane + 32u * sg;
    uint tile = group.y;
    int expert = tile_expert[tile];
    if (expert < 0) return;
    uint e = uint(expert);
    uint k = uint(params.k);
    uint n = uint(params.n);
#if defined(PIE_TABLED)
    pie_xt_at(e, params.atom_first, params.seg_words, params.unit_words, params.atom_words);
    if (params.count != 0u && group.x == 0u && local.x == 0u && local.y == 0u) {
        pie_xt_count(e, params.atom_first);
    }
    uint plane = 0u;
#else
    uint plane = e * n;
#endif
    uint row0 = tile * uint(PIE_BM);
    uint col0 = group.x * PIE_BN;
    uint sg_r = sg / CM_SG_COLS;
    uint sg_c = sg - sg_r * CM_SG_COLS;
    uint word = flat % CM_WORDS;

    MatAcc acc[CM_NACC];
#if !defined(PIE_BF16_MATRIX)
    float scale[CM_X_EACH];
    [ForceUnroll] for (uint i = 0u; i < CM_X_EACH; i++) scale[i] = 1.0;
    [loop] for (uint pass = 0u; pass < 2u; pass++) {
        uint most[CM_X_EACH];
        [ForceUnroll] for (uint i = 0u; i < CM_X_EACH; i++) most[i] = 0u;
#endif
        [ForceUnroll] for (uint ni = 0u; ni < CM_NACC; ni++) acc[ni] = MatAcc(0.0);
        for (uint k0 = 0u; k0 < k; k0 += CM_BK) {
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll] for (uint i = 0u; i < CM_X_EACH; i++) {
                uint at = flat + i * CM_THREADS;
                if (at < uint(PIE_BM) * CM_WORDS) {
                    uint4 v = x8[(row0 + at / CM_WORDS) * (k / 8u) + k0 / 8u + word];
#if defined(PIE_BF16_MATRIX)
                    sa[at] = v;
#else
                    most[i] = max(most[i], largest(v));
                    sa[at] = as_halves(asfloat(v << 16u) * scale[i],
                                       asfloat(v & 0xffff0000u) * scale[i]);
#endif
                }
            }
            [ForceUnroll] for (uint i = 0u; i < CM_W_EACH; i++) {
                uint at = flat + i * CM_THREADS;
                uint col = col0 + at / CM_WORDS;
                sb[at] = col < n ? weight_words(plane + col, k0 + 8u * word, k) : uint4(0u);
            }
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll] for (uint kk = 0u; kk < CM_WORDS; kk += 2u) {
                MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(sa, sg_r * 16u * CM_WORDS + kk, CM_WORDS);
                [ForceUnroll] for (uint ni = 0u; ni < CM_NACC; ni++) {
                    uint cb = sg_c * CM_STRIP + ni * 16u;
                    MatB bm = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(sb, cb * CM_WORDS + kk, CM_WORDS);
                    acc[ni] = coopMatMulAdd<float, false>(a, bm, acc[ni]);
                }
            }
        }
#if !defined(PIE_BF16_MATRIX)
        if (pass == 1u) break;
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < CM_X_EACH; i++) {
            uint at = flat + i * CM_THREADS;
            if (at < uint(PIE_BM) * CM_WORDS) row_max[at] = most[i];
        }
        if (flat == 0u) again = 0u;
        GroupMemoryBarrierWithGroupSync();
        if (flat < uint(PIE_BM)) {
            uint r = flat * CM_WORDS;
            uint top = max(max(row_max[r], row_max[r + 1u]), max(row_max[r + 2u], row_max[r + 3u]));
            bool far = top > CM_FAR && top < 0x7f800000u;
            row_scale[flat] = far ? exp2(-ceil(log2(asfloat(top) / 32768.0))) : 1.0;
            if (far) InterlockedOr(again, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (again == 0u) break;
        [ForceUnroll] for (uint i = 0u; i < CM_X_EACH; i++) {
            scale[i] = row_scale[min((flat + i * CM_THREADS) / CM_WORDS, uint(PIE_BM) - 1u)];
        }
    }
#endif

    [ForceUnroll] for (uint ni = 0u; ni < CM_NACC; ni++) {
        GroupMemoryBarrierWithGroupSync();
        acc[ni].Store<CoopMatMatrixLayout.RowMajor>(sc, sg * 64u, 4u);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < 8u; i++) {
            uint el = lane + i * 32u;
            uint r = el >> 4u;
            uint c = el & 15u;
            uint row = row0 + sg_r * 16u + r;
            uint col = col0 + sg_c * CM_STRIP + ni * 16u + c;
            if (col < n) {
                float v = sc[sg * 64u + el / 4u][el % 4u];
#if !defined(PIE_BF16_MATRIX)
                v /= row_scale[sg_r * 16u + r];
#endif
#if defined(PIE_BIASED)
#if defined(PIE_TABLED)
                v += TBIAS(col);
#else
                v += slot_at(bias, e * n + col);
#endif
#endif
                slot_put(y, row * n + col, v);
            }
        }
    }
}

#else

#define PIE_BN 32u
#define PIE_THREADS 128u
#define PIE_PER ((uint(PIE_BM) * PIE_BN) / PIE_THREADS)

groupshared float xs[uint(PIE_BM) * CM_BK];
groupshared float ws[PIE_BN * CM_BK];

[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint flat = local.x + 32u * local.y;
    uint tile = group.y;
    int expert = tile_expert[tile];
    if (expert < 0) return;
    uint e = uint(expert);
#if defined(PIE_TABLED)
    pie_xt_at(e, params.atom_first, params.seg_words, params.unit_words, params.atom_words);
    if (params.count != 0u && group.x == 0u && local.x == 0u && local.y == 0u) {
        pie_xt_count(e, params.atom_first);
    }
#endif
    uint row0 = tile * uint(PIE_BM);
    uint col0 = group.x * PIE_BN;
    uint k = uint(params.k);
    uint n = uint(params.n);

    float acc[PIE_PER];
    [ForceUnroll] for (uint p = 0u; p < PIE_PER; p++) acc[p] = 0.0;

    for (uint k0 = 0u; k0 < k; k0 += CM_BK) {
        GroupMemoryBarrierWithGroupSync();
        for (uint i = flat; i < uint(PIE_BM) * CM_BK; i += PIE_THREADS) {
            uint r = i / CM_BK;
            uint kk = i - r * CM_BK;
            xs[i] = slot_at(x, (row0 + r) * k + k0 + kk);
        }
#if defined(PIE_MXFP4)
        for (uint i = flat; i < PIE_BN * 4u; i += PIE_THREADS) {
            uint c = i >> 2u;
            uint wi = i & 3u;
            uint col = col0 + c;
            if (col < n) {
#if defined(PIE_TABLED)
                uint word = TW(col * (k / 8u) + k0 / 8u + wi);
                float scale = mxfp4_block_scale(TS_BYTE(col * (k / 32u) + k0 / 32u));
#else
                uint row = e * n + col;
                uint word = w[row * (k / 8u) + k0 / 8u + wi];
                float scale = mxfp4_block_scale(uint(scales[row * (k / 32u) + k0 / 32u]));
#endif
                [ForceUnroll] for (uint j = 0u; j < 8u; j++) {
                    ws[c * CM_BK + wi * 8u + j] = mxfp4_code((word >> (4u * j)) & 0xfu) * scale;
                }
            } else {
                [ForceUnroll] for (uint j = 0u; j < 8u; j++) ws[c * CM_BK + wi * 8u + j] = 0.0;
            }
        }
#else
        uint cpw = uint(PIE_CODES_PER_WORD);
        uint words_per_block = CM_BK / cpw;
        uint wpr = k * uint(PIE_BITS) / 32u;
        uint gpr = k / uint(PIE_GROUP);
        uint g = k0 / uint(PIE_GROUP);
        for (uint i = flat; i < PIE_BN * words_per_block; i += PIE_THREADS) {
            uint c = i / words_per_block;
            uint wi = i - c * words_per_block;
            uint col = col0 + c;
            if (col < n) {
#if defined(PIE_TABLED)
                uint word = TW(col * wpr + k0 / cpw + wi);
                float s = TS_BF16(col * gpr + g);
                float b = TB_BF16(col * gpr + g);
#else
                uint row = e * n + col;
                uint word = w[row * wpr + k0 / cpw + wi];
                float s = slot_at(scales, row * gpr + g);
                float b = slot_at(biases, row * gpr + g);
#endif
                [ForceUnroll] for (uint q = 0u; q < cpw; q++) {
                    ws[c * CM_BK + wi * cpw + q] = affine_code(word, q) * s + b;
                }
            } else {
                [ForceUnroll] for (uint q = 0u; q < cpw; q++) ws[c * CM_BK + wi * cpw + q] = 0.0;
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint p = 0u; p < PIE_PER; p++) {
            uint idx = flat + p * PIE_THREADS;
            uint r = idx / PIE_BN;
            uint c = idx - r * PIE_BN;
            float sum = 0.0;
            [ForceUnroll] for (uint kk = 0u; kk < CM_BK; kk++) {
                sum += xs[r * CM_BK + kk] * ws[c * CM_BK + kk];
            }
            acc[p] += sum;
        }
    }

    [ForceUnroll] for (uint p = 0u; p < PIE_PER; p++) {
        uint idx = flat + p * PIE_THREADS;
        uint r = idx / PIE_BN;
        uint c = idx - r * PIE_BN;
        uint row = row0 + r;
        uint col = col0 + c;
        if (col < n) {
            float v = acc[p];
#if defined(PIE_BIASED) && defined(PIE_TABLED)
            v += TBIAS(col);
#elif defined(PIE_BIASED)
            v += slot_at(bias, e * n + col);
#endif
            slot_put(y, row * n + col, v);
        }
    }
}
#endif

#else

#define PIE_BK 32u
#define PIE_BN 32u
#define PIE_QUADS (PIE_BN / 4u)
#define PIE_ROWS4 (uint(PIE_BM) / 4u)
#define PIE_THREADS (PIE_ROWS4 * PIE_QUADS)

#if defined(PIE_TABLED)
[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> y;
[[vk::binding(2)]] StructuredBuffer<int> tile_expert;
PIE_EXPERT_TABLE(3)

struct Params {
    int k;
    int n;
    uint seg_words;
    uint unit_words;
    uint atom_words;
    uint atom_first;
    uint origin_w;
    uint origin_s;
    uint origin_b;
    uint origin_bias;
    uint count;
};
PIE_PARAMS(11, Params, params);
#else
[[vk::binding(0)]] StructuredBuffer<uint> w;
[[vk::binding(1)]] StructuredBuffer<uint> scales;
[[vk::binding(2)]] StructuredBuffer<uint> biases;
[[vk::binding(3)]] StructuredBuffer<uint> x;
[[vk::binding(4)]] RWStructuredBuffer<uint> y;
[[vk::binding(5)]] StructuredBuffer<uint> bias;
[[vk::binding(6)]] StructuredBuffer<int> tile_expert;

struct Params {
    int k;
    int n;
};
PIE_PARAMS(7, Params, params);
#endif

groupshared float4 xs[PIE_BK * PIE_ROWS4];
groupshared float4 ws[PIE_BK * PIE_QUADS];
// The tile's expert, made workgroup-uniform: barriers follow the branch on it.
groupshared int tile_owner;

[numthreads(32, PIE_THREADS / 32u, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint flat = local.x + 32u * local.y;
    uint tile = group.y;
    if (flat == 0u) {
        tile_owner = tile_expert[tile];
    }
    GroupMemoryBarrierWithGroupSync();
    int expert = workgroupUniformLoad(tile_owner);
    if (expert < 0) {
        return;
    }
    uint e = uint(expert);
#if defined(PIE_TABLED)
    pie_xt_at(e, params.atom_first, params.seg_words, params.unit_words, params.atom_words);
    if (params.count != 0u && group.x == 0u && flat == 0u) {
        pie_xt_count(e, params.atom_first);
    }
#endif
    uint row0 = tile * uint(PIE_BM);
    uint col0 = group.x * PIE_BN;
    uint k = uint(params.k);
    uint n = uint(params.n);

    uint cq = flat % PIE_QUADS;
    uint rg = flat / PIE_QUADS;
    uint r0 = rg * 4u;

    float4 acc[4];
    [ForceUnroll] for (uint i = 0u; i < 4u; i++) acc[i] = float4(0.0, 0.0, 0.0, 0.0);

    for (uint k0 = 0u; k0 < k; k0 += PIE_BK) {
        GroupMemoryBarrierWithGroupSync();
        for (uint i = flat; i < PIE_ROWS4 * (PIE_BK / 2u); i += PIE_THREADS) {
            uint rq = i / (PIE_BK / 2u);
            uint kk = (i - rq * (PIE_BK / 2u)) * 2u;
            float4 lo;
            float4 hi;
            [ForceUnroll] for (uint j = 0u; j < 4u; j++) {
                uint at = (row0 + rq * 4u + j) * k + k0 + kk;
                lo[j] = bf16_at(x, at);
                hi[j] = bf16_at(x, at + 1u);
            }
            xs[kk * PIE_ROWS4 + rq] = lo;
            xs[(kk + 1u) * PIE_ROWS4 + rq] = hi;
        }
#if defined(PIE_MXFP4)
        for (uint i = flat; i < PIE_QUADS * 4u; i += PIE_THREADS) {
            uint cq4 = i >> 2;
            uint wi = i & 3u;
            uint col = col0 + cq4 * 4u;
            uint4 word = uint4(0u, 0u, 0u, 0u);
            float4 sc = float4(0.0, 0.0, 0.0, 0.0);
            [ForceUnroll] for (uint j = 0u; j < 4u; j++) {
                uint c = col + j;
                if (c < n) {
#if defined(PIE_TABLED)
                    word[j] = TW(c * (k >> 3) + (k0 >> 3) + wi);
                    sc[j] = mxfp4_block_scale(TS_BYTE(c * (k >> 5) + (k0 >> 5)));
#else
                    uint row = e * n + c;
                    word[j] = w[row * (k >> 3) + (k0 >> 3) + wi];
                    uint sb = row * (k >> 5) + (k0 >> 5);
                    sc[j] = mxfp4_block_scale((scales[sb >> 2] >> ((sb & 3u) * 8u)) & 0xffu);
#endif
                }
            }
            for (uint j = 0u; j < 8u; j++) {
                float4 code = float4(mxfp4_code_of(word.x, j), mxfp4_code_of(word.y, j),
                                     mxfp4_code_of(word.z, j), mxfp4_code_of(word.w, j));
                ws[(wi * 8u + j) * PIE_QUADS + cq4] = code * sc;
            }
        }
#else
        uint cpw = 32u / uint(PIE_BITS);
        uint words_per_block = PIE_BK / cpw;
        uint wpr = k * uint(PIE_BITS) / 32u;
        uint gpr = k / uint(PIE_GROUP);
        uint g = k0 / uint(PIE_GROUP);
        for (uint i = flat; i < PIE_QUADS * words_per_block; i += PIE_THREADS) {
            uint cq4 = i / words_per_block;
            uint wi = i - cq4 * words_per_block;
            uint col = col0 + cq4 * 4u;
            uint4 word = uint4(0u, 0u, 0u, 0u);
            float4 sc = float4(0.0, 0.0, 0.0, 0.0);
            float4 bi = float4(0.0, 0.0, 0.0, 0.0);
            [ForceUnroll] for (uint j = 0u; j < 4u; j++) {
                uint c = col + j;
                if (c < n) {
#if defined(PIE_TABLED)
                    word[j] = TW(c * wpr + k0 / cpw + wi);
                    sc[j] = TS_BF16(c * gpr + g);
                    bi[j] = TB_BF16(c * gpr + g);
#else
                    uint row = e * n + c;
                    word[j] = w[row * wpr + k0 / cpw + wi];
                    uint si = row * gpr + g;
                    sc[j] = bf16_at(scales, si);
                    bi[j] = bf16_at(biases, si);
#endif
                }
            }
            for (uint q = 0u; q < cpw; q++) {
                float4 code = float4(affine_code(word.x, q), affine_code(word.y, q),
                                     affine_code(word.z, q), affine_code(word.w, q));
                ws[(wi * cpw + q) * PIE_QUADS + cq4] = code * sc + bi;
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0u; kk < PIE_BK; kk++) {
            float4 wv = ws[kk * PIE_QUADS + cq];
            float4 xv = xs[kk * PIE_ROWS4 + rg];
            acc[0] += xv.x * wv;
            acc[1] += xv.y * wv;
            acc[2] += xv.z * wv;
            acc[3] += xv.w * wv;
        }
    }

    uint col = col0 + cq * 4u;
    [ForceUnroll] for (uint i = 0u; i < 4u; i++) {
        uint row = row0 + r0 + i;
        float4 v = acc[i];
#if defined(PIE_BIASED)
#if defined(PIE_TABLED)
        v += float4(TBIAS(col), TBIAS(col + 1u), TBIAS(col + 2u), TBIAS(col + 3u));
#else
        uint b0 = e * n + col;
        v += float4(bf16_at(bias, b0), bf16_at(bias, b0 + 1u), bf16_at(bias, b0 + 2u),
                    bf16_at(bias, b0 + 3u));
#endif
#endif
        uint at = row * n + col;
        if (col < n) {
            y[at >> 1] = pack_bf16(v.x, v.y);
        }
        if (col + 2u < n) {
            y[(at + 2u) >> 1] = pack_bf16(v.z, v.w);
        }
    }
}

#endif

// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_4_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_8_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_8_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_4_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_8_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_8_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_64_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_64_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_32_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_32_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_affine_bf16_gs_128_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_16_bn_32 PIE_BM=16 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_16_bn_64 PIE_BM=16 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_32_bn_32 PIE_BM=32 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_32_bn_64 PIE_BM=32 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_64_bn_32 PIE_BM=64 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_affine_bias_bf16_gs_128_b_2_bm_64_bn_64 PIE_BM=64 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_mxfp4_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_MXFP4=1 PIE_BIASED=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_8_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_8_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_4_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=4 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_8_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_8_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=8 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_64_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_64_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=64 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_32_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_32_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=32 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_moe_select_tiled_tabled_affine_bf16_gs_128_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_16_bn_32 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_16_bn_64 PIE_BM=16 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_32_bn_32 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_32_bn_64 PIE_BM=32 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_64_bn_32 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1
// pie:instantiate linear_moe_select_tiled_tabled_affine_bias_bf16_gs_128_b_2_bm_64_bn_64 PIE_BM=64 PIE_TABLED=1 PIE_GROUP=128 PIE_BITS=2 PIE_BIASED=1 PIE_TIER=coopmat PIE_TARGET=spirv
