#include "prim/affine.slang"
#include "prim/ieee.slang"
#include "prim/params.slang"
#include "prim/slot16.slang"
#if !defined(PIE_COOPMAT)
#ifndef PIE_BM
#error "a tiled qmm is compiled at a row tile: -DPIE_BM=32"
#endif
#ifndef PIE_BN
#error "a tiled qmm is compiled at a column tile: -DPIE_BN=32"
#endif
#else
#define PIE_BM 64
#define PIE_BN 64
#endif

#define PIE_BK 32
#if PIE_BM < 16
#define PIE_WM 1
#else
#define PIE_WM 2
#endif
#define PIE_THREADS (32 * 2 * PIE_WM)
#define PIE_PER ((PIE_BM * PIE_BN) / PIE_THREADS)
#if (PIE_BM * PIE_BN) % PIE_THREADS != 0
#error "the tile is not a whole number of outputs per thread"
#endif
#if PIE_GROUP % PIE_BK != 0
#error "a K block must not straddle a scale group"
#endif

[[vk::binding(0)]] StructuredBuffer<uint> w;
PIE_SLOTS_RO(1, scales);
PIE_SLOTS_RO(2, biases);
#if !defined(PIE_COOPMAT)
PIE_SLOTS_RO(3, x);
#endif
PIE_SLOTS_RW(4, y);

struct Params {
    int k;
    int n;
    int m;
};
PIE_PARAMS_FIRED(5, Params, params);

#if defined(PIE_COOPMAT)

// A 64x64 tile of the output multiplied as f16 and summed in f32: four
// subgroups, each 16 rows by the tile's 64 columns. Both sides are copied
// through workgroup memory in 32 columns of K at a time, two f16 a word: the
// activations 128 bits a load, the codes dequantized, a group's scale and
// zero point read once a group. K is a multiple of 32.
//
// A row past f16's range is scaled into it. The tile is first walked as if
// none were, each row's largest activation noted on the way; where one is,
// it is walked once more with each such row's scale.
//
// Tiles run along the columns first, or down the rows (PIE_ROWS_FIRST): the
// host picks by the bytes of either side.

using namespace linalg;
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatAcc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(3)]] StructuredBuffer<uint4> x8;

#define CM_TILE 64u
#define CM_BK 32u
#define CM_THREADS 128u
// The 128-bit words of a line's 32 columns of K, eight f16 each, and the
// lines an invocation fills, 32 apart.
#define CM_WORDS 4u
#define CM_LINES 2u
// The bits of 32768, the largest activation taken as it is.
#define CM_FAR 0x47000000u

// (A matrix is loaded from and stored to 16 byte boundaries, which an array
// keeps by its elements alone.)
groupshared uint4 xs[CM_TILE * CM_WORDS];
groupshared uint4 ws[CM_TILE * CM_WORDS];
groupshared float4 sums[4u * 64u];
groupshared uint tops[CM_TILE * CM_WORDS];
groupshared float row_scale[CM_TILE];
groupshared Atomic<uint> scaled;

// The bits of the largest magnitude of eight bf16 values.
uint largest(uint4 v) {
    uint4 top = max((v << 16) & 0x7fff0000u, v & 0x7fff0000u);
    return max(max(top.x, top.y), max(top.z, top.w));
}

[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint lane = local.x;
    uint sg = local.y;
    uint flat = lane + 32u * sg;
#if defined(PIE_ROWS_FIRST)
    uint row0 = group.x * CM_TILE;
    uint col0 = group.y * CM_TILE;
#else
    uint row0 = group.y * CM_TILE;
    uint col0 = group.x * CM_TILE;
#endif
    uint k = uint(params.k);
    uint n = uint(params.n);
    uint m = uint(PIE_FIRE(m));
    uint cpw = uint(PIE_CODES_PER_WORD);
    uint wpr = k / cpw;
    uint gpr = k / uint(PIE_GROUP);
    uint line = flat / CM_WORDS;
    uint word = flat % CM_WORDS;

    float scale[CM_LINES];
    [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) scale[i] = 1.0;
    MatAcc acc[4];
    for (uint walk = 0u; walk < 2u; walk++) {
        [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) acc[ni] = MatAcc(0.0);
        uint top[CM_LINES];
        [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) top[i] = 0u;

        for (uint g = 0u; g < gpr; g++) {
            float s[CM_LINES];
            float b[CM_LINES];
            [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) {
                uint col = col0 + line + 32u * i;
                s[i] = col < n ? slot_at(scales, col * gpr + g) : 0.0;
                b[i] = col < n ? slot_at(biases, col * gpr + g) : 0.0;
            }
            [ForceUnroll] for (uint block = 0u; block < uint(PIE_GROUP) / CM_BK; block++) {
                uint first = (g * (uint(PIE_GROUP) / CM_BK) + block) * CM_WORDS + word;
                GroupMemoryBarrierWithGroupSync();
                [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) {
                    uint e = flat + CM_THREADS * i;
                    uint row = row0 + line + 32u * i;
                    uint4 v = row < m ? x8[row * (k / 8u) + first] : uint4(0u);
                    top[i] = max(top[i], largest(v));
                    float4 lo = asfloat(v << 16) * scale[i];
                    float4 hi = asfloat(v & 0xffff0000u) * scale[i];
                    xs[e] = uint4(pack_half(lo.x, hi.x), pack_half(lo.y, hi.y),
                                  pack_half(lo.z, hi.z), pack_half(lo.w, hi.w));

                    uint col = col0 + line + 32u * i;
                    uint4 weights = uint4(0u);
                    if (col < n) {
                        uint held = 0u;
                        [ForceUnroll] for (uint p = 0u; p < 4u; p++) {
                            uint at = 8u * first + 2u * p;
                            if (p == 0u || (2u * p) % cpw == 0u) held = w[col * wpr + at / cpw];
                            weights[p] = pack_half(affine_code(held, at % cpw) * s[i] + b[i],
                                                   affine_code(held, at % cpw + 1u) * s[i] + b[i]);
                        }
                    }
                    ws[e] = weights;
                }
                GroupMemoryBarrierWithGroupSync();
                [ForceUnroll] for (uint at = 0u; at < CM_WORDS; at += 2u) {
                    MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(xs, sg * 16u * CM_WORDS + at, CM_WORDS);
                    [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) {
                        MatB bm = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(ws, ni * 16u * CM_WORDS + at, CM_WORDS);
                        acc[ni] = coopMatMulAdd<float, false>(a, bm, acc[ni]);
                    }
                }
            }
        }
        if (walk == 1u) break;

        [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) tops[flat + CM_THREADS * i] = top[i];
        if (flat == 0u) scaled.store(0u);
        GroupMemoryBarrierWithGroupSync();
        if (flat < CM_TILE) {
            uint most = 0u;
            [ForceUnroll] for (uint i = 0u; i < CM_WORDS; i++) most = max(most, tops[flat * CM_WORDS + i]);
            float fits = 1.0;
            if (most > CM_FAR && ieee_finite(asfloat(most))) {
                fits = exp2(-ceil(log2(asfloat(most) / 32768.0)));
                scaled.or(1u);
            }
            row_scale[flat] = fits;
        }
        GroupMemoryBarrierWithGroupSync();
        if (scaled.load() == 0u) break;
        [ForceUnroll] for (uint i = 0u; i < CM_LINES; i++) scale[i] = row_scale[line + 32u * i];
    }

    [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) {
        GroupMemoryBarrierWithGroupSync();
        acc[ni].Store<CoopMatMatrixLayout.RowMajor>(sums, sg * 64u, 4u);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < 8u; i++) {
            uint e = lane + i * 32u;
            uint r = e >> 4u;
            uint c = e & 15u;
            uint row = row0 + sg * 16u + r;
            uint col = col0 + ni * 16u + c;
            if (row < m && col < n) {
                slot_put(y, row * n + col, sums[sg * 64u + e / 4u][e % 4u] / row_scale[sg * 16u + r]);
            }
        }
    }
}

#else

groupshared float xs[PIE_BM * PIE_BK];
groupshared float ws[PIE_BN * PIE_BK];

[numthreads(32, 2, PIE_WM)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint flat = local.x + 32u * local.y + 64u * local.z;
    uint row0 = group.y * uint(PIE_BM);
    uint col0 = group.x * uint(PIE_BN);
    uint k = uint(params.k);
    uint n = uint(params.n);
    uint m = uint(PIE_FIRE(m));
    uint cpw = uint(PIE_CODES_PER_WORD);
    uint wpr = k * uint(PIE_BITS) / 32u;
    uint gpr = k / uint(PIE_GROUP);
    uint words_per_block = uint(PIE_BK) / cpw;

    float acc[PIE_PER];
    [ForceUnroll] for (uint p = 0u; p < uint(PIE_PER); p++) acc[p] = 0.0;

    for (uint k0 = 0u; k0 < k; k0 += uint(PIE_BK)) {
        GroupMemoryBarrierWithGroupSync();
        for (uint i = flat; i < uint(PIE_BM * PIE_BK); i += uint(PIE_THREADS)) {
            uint r = i / uint(PIE_BK);
            uint kk = i - r * uint(PIE_BK);
            uint row = row0 + r;
            xs[i] = row < m ? slot_at(x, row * k + k0 + kk) : 0.0;
        }
        uint g = k0 / uint(PIE_GROUP);
        for (uint i = flat; i < uint(PIE_BN) * words_per_block; i += uint(PIE_THREADS)) {
            uint c = i / words_per_block;
            uint wi = i - c * words_per_block;
            uint col = col0 + c;
            if (col < n) {
                uint word = w[col * wpr + k0 / cpw + wi];
                float s = slot_at(scales, col * gpr + g);
                float b = slot_at(biases, col * gpr + g);
                [ForceUnroll] for (uint q = 0u; q < cpw; q++) {
                    ws[c * uint(PIE_BK) + wi * cpw + q] = affine_code(word, q) * s + b;
                }
            } else {
                [ForceUnroll] for (uint q = 0u; q < cpw; q++) {
                    ws[c * uint(PIE_BK) + wi * cpw + q] = 0.0;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint p = 0u; p < uint(PIE_PER); p++) {
            uint idx = flat + p * uint(PIE_THREADS);
            uint r = idx / uint(PIE_BN);
            uint c = idx - r * uint(PIE_BN);
            float sum = 0.0;
            [ForceUnroll] for (uint kk = 0u; kk < uint(PIE_BK); kk++) {
                sum += xs[r * uint(PIE_BK) + kk] * ws[c * uint(PIE_BK) + kk];
            }
            acc[p] += sum;
        }
    }

    [ForceUnroll] for (uint p = 0u; p < uint(PIE_PER); p++) {
        uint idx = flat + p * uint(PIE_THREADS);
        uint r = idx / uint(PIE_BN);
        uint c = idx - r * uint(PIE_BN);
        uint row = row0 + r;
        uint col = col0 + c;
        if (row < m && col < n) {
            slot_put(y, row * n + col, acc[p]);
        }
    }
}

#endif

// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_8_bn_16 PIE_GROUP=32 PIE_BITS=2 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_8_bn_32 PIE_GROUP=32 PIE_BITS=2 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_16_bn_16 PIE_GROUP=32 PIE_BITS=2 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_16_bn_32 PIE_GROUP=32 PIE_BITS=2 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_32_bn_16 PIE_GROUP=32 PIE_BITS=2 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_32_bn_32 PIE_GROUP=32 PIE_BITS=2 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_64_bn_16 PIE_GROUP=32 PIE_BITS=2 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_64_bn_32 PIE_GROUP=32 PIE_BITS=2 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_8_bn_16 PIE_GROUP=32 PIE_BITS=4 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_8_bn_32 PIE_GROUP=32 PIE_BITS=4 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_16_bn_16 PIE_GROUP=32 PIE_BITS=4 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_16_bn_32 PIE_GROUP=32 PIE_BITS=4 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_32_bn_16 PIE_GROUP=32 PIE_BITS=4 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_32_bn_32 PIE_GROUP=32 PIE_BITS=4 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_64_bn_16 PIE_GROUP=32 PIE_BITS=4 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_64_bn_32 PIE_GROUP=32 PIE_BITS=4 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_8_bn_16 PIE_GROUP=32 PIE_BITS=8 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_8_bn_32 PIE_GROUP=32 PIE_BITS=8 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_16_bn_16 PIE_GROUP=32 PIE_BITS=8 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_16_bn_32 PIE_GROUP=32 PIE_BITS=8 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_32_bn_16 PIE_GROUP=32 PIE_BITS=8 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_32_bn_32 PIE_GROUP=32 PIE_BITS=8 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_64_bn_16 PIE_GROUP=32 PIE_BITS=8 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_64_bn_32 PIE_GROUP=32 PIE_BITS=8 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_8_bn_16 PIE_GROUP=64 PIE_BITS=2 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_8_bn_32 PIE_GROUP=64 PIE_BITS=2 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_16_bn_16 PIE_GROUP=64 PIE_BITS=2 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_16_bn_32 PIE_GROUP=64 PIE_BITS=2 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_32_bn_16 PIE_GROUP=64 PIE_BITS=2 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_32_bn_32 PIE_GROUP=64 PIE_BITS=2 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_64_bn_16 PIE_GROUP=64 PIE_BITS=2 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_64_bn_32 PIE_GROUP=64 PIE_BITS=2 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_8_bn_16 PIE_GROUP=64 PIE_BITS=4 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_8_bn_32 PIE_GROUP=64 PIE_BITS=4 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_16_bn_16 PIE_GROUP=64 PIE_BITS=4 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_16_bn_32 PIE_GROUP=64 PIE_BITS=4 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_32_bn_16 PIE_GROUP=64 PIE_BITS=4 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_32_bn_32 PIE_GROUP=64 PIE_BITS=4 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_64_bn_16 PIE_GROUP=64 PIE_BITS=4 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_64_bn_32 PIE_GROUP=64 PIE_BITS=4 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_8_bn_16 PIE_GROUP=64 PIE_BITS=8 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_8_bn_32 PIE_GROUP=64 PIE_BITS=8 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_16_bn_16 PIE_GROUP=64 PIE_BITS=8 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_16_bn_32 PIE_GROUP=64 PIE_BITS=8 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_32_bn_16 PIE_GROUP=64 PIE_BITS=8 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_32_bn_32 PIE_GROUP=64 PIE_BITS=8 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_64_bn_16 PIE_GROUP=64 PIE_BITS=8 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_64_bn_32 PIE_GROUP=64 PIE_BITS=8 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_8_bn_16 PIE_GROUP=128 PIE_BITS=2 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_8_bn_32 PIE_GROUP=128 PIE_BITS=2 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_16_bn_16 PIE_GROUP=128 PIE_BITS=2 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_16_bn_32 PIE_GROUP=128 PIE_BITS=2 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_32_bn_16 PIE_GROUP=128 PIE_BITS=2 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_32_bn_32 PIE_GROUP=128 PIE_BITS=2 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_64_bn_16 PIE_GROUP=128 PIE_BITS=2 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_64_bn_32 PIE_GROUP=128 PIE_BITS=2 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_8_bn_16 PIE_GROUP=128 PIE_BITS=4 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_8_bn_32 PIE_GROUP=128 PIE_BITS=4 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_16_bn_16 PIE_GROUP=128 PIE_BITS=4 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_16_bn_32 PIE_GROUP=128 PIE_BITS=4 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_32_bn_16 PIE_GROUP=128 PIE_BITS=4 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_32_bn_32 PIE_GROUP=128 PIE_BITS=4 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_64_bn_16 PIE_GROUP=128 PIE_BITS=4 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_64_bn_32 PIE_GROUP=128 PIE_BITS=4 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_8_bn_16 PIE_GROUP=128 PIE_BITS=8 PIE_BM=8 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_8_bn_32 PIE_GROUP=128 PIE_BITS=8 PIE_BM=8 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_16_bn_16 PIE_GROUP=128 PIE_BITS=8 PIE_BM=16 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_16_bn_32 PIE_GROUP=128 PIE_BITS=8 PIE_BM=16 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_32_bn_16 PIE_GROUP=128 PIE_BITS=8 PIE_BM=32 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_32_bn_32 PIE_GROUP=128 PIE_BITS=8 PIE_BM=32 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_64_bn_16 PIE_GROUP=128 PIE_BITS=8 PIE_BM=64 PIE_BN=16 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_64_bn_32 PIE_GROUP=128 PIE_BITS=8 PIE_BM=64 PIE_BN=32 PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_64_bn_64 PIE_GROUP=32 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_2_bm_64_bn_64_rows PIE_GROUP=32 PIE_BITS=2 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_64_bn_64 PIE_GROUP=32 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_4_bm_64_bn_64_rows PIE_GROUP=32 PIE_BITS=4 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_64_bn_64 PIE_GROUP=32 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_32_b_8_bm_64_bn_64_rows PIE_GROUP=32 PIE_BITS=8 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_64_bn_64 PIE_GROUP=64 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_2_bm_64_bn_64_rows PIE_GROUP=64 PIE_BITS=2 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_64_bn_64 PIE_GROUP=64 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_4_bm_64_bn_64_rows PIE_GROUP=64 PIE_BITS=4 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_64_bn_64 PIE_GROUP=64 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_64_b_8_bm_64_bn_64_rows PIE_GROUP=64 PIE_BITS=8 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_64_bn_64 PIE_GROUP=128 PIE_BITS=2 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_2_bm_64_bn_64_rows PIE_GROUP=128 PIE_BITS=2 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_64_bn_64 PIE_GROUP=128 PIE_BITS=4 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_4_bm_64_bn_64_rows PIE_GROUP=128 PIE_BITS=4 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_64_bn_64 PIE_GROUP=128 PIE_BITS=8 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_qmm_tiled_bf16_gs_128_b_8_bm_64_bn_64_rows PIE_GROUP=128 PIE_BITS=8 PIE_ROWS_FIRST=1 PIE_TIER=coopmat PIE_TARGET=spirv
