#include "prim/ieee.slang"
#include "prim/params.slang"
#include "prim/slot16.slang"
#if !defined(PIE_GEMV_V) && !defined(PIE_BF16_MATRIX)
PIE_SLOTS_RO(0, x);
PIE_SLOTS_RO(1, w);
#endif
PIE_SLOTS_RW(2, out_);

struct Params {
    int m;
    int n;
    int k;
    // M as a constant of the commands, or 0: a fire of at most the vector
    // kernel's widest row tile carries its rows so (a decode body, a small
    // mixed fire: no fire-block read on its hot path); a wider one reads M
    // from the fire block, so every row count of its rung is one body.
    int m_fixed;
    // The window's first row in the bound rows of x and the landing (both
    // the fire's whole): the fire's data.
    uint row0;
};
PIE_PARAMS_FIRED(3, Params, params);

uint gemm_m() {
    return params.m_fixed != 0 ? uint(params.m_fixed) : uint(PIE_FIRE(m));
}

// A window row's row in the bound rows.
uint bound_row(uint row) {
    return PIE_FIRE(row0) + row;
}

#if !defined(PIE_GEMV_V) && !defined(PIE_BF16_MATRIX)
float load_x(uint row, uint kk) {
    return slot_at(x, bound_row(row) * uint(params.k) + kk);
}

float load_w(uint col, uint kk) {
    return slot_at(w, col * uint(params.k) + kk);
}
#endif

void write_out(uint row, uint col, float acc) {
    if (row >= gemm_m() || col >= uint(params.n)) {
        return;
    }
    slot_put(out_, bound_row(row) * uint(params.n) + col, acc);
}

#if defined(PIE_GEMV)

#define PIE_KLANES 32u
#define PIE_NLANES 8u

groupshared float partial[PIE_KLANES * PIE_NLANES];

[numthreads(32, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 local : SV_GroupThreadID) {
    uint klane = local.x;
    uint clane = local.y;
    uint col = gid.y;
    uint row = gid.z;
    float acc = 0.0;
    if (col < uint(params.n) && row < gemm_m()) {
        uint k = uint(params.k);
        uint kk = klane;
        for (; kk + 3u * PIE_KLANES < k; kk += 4u * PIE_KLANES) {
            acc += load_x(row, kk) * load_w(col, kk);
            acc += load_x(row, kk + PIE_KLANES) * load_w(col, kk + PIE_KLANES);
            acc += load_x(row, kk + 2u * PIE_KLANES) * load_w(col, kk + 2u * PIE_KLANES);
            acc += load_x(row, kk + 3u * PIE_KLANES) * load_w(col, kk + 3u * PIE_KLANES);
        }
        for (; kk < k; kk += PIE_KLANES) {
            acc += load_x(row, kk) * load_w(col, kk);
        }
    }
    uint slot = clane * PIE_KLANES + klane;
    partial[slot] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = PIE_KLANES / 2u; step > 0u; step >>= 1u) {
        if (klane < step) {
            partial[slot] += partial[slot + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (klane == 0u) {
        write_out(row, col, partial[clane * PIE_KLANES]);
    }
}

#elif defined(PIE_GEMV_V)

[[vk::binding(0)]] StructuredBuffer<uint4> x4;
[[vk::binding(1)]] StructuredBuffer<uint4> w4;

#ifndef PIE_KLANES
#define PIE_KLANES 32u
#endif
#ifndef PIE_NLANES
#define PIE_NLANES 8u
#endif
#ifndef PIE_VROWS
#define PIE_VROWS 4u
#endif

groupshared float partial[PIE_NLANES * PIE_VROWS * PIE_KLANES];

float dot8(uint4 a, uint4 b) {
    float acc = 0.0;
    acc += asfloat(a.x << 16u) * asfloat(b.x << 16u);
    acc += asfloat(a.x & 0xffff0000u) * asfloat(b.x & 0xffff0000u);
    acc += asfloat(a.y << 16u) * asfloat(b.y << 16u);
    acc += asfloat(a.y & 0xffff0000u) * asfloat(b.y & 0xffff0000u);
    acc += asfloat(a.z << 16u) * asfloat(b.z << 16u);
    acc += asfloat(a.z & 0xffff0000u) * asfloat(b.z & 0xffff0000u);
    acc += asfloat(a.w << 16u) * asfloat(b.w << 16u);
    acc += asfloat(a.w & 0xffff0000u) * asfloat(b.w & 0xffff0000u);
    return acc;
}

[numthreads(PIE_KLANES, PIE_NLANES, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint klane = local.x;
    uint clane = local.y;
    uint col = group.x * PIE_NLANES + clane;
    // A row of workgroups a PIE_VROWS rows: this one's first and its count.
    uint row0 = group.y * PIE_VROWS;
    uint m = min(gemm_m() - min(row0, gemm_m()), PIE_VROWS);
    uint n = uint(params.n);
    uint k8 = uint(params.k) / 8u;
    float acc[PIE_VROWS];
    [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) acc[r] = 0.0;
    if (col < n) {
        uint wbase = col * k8;
        uint c = klane;

        for (; c + 3u * PIE_KLANES < k8; c += 4u * PIE_KLANES) {
            uint4 w0 = w4[wbase + c];
            uint4 w1 = w4[wbase + c + PIE_KLANES];
            uint4 w2 = w4[wbase + c + 2u * PIE_KLANES];
            uint4 w3 = w4[wbase + c + 3u * PIE_KLANES];
            [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) {
                if (r < m) {
                    uint xb = bound_row(row0 + r) * k8 + c;
                    acc[r] += dot8(x4[xb], w0) + dot8(x4[xb + PIE_KLANES], w1)
                        + dot8(x4[xb + 2u * PIE_KLANES], w2) + dot8(x4[xb + 3u * PIE_KLANES], w3);
                }
            }
        }
        for (; c < k8; c += PIE_KLANES) {
            uint4 wv = w4[wbase + c];
            [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) {
                if (r < m) acc[r] += dot8(x4[bound_row(row0 + r) * k8 + c], wv);
            }
        }
    }

    [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) {
        if (r < m) partial[(clane * PIE_VROWS + r) * PIE_KLANES + klane] = acc[r];
    }
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (uint step = PIE_KLANES / 2u; step > 0u; step >>= 1u) {
        if (klane < step) {
            [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) {
                if (r < m) {
                    uint at = (clane * PIE_VROWS + r) * PIE_KLANES;
                    partial[at + klane] += partial[at + klane + step];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (klane == 0u && col < n) {
        [ForceUnroll] for (uint r = 0u; r < PIE_VROWS; r++) {
            if (r < m) slot_put(out_, bound_row(row0 + r) * n + col, partial[(clane * PIE_VROWS + r) * PIE_KLANES]);
        }
    }
}

#elif defined(PIE_BF16_MATRIX)

// A 64x64 tile of the output multiplied as bf16 and summed in f32: four
// subgroups, each 16 rows by the tile's 64 columns. Both sides are copied
// through workgroup memory in 32 columns of K at a time, 128 bits a load and
// as they lie, so K is a multiple of 8; what lies past the rows, the columns
// or K is zero. The sums land by `write_out`, whose rounding is every
// kernel's. The grid walks the shorter side first, the rows where they are
// fewer than the columns (`PIE_ROWS_FIRST`): the longer side, which may pass
// the device's cache, is then read once. (On an L40S the other order took up
// to five times as long, loads from the buffers straight into matrices three
// times, and more than four sums a subgroup as much.)
using namespace linalg;
typealias MatA = CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatAcc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(0)]] StructuredBuffer<uint4> x8;
[[vk::binding(1)]] StructuredBuffer<uint4> w8;

#define BM_TILE 64u
#define BM_SUMS 4u
#define BM_THREADS 128u
// The 128-bit words of a row's 32 columns of K.
#define BM_WORDS 4u
// The columns of K a matrix sums over, in blocks of 32, before its sums are
// added to an invocation's own: the matrix unit cuts an f32 sum off as it adds
// (a tenth of a bf16 step short over 20,480 terms of one sign on an L40S, and
// a sum that cancels keeps what its parts lost), where a shader's rounds.
#define BM_PIECE 32u

// (A matrix is loaded from and stored to 16 byte boundaries, which an array
// keeps by its elements alone.)
groupshared uint4 xs[BM_TILE * BM_WORDS];
groupshared uint4 ws[BM_TILE * BM_WORDS];
groupshared float4 sums[BM_TILE * BM_TILE / 4u];

[Lanes(32)]
[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint flat = local.x + 32u * local.y;
    uint strip = local.y * 16u;
#if defined(PIE_ROWS_FIRST)
    uint row0 = group.x * BM_TILE;
    uint col0 = group.y * BM_TILE;
#else
    uint row0 = group.y * BM_TILE;
    uint col0 = group.x * BM_TILE;
#endif
    uint m = gemm_m();
    uint n = uint(params.n);
    uint k8 = uint(params.k) / 8u;
    uint x0 = bound_row(row0) * k8;
    if (row0 >= m) {
        return;
    }

    MatAcc acc[BM_SUMS];
    [ForceUnroll] for (uint c = 0u; c < BM_SUMS; c++) acc[c] = MatAcc(0.0);

    float total[BM_TILE * BM_TILE / BM_THREADS];
    [ForceUnroll] for (uint i = 0u; i < BM_TILE * BM_TILE / BM_THREADS; i++) total[i] = 0.0;

    for (uint first = 0u; first < k8; first += BM_WORDS) {
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < BM_TILE * BM_WORDS / BM_THREADS; i++) {
            uint e = flat + i * BM_THREADS;
            uint line = e / BM_WORDS;
            uint word = first + e % BM_WORDS;
            bool held = word < k8;
            xs[e] = held && row0 + line < m ? x8[x0 + line * k8 + word] : uint4(0u);
            ws[e] = held && col0 + line < n ? w8[(col0 + line) * k8 + word] : uint4(0u);
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint at = 0u; at < BM_WORDS; at += 2u) {
            MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(xs, strip * BM_WORDS + at, BM_WORDS);
            [ForceUnroll] for (uint c = 0u; c < BM_SUMS; c++) {
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(ws, c * 16u * BM_WORDS + at, BM_WORDS);
                acc[c] = coopMatMulAdd<float, false>(a, b, acc[c]);
            }
        }
        if ((first / BM_WORDS + 1u) % BM_PIECE == 0u || first + BM_WORDS >= k8) {
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll] for (uint c = 0u; c < BM_SUMS; c++) {
                acc[c].Store<CoopMatMatrixLayout.RowMajor>(sums, (strip * BM_TILE + c * 16u) / 4u, BM_TILE / 4u);
                acc[c] = MatAcc(0.0);
            }
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll] for (uint i = 0u; i < BM_TILE * BM_TILE / BM_THREADS; i++) {
                total[i] += sums[(flat + i * BM_THREADS) / 4u][flat % 4u];
            }
        }
    }

    [ForceUnroll] for (uint i = 0u; i < BM_TILE * BM_TILE / BM_THREADS; i++) {
        uint e = flat + i * BM_THREADS;
        write_out(row0 + e / BM_TILE, col0 + e % BM_TILE, total[i]);
    }
}

#elif defined(PIE_COOPMAT)

using namespace linalg;
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatAcc = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

#define CM_BM 64u
#define CM_BN 64u
#define CM_BK 32u
#define CM_THREADS 128u
#define CM_SUBGROUPS 4u

// Eight f16 an element, and four sums. (A matrix is loaded from and stored to
// 16 byte boundaries, which an array keeps by its elements alone.)
groupshared uint4 sa[CM_BM * CM_BK / 8u];
groupshared uint4 sb[CM_BN * CM_BK / 8u];
groupshared float4 sc[CM_SUBGROUPS * 64u];
groupshared float row_scale[CM_BM];
groupshared float row_max[CM_BM * 2u];

[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint lane = local.x;
    uint sg = local.y;
    uint flat = lane + 32u * sg;
    uint tile_row = group.y * CM_BM;
    uint tile_col = group.x * CM_BN;
    uint m = gemm_m();
    uint n = uint(params.n);
    uint k = uint(params.k);

    {
        uint r = flat >> 1u;
        uint half_ = flat & 1u;
        float amax = 0.0;
        uint row = tile_row + r;
        if (row < m) {
            for (uint kk = half_; kk < k; kk += 2u) {
                amax = max(amax, abs(load_x(row, kk)));
            }
        }
        row_max[flat] = amax;
    }
    GroupMemoryBarrierWithGroupSync();
    if (flat < CM_BM) {
        float amax = max(row_max[flat * 2u], row_max[flat * 2u + 1u]);
        float scale = 1.0;
        if (amax > 32768.0 && ieee_finite(amax)) {
            scale = exp2(-ceil(log2(amax / 32768.0)));
        }
        row_scale[flat] = scale;
    }
    GroupMemoryBarrierWithGroupSync();

    MatAcc acc[4];
    [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) acc[ni] = MatAcc(0.0);

    for (uint kb = 0u; kb < k; kb += CM_BK) {
        GroupMemoryBarrierWithGroupSync();
        // Two f16 a word.
        [ForceUnroll] for (uint i = 0u; i < CM_BM * CM_BK / 2u / CM_THREADS; i++) {
            uint e = 2u * (flat + i * CM_THREADS);
            uint r = e / CM_BK;
            uint kk = kb + e % CM_BK;
            uint row = tile_row + r;
            float lo = row < m && kk < k ? load_x(row, kk) * row_scale[r] : 0.0;
            float hi = row < m && kk + 1u < k ? load_x(row, kk + 1u) * row_scale[r] : 0.0;
            sa[e / 8u][e / 2u % 4u] = pack_half(lo, hi);
        }
        [ForceUnroll] for (uint i = 0u; i < CM_BN * CM_BK / 2u / CM_THREADS; i++) {
            uint e = 2u * (flat + i * CM_THREADS);
            uint kk = kb + e % CM_BK;
            uint col = tile_col + e / CM_BK;
            float lo = col < n && kk < k ? load_w(col, kk) : 0.0;
            float hi = col < n && kk + 1u < k ? load_w(col, kk + 1u) : 0.0;
            sb[e / 8u][e / 2u % 4u] = pack_half(lo, hi);
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint kk = 0u; kk < CM_BK; kk += 16u) {
            MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(sa, (sg * 16u * CM_BK + kk) / 8u, CM_BK / 8u);
            [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) {
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(sb, (ni * 16u * CM_BK + kk) / 8u, CM_BK / 8u);
                acc[ni] = coopMatMulAdd<float, false>(a, b, acc[ni]);
            }
        }
    }

    [ForceUnroll] for (uint ni = 0u; ni < 4u; ni++) {
        GroupMemoryBarrierWithGroupSync();
        acc[ni].Store<CoopMatMatrixLayout.RowMajor>(sc, sg * 64u, 4u);
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < 8u; i++) {
            uint e = lane + i * 32u;
            uint r = e >> 4u;
            uint c = e & 15u;
            uint row = tile_row + sg * 16u + r;
            uint col = tile_col + ni * 16u + c;
            write_out(row, col, sc[sg * 64u + e / 4u][e % 4u] / row_scale[sg * 16u + r]);
        }
    }
}

#else

#define PIE_BM 32u
#define PIE_BN 32u
#define PIE_BK 32u
#define PIE_BN4 (PIE_BN / 4u)
#define PIE_LANES 128u
#define PIE_RSTEP (PIE_LANES / PIE_BN4)

groupshared float xs[PIE_BM * PIE_BK];
groupshared float4 ws[PIE_BK * PIE_BN4];

[numthreads(32, 2, 2)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint flat = local.x + 32u * local.y + 64u * local.z;
    uint c4 = flat % PIE_BN4;
    uint r0 = flat / PIE_BN4;
    uint tile_row = group.y * PIE_BM;
    uint tile_col = group.x * PIE_BN;
    float4 acc0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 acc1 = float4(0.0, 0.0, 0.0, 0.0);
    for (uint kb = 0u; kb < uint(params.k); kb += PIE_BK) {
        uint kn = min(PIE_BK, uint(params.k) - kb);
        GroupMemoryBarrierWithGroupSync();
        for (uint e = flat; e < PIE_BM * PIE_BK; e += PIE_LANES) {
            uint r = e / PIE_BK;
            uint kk = e - r * PIE_BK;
            bool live = kk < kn && (tile_row + r) < gemm_m();
            xs[e] = live ? load_x(tile_row + r, kb + kk) : 0.0;
        }
        for (uint e = flat; e < PIE_BK * PIE_BN4; e += PIE_LANES) {
            uint kk = e / PIE_BN4;
            uint q = e - kk * PIE_BN4;
            float4 v = float4(0.0, 0.0, 0.0, 0.0);
            if (kk < kn) {
                uint col = tile_col + q * 4u;
                v.x = (col + 0u) < uint(params.n) ? load_w(col + 0u, kb + kk) : 0.0;
                v.y = (col + 1u) < uint(params.n) ? load_w(col + 1u, kb + kk) : 0.0;
                v.z = (col + 2u) < uint(params.n) ? load_w(col + 2u, kb + kk) : 0.0;
                v.w = (col + 3u) < uint(params.n) ? load_w(col + 3u, kb + kk) : 0.0;
            }
            ws[e] = v;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0u; kk < PIE_BK; kk++) {
            float4 wv = ws[kk * PIE_BN4 + c4];
            acc0 += xs[r0 * PIE_BK + kk] * wv;
            acc1 += xs[(r0 + PIE_RSTEP) * PIE_BK + kk] * wv;
        }
    }
    uint col = tile_col + c4 * 4u;
    write_out(tile_row + r0, col + 0u, acc0.x);
    write_out(tile_row + r0, col + 1u, acc0.y);
    write_out(tile_row + r0, col + 2u, acc0.z);
    write_out(tile_row + r0, col + 3u, acc0.w);
    write_out(tile_row + r0 + PIE_RSTEP, col + 0u, acc1.x);
    write_out(tile_row + r0 + PIE_RSTEP, col + 1u, acc1.y);
    write_out(tile_row + r0 + PIE_RSTEP, col + 2u, acc1.z);
    write_out(tile_row + r0 + PIE_RSTEP, col + 3u, acc1.w);
}

#endif

// pie:instantiate linear_gemm_gemv_bf16 PIE_GEMV=1 PIE_TARGET=spirv
// pie:instantiate linear_gemm_gemv_v_bf16 PIE_GEMV_V=1 PIE_TARGET=spirv
// pie:instantiate linear_gemm_gemv_v1_bf16 PIE_GEMV_V=1 PIE_VROWS=1u PIE_TARGET=spirv
// pie:instantiate linear_gemm_gemv_v8_bf16 PIE_GEMV_V=1 PIE_VROWS=8u PIE_TARGET=spirv
// pie:instantiate linear_gemm_gemv_v16_bf16 PIE_GEMV_V=1 PIE_VROWS=16u PIE_TARGET=spirv
// pie:instantiate linear_gemm_tiled_bf16 PIE_TARGET=spirv
// pie:instantiate linear_gemm_tiled_bm_64_bf16 PIE_TIER=coopmat PIE_TARGET=spirv
// pie:instantiate linear_gemm_tiled_bm_64_bf16 PIE_TIER=bf16matrix PIE_TARGET=spirv
// pie:instantiate linear_gemm_tiled_bm_64_rows_bf16 PIE_ROWS_FIRST=1 PIE_TIER=bf16matrix PIE_TARGET=spirv
