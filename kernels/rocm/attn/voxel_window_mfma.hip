#pragma once

#include "attn/voxel_window.hip"
#if defined(__GFX9__)
#include "prim/mfma.hip"
#endif

namespace pie::attn::voxel_window {

#if defined(__GFX9__)

// The lanes of a wavefront ordered among themselves: shared memory written
// before is read after.
__device__ __forceinline__ void wave_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Over bf16 rows on the matrix cores, `D` a multiple of 16: a wavefront takes
// 16 of the tile's voxels, and passes over the keys of frames none of them reads. K Qᵀ lands each lane the scores of its voxel, which are P's operand
// of P V as they lie; V stands transposed in shared memory. The softmax is
// online in f32, base 2; P rounds to bf16 for P V.
template <int D, int NT, int NH, int NW>
__global__ __launch_bounds__(NT * NH * NW * 4) void attention_mfma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    const int* __restrict__ grid,
    bf16* __restrict__ o,
    int lanes,
    int width,
    int first,
    int base,
    int st,
    int sh,
    int sw,
    float scale_log2)
{
    static_assert(D % 16 == 0 && NT * NH * NW % 16 == 0, "whole k steps, 16 voxels a wavefront");
    static_assert(kWave == 64, "a wavefront of the matrix cores");
    constexpr int THREADS = NT * NH * NW * 4;
    constexpr int KEYS = 32;
    constexpr int WAVES = NT * NH * NW / 16;
    __shared__ __align__(16) bf16 k_s[KEYS * D];
    __shared__ __align__(16) bf16 v_s[D * KEYS];
    __shared__ unsigned readers_s[KEYS];
    // What a voxel's lanes tell the lanes that hold its sums.
    __shared__ float told[WAVES][16];

    Tile<NT, NH, NW> tile;
    if (!tile_at(grid, lanes, first + static_cast<int>(blockIdx.x), base, st, sh, sw, tile)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int l = lane(), wave = tid / kWave, r = l % 16, quad = l / 16;
    const int head = static_cast<int>(blockIdx.y) * D;
    const int row = tile.row(wave * 16 + r);
    const unsigned mine = tile.reader(wave * 16 + r);

    mfma_ab qb[D / 16];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk)
        qb[kk] = row < 0 ? mfma_ab{0, 0, 0, 0}
                         : load4(q + static_cast<long long>(row) * width + head + 16 * kk + 4 * quad);
    mfma_cd acc[D / 16];
#pragma unroll
    for (int dt = 0; dt < D / 16; ++dt) acc[dt] = mfma_zero();
    float most = neg_inf(), sum = 0.f;

    const int keys = tile.keys();
    int reads, until;
    tile.span(wave * 16, wave * 16 + 15, reads, until);

    for (int at = 0; at < keys; at += KEYS) {
        __syncthreads();
        for (int i = tid; i < KEYS * (D / 8); i += THREADS) {
            const int key = i / (D / 8), c = (i - key * (D / 8)) * 8;
            const int j = at + key;
            Pack8<bf16> kv{}, vv{};
            if (j < keys) {
                const long long from = static_cast<long long>(tile.key(j)) * width + head + c;
                kv = *reinterpret_cast<const Pack8<bf16>*>(k + from);
                vv = *reinterpret_cast<const Pack8<bf16>*>(v + from);
            }
            *reinterpret_cast<Pack8<bf16>*>(k_s + key * D + c) = kv;
#pragma unroll
            for (int e = 0; e < 8; ++e) v_s[(c + e) * KEYS + key] = vv.v[e];
        }
        for (int i = tid; i < KEYS; i += THREADS) readers_s[i] = at + i < keys ? tile.readers(at + i) : 0u;
        __syncthreads();
        if (at >= until || at + KEYS <= reads) continue;

#pragma unroll
        for (int k0 = 0; k0 < KEYS; k0 += 16) {
            mfma_cd s = mfma_zero();
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) s = mfma16(load4(k_s + (k0 + r) * D + 16 * kk + 4 * quad), qb[kk], s);
            // Key k0 + 4 quad + e, voxel r.
            float top = neg_inf();
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool in = (readers_s[k0 + 4 * quad + e] & mine) == mine;
                s[e] = in ? s[e] * scale_log2 : neg_inf();
                top = fmaxf(top, s[e]);
            }
            top = fmaxf(top, __shfl_xor(top, 16, kWave));
            top = fmaxf(top, __shfl_xor(top, 32, kWave));
            const float wide = fmaxf(most, top);
            const float shift = wide == neg_inf() ? 0.f : wide;
            const float rescale = exp2f(most - shift);
            most = wide;
            float held = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[e] = exp2f(s[e] - shift);
                held += s[e];
            }
            sum = sum * rescale + held;
            wave_fence();
            if (quad == 0) told[wave][r] = rescale;
            wave_fence();
            const float mul[4] = {told[wave][4 * quad], told[wave][4 * quad + 1], told[wave][4 * quad + 2],
                                  told[wave][4 * quad + 3]};
            const mfma_ab p = pack4(s[0], s[1], s[2], s[3]);
#pragma unroll
            for (int dt = 0; dt < D / 16; ++dt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[dt][e] *= mul[e];
                acc[dt] = mfma16(p, load4(v_s + (16 * dt + r) * KEYS + k0 + 4 * quad), acc[dt]);
            }
        }
    }

    sum += __shfl_xor(sum, 16, kWave);
    sum += __shfl_xor(sum, 32, kWave);
    wave_fence();
    if (quad == 0) told[wave][r] = sum > 0.f ? 1.f / sum : 0.f;
    wave_fence();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int to = tile.row(wave * 16 + 4 * quad + e);
        if (to < 0) continue;
        bf16* out = o + static_cast<long long>(to) * width + head + r;
        const float inv = told[wave][4 * quad + e];
#pragma unroll
        for (int dt = 0; dt < D / 16; ++dt) out[16 * dt] = from_f32<bf16>(acc[dt][e] * inv);
    }
}

#else

// The same launch on a chip of no matrix cores: four threads a voxel, a quarter
// of the head's columns each.
template <int D, int NT, int NH, int NW>
__global__ __launch_bounds__(NT * NH * NW * 4) void attention_mfma(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const int* __restrict__ grid, bf16* __restrict__ o, int lanes, int width, int first, int base,
    int st, int sh, int sw, float scale_log2) {
    constexpr int VOXELS = NT * NH * NW;
    __shared__ float k_s[KEYS * D];
    __shared__ float v_s[KEYS * D];
    __shared__ unsigned readers_s[KEYS];
    Tile<NT, NH, NW> tile;
    if (!tile_at(grid, lanes, first + static_cast<int>(blockIdx.x), base, st, sh, sw, tile)) return;
    const int tid = static_cast<int>(threadIdx.x);
    walk<bf16, D / 4>(tile, q, k, v, o, width, static_cast<int>(blockIdx.y) * D, D,
                      scale_log2 * 0.6931471805599453f, k_s, v_s, readers_s, 0, D, tid % VOXELS,
                      tid / VOXELS * (D / 4), D / 4);
}

#endif

}  // namespace pie::attn::voxel_window
