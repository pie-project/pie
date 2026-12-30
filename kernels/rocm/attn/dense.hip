#pragma once

// Dense bidirectional attention within segments (a vision tower's images):
// a row attends to every key of its segment; a row outside every segment
// lands zeros. MFMA flash attention as paged.hip's prefill (Sᵀ = K·Qᵀ, Oᵀ +=
// Vᵀ·Pᵀ): a block owns WAVES·16 rows of one head, keys BC at a time through
// LDS (V transposed), each lane masking to its row's segment. The head is
// zero-padded to the stamp D; scores in the log2 domain.

#include "prim/device.hip"
#include "prim/mfma.hip"
#include "prim/voxels.hip"
#include "prim/head_walk.hip"

namespace pie::attn {

// The segment [begin, end) holding `row`, empty for a row none holds; the
// bounds count `q`'s row 0 at `base`, the span lands local.
__device__ __forceinline__ void dense_segment(const i32* __restrict__ segments, int num_segments,
                                              int base, int row, int& begin, int& end) {
    begin = end = 0;
    if (row < segments[0] - base || row >= segments[num_segments] - base) return;
    int lo = 0, hi = num_segments - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (segments[mid] - base <= row) lo = mid;
        else hi = mid - 1;
    }
    begin = segments[lo] - base;
    end = segments[lo + 1] - base;
}

template <int D, int WAVES>
__global__ __launch_bounds__(WAVES * 64) void dense_bidirectional(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    bf16* __restrict__ o, const i32* __restrict__ segments, int num_segments, int num_q_heads,
    int num_kv_heads, int head_dim, float sm_scale, int rows, int seg_base) {
    static_assert(D % 16 == 0, "the stamp is whole 16-wide MFMA steps");
    constexpr int BC = 32, KT = BC / 16, KS = D / 16;
    constexpr int TILE = WAVES * 16;
    // 8 bytes of padding a row puts an operand read's 16 rows in distinct banks.
    constexpr int KP = D + 4, VP = BC + 4;
    __shared__ bf16 ks[BC * KP];
    __shared__ bf16 vt[D * VP];

    const int head = static_cast<int>(blockIdx.y);
    const int kv_head = head / (num_q_heads / num_kv_heads);
    const int first_row = static_cast<int>(blockIdx.x) * TILE;
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int ln = lane();
    const int quad = ln / 16;
    const int row = first_row + wave * 16 + ln % 16;

    // The segments of the block's rows are answered one after another, each
    // from its own first key and its own sums, its rows landed at its end: a
    // row's answer is its segment's alone.
    const int past_row = min(first_row + TILE, min(rows, segments[num_segments] - seg_base));
    int seg_lo, seg_hi;
    dense_segment(segments, num_segments, seg_base, row, seg_lo, seg_hi);

    const long long kv_stride = static_cast<long long>(num_kv_heads) * head_dim;
    const bool packed = head_dim % 8 == 0 && aligned16(k) && aligned16(v);

    // Qᵀ as B operands: column = this lane's row, k = 4·quad + t.
    mfma_ab qf[KS];
    {
        const bf16* qrow = q + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
        const bool live = row < rows;
#pragma unroll
        for (int s = 0; s < KS; ++s) {
            const int d = s * 16 + 4 * quad;
            float x[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) x[t] = live && d + t < head_dim ? to_f32(qrow[d + t]) : 0.f;
            qf[s] = pack4(x[0], x[1], x[2], x[3]);
        }
    }

    const float scale_log2 = sm_scale * 1.4426950408889634f;

    for (int at = max(first_row, segments[0] - seg_base); at < past_row;) {
        int key_lo, key_hi;
        dense_segment(segments, num_segments, seg_base, at, key_lo, key_hi);
        at = key_hi;
        const bool mine = seg_hi > seg_lo && seg_lo == key_lo;
        mfma_cd acc[KS];
#pragma unroll
        for (int s = 0; s < KS; ++s) acc[s] = mfma_zero();
        float m = neg_inf(), l = 0.f;

        for (int kv0 = key_lo; kv0 < key_hi; kv0 += BC) {
            if (packed) {
                for (int c = threadIdx.x; c < BC * (D / 8); c += blockDim.x) {
                    const int key = c / (D / 8), j = (c % (D / 8)) * 8;
                    Pack8<bf16> kv8{}, vv8{};
                    if (kv0 + key < key_hi && j < head_dim) {
                        const long long at = (kv0 + key) * kv_stride + static_cast<long long>(kv_head) * head_dim + j;
                        kv8 = *reinterpret_cast<const Pack8<bf16>*>(k + at);
                        vv8 = *reinterpret_cast<const Pack8<bf16>*>(v + at);
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        ks[key * KP + j + e] = kv8.v[e];
                        vt[(j + e) * VP + key] = vv8.v[e];
                    }
                }
            } else {
                for (int c = threadIdx.x; c < BC * D; c += blockDim.x) {
                    const int key = c / D, j = c % D;
                    bf16 kx = from_f32<bf16>(0.f), vx = kx;
                    if (kv0 + key < key_hi && j < head_dim) {
                        const long long at = (kv0 + key) * kv_stride + static_cast<long long>(kv_head) * head_dim + j;
                        kx = k[at];
                        vx = v[at];
                    }
                    ks[key * KP + j] = kx;
                    vt[j * VP + key] = vx;
                }
            }
            lds_barrier();

            // Sᵀ: the lane holds keys 4·quad + t of each 16-key tile, for its row.
            mfma_cd s[KT];
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                s[kt] = mfma_zero();
#pragma unroll
                for (int st = 0; st < KS; ++st)
                    s[kt] = mfma16(load4(&ks[(kt * 16 + ln % 16) * KP + st * 16 + 4 * quad]), qf[st], s[kt]);
            }
            float tile_max = neg_inf();
#pragma unroll
            for (int kt = 0; kt < KT; ++kt)
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int key = kv0 + kt * 16 + 4 * quad + t;
                    s[kt][t] = mine && key < key_hi ? s[kt][t] * scale_log2 : neg_inf();
                    tile_max = fmaxf(tile_max, s[kt][t]);
                }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, kWave));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 32, kWave));
            const float m_new = fmaxf(m, tile_max);
            const float alpha = m_new == neg_inf() ? 1.f : exp2f(m - m_new);
            float sum = 0.f;
            mfma_ab pt[KT];
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                float e[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    e[t] = m_new == neg_inf() ? 0.f : exp2f(s[kt][t] - m_new);
                    sum += e[t];
                }
                pt[kt] = pack4(e[0], e[1], e[2], e[3]);
            }
            l = l * alpha + sum;
            m = m_new;
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                acc[dt] *= alpha;
#pragma unroll
                for (int kt = 0; kt < KT; ++kt)
                    acc[dt] = mfma16(load4(&vt[(dt * 16 + ln % 16) * VP + kt * 16 + 4 * quad]), pt[kt], acc[dt]);
            }
            lds_barrier();
        }

        // Each lane summed only its own keys of the row; the row's four lanes
        // (ln, ln ± 16, ± 32) share m, so their sums add.
        l += __shfl_xor(l, 16, kWave);
        l += __shfl_xor(l, 32, kWave);
        if (!mine) continue;

        bf16* out = o + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
        const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d = dt * 16 + 4 * quad;
            if (head_dim % 4 == 0) {
                if (d < head_dim)
                    *reinterpret_cast<mfma_ab*>(out + d) =
                        pack4(acc[dt][0] * inv, acc[dt][1] * inv, acc[dt][2] * inv, acc[dt][3] * inv);
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (d + t < head_dim) out[d + t] = from_f32<bf16>(acc[dt][t] * inv);
            }
        }
    }

    // A row in no segment lands zeros.
    if (row >= rows || seg_hi > seg_lo) return;
    bf16* out = o + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
#pragma unroll
    for (int d = 4 * quad; d < D; d += 16)
#pragma unroll
        for (int t = 0; t < 4; ++t)
            if (d + t < head_dim) out[d + t] = from_f32<bf16>(0.f);
}

// The same over rows of `T`, which no matrix core reads: a block a (row,
// head), its segment's keys walked whole.
template <class T>
__global__ void dense_plain(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                            T* __restrict__ o, const i32* __restrict__ segments, int num_segments,
                            int num_q_heads, int num_kv_heads, int head_dim, float sm_scale, int rows,
                            int seg_base) {
    extern __shared__ float shared[];
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    int begin, end;
    dense_segment(segments, num_segments, seg_base, row, begin, end);
    const int kv_head = head / (num_q_heads / num_kv_heads);
    const long long cell = (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    auto at = [&](const T* plane, int j) {
        return plane + (static_cast<long long>(begin + j) * num_kv_heads + kv_head) * head_dim;
    };
    HeadWalk walk;
    walk.begin(shared, head_dim, q + cell);
    walk.keys(
        end - begin, [&](int j) { return sm_scale * walk.dot(at(k, j)); }, [&](int j) { return at(v, j); });
    walk.land(o + cell);
}

}  // namespace pie::attn

// Attention over a voxel grid (a video VAE's mid-block): a voxel attends to
// every voxel of its lane, of its block of `seg_frames` frames, or of its
// frames through its own (`seg_frames < 0`); one head
// the row's whole width C. A wavefront answers QPW consecutive query rows,
// each lane holding C/64 of a row's channels; the score's dot product is a
// wavefront sum, the softmax online in the log2 domain. Rows of different
// segments in one wavefront walk their keys in turn. A row past every lane
// lands zero.
namespace pie::attn::voxel {

using namespace ::pie::voxels;

template <class T, int C, int QPW>
__global__ __launch_bounds__(128) void attention(const T* __restrict__ q, const T* __restrict__ k,
                                                 const T* __restrict__ v, const int* __restrict__ grid,
                                                 T* __restrict__ y, int lanes, int rows, int seg_frames,
                                                 int base, float scale_log2) {
    constexpr int CPL = C / kWave;
    constexpr bool VEC = CPL % 8 == 0 && sizeof(T) == 2;  // whole 16-byte packs a lane
    constexpr int PACKS = CPL / 8;
    static_assert(C % kWave == 0, "every lane holds a whole slice of the row");

    auto read_slice = [](const T* __restrict__ base, int row, int col, float (&out)[CPL]) {
        const T* at = base + static_cast<long long>(row) * C + col;
        if constexpr (VEC) {
#pragma unroll
            for (int p = 0; p < PACKS; ++p) {
                const Pack8<T> pk = reinterpret_cast<const Pack8<T>*>(at)[p];
#pragma unroll
                for (int e = 0; e < 8; ++e) out[p * 8 + e] = to_f32(pk.v[e]);
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) out[e] = to_f32(at[e]);
        }
    };

    constexpr int WAVES = 128 / kWave;
    const int wave = static_cast<int>(threadIdx.x) / kWave;
    const int ln = lane();
    const int first = (static_cast<int>(blockIdx.x) * WAVES + wave) * QPW;
    if (first >= rows) return;
    const int col = ln * CPL;

    int owner[QPW];
    int seg_begin[QPW], seg_end[QPW];
    Lane box[QPW];
    float qreg[QPW][CPL];
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const int r = first + i;
        // `base`: the row `grid` addresses row 0 at; segments land local.
        owner[i] = r < rows ? lane_of(grid, lanes, r + base, box[i]) : -2;
        seg_begin[i] = 0;
        seg_end[i] = 0;
        if (owner[i] >= 0) {
            box[i].off -= base;
            segment_of(box[i], r - box[i].off, seg_frames, seg_begin[i], seg_end[i]);
            read_slice(q, r, col, qreg[i]);
#pragma unroll
            for (int e = 0; e < CPL; ++e) qreg[i][e] *= scale_log2;
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) qreg[i][e] = 0.f;
        }
    }

    float acc[QPW][CPL];
    float m[QPW], l[QPW];
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        m[i] = neg_inf();
        l[i] = 0.f;
#pragma unroll
        for (int e = 0; e < CPL; ++e) acc[i][e] = 0.f;
    }

    // Each pass walks one segment's keys for the rows that share it.
    bool done[QPW];
#pragma unroll
    for (int i = 0; i < QPW; ++i) done[i] = owner[i] < 0;
    for (;;) {
        int pick = -1;
#pragma unroll
        for (int i = 0; i < QPW; ++i)
            if (pick < 0 && !done[i]) pick = i;
        if (pick < 0) break;
        const int begin = seg_begin[pick];
        const int end = seg_end[pick];
        bool active[QPW];
#pragma unroll
        for (int i = 0; i < QPW; ++i) {
            active[i] = !done[i] && seg_begin[i] == begin && seg_end[i] == end;
            if (active[i]) done[i] = true;
        }
        for (int j = begin; j < end; ++j) {
            float kk[CPL];
            read_slice(k, j, col, kk);
            float s[QPW];
#pragma unroll
            for (int i = 0; i < QPW; ++i) s[i] = 0.f;
#pragma unroll
            for (int e = 0; e < CPL; ++e) {
#pragma unroll
                for (int i = 0; i < QPW; ++i) s[i] = fmaf(qreg[i][e], kk[e], s[i]);
            }
            float p[QPW];
#pragma unroll
            for (int i = 0; i < QPW; ++i) {
                s[i] = wave_sum(s[i]);
                if (active[i]) {
                    const float m_new = fmaxf(m[i], s[i]);
                    const float rescale = exp2f(m[i] - m_new);
                    p[i] = exp2f(s[i] - m_new);
                    l[i] = l[i] * rescale + p[i];
                    m[i] = m_new;
#pragma unroll
                    for (int e = 0; e < CPL; ++e) acc[i][e] *= rescale;
                } else {
                    p[i] = 0.f;
                }
            }
            float vv[CPL];
            read_slice(v, j, col, vv);
#pragma unroll
            for (int e = 0; e < CPL; ++e) {
#pragma unroll
                for (int i = 0; i < QPW; ++i) {
                    // (a row takes its own run's sums alone)
                    if (active[i]) acc[i][e] = fmaf(p[i], vv[e], acc[i][e]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const int r = first + i;
        if (r >= rows) continue;
        const float inv = owner[i] >= 0 && l[i] > 0.f ? 1.f / l[i] : 0.f;
        T* at = y + static_cast<long long>(r) * C + col;
        if constexpr (VEC) {
#pragma unroll
            for (int p = 0; p < PACKS; ++p) {
                Pack8<T> pk;
#pragma unroll
                for (int e = 0; e < 8; ++e) pk.v[e] = from_f32<T>(acc[i][p * 8 + e] * inv);
                reinterpret_cast<Pack8<T>*>(at)[p] = pk;
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) at[e] = from_f32<T>(acc[i][e] * inv);
        }
    }
}

}  // namespace pie::attn::voxel
