#include "prim/device.cuh"
#include "prim/voxels.cuh"

namespace pie::attn {

template <int HEAD_DIM_MAX, int WARPS>
__global__ void dense_bidirectional(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ o,
    const i32* __restrict__ segments,
    int num_segments,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale)
{
    constexpr int VPT = HEAD_DIM_MAX / 32;
    const int threads = WARPS * 32;
    const float neg_inf = __int_as_float(0xff800000u);

    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    extern __shared__ float smem[];
    float* q_s = smem;
    float* wacc = q_s + head_dim;
    float* wm = wacc + WARPS * head_dim;
    float* wl = wm + WARPS;

    __shared__ int span[2];

    if (threadIdx.x == 0) {
        int begin = -1;
        int end = -1;
        const int first = segments[0];
        const int total = segments[num_segments];
        if (row >= first && row < total) {
            int lo = 0;
            int hi = num_segments - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (segments[mid] <= row) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            begin = segments[lo];
            end = segments[lo + 1];
        }
        span[0] = begin;
        span[1] = end;
    }
    __syncthreads();

    const int begin = span[0];
    const int end = span[1];

    bf16* out = o + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    if (end <= begin) {

        for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
            out[d] = f32_to_bf16(0.f);
        }
        return;
    }

    const bf16* q_row = q + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
        q_s[d] = bf16_to_f32(q_row[d]);
    }
    __syncthreads();

    const int group = num_q_heads / num_kv_heads;
    const int kv_head = head / group;

    float acc[VPT];
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        acc[u] = 0.f;
    }
    float running_max = neg_inf;
    float running_sum = 0.f;

    for (int j = begin + warp; j < end; j += WARPS) {
        const bf16* k_row =
            k + (static_cast<long long>(j) * num_kv_heads + kv_head) * head_dim;
        float dot = 0.f;
#pragma unroll
        for (int u = 0; u < VPT; ++u) {
            const int d = lane + u * 32;
            if (d < head_dim) {
                dot += q_s[d] * bf16_to_f32(k_row[d]);
            }
        }

        dot = ::pie::warp_sum(dot);

        const float score = dot * sm_scale;
        const float widened = fmaxf(running_max, score);
        const float rescale = __expf(running_max - widened);
        const float weight = __expf(score - widened);

        const bf16* v_row =
            v + (static_cast<long long>(j) * num_kv_heads + kv_head) * head_dim;
#pragma unroll
        for (int u = 0; u < VPT; ++u) {
            const int d = lane + u * 32;
            if (d < head_dim) {
                acc[u] = acc[u] * rescale + weight * bf16_to_f32(v_row[d]);
            }
        }
        running_sum = running_sum * rescale + weight;
        running_max = widened;
    }

    if (lane == 0) {
        wm[warp] = running_max;
        wl[warp] = running_sum;
    }
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        const int d = lane + u * 32;
        if (d < head_dim) {
            wacc[warp * head_dim + d] = acc[u];
        }
    }
    __syncthreads();

    float folded_max = neg_inf;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        folded_max = fmaxf(folded_max, wm[w]);
    }
    float denominator = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        denominator += wl[w] * __expf(wm[w] - folded_max);
    }
    const float inv = denominator > 0.f ? 1.f / denominator : 0.f;

    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += wacc[w * head_dim + d] * __expf(wm[w] - folded_max);
        }
        out[d] = f32_to_bf16(sum * inv);
    }
}

namespace dense_rows {

__device__ __forceinline__ void span_of(
    const i32* __restrict__ segments,
    int num_segments,
    int row,
    int& begin,
    int& end)
{
    begin = -1;
    end = -1;
    if (row < segments[0] || row >= segments[num_segments]) {
        return;
    }
    int lo = 0;
    int hi = num_segments - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (segments[mid] <= row) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    begin = segments[lo];
    end = segments[lo + 1];
}

__device__ __forceinline__ float lo_f32(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f32(unsigned w) { return __uint_as_float(w & 0xffff0000u); }

}

// `dense_bidirectional`'s answer bit for bit, a thread where it spent a warp.
// There a block took one (row, head) and its warp `w` walked the keys
// begin + w, begin + w + 4, ..., each key's dot product a lane's partial
// over the columns lane, lane + 32, ... folded by `warp_sum`'s butterfly.
// Here thread `lane` of warp `w` is that warp for row 32 x + lane: it takes
// the same keys in the same order and folds the same 32 partials in the same
// tree, the running max, sum and accumulators as that warp's, and the four
// warps' states fold as that kernel folds them. Each expression is that
// kernel's, so under the JIT's `--fmad=false` each rounds where it rounds. A block's 32 rows of one
// head share each 64-key tile in shared memory.
template <int HD>
__global__ __launch_bounds__(128) void dense_bidirectional_rows(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ o,
    const i32* __restrict__ segments,
    int num_segments,
    int num_q_heads,
    int num_kv_heads,
    int q_rows,
    float sm_scale)
{
    using namespace dense_rows;
    constexpr int ROWS = 32;
    constexpr int WARPS = 4;
    constexpr int KEYS = 64;
    constexpr int PAIRS = HD / 2;
    constexpr int STATE = HD + 2;
    constexpr int TILE_WORDS = 2 * KEYS * PAIRS;
    constexpr int MERGE_WORDS = (WARPS - 1) * ROWS * STATE;
    constexpr int WORDS = TILE_WORDS > MERGE_WORDS ? TILE_WORDS : MERGE_WORDS;
    static_assert(HD % 2 == 0, "columns load in pairs");

    __shared__ __align__(16) unsigned smem[WORDS];
    __shared__ int block_span[2];
    unsigned* k_s = smem;
    unsigned* v_s = smem + KEYS * PAIRS;
    float* merge = reinterpret_cast<float*>(smem);

    const float neg_inf = __int_as_float(0xff800000u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * ROWS;
    const int row = q0 + lane;
    const int group = num_q_heads / num_kv_heads;
    const int kv_head = head / group;
    const long long q_stride = static_cast<long long>(num_q_heads) * HD;
    const long long kv_stride = static_cast<long long>(num_kv_heads) * HD;

    if (tid == 0) {
        const int first = segments[0];
        const int total = segments[num_segments];
        const int lo_row = max(q0, first);
        const int hi_row = min(q0 + ROWS, min(total, q_rows)) - 1;
        int kb = 0;
        int ke = 0;
        if (lo_row <= hi_row) {
            int e0;
            int b1;
            span_of(segments, num_segments, lo_row, kb, e0);
            span_of(segments, num_segments, hi_row, b1, ke);
        }
        block_span[0] = kb;
        block_span[1] = ke;
    }

    int begin = -1;
    int end = -1;
    if (row < q_rows) {
        span_of(segments, num_segments, row, begin, end);
    }
    const bool live = end > begin;

    unsigned q2[PAIRS];
    {
        const unsigned* q_row = reinterpret_cast<const unsigned*>(
            q + static_cast<long long>(live ? row : 0) * q_stride + static_cast<long long>(head) * HD);
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            q2[p] = live ? q_row[p] : 0u;
        }
    }

    float acc[HD];
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        acc[d] = 0.f;
    }
    float running_max = neg_inf;
    float running_sum = 0.f;

    __syncthreads();
    const int kb = block_span[0];
    const int ke = block_span[1];

    for (int base = kb; base < ke; base += KEYS) {
        const int stop = min(base + KEYS, ke);
        __syncthreads();
        for (int i = tid; i < KEYS * PAIRS; i += WARPS * 32) {
            const int key = i / PAIRS;
            const int p = i - key * PAIRS;
            const int j = base + key;
            unsigned kw = 0u;
            unsigned vw = 0u;
            if (j < stop) {
                const long long at = static_cast<long long>(j) * kv_stride + static_cast<long long>(kv_head) * HD;
                kw = reinterpret_cast<const unsigned*>(k + at)[p];
                vw = reinterpret_cast<const unsigned*>(v + at)[p];
            }
            k_s[i] = kw;
            v_s[i] = vw;
        }
        __syncthreads();
        if (!live) {
            continue;
        }
        // Warp `w` takes keys begin + w + 4 i: the first of them in this tile.
        // A warp whose rows are of one segment reads each key once for all.
        const int from = max(base, begin);
        const int to = min(stop, end);
        for (int j = from + ((((begin + warp - from) % WARPS) + WARPS) % WARPS); j < to; j += WARPS) {
            const unsigned* k_row = k_s + (j - base) * PAIRS;
            const unsigned* v_row = v_s + (j - base) * PAIRS;
            // Lane L's partial: its columns L, L + 32, ... in order.
            float part[32];
#pragma unroll
            for (int L = 0; L < 32; ++L) {
                float dot = 0.f;
#pragma unroll
                for (int u = 0; u < (HD + 31) / 32; ++u) {
                    const int d = L + 32 * u;
                    if (d < HD) {
                        const unsigned qw = q2[d >> 1];
                        const unsigned kw = k_row[d >> 1];
                        const float qf = (d & 1) ? hi_f32(qw) : lo_f32(qw);
                        const float kf = (d & 1) ? hi_f32(kw) : lo_f32(kw);
                        dot += qf * kf;
                    }
                }
                part[L] = dot;
            }
            // `warp_sum`: lane i adds lane i ^ off, offsets 16 down to 1.
#pragma unroll
            for (int level = 0; level < 5; ++level) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < (16 >> level)) {
                        part[i] += part[i + (16 >> level)];
                    }
                }
            }
            const float score = part[0] * sm_scale;
            const float widened = fmaxf(running_max, score);
            const float rescale = __expf(running_max - widened);
            const float weight = __expf(score - widened);
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                const unsigned vw = v_row[p];
                acc[2 * p] = acc[2 * p] * rescale + weight * lo_f32(vw);
                acc[2 * p + 1] = acc[2 * p + 1] * rescale + weight * hi_f32(vw);
            }
            running_sum = running_sum * rescale + weight;
            running_max = widened;
        }
    }

    __syncthreads();
    if (warp > 0) {
        float* state = merge + ((warp - 1) * ROWS + lane) * STATE;
        state[0] = running_max;
        state[1] = running_sum;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            state[2 + d] = acc[d];
        }
    }
    __syncthreads();
    if (warp != 0 || row >= q_rows) {
        return;
    }
    bf16* out = o + static_cast<long long>(row) * q_stride + static_cast<long long>(head) * HD;
    if (!live) {
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            out[d] = f32_to_bf16(0.f);
        }
        return;
    }
    float wm[WARPS];
    float wl[WARPS];
    wm[0] = running_max;
    wl[0] = running_sum;
#pragma unroll
    for (int w = 1; w < WARPS; ++w) {
        const float* state = merge + ((w - 1) * ROWS + lane) * STATE;
        wm[w] = state[0];
        wl[w] = state[1];
    }
    float folded_max = neg_inf;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        folded_max = fmaxf(folded_max, wm[w]);
    }
    float scale[WARPS];
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        scale[w] = __expf(wm[w] - folded_max);
    }
    float denominator = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        denominator += wl[w] * scale[w];
    }
    const float inv = denominator > 0.f ? 1.f / denominator : 0.f;
#pragma unroll
    for (int d = 0; d < HD; ++d) {
        float sum = 0.f;
        sum += acc[d] * scale[0];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            sum += merge[((w - 1) * ROWS + lane) * STATE + 2 + d] * scale[w];
        }
        out[d] = f32_to_bf16(sum * inv);
    }
}

}

namespace pie::attn::voxel {

using namespace ::pie::voxels;

namespace detail {

__device__ __forceinline__ void unpack8(uint4 word, float out[8]) {
    const unsigned int u[4] = {word.x, word.y, word.z, word.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = __uint_as_float(u[i] << 16);
        out[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
    }
}

}

template <int C, int QPW>
__global__ __launch_bounds__(128) void attention(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    const int* __restrict__ grid,
    bf16* __restrict__ y,
    int lanes,
    int rows,
    int seg_frames,
    int base,
    float scale_log2)
{
    constexpr int CPL = C / 32;
    constexpr bool VEC = (CPL % 8 == 0);
    constexpr int WORDS = CPL / 8;
    static_assert(C % 32 == 0, "every lane holds a whole slice of the row");

    auto read_slice = [](const bf16* __restrict__ base, int row, int col, float (&out)[CPL]) {
        const bf16* at = base + static_cast<size_t>(row) * C + col;
        if constexpr (VEC) {
            const uint4* src = reinterpret_cast<const uint4*>(at);
#pragma unroll
            for (int w = 0; w < WORDS; ++w) {
                float tmp[8];
                detail::unpack8(__ldg(src + w), tmp);
#pragma unroll
                for (int e = 0; e < 8; ++e) out[w * 8 + e] = tmp[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) out[e] = bf16_to_f32(ldg(at + e));
        }
    };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int first = (blockIdx.x * 4 + warp) * QPW;
    if (first >= rows) return;
    const int col = lane * CPL;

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
            for (int c = 0; c < CPL; ++c) qreg[i][c] = 0.f;
        }
    }

    float acc[QPW][CPL];
    float m[QPW], l[QPW];
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        m[i] = __int_as_float(0xff800000);
        l[i] = 0.f;
#pragma unroll
        for (int c = 0; c < CPL; ++c) acc[i][c] = 0.f;
    }

    bool done[QPW];
#pragma unroll
    for (int i = 0; i < QPW; ++i) done[i] = owner[i] < 0;
    for (;;) {
        int pick = -1;
#pragma unroll
        for (int i = 0; i < QPW; ++i) if (pick < 0 && !done[i]) pick = i;
        if (pick < 0) break;
        const int who = seg_begin[pick];
        bool active[QPW];
#pragma unroll
        for (int i = 0; i < QPW; ++i) {
            active[i] = !done[i] && seg_begin[i] == who;
            if (active[i]) done[i] = true;
        }
        const int begin = who;
        const int end = seg_end[pick];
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
                s[i] = ::pie::warp_sum(s[i]);
                if (active[i]) {
                    const float m_new = fmaxf(m[i], s[i]);
                    const float rescale = exp2f(m[i] - m_new);
                    p[i] = exp2f(s[i] - m_new);
                    l[i] = l[i] * rescale + p[i];
                    m[i] = m_new;
#pragma unroll
                    for (int c = 0; c < CPL; ++c) acc[i][c] *= rescale;
                } else {
                    p[i] = 0.f;
                }
            }
            float vv[CPL];
            read_slice(v, j, col, vv);
#pragma unroll
            for (int e = 0; e < CPL; ++e) {
#pragma unroll
                for (int i = 0; i < QPW; ++i) acc[i][e] = fmaf(p[i], vv[e], acc[i][e]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const int r = first + i;
        if (r >= rows) continue;
        const float inv = owner[i] >= 0 && l[i] > 0.f ? 1.f / l[i] : 0.f;
        bf16* at = y + static_cast<size_t>(r) * C + col;
        if constexpr (VEC) {
            uint4* dst = reinterpret_cast<uint4*>(at);
#pragma unroll
            for (int w = 0; w < WORDS; ++w) {
                uint4 word;
                word.x = pack_bf16x2(acc[i][w * 8 + 0] * inv, acc[i][w * 8 + 1] * inv);
                word.y = pack_bf16x2(acc[i][w * 8 + 2] * inv, acc[i][w * 8 + 3] * inv);
                word.z = pack_bf16x2(acc[i][w * 8 + 4] * inv, acc[i][w * 8 + 5] * inv);
                word.w = pack_bf16x2(acc[i][w * 8 + 6] * inv, acc[i][w * 8 + 7] * inv);
                dst[w] = word;
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) at[e] = f32_to_bf16(acc[i][e] * inv);
        }
    }
}

}
