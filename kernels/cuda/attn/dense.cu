#include "prim/device.cuh"
#include "prim/voxels.cuh"
#include "prim/mma.cuh"

namespace pie::attn {

template <class T, int HEAD_DIM_MAX, int WARPS>
__global__ void dense_bidirectional(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ o,
    const i32* __restrict__ segments,
    int num_segments,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale,
    int seg_base)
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
        // `seg_base`: the row the bounds count `q`'s row 0 at; spans land local.
        const int first = segments[0] - seg_base;
        const int total = segments[num_segments] - seg_base;
        if (row >= first && row < total) {
            int lo = 0;
            int hi = num_segments - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (segments[mid] - seg_base <= row) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            begin = segments[lo] - seg_base;
            end = segments[lo + 1] - seg_base;
        }
        span[0] = begin;
        span[1] = end;
    }
    __syncthreads();

    const int begin = span[0];
    const int end = span[1];

    T* out = o + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    if (end <= begin) {

        for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
            out[d] = Elem<T>::from_f32(0.f);
        }
        return;
    }

    const T* q_row = q + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
        q_s[d] = Elem<T>::to_f32(q_row[d]);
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
        const T* k_row =
            k + (static_cast<long long>(j) * num_kv_heads + kv_head) * head_dim;
        float dot = 0.f;
#pragma unroll
        for (int u = 0; u < VPT; ++u) {
            const int d = lane + u * 32;
            if (d < head_dim) {
                dot += q_s[d] * Elem<T>::to_f32(k_row[d]);
            }
        }

        dot = ::pie::warp_sum(dot);

        const float score = dot * sm_scale;
        const float widened = fmaxf(running_max, score);
        const float rescale = __expf(running_max - widened);
        const float weight = __expf(score - widened);

        const T* v_row =
            v + (static_cast<long long>(j) * num_kv_heads + kv_head) * head_dim;
#pragma unroll
        for (int u = 0; u < VPT; ++u) {
            const int d = lane + u * 32;
            if (d < head_dim) {
                acc[u] = acc[u] * rescale + weight * Elem<T>::to_f32(v_row[d]);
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
        out[d] = Elem<T>::from_f32(sum * inv);
    }
}

namespace dense_rows {

// `row`'s span of keys, local: the bounds count `q`'s row 0 at `base`.
__device__ __forceinline__ void span_of(
    const i32* __restrict__ segments,
    int num_segments,
    int base,
    int row,
    int& begin,
    int& end)
{
    begin = -1;
    end = -1;
    if (row < segments[0] - base || row >= segments[num_segments] - base) {
        return;
    }
    int lo = 0;
    int hi = num_segments - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (segments[mid] - base <= row) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    begin = segments[lo] - base;
    end = segments[lo + 1] - base;
}

__device__ __forceinline__ float lo_f32(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f32(unsigned w) { return __uint_as_float(w & 0xffff0000u); }

// 2^x by the SFU, -inf to 0.
__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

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
    float sm_scale,
    int seg_base)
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
        const int first = segments[0] - seg_base;
        const int total = segments[num_segments] - seg_base;
        const int lo_row = max(q0, first);
        const int hi_row = min(q0 + ROWS, min(total, q_rows)) - 1;
        int kb = 0;
        int ke = 0;
        if (lo_row <= hi_row) {
            int e0;
            int b1;
            span_of(segments, num_segments, seg_base, lo_row, kb, e0);
            span_of(segments, num_segments, seg_base, hi_row, b1, ke);
        }
        block_span[0] = kb;
        block_span[1] = ke;
    }

    int begin = -1;
    int end = -1;
    if (row < q_rows) {
        span_of(segments, num_segments, seg_base, row, begin, end);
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

// The same attention on the tensor cores, flash style: a block takes 64 rows
// of one head, a warp 16 of them, and walks its rows' keys 64 (48 past 80
// columns) at a time through shared memory, double buffered by `cp.async`. `Q Kᵀ` and `P V` are bf16 `mma.sync` tiles with f32
// accumulators, the softmax online in f32 (base 2) between them; the columns
// pad to a multiple of 16 with zeros. P rounds to bf16 for `P V`, as flash
// attention rounds it, so an output may differ from the kernels above in its
// last bit. A row's keys are its segment's: the segments of a block's rows are
// answered one after another, each from its own first key and its own sums, its
// rows landed at its end, so a row's answer is its segment's alone, whatever
// shares its block.
template <int HD>
__global__ __launch_bounds__(128) void dense_bidirectional_mma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ o,
    const i32* __restrict__ segments,
    int num_segments,
    int num_q_heads,
    int num_kv_heads,
    int q_rows,
    float sm_scale,
    int seg_base)
{
    using namespace dense_rows;
    constexpr int WARPS = 4;
    constexpr int ROWS = 16 * WARPS;
    constexpr int D = (HD + 15) / 16 * 16;
    // Key tiles of 32, as many stages of K and V as 48 KiB of static shared
    // memory holds: three tiles in flight while a fourth is used.
    constexpr int KEYS = 32;
    constexpr int KSTEPS = D / 16;
    constexpr int DTILES = D / 8;
    constexpr int LD = D + 8;
    constexpr int STAGES = D <= 80 ? 4 : 3;
    constexpr int TILE = KEYS * LD;
    static_assert(HD % 2 == 0, "columns load in pairs");

    __shared__ __align__(16) bf16 k_s[STAGES * TILE];
    __shared__ __align__(16) bf16 v_s[STAGES * TILE];
    __shared__ int block_span[2];

    const float neg_inf = __int_as_float(0xff800000u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * ROWS;
    const int group = num_q_heads / num_kv_heads;
    const int kv_head = head / group;
    const long long q_stride = static_cast<long long>(num_q_heads) * HD;
    const long long kv_stride = static_cast<long long>(num_kv_heads) * HD;

    // The segment of the block's row `from`, or the first past it; none past
    // the block's rows.
    auto seek = [&](int from) {
        const int first = segments[0] - seg_base;
        const int total = segments[num_segments] - seg_base;
        const int at = max(from, first);
        int kb = 0;
        int ke = 0;
        if (at < min(q0 + ROWS, min(total, q_rows))) {
            span_of(segments, num_segments, seg_base, at, kb, ke);
        }
        block_span[0] = kb;
        block_span[1] = ke;
    };
    if (tid == 0) {
        seek(q0);
    }

    // This thread's two rows: g and g + 8 of its warp's 16.
    int row[2];
    int begin[2];
    int end[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        row[h] = q0 + warp * 16 + g + 8 * h;
        begin[h] = -1;
        end[h] = -1;
        if (row[h] < q_rows) {
            span_of(segments, num_segments, seg_base, row[h], begin[h], end[h]);
        }
    }

    // Q's A fragments, zero past the row's columns and for rows without keys.
    unsigned qa[KSTEPS][4];
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int h = r & 1;
            const int c = ks * 16 + 2 * t + 8 * (r >> 1);
            unsigned w = 0u;
            if (c < HD && end[h] > begin[h]) {
                w = *reinterpret_cast<const unsigned*>(
                    q + static_cast<long long>(row[h]) * q_stride + static_cast<long long>(head) * HD + c);
            }
            qa[ks][r] = w;
        }
    }

    // The padding columns stay zero in every stage.
    if (D > HD) {
        for (int i = tid; i < STAGES * KEYS * (D - HD); i += WARPS * 32) {
            const int key = i / (D - HD);
            const int c = HD + i - key * (D - HD);
            k_s[key * LD + c] = f32_to_bf16(0.f);
            v_s[key * LD + c] = f32_to_bf16(0.f);
        }
    }

    const float scale_log2 = sm_scale * 1.4426950408889634f;

    __syncthreads();
    int kb = block_span[0];
    int ke = block_span[1];

    // Keys base .. base + KEYS - 1 into stage `s`, zero past `ke`, by `cp.async`.
    auto load = [&](int base, int s) {
        bf16* ks_ = k_s + s * TILE;
        bf16* vs_ = v_s + s * TILE;
        if constexpr (HD % 8 == 0) {
            constexpr int CHUNKS = HD / 8;
            for (int i = tid; i < KEYS * CHUNKS; i += WARPS * 32) {
                const int key = i / CHUNKS;
                const int c = (i - key * CHUNKS) * 8;
                const int j = base + key;
                const bool in = j < ke;
                const long long at = static_cast<long long>(in ? j : kb) * kv_stride
                    + static_cast<long long>(kv_head) * HD + c;
                const int bytes = in ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(ks_ + key * LD + c)),
                             "l"(k + at), "r"(bytes));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(vs_ + key * LD + c)),
                             "l"(v + at), "r"(bytes));
            }
        } else {
            constexpr int PAIRS = HD / 2;
            for (int i = tid; i < KEYS * PAIRS; i += WARPS * 32) {
                const int key = i / PAIRS;
                const int c = (i - key * PAIRS) * 2;
                const int j = base + key;
                const bool in = j < ke;
                const long long at = static_cast<long long>(in ? j : kb) * kv_stride
                    + static_cast<long long>(kv_head) * HD + c;
                const int bytes = in ? 4 : 0;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_addr(ks_ + key * LD + c)),
                             "l"(k + at), "r"(bytes));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_addr(vs_ + key * LD + c)),
                             "l"(v + at), "r"(bytes));
            }
        }
    };

    while (ke > kb) {
        const bool mine[2] = {begin[0] == kb && end[0] == ke, begin[1] == kb && end[1] == ke};
        const bool any = __any_sync(0xffffffffu, mine[0] || mine[1]);
        const bool all = __all_sync(0xffffffffu, mine[0] && mine[1]);
        float acc[DTILES][4];
#pragma unroll
        for (int dt = 0; dt < DTILES; ++dt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[dt][e] = 0.f;
            }
        }
        float running_max[2] = {neg_inf, neg_inf};
        float running_sum[2] = {0.f, 0.f};

        // Tile `i` lands in stage i % STAGES, STAGES - 1 tiles ahead of its use;
        // a group is committed for every tile, empty past the last.
        const int tiles = (ke - kb + KEYS - 1) / KEYS;
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            if (i < tiles) {
                load(kb + i * KEYS, i);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }
        for (int it = 0; it < tiles; ++it) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
            // Every warp is past tile it - 1: its stage takes tile it + STAGES - 1.
            __syncthreads();
            if (it + STAGES - 1 < tiles) {
                load(kb + (it + STAGES - 1) * KEYS, (it + STAGES - 1) % STAGES);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            const int base = kb + it * KEYS;
            const int stage = it % STAGES;
            const bf16* ks_ = k_s + stage * TILE;
            const bf16* vs_ = v_s + stage * TILE;

            if (any) {
                // S = Q Kᵀ over the tile's 64 keys, 8 at a time.
                float s[KEYS / 8][4];
#pragma unroll
                for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s[nt][e] = 0.f;
                    }
                    // K's B fragments by `ldmatrix`, two column steps a load.
                    const bf16* kr = ks_ + (nt * 8 + (lane & 7)) * LD + (lane >> 3) * 8;
#pragma unroll
                    for (int kk = 0; kk + 1 < KSTEPS; kk += 2) {
                        unsigned r[4];
                        ldmatrix_x4(r, kr + kk * 16);
                        const unsigned b0[2] = {r[0], r[1]};
                        const unsigned b1[2] = {r[2], r[3]};
                        mma_m16n8k16(s[nt], qa[kk], b0);
                        mma_m16n8k16(s[nt], qa[kk + 1], b1);
                    }
                    if constexpr (KSTEPS % 2 == 1) {
                        unsigned b[2];
                        ldmatrix_x2(b, ks_ + (nt * 8 + (lane & 7)) * LD + (KSTEPS - 1) * 16 + ((lane >> 3) & 1) * 8);
                        mma_m16n8k16(s[nt], qa[KSTEPS - 1], b);
                    }
                }
                // Scale to base 2, mask the rows of other segments and the keys past it.
                float tile_max[2] = {neg_inf, neg_inf};
                if (all && base + KEYS <= ke) {
#pragma unroll
                    for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            s[nt][e] *= scale_log2;
                            tile_max[e >> 1] = fmaxf(tile_max[e >> 1], s[nt][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int h = e >> 1;
                            const int j = base + nt * 8 + 2 * t + (e & 1);
                            const bool in = mine[h] && j < ke;
                            s[nt][e] = in ? s[nt][e] * scale_log2 : neg_inf;
                            tile_max[h] = fmaxf(tile_max[h], s[nt][e]);
                        }
                    }
                }
                float shift[2];
                float rescale[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 1));
                    tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 2));
                    const float widened = fmaxf(running_max[h], tile_max[h]);
                    shift[h] = widened == neg_inf ? 0.f : widened;
                    rescale[h] = dense_rows::ex2(running_max[h] - shift[h]);
                    running_max[h] = widened;
                }
                float tile_sum[2] = {0.f, 0.f};
#pragma unroll
                for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int h = e >> 1;
                        s[nt][e] = dense_rows::ex2(s[nt][e] - shift[h]);
                        tile_sum[h] += s[nt][e];
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    running_sum[h] = running_sum[h] * rescale[h] + tile_sum[h];
                }
#pragma unroll
                for (int dt = 0; dt < DTILES; ++dt) {
                    acc[dt][0] *= rescale[0];
                    acc[dt][1] *= rescale[0];
                    acc[dt][2] *= rescale[1];
                    acc[dt][3] *= rescale[1];
                }
                // O += P V, 16 keys a step; V's B fragments by `ldmatrix.trans`.
#pragma unroll
                for (int kk = 0; kk < KEYS / 16; ++kk) {
                    const unsigned a[4] = {
                        pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                        pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                        pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
                    const bf16* vr = vs_ + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LD + (lane >> 4) * 8;
#pragma unroll
                    for (int dp = 0; dp < DTILES / 2; ++dp) {
                        unsigned r[4];
                        ldmatrix_x4_trans(r, vr + dp * 16);
                        const unsigned b0[2] = {r[0], r[1]};
                        const unsigned b1[2] = {r[2], r[3]};
                        mma_m16n8k16(acc[2 * dp], a, b0);
                        mma_m16n8k16(acc[2 * dp + 1], a, b1);
                    }
                }
            }
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            running_sum[h] += __shfl_xor_sync(0xffffffffu, running_sum[h], 1);
            running_sum[h] += __shfl_xor_sync(0xffffffffu, running_sum[h], 2);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!mine[h]) {
                continue;
            }
            const float inv = running_sum[h] > 0.f ? 1.f / running_sum[h] : 0.f;
            unsigned* out = reinterpret_cast<unsigned*>(
                o + static_cast<long long>(row[h]) * q_stride + static_cast<long long>(head) * HD);
#pragma unroll
            for (int dt = 0; dt < DTILES; ++dt) {
                const int c = dt * 8 + 2 * t;
                if (c < HD) {
                    out[c >> 1] = pack_bf16x2(acc[dt][2 * h] * inv, acc[dt][2 * h + 1] * inv);
                }
            }
        }
        // Every warp is past this segment's keys before the next one's land.
        __syncthreads();
        if (tid == 0) {
            seek(ke);
        }
        __syncthreads();
        kb = block_span[0];
        ke = block_span[1];
    }

    // A row in no segment lands zeros.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (row[h] >= q_rows || end[h] > begin[h]) {
            continue;
        }
        unsigned* out = reinterpret_cast<unsigned*>(
            o + static_cast<long long>(row[h]) * q_stride + static_cast<long long>(head) * HD);
#pragma unroll
        for (int c = 2 * t; c < HD; c += 8) {
            out[c >> 1] = 0u;
        }
    }
}

}

namespace pie::attn::voxel {

using namespace ::pie::voxels;

namespace detail {

// Eight 2-byte elements of `T` (bf16 or f16), widened.
template <class T>
__device__ __forceinline__ void unpack8(uint4 word, float out[8]) {
    const T* e = reinterpret_cast<const T*>(&word);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = Elem<T>::to_f32(e[i]);
}

}

// Rows of `T` (bf16, or f16 as torch's half attention reads them): the
// scores, their softmax and the weighted sum all held in f32, each result
// rounded to `T` once.
template <class T, int C, int QPW>
__global__ __launch_bounds__(128) void attention(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const int* __restrict__ grid,
    T* __restrict__ y,
    int lanes,
    int rows,
    int seg_frames,
    int base,
    float scale_log2)
{
    constexpr int CPL = C / 32;
    constexpr bool VEC = CPL % 8 == 0 && sizeof(T) == 2;  // whole 16-byte words a lane
    constexpr int WORDS = CPL / 8;
    static_assert(C % 32 == 0, "every lane holds a whole slice of the row");

    auto read_slice = [](const T* __restrict__ base, int row, int col, float (&out)[CPL]) {
        const T* at = base + static_cast<size_t>(row) * C + col;
        if constexpr (VEC) {
            const uint4* src = reinterpret_cast<const uint4*>(at);
#pragma unroll
            for (int w = 0; w < WORDS; ++w) {
                float tmp[8];
                detail::unpack8<T>(__ldg(src + w), tmp);
#pragma unroll
                for (int e = 0; e < 8; ++e) out[w * 8 + e] = tmp[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) out[e] = Elem<T>::to_f32(ldg(at + e));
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
        // One pass a segment: the rows whose keys are the same rows.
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
        T* at = y + static_cast<size_t>(r) * C + col;
        if constexpr (VEC) {
            uint4* dst = reinterpret_cast<uint4*>(at);
#pragma unroll
            for (int w = 0; w < WORDS; ++w) {
                uint4 word;
                T* e = reinterpret_cast<T*>(&word);
#pragma unroll
                for (int x = 0; x < 8; ++x) e[x] = Elem<T>::from_f32(acc[i][w * 8 + x] * inv);
                dst[w] = word;
            }
        } else {
#pragma unroll
            for (int e = 0; e < CPL; ++e) at[e] = Elem<T>::from_f32(acc[i][e] * inv);
        }
    }
}

}
