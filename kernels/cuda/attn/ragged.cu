#include "prim/device.cuh"
#include "prim/head_walk.cuh"

namespace pie::attn {

__global__ void ragged_schedule(
    const i32* __restrict__ q_indptr,
    int groups,
    int padded,
    int group_size,
    int cta_tile_q,
    int kv_chunk_sentinel,
    i32* __restrict__ request_indices,
    i32* __restrict__ qo_tile_indices,
    i32* __restrict__ kv_tile_indices,
    unsigned char* __restrict__ block_valid_mask,
    i32* __restrict__ kv_chunk_size,
    const u32* __restrict__ win)
{
    extern __shared__ int scan[];
    const int threads = static_cast<int>(blockDim.x);
    const int tid = static_cast<int>(threadIdx.x);

    int live_groups = groups;
    int first_group = 0;
    if (win != nullptr) {
        live_groups = static_cast<int>(win[2]);
        first_group = static_cast<int>(win[3]);
        if (first_group + live_groups > groups) live_groups = groups - first_group;
        if (live_groups < 0) live_groups = 0;
    }

    int total = 0;
    for (int chunk = 0; chunk < live_groups; chunk += threads) {
        const int g = chunk + tid;
        int tiles = 0;
        if (g < live_groups) {
            const int at = first_group + g;
            const int q_len = q_indptr[at + 1] - q_indptr[at];
            if (q_len > 0) {
                tiles = (q_len * group_size + cta_tile_q - 1) / cta_tile_q;
            }
        }
        scan[tid] = tiles;
        __syncthreads();

        for (int stride = 1; stride < threads; stride <<= 1) {
            const int left = tid >= stride ? scan[tid - stride] : 0;
            __syncthreads();
            scan[tid] += left;
            __syncthreads();
        }
        const int inclusive = scan[tid];
        const int chunk_total = scan[threads - 1];
        __syncthreads();
        if (g < live_groups && tiles > 0) {
            const int base = total + inclusive - tiles;
            const int at = first_group + g;
            for (int t = 0; t < tiles; ++t) {
                const int item = base + t;
                if (item >= padded) break;
                request_indices[item] = at;
                qo_tile_indices[item] = t;
                kv_tile_indices[item] = 0;
                block_valid_mask[item] = 1;
            }
        }
        total += chunk_total;
    }
    if (total > padded) total = padded;

    for (int item = total + tid; item < padded; item += threads) {
        request_indices[item] = 0;
        qo_tile_indices[item] = 0;
        kv_tile_indices[item] = 0;
        block_valid_mask[item] = 0;
    }
    if (tid == 0) *kv_chunk_size = kv_chunk_sentinel;
}

template <int HEAD_DIM_MAX, int WARPS, int MASK_MODE>
__global__ void ragged_general(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16* __restrict__ o,
    const i32* __restrict__ q_indptr,
    const i32* __restrict__ kv_indptr,
    int groups,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale,
    const u8* __restrict__ mask_bits,
    const i64* __restrict__ mask_indptr,
    const float* __restrict__ rel_bias,
    u32 max_len,
    const float* __restrict__ gate)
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

    __shared__ int span[4];

    if (threadIdx.x == 0) {
        int group_idx = -1;
        int q_begin = 0;
        int k_begin = 0;
        int k_end = 0;
        if (groups > 0) {
            const int first = q_indptr[0];
            const int total = q_indptr[groups];
            if (row >= first && row < total) {
                int lo = 0;
                int hi = groups - 1;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (q_indptr[mid] <= row) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                group_idx = lo;
                q_begin = q_indptr[lo];
                k_begin = kv_indptr[lo];
                k_end = kv_indptr[lo + 1];
            }
        }
        span[0] = group_idx;
        span[1] = q_begin;
        span[2] = k_begin;
        span[3] = k_end;
    }
    __syncthreads();

    const int group_idx = span[0];
    const int q_pos = row - span[1];
    const int k_begin = span[2];
    const int k_end = span[3];
    const int kv_len = k_end - k_begin;

    // A row of no group is another lane's, whose memory this may be.
    if (group_idx < 0) return;
    bf16* out = o + (static_cast<long long>(row) * num_q_heads + head) * head_dim;
    if (kv_len <= 0) {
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

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = head / group_size;

    const u8* group_mask = nullptr;
    if constexpr (MASK_MODE == 1) {
        const i64 at = mask_indptr[group_idx];
        if (at >= 0) {
            group_mask = mask_bits + at;
        }
    }
    const u32 centre = (MASK_MODE == 2) ? (max_len - 1u) : 0u;
    const u32 rel_span = (MASK_MODE == 2) ? (2u * max_len - 1u) : 1u;
    const float* head_bias =
        (MASK_MODE == 2) ? (rel_bias + static_cast<usize>(head) * rel_span) : nullptr;

    float acc[VPT];
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        acc[u] = 0.f;
    }
    float running_max = neg_inf;
    float running_sum = 0.f;

    for (int j = warp; j < kv_len; j += WARPS) {
        if constexpr (MASK_MODE == 1) {
            if (group_mask != nullptr) {
                const u64 bit =
                    static_cast<u64>(q_pos) * static_cast<u64>(kv_len) + static_cast<u64>(j);
                if (((group_mask[bit >> 3] >> (bit & 7u)) & 1u) == 0u) {
                    continue;
                }
            }
        }
        const int k_idx = k_begin + j;
        const bf16* k_row =
            k + (static_cast<long long>(k_idx) * num_kv_heads + kv_head) * head_dim;
        float dot = 0.f;
#pragma unroll
        for (int u = 0; u < VPT; ++u) {
            const int d = lane + u * 32;
            if (d < head_dim) {
                dot += q_s[d] * bf16_to_f32(k_row[d]);
            }
        }

        dot = ::pie::warp_sum(dot);

        float score = dot * sm_scale;
        if constexpr (MASK_MODE == 2) {
            const long long d_rel = static_cast<long long>(j) - static_cast<long long>(q_pos)
                + static_cast<long long>(centre);
            const u32 at = d_rel < 0
                ? 0u
                : (d_rel >= static_cast<long long>(rel_span) ? rel_span - 1u
                                                             : static_cast<u32>(d_rel));
            float b = head_bias[at];
            if (gate != nullptr) {
                b *= gate[static_cast<usize>(row) * num_q_heads + head];
            }
            score += b;
        }

        const float widened = fmaxf(running_max, score);
        const float rescale = running_sum > 0.f ? __expf(running_max - widened) : 0.f;
        const float weight = __expf(score - widened);

        const bf16* v_row =
            v + (static_cast<long long>(k_idx) * num_kv_heads + kv_head) * head_dim;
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
        if (wl[w] > 0.f) {
            folded_max = fmaxf(folded_max, wm[w]);
        }
    }
    if (folded_max == neg_inf) {
        for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
            out[d] = f32_to_bf16(0.f);
        }
        return;
    }
    float denominator = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        if (wl[w] > 0.f) {
            denominator += wl[w] * __expf(wm[w] - folded_max);
        }
    }
    const float inv = denominator > 0.f ? 1.f / denominator : 0.f;

    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += threads) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            if (wl[w] > 0.f) {
                sum += wacc[w * head_dim + d] * __expf(wm[w] - folded_max);
            }
        }
        out[d] = f32_to_bf16(sum * inv);
    }
}

// Over f32 rows, which no matrix core reads: a block a (row, head), every
// key of the row's group that its mask keeps, on the plain head walk.
template <class T>
__global__ void ragged_plain(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    T* __restrict__ o,
    const i32* __restrict__ q_indptr,
    const i32* __restrict__ kv_indptr,
    int groups, int heads, int kv_heads, int head_dim,
    float sm_scale,
    const u8* __restrict__ bits,
    const i64* __restrict__ bits_at,  // a group's first byte (negative: no mask of its own)
    const float* __restrict__ bias,   // [head, 2 max_len - 1], by how far a key lies ahead
    int max_len,
    const float* __restrict__ gate)   // [row, head]
{
    extern __shared__ float shared[];
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    // A row of no group is another lane's, whose memory this may be.
    if (groups <= 0 || row < q_indptr[0] || row >= q_indptr[groups]) return;
    int group = 0, past = groups;
    while (past - group > 1) {
        const int mid = (group + past) >> 1;
        if (q_indptr[mid] <= row) group = mid;
        else past = mid;
    }
    const int of_group = row - q_indptr[group];
    const int first = kv_indptr[group];
    const int n = kv_indptr[group + 1] - first;
    const int kv_head = head / (heads / kv_heads);
    const i64 cells = static_cast<i64>(row) * heads + head;
    const u8* mask = bits != nullptr && bits_at[group] >= 0 ? bits + bits_at[group] : nullptr;
    const int span = 2 * max_len - 1;
    const float scale = gate != nullptr ? gate[cells] : 1.f;
    auto cell = [&](const T* plane, int j) {
        return plane + (static_cast<i64>(first + j) * kv_heads + kv_head) * head_dim;
    };

    HeadWalk walk;
    walk.begin(shared, head_dim, q + cells * head_dim);
    walk.keys(
        n,
        [&](int j) -> float {
            if (mask != nullptr) {
                const u64 bit = static_cast<u64>(of_group) * static_cast<u64>(n) + static_cast<u64>(j);
                if (((mask[bit >> 3] >> (bit & 7u)) & 1u) == 0u) return __int_as_float(0xff800000u);
            }
            float s = walk.dot(cell(k, j)) * sm_scale;
            if (bias != nullptr) {
                s += bias[static_cast<i64>(head) * span + min(max(j - of_group + max_len - 1, 0), span - 1)] * scale;
            }
            return s;
        },
        [&](int j) { return cell(v, j); });
    walk.land(o + cells * head_dim);
}

}
