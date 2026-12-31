#pragma once

// Routes that need no top-k over every expert: a hash table that names each
// token id's experts, the identity fan-out of a grouped projection (a thread
// a token row, or a route slot), and the pick drawn from a row's best groups.

#include "prim/device.hip"
#include "include/window.h"

namespace pie::linear {

__device__ __forceinline__ float hash_sqrt_softplus(float x) {
    const float sp = x > 20.f ? x : log1pf(expf(x));
    return sqrtf(fmaxf(sp, 0.f));
}

// routes[n] = tid2eid[ids[n]]; weights[n] = sqrt(softplus(logit)) of each
// named expert, renormalized to `scaling` when asked. An id past the
// vocabulary reads row 0; an expert past the logits weighs nothing.
__device__ __forceinline__ void hash_route_gather_rows(
    Live live, const i32* __restrict__ token_ids, const i64* __restrict__ tid2eid,
    const bf16* __restrict__ logits, i32* __restrict__ routes, float* __restrict__ weights,
    int tokens, int vocab, int n_experts, int top_k, int renormalize, float scaling) {
    const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= tokens || live.past<long long>(n)) return;
    const long long row = n;

    const i32 raw = token_ids[row];
    const int tid = raw >= 0 && raw < vocab ? raw : 0;
    const i64* picks = tid2eid + static_cast<long long>(tid) * top_k;
    const bf16* score = logits + row * n_experts;
    i32* ids = routes + row * top_k;
    float* ws = weights + row * top_k;
    float sum = 0.f;
    for (int r = 0; r < top_k; ++r) {
        const i64 e = picks[r];
        const float w = e >= 0 && e < n_experts ? hash_sqrt_softplus(to_f32(score[e])) : 0.f;
        ids[r] = static_cast<i32>(e);
        ws[r] = w;
        sum += w;
    }
    const float scale = renormalize != 0 && sum > 0.f ? scaling / sum : scaling;
    for (int r = 0; r < top_k; ++r) ws[r] *= scale;
}

__global__ void hash_route_gather(
        const i32* __restrict__ token_ids, const i64* __restrict__ tid2eid,
        const bf16* __restrict__ logits, i32* __restrict__ routes, float* __restrict__ weights,
        int tokens, int vocab, int n_experts, int top_k, int renormalize, float scaling,
        FireWindow win) {
    windowed<&hash_route_gather_rows>(
        win, by_rows(token_ids, 1), tid2eid, by_rows(logits, n_experts), by_rows(routes, top_k),
        by_rows(weights, top_k), tokens, vocab, n_experts, top_k, renormalize, scaling);
}

// The routed rows whose route names no expert of the bank zeroed (a hash
// table's pick past a miniature's experts, a route every select skips), so
// a sum of the routes adds nothing for it. One block a route row.
template <class T>
__device__ __forceinline__ void zero_dropped_routes_rows(
    Live live, const i32* __restrict__ routes, T* __restrict__ y, int n, int num_experts, int top_k) {
    if (live.past<long long>(blockIdx.x, top_k)) return;
    const long long row = blockIdx.x;
    const i32 e = routes[row];
    if (e >= 0 && e < num_experts) return;
    for (int h = threadIdx.x; h < n; h += blockDim.x) y[row * n + h] = from_f32<T>(0.f);
}

template <class T>
__global__ void zero_dropped_routes(
        const i32* __restrict__ routes, T* __restrict__ y, int n, int num_experts, int top_k,
        FireWindow win) {
    windowed<&zero_dropped_routes_rows<T>>(
        win, by_rows(routes, top_k), by_rows(y, 1ull * top_k * n), n, num_experts, top_k);
}

// routes[n][slot] = slot: every token visits every group once.
__device__ __forceinline__ void group_routes_rows(
    Live live, i32* __restrict__ routes, int tokens, int groups) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(tokens) * groups) return;
    const long long n = idx / groups;
    const int slot = static_cast<int>(idx - n * groups);
    if (live.past<long long>(n)) return;
    routes[n * groups + slot] = slot;
}

__global__ void group_routes(i32* __restrict__ routes, int tokens, int groups, FireWindow win) {
    windowed<&group_routes_rows>(win, by_rows(routes, groups), tokens, groups);
}

// The top `K` of a row's experts by score (the sigmoid of a logit, or
// DeepSeek-V4's sqrt-softplus) plus bias, drawn from the `kept` best of its
// `groups` equal groups alone, a group scored by the sum of its two best
// (the lower group, and the lowest expert, on a tie); weighed by the
// unbiased score, renormalized and scaled. A score below -FLT_MAX never
// wins. Picks past the experts land expert 0 (sigmoid) or -1 at weight 0.
// One block a row.
template <class T, bool SOFTPLUS>
__device__ __forceinline__ void moe_topk_grouped_rows(
    Live live, const T* __restrict__ logits, i32* __restrict__ topk_idx, float* __restrict__ topk_w,
    const float* __restrict__ correction_bias, int E, int K, int renormalize, float scaling,
    int groups, int kept) {
    constexpr int kThreads = 64, kMaxGroups = 32;
    extern __shared__ float shared[];
    float* score = shared;    // [E]
    float* key = shared + E;  // [E]: minus infinity never wins
    __shared__ float group_score[kMaxGroups];
    __shared__ int best_at[kThreads];
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const T* x = logits + row * E;
    const int tid = static_cast<int>(threadIdx.x);

    for (int e = tid; e < E; e += kThreads) {
        const float v = to_f32(x[e]);
        const float s = SOFTPLUS ? hash_sqrt_softplus(v) : 1.f / (1.f + expf(-v));
        const float biased = correction_bias != nullptr ? s + correction_bias[e] : s;
        score[e] = s;
        key[e] = biased > -3.402823466e+38f ? biased : neg_inf();
    }
    __syncthreads();

    const int size = E / groups;
    if (tid < groups) {
        float a = neg_inf(), b = neg_inf();
        for (int e = tid * size; e < (tid + 1) * size; ++e) {
            const float v = key[e];
            if (v > a) {
                b = a;
                a = v;
            } else if (v > b) {
                b = v;
            }
        }
        group_score[tid] = a + b;
    }
    __syncthreads();
    if (tid < groups) {
        int ahead = 0;
        for (int g = 0; g < groups; ++g) {
            ahead += group_score[g] > group_score[tid] || (group_score[g] == group_score[tid] && g < tid) ? 1 : 0;
        }
        if (ahead >= kept) {
            for (int e = tid * size; e < (tid + 1) * size; ++e) key[e] = neg_inf();
        }
    }
    __syncthreads();

    i32* idx = topk_idx + row * K;
    float* w = topk_w + row * K;
    float sum = 0.f;
    for (int k = 0; k < K; ++k) {
        int at = -1;
        for (int e = tid; e < E; e += kThreads) {
            if (key[e] > (at < 0 ? neg_inf() : key[at])) at = e;
        }
        best_at[tid] = at;
        __syncthreads();
        if (tid == 0) {
            int won = -1;
            for (int t = 0; t < kThreads; ++t) {
                const int e = best_at[t];
                if (e >= 0 && (won < 0 || key[e] > key[won] || (key[e] == key[won] && e < won))) won = e;
            }
            const float s = won >= 0 ? score[won] : 0.f;
            idx[k] = won >= 0 ? won : (SOFTPLUS ? -1 : 0);
            w[k] = s;
            sum += s;
            if (won >= 0) key[won] = neg_inf();
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float scale = renormalize != 0 && sum > 0.f ? scaling / sum : scaling;
        for (int k = 0; k < K; ++k) w[k] *= scale;
    }
}

template <class T, bool SOFTPLUS>
__global__ __launch_bounds__(64) void moe_topk_grouped(const T* __restrict__ logits, i32* __restrict__ topk_idx,
                                                       float* __restrict__ topk_w,
                                                       const float* __restrict__ correction_bias, int E, int K,
                                                       int renormalize, float scaling, int groups, int kept,
                                                       FireWindow win) {
    windowed<&moe_topk_grouped_rows<T, SOFTPLUS>>(
        win, by_rows(logits, E), by_rows(topk_idx, K), by_rows(topk_w, K), correction_bias, E, K,
        renormalize, scaling, groups, kept);
}

}  // namespace pie::linear
