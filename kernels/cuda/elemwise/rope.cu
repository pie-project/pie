#include "prim/device.cuh"
#include "prim/rope.cuh"
#include "window.cuh"

namespace pie::elemwise {

template <class T>
using Elem = ::pie::Elem<T>;

// Heads of `T`: bf16, or f16 (each turned pair rounded to f16 once).
template <class T = bf16>
__device__ __forceinline__ void rope_full_rows(Live live, T* __restrict__ q, T* __restrict__ k,
                                               const i32* __restrict__ positions, int num_q_heads,
                                               int num_kv_heads, int head_dim, float theta,
                                               bool interleaved, int cache_pairs,
                                               int heads_per_block)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;

    const int half = head_dim / 2;
    const int pos = positions[n];

    extern __shared__ float rope_cs[];
    const int cached = cache_pairs;
    for (int dp = threadIdx.x; dp < cached; dp += blockDim.x) {
        const float freq = powf(theta, -2.f * static_cast<float>(dp) /
                                       static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(ang, &s, &c);
        rope_cs[dp] = c;
        rope_cs[cached + dp] = s;
    }
    if (cached > 0) __syncthreads();

    const int head_base = blockIdx.y * heads_per_block;
    const int heads_here = min(heads_per_block, total_heads - head_base);
    for (int t = threadIdx.x; t < heads_here * half; t += blockDim.x) {
        const int head_idx = head_base + t / half;
        const int dim_pair = t % half;

        float cos_v, sin_v;
        if (dim_pair < cached) {
            cos_v = rope_cs[dim_pair];
            sin_v = rope_cs[cached + dim_pair];
        } else {
            const float freq = powf(theta, -2.f * static_cast<float>(dim_pair) /
                                           static_cast<float>(head_dim));
            const float ang = static_cast<float>(pos) * freq;
            __sincosf(ang, &sin_v, &cos_v);
        }

        if (head_idx < num_q_heads) {
            T* qp = q + (static_cast<long long>(n) * num_q_heads +
                                     head_idx) * head_dim;
            if (interleaved) rotate_pair_interleaved(qp, dim_pair, cos_v, sin_v);
            else rotate_pair(qp, half, dim_pair, cos_v, sin_v);
            continue;
        }
        {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k + (static_cast<long long>(n) * num_kv_heads +
                                     kv_h) * head_dim;
            if (interleaved) rotate_pair_interleaved(kp, dim_pair, cos_v, sin_v);
            else rotate_pair(kp, half, dim_pair, cos_v, sin_v);
        }
    }
}

template <class T = bf16>
__global__ void rope_full(T* __restrict__ q, T* __restrict__ k, const i32* __restrict__ positions,
                          int num_q_heads, int num_kv_heads, int head_dim, float theta,
                          bool interleaved, int cache_pairs, int heads_per_block, FireWindow win)
{
    windowed<&rope_full_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                 by_rows(k, num_kv_heads * head_dim), by_rows(positions, 1),
                                 num_q_heads, num_kv_heads, head_dim, theta, interleaved,
                                 cache_pairs, heads_per_block);
}

// YaRN over q and k in place.
template <class T>
__device__ __forceinline__ void rope_yarn_rows(Live live, T* __restrict__ q,
                                               T* __restrict__ k,
                                               const i32* __restrict__ positions, int num_q_heads,
                                               int num_kv_heads, int head_dim, float theta,
                                               float factor, float low_dim, float high_dim,
                                               float mscale, bool interleaved, int heads_per_block,
                                               int cache_pairs)
{
    extern __shared__ float2 yarn_cs[];
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    const int half = head_dim / 2;
    const int pos = positions[n];

    auto angle = [&](int d) -> float2 {
        const float base_freq = powf(theta,
            -2.f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float freq = yarn_original_freq(base_freq, factor,
                                              low_dim, high_dim, d);
        float cos_v, sin_v;
        __sincosf(static_cast<float>(pos) * freq, &sin_v, &cos_v);
        return make_float2(cos_v * mscale, sin_v * mscale);
    };
    for (int d = threadIdx.x; d < cache_pairs; d += blockDim.x) {
        yarn_cs[d] = angle(d);
    }
    if (cache_pairs > 0) __syncthreads();

    const int head_base = blockIdx.y * heads_per_block;
    const int heads_here = min(heads_per_block, total_heads - head_base);
    for (int t = threadIdx.x; t < heads_here * half; t += blockDim.x) {
        const int head_idx = head_base + t / half;
        const int dim_pair = t % half;
        const float2 cs = dim_pair < cache_pairs ? yarn_cs[dim_pair]
                                                 : angle(dim_pair);

        if (head_idx < num_q_heads) {
            T* qp = q + (static_cast<long long>(n) * num_q_heads +
                                     head_idx) * head_dim;
            if (interleaved) rotate_pair_interleaved(qp, dim_pair, cs.x, cs.y);
            else             rotate_pair(qp, half, dim_pair, cs.x, cs.y);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k + (static_cast<long long>(n) * num_kv_heads +
                                     kv_h) * head_dim;
            if (interleaved) rotate_pair_interleaved(kp, dim_pair, cs.x, cs.y);
            else             rotate_pair(kp, half, dim_pair, cs.x, cs.y);
        }
    }
}

template <class T>
__global__ void rope_yarn(T* __restrict__ q, T* __restrict__ k,
                          const i32* __restrict__ positions, int num_q_heads, int num_kv_heads,
                          int head_dim, float theta, float factor, float low_dim, float high_dim,
                          float mscale, bool interleaved, int heads_per_block, int cache_pairs,
                          FireWindow win)
{
    windowed<&rope_yarn_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                              by_rows(k, num_kv_heads * head_dim), by_rows(positions, 1),
                              num_q_heads, num_kv_heads, head_dim, theta, factor, low_dim, high_dim,
                              mscale, interleaved, heads_per_block, cache_pairs);
}

template <class T>
__device__ __forceinline__ void rope_partial_rows(Live live, T* __restrict__ q, T* __restrict__ k,
                                                  const i32* __restrict__ positions,
                                                  int position_delta, int num_q_heads,
                                                  int num_kv_heads, int head_dim, int rotary_dim,
                                                  int span, float theta)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    // the first rotary_dim/2 pairs of each head turn, each pair `span` apart
    // at theta^(-i/span): span = rotary_dim/2 for a plain partial rotary (HF,
    // mlx-lm, llama.cpp), head_dim/2 for a proportional one (Gemma 4's global
    // layers). Every other entry is left alone.
    const int pairs = rotary_dim / 2;
    const int pos = positions[n] + position_delta;

    for (int t = threadIdx.x; t < total_heads * pairs; t += blockDim.x) {
        const int head_idx = t / pairs;
        const int dim_pair = t % pairs;

        const float freq = powf(theta,
            -static_cast<float>(dim_pair) / static_cast<float>(span));
        const float ang = static_cast<float>(pos) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        if (head_idx < num_q_heads) {
            T* qp = q +
                (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim;
            const float a = Elem<T>::to_f32(qp[dim_pair]);
            const float b = Elem<T>::to_f32(qp[dim_pair + span]);
            qp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            qp[dim_pair + span] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k +
                (static_cast<long long>(n) * num_kv_heads + kv_h) * head_dim;
            const float a = Elem<T>::to_f32(kp[dim_pair]);
            const float b = Elem<T>::to_f32(kp[dim_pair + span]);
            kp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            kp[dim_pair + span] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
    }
}

template <class T>
__global__ void rope_partial(T* __restrict__ q, T* __restrict__ k,
                             const i32* __restrict__ positions, int position_delta, int num_q_heads,
                             int num_kv_heads, int head_dim, int rotary_dim, int span, float theta,
                             FireWindow win)
{
    windowed<&rope_partial_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                    by_rows(k, num_kv_heads * head_dim), by_rows(positions, 1),
                                    position_delta, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                                    span, theta);
}

// `rope_partial_last` with a row's heads spread over `gridDim.y` blocks of
// `heads_per_block`, each block working the row's `rotary_dim / 2` angles
// out once (the same expression the per-element walk evaluates) into shared
// memory before its heads rotate. `rotary_dim / 2 <= blockDim.x`.
__device__ __forceinline__ void rope_partial_last_spread_rows(
    Live live, bf16* __restrict__ q, const i32* __restrict__ positions, int num_q_heads,
    int head_dim, int rotary_dim, float theta, bool inverse, bool interleaved, float yarn_factor,
    float yarn_low_dim, float yarn_high_dim, int heads_per_block)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int rope_half = rotary_dim / 2;
    const int offset = head_dim - rotary_dim;
    const int pos = positions[n];
    extern __shared__ float2 cs_part[];
    for (int d = threadIdx.x; d < rope_half; d += blockDim.x) {
        float freq = powf(theta, -2.f * static_cast<float>(d) / static_cast<float>(rotary_dim));
        if (yarn_factor > 1.f) {
            freq = yarn_original_freq(freq, yarn_factor, yarn_low_dim, yarn_high_dim, d);
        }
        const float ang = (inverse ? -1.f : 1.f) * static_cast<float>(pos) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);
        cs_part[d] = make_float2(cos_v, sin_v);
    }
    __syncthreads();
    const int h0 = static_cast<int>(blockIdx.y) * heads_per_block;
    const int h1 = min(h0 + heads_per_block, num_q_heads);
    for (int t = threadIdx.x; t < (h1 - h0) * rope_half; t += blockDim.x) {
        const int head_idx = h0 + t / rope_half;
        const int dim_pair = t % rope_half;
        const float2 c = cs_part[dim_pair];
        bf16* base = q + static_cast<long long>(n * num_q_heads + head_idx) * head_dim;
        const int i = interleaved ? offset + 2 * dim_pair : offset + dim_pair;
        const int j = interleaved ? offset + 2 * dim_pair + 1 : offset + dim_pair + rope_half;
        const float a = bf16_to_f32(base[i]);
        const float b = bf16_to_f32(base[j]);
        base[i] = f32_to_bf16(a * c.x - b * c.y);
        base[j] = f32_to_bf16(b * c.x + a * c.y);
    }
}

__global__ void rope_partial_last_spread(bf16* __restrict__ q, const i32* __restrict__ positions,
                                         int num_q_heads, int head_dim, int rotary_dim, float theta,
                                         bool inverse, bool interleaved, float yarn_factor,
                                         float yarn_low_dim, float yarn_high_dim,
                                         int heads_per_block, FireWindow win)
{
    windowed<&rope_partial_last_spread_rows>(win, by_rows(q, num_q_heads * head_dim),
                                             by_rows(positions, 1), num_q_heads, head_dim,
                                             rotary_dim, theta, inverse, interleaved, yarn_factor,
                                             yarn_low_dim, yarn_high_dim, heads_per_block);
}

// `rope_partial_last_spread` four pairs a thread: interleaved, a thread's
// pairs are one 16-byte run of the tail; split halves, an 8-byte run of
// each. The angles are the spread form's, worked out once a block into
// shared memory, so the same values land. `rotary_dim % 8 == 0`,
// `head_dim % 8 == 0`, `rotary_dim / 2 <= blockDim.x`.
__device__ __forceinline__ void rope_partial_last_vec_rows(Live live, bf16* __restrict__ q,
                                                           const i32* __restrict__ positions,
                                                           int num_q_heads, int head_dim,
                                                           int rotary_dim, float theta,
                                                           bool inverse, bool interleaved,
                                                           float yarn_factor, float yarn_low_dim,
                                                           float yarn_high_dim, int heads_per_block)
{
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int rope_half = rotary_dim / 2;
    const int offset = head_dim - rotary_dim;
    const int pos = positions[n];
    extern __shared__ float2 cs_part[];
    for (int d = threadIdx.x; d < rope_half; d += blockDim.x) {
        float freq = powf(theta, -2.f * static_cast<float>(d) / static_cast<float>(rotary_dim));
        if (yarn_factor > 1.f) {
            freq = yarn_original_freq(freq, yarn_factor, yarn_low_dim, yarn_high_dim, d);
        }
        const float ang = (inverse ? -1.f : 1.f) * static_cast<float>(pos) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);
        cs_part[d] = make_float2(cos_v, sin_v);
    }
    __syncthreads();
    const int per_head = rope_half / 4;
    const int h0 = static_cast<int>(blockIdx.y) * heads_per_block;
    const int h1 = min(h0 + heads_per_block, num_q_heads);
    for (int t = threadIdx.x; t < (h1 - h0) * per_head; t += blockDim.x) {
        const int head_idx = h0 + t / per_head;
        const int c = t % per_head;
        bf16* base = q + static_cast<long long>(n * num_q_heads + head_idx) * head_dim + offset;
        if (interleaved) {
            bf16 v[8];
            *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(base + 8 * c);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 cs = cs_part[4 * c + u];
                const float a = bf16_to_f32(v[2 * u]);
                const float b = bf16_to_f32(v[2 * u + 1]);
                v[2 * u] = f32_to_bf16(a * cs.x - b * cs.y);
                v[2 * u + 1] = f32_to_bf16(b * cs.x + a * cs.y);
            }
            *reinterpret_cast<uint4*>(base + 8 * c) = *reinterpret_cast<const uint4*>(v);
        } else {
            bf16 lo[4], hi[4];
            *reinterpret_cast<uint2*>(lo) = *reinterpret_cast<const uint2*>(base + 4 * c);
            *reinterpret_cast<uint2*>(hi) = *reinterpret_cast<const uint2*>(base + rope_half + 4 * c);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 cs = cs_part[4 * c + u];
                const float a = bf16_to_f32(lo[u]);
                const float b = bf16_to_f32(hi[u]);
                lo[u] = f32_to_bf16(a * cs.x - b * cs.y);
                hi[u] = f32_to_bf16(b * cs.x + a * cs.y);
            }
            *reinterpret_cast<uint2*>(base + 4 * c) = *reinterpret_cast<const uint2*>(lo);
            *reinterpret_cast<uint2*>(base + rope_half + 4 * c) = *reinterpret_cast<const uint2*>(hi);
        }
    }
}

__global__ void rope_partial_last_vec(bf16* __restrict__ q, const i32* __restrict__ positions,
                                      int num_q_heads, int head_dim, int rotary_dim, float theta,
                                      bool inverse, bool interleaved, float yarn_factor,
                                      float yarn_low_dim, float yarn_high_dim, int heads_per_block,
                                      FireWindow win)
{
    windowed<&rope_partial_last_vec_rows>(win, by_rows(q, num_q_heads * head_dim),
                                          by_rows(positions, 1), num_q_heads, head_dim, rotary_dim,
                                          theta, inverse, interleaved, yarn_factor, yarn_low_dim,
                                          yarn_high_dim, heads_per_block);
}

template <class T>
__device__ __forceinline__ void rope_partial_last_rows(Live live, T* __restrict__ q,
                                                       T* __restrict__ k,
                                                       const i32* __restrict__ positions,
                                                       int num_q_heads, int num_kv_heads,
                                                       int head_dim, int rotary_dim, float theta,
                                                       bool inverse, bool interleaved,
                                                       float yarn_factor, float yarn_low_dim,
                                                       float yarn_high_dim)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    const int rope_half = rotary_dim / 2;
    const int offset = head_dim - rotary_dim;
    const int pos = positions[n];

    for (int t = threadIdx.x; t < total_heads * rope_half; t += blockDim.x) {
        const int head_idx = t / rope_half;
        const int dim_pair = t % rope_half;

        float freq = powf(theta,
            -2.f * static_cast<float>(dim_pair) /
                   static_cast<float>(rotary_dim));
        if (yarn_factor > 1.f) {
            freq = yarn_original_freq(freq, yarn_factor,
                                      yarn_low_dim, yarn_high_dim, dim_pair);
        }
        const float ang = (inverse ? -1.f : 1.f) * static_cast<float>(pos) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        const bool is_q = (head_idx < num_q_heads);
        T* base = is_q
            ? q + static_cast<long long>(n * num_q_heads + head_idx) * head_dim
            : k + static_cast<long long>(n * num_kv_heads + (head_idx - num_q_heads)) * head_dim;

        const int i = interleaved ? offset + 2 * dim_pair : offset + dim_pair;
        const int j = interleaved ? offset + 2 * dim_pair + 1
                                  : offset + dim_pair + rope_half;
        const float a = Elem<T>::to_f32(base[i]);
        const float b = Elem<T>::to_f32(base[j]);
        base[i] = Elem<T>::from_f32(a * cos_v - b * sin_v);
        base[j] = Elem<T>::from_f32(b * cos_v + a * sin_v);
    }
}

template <class T>
__global__ void rope_partial_last(T* __restrict__ q, T* __restrict__ k,
                                  const i32* __restrict__ positions, int num_q_heads,
                                  int num_kv_heads, int head_dim, int rotary_dim, float theta,
                                  bool inverse, bool interleaved, float yarn_factor,
                                  float yarn_low_dim, float yarn_high_dim, FireWindow win)
{
    windowed<&rope_partial_last_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                      by_rows(k, num_kv_heads * head_dim), by_rows(positions, 1),
                                      num_q_heads, num_kv_heads, head_dim, rotary_dim, theta,
                                      inverse, interleaved, yarn_factor, yarn_low_dim,
                                      yarn_high_dim);
}

constexpr int kRopeInterleaved = 0;
constexpr int kRopeNeox = 1;
constexpr int kRopeSplit = 2;
constexpr int kRopeSplitLadder = 3;
// interleaved pairs, channel `k` of a block at the angle `k mod block/2`
constexpr int kRopeInterleavedTiled = 4;

template <class T, int FORM>
__device__ __forceinline__ void rope_axes_rows(Live live, const T* __restrict__ x,
                                               const float* __restrict__ positions,
                                               T* __restrict__ o, int axes, int d0, int d1, int d2,
                                               int d3, float t0, float t1, float t2, float t3,
                                               int rotary_dim, int head_dim, int heads)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int dims[4] = {d0, d1, d2, d3};
    const float thetas[4] = {t0, t1, t2, t3};
    const int angles = rotary_dim / 2;
    const int width = heads * head_dim;

    const float* pos = positions + static_cast<long long>(n) * axes;
    const T* xr = x + static_cast<long long>(n) * width;
    T* orow = o + static_cast<long long>(n) * width;

    if constexpr (FORM == kRopeSplitLadder) {
        int span = 0;
        for (int a = 0; a < axes; ++a) span += dims[a];
        const int pad = (heads * rotary_dim - span) / 2;
        for (int idx = threadIdx.x; idx < heads * angles; idx += blockDim.x) {
            const int head = idx / angles;
            const int angle = idx % angles;
            float cos_v = 1.f;
            float sin_v = 0.f;
            if (idx >= pad) {
                const int slot = idx - pad;
                const int axis = slot % axes;
                const int f = slot / axes;
                const int ladder = dims[axis] / 2;
                const float exponent =
                    ladder > 1 ? static_cast<float>(f) / static_cast<float>(ladder - 1) : 0.f;
                sincosf(pos[axis] * powf(thetas[axis], exponent), &sin_v, &cos_v);
            }
            const int lo = angle;
            const int hi = angle + angles;
            const T* xh = xr + static_cast<long long>(head) * head_dim;
            T* oh = orow + static_cast<long long>(head) * head_dim;
            const float a = Elem<T>::to_f32(xh[lo]);
            const float b = Elem<T>::to_f32(xh[hi]);
            oh[lo] = Elem<T>::from_f32(a * cos_v - b * sin_v);
            oh[hi] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
        return;
    }

    for (int idx = threadIdx.x; idx < heads * angles; idx += blockDim.x) {
        const int head = idx / angles;
        const int angle = idx % angles;

        int axis = 0;
        int first_angle = 0;
        int first_channel = 0;
        while (axis < axes && angle >= first_angle + dims[axis] / 2) {
            first_angle += dims[axis] / 2;
            first_channel += dims[axis];
            ++axis;
        }

        if (axis >= axes) continue;
        const int within = angle - first_angle;

        if constexpr (FORM == kRopeInterleavedTiled) {
            const int half = dims[axis] / 2;
            const int k = 2 * within;
            float cos_lo, sin_lo, cos_hi, sin_hi;
            sincosf(pos[axis] * powf(thetas[axis],
                -2.f * static_cast<float>(k % half) / static_cast<float>(dims[axis])), &sin_lo, &cos_lo);
            sincosf(pos[axis] * powf(thetas[axis],
                -2.f * static_cast<float>((k + 1) % half) / static_cast<float>(dims[axis])), &sin_hi, &cos_hi);
            const int lo = first_channel + k;
            const T* xh = xr + static_cast<long long>(head) * head_dim;
            T* oh = orow + static_cast<long long>(head) * head_dim;
            const float a = Elem<T>::to_f32(xh[lo]);
            const float b = Elem<T>::to_f32(xh[lo + 1]);
            oh[lo] = Elem<T>::from_f32(a * cos_lo - b * sin_lo);
            oh[lo + 1] = Elem<T>::from_f32(b * cos_hi + a * sin_hi);
            continue;
        }

        const float freq = powf(thetas[axis],
            -2.f * static_cast<float>(within) / static_cast<float>(dims[axis]));
        float cos_v, sin_v;
        __sincosf(pos[axis] * freq, &sin_v, &cos_v);

        int lo;
        int hi;
        if constexpr (FORM == kRopeInterleaved) {
            lo = first_channel + 2 * within;
            hi = lo + 1;
        } else if constexpr (FORM == kRopeNeox) {
            lo = angle;
            hi = angle + angles;
        } else {
            lo = first_channel + within;
            hi = first_channel + dims[axis] / 2 + within;
        }

        const T* xh = xr + static_cast<long long>(head) * head_dim;
        T* oh = orow + static_cast<long long>(head) * head_dim;
        const float a = Elem<T>::to_f32(xh[lo]);
        const float b = Elem<T>::to_f32(xh[hi]);
        oh[lo] = Elem<T>::from_f32(a * cos_v - b * sin_v);
        oh[hi] = Elem<T>::from_f32(b * cos_v + a * sin_v);
    }

    if (o != x) {
        const int tail = head_dim - rotary_dim;
        for (int idx = threadIdx.x; idx < heads * tail; idx += blockDim.x) {
            const int head = idx / tail;
            const int i = rotary_dim + idx % tail;
            orow[head * head_dim + i] = xr[head * head_dim + i];
        }
    }
}

template <class T, int FORM>
__global__ void rope_axes(const T* __restrict__ x, const float* __restrict__ positions,
                          T* __restrict__ o, int axes, int d0, int d1, int d2, int d3, float t0,
                          float t1, float t2, float t3, int rotary_dim, int head_dim, int heads,
                          FireWindow win)
{
    windowed<&rope_axes_rows<T, FORM>>(win, by_rows(x, heads * head_dim), by_rows(positions, axes),
                                       by_rows(o, heads * head_dim), axes, d0, d1, d2, d3, t0, t1,
                                       t2, t3, rotary_dim, head_dim, heads);
}

template <class T>
using Elem = ::pie::Elem<T>;

template <class T>
__device__ __forceinline__ void rope_mrope_rows(Live live, T* __restrict__ q, T* __restrict__ k,
                                                const i32* __restrict__ positions, int num_q_heads,
                                                int num_kv_heads, int head_dim, int rotary_dim,
                                                float theta, int s0, int s1, int s2)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    // The rotated prefix is its own neox head: pairs (i, i + rotary_dim/2)
    // at theta^(-2i/rotary_dim), as `rope_partial` and upstream turn it.
    const int half = rotary_dim / 2;

    const int pos_t = positions[3 * n + 0];
    const int pos_h = positions[3 * n + 1];
    const int pos_w = positions[3 * n + 2];
    (void)s0;

    for (int t = threadIdx.x; t < total_heads * half; t += blockDim.x) {
        const int head_idx = t / half;
        const int dim_pair = t % half;

        int axis_pos;
        const int m = dim_pair % 3;
        if (m == 1 && dim_pair < 3 * s1)      axis_pos = pos_h;
        else if (m == 2 && dim_pair < 3 * s2) axis_pos = pos_w;
        else                                  axis_pos = pos_t;

        const float freq = powf(theta,
            -2.f * static_cast<float>(dim_pair) /
                   static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(axis_pos) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        if (head_idx < num_q_heads) {
            T* qp = q +
                (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim;
            const float a = Elem<T>::to_f32(qp[dim_pair]);
            const float b = Elem<T>::to_f32(qp[dim_pair + half]);
            qp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            qp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k +
                (static_cast<long long>(n) * num_kv_heads + kv_h) * head_dim;
            const float a = Elem<T>::to_f32(kp[dim_pair]);
            const float b = Elem<T>::to_f32(kp[dim_pair + half]);
            kp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            kp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
    }
}

template <class T>
__global__ void rope_mrope(T* __restrict__ q, T* __restrict__ k, const i32* __restrict__ positions,
                           int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
                           float theta, int s0, int s1, int s2, FireWindow win)
{
    windowed<&rope_mrope_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                  by_rows(k, num_kv_heads * head_dim), by_rows(positions, 3),
                                  num_q_heads, num_kv_heads, head_dim, rotary_dim, theta, s0, s1,
                                  s2);
}


template <class T>
__device__ __forceinline__ void rope_mrope_blocked_rows(Live live, T* __restrict__ q,
                                                        T* __restrict__ k,
                                                        const i32* __restrict__ positions,
                                                        int num_q_heads, int num_kv_heads,
                                                        int head_dim, int rotary_dim, float theta,
                                                        int s0, int s1, int s2)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    const int half = rotary_dim / 2;
    const int total = s0 + s1 + s2;

    const int pos[3] = { positions[3 * n + 0],
                         positions[3 * n + 1],
                         positions[3 * n + 2] };

    for (int t = threadIdx.x; t < total_heads * half; t += blockDim.x) {
        const int head_idx = t / half;
        const int dim_pair = t % half;

        if (dim_pair >= total) continue;

        int axis;
        int within;
        int width;
        if (dim_pair < s0)           { axis = 0; within = dim_pair; width = s0; }
        else if (dim_pair < s0 + s1) { axis = 1; within = dim_pair - s0; width = s1; }
        else                         { axis = 2; within = dim_pair - s0 - s1; width = s2; }

        // (each section's own ladder)
        const float freq = powf(theta,
            -static_cast<float>(within) / static_cast<float>(width));
        const float ang = static_cast<float>(pos[axis]) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        if (head_idx < num_q_heads) {
            T* qp = q +
                (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim;
            const float a = Elem<T>::to_f32(qp[dim_pair]);
            const float b = Elem<T>::to_f32(qp[dim_pair + half]);
            qp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            qp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k +
                (static_cast<long long>(n) * num_kv_heads + kv_h) * head_dim;
            const float a = Elem<T>::to_f32(kp[dim_pair]);
            const float b = Elem<T>::to_f32(kp[dim_pair + half]);
            kp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            kp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
    }
}

template <class T>
__global__ void rope_mrope_blocked(T* __restrict__ q, T* __restrict__ k,
                                   const i32* __restrict__ positions, int num_q_heads,
                                   int num_kv_heads, int head_dim, int rotary_dim, float theta,
                                   int s0, int s1, int s2, FireWindow win)
{
    windowed<&rope_mrope_blocked_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                          by_rows(k, num_kv_heads * head_dim),
                                          by_rows(positions, 3), num_q_heads, num_kv_heads,
                                          head_dim, rotary_dim, theta, s0, s1, s2);
}

template <class T>
__device__ __forceinline__ void rope_mrope_split_rows(Live live, T* __restrict__ q,
                                                      T* __restrict__ k,
                                                      const i32* __restrict__ positions,
                                                      int num_q_heads, int num_kv_heads,
                                                      int head_dim, int rotary_dim, float theta,
                                                      int s0, int s1, int s2)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    const int half = head_dim / 2;
    const int rope_angles = rotary_dim / 2;
    const int total = s0 + s1 + s2;

    const int pos[3] = { positions[3 * n + 0],
                         positions[3 * n + 1],
                         positions[3 * n + 2] };

    for (int t = threadIdx.x; t < total_heads * half; t += blockDim.x) {
        const int head_idx = t / half;
        const int dim_pair = t % half;

        if (dim_pair >= rope_angles) continue;
        if (dim_pair >= total) continue;

        int axis, within, before, width;
        if (dim_pair < s0) {
            axis = 0; within = dim_pair; before = 0; width = s0;
        } else if (dim_pair < s0 + s1) {
            axis = 1; within = dim_pair - s0; before = s0; width = s1;
        } else {
            axis = 2; within = dim_pair - s0 - s1; before = s0 + s1; width = s2;
        }
        if (width <= 0) continue;

        const float freq = powf(theta, -static_cast<float>(within) / static_cast<float>(width));
        const float ang = static_cast<float>(pos[axis]) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        const int i1 = 2 * before + within;
        const int i2 = i1 + width;
        if (head_idx < num_q_heads) {
            T* qp = q +
                (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim;
            const float a = Elem<T>::to_f32(qp[i1]);
            const float b = Elem<T>::to_f32(qp[i2]);
            qp[i1] = Elem<T>::from_f32(a * cos_v - b * sin_v);
            qp[i2] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k +
                (static_cast<long long>(n) * num_kv_heads + kv_h) * head_dim;
            const float a = Elem<T>::to_f32(kp[i1]);
            const float b = Elem<T>::to_f32(kp[i2]);
            kp[i1] = Elem<T>::from_f32(a * cos_v - b * sin_v);
            kp[i2] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
    }
}

template <class T>
__global__ void rope_mrope_split(T* __restrict__ q, T* __restrict__ k,
                                 const i32* __restrict__ positions, int num_q_heads,
                                 int num_kv_heads, int head_dim, int rotary_dim, float theta,
                                 int s0, int s1, int s2, FireWindow win)
{
    windowed<&rope_mrope_split_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                        by_rows(k, num_kv_heads * head_dim), by_rows(positions, 3),
                                        num_q_heads, num_kv_heads, head_dim, rotary_dim, theta, s0,
                                        s1, s2);
}

// M-RoPE over contiguous sections at the head's own frequencies (Qwen2-VL's
// text turn): pair i of the rotated prefix, (i, i + rotary_dim/2), turns at
// theta^(-2i/rotary_dim) by the temporal position for i < s0, the row's for
// the next s1, the column's for the next s2, the temporal one past them.
template <class T>
__device__ __forceinline__ void rope_mrope_sections_rows(Live live, T* __restrict__ q,
                                                         T* __restrict__ k,
                                                         const i32* __restrict__ positions,
                                                         int num_q_heads, int num_kv_heads,
                                                         int head_dim, int rotary_dim, float theta,
                                                         int s0, int s1, int s2)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int total_heads = num_q_heads + num_kv_heads;
    const int half = rotary_dim / 2;

    const int pos[3] = { positions[3 * n + 0],
                         positions[3 * n + 1],
                         positions[3 * n + 2] };

    for (int t = threadIdx.x; t < total_heads * half; t += blockDim.x) {
        const int head_idx = t / half;
        const int dim_pair = t % half;

        int axis = 0;
        if (dim_pair >= s0 && dim_pair < s0 + s1) axis = 1;
        else if (dim_pair >= s0 + s1 && dim_pair < s0 + s1 + s2) axis = 2;

        const float freq = powf(theta,
            -2.f * static_cast<float>(dim_pair) /
                   static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos[axis]) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);

        if (head_idx < num_q_heads) {
            T* qp = q +
                (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim;
            const float a = Elem<T>::to_f32(qp[dim_pair]);
            const float b = Elem<T>::to_f32(qp[dim_pair + half]);
            qp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            qp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        } else {
            const int kv_h = head_idx - num_q_heads;
            T* kp = k +
                (static_cast<long long>(n) * num_kv_heads + kv_h) * head_dim;
            const float a = Elem<T>::to_f32(kp[dim_pair]);
            const float b = Elem<T>::to_f32(kp[dim_pair + half]);
            kp[dim_pair]        = Elem<T>::from_f32(a * cos_v - b * sin_v);
            kp[dim_pair + half] = Elem<T>::from_f32(b * cos_v + a * sin_v);
        }
    }
}

template <class T>
__global__ void rope_mrope_sections(T* __restrict__ q, T* __restrict__ k,
                                    const i32* __restrict__ positions, int num_q_heads,
                                    int num_kv_heads, int head_dim, int rotary_dim, float theta,
                                    int s0, int s1, int s2, FireWindow win)
{
    windowed<&rope_mrope_sections_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                           by_rows(k, num_kv_heads * head_dim),
                                           by_rows(positions, 3), num_q_heads, num_kv_heads,
                                           head_dim, rotary_dim, theta, s0, s1, s2);
}

// The most pairs a stated table turns: a 512-wide head turned whole.
constexpr int kRopeTablePairs = 256;

// A rotation's frequencies stated outright (a checkpoint's rope scaling):
// pair i turns at position * inv_freq[i], its cos and sin scaled by mscale.
struct RopeTable {
    float inv_freq[kRopeTablePairs];
    float mscale;
};

// q's and k's heads turned at a stated table: `pairs` pairs a head, pair i
// being (i, i + span), or (2i, 2i + 1) where interleaved. With `s1` or `s2`
// set the positions are (t, h, w) triples and pair i reads its axis as
// Qwen's interleaved M-RoPE does (`rope_mrope`); otherwise one position a
// row. A row's angles are taken once, in full precision (`sincosf`), as the
// reference's cos/sin cache holds them at any length.
template <class T>
__device__ __forceinline__ void rope_table_rows(Live live, T* __restrict__ q, T* __restrict__ k,
                                                const i32* __restrict__ positions, int num_q_heads,
                                                int num_kv_heads, int head_dim, int pairs, int span,
                                                bool interleaved, int s1, int s2,
                                                const RopeTable table)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const bool mrope = s1 > 0 || s2 > 0;

    extern __shared__ float rope_table_cs[];
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        int pos;
        if (mrope) {
            const int m = i % 3;
            if (m == 1 && i < 3 * s1)      pos = positions[3 * n + 1];
            else if (m == 2 && i < 3 * s2) pos = positions[3 * n + 2];
            else                           pos = positions[3 * n + 0];
        } else {
            pos = positions[n];
        }
        float s, c;
        sincosf(static_cast<float>(pos) * table.inv_freq[i], &s, &c);
        rope_table_cs[i] = c * table.mscale;
        rope_table_cs[pairs + i] = s * table.mscale;
    }
    __syncthreads();

    const int total_heads = num_q_heads + num_kv_heads;
    for (int t = threadIdx.x; t < total_heads * pairs; t += blockDim.x) {
        const int head_idx = t / pairs;
        const int i = t % pairs;
        T* h = head_idx < num_q_heads
            ? q + (static_cast<long long>(n) * num_q_heads + head_idx) * head_dim
            : k + (static_cast<long long>(n) * num_kv_heads + head_idx - num_q_heads) * head_dim;
        const int j0 = interleaved ? 2 * i : i;
        const int j1 = interleaved ? 2 * i + 1 : i + span;
        const float c = rope_table_cs[i];
        const float s = rope_table_cs[pairs + i];
        const float a = ::pie::Elem<T>::to_f32(h[j0]);
        const float b = ::pie::Elem<T>::to_f32(h[j1]);
        h[j0] = ::pie::Elem<T>::from_f32(a * c - b * s);
        h[j1] = ::pie::Elem<T>::from_f32(b * c + a * s);
    }
}

template <class T>
__global__ void rope_table(T* __restrict__ q, T* __restrict__ k, const i32* __restrict__ positions,
                           int num_q_heads, int num_kv_heads, int head_dim, int pairs, int span,
                           bool interleaved, int s1, int s2, const RopeTable table, FireWindow win)
{
    windowed<&rope_table_rows<T>>(win, by_rows(q, num_q_heads * head_dim),
                                  by_rows(k, num_kv_heads * head_dim),
                                  by_rows(positions, s1 > 0 || s2 > 0 ? 3 : 1), num_q_heads,
                                  num_kv_heads, head_dim, pairs, span, interleaved, s1, s2,
                                  whole(table));
}

}
