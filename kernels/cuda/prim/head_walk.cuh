#pragma once

// One head's attention over keys taken a block's threads at a time, for the
// kernels whose rows are f32: a thread scores a key, the block folds the
// chunk into its running softmax, and each thread keeps its own columns'
// sum. No matrix core reads f32, so this is the plain form of every
// attention here: a few barriers a chunk, no shuffle, no schedule.

#include "prim/device.cuh"

namespace pie::attn {

template <class T>
__device__ __forceinline__ float as_f32(T v) {
    return static_cast<float>(v);
}

struct HeadWalk {
    float* q;      // the head's query
    float* acc;    // its values under the running softmax
    float* score;  // a key's score, then its share, a thread each
    int d;
    float top;  // the running maximum
    float sum;  // the shares' sum against it

    // The shared floats a head `d` wide takes.
    static __device__ __forceinline__ int floats(int d, int threads) { return 2 * d + threads; }

    template <class T>
    __device__ __forceinline__ void begin(float* shared, int width, const T* row) {
        q = shared;
        acc = shared + width;
        score = shared + 2 * width;
        d = width;
        top = __int_as_float(0xff800000u);
        sum = 0.f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            q[i] = as_f32(row[i]);
            acc[i] = 0.f;
        }
        __syncthreads();
    }

    // The query's product with a key's row.
    template <class T>
    __device__ __forceinline__ float dot(const T* key, int from = 0) const {
        float s = 0.f;
        for (int i = from; i < d; ++i) s += q[i] * as_f32(key[i - from]);
        return s;
    }

    // Keys `[0, n)`: `scored(j)` is key `j`'s score (minus infinity: not
    // read), `value(j)` its value's row.
    template <class Scored, class Value>
    __device__ __forceinline__ void keys(int n, Scored scored, Value value) {
        const int threads = blockDim.x;
        for (int at = 0; at < n; at += threads) {
            const int mine = at + static_cast<int>(threadIdx.x);
            score[threadIdx.x] = mine < n ? scored(mine) : __int_as_float(0xff800000u);
            __syncthreads();
            float most = top;
            for (int i = 0; i < threads; ++i) most = fmaxf(most, score[i]);
            __syncthreads();
            if (most == __int_as_float(0xff800000u)) continue;
            const float kept = top == __int_as_float(0xff800000u) ? 0.f : expf(top - most);
            score[threadIdx.x] = expf(score[threadIdx.x] - most);
            __syncthreads();
            const int here = min(threads, n - at);
            float share = 0.f;
            for (int i = 0; i < here; ++i) share += score[i];
            for (int c = threadIdx.x; c < d; c += threads) {
                float a = acc[c] * kept;
                for (int i = 0; i < here; ++i) {
                    if (score[i] != 0.f) a += score[i] * as_f32(value(at + i)[c]);
                }
                acc[c] = a;
            }
            sum = sum * kept + share;
            top = most;
            __syncthreads();
        }
    }

    // One more key, of a stated score and no value.
    __device__ __forceinline__ void valueless(float scored) {
        const float most = fmaxf(top, scored);
        if (most == __int_as_float(0xff800000u)) return;
        const float kept = top == __int_as_float(0xff800000u) ? 0.f : expf(top - most);
        for (int c = threadIdx.x; c < d; c += blockDim.x) acc[c] *= kept;
        sum = sum * kept + expf(scored - most);
        top = most;
        __syncthreads();
    }

    // The head as it lands; zeros where it read no key. `lse`, where one is
    // asked, takes its scores' log-sum-exp in base 2.
    template <class T>
    __device__ __forceinline__ void land(T* out, float* lse = nullptr) const {
        const float over = sum > 0.f ? 1.f / sum : 0.f;
        for (int c = threadIdx.x; c < d; c += blockDim.x) out[c] = Elem<T>::from_f32(acc[c] * over);
        if (lse != nullptr && threadIdx.x == 0) {
            *lse = sum > 0.f ? (top + logf(sum)) * 1.4426950408889634f : __int_as_float(0xff800000u);
        }
    }
};

}  // namespace pie::attn
