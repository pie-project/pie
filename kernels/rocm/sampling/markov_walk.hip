#pragma once

// DSpark's Markov head over a drafted block's readouts (DeepSeek-V4.1): a
// readout at depth `i` of its block takes the bias `head . embed[t]` of the
// token `t` the readout before it picked (at depth 0, its own token), and
// picks its biased logits' argmax. `markov_plan` finds each readout's depth;
// `markov_step`, once a depth, biases the readouts at it, a block a
// (vocabulary run, readout), and folds their argmax. The scratch is a key a
// readout, then a depth a readout.

#include "prim/device.hip"

namespace pie::sampling {

// A readout's argmax as one orderable word: the value's ordered bits high,
// the column complemented low, so the most is the first column of the
// largest value.
__device__ __forceinline__ u64 key_of(float v, u32 column) {
    const u32 bits = __float_as_uint(v);
    const u32 ordered = (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
    return (static_cast<u64>(ordered) << 32) | (0xffffffffu - column);
}
__device__ __forceinline__ int pick_of(u64 key) { return static_cast<int>(0xffffffffu - static_cast<u32>(key)); }

__device__ __forceinline__ i32* depths(u64* keys, int readouts) { return reinterpret_cast<i32*>(keys + readouts); }

// A readout's depth: its position past its block's first
// (`ends - steps + 1`), -1 outside its block. One whose readout before it is
// not its block's row before is walked as a block's first.
__global__ void markov_plan(const i32* __restrict__ positions, const i32* __restrict__ ends, int readouts, int steps,
                            u64* __restrict__ keys) {
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= readouts) return;
    auto place = [&](int at) {
        const int d = positions[at] - (ends[at] - steps + 1);
        return d >= 0 && d < steps ? d : -1;
    };
    const int d = place(r);
    keys[r] = 0;
    depths(keys, readouts)[r] = d > 0 && (r == 0 || place(r - 1) != d - 1 || ends[r - 1] != ends[r]) ? 0 : d;
}

template <class T, class W, int RANK>
__global__ void markov_step(const T* __restrict__ logits, const i32* __restrict__ tokens,
                            const W* __restrict__ embed, const W* __restrict__ head, T* __restrict__ biased,
                            u64* __restrict__ keys, int readouts, int vocab, int s) {
    __shared__ float e[RANK];
    __shared__ u64 best[256];
    const int r = static_cast<int>(blockIdx.y);
    const int depth = depths(keys, readouts)[r];
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int v = static_cast<int>(blockIdx.x) * threads + tid;
    const long long at = static_cast<long long>(r) * vocab + v;
    // Outside any block: its row as it was, once.
    if (depth < 0 && s == 0 && v < vocab) biased[at] = logits[at];
    if (depth != s) return;

    const int token = s == 0 ? tokens[r] : pick_of(keys[r - 1]);
    const W* from = embed + static_cast<long long>(token) * RANK;
    for (int c = tid; c < RANK; c += threads) e[c] = to_f32(from[c]);
    __syncthreads();
    u64 mine = 0;
    if (v < vocab) {
        const W* row = head + static_cast<long long>(v) * RANK;
        float y = 0.f;
        for (int c = 0; c < RANK; ++c) y += e[c] * to_f32(row[c]);
        y += to_f32(logits[at]);
        biased[at] = from_f32<T>(y);
        mine = key_of(y, static_cast<u32>(v));
    }
    best[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        for (int t = 1; t < threads; ++t) mine = best[t] > mine ? best[t] : mine;
        atomicMax(&keys[r], mine);
    }
}

__global__ void markov_picks(const u64* __restrict__ keys, i32* __restrict__ picks, int readouts) {
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r < readouts) picks[r] = pick_of(keys[r]);
}

}  // namespace pie::sampling
