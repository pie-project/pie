#pragma once

// `attn.window_sink`: DeepSeek's attention of a drafted block's rows. A row
// reads the `window` keys that end at its `positions`, of one plane that is
// every head's keys and values, and its head's sink, one more key of score
// `sinks[head]` and no value. A block a (row, head).

#include "prim/device.hip"
#include "prim/head_walk.hip"
#include "include/window.h"

namespace pie::attn {

template <class T, class KV, class S>
__device__ __forceinline__ void window_sink_rows(
    Live live, const T* __restrict__ q, const KV* __restrict__ keys,
    const u32* __restrict__ indices, const u32* __restrict__ indptr, u64 stride, int page_size,
    u64 page_stride, int window, const i32* __restrict__ positions,
    const i32* __restrict__ req_of_token, const S* __restrict__ sinks, T* __restrict__ o,
    float scale, int heads, int head_dim) {
    extern __shared__ float shared[];
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const int head = static_cast<int>(blockIdx.y);
    const long long cell = (row * heads + head) * head_dim;
    const int last = positions[row];
    const int n = max(0, min(last + 1, window));
    const int first = last + 1 - n;
    const u32* pages = indices + indptr[req_of_token[row]];
    auto key = [&](int j) {
        const int at = first + j;
        return keys + pages[at / page_size] * page_stride + static_cast<u64>(at % page_size) * stride;
    };
    const float sink = as_f32(sinks[head]);

    HeadWalk walk;
    walk.begin(shared, head_dim, q + cell);
    walk.keys(n, [&](int j) { return scale * walk.dot(key(j)); }, key);
    walk.valueless(sink);
    walk.land(o + cell);
}

template <class T, class KV, class S>
__global__ void window_sink(const T* __restrict__ q, const KV* __restrict__ keys,
                            const u32* __restrict__ indices, const u32* __restrict__ indptr, u64 stride,
                            int page_size, u64 page_stride, int window, const i32* __restrict__ positions,
                            const i32* __restrict__ req_of_token, const S* __restrict__ sinks,
                            T* __restrict__ o, float scale, int heads, int head_dim,
                            FireWindow win) {
    windowed<&window_sink_rows<T, KV, S>>(
        win, by_rows(q, heads * head_dim), keys, indices, indptr, stride, page_size, page_stride,
        window, by_rows(positions, 1), by_rows(req_of_token, 1), sinks,
        by_rows(o, heads * head_dim), scale, heads, head_dim);
}

}  // namespace pie::attn
