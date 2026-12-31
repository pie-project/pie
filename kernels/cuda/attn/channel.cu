#include "prim/device.cuh"
#include "prim/voxels.cuh"

// `attn.channel`: attention over channels within each clip of a voxel grid.
// Two passes over a scratch of `[lanes, c, d]` f32 weights, `d` the channels
// of a group:
//   1. `scores`: one block a (clip, query channel i), one thread a key
//      channel j of i's group, summing q[r, i] * k[r, j] over the clip's
//      rows, over sqrt(rows), then their softmax;
//   2. `mix`: an output element a thread, the group's values weighed.

namespace pie::attn::channel {

using namespace ::pie::voxels;

constexpr int kMaxGroup = 256;

template <class T>
__global__ void scores(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const int* __restrict__ grid,
    float* __restrict__ weights,
    int lanes,
    int rows,
    int c,
    int d,
    int base)
{
    __shared__ float row[kMaxGroup];
    const int i = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    const Lane box = lane_at(grid, l);
    const int n = box.voxels();
    const int first = max(box.off - base, 0);
    const int last = min(box.off - base + n, rows);

    float s = 0.f;
    const int key = i / d * d + j;
    for (int r = first; r < last; ++r) {
        const size_t at = static_cast<size_t>(r) * c;
        s = fmaf(Elem<T>::to_f32(q[at + i]), Elem<T>::to_f32(k[at + key]), s);
    }
    s *= n > 0 ? 1.f / sqrtf(static_cast<float>(n)) : 0.f;
    row[j] = s;
    __syncthreads();

    float most = row[0];
    for (int e = 1; e < d; ++e) most = fmaxf(most, row[e]);
    float sum = 0.f;
    for (int e = 0; e < d; ++e) sum += expf(row[e] - most);
    weights[(static_cast<size_t>(l) * c + i) * d + j] = expf(s - most) / sum;
}

template <class T>
__global__ void mix(
    const T* __restrict__ v,
    const int* __restrict__ grid,
    const float* __restrict__ weights,
    T* __restrict__ o,
    int lanes,
    int rows,
    int c,
    int d,
    int base)
{
    const long long e = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= static_cast<long long>(rows) * c) return;
    const int r = static_cast<int>(e / c);
    const int i = static_cast<int>(e % c);
    Lane box;
    const int l = lane_of(grid, lanes, r + base, box);
    float acc = 0.f;
    if (l >= 0) {
        const float* w = weights + (static_cast<size_t>(l) * c + i) * d;
        const T* x = v + static_cast<size_t>(r) * c + i / d * d;
        for (int j = 0; j < d; ++j) acc = fmaf(w[j], Elem<T>::to_f32(x[j]), acc);
    }
    o[e] = Elem<T>::from_f32(acc);
}

}
