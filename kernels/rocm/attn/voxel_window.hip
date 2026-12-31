#pragma once

// `attn.voxel_window`: each voxel attends the box of voxels around it. A block
// takes a tile of `NT` x `NH` x `NW` neighbouring voxels of one head, counted
// from their clip's first, and walks the union of their boxes once; a key's mask
// says which of the tile's voxels read it. What a voxel meets, and in what
// order, is its tile's alone, so a launch over any run of tiles lands the bits
// a launch over all of them does.

#include "prim/device.hip"
#include "prim/voxels.hip"

namespace pie::attn::voxel_window {

using namespace ::pie::voxels;

// One axis of a tile, `N` cells: its `held` first lie in the clip, each
// reading `reach` cells of the axis; the union is `count` cells from `first`.
template <int N>
struct Axis {
    static_assert(N >= 1 && N <= 4, "four bits of a key's readers an axis");

    int at;
    int held;
    int first;
    int count;
    int reach;
    int side;
    int cells;

    // The first cell that the clip's cell `i` reads.
    __device__ __forceinline__ int from(int i) const { return min(max(i - side / 2, 0), cells - reach); }

    // Which of the tile's cells read cell `c` of the union, a bit each: those
    // from the first whose reach goes past it to the last that has begun.
    __device__ __forceinline__ unsigned readers(int c) const {
        int begun = 0, done = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int past = first + c - from(at + i);
            begun += i < held && past >= 0;
            done += i < held && past >= reach;
        }
        return (1u << begun) - (1u << done);
    }
};

template <int N>
__device__ __forceinline__ Axis<N> axis_of(int tile, int cells, int side) {
    Axis<N> a;
    a.at = tile * N;
    a.held = min(N, cells - a.at);
    a.reach = min(side, cells);
    a.side = side;
    a.cells = cells;
    a.first = a.from(a.at);
    a.count = a.from(a.at + a.held - 1) + a.reach - a.first;
    return a;
}

template <int N>
__device__ __forceinline__ int tiles_along(int cells) { return (cells + N - 1) / N; }

// A tile of the fire: its clip, whose rows count from the launch's planes'
// first, and its three axes.
template <int NT, int NH, int NW>
struct Tile {
    static constexpr int VOXELS = NT * NH * NW;

    Lane clip;
    Axis<NT> t;
    Axis<NH> h;
    Axis<NW> w;

    __device__ __forceinline__ int keys() const { return t.count * h.count * w.count; }

    // The row voxel `e` of the tile stands at, -1 past the clip's edge.
    __device__ __forceinline__ int row(int e) const {
        const int i = e / (NH * NW), j = e / NW % NH, l = e % NW;
        if (i >= t.held || j >= h.held || l >= w.held) return -1;
        return ravel(clip, t.at + i, h.at + j, w.at + l);
    }

    // The row key `j` of the union stands at, and which of the tile's voxels
    // read it: four bits an axis.
    __device__ __forceinline__ int key(int j) const {
        const int plane = h.count * w.count;
        const int rest = j % plane;
        return ravel(clip, t.first + j / plane, h.first + rest / w.count, w.first + rest % w.count);
    }
    __device__ __forceinline__ unsigned readers(int j) const {
        const int plane = h.count * w.count;
        const int rest = j % plane;
        return t.readers(j / plane) | h.readers(rest / w.count) << 4 | w.readers(rest % w.count) << 8;
    }
    // The bits those hold where voxel `e` of the tile is among them.
    __device__ __forceinline__ static unsigned reader(int e) {
        return 1u << (e / (NH * NW)) | 16u << (e / NW % NH) | 256u << (e % NW);
    }

    // The keys that voxels `e` to `last` of the tile read lie from `begin` to
    // `end`: those of the frames they stand in.
    __device__ __forceinline__ void span(int e, int last, int& begin, int& end) const {
        const int i = e / (NH * NW), to = min(last / (NH * NW), t.held - 1);
        const int plane = h.count * w.count;
        begin = i < t.held ? (t.from(t.at + i) - t.first) * plane : keys();
        end = i < t.held ? (t.from(t.at + to) - t.first + t.reach) * plane : 0;
    }
};

// Tile `n` of the fire's clips, in their order; false past the last.
template <int NT, int NH, int NW>
__device__ __forceinline__ bool tile_at(
    const int* __restrict__ grid, int lanes, int n, int base, int st, int sh, int sw,
    Tile<NT, NH, NW>& out)
{
    for (int l = 0; l < lanes; ++l) {
        Lane clip = lane_at(grid, l);
        if (clip.voxels() <= 0) continue;
        const int along_h = tiles_along<NH>(clip.h), along_w = tiles_along<NW>(clip.w);
        const int plane = along_h * along_w;
        const int held = tiles_along<NT>(clip.t) * plane;
        if (n >= held) {
            n -= held;
            continue;
        }
        clip.off -= base;
        out.clip = clip;
        out.t = axis_of<NT>(n / plane, clip.t, st);
        out.h = axis_of<NH>(n % plane / along_w, clip.h, sh);
        out.w = axis_of<NW>(n % along_w, clip.w, sw);
        return true;
    }
    return false;
}

// Over rows of any type, in f32 throughout: this thread's `cols` columns from
// `col` of a head `d` wide, for voxel `at` of its block's tile. The keys come
// `KEYS` at a time through shared memory, `d` columns of K each and of V the
// block's `held` from `held_first`; every thread of the block calls it.
constexpr int KEYS = 16;

template <class T, int COLS, int NT, int NH, int NW>
__device__ __forceinline__ void walk(const Tile<NT, NH, NW>& tile, const T* __restrict__ q,
                                     const T* __restrict__ k, const T* __restrict__ v,
                                     T* __restrict__ o, int width, int head, int d, float scale,
                                     float* k_s, float* v_s, unsigned* readers_s, int held_first,
                                     int held, int at_voxel, int col, int cols) {
    const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x);
    const int row = tile.row(at_voxel);
    const unsigned mine = tile.reader(at_voxel);
    const T* q_row = q + static_cast<long long>(max(row, 0)) * width + head;

    float acc[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;
    float most = neg_inf();
    float sum = 0.f;

    const int keys = tile.keys();
    for (int at = 0; at < keys; at += KEYS) {
        __syncthreads();
        for (int i = tid; i < KEYS * d; i += threads) {
            const int j = at + i / d;
            if (j < keys) k_s[i] = to_f32(k[static_cast<long long>(tile.key(j)) * width + head + i % d]);
        }
        for (int i = tid; i < KEYS * held; i += threads) {
            const int j = at + i / held;
            if (j < keys)
                v_s[i] = to_f32(v[static_cast<long long>(tile.key(j)) * width + head + held_first + i % held]);
        }
        for (int i = tid; i < KEYS; i += threads) readers_s[i] = at + i < keys ? tile.readers(at + i) : 0u;
        __syncthreads();
        if (row < 0) continue;
        for (int key = 0; key < KEYS; ++key) {
            if ((readers_s[key] & mine) != mine) continue;
            float dot = 0.f;
            for (int c = 0; c < d; ++c) dot = fmaf(to_f32(q_row[c]), k_s[key * d + c], dot);
            const float score = dot * scale;
            const float wide = fmaxf(most, score);
            const float rescale = expf(most - wide);
            const float weight = expf(score - wide);
            const float* v_row = v_s + key * held + (col - held_first);
            for (int c = 0; c < cols; ++c) acc[c] = fmaf(weight, v_row[c], acc[c] * rescale);
            sum = sum * rescale + weight;
            most = wide;
        }
    }
    if (row < 0) return;
    T* out = o + static_cast<long long>(row) * width + head + col;
    for (int c = 0; c < cols; ++c) out[c] = from_f32<T>(acc[c] / sum);
}

// Over rows of any type and head: a thread a voxel, `COLS` of the head's
// columns a block (`blockIdx.z` the first of them).
constexpr int COLS = 32;

template <class T, int NT, int NH, int NW>
__global__ __launch_bounds__(NT * NH * NW) void attention(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const int* __restrict__ grid, T* __restrict__ o, int lanes, int width, int d, int first,
    int base, int st, int sh, int sw, float scale) {
    Tile<NT, NH, NW> tile;
    if (!tile_at(grid, lanes, first + static_cast<int>(blockIdx.x), base, st, sh, sw, tile)) return;
    extern __shared__ float plain_smem[];
    __shared__ unsigned readers_s[KEYS];
    const int col = static_cast<int>(blockIdx.z) * COLS;
    const int cols = min(COLS, d - col);
    walk<T, COLS>(tile, q, k, v, o, width, static_cast<int>(blockIdx.y) * d, d, scale,
                  plain_smem + KEYS * COLS, plain_smem, readers_s, col, cols,
                  static_cast<int>(threadIdx.x), col, cols);
}

}  // namespace pie::attn::voxel_window
