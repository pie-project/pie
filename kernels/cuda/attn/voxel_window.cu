#include "prim/device.cuh"
#include "prim/voxels.cuh"
#include "prim/mma.cuh"

// `attn.voxel_window`: each voxel attends the box of voxels around it. A block
// takes a tile of `NT` x `NH` x `NW` neighbouring voxels of one head, counted
// from their clip's first, and walks the union of their boxes once; a key's mask
// says which of the tile's voxels read it. What a voxel meets, and in what
// order, is its tile's alone, so a launch over any run of tiles lands the bits
// a launch over all of them does.

namespace pie::attn::voxel_window {

using namespace ::pie::voxels;

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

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
    // (A bit or'd in a cell is wrong on sm_86: ptxas 13.0 from -O1 on sets
    // bits its own PTX does not.)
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

// Over bf16 rows on the tensor cores, `D` a multiple of 16: a warp takes 16 of
// the tile's voxels, and passes over the keys of frames none of them reads. Q Kᵀ and P V are bf16 `mma.sync` tiles with f32 accumulators,
// the softmax online in f32, base 2; P rounds to bf16 for P V. The keys come
// 32 at a time through shared memory by `cp.async`, three tiles ahead.
template <int D, int NT, int NH, int NW>
__global__ __launch_bounds__(NT * NH * NW * 2) void attention_mma(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    const int* __restrict__ grid,
    bf16* __restrict__ o,
    int lanes,
    int width,
    int first,
    int base,
    int st,
    int sh,
    int sw,
    float scale_log2)
{
    static_assert(D % 16 == 0 && NT * NH * NW % 16 == 0, "whole k steps, 16 voxels a warp");
    constexpr int THREADS = NT * NH * NW * 2;
    constexpr int KEYS = 32;
    constexpr int STAGES = 4;
    constexpr int KSTEPS = D / 16;
    constexpr int DTILES = D / 8;
    constexpr int CHUNKS = D / 8;
    constexpr int LD = D + 8;
    constexpr int STEP = KEYS * LD;

    Tile<NT, NH, NW> tile;
    if (!tile_at(grid, lanes, first + static_cast<int>(blockIdx.x), base, st, sh, sw, tile)) return;

    extern __shared__ __align__(16) bf16 smem[];
    bf16* k_s = smem;
    bf16* v_s = smem + STAGES * STEP;
    unsigned short* readers_s = reinterpret_cast<unsigned short*>(smem + 2 * STAGES * STEP);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = static_cast<int>(blockIdx.y) * D;
    const float neg_inf = __int_as_float(0xff800000u);

    // This thread's two voxels: g and g + 8 of its warp's 16.
    int row[2];
    unsigned mine[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        row[e] = tile.row(warp * 16 + g + 8 * e);
        mine[e] = tile.reader(warp * 16 + g + 8 * e);
    }

    // Q's A fragments, zero for a voxel past the clip.
    unsigned qa[KSTEPS][4];
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1;
            const int c = head + ks * 16 + 2 * t + 8 * (r >> 1);
            qa[ks][r] = row[e] < 0 ? 0u
                                   : *reinterpret_cast<const unsigned*>(
                                         q + static_cast<long long>(row[e]) * width + c);
        }
    }

    float acc[DTILES][4];
#pragma unroll
    for (int dt = 0; dt < DTILES; ++dt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[dt][e] = 0.f;
    }
    float running_max[2] = {neg_inf, neg_inf};
    float running_sum[2] = {0.f, 0.f};

    const int keys = tile.keys();
    int reads, until;
    tile.span(warp * 16, warp * 16 + 15, reads, until);

    // Keys at .. at + KEYS - 1 of the union into stage `s`; one past the last
    // has no reader, and its columns are never weighed.
    auto load = [&](int at, int s) {
        bf16* ks_ = k_s + s * STEP;
        bf16* vs_ = v_s + s * STEP;
        for (int i = tid; i < KEYS * CHUNKS; i += THREADS) {
            const int key = i / CHUNKS;
            const int c = (i - key * CHUNKS) * 8;
            const int j = at + key;
            const long long from = static_cast<long long>(tile.key(j < keys ? j : 0)) * width + head + c;
            const int bytes = j < keys ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(ks_ + key * LD + c)),
                         "l"(k + from), "r"(bytes));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(vs_ + key * LD + c)),
                         "l"(v + from), "r"(bytes));
        }
        for (int i = tid; i < KEYS; i += THREADS) {
            const int j = at + i;
            readers_s[s * KEYS + i] = static_cast<unsigned short>(j < keys ? tile.readers(j) : 0u);
        }
    };

    const int steps = (keys + KEYS - 1) / KEYS;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < steps) load(i * KEYS, i);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int it = 0; it < steps; ++it) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
        // Every warp is past step it - 1: its stage takes step it + STAGES - 1.
        __syncthreads();
        if (it + STAGES - 1 < steps) load((it + STAGES - 1) * KEYS, (it + STAGES - 1) % STAGES);
        asm volatile("cp.async.commit_group;\n" ::);
        const int at = it * KEYS;
        if (at >= until || at + KEYS <= reads) continue;
        const int stage = it % STAGES;
        const bf16* ks_ = k_s + stage * STEP;
        const bf16* vs_ = v_s + stage * STEP;
        const unsigned short* readers_ = readers_s + stage * KEYS;

        // S = Q Kᵀ over the step's keys, 8 at a time, in base 2; a key a
        // voxel does not read weighs nothing.
        float s[KEYS / 8][4];
        float most[2] = {neg_inf, neg_inf};
#pragma unroll
        for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] = 0.f;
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
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const unsigned bits = mine[e >> 1];
                const bool in = (readers_[nt * 8 + 2 * t + (e & 1)] & bits) == bits;
                s[nt][e] = in ? s[nt][e] * scale_log2 : neg_inf;
                most[e >> 1] = fmaxf(most[e >> 1], s[nt][e]);
            }
        }
        float shift[2];
        float rescale[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            most[e] = fmaxf(most[e], __shfl_xor_sync(0xffffffffu, most[e], 1));
            most[e] = fmaxf(most[e], __shfl_xor_sync(0xffffffffu, most[e], 2));
            const float widened = fmaxf(running_max[e], most[e]);
            shift[e] = widened == neg_inf ? 0.f : widened;
            rescale[e] = ex2(running_max[e] - shift[e]);
            running_max[e] = widened;
        }
        float sum[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < KEYS / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[nt][e] = ex2(s[nt][e] - shift[e >> 1]);
                sum[e >> 1] += s[nt][e];
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) running_sum[e] = running_sum[e] * rescale[e] + sum[e];
#pragma unroll
        for (int dt = 0; dt < DTILES; ++dt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[dt][e] *= rescale[e >> 1];
        }
        // O += P V, 16 keys a step.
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

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        running_sum[e] += __shfl_xor_sync(0xffffffffu, running_sum[e], 1);
        running_sum[e] += __shfl_xor_sync(0xffffffffu, running_sum[e], 2);
        if (row[e] < 0) continue;
        const float inv = running_sum[e] > 0.f ? 1.f / running_sum[e] : 0.f;
        unsigned* out = reinterpret_cast<unsigned*>(o + static_cast<long long>(row[e]) * width + head);
#pragma unroll
        for (int dt = 0; dt < DTILES; ++dt)
            out[dt * 4 + t] = pack_bf16x2(acc[dt][2 * e] * inv, acc[dt][2 * e + 1] * inv);
    }
}

__device__ __forceinline__ float widened(bf16 x) { return bf16_to_f32(x); }
__device__ __forceinline__ float widened(float x) { return x; }
__device__ __forceinline__ void land(bf16& to, float x) { to = f32_to_bf16(x); }
__device__ __forceinline__ void land(float& to, float x) { to = x; }

// Over rows of any type and head, in f32 throughout: right, and some hundred
// times slower than the tensor cores. A thread a voxel, `COLS` of the head's
// columns a block (`blockIdx.z` the first of them), 16 keys at a time through
// shared memory, `d` columns of K and the block's of V each.
constexpr int COLS = 32;

template <class T, int NT, int NH, int NW>
__global__ __launch_bounds__(NT * NH * NW) void attention(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const int* __restrict__ grid,
    T* __restrict__ o,
    int lanes,
    int width,
    int d,
    int first,
    int base,
    int st,
    int sh,
    int sw,
    float scale)
{
    constexpr int KEYS = 16;
    constexpr int VOXELS = NT * NH * NW;
    Tile<NT, NH, NW> tile;
    if (!tile_at(grid, lanes, first + static_cast<int>(blockIdx.x), base, st, sh, sw, tile)) return;

    extern __shared__ float plain_smem[];
    float* v_s = plain_smem;
    float* k_s = plain_smem + KEYS * COLS;
    __shared__ unsigned readers_s[KEYS];

    const int tid = static_cast<int>(threadIdx.x);
    const int head = static_cast<int>(blockIdx.y) * d;
    const int col = static_cast<int>(blockIdx.z) * COLS;
    const int cols = min(COLS, d - col);
    const int row = tile.row(tid);
    const unsigned mine = tile.reader(tid);
    const T* q_row = q + static_cast<long long>(max(row, 0)) * width + head;
    const float neg_inf = __int_as_float(0xff800000u);

    float acc[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;
    float most = neg_inf;
    float sum = 0.f;

    const int keys = tile.keys();
    for (int at = 0; at < keys; at += KEYS) {
        __syncthreads();
        for (int i = tid; i < KEYS * d; i += VOXELS) {
            const int j = at + i / d;
            if (j < keys) k_s[i] = widened(k[static_cast<long long>(tile.key(j)) * width + head + i % d]);
        }
        for (int i = tid; i < KEYS * cols; i += VOXELS) {
            const int j = at + i / cols, c = i % cols;
            if (j < keys) v_s[i / cols * COLS + c] = widened(v[static_cast<long long>(tile.key(j)) * width + head + col + c]);
        }
        for (int i = tid; i < KEYS; i += VOXELS) readers_s[i] = at + i < keys ? tile.readers(at + i) : 0u;
        __syncthreads();
        if (row < 0) continue;
        for (int key = 0; key < KEYS; ++key) {
            if ((readers_s[key] & mine) != mine) continue;
            float dot = 0.f;
            for (int c = 0; c < d; ++c) dot = fmaf(widened(q_row[c]), k_s[key * d + c], dot);
            const float score = dot * scale;
            const float wide = fmaxf(most, score);
            const float rescale = expf(most - wide);
            const float weight = expf(score - wide);
#pragma unroll
            for (int c = 0; c < COLS; ++c) acc[c] = fmaf(weight, v_s[key * COLS + c], acc[c] * rescale);
            sum = sum * rescale + weight;
            most = wide;
        }
    }
    if (row < 0) return;
    T* out = o + static_cast<long long>(row) * width + head + col;
    for (int c = 0; c < cols; ++c) land(out[c], acc[c] / sum);
}

}
