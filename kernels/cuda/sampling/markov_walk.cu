#include <cstdint>

#include <cuda_bf16.h>
#include <type_traits>

#include "prim/device.cuh"
#include "prim/mma.cuh"

// DSpark's Markov head over a drafted block's readouts (DeepSeek-V4.1): a
// readout at depth `i` of its block takes the bias `head . embed[t]` of the
// token `t` the readout at depth `i - 1` picked (depth 0, its own token),
// and picks its biased logits' argmax. The readouts at one depth are walked
// together: `plan` finds each one's depth, then `step` (once
// a depth) holds a tile of the head's rows in registers, multiplies them by
// the depth's embeddings on mma.sync a chunk at a time, and lands each
// chunk's biased rows a readout row at a time, coalesced, folding its
// argmax into the readout's key.
namespace pie::sampling {

constexpr int kRank = 256;
constexpr int kTileV = 128;   // vocab rows a CTA
constexpr int kChunk = 32;    // readouts a pass over the tile
constexpr int kThreads = 256;

// A readout's biased-logit argmax as one orderable word: the value's
// ordered bits high, the index complemented low, so the max is the first
// index of the largest value.
__device__ __forceinline__ unsigned long long key_of(float v, unsigned idx) {
    const unsigned u = __float_as_uint(v);
    const unsigned ordered = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
    return (static_cast<unsigned long long>(ordered) << 32) | (0xFFFFFFFFu - idx);
}

__device__ __forceinline__ int pick_of(unsigned long long key) {
    return static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(key & 0xFFFFFFFFull));
}

// The readouts a depth holds (`lists`, `steps` lists of `readouts` each,
// `counts` a depth) and the keys zeroed. A readout's depth is its position
// past its block's first (`ends - steps + 1`); one whose readout before it
// is not its block's previous row is walked as a block's first (its own
// token), and one outside its block not at all. One block: depths first,
// then the lists (a list's order is free: each readout reads the key of the
// readout before it, settled a step earlier).
__device__ __forceinline__ void plan_impl(
    const int* __restrict__ positions, const int* __restrict__ ends,
    int readouts, int steps, int* __restrict__ lists,
    int* __restrict__ counts, int* __restrict__ depth,
    unsigned long long* __restrict__ keys) {
    for (int s = static_cast<int>(threadIdx.x); s < steps; s += static_cast<int>(blockDim.x)) {
        counts[s] = 0;
    }
    for (int r = static_cast<int>(threadIdx.x); r < readouts; r += static_cast<int>(blockDim.x)) {
        keys[r] = 0ull;
        const int d = positions[r] - (ends[r] - steps + 1);
        depth[r] = d >= 0 && d < steps ? d : -1;
    }
    __syncthreads();
    for (int r = static_cast<int>(threadIdx.x); r < readouts; r += static_cast<int>(blockDim.x)) {
        int d = depth[r];
        if (d < 0) continue;
        if (d > 0 && (r == 0 || depth[r - 1] != d - 1 || ends[r - 1] != ends[r])) d = 0;
        lists[d * readouts + atomicAdd(&counts[d], 1)] = r;
    }
    __syncthreads();
    // A readout walked as a block's first reads its own token: its depth,
    // as the step reads it, is 0.
    for (int r = static_cast<int>(threadIdx.x); r < readouts; r += static_cast<int>(blockDim.x)) {
        const int d = depth[r];
        if (d > 0 && (r == 0 || depth[r - 1] != d - 1 || ends[r - 1] != ends[r])) depth[r] = 0;
    }
}

__global__ void plan(const int* __restrict__ positions, const int* __restrict__ ends,
                            int readouts, int steps, int* __restrict__ lists,
                            int* __restrict__ counts, int* __restrict__ depth,
                            unsigned long long* __restrict__ keys) {
    plan_impl(positions, ends, readouts, steps, lists, counts, depth, keys);
}

template <typename T>
using Elem = ::pie::Elem<T>;

template <typename T>
__device__ __forceinline__ float load_logit(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        return *p;
    } else {
        return __bfloat162float(*p);
    }
}

template <typename T>
__device__ __forceinline__ void store_logit(T* p, float v) {
    if constexpr (std::is_same_v<T, float>) {
        *p = v;
    } else {
        *p = __float2bfloat16_rn(v);
    }
}

// Four contiguous logits, 16-byte (f32) or 8-byte (bf16) aligned.
template <typename T>
__device__ __forceinline__ void load_quad(const T* p, float (&out)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        out[0] = __bfloat162float(lo.x);
        out[1] = __bfloat162float(lo.y);
        out[2] = __bfloat162float(hi.x);
        out[3] = __bfloat162float(hi.y);
    }
}

template <typename T>
__device__ __forceinline__ void store_quad(T* p, const float (&in)[4]) {
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]);
    } else {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(in[2], in[3]);
        uint2 v;
        v.x = *reinterpret_cast<const unsigned*>(&lo);
        v.y = *reinterpret_cast<const unsigned*>(&hi);
        *reinterpret_cast<uint2*>(p) = v;
    }
}

// Depth `s`'s embeddings, its list's order: each readout's previous pick
// (its own token at depth 0), gathered once for every tile's CTA to read
// contiguously. A warp a readout, 16 bytes a lane.
__device__ __forceinline__ void gather_impl(
    const int* __restrict__ tokens, const __nv_bfloat16* __restrict__ embed,
    const int* __restrict__ lists, const int* __restrict__ counts,
    const int* __restrict__ depth,
    const unsigned long long* __restrict__ keys,
    __nv_bfloat16* __restrict__ gathered, int readouts, int s) {
    const int i = static_cast<int>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = static_cast<int>(threadIdx.x % 32);
    if (i >= counts[s]) return;
    const int r = lists[s * readouts + i];
    const int tok = depth[r] == 0 ? tokens[r] : pick_of(keys[r - 1]);
    reinterpret_cast<uint4*>(gathered + static_cast<long long>(i) * kRank)[lane] =
        __ldg(reinterpret_cast<const uint4*>(embed + static_cast<long long>(tok) * kRank) + lane);
}

__global__ void gather(const int* __restrict__ tokens, const __nv_bfloat16* __restrict__ embed,
                              const int* __restrict__ lists, const int* __restrict__ counts,
                              const int* __restrict__ depth,
                              const unsigned long long* __restrict__ keys,
                              __nv_bfloat16* __restrict__ gathered, int readouts, int s) {
    gather_impl(tokens, embed, lists, counts, depth, keys, gathered, readouts, s);
}

// A shared row of the head's tile or a chunk's embeddings, padded 16 bytes
// so `ldmatrix` reads its eight rows a phase on distinct banks. A step's
// shared memory is the tile, the chunk's embeddings and its f32 products
// (`markov.rs`'s `STEP_SMEM`).
constexpr int kLd = kRank + 8;

// Depth `s`: every readout at it, against a tile of 128 vocab rows a CTA.
// The tile's head rows stream into shared memory 16 bytes a copy and feed
// the mma by `ldmatrix`; a chunk's products land in shared memory and each
// warp then walks whole readout rows of the tile (128 contiguous logits),
// adding, landing and folding the argmax in f32 before it lands at `T`.
template <typename T>
__device__ __forceinline__ void step_impl(
    const T* __restrict__ logits,
    const __nv_bfloat16* __restrict__ gathered, const __nv_bfloat16* __restrict__ head,
    T* __restrict__ biased, const int* __restrict__ lists, const int* __restrict__ counts,
    const int* __restrict__ depth,
    unsigned long long* __restrict__ keys, int readouts, int vocab, int s,
    unsigned char* smem) {
    if (s == 0 && threadIdx.x < kTileV) {
        // Outside any block: its row as it was, once.
        const int v = static_cast<int>(blockIdx.x * kTileV + threadIdx.x);
        for (int r = 0; v < vocab && r < readouts; ++r) {
            const long long at = static_cast<long long>(r) * vocab + v;
            if (depth[r] < 0) biased[at] = logits[at];
        }
    }
    const int n = counts[s];
    if (n == 0) return;
    const int* list = lists + s * readouts;
    auto* hs = reinterpret_cast<__nv_bfloat16 (*)[kLd]>(smem);
    auto* emb = reinterpret_cast<__nv_bfloat16 (*)[kLd]>(smem + kTileV * kLd * 2);
    auto* prod = reinterpret_cast<float (*)[kTileV + 4]>(smem + (kTileV + kChunk) * kLd * 2);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane >> 2, t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x) * kTileV;

    // The tile's head rows, 16 bytes a copy (a row past the vocabulary
    // reads the last, its products never landing).
    for (int i = static_cast<int>(threadIdx.x); i < kTileV * (kRank / 8); i += kThreads) {
        const int row = i / (kRank / 8);
        const int col = (i % (kRank / 8)) * 8;
        const __nv_bfloat16* src = head + static_cast<long long>(min(tile + row, vocab - 1)) * kRank + col;
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&hs[row][col]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
    }
    asm volatile("cp.async.commit_group;\n" ::);

    for (int c0 = 0; c0 < n; c0 += kChunk) {
        const int m = min(kChunk, n - c0);
        __syncthreads();
        // The chunk's embeddings, gathered in the list's order.
        for (int i = static_cast<int>(threadIdx.x); i < kChunk * (kRank / 8); i += kThreads) {
            const int j = i / (kRank / 8);
            const int col = (i % (kRank / 8)) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < m) {
                v = *reinterpret_cast<const uint4*>(gathered + static_cast<long long>(c0 + j) * kRank + col);
            }
            *reinterpret_cast<uint4*>(&emb[j][col]) = v;
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        float acc[kChunk / 8][4];
#pragma unroll
        for (int nt = 0; nt < kChunk / 8; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;
        const unsigned a_row = static_cast<unsigned>(
            __cvta_generic_to_shared(&hs[warp * 16 + (lane % 16)][(lane / 16) * 8]));
#pragma unroll
        for (int ks = 0; ks < kRank / 16; ++ks) {
            unsigned a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(a_row + ks * 32));
#pragma unroll
            for (int nt = 0; nt < kChunk / 8; ++nt) {
                const __nv_bfloat16* e = &emb[nt * 8 + g][ks * 16];
                const unsigned b0 = *reinterpret_cast<const unsigned*>(e + 2 * t);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(e + 8 + 2 * t);
                mma_m16n8k16(acc[nt], a, {b0, b1});
            }
        }
        // acc[nt]: vocab rows (g, g + 8) of the warp's 16 by readouts
        // nt * 8 + 2t (+1), into the chunk's product tile.
#pragma unroll
        for (int nt = 0; nt < kChunk / 8; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int j = nt * 8 + 2 * t + c;
                prod[j][warp * 16 + g] = acc[nt][c];
                prod[j][warp * 16 + g + 8] = acc[nt][2 + c];
            }
        }
        __syncthreads();
        // A warp a readout row at a time, four contiguous vocab columns a
        // lane (one 8- or 16-byte access each way): every row's logits read
        // first, so the warp holds them all in flight.
        constexpr int kPer = kChunk / (kThreads / 32);
        const int col = 4 * lane;
        const int v = tile + col;
        // A whole quad of the vocabulary, aligned: else column by column.
        const bool quad = v + 3 < vocab && (vocab & 3) == 0;
        float y[kPer][4];
        int rows[kPer];
#pragma unroll
        for (int jj = 0; jj < kPer; ++jj) {
            const int j = warp + jj * (kThreads / 32);
            rows[jj] = j < m ? list[c0 + j] : -1;
            const T* src = logits + static_cast<long long>(max(rows[jj], 0)) * vocab + v;
            if (rows[jj] >= 0 && quad) {
                load_quad(src, y[jj]);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    y[jj][e] = rows[jj] >= 0 && v + e < vocab ? load_logit(src + e) : 0.f;
                }
            }
        }
#pragma unroll
        for (int jj = 0; jj < kPer; ++jj) {
            if (rows[jj] < 0) continue;
            const int j = warp + jj * (kThreads / 32);
            T* dst = biased + static_cast<long long>(rows[jj]) * vocab + v;
            const float4 p4 = *reinterpret_cast<const float4*>(&prod[j][col]);
            const float b[4] = {y[jj][0] + p4.x, y[jj][1] + p4.y, y[jj][2] + p4.z, y[jj][3] + p4.w};
            unsigned long long mine = 0ull;
            if (quad) {
                store_quad(dst, b);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned long long k = key_of(b[e], static_cast<unsigned>(v + e));
                    mine = k > mine ? k : mine;
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (v + e < vocab) {
                        store_logit(dst + e, b[e]);
                        const unsigned long long k = key_of(b[e], static_cast<unsigned>(v + e));
                        mine = k > mine ? k : mine;
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned long long other = __shfl_xor_sync(0xffffffffu, mine, o);
                mine = other > mine ? other : mine;
            }
            if (lane == 0) atomicMax(&keys[rows[jj]], mine);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(kThreads, 2) step(
    const T* __restrict__ logits,
    const __nv_bfloat16* __restrict__ gathered, const __nv_bfloat16* __restrict__ head,
    T* __restrict__ biased, const int* __restrict__ lists, const int* __restrict__ counts,
    const int* __restrict__ depth,
    unsigned long long* __restrict__ keys, int readouts, int vocab, int s) {
    extern __shared__ __align__(128) unsigned char smem[];
    step_impl<T>(logits, gathered, head, biased, lists, counts, depth, keys, readouts, vocab, s, smem);
}

// `step` over an f32 embedding table and head, which no mma reads: a block a
// (run of 256 vocab rows, readout), every readout its own; those at another
// depth leave at once.
template <typename T, typename W>
__device__ __forceinline__ void step_plain_impl(
    const T* __restrict__ logits, const int* __restrict__ tokens,
    const W* __restrict__ embed, const W* __restrict__ head, T* __restrict__ biased,
    const int* __restrict__ depth, unsigned long long* __restrict__ keys,
    int readouts, int vocab, int s) {
    __shared__ float e[kRank];
    __shared__ unsigned long long best[kThreads];
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int v = static_cast<int>(blockIdx.x) * kThreads + tid;
    const long long at = static_cast<long long>(r) * vocab + v;
    // Outside any block: its row as it was, once.
    if (depth[r] < 0 && s == 0 && v < vocab) biased[at] = logits[at];
    if (depth[r] != s) return;

    const int token = s == 0 ? tokens[r] : pick_of(keys[r - 1]);
    e[tid] = Elem<W>::to_f32(embed[static_cast<long long>(token) * kRank + tid]);
    __syncthreads();
    unsigned long long mine = 0ull;
    if (v < vocab) {
        const W* row = head + static_cast<long long>(v) * kRank;
        float y = 0.f;
        for (int c = 0; c < kRank; ++c) y += e[c] * Elem<W>::to_f32(row[c]);
        y += load_logit(logits + at);
        store_logit(biased + at, y);
        mine = key_of(y, static_cast<unsigned>(v));
    }
    best[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        for (int t = 1; t < kThreads; ++t) mine = best[t] > mine ? best[t] : mine;
        atomicMax(&keys[r], mine);
    }
}

// Each readout's pick, out of its key.
__device__ __forceinline__ void picks_impl(
    const unsigned long long* __restrict__ keys, int* __restrict__ out_picks, int readouts) {
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r < readouts) out_picks[r] = pick_of(keys[r]);
}

__global__ void picks(const unsigned long long* __restrict__ keys, int* __restrict__ picks,
                             int readouts) {
    picks_impl(keys, picks, readouts);
}

struct MarkovScratch {
    __nv_bfloat16* gathered;
    unsigned long long* keys;
    int* lists;
    int* depth;
    int* counts;
};

__device__ __forceinline__ size_t markov_align16(size_t n) {
    return (n + 15u) & ~static_cast<size_t>(15u);
}

__device__ __forceinline__ MarkovScratch markov_scratch(void* scratch, int readouts, int steps) {
    auto* base = static_cast<uint8_t*>(scratch);
    const size_t r = static_cast<size_t>(readouts);
    const size_t st = static_cast<size_t>(steps);
    const size_t off_gathered = 0u;
    const size_t off_keys = markov_align16(off_gathered + r * kRank * sizeof(__nv_bfloat16));
    const size_t off_lists = markov_align16(off_keys + r * sizeof(unsigned long long));
    const size_t off_depth = markov_align16(off_lists + r * st * sizeof(int));
    const size_t off_counts = markov_align16(off_depth + r * sizeof(int));
    return MarkovScratch{
        reinterpret_cast<__nv_bfloat16*>(base + off_gathered),
        reinterpret_cast<unsigned long long*>(base + off_keys),
        reinterpret_cast<int*>(base + off_lists),
        reinterpret_cast<int*>(base + off_depth),
        reinterpret_cast<int*>(base + off_counts),
    };
}

}  // namespace pie::sampling

extern "C" __global__ void pie_markov_plan(
    const int* __restrict__ positions,
    const int* __restrict__ ends,
    int readouts,
    int steps,
    void* __restrict__ scratch) {
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::plan_impl(positions, ends, readouts, steps, sc.lists, sc.counts, sc.depth, sc.keys);
}

extern "C" __global__ void pie_markov_gather(
    const int* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed,
    void* __restrict__ scratch,
    int readouts,
    int steps,
    int s) {
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::gather_impl(tokens, embed, sc.lists, sc.counts, sc.depth, sc.keys, sc.gathered, readouts, s);
}

extern "C" __global__ __launch_bounds__(::pie::sampling::kThreads, 2) void pie_markov_step_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const __nv_bfloat16* __restrict__ head,
    __nv_bfloat16* __restrict__ biased,
    void* __restrict__ scratch,
    int readouts,
    int vocab,
    int steps,
    int s) {
    extern __shared__ __align__(128) unsigned char smem[];
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::step_impl<__nv_bfloat16>(
        logits, sc.gathered, head, biased, sc.lists, sc.counts, sc.depth, sc.keys, readouts, vocab, s, smem);
}

extern "C" __global__ __launch_bounds__(::pie::sampling::kThreads, 2) void pie_markov_step_f32(
    const float* __restrict__ logits,
    const __nv_bfloat16* __restrict__ head,
    float* __restrict__ biased,
    void* __restrict__ scratch,
    int readouts,
    int vocab,
    int steps,
    int s) {
    extern __shared__ __align__(128) unsigned char smem[];
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::step_impl<float>(
        logits, sc.gathered, head, biased, sc.lists, sc.counts, sc.depth, sc.keys, readouts, vocab, s, smem);
}

extern "C" __global__ __launch_bounds__(::pie::sampling::kThreads) void pie_markov_step_plain(
    const float* __restrict__ logits,
    const int* __restrict__ tokens,
    const float* __restrict__ embed,
    const float* __restrict__ head,
    float* __restrict__ biased,
    void* __restrict__ scratch,
    int readouts,
    int vocab,
    int steps,
    int s) {
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::step_plain_impl(
        logits, tokens, embed, head, biased, sc.depth, sc.keys, readouts, vocab, s);
}

extern "C" __global__ void pie_markov_picks(
    void* __restrict__ scratch,
    int* __restrict__ out_picks,
    int readouts,
    int steps) {
    const auto sc = ::pie::sampling::markov_scratch(scratch, readouts, steps);
    ::pie::sampling::picks_impl(sc.keys, out_picks, readouts);
}
