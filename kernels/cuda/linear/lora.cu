#include "prim/device.cuh"
#include "window.cuh"

namespace pie::linear {

// Per-request adapter shrink: t[row, r] = dot(x[row], A[adapter][r])
// `bank_a_ptrs` is a device table of `u64` pointers (one per active adapter id)
// into dynamic `SlotRole::Adapter` slab slots (or the zero plane).
template <class T>
__device__ __forceinline__ void lora_project_rows(
    Live live, const i32* __restrict__ routes, const T* __restrict__ x,
    const u64* __restrict__ bank_a_ptrs, T* __restrict__ t, const i32* __restrict__ segments,
    int segs, int in_width, int rank) {
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs) return;
        if ((int)blockIdx.y >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + (int)blockIdx.y;
    }

    if (live.past(row)) return;
    const int adapter = routes[row];
    if (adapter < 0) return;

    const T* a = reinterpret_cast<const T*>(bank_a_ptrs[adapter]);
    const T* xv = x + (long long)row * in_width;
    T* out = t + (long long)row * rank;

    // Warp-parallel coalesced dot product over `in_width`: all 8 warps (256 threads)
    // cooperate across rank columns so small ranks (r=8/16/32) keep 100% of threads
    // busy with coalesced 32-lane memory loads instead of serial uncoalesced loops.
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int base_r = blockIdx.x * blockDim.x;
    const int end_r = (base_r + blockDim.x < rank) ? (base_r + blockDim.x) : rank;

    for (int r = base_r + warp_id; r < end_r; r += num_warps) {
        const T* arow = a + (long long)r * in_width;
        float acc = 0.f;
        for (int k = lane; k < in_width; k += 32) {
            acc += Elem<T>::to_f32(arow[k]) * Elem<T>::to_f32(xv[k]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            out[r] = Elem<T>::from_f32(acc);
        }
    }
}

template <class T>
__global__ void lora_project(
        const i32* __restrict__ routes, const T* __restrict__ x,
        const u64* __restrict__ bank_a_ptrs, T* __restrict__ t, const i32* __restrict__ segments,
        int segs, int in_width, int rank, FireWindow win) {
    windowed<&lora_project_rows<T>>(
        win, by_rows(routes, 1), by_rows(x, in_width), bank_a_ptrs, by_rows(t, rank), segments,
        segs, in_width, rank);
}

// Per-request adapter expand + scaled residual add:
//   y_out[row, n] = y_in[row, n] + scaling * dot(t[row], B[adapter][n])
// Safe for both in-place (`y_out == y_in`) and out-of-place (`y_out != y_in`).
template <class T>
__device__ __forceinline__ void lora_combine_rows(
    Live live, const i32* __restrict__ routes, const T* __restrict__ t,
    const u64* __restrict__ bank_b_ptrs, const T* __restrict__ y_in, T* __restrict__ y_out,
    const i32* __restrict__ segments, int segs, int rank, int out_width, float scaling) {
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs) return;
        if ((int)blockIdx.y >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + (int)blockIdx.y;
    }

    if (live.past(row)) return;
    const int adapter = routes[row];
    const T* yin = y_in + (long long)row * out_width;
    T* out = y_out + (long long)row * out_width;
    if (adapter < 0) {
        if (out != yin) {
            for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width;
                 n += gridDim.x * blockDim.x) {
                out[n] = yin[n];
            }
        }
        return;
    }

    const T* b = reinterpret_cast<const T*>(bank_b_ptrs[adapter]);
    const T* tv = t + (long long)row * rank;

    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width;
         n += gridDim.x * blockDim.x) {
        const T* brow = b + (long long)n * rank;
        float acc = 0.f;
        for (int r = 0; r < rank; ++r) {
            acc += Elem<T>::to_f32(brow[r]) * Elem<T>::to_f32(tv[r]);
        }
        out[n] = Elem<T>::from_f32(Elem<T>::to_f32(yin[n]) + scaling * acc);
    }
}

template <class T>
__global__ void lora_combine(
        const i32* __restrict__ routes, const T* __restrict__ t,
        const u64* __restrict__ bank_b_ptrs, const T* __restrict__ y_in, T* __restrict__ y_out,
        const i32* __restrict__ segments, int segs, int rank, int out_width, float scaling,
        FireWindow win) {
    windowed<&lora_combine_rows<T>>(
        win, by_rows(routes, 1), by_rows(t, rank), bank_b_ptrs, by_rows(y_in, out_width),
        by_rows(y_out, out_width), segments, segs, rank, out_width, scaling);
}

// The plane a routed row reads: `page` counts the experts of one adapter after
// another's, `experts` of them each (1 of a bank with no experts), and a table's
// pointer is to an adapter's first.
template <class T>
__device__ __forceinline__ const T* bank_page(
    const u64* __restrict__ bank_ptrs, int page, int experts, long long plane) {
    return reinterpret_cast<const T*>(bank_ptrs[page / experts]) + (page % experts) * plane;
}

// Uncovered `Linear::IndexedMatmul` over a `Def::Bank(Adapter)`: a block a run
// of a routed row's columns, `spans` of them a row. `fan` rows are routed a
// token, `picks` of them of each row of `x`.
template <class T>
__device__ __forceinline__ void bank_select_rows(
    Live live, const i32* __restrict__ routes, const T* __restrict__ x,
    const u64* __restrict__ bank_ptrs, T* __restrict__ y_out, int in_width, int out_width,
    int experts, int fan, int picks) {
    const int spans = (out_width + blockDim.x - 1) / blockDim.x;
    const long long row = blockIdx.x / spans;
    if (live.past<long long>(row, fan)) return;
    const int first = (blockIdx.x % spans) * blockDim.x;
    const int page = routes[row];
    T* out = y_out + row * out_width;
    if (page < 0) {
        const int n = first + threadIdx.x;
        if (n < out_width) out[n] = Elem<T>::from_f32(0.f);
        return;
    }
    const T* w = bank_page<T>(bank_ptrs, page, experts, 1LL * out_width * in_width);
    const T* xv = x + (row / picks) * in_width;
    // Fewer columns than threads (a waist of the rank): a warp a column.
    if (out_width < static_cast<int>(blockDim.x)) {
        const int lane = threadIdx.x & 31;
        for (int n = threadIdx.x >> 5; n < out_width; n += blockDim.x >> 5) {
            const T* wrow = w + 1LL * n * in_width;
            float acc = 0.f;
            for (int k = lane; k < in_width; k += 32) {
                acc += Elem<T>::to_f32(wrow[k]) * Elem<T>::to_f32(xv[k]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0) out[n] = Elem<T>::from_f32(acc);
        }
        return;
    }
    const int n = first + threadIdx.x;
    if (n >= out_width) return;
    const T* wrow = w + 1LL * n * in_width;
    float acc = 0.f;
    for (int k = 0; k < in_width; ++k) acc += Elem<T>::to_f32(wrow[k]) * Elem<T>::to_f32(xv[k]);
    out[n] = Elem<T>::from_f32(acc);
}

template <class T>
__global__ void bank_select(
        const i32* __restrict__ routes, const T* __restrict__ x, const u64* __restrict__ bank_ptrs,
        T* __restrict__ y_out, int in_width, int out_width, int experts, int fan, int picks,
        FireWindow win) {
    windowed<&bank_select_rows<T>>(
        win, by_rows(routes, fan), by_rows(x, in_width * (fan / picks)), bank_ptrs,
        by_rows(y_out, out_width * fan), in_width, out_width, experts, fan, picks);
}

// Uncovered `Gather::Rows` over a `Def::Bank(Adapter)` of one row a page (an IA3
// or a DoRA scale).
template <class T>
__device__ __forceinline__ void bank_gather_rows(
    Live live, const i32* __restrict__ routes, const u64* __restrict__ bank_ptrs,
    T* __restrict__ y_out, int width, int experts, int fan) {
    const int spans = (width + blockDim.x - 1) / blockDim.x;
    const long long row = blockIdx.x / spans;
    if (live.past<long long>(row, fan)) return;
    const int n = (blockIdx.x % spans) * blockDim.x + threadIdx.x;
    if (n >= width) return;
    const int page = routes[row];
    y_out[row * width + n] =
        page < 0 ? Elem<T>::from_f32(0.f) : bank_page<T>(bank_ptrs, page, experts, width)[n];
}

template <class T>
__global__ void bank_gather(
        const i32* __restrict__ routes, const u64* __restrict__ bank_ptrs, T* __restrict__ y_out,
        int width, int experts, int fan, FireWindow win) {
    windowed<&bank_gather_rows<T>>(
        win, by_rows(routes, fan), bank_ptrs, by_rows(y_out, width * fan), width, experts, fan);
}

}
