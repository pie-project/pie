#include "prim/device.cuh"

namespace pie::linear {

// Per-request adapter shrink: t[row, r] = dot(x[row], A[adapter][r])
// `bank_a_ptrs` is a device table of `u64` pointers (one per active adapter id)
// into dynamic `SlotRole::Adapter` slab slots (or the zero plane).
template <class T>
__global__ void lora_project(
    const i32* __restrict__ routes,
    const T* __restrict__ x,
    const u64* __restrict__ bank_a_ptrs,
    T* __restrict__ t,
    const i32* __restrict__ segments,
    int segs,
    int in_width, int rank,
    const u32* __restrict__ win)
{
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs) return;
        if ((int)blockIdx.y >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + (int)blockIdx.y;
    }

    if (win != nullptr) {
        if (row >= (int)win[0]) return;
        row += (int)win[1];
    }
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

// Per-request adapter expand + scaled residual add:
//   y_out[row, n] = y_in[row, n] + scaling * dot(t[row], B[adapter][n])
// Safe for both in-place (`y_out == y_in`) and out-of-place (`y_out != y_in`).
template <class T>
__global__ void lora_combine(
    const i32* __restrict__ routes,
    const T* __restrict__ t,
    const u64* __restrict__ bank_b_ptrs,
    const T* __restrict__ y_in,
    T* __restrict__ y_out,
    const i32* __restrict__ segments,
    int segs,
    int rank, int out_width,
    float scaling,
    const u32* __restrict__ win)
{
    int row = blockIdx.y;
    if (segments != nullptr) {
        const int seg = blockIdx.z;
        if (seg >= segs) return;
        if ((int)blockIdx.y >= segments[2 * seg + 1]) return;
        row = segments[2 * seg] + (int)blockIdx.y;
    }

    if (win != nullptr) {
        if (row >= (int)win[0]) return;
        row += (int)win[1];
    }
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

// Uncovered fallback for `Linear::IndexedMatmul` over a 2D `Def::Bank(Adapter)`.
template <class T>
__global__ void bank_select(
    const i32* __restrict__ routes,
    const T* __restrict__ x,
    const u64* __restrict__ bank_ptrs,
    T* __restrict__ y_out,
    int in_width, int out_width,
    const u32* __restrict__ win)
{
    int row = blockIdx.y;
    if (win != nullptr) {
        if (row >= (int)win[0]) return;
        row += (int)win[1];
    }
    const int adapter = routes[row];
    T* out = y_out + (long long)row * out_width;
    if (adapter < 0) {
        for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width;
             n += gridDim.x * blockDim.x) {
            out[n] = Elem<T>::from_f32(0.f);
        }
        return;
    }
    const T* w = reinterpret_cast<const T*>(bank_ptrs[adapter]);
    const T* xv = x + (long long)row * in_width;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < out_width;
         n += gridDim.x * blockDim.x) {
        const T* wrow = w + (long long)n * in_width;
        float acc = 0.f;
        for (int k = 0; k < in_width; ++k) {
            acc += Elem<T>::to_f32(wrow[k]) * Elem<T>::to_f32(xv[k]);
        }
        out[n] = Elem<T>::from_f32(acc);
    }
}

// Uncovered fallback for `Gather::Rows` over a 1D `Def::Bank(Adapter)`
// (IA3 / DoRA per-channel magnitude vector).
template <class T>
__global__ void bank_gather(
    const i32* __restrict__ routes,
    const u64* __restrict__ bank_ptrs,
    T* __restrict__ y_out,
    int width,
    const u32* __restrict__ win)
{
    int row = blockIdx.y;
    if (win != nullptr) {
        if (row >= (int)win[0]) return;
        row += (int)win[1];
    }
    const int adapter = routes[row];
    T* out = y_out + (long long)row * width;
    if (adapter < 0) {
        for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < width;
             n += gridDim.x * blockDim.x) {
            out[n] = Elem<T>::from_f32(0.f);
        }
        return;
    }
    const T* src = reinterpret_cast<const T*>(bank_ptrs[adapter]);
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < width;
         n += gridDim.x * blockDim.x) {
        out[n] = src[n];
    }
}

}
