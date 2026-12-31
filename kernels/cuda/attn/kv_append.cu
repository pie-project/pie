#include "prim/device.cuh"
#include "window.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace pie::attn {

// A row's key and value landed at its explicit page and offset, as bf16 or,
// into an e4m3 pool, rounded to e4m3 (saturating, under a unit scale).
template <bool HND_LAYOUT, class KV>
__device__ __forceinline__ void kv_append_explicit_rows(
    Live live, const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
    KV* __restrict__ k_pages, KV* __restrict__ v_pages, const u32* __restrict__ w_page,
    const u32* __restrict__ w_off, const u8* __restrict__ row_valid, int B, int page_size, int h_kv,
    int d, long long k_stride_page, long long v_stride_page) {
    const int b = blockIdx.x;
    if (b >= B) return;

    if (live.past(b)) return;

    if (row_valid != nullptr && row_valid[b] == 0) return;
    const int actual_page = static_cast<int>(w_page[b]);
    const int offset_in_page = static_cast<int>(w_off[b]);
    if (offset_in_page < 0 || offset_in_page >= page_size) return;

    const long long row = static_cast<long long>(h_kv) * d;
    const long long src = static_cast<long long>(b) * row;
    // The row within its page; each plane steps to the page by its own stride.
    const long long k_page = static_cast<long long>(actual_page) * k_stride_page;
    const long long v_page = static_cast<long long>(actual_page) * v_stride_page;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        long long dst;
        if constexpr (HND_LAYOUT) {
            const int h = i / d;
            const int j = i - h * d;
            dst = (static_cast<long long>(h) * page_size + offset_in_page) * d + j;
        } else {
            dst = static_cast<long long>(offset_in_page) * row + i;
        }
        if constexpr (is_same<KV, bf16>::value) {
            k_pages[k_page + dst] = k_curr[src + i];
            v_pages[v_page + dst] = v_curr[src + i];
        } else {
            k_pages[k_page + dst] = KV(bf16_to_f32(k_curr[src + i]));
            v_pages[v_page + dst] = KV(bf16_to_f32(v_curr[src + i]));
        }
    }
}

template <bool HND_LAYOUT, class KV = bf16>
__global__ void kv_append_explicit(
        const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr, KV* __restrict__ k_pages,
        KV* __restrict__ v_pages, const u32* __restrict__ w_page, const u32* __restrict__ w_off,
        const u8* __restrict__ row_valid, int B, int page_size, int h_kv, int d,
        long long k_stride_page, long long v_stride_page, FireWindow win) {
    windowed<&kv_append_explicit_rows<HND_LAYOUT, KV>>(
        win, by_rows(k_curr, 1ull * h_kv * d), by_rows(v_curr, 1ull * h_kv * d), k_pages, v_pages,
        by_rows(w_page, 1), by_rows(w_off, 1), by_rows(row_valid, 1), B, page_size, h_kv, d,
        k_stride_page, v_stride_page);
}

__device__ __forceinline__ void kv_append_fp8_per_tensor_rows(
    Live live, const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
    __nv_fp8_storage_t* __restrict__ k_pages, __nv_fp8_storage_t* __restrict__ v_pages,
    const u32* __restrict__ w_page, const u32* __restrict__ w_off, const u8* __restrict__ row_valid,
    int page_size, int h_kv, int d, __nv_fp8_interpretation_t fp8_kind) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    if (row_valid != nullptr && row_valid[t] == 0) return;

    const int actual_page = static_cast<int>(w_page[t]);
    const int offset_in_page = static_cast<int>(w_off[t]);
    if (offset_in_page < 0 || offset_in_page >= page_size) return;

    const long long row = h_kv * d;
    const long long src = static_cast<long long>(t) * row;
    const long long dst =
        ((static_cast<long long>(actual_page) * page_size) + offset_in_page) * row;

    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        const float kf = bf16_to_f32(k_curr[src + i]);
        const float vf = bf16_to_f32(v_curr[src + i]);
        k_pages[dst + i] = __nv_cvt_float_to_fp8(kf, __NV_SATFINITE, fp8_kind);
        v_pages[dst + i] = __nv_cvt_float_to_fp8(vf, __NV_SATFINITE, fp8_kind);
    }
}

__global__ void kv_append_fp8_per_tensor(
        const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
        __nv_fp8_storage_t* __restrict__ k_pages, __nv_fp8_storage_t* __restrict__ v_pages,
        const u32* __restrict__ w_page, const u32* __restrict__ w_off,
        const u8* __restrict__ row_valid, int page_size, int h_kv, int d,
        __nv_fp8_interpretation_t fp8_kind, FireWindow win) {
    windowed<&kv_append_fp8_per_tensor_rows>(
        win, by_rows(k_curr, 1ull * h_kv * d), by_rows(v_curr, 1ull * h_kv * d), k_pages, v_pages,
        by_rows(w_page, 1), by_rows(w_off, 1), by_rows(row_valid, 1), page_size, h_kv, d, fp8_kind);
}

template <bool UseFp8>
__device__ __forceinline__ void kv_append_per_token_head_rows(
    Live live, const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
    void* __restrict__ k_pages_raw, void* __restrict__ v_pages_raw, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const u32* __restrict__ w_page, const u32* __restrict__ w_off,
    const u8* __restrict__ row_valid, int page_size, int h_kv, int d) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    if (row_valid != nullptr && row_valid[t] == 0) return;

    const int actual_page = static_cast<int>(w_page[t]);
    const int offset_in_page = static_cast<int>(w_off[t]);
    if (offset_in_page < 0 || offset_in_page >= page_size) return;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    extern __shared__ float shmem[];
    float* k_warp = shmem;
    float* v_warp = shmem + blockDim.x / 32;

    const long long src_base =
        (static_cast<long long>(t) * h_kv + h) * d;
    float k_abs = 0.f;
    float v_abs = 0.f;
    for (int j = tid; j < d; j += blockDim.x) {
        k_abs = fmaxf(k_abs, fabsf(bf16_to_f32(k_curr[src_base + j])));
        v_abs = fmaxf(v_abs, fabsf(bf16_to_f32(v_curr[src_base + j])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        k_abs = fmaxf(k_abs, __shfl_down_sync(0xffffffff, k_abs, off));
        v_abs = fmaxf(v_abs, __shfl_down_sync(0xffffffff, v_abs, off));
    }
    const int lane = tid & 31;
    const int warp = tid / 32;
    if (lane == 0) {
        k_warp[warp] = k_abs;
        v_warp[warp] = v_abs;
    }
    __syncthreads();
    if (warp == 0) {
        k_abs = (tid < blockDim.x / 32) ? k_warp[lane] : 0.f;
        v_abs = (tid < blockDim.x / 32) ? v_warp[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) {
            k_abs = fmaxf(k_abs, __shfl_down_sync(0xffffffff, k_abs, off));
            v_abs = fmaxf(v_abs, __shfl_down_sync(0xffffffff, v_abs, off));
        }
        if (lane == 0) {
            k_warp[0] = k_abs;
            v_warp[0] = v_abs;
        }
    }
    __syncthreads();
    k_abs = k_warp[0];
    v_abs = v_warp[0];

    const long long dst_base =
        ((static_cast<long long>(actual_page) * page_size + offset_in_page) *
         h_kv + h) * d;
    const long long scale_idx =
        (static_cast<long long>(actual_page) * page_size + offset_in_page) *
        h_kv + h;

    const float qmax = UseFp8 ? 448.f : 127.f;
    const float k_scale = (k_abs > 0.f) ? (k_abs / qmax) : 1.f;
    const float v_scale = (v_abs > 0.f) ? (v_abs / qmax) : 1.f;
    if (tid == 0) {
        k_scales[scale_idx] = k_scale;
        v_scales[scale_idx] = v_scale;
    }
    const float k_inv = (k_scale > 0.f) ? (1.f / k_scale) : 0.f;
    const float v_inv = (v_scale > 0.f) ? (1.f / v_scale) : 0.f;

    if constexpr (UseFp8) {
        auto* k_pages = static_cast<__nv_fp8_storage_t*>(k_pages_raw);
        auto* v_pages = static_cast<__nv_fp8_storage_t*>(v_pages_raw);
        for (int j = tid; j < d; j += blockDim.x) {
            k_pages[dst_base + j] = __nv_cvt_float_to_fp8(
                bf16_to_f32(k_curr[src_base + j]) * k_inv,
                __NV_SATFINITE, __NV_E4M3);
            v_pages[dst_base + j] = __nv_cvt_float_to_fp8(
                bf16_to_f32(v_curr[src_base + j]) * v_inv,
                __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        auto* k_pages = static_cast<i8*>(k_pages_raw);
        auto* v_pages = static_cast<i8*>(v_pages_raw);
        for (int j = tid; j < d; j += blockDim.x) {
            int kq = static_cast<int>(rintf(bf16_to_f32(k_curr[src_base + j]) * k_inv));
            int vq = static_cast<int>(rintf(bf16_to_f32(v_curr[src_base + j]) * v_inv));
            kq = kq > 127 ? 127 : (kq < -128 ? -128 : kq);
            vq = vq > 127 ? 127 : (vq < -128 ? -128 : vq);
            k_pages[dst_base + j] = static_cast<i8>(kq);
            v_pages[dst_base + j] = static_cast<i8>(vq);
        }
    }
}

template <bool UseFp8>
__global__ void kv_append_per_token_head(
        const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
        void* __restrict__ k_pages_raw, void* __restrict__ v_pages_raw,
        float* __restrict__ k_scales, float* __restrict__ v_scales, const u32* __restrict__ w_page,
        const u32* __restrict__ w_off, const u8* __restrict__ row_valid, int page_size, int h_kv,
        int d, FireWindow win) {
    windowed<&kv_append_per_token_head_rows<UseFp8>>(
        win, by_rows(k_curr, 1ull * h_kv * d), by_rows(v_curr, 1ull * h_kv * d), k_pages_raw,
        v_pages_raw, k_scales, v_scales, by_rows(w_page, 1), by_rows(w_off, 1),
        by_rows(row_valid, 1), page_size, h_kv, d);
}

__device__ __forceinline__ u8 quant_fp4_e2m1(float x) {
    const bool neg = x < 0.f;
    float ax = fabsf(x);
    constexpr float levels[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    int best = 0;
    float best_err = fabsf(ax - levels[0]);
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - levels[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<u8>((neg ? 0x8 : 0) | best);
}

__device__ __forceinline__ void kv_append_fp4_block_rows(
    Live live, const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr,
    u8* __restrict__ k_pages, u8* __restrict__ v_pages, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const u32* __restrict__ w_page, const u32* __restrict__ w_off,
    const u8* __restrict__ row_valid, int page_size, int h_kv, int d, int block_size) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    if (row_valid != nullptr && row_valid[t] == 0) return;

    const int actual_page = static_cast<int>(w_page[t]);
    const int offset_in_page = static_cast<int>(w_off[t]);
    if (offset_in_page < 0 || offset_in_page >= page_size) return;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int start = b * block_size;
    const int end = (start + block_size < d) ? start + block_size : d;
    const int tid = threadIdx.x;
    __shared__ float scales[2];
    if (tid == 0) {
        scales[0] = 0.f;
        scales[1] = 0.f;
    }
    __syncthreads();

    const long long src_base =
        (static_cast<long long>(t) * h_kv + h) * d;
    float k_abs = 0.f;
    float v_abs = 0.f;
    for (int j = start + tid; j < end; j += blockDim.x) {
        k_abs = fmaxf(k_abs, fabsf(bf16_to_f32(k_curr[src_base + j])));
        v_abs = fmaxf(v_abs, fabsf(bf16_to_f32(v_curr[src_base + j])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        k_abs = fmaxf(k_abs, __shfl_down_sync(0xffffffff, k_abs, off));
        v_abs = fmaxf(v_abs, __shfl_down_sync(0xffffffff, v_abs, off));
    }
    if ((tid & 31) == 0) {
        scales[0] = fmaxf(scales[0], k_abs);
        scales[1] = fmaxf(scales[1], v_abs);
    }
    __syncthreads();
    if (tid == 0) {
        scales[0] = (scales[0] > 0.f) ? scales[0] / 6.f : 1.f;
        scales[1] = (scales[1] > 0.f) ? scales[1] / 6.f : 1.f;
    }
    __syncthreads();

    const int packed_d = (d + 1) / 2;
    const int blocks_per_head = (d + block_size - 1) / block_size;
    const long long packed_base =
        ((static_cast<long long>(actual_page) * page_size + offset_in_page) *
         h_kv + h) * packed_d;
    const long long scale_idx =
        ((static_cast<long long>(actual_page) * page_size + offset_in_page) *
         h_kv + h) * blocks_per_head + b;
    if (tid == 0) {
        k_scales[scale_idx] = scales[0];
        v_scales[scale_idx] = scales[1];
    }

    const float k_inv = (scales[0] > 0.f) ? 1.f / scales[0] : 0.f;
    const float v_inv = (scales[1] > 0.f) ? 1.f / scales[1] : 0.f;
    for (int byte_j = start / 2 + tid; byte_j <= (end - 1) / 2; byte_j += blockDim.x) {
        const int j0 = byte_j * 2;
        const int j1 = j0 + 1;
        u8 k0 = 0;
        u8 k1 = 0;
        u8 v0 = 0;
        u8 v1 = 0;
        if (j0 < d) {
            k0 = quant_fp4_e2m1(bf16_to_f32(k_curr[src_base + j0]) * k_inv);
            v0 = quant_fp4_e2m1(bf16_to_f32(v_curr[src_base + j0]) * v_inv);
        }
        if (j1 < d) {
            k1 = quant_fp4_e2m1(bf16_to_f32(k_curr[src_base + j1]) * k_inv);
            v1 = quant_fp4_e2m1(bf16_to_f32(v_curr[src_base + j1]) * v_inv);
        }
        k_pages[packed_base + byte_j] = static_cast<u8>(k0 | (k1 << 4));
        v_pages[packed_base + byte_j] = static_cast<u8>(v0 | (v1 << 4));
    }
}

__global__ void kv_append_fp4_block(
        const bf16* __restrict__ k_curr, const bf16* __restrict__ v_curr, u8* __restrict__ k_pages,
        u8* __restrict__ v_pages, float* __restrict__ k_scales, float* __restrict__ v_scales,
        const u32* __restrict__ w_page, const u32* __restrict__ w_off,
        const u8* __restrict__ row_valid, int page_size, int h_kv, int d, int block_size,
        FireWindow win) {
    windowed<&kv_append_fp4_block_rows>(
        win, by_rows(k_curr, 1ull * h_kv * d), by_rows(v_curr, 1ull * h_kv * d), k_pages, v_pages,
        k_scales, v_scales, by_rows(w_page, 1), by_rows(w_off, 1), by_rows(row_valid, 1), page_size,
        h_kv, d, block_size);
}

}
