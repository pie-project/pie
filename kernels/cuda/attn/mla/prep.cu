#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <math_constants.h>
#include "prim/device.cuh"
#include "window.cuh"
#include "prim/rope.cuh"

namespace pie::attn::mla {

template <class T>
__device__ __forceinline__ void mla_split_q_b_rows(
    Live live, const T* __restrict__ q_b, T* __restrict__ q_nope, T* __restrict__ q_pe, i64 total,
    int heads, int nope, int rope) {
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int per = nope + rope;
    const int d = static_cast<int>(i % per);
    const int h = static_cast<int>((i / per) % heads);
    const int n = static_cast<int>(i / (static_cast<i64>(heads) * per));

    if (live.past(n)) return;

    const T v = q_b[(static_cast<long long>(n) * heads + h) * per + d];
    if (d < nope) {
        q_nope[(static_cast<long long>(n) * heads + h) * nope + d] = v;
    } else {
        q_pe[(static_cast<long long>(n) * heads + h) * rope + (d - nope)] = v;
    }
}

template <class T>
__global__ void mla_split_q_b(
        const T* __restrict__ q_b, T* __restrict__ q_nope, T* __restrict__ q_pe, i64 total,
        int heads, int nope, int rope, FireWindow win) {
    windowed<&mla_split_q_b_rows<T>>(
        win, by_rows(q_b, 1ull * heads * (nope + rope)), by_rows(q_nope, 1ull * heads * nope),
        by_rows(q_pe, 1ull * heads * rope), total, heads, nope, rope);
}

// `mla_split_q_b` eight elements a thread (16-byte runs), for a cut whose
// halves are whole runs: `runs` the 8-element runs of every row's heads.
template <class T>
__device__ __forceinline__ void mla_split_q_b_vec8_rows(
    Live live, const T* __restrict__ q_b, T* __restrict__ q_nope, T* __restrict__ q_pe,
    long long runs, int heads, int nope, int rope) {
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= runs) return;
    const int per = (nope + rope) / 8;
    const int d = static_cast<int>(i % per) * 8;
    const long long hn = i / per;
    const int h = static_cast<int>(hn % heads);
    const long long n = hn / heads;
    if (live.past(n)) return;
    const long long head = n * heads + h;
    const uint4 v = *reinterpret_cast<const uint4*>(q_b + head * (nope + rope) + d);
    if (d < nope) {
        *reinterpret_cast<uint4*>(q_nope + head * nope + d) = v;
    } else {
        *reinterpret_cast<uint4*>(q_pe + head * rope + (d - nope)) = v;
    }
}

template <class T>
__global__ void mla_split_q_b_vec8(
        const T* __restrict__ q_b, T* __restrict__ q_nope, T* __restrict__ q_pe, long long runs,
        int heads, int nope, int rope, FireWindow win) {
    windowed<&mla_split_q_b_vec8_rows<T>>(
        win, by_rows(q_b, 1ull * heads * (nope + rope)), by_rows(q_nope, 1ull * heads * nope),
        by_rows(q_pe, 1ull * heads * rope), runs, heads, nope, rope);
}

template <class T, int BLOCK_DIM>
__device__ __forceinline__ void mla_latents_rows(
    Live live, const T* __restrict__ kv_a, const T* __restrict__ norm_weight, T* __restrict__ kv_c,
    T* __restrict__ k_pe, int kv_lora, int rope, int src_row_stride, float eps) {
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int tid = threadIdx.x;
    const T* row = kv_a + static_cast<long long>(n) * src_row_stride;

    for (int d = tid; d < rope; d += BLOCK_DIM) {
        k_pe[static_cast<long long>(n) * rope + d] = row[kv_lora + d];
    }

    float local = 0.f;
    for (int d = tid; d < kv_lora; d += BLOCK_DIM) {
        const float v = Elem<T>::to_f32(row[d]);
        local += v * v;
    }
    __shared__ float buf[BLOCK_DIM];
    buf[tid] = local;
    __syncthreads();
    for (int off = BLOCK_DIM / 2; off > 0; off >>= 1) {
        if (tid < off) buf[tid] += buf[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(buf[0] / static_cast<float>(kv_lora) + eps);
    for (int d = tid; d < kv_lora; d += BLOCK_DIM) {
        const float v = Elem<T>::to_f32(row[d]);
        const float w = Elem<T>::to_f32(norm_weight[d]);
        kv_c[static_cast<long long>(n) * kv_lora + d] = Elem<T>::from_f32(v * inv_rms * w);
    }
}

template <class T, int BLOCK_DIM = 256>
__global__ void mla_latents(
        const T* __restrict__ kv_a, const T* __restrict__ norm_weight, T* __restrict__ kv_c,
        T* __restrict__ k_pe, int kv_lora, int rope, int src_row_stride, float eps, FireWindow win) {
    windowed<&mla_latents_rows<T, BLOCK_DIM>>(
        win, by_rows(kv_a, src_row_stride), norm_weight, by_rows(kv_c, kv_lora),
        by_rows(k_pe, rope), kv_lora, rope, src_row_stride, eps);
}

__device__ __forceinline__ int mla_find_request(const u32* qo_indptr,
                                                int R,
                                                int token_idx) {
    // The first request whose rows end past the token, as a walk finds it
    // (the indptr is not ordered past the live requests, so no search may
    // halve it): 32 requests a round, a lane each, their loads in flight
    // together, the lowest lane past the token taken. Every caller's warps
    // are whole and alike.
    const int lane = static_cast<int>(threadIdx.x % 32);
    for (int b = 0; b < R; b += 32) {
        const int r = b + lane;
        const bool past = r < R && token_idx < static_cast<int>(__ldg(&qo_indptr[r + 1]));
        const unsigned m = __ballot_sync(0xffffffffu, past);
        if (m != 0u) return b + __ffs(m) - 1;
    }
    return R - 1;
}

__device__ __forceinline__ void mla_resolve_dst(
    const u32* __restrict__ qo_indptr,
    const u32* __restrict__ kv_page_indices,
    const u32* __restrict__ kv_page_indptr,
    const u32* __restrict__ kv_last_page_lens,
    int R,
    int page_size,
    int token_idx,
    int& actual_page,
    int& offset_in_page)
{
    const int r = mla_find_request(qo_indptr, R, token_idx);
    const int qo_lo = qo_indptr[r];
    const int qo_hi = qo_indptr[r + 1];
    const int new_tokens_r = qo_hi - qo_lo;
    const int offset_in_new = token_idx - qo_lo;
    const int pages_first = kv_page_indptr[r];
    const int pages_last = kv_page_indptr[r + 1];
    const int num_pages_r = pages_last - pages_first;
    const int total_kv_after =
        (num_pages_r - 1) * page_size + kv_last_page_lens[r];
    const int pre_kv_len = total_kv_after - new_tokens_r;
    const int abs_kv_pos = pre_kv_len + offset_in_new;
    const int page_in_req = abs_kv_pos / page_size;
    offset_in_page = abs_kv_pos % page_size;
    actual_page = static_cast<int>(kv_page_indices[pages_first + page_in_req]);
}

// Under a staged window a block walks only its live rows, and its requests
// are the window's live lanes.
template <class T, class KV>
__device__ __forceinline__ void mla_kv_append_rows(
    Live live, const T* __restrict__ ckv_curr, const T* __restrict__ kpe_curr,
    KV* __restrict__ ckv_pages, KV* __restrict__ kpe_pages, const u32* __restrict__ qo_indptr,
    const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr,
    const u32* __restrict__ kv_last_page_lens, const u8* __restrict__ row_valid, int R,
    int page_size, int kv_lora_rank, int qk_rope_head_dim, long long ckv_stride,
    long long kpe_stride) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    R = static_cast<int>(live.lanes(R));
    if (row_valid != nullptr && row_valid[t] == 0) return;
    int actual_page = 0;
    int offset_in_page = 0;
    mla_resolve_dst(qo_indptr, kv_page_indices, kv_page_indptr,
                    kv_last_page_lens, R, page_size, t, actual_page,
                    offset_in_page);

    const long long ckv_src = static_cast<long long>(t) * kv_lora_rank;
    const long long ckv_dst = static_cast<long long>(actual_page) * ckv_stride +
                              static_cast<long long>(offset_in_page) * kv_lora_rank;
    for (int i = threadIdx.x; i < kv_lora_rank; i += blockDim.x) {
        ckv_pages[ckv_dst + i] = Elem<KV>::from_f32(Elem<T>::to_f32(ckv_curr[ckv_src + i]));
    }

    const long long kpe_src = static_cast<long long>(t) * qk_rope_head_dim;
    const long long kpe_dst = static_cast<long long>(actual_page) * kpe_stride +
                              static_cast<long long>(offset_in_page) * qk_rope_head_dim;
    for (int i = threadIdx.x; i < qk_rope_head_dim; i += blockDim.x) {
        kpe_pages[kpe_dst + i] = Elem<KV>::from_f32(Elem<T>::to_f32(kpe_curr[kpe_src + i]));
    }
}

template <class T, class KV>
__global__ void mla_kv_append(
        const T* __restrict__ ckv_curr, const T* __restrict__ kpe_curr,
        KV* __restrict__ ckv_pages, KV* __restrict__ kpe_pages,
        const u32* __restrict__ qo_indptr, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, const u32* __restrict__ kv_last_page_lens,
        const u8* __restrict__ row_valid, int R, int page_size, int kv_lora_rank,
        int qk_rope_head_dim, long long ckv_stride, long long kpe_stride, FireWindow win) {
    windowed<&mla_kv_append_rows<T, KV>>(
        win, by_rows(ckv_curr, kv_lora_rank), by_rows(kpe_curr, qk_rope_head_dim), ckv_pages,
        kpe_pages, qo_indptr, kv_page_indices, kv_page_indptr, kv_last_page_lens,
        by_rows(row_valid, 1), R, page_size, kv_lora_rank, qk_rope_head_dim, ckv_stride, kpe_stride);
}

// `y[t, h, o] = sum_i x[t, h, i] . W_h[i * in_step + o * out_step]`: a
// head's query taken to the latent (`W_k`, its rows the inputs) or its value
// out of it (`W_v`, its rows the outputs), over rows and weights of any
// element, which no batched GEMM here multiplies. Grid (rows, heads,
// outputs / 256), a thread an output.
template <class T, class W>
__global__ void mla_absorb_plain(
    const T* __restrict__ x,
    const W* __restrict__ w,
    T* __restrict__ y,
    int heads, int in, int out, int in_step, int out_step, long long w_stride)
{
    extern __shared__ float x_s[];
    const int h = blockIdx.y;
    const long long row = blockIdx.x;
    const T* from = x + (row * heads + h) * in;
    const W* wh = w + h * w_stride;
    for (int i = threadIdx.x; i < in; i += blockDim.x) x_s[i] = Elem<T>::to_f32(from[i]);
    __syncthreads();
    const int o = blockIdx.z * blockDim.x + threadIdx.x;
    if (o >= out) return;
    float acc = 0.f;
    for (int i = 0; i < in; ++i) acc += x_s[i] * Elem<W>::to_f32(wh[static_cast<long long>(i) * in_step + static_cast<long long>(o) * out_step]);
    y[(row * heads + h) * out + o] = Elem<T>::from_f32(acc);
}

// `y[t, o, e] = sum_h w[o, h] . x[t, h, e]` over `heads` heads of `d`, `w`
// `[n, heads]`, or `[heads, n]` where not `kTransposed`: `mla_absorb_plain`'s
// elements. Grid (rows, n * d / 256), a thread an output.
template <class T, class W, bool kTransposed>
__global__ void mix_heads_plain(
    const T* __restrict__ x,
    const W* __restrict__ w,
    T* __restrict__ y,
    int heads, int n, int d)
{
    const int at = blockIdx.y * blockDim.x + threadIdx.x;
    if (at >= n * d) return;
    const int o = at / d;
    const T* from = x + static_cast<long long>(blockIdx.x) * heads * d + at % d;
    float acc = 0.f;
    for (int h = 0; h < heads; ++h) {
        const long long of = kTransposed ? static_cast<long long>(o) * heads + h : static_cast<long long>(h) * n + o;
        acc += Elem<T>::to_f32(from[static_cast<long long>(h) * d]) * Elem<W>::to_f32(w[of]);
    }
    y[static_cast<long long>(blockIdx.x) * n * d + at] = Elem<T>::from_f32(acc);
}

// The latent rows and their rotated dims as vLLM's standard fp8 rows: 512
// latent codes then `rope` (64 or 0) rotated ones, e4m3 under a scale of 1
// (saturating). A block a token, a thread four values (five whole warps, as
// the request search takes them).

__device__ __forceinline__ void mla_kv_append_fp8_rows(
    Live live, const bf16* __restrict__ ckv_curr, const bf16* __restrict__ kpe_curr,
    u8* __restrict__ rows, const u32* __restrict__ qo_indptr,
    const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr,
    const u32* __restrict__ kv_last_page_lens, const u8* __restrict__ row_valid, int R,
    int page_size, int rope, long long stride) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    R = static_cast<int>(live.lanes(R));
    if (row_valid != nullptr && row_valid[t] == 0) return;
    int actual_page = 0;
    int offset_in_page = 0;
    mla_resolve_dst(qo_indptr, kv_page_indices, kv_page_indptr,
                    kv_last_page_lens, R, page_size, t, actual_page,
                    offset_in_page);
    const int width = 512 + rope;
    u8* row = rows + static_cast<long long>(actual_page) * stride +
              static_cast<long long>(offset_in_page) * width;
    const int i = static_cast<int>(threadIdx.x);
    if (i >= width / 4) return;
    const bf16* src = i < 128 ? ckv_curr + static_cast<long long>(t) * 512 + 4 * i
                              : kpe_curr + static_cast<long long>(t) * rope + 4 * (i - 128);
    std::uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const std::uint32_t b = __nv_cvt_float_to_fp8(__bfloat162float(src[k]), __NV_SATFINITE, __NV_E4M3);
        packed |= (b & 0xffu) << (8 * k);
    }
    *reinterpret_cast<std::uint32_t*>(row + 4 * i) = packed;
}

__global__ __launch_bounds__(160) void mla_kv_append_fp8(
        const bf16* __restrict__ ckv_curr, const bf16* __restrict__ kpe_curr, u8* __restrict__ rows,
        const u32* __restrict__ qo_indptr, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, const u32* __restrict__ kv_last_page_lens,
        const u8* __restrict__ row_valid, int R, int page_size, int rope, long long stride,
        FireWindow win) {
    windowed<&mla_kv_append_fp8_rows>(
        win, by_rows(ckv_curr, 512), by_rows(kpe_curr, rope), rows, qo_indptr, kv_page_indices,
        kv_page_indptr, kv_last_page_lens, by_rows(row_valid, 1), R, page_size, rope, stride);
}

}
