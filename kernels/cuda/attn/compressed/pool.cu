#include "attn/compressed/pool.cuh"
#include "window.cuh"

namespace pie::attn::compressed {

constexpr int ATTN_BLOCK = 128;

template <class T>
__global__ void pool_gather(
    const T* __restrict__ kv_proj,
    const T* __restrict__ score_proj,
    const float* __restrict__ ape,
    const i32* __restrict__ boundary_tok,
    const i32* __restrict__ boundary_pos,
    const i32* __restrict__ window_lo,
    T* __restrict__ out,
    int head_dim,
    int ratio,
    int coff) {
    const int c = blockIdx.x;
    const int window = coff * ratio;
    const int proj_dim = coff * head_dim;
    const int btok = boundary_tok[c];
    const int bpos = boundary_pos[c];
    const int lo = window_lo[c];

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float max_s = neg_inf();
        for (int i = 0; i < window; ++i) {
            const int rel = i - (window - 1);
            const int tok = btok + rel;
            const int pos = bpos + rel;
            if (tok < lo || pos < 0) continue;
            const int col = ((i >= ratio) ? head_dim : 0) + d;
            float s = Elem<T>::to_f32(score_proj[static_cast<long long>(tok) * proj_dim + col]);
            if (ape != nullptr) {
                s += ape[static_cast<long long>(pos % ratio) * proj_dim + col];
            }
            max_s = fmaxf(max_s, s);
        }
        if (!isfinite(max_s)) {
            out[static_cast<long long>(c) * head_dim + d] = Elem<T>::from_f32(0.0f);
            continue;
        }
        float sum_e = 0.0f;
        float acc = 0.0f;
        for (int i = 0; i < window; ++i) {
            const int rel = i - (window - 1);
            const int tok = btok + rel;
            const int pos = bpos + rel;
            if (tok < lo || pos < 0) continue;
            const int col = ((i >= ratio) ? head_dim : 0) + d;
            const long long idx = static_cast<long long>(tok) * proj_dim + col;
            float s = Elem<T>::to_f32(score_proj[idx]);
            if (ape != nullptr) {
                s += ape[static_cast<long long>(pos % ratio) * proj_dim + col];
            }
            const float e = __expf(s - max_s);
            sum_e += e;
            acc += e * Elem<T>::to_f32(kv_proj[idx]);
        }
        out[static_cast<long long>(c) * head_dim + d] =
            Elem<T>::from_f32(sum_e > 0.0f ? acc / sum_e : 0.0f);
    }
}

template <class T = i32>
__global__ void pool_boundary_decode(
    const i32* __restrict__ positions,
    const i32* __restrict__ req_of_token,
    i32* __restrict__ out_pos,
    i32* __restrict__ out_req,
    i32* __restrict__ out_rope,
    int n,
    int ratio,
    const u8* __restrict__ row_valid) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int p = positions[t];

    // A row's request is its lane in the fire, as the fire's table names
    // it; a padded row (`row_valid` 0) closes nothing.
    const int req = req_of_token[t];
    const bool valid = req >= 0 && ((row_valid == nullptr) || (row_valid[t] != 0));
    const bool is_boundary = valid && (((p + 1) % ratio) == 0);
    out_pos[t] = is_boundary ? p : -1;
    out_req[t] = req;
    out_rope[t] = is_boundary ? (p / ratio) * ratio : 0;
}

template <class T = i32>
__global__ void pool_boundary_prefill(
    const i32* __restrict__ positions,
    const i32* __restrict__ req_of_token,
    const u32* __restrict__ qo_indptr,
    i32* __restrict__ out_pos,
    i32* __restrict__ out_req,
    i32* __restrict__ out_rope,
    int n,
    int num_requests,
    int ratio,
    const u8* __restrict__ row_valid) {
    // A fire's indptr seats more lanes than it fills, and the unfilled ones
    // read 0: the live lanes end where the indptr first falls. The search
    // below walks only those, and a row past the last live request closes
    // nothing (it would otherwise land on a lane that owns no pages).
    __shared__ int s_live;
    if (threadIdx.x == 0) s_live = num_requests;
    __syncthreads();
    for (int r = 1 + static_cast<int>(threadIdx.x); r <= num_requests; r += blockDim.x) {
        if (qo_indptr[r] < qo_indptr[r - 1]) atomicMin(&s_live, r - 1);
    }
    __syncthreads();
    const int live = s_live;

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int p = positions[t];
    // A row's request is its lane in the fire, as the fire's table names
    // it, wherever the window starts; the window's indptr says only which
    // rows a live lane owns.
    const int req = req_of_token[t];
    const bool owned = live > 0 && t < static_cast<int>(qo_indptr[live]) && req >= 0;
    const bool valid = owned && ((row_valid == nullptr) || (row_valid[t] != 0));
    const bool is_boundary = valid && (((p + 1) % ratio) == 0);
    out_pos[t] = is_boundary ? p : -1;
    out_req[t] = req;
    out_rope[t] = is_boundary ? (p / ratio) * ratio : 0;
}

template <class T, class S = T>
__global__ void pool_state_write(
    const T* __restrict__ kv,
    const T* __restrict__ score,
    S* __restrict__ state_kv,
    S* __restrict__ state_score,
    const u32* __restrict__ w_page,
    const u32* __restrict__ w_off,
    int width,
    int page_size,
    int state_pitch,
    long long state_stride) {
    const int i = blockIdx.x;

    const int page = static_cast<int>(w_page[i]);
    const int off = static_cast<int>(w_off[i]);
    if (page < 0 || off < 0 || off >= page_size) return;
    const long long dst = state_at(page, off, page_size, state_pitch, state_stride);
    const long long src = static_cast<long long>(i) * width;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        state_kv[dst + d] = Elem<S>::from_f32(Elem<T>::to_f32(kv[src + d]));
        state_score[dst + d] = Elem<S>::from_f32(Elem<T>::to_f32(score[src + d]));
    }
}

template <class T, class KV>
__device__ __forceinline__ void index_block_mean_paged_rows(
    Live live, const KV* __restrict__ key_pages, T* __restrict__ out,
    const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
    const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr, int head_dim,
    int ratio, int page_size, long long page_stride) {
    const int cb = blockIdx.x;
    if (live.past(cb)) return;
    const int bpos = boundary_pos[cb];
    const int req = boundary_req[cb];
    T* orow = out + static_cast<long long>(cb) * head_dim;

    if (bpos < 0 || bpos >= owned_positions(kv_page_indptr, req, page_size)) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            orow[d] = Elem<T>::from_f32(0.f);
        }
        return;
    }

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int i = 0; i < ratio; ++i) {
            const int pos = bpos + i - (ratio - 1);
            if (pos < 0) continue;
            const long long at =
                paged_row(kv_page_indices, kv_page_indptr, req, pos, page_size, page_stride, head_dim);
            acc += Elem<KV>::to_f32(key_pages[at + d]);
        }
        orow[d] = Elem<T>::from_f32(acc / static_cast<float>(ratio));
    }
}

template <class T, class KV = T>
__global__ void index_block_mean_paged(
        const KV* __restrict__ key_pages, T* __restrict__ out, const i32* __restrict__ boundary_pos,
        const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, int head_dim, int ratio, int page_size,
        long long page_stride, FireWindow win) {
    windowed<&index_block_mean_paged_rows<T, KV>>(
        win, key_pages, by_rows(out, head_dim), by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        kv_page_indices, kv_page_indptr, head_dim, ratio, page_size, page_stride);
}

template <class T>
__device__ __forceinline__ void pool_gather_paged_rows(
    Live live, const T* __restrict__ state_kv, const T* __restrict__ state_score,
    const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
    const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
    const u32* __restrict__ kv_page_indptr, T* __restrict__ out, int head_dim, int ratio, int coff,
    int page_size, int state_pitch, long long state_stride) {
    // A staged fire seats more rows than it fills, and the boundary rows
    // past the live ones were never written this fire: only the window's
    // rows are read.
    const int cb = blockIdx.x;
    if (live.past(cb)) return;
    const int window = coff * ratio;
    const int width = coff * head_dim;
    const long long pitch = static_cast<long long>(state_pitch);
    const int bpos = boundary_pos[cb];
    const int req = boundary_req[cb];

    if (bpos < 0 || bpos >= owned_positions(kv_page_indptr, req, page_size)) {
        T* z = out + static_cast<long long>(cb) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            z[d] = Elem<T>::from_f32(0.f);
        }
        return;
    }

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float max_s = neg_inf();
        for (int i = 0; i < window; ++i) {
            const int pos = bpos + i - (window - 1);
            if (pos < 0) continue;
            const int col = ((i >= ratio) ? head_dim : 0) + d;
            const long long slot =
                state_row(kv_page_indices, kv_page_indptr, req, pos, page_size, state_pitch, state_stride);
            float sc = Elem<T>::to_f32(state_score[slot + col]);
            if (ape != nullptr) {
                sc += ape[static_cast<long long>(pos % ratio) * width + col];
            }
            max_s = fmaxf(max_s, sc);
        }
        if (!isfinite(max_s)) {
            out[static_cast<long long>(cb) * head_dim + d] = Elem<T>::from_f32(0.0f);
            continue;
        }
        float sum_e = 0.0f;
        float acc = 0.0f;
        for (int i = 0; i < window; ++i) {
            const int pos = bpos + i - (window - 1);
            if (pos < 0) continue;
            const int col = ((i >= ratio) ? head_dim : 0) + d;
            const long long slot =
                state_row(kv_page_indices, kv_page_indptr, req, pos, page_size, state_pitch, state_stride);
            float sc = Elem<T>::to_f32(state_score[slot + col]);
            if (ape != nullptr) {
                sc += ape[static_cast<long long>(pos % ratio) * width + col];
            }
            const float e = __expf(sc - max_s);
            sum_e += e;
            acc += e * Elem<T>::to_f32(state_kv[slot + col]);
        }
        out[static_cast<long long>(cb) * head_dim + d] =
            Elem<T>::from_f32(sum_e > 0.0f ? acc / sum_e : 0.0f);
    }
}

template <class T>
__global__ void pool_gather_paged(
        const T* __restrict__ state_kv, const T* __restrict__ state_score,
        const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
        const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, T* __restrict__ out, int head_dim, int ratio,
        int coff, int page_size, int state_pitch, long long state_stride, FireWindow win) {
    windowed<&pool_gather_paged_rows<T>>(
        win, state_kv, state_score, ape, by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        kv_page_indices, kv_page_indptr, by_rows(out, head_dim), head_dim, ratio, coff, page_size,
        state_pitch, state_stride);
}

// `pool_gather_paged` in one pass over 16-byte runs: a run of `head_dim / 8`
// threads covers an entry's width eight columns a thread, the block's runs
// split the window between them (each folding its share as an online
// softmax), and the runs' partials merge through shared memory. The window's
// slots are looked up once a block. 256 threads; `head_dim % 8 == 0`,
// `head_dim / 8` divides 256.
template <class T>
__device__ __forceinline__ void pool_gather_vec_rows(
    Live live, const T* __restrict__ state_kv, const T* __restrict__ state_score,
    const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
    const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
    const u32* __restrict__ kv_page_indptr, T* __restrict__ out, int head_dim, int ratio, int coff,
    int page_size, int state_pitch, long long state_stride) {
    const int cb = blockIdx.x;
    if (live.past(cb)) return;
    const int window = coff * ratio;
    const int width = coff * head_dim;
    const long long pitch = static_cast<long long>(state_pitch);
    const int bpos = boundary_pos[cb];
    const int req = boundary_req[cb];
    const int run = head_dim / 8;
    const int lane = static_cast<int>(threadIdx.x) % run;
    const int group = static_cast<int>(threadIdx.x) / run;
    const int groups = static_cast<int>(blockDim.x) / run;
    T* orow = out + static_cast<long long>(cb) * head_dim;

    if (bpos < 0 || bpos >= owned_positions(kv_page_indptr, req, page_size)) {
        if (group == 0) *reinterpret_cast<uint4*>(orow + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    extern __shared__ __align__(16) unsigned char pg_smem[];
    long long* slots = reinterpret_cast<long long*>(pg_smem);
    float* part = reinterpret_cast<float*>(pg_smem + ((window * 8 + 15) & ~15));
    for (int i = threadIdx.x; i < window; i += blockDim.x) {
        const int pos = bpos + i - (window - 1);
        slots[i] = pos < 0 ? -1 : state_row(kv_page_indices, kv_page_indptr, req, pos, page_size, state_pitch, state_stride);
    }
    __syncthreads();

    float m[8], sum[8], acc[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        m[u] = neg_inf();
        sum[u] = 0.f;
        acc[u] = 0.f;
    }
    for (int i = group; i < window; i += groups) {
        const long long slot = slots[i];
        if (slot < 0) continue;
        const int pos = bpos + i - (window - 1);
        const int col = ((i >= ratio) ? head_dim : 0) + lane * 8;
        T sc[8], kv[8];
        *reinterpret_cast<uint4*>(sc) = *reinterpret_cast<const uint4*>(state_score + slot + col);
        *reinterpret_cast<uint4*>(kv) = *reinterpret_cast<const uint4*>(state_kv + slot + col);
        float bias[8];
        if (ape != nullptr) {
            const float4* a = reinterpret_cast<const float4*>(ape + static_cast<long long>(pos % ratio) * width + col);
            const float4 a0 = a[0], a1 = a[1];
            bias[0] = a0.x; bias[1] = a0.y; bias[2] = a0.z; bias[3] = a0.w;
            bias[4] = a1.x; bias[5] = a1.y; bias[6] = a1.z; bias[7] = a1.w;
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) bias[u] = 0.f;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float s = Elem<T>::to_f32(sc[u]) + bias[u];
            const float v = Elem<T>::to_f32(kv[u]);
            if (s > m[u]) {
                const float r = __expf(m[u] - s);
                sum[u] = sum[u] * r + 1.f;
                acc[u] = acc[u] * r + v;
                m[u] = s;
            } else if (s > neg_inf()) {
                const float e = __expf(s - m[u]);
                sum[u] += e;
                acc[u] = fmaf(e, v, acc[u]);
            }
        }
    }
    // Partials laid out [group][value][lane][8].
    float* mine = part + static_cast<long long>(group) * 3 * head_dim + lane * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        mine[u] = m[u];
        mine[head_dim + u] = sum[u];
        mine[2 * head_dim + u] = acc[u];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float mx = neg_inf();
        for (int g = 0; g < groups; ++g) mx = fmaxf(mx, part[g * 3 * head_dim + d]);
        float o = 0.f;
        if (isfinite(mx)) {
            float se = 0.f, a = 0.f;
            for (int g = 0; g < groups; ++g) {
                const float mg = part[g * 3 * head_dim + d];
                if (!(mg > neg_inf())) continue;
                const float r = __expf(mg - mx);
                se = fmaf(part[g * 3 * head_dim + head_dim + d], r, se);
                a = fmaf(part[g * 3 * head_dim + 2 * head_dim + d], r, a);
            }
            o = se > 0.f ? a / se : 0.f;
        }
        orow[d] = Elem<T>::from_f32(o);
    }
}

template <class T>
__global__ void __launch_bounds__(256) pool_gather_vec(
        const T* __restrict__ state_kv, const T* __restrict__ state_score,
        const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
        const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, T* __restrict__ out, int head_dim, int ratio,
        int coff, int page_size, int state_pitch, long long state_stride, FireWindow win) {
    windowed<&pool_gather_vec_rows<T>>(
        win, state_kv, state_score, ape, by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        kv_page_indices, kv_page_indptr, by_rows(out, head_dim), head_dim, ratio, coff, page_size,
        state_pitch, state_stride);
}

// DeepSeek-V4's compressor at a boundary, in one pass: `pool_gather_vec`'s
// entry (rounded to bf16 as its plane would hold it), its RMS norm times
// `weight` (rounded again), the rotation of its last `rotary_dim` dims
// (interleaved, at the boundary's rope position, as
// `rope_partial_last_spread` turns them), and the rotated entry written at
// its boundary's position in the pool (`pool_store_entries`, or as DeepSeek's
// fp8 row `rows_store_entries<kV4>` writes it). A row closing no entry writes
// nothing. 256 threads; `head_dim / 8` divides 256; FP8 wants 512.
template <bool FP8>
__device__ __forceinline__ void pool_compress_rows(
    Live live, bf16* __restrict__ state_kv, bf16* __restrict__ state_score,
    const float* __restrict__ ape, const i32* __restrict__ boundary_pos,
    const i32* __restrict__ boundary_req, const u32* __restrict__ kv_page_indices,
    const u32* __restrict__ kv_page_indptr, const bf16* __restrict__ weight, float eps,
    const i32* __restrict__ rope_pos, int rotary_dim, float theta, float yarn_factor,
    float yarn_low_dim, float yarn_high_dim, void* __restrict__ out_pages,
    const u32* __restrict__ out_indices, const u32* __restrict__ out_indptr, int out_page_size,
    int out_div, long long out_stride, int head_dim, int ratio, int coff, int page_size,
    int state_pitch, long long state_stride, const bf16* __restrict__ s_kv,
    const bf16* __restrict__ s_score, const u32* __restrict__ s_page, const u32* __restrict__ s_off,
    int s_width) {
    const int cb = blockIdx.x;
    if (live.past(cb)) return;
    // This row's compressor state first, as `pool_state_write` lands it,
    // where the fire holds one row a request (the block gathers only its
    // own row of this fire).
    if (s_width > 0) {
        const int page = static_cast<int>(s_page[cb]);
        const int off = static_cast<int>(s_off[cb]);
        if (page >= 0 && off >= 0 && off < page_size) {
            const long long dst = state_at(page, off, page_size, state_pitch, state_stride);
            const long long src = static_cast<long long>(cb) * s_width;
            for (int d = threadIdx.x; d < s_width; d += blockDim.x) {
                state_kv[dst + d] = s_kv[src + d];
                state_score[dst + d] = s_score[src + d];
            }
        }
        __syncthreads();
    }
    const int bpos = boundary_pos[cb];
    const int req = boundary_req[cb];
    if (bpos < 0 || bpos >= owned_positions(out_indptr, req, out_page_size)) return;
    // A position the state's pages do not hold gathers nothing: a zero entry.
    const bool held = bpos < owned_positions(kv_page_indptr, req, page_size);
    const int window = coff * ratio;
    const int width = coff * head_dim;
    const long long pitch = static_cast<long long>(state_pitch);
    const int run = head_dim / 8;
    const int lane = static_cast<int>(threadIdx.x) % run;
    const int group = static_cast<int>(threadIdx.x) / run;
    const int groups = static_cast<int>(blockDim.x) / run;

    extern __shared__ __align__(16) unsigned char pc_smem[];
    long long* slots = reinterpret_cast<long long*>(pc_smem);
    float* part = reinterpret_cast<float*>(pc_smem + ((window * 8 + 15) & ~15));
    bf16* row = reinterpret_cast<bf16*>(part + groups * 3 * head_dim);
    __shared__ float red[8];
    for (int i = threadIdx.x; i < window; i += blockDim.x) {
        const int pos = bpos + i - (window - 1);
        slots[i] = (pos < 0 || !held) ? -1 : state_row(kv_page_indices, kv_page_indptr, req, pos, page_size, state_pitch, state_stride);
    }
    __syncthreads();

    float m[8], sum[8], acc[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        m[u] = neg_inf();
        sum[u] = 0.f;
        acc[u] = 0.f;
    }
    for (int i = group; i < window; i += groups) {
        const long long slot = slots[i];
        if (slot < 0) continue;
        const int pos = bpos + i - (window - 1);
        const int col = ((i >= ratio) ? head_dim : 0) + lane * 8;
        bf16 sc[8], kv[8];
        *reinterpret_cast<uint4*>(sc) = *reinterpret_cast<const uint4*>(state_score + slot + col);
        *reinterpret_cast<uint4*>(kv) = *reinterpret_cast<const uint4*>(state_kv + slot + col);
        float bias[8];
        if (ape != nullptr) {
            const float4* a = reinterpret_cast<const float4*>(ape + static_cast<long long>(pos % ratio) * width + col);
            const float4 a0 = a[0], a1 = a[1];
            bias[0] = a0.x; bias[1] = a0.y; bias[2] = a0.z; bias[3] = a0.w;
            bias[4] = a1.x; bias[5] = a1.y; bias[6] = a1.z; bias[7] = a1.w;
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) bias[u] = 0.f;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float sv = bf16_to_f32(sc[u]) + bias[u];
            const float v = bf16_to_f32(kv[u]);
            if (sv > m[u]) {
                const float r = __expf(m[u] - sv);
                sum[u] = sum[u] * r + 1.f;
                acc[u] = acc[u] * r + v;
                m[u] = sv;
            } else if (sv > neg_inf()) {
                const float e = __expf(sv - m[u]);
                sum[u] += e;
                acc[u] = fmaf(e, v, acc[u]);
            }
        }
    }
    float* mine = part + static_cast<long long>(group) * 3 * head_dim + lane * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        mine[u] = m[u];
        mine[head_dim + u] = sum[u];
        mine[2 * head_dim + u] = acc[u];
    }
    __syncthreads();
    // The entry, as the gather's bf16 plane would hold it, and its sum of
    // squares.
    float local = 0.f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float mx = neg_inf();
        for (int g = 0; g < groups; ++g) mx = fmaxf(mx, part[g * 3 * head_dim + d]);
        float o = 0.f;
        if (isfinite(mx)) {
            float se = 0.f, a = 0.f;
            for (int g = 0; g < groups; ++g) {
                const float mg = part[g * 3 * head_dim + d];
                if (!(mg > neg_inf())) continue;
                const float r = __expf(mg - mx);
                se = fmaf(part[g * 3 * head_dim + head_dim + d], r, se);
                a = fmaf(part[g * 3 * head_dim + 2 * head_dim + d], r, a);
            }
            o = se > 0.f ? a / se : 0.f;
        }
        const float ob = bf16_to_f32(f32_to_bf16(o));
        row[d] = f32_to_bf16(ob);
        local += ob * ob;
    }
    local = ::pie::warp_sum(local);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = local;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    const float inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        row[d] = f32_to_bf16(bf16_to_f32(row[d]) * inv_rms * bf16_to_f32(weight[d]));
    }
    __syncthreads();
    // The tail's interleaved pairs, a thread a pair.
    const int offset = head_dim - rotary_dim;
    const int rope_half = rotary_dim / 2;
    const int rp = rope_pos[cb];
    for (int d = threadIdx.x; d < rope_half; d += blockDim.x) {
        float freq = powf(theta, -2.f * static_cast<float>(d) / static_cast<float>(rotary_dim));
        if (yarn_factor > 1.f) freq = yarn_original_freq(freq, yarn_factor, yarn_low_dim, yarn_high_dim, d);
        const float ang = static_cast<float>(rp) * freq;
        float cos_v, sin_v;
        __sincosf(ang, &sin_v, &cos_v);
        const float a = bf16_to_f32(row[offset + 2 * d]);
        const float b = bf16_to_f32(row[offset + 2 * d + 1]);
        row[offset + 2 * d] = f32_to_bf16(a * cos_v - b * sin_v);
        row[offset + 2 * d + 1] = f32_to_bf16(b * cos_v + a * sin_v);
    }
    __syncthreads();
    // A compact pool (`out_div` its ratio) holds the entry at its index, a
    // page its `out_page_size / out_div`; else at the boundary's position.
    const int cell = bpos / out_div;
    const int out_rows = out_page_size / out_div;
    const u32 page = out_indices[out_indptr[req] + cell / out_rows];
    const int off = cell % out_rows;
    if constexpr (FP8) {
        if (threadIdx.x < 32) {
            ::pie::kv_rows::ds_store_warp(
                row, ::pie::kv_rows::ds_row(static_cast<std::uint8_t*>(out_pages), page, off, out_rows, out_stride),
                static_cast<int>(threadIdx.x));
        }
    } else {
        bf16* dst = static_cast<bf16*>(out_pages) +
                    static_cast<long long>(page) * out_stride + static_cast<long long>(off) * head_dim;
        for (int i = threadIdx.x; i < head_dim / 8; i += blockDim.x) {
            *reinterpret_cast<uint4*>(dst + 8 * i) = *reinterpret_cast<const uint4*>(row + 8 * i);
        }
    }
}

template <bool FP8>
__global__ void __launch_bounds__(256) pool_compress(
        bf16* __restrict__ state_kv, bf16* __restrict__ state_score, const float* __restrict__ ape,
        const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
        const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr,
        const bf16* __restrict__ weight, float eps, const i32* __restrict__ rope_pos,
        int rotary_dim, float theta, float yarn_factor, float yarn_low_dim, float yarn_high_dim,
        void* __restrict__ out_pages, const u32* __restrict__ out_indices,
        const u32* __restrict__ out_indptr, int out_page_size, int out_div, long long out_stride,
        int head_dim, int ratio, int coff, int page_size, int state_pitch, long long state_stride,
        const bf16* __restrict__ s_kv, const bf16* __restrict__ s_score,
        const u32* __restrict__ s_page, const u32* __restrict__ s_off, int s_width, FireWindow win) {
    windowed<&pool_compress_rows<FP8>>(
        win, state_kv, state_score, ape, by_rows(boundary_pos, 1), by_rows(boundary_req, 1),
        kv_page_indices, kv_page_indptr, weight, eps, by_rows(rope_pos, 1), rotary_dim, theta,
        yarn_factor, yarn_low_dim, yarn_high_dim, out_pages, out_indices, out_indptr, out_page_size,
        out_div, out_stride, head_dim, ratio, coff, page_size, state_pitch, state_stride,
        by_rows(s_kv, s_width), by_rows(s_score, s_width), by_rows(s_page, 1), by_rows(s_off, 1),
        s_width);
}

template <class T, class KV>
__device__ __forceinline__ void pool_store_entries_rows(
    Live live, const T* __restrict__ entries, KV* __restrict__ comp_kv_pages,
    const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
    const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr, int head_dim,
    int page_size, int div, long long page_stride) {
    const int cb = blockIdx.x;
    if (live.past(cb)) return;
    if (boundary_pos[cb] < 0 ||
        boundary_pos[cb] >= owned_positions(kv_page_indptr, boundary_req[cb], page_size))
        return;
    // A compact pool (`div` its ratio): the entry at its index, `page_size /
    // div` a page; else at the boundary's position.
    const long long at = paged_row(kv_page_indices, kv_page_indptr, boundary_req[cb], boundary_pos[cb] / div,
                                   page_size / div, page_stride, head_dim);
    const T* src = entries + static_cast<long long>(cb) * head_dim;
    KV* dst = comp_kv_pages + at;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = Elem<KV>::from_f32(Elem<T>::to_f32(src[d]));
}

template <class T, class KV = T>
__global__ void pool_store_entries(
        const T* __restrict__ entries, KV* __restrict__ comp_kv_pages,
        const i32* __restrict__ boundary_pos, const i32* __restrict__ boundary_req,
        const u32* __restrict__ kv_page_indices, const u32* __restrict__ kv_page_indptr,
        int head_dim, int page_size, int div, long long page_stride, FireWindow win) {
    windowed<&pool_store_entries_rows<T, KV>>(
        win, by_rows(entries, head_dim), comp_kv_pages, by_rows(boundary_pos, 1),
        by_rows(boundary_req, 1), kv_page_indices, kv_page_indptr, head_dim, page_size, div,
        page_stride);
}

// Every compressed row visible at the query's position (`kSel` false), or
// the ones `attention.index_topk` selected for it: a row's `top_k` ids,
// ended early by a negative one, an id not yet closed read as nothing.
template <bool kSel, class T, class KV>
__device__ __forceinline__ void pool_lse_paged_rows(
    Live live, const T* __restrict__ q, const KV* __restrict__ comp_kv_pages,
    const i32* __restrict__ selection, T* __restrict__ o, float* __restrict__ lse_out,
    const i32* __restrict__ positions, const u32* __restrict__ kv_page_indices,
    const u32* __restrict__ kv_page_indptr, const i32* __restrict__ req_of_token, int num_q_heads,
    int head_dim, int ratio, int top_k, int page_size, float scale, int compact,
    long long page_stride) {
    const int qi = blockIdx.x;

    if (live.past(qi)) return;

    const int q_head = blockIdx.y;
    const int tid = threadIdx.x;

    const int req = req_of_token[qi];
    const int qpos = positions[qi];
    const int num_visible =
        min((qpos + 1) / ratio, owned_positions(kv_page_indptr, req, page_size) / ratio);
    const i32* srow = kSel ? selection + static_cast<long long>(qi) * top_k : nullptr;
    const int count = kSel ? (num_visible > 0 ? top_k : 0) : max(num_visible, 0);

    extern __shared__ float smem[];
    float* q_smem = smem;
    float* reduce = smem + head_dim;

    const T* q_row =
        q + (static_cast<long long>(qi) * num_q_heads + q_head) * head_dim;
    for (int d = tid; d < head_dim; d += ATTN_BLOCK) {
        q_smem[d] = Elem<T>::to_f32(q_row[d]);
    }
    __syncthreads();

    T* o_row =
        o + (static_cast<long long>(qi) * num_q_heads + q_head) * head_dim;

    float local_max = neg_inf();
    for (int n = tid; n < count; n += ATTN_BLOCK) {
        const int c = kSel ? srow[n] : n;
        if (c < 0) break;
        if (c >= num_visible) continue;
        const KV* k_row = comp_kv_pages + entry_row(kv_page_indices, kv_page_indptr, req, c, ratio,
                                                      page_size, compact, page_stride, head_dim);
        float dot = 0.f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_smem[d] * Elem<KV>::to_f32(k_row[d]);
        }
        local_max = fmaxf(local_max, dot * scale);
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (int off = ATTN_BLOCK / 2; off > 0; off >>= 1) {
        if (tid < off) reduce[tid] = fmaxf(reduce[tid], reduce[tid + off]);
        __syncthreads();
    }
    const float row_max = reduce[0];
    __syncthreads();

    if (!isfinite(row_max)) {
        for (int d = tid; d < head_dim; d += ATTN_BLOCK) {
            o_row[d] = Elem<T>::from_f32(0.f);
        }
        if (lse_out != nullptr && tid == 0) {
            lse_out[qi * num_q_heads + q_head] = neg_inf();
        }
        return;
    }

    const int dims_per_thread = (head_dim + ATTN_BLOCK - 1) / ATTN_BLOCK;
    float acc[8] = {};
    float local_z = 0.f;

    for (int n = 0; n < count; ++n) {
        const int c = kSel ? srow[n] : n;
        if (c < 0) break;
        if (c >= num_visible) continue;
        const KV* k_row = comp_kv_pages + entry_row(kv_page_indices, kv_page_indptr, req, c, ratio,
                                                      page_size, compact, page_stride, head_dim);
        float dot = 0.f;
        for (int d = tid; d < head_dim; d += ATTN_BLOCK) {
            dot += q_smem[d] * Elem<KV>::to_f32(k_row[d]);
        }
        reduce[tid] = dot;
        __syncthreads();
        for (int off = ATTN_BLOCK / 2; off > 0; off >>= 1) {
            if (tid < off) reduce[tid] += reduce[tid + off];
            __syncthreads();
        }
        const float w = expf(reduce[0] * scale - row_max);
        __syncthreads();
        local_z += w;

        for (int i = 0; i < dims_per_thread; ++i) {
            const int d = tid + i * ATTN_BLOCK;
            if (d < head_dim) acc[i] += w * Elem<KV>::to_f32(k_row[d]);
        }
    }

    const float inv_z = local_z > 0.f ? 1.0f / local_z : 0.f;
    if (lse_out != nullptr && tid == 0) {
        constexpr float kLog2e = 1.44269504088896340736f;
        lse_out[qi * num_q_heads + q_head] =
            local_z > 0.f ? ((logf(local_z) + row_max) * kLog2e) : neg_inf();
    }
    for (int i = 0; i < dims_per_thread; ++i) {
        const int d = tid + i * ATTN_BLOCK;
        if (d < head_dim) o_row[d] = Elem<T>::from_f32(acc[i] * inv_z);
    }
}

template <bool kSel, class T = bf16, class KV = T>
__global__ void pool_lse_paged(
        const T* __restrict__ q, const KV* __restrict__ comp_kv_pages,
        const i32* __restrict__ selection, T* __restrict__ o, float* __restrict__ lse_out,
        const i32* __restrict__ positions, const u32* __restrict__ kv_page_indices,
        const u32* __restrict__ kv_page_indptr, const i32* __restrict__ req_of_token,
        int num_q_heads, int head_dim, int ratio, int top_k, int page_size, float scale,
        int compact, long long page_stride, FireWindow win) {
    windowed<&pool_lse_paged_rows<kSel, T, KV>>(
        win, by_rows(q, 1ull * num_q_heads * head_dim), comp_kv_pages, by_rows(selection, top_k),
        by_rows(o, 1ull * num_q_heads * head_dim), by_rows(lse_out, num_q_heads),
        by_rows(positions, 1), kv_page_indices, kv_page_indptr, by_rows(req_of_token, 1),
        num_q_heads, head_dim, ratio, top_k, page_size, scale, compact, page_stride);
}

}
