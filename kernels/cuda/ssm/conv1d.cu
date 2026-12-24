#include "ssm/state.cuh"
#include "prim/state_rows.cuh"
#include "ssm/carry.cuh"

namespace pie::ssm {

template <bool SILU, bool RESIDUAL>
__device__ __forceinline__ float conv_out(float acc, float x_t) {
    if constexpr (RESIDUAL) {
        return acc + x_t;
    } else if constexpr (SILU) {
        return silu_f(acc);
    } else {
        return acc;
    }
}

template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_chunked(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil, bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    (void)lanes_stated;
    const int c = blockIdx.x;
    const int r = blockIdx.y;
    if (c >= C) return;

    if (win != nullptr && r >= static_cast<int>(win[2])) return;

    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;

    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;

    int t0 = static_cast<int>(qo_indptr[r]);
    int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;

    if (begin_at != nullptr) {
        int b = begin_at[rl];
        if (b > Nr) b = Nr;
        if (b > 0) { t0 += b; Nr -= b; }
    }
    if (commit_len != nullptr) {
        const int c = commit_len[rl];
        if (c < Nr) Nr = c;
    }
    if (Nr <= 0) return;

    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const T* x_r = x + (long long)(t0 + row0) * C;
    T* y_r = y + (long long)(t0 + row0) * C;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const float bias_v = bias ? Elem<T>::to_f32(bias[c]) : 0.f;

    for (int t = tid; t < Nr; t += block_size) {
        float acc = bias_v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= K) break;
            const int src_t = t - (K - 1 - k) * dil;
            float xv = 0.f;
            if (src_t < 0) {
                xv = Elem<T>::to_f32(state[((K - 1) * dil + 1 + src_t) * cs + ci]);
            } else {
                xv = Elem<T>::to_f32(x_r[src_t * C + c]);
            }
            const float wv = Elem<T>::to_f32(weight[c * K + k]);
            acc += wv * xv;
        }
        y_r[t * C + c] = Elem<T>::from_f32(
            conv_out<SILU, RESIDUAL>(acc, Elem<T>::to_f32(x_r[t * C + c])));
    }

    __syncthreads();

    if (rows.live() && write_state &&
        (write_state_mask == nullptr || write_state_mask[rl] != 0) &&
        tid == 0) {
        const int span = (K - 1) * dil + 1;
        for (int s = 0; s < span; ++s) {
            const int src_t = Nr - span + s;
            const float v = (src_t < 0)
                ? Elem<T>::to_f32(state[(span + src_t) * cs + ci])
                : Elem<T>::to_f32(x_r[src_t * C + c]);
            state[s * cs + ci] = Elem<T>::from_f32(v);
        }
    }
}

template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_chunked_channel_tile(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil, bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    (void)lanes_stated;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= C) return;

    if (win != nullptr && r >= static_cast<int>(win[2])) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;

    int t0 = static_cast<int>(qo_indptr[r]);
    int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;

    if (begin_at != nullptr) {
        int b = begin_at[rl];
        if (b > Nr) b = Nr;
        if (b > 0) { t0 += b; Nr -= b; }
    }
    if (commit_len != nullptr) {
        const int c = commit_len[rl];
        if (c < Nr) Nr = c;
    }
    if (Nr <= 0) return;

    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const T* x_r = x + static_cast<long long>(t0 + row0) * C;
    T* y_r = y + static_cast<long long>(t0 + row0) * C;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);

    const float bias_v = bias ? Elem<T>::to_f32(bias[c]) : 0.f;
    float wv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wv[k] = (k < K) ? Elem<T>::to_f32(weight[c * K + k]) : 0.f;
    }

    for (int t = 0; t < Nr; ++t) {
        float acc = bias_v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= K) break;
            const int src_t = t - (K - 1 - k) * dil;
            float xv = 0.f;
            if (src_t < 0) {
                xv = Elem<T>::to_f32(state[((K - 1) * dil + 1 + src_t) * cs + ci]);
            } else {
                xv = Elem<T>::to_f32(x_r[src_t * C + c]);
            }
            acc += wv[k] * xv;
        }
        y_r[static_cast<long long>(t) * C + c] = Elem<T>::from_f32(
            conv_out<SILU, RESIDUAL>(acc, Elem<T>::to_f32(x_r[static_cast<long long>(t) * C + c])));
    }

    if (rows.live() && write_state &&
        (write_state_mask == nullptr || write_state_mask[rl] != 0)) {
        const int span = (K - 1) * dil + 1;
        for (int s = 0; s < span; ++s) {
            const int src_t = Nr - span + s;
            const float v = (src_t < 0)
                ? Elem<T>::to_f32(state[(span + src_t) * cs + ci])
                : Elem<T>::to_f32(x_r[src_t * C + c]);
            state[s * cs + ci] = Elem<T>::from_f32(v);
        }
    }
}

constexpr int CONV_TT = 32;

template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_chunked_row_tile(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil, bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int lanes = win != nullptr ? static_cast<int>(win[2]) : lanes_stated;
    if (lanes <= 0) return;
    const int total = static_cast<int>(qo_indptr[lanes]);
    const int tile0 = static_cast<int>(blockIdx.y) * CONV_TT;
    if (tile0 >= total) return;
    const int tile_end = min(tile0 + CONV_TT, total);
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    const int span = (K - 1) * dil + 1;
    const float bias_v = bias ? Elem<T>::to_f32(bias[c]) : 0.f;
    float wv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wv[k] = (k < K) ? Elem<T>::to_f32(weight[c * K + k]) : 0.f;
    }
    int r = 0;
    {
        int lo = 0, hi = lanes - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (static_cast<int>(qo_indptr[mid]) <= tile0) lo = mid; else hi = mid - 1;
        }
        r = lo;
    }
    for (; r < lanes; ++r) {
        int t0 = static_cast<int>(qo_indptr[r]);
        int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;
        if (t0 >= tile_end) break;
        const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
        if (begin_at != nullptr) {
            int b = begin_at[rl];
            if (b > Nr) b = Nr;
            if (b > 0) { t0 += b; Nr -= b; }
        }
        if (commit_len != nullptr) {
            const int cl = commit_len[rl];
            if (cl < Nr) Nr = cl;
        }
        if (Nr <= 0) continue;
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const T* x_r = x + static_cast<long long>(t0 + row0) * C;
        T* y_r = y + static_cast<long long>(t0 + row0) * C;
        const int cs = rows.atoms;
        const int ci = c % cs;
        T* state = rows.piece<T>(rid, c / cs);
        const int t_lo = max(tile0, t0) - t0;
        const int t_hi = min(tile_end, t0 + Nr) - t0;
        for (int t = t_lo; t < t_hi; ++t) {
            float acc = bias_v;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k >= K) break;
                const int src_t = t - (K - 1 - k) * dil;
                float xv = 0.f;
                if (src_t < 0) {
                    xv = Elem<T>::to_f32(state[(span + src_t) * cs + ci]);
                } else {
                    xv = Elem<T>::to_f32(x_r[static_cast<long long>(src_t) * C + c]);
                }
                acc += wv[k] * xv;
            }
            y_r[static_cast<long long>(t) * C + c] = Elem<T>::from_f32(
                conv_out<SILU, RESIDUAL>(acc, Elem<T>::to_f32(x_r[static_cast<long long>(t) * C + c])));
        }
    }
}

// The row-tiled conv eight channels a thread for a four-tap, undilated
// kernel: a thread reads each of its rows as one 16-byte vector, carries the
// three rows before the current one in registers, and reads a tile's rows
// eight at a time so their loads are in flight together.
template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_chunked_row_tile_vec8(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil, bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    constexpr int TAPS = 4;
    constexpr int VEC = 8;
    constexpr int RUN = 8;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (c >= C) return;
    const int lanes = win != nullptr ? static_cast<int>(win[2]) : lanes_stated;
    if (lanes <= 0) return;
    const int total = static_cast<int>(qo_indptr[lanes]);
    const int tile0 = static_cast<int>(blockIdx.y) * CONV_TT;
    if (tile0 >= total) return;
    const int tile_end = min(tile0 + CONV_TT, total);
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    auto unpack8 = [](const uint4& raw, float (&f)[VEC]) {
        const T* e = reinterpret_cast<const T*>(&raw);
        #pragma unroll
        for (int u = 0; u < VEC; ++u) f[u] = Elem<T>::to_f32(e[u]);
    };
    float wv[TAPS][VEC];
    {
        const uint4* wq = reinterpret_cast<const uint4*>(weight + static_cast<long long>(c) * TAPS);
        #pragma unroll
        for (int q = 0; q < TAPS; ++q) {
            float f[VEC];
            unpack8(wq[q], f);
            #pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const int flat = q * VEC + e;
                wv[flat % TAPS][flat / TAPS] = f[e];
            }
        }
    }
    float bias_v[VEC];
    #pragma unroll
    for (int u = 0; u < VEC; ++u) bias_v[u] = bias ? Elem<T>::to_f32(bias[c + u]) : 0.f;
    int r = 0;
    {
        int lo = 0, hi = lanes - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (static_cast<int>(qo_indptr[mid]) <= tile0) lo = mid; else hi = mid - 1;
        }
        r = lo;
    }
    for (; r < lanes; ++r) {
        int t0 = static_cast<int>(qo_indptr[r]);
        int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;
        if (t0 >= tile_end) break;
        const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
        if (begin_at != nullptr) {
            int b = begin_at[rl];
            if (b > Nr) b = Nr;
            if (b > 0) { t0 += b; Nr -= b; }
        }
        if (commit_len != nullptr) {
            const int cl = commit_len[rl];
            if (cl < Nr) Nr = cl;
        }
        if (Nr <= 0) continue;
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const T* x_r = x + static_cast<long long>(t0 + row0) * C + c;
        T* y_r = y + static_cast<long long>(t0 + row0) * C + c;
        const int cs = rows.atoms;
        const T* state = rows.piece<const T>(rid, c / cs) + c % cs;
        const int t_lo = max(tile0, t0) - t0;
        const int t_hi = min(tile_end, t0 + Nr) - t0;
        if (t_lo >= t_hi) continue;
        float hist[TAPS - 1][VEC];
        #pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) {
            const int src = t_lo - (TAPS - 1) + j;
            const uint4 raw = src < 0
                ? *reinterpret_cast<const uint4*>(state + static_cast<long long>(TAPS + src) * cs)
                : *reinterpret_cast<const uint4*>(x_r + static_cast<long long>(src) * C);
            unpack8(raw, hist[j]);
        }
        for (int tb = t_lo; tb < t_hi; tb += RUN) {
            uint4 run[RUN];
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                const int t = min(tb + j, t_hi - 1);
                run[j] = *reinterpret_cast<const uint4*>(x_r + static_cast<long long>(t) * C);
            }
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                const int t = tb + j;
                if (t >= t_hi) break;
                float cur[VEC];
                unpack8(run[j], cur);
                T out[VEC];
                #pragma unroll
                for (int u = 0; u < VEC; ++u) {
                    float acc = bias_v[u];
                    acc += wv[0][u] * hist[0][u];
                    acc += wv[1][u] * hist[1][u];
                    acc += wv[2][u] * hist[2][u];
                    acc += wv[3][u] * cur[u];
                    out[u] = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc, cur[u]));
                    hist[0][u] = hist[1][u];
                    hist[1][u] = hist[2][u];
                    hist[2][u] = cur[u];
                }
                *reinterpret_cast<uint4*>(y_r + static_cast<long long>(t) * C) =
                    *reinterpret_cast<const uint4*>(out);
            }
        }
    }
}

// The row-tiled conv four channels a thread (one 8-byte vector a row): a
// 64-register bound keeps eight blocks resident on sm_100. Same sums, same
// order, same bits as the 16-byte form.
template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void __launch_bounds__(128, 8) conv1d_chunked_row_tile_vec4(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil, bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    using Run = uint2;
    constexpr int TAPS = 4;
    constexpr int VEC = 4;
    constexpr int RUN = 8;
    constexpr int TT = CONV_TT;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (c >= C) return;
    const int lanes = win != nullptr ? static_cast<int>(win[2]) : lanes_stated;
    if (lanes <= 0) return;
    const int total = static_cast<int>(qo_indptr[lanes]);
    const int tile0 = static_cast<int>(blockIdx.y) * TT;
    if (tile0 >= total) return;
    const int tile_end = min(tile0 + TT, total);
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    // The taps, channel-major: element (u * TAPS + q) is channel c + u's tap q.
    T wraw[VEC * TAPS];
    {
        const Run* wq = reinterpret_cast<const Run*>(weight + static_cast<long long>(c) * TAPS);
        #pragma unroll
        for (int q = 0; q < TAPS; ++q) reinterpret_cast<Run*>(wraw)[q] = wq[q];
    }
    float wf[VEC * TAPS];
    #pragma unroll
    for (int i = 0; i < VEC * TAPS; ++i) wf[i] = Elem<T>::to_f32(wraw[i]);
    auto wt = [&](int q, int u) -> float { return wf[u * TAPS + q]; };
    float bias_v[VEC];
    #pragma unroll
    for (int u = 0; u < VEC; ++u) bias_v[u] = bias ? Elem<T>::to_f32(bias[c + u]) : 0.f;
    int r = 0;
    {
        int lo = 0, hi = lanes - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (static_cast<int>(qo_indptr[mid]) <= tile0) lo = mid; else hi = mid - 1;
        }
        r = lo;
    }
    for (; r < lanes; ++r) {
        int t0 = static_cast<int>(qo_indptr[r]);
        int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;
        if (t0 >= tile_end) break;
        const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
        if (begin_at != nullptr) {
            int b = begin_at[rl];
            if (b > Nr) b = Nr;
            if (b > 0) { t0 += b; Nr -= b; }
        }
        if (commit_len != nullptr) {
            const int cl = commit_len[rl];
            if (cl < Nr) Nr = cl;
        }
        if (Nr <= 0) continue;
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const T* x_r = x + static_cast<long long>(t0 + row0) * C + c;
        T* y_r = y + static_cast<long long>(t0 + row0) * C + c;
        const int cs = rows.atoms;
        const T* state = rows.piece<const T>(rid, c / cs) + c % cs;
        const int t_lo = max(tile0, t0) - t0;
        const int t_hi = min(tile_end, t0 + Nr) - t0;
        if (t_lo >= t_hi) continue;
        Run hist[TAPS - 1];
        #pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) {
            const int src = t_lo - (TAPS - 1) + j;
            hist[j] = src < 0
                ? *reinterpret_cast<const Run*>(state + static_cast<long long>(TAPS + src) * cs)
                : *reinterpret_cast<const Run*>(x_r + static_cast<long long>(src) * C);
        }
        for (int tb = t_lo; tb < t_hi; tb += RUN) {
            Run run[RUN];
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                const int t = min(tb + j, t_hi - 1);
                run[j] = *reinterpret_cast<const Run*>(x_r + static_cast<long long>(t) * C);
            }
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                const int t = tb + j;
                if (t >= t_hi) break;
                const T* h0 = reinterpret_cast<const T*>(&hist[0]);
                const T* h1 = reinterpret_cast<const T*>(&hist[1]);
                const T* h2 = reinterpret_cast<const T*>(&hist[2]);
                const T* cu = reinterpret_cast<const T*>(&run[j]);
                T out[VEC];
                #pragma unroll
                for (int u = 0; u < VEC; ++u) {
                    const float cur = Elem<T>::to_f32(cu[u]);
                    float acc = bias_v[u];
                    acc += wt(0, u) * Elem<T>::to_f32(h0[u]);
                    acc += wt(1, u) * Elem<T>::to_f32(h1[u]);
                    acc += wt(2, u) * Elem<T>::to_f32(h2[u]);
                    acc += wt(3, u) * cur;
                    out[u] = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc, cur));
                }
                hist[0] = hist[1];
                hist[1] = hist[2];
                hist[2] = run[j];
                *reinterpret_cast<Run*>(y_r + static_cast<long long>(t) * C) =
                    *reinterpret_cast<const Run*>(out);
            }
        }
    }
}


template <class T>
__global__ void conv1d_state_commit(
    const T* __restrict__ x,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K, int dil,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots,
    const u32* __restrict__ win,
    int lanes_stated)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int lanes = win != nullptr ? static_cast<int>(win[2]) : lanes_stated;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= lanes) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    if (write_state_mask != nullptr && write_state_mask[rl] == 0) return;
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    int t0 = static_cast<int>(qo_indptr[r]);
    int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;
    if (begin_at != nullptr) {
        int b = begin_at[rl];
        if (b > Nr) b = Nr;
        if (b > 0) { t0 += b; Nr -= b; }
    }
    if (commit_len != nullptr) {
        const int cl = commit_len[rl];
        if (cl < Nr) Nr = cl;
    }
    if (Nr <= 0) return;
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    const int span = (K - 1) * dil + 1;
    const T* x_r = x + static_cast<long long>(t0 + row0) * C;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);
    // Each snapshot's window, from the rows and the window the lane started
    // with, before the lane's own overwrites it.
    const Snaps sn = snaps_of(snap, rl);
    for (int e = sn.e0; e < sn.e1 && snap_rows[e] < Nr; ++e) {
        T* at = rows.piece<T>(snap_slots + static_cast<long long>(e) * rows.pieces, c / cs);
        for (int s = 0; s < span; ++s) {
            const int src_t = snap_rows[e] - span + s;
            at[s * cs + ci] = src_t < 0 ? state[(span + src_t) * cs + ci]
                                      : x_r[static_cast<long long>(src_t) * C + c];
        }
    }
    for (int s = 0; s < span; ++s) {
        const int src_t = Nr - span + s;
        const float v = (src_t < 0)
            ? Elem<T>::to_f32(state[(span + src_t) * cs + ci])
            : Elem<T>::to_f32(x_r[static_cast<long long>(src_t) * C + c]);
        state[s * cs + ci] = Elem<T>::from_f32(v);
    }
}

template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_update(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    StateRows rows,
    T* __restrict__ y,
    int R, int C, int K, int dil,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const u32* __restrict__ win)
{
    const int r = blockIdx.y;

    if (win != nullptr && r >= static_cast<int>(win[0])) return;

    const int r_row = win != nullptr ? r + static_cast<int>(win[1]) : r;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || c >= C) return;

    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);
    const T* x_r = x + (long long)r_row * C;
    T* y_r = y + (long long)r_row * C;

    const float bias_v = bias ? Elem<T>::to_f32(bias[c]) : 0.f;
    const float new_x  = Elem<T>::to_f32(x_r[c]);

    float acc = bias_v;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= K) break;
        float xv;
        if (k < K - 1) {
            xv = Elem<T>::to_f32(state[(k * dil + 1) * cs + ci]);
        } else {
            xv = new_x;
        }
        const float wv = Elem<T>::to_f32(weight[c * K + k]);
        acc += wv * xv;
    }
    y_r[c] = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc, new_x));

    if (!folds(write_state, write_state_mask, rl)) return;
    const int span = (K - 1) * dil;
    for (int k = 0; k < span; ++k) {
        state[k * cs + ci] = state[(k + 1) * cs + ci];
    }
    state[span * cs + ci] = Elem<T>::from_f32(new_x);
}

template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_update_vec8(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    StateRows rows,
    T* __restrict__ y,
    int R, int C, int K,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const u32* __restrict__ win)
{
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    constexpr int VEC = 8;
    constexpr int K_MAX = 8;
    union Vec { uint4 raw; T e[VEC]; };

    const int r = blockIdx.y;
    if (win != nullptr && r >= static_cast<int>(win[0])) return;
    const int r_row = win != nullptr ? r + static_cast<int>(win[1]) : r;
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (r >= R || c0 >= C) return;

    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const int cs = rows.atoms;
    const int ci = c0 % cs;
    T* state = rows.piece<T>(rid, c0 / cs);
    const int span = K - 1;

    Vec xv;
    xv.raw = *reinterpret_cast<const uint4*>(x + (long long)r_row * C + c0);
    Vec bv;
    bv.raw = make_uint4(0u, 0u, 0u, 0u);
    if (bias != nullptr) {
        bv.raw = *reinterpret_cast<const uint4*>(bias + c0);
    }

    Vec wv[K_MAX];
    const uint4* w = reinterpret_cast<const uint4*>(weight + (long long)c0 * K);
    #pragma unroll
    for (int t = 0; t < K_MAX; ++t) {
        if (t < K) wv[t].raw = w[t];
    }
    Vec window[K_MAX - 1];
    #pragma unroll
    for (int k = 0; k < K_MAX - 1; ++k) {
        if (k < span) {
            window[k].raw = *reinterpret_cast<const uint4*>(state + (long long)(k + 1) * cs + ci);
        }
    }
    const T* wflat = &wv[0].e[0];

    float acc[VEC];
    #pragma unroll
    for (int u = 0; u < VEC; ++u) {
        acc[u] = bias != nullptr ? Elem<T>::to_f32(bv.e[u]) : 0.f;
    }
    #pragma unroll
    for (int k = 0; k < K_MAX - 1; ++k) {
        if (k >= span) break;
        #pragma unroll
        for (int u = 0; u < VEC; ++u) {
            acc[u] += Elem<T>::to_f32(wflat[u * K + k]) * Elem<T>::to_f32(window[k].e[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < VEC; ++u) {
        acc[u] += Elem<T>::to_f32(wflat[u * K + span]) * Elem<T>::to_f32(xv.e[u]);
    }
    Vec yv;
    #pragma unroll
    for (int u = 0; u < VEC; ++u) {
        yv.e[u] = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc[u], Elem<T>::to_f32(xv.e[u])));
    }
    *reinterpret_cast<uint4*>(y + (long long)r_row * C + c0) = yv.raw;

    if (!folds(write_state, write_state_mask, rl)) return;
    #pragma unroll
    for (int k = 0; k < K_MAX - 1; ++k) {
        if (k < span) {
            *reinterpret_cast<uint4*>(state + (long long)k * cs + ci) = window[k].raw;
        }
    }
    *reinterpret_cast<uint4*>(state + (long long)span * cs + ci) = xv.raw;
}

// A decode step over a lane's carried rows then its own (`Carry`). Row t of
// the lane's run is a carried row (t < n, its input read from the lane's rs
// buffer pages, plane 0) or its own (t = n), and positions below 0 are the
// committed window's cells. The own row's output is the sum over its window,
// `conv1d_update`'s in its order, from at most `K - 1` carried rows. The
// window is stored as it stands after `commit` rows of the run, never past
// a row the lane has not committed. The own row's input lands in its buffer
// (plane 0), and the channels `[k_off, k_off + k_len)` of its output in
// plane 1 (what its recurrence reads its buffered rows by). A thread a
// channel, any dilation.
template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_carried(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    StateRows rows,
    T* __restrict__ y,
    int R, int C, int K, int dil,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry,
    int k_off, int k_len,
    const u32* __restrict__ win)
{
    const int r = blockIdx.y;
    if (win != nullptr && r >= static_cast<int>(win[0])) return;
    const int r_row = win != nullptr ? r + static_cast<int>(win[1]) : r;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || c >= C) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const CarryLane lane = carry.lane(rl);
    const T x_own = x[(long long)r_row * C + c];
    if (T* dst = carry.own_row<T>(lane, 0, 0)) dst[c] = x_own;
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);
    const int n = carry.carried(lane);
    const int span = (K - 1) * dil + 1;
    auto at = [&](int t) -> float {
        if (t < 0) return Elem<T>::to_f32(state[(span + t) * cs + ci]);
        if (t < n) return Elem<T>::to_f32(carry.carried_row<T>(lane, t, 0)[c]);
        return Elem<T>::to_f32(x_own);
    };
    float acc = bias ? Elem<T>::to_f32(bias[c]) : 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= K) break;
        const float wv = Elem<T>::to_f32(weight[c * K + k]);
        acc += wv * at(n - (K - 1 - k) * dil);
    }
    const T out = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc, at(n)));
    y[(long long)r_row * C + c] = out;
    if (c >= k_off && c < k_off + k_len) {
        if (T* dst = carry.own_row<T>(lane, 0, 1)) dst[c - k_off] = out;
    }
    const int commit = carry.commit(rl, n + 1);
    if (!folds(write_state, write_state_mask, rl) || commit <= 0) return;
    // Ascending, each cell reads one above it or a row: the old window is
    // read before it is overwritten.
    for (int s = 0; s < span; ++s) {
        state[s * cs + ci] = Elem<T>::from_f32(at(commit - span + s));
    }
}

// `conv1d_carried` eight channels a thread, `conv1d_update_vec8`'s sums: a
// dilation of one, four taps. The window's four cells (the oldest too, which
// the step keeps but never reads) are gathered from the state and the
// carried rows, so the stored window is the one a fold a row would store;
// the step's cells and the stored ones are all read before any write, one
// round of resolutions and loads, as `conv1d_update_vec8` reads its window.
template <class T, bool SILU = true, bool RESIDUAL = false>
__global__ void conv1d_carried_vec8(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    StateRows rows,
    T* __restrict__ y,
    int R, int C, int K_,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry,
    int k_off, int k_len,
    const u32* __restrict__ win)
{
    pdl_wait();
    pdl_launch();
    constexpr int VEC = 8;
    constexpr int K = 4;
    union Vec { uint4 raw; T e[VEC]; };
    (void)K_;

    const int r = blockIdx.y;
    if (win != nullptr && r >= static_cast<int>(win[0])) return;
    const int r_row = win != nullptr ? r + static_cast<int>(win[1]) : r;
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (r >= R || c0 >= C) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const CarryLane lane = carry.lane(rl);
    Vec xo;
    xo.raw = *reinterpret_cast<const uint4*>(x + (long long)r_row * C + c0);
    const i32* rid = rows.row(rl);
    const bool live = rid[0] >= 0;
    const int cs = rows.atoms;
    const int ci = c0 % cs;
    T* state = live ? rows.piece<T>(rid, c0 / cs) : nullptr;
    const int n = carry.carried(lane);
    const int commit = carry.commit(rl, n + 1);
    const bool fold = live && folds(write_state, write_state_mask, rl) && commit > 0;
    // Run position t's input: a committed cell, a carried row or the own row.
    auto cell = [&](int t) {
        Vec v;
        if (t < 0) {
            v.raw = *reinterpret_cast<const uint4*>(state + (long long)(K + t) * cs + ci);
        } else if (t < n) {
            v.raw = *reinterpret_cast<const uint4*>(carry.carried_row<T>(lane, t, 0) + c0);
        } else {
            v = xo;
        }
        return v;
    };
    // Every cell the step reads (the own row's window) and the fold stores
    // (the window after `commit` rows) is read before anything is written,
    // so their resolutions and loads are in flight together.
    Vec h[K];
    Vec out[K];
    if (live) {
        #pragma unroll
        for (int k = 0; k < K - 1; ++k) h[k] = cell(n - (K - 1) + k);
        h[K - 1] = xo;
        if (fold) {
            #pragma unroll
            for (int k = 0; k < K; ++k) out[k] = cell(commit - K + k);
        }
    }
    if (T* dst = carry.own_row<T>(lane, 0, 0)) {
        *reinterpret_cast<uint4*>(dst + c0) = xo.raw;
    }
    if (!live) return;
    float wf[K][VEC];
    {
        const uint4* w = reinterpret_cast<const uint4*>(weight + (long long)c0 * K);
        Vec wv[K];
        #pragma unroll
        for (int t = 0; t < K; ++t) wv[t].raw = w[t];
        const T* wflat = &wv[0].e[0];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            #pragma unroll
            for (int u = 0; u < VEC; ++u) wf[k][u] = Elem<T>::to_f32(wflat[u * K + k]);
        }
    }
    float bias_v[VEC];
    {
        Vec bv;
        bv.raw = make_uint4(0u, 0u, 0u, 0u);
        if (bias != nullptr) bv.raw = *reinterpret_cast<const uint4*>(bias + c0);
        #pragma unroll
        for (int u = 0; u < VEC; ++u) bias_v[u] = bias != nullptr ? Elem<T>::to_f32(bv.e[u]) : 0.f;
    }
    // The own row's output from its window (cells n - 3 .. n).
    Vec yo;
    #pragma unroll
    for (int u = 0; u < VEC; ++u) {
        float acc = bias_v[u];
        #pragma unroll
        for (int k = 0; k < K; ++k) acc += wf[k][u] * Elem<T>::to_f32(h[k].e[u]);
        yo.e[u] = Elem<T>::from_f32(conv_out<SILU, RESIDUAL>(acc, Elem<T>::to_f32(h[K - 1].e[u])));
    }
    *reinterpret_cast<uint4*>(y + (long long)r_row * C + c0) = yo.raw;
    if (c0 >= k_off && c0 < k_off + k_len) {
        if (T* dst = carry.own_row<T>(lane, 0, 1)) {
            *reinterpret_cast<uint4*>(dst + (c0 - k_off)) = yo.raw;
        }
    }
    if (!fold) return;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        *reinterpret_cast<uint4*>(state + (long long)k * cs + ci) = out[k].raw;
    }
}

// A beam group's fold of its conv window: the window
// stored as it stands after the group's fold rows (the committed cells, then
// the rows' inputs, plane 0, through the representative lane's pages), so the
// committed point moves with the set's recurrent state. A thread a channel,
// folding the groups in turn (the folding ones lead the table; the first of no
// rows ends it); grid ceil(C / block). `span` is the window's cells,
// `(K - 1) dil + 1`, any length (folded in place).
template <class T>
__global__ void conv1d_fold(StateRows rows, int C, int span, Carry carry,
                            const GroupFold* __restrict__ folds, int groups)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int g = 0; g < groups; ++g) {
    const GroupFold f = folds[g];
    const int n = static_cast<int>(f.rows);
    if (n <= 0) break;
    const int rl = static_cast<int>(f.lane);
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) continue;
    const CarryLane cl = carry.lane(rl);
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);
    // In place, ascending: cell k takes run position n - span + k, which is
    // a committed cell only as the old cell n + k > k (n >= 1), not yet
    // written; so any span folds without a copy of the window.
    for (int k = 0; k < span; ++k) {
        const int t = n - span + k;
        T cell;
        if (t < 0) {
            cell = state[(long long)(span + t) * cs + ci];
        } else {
            u64 slot;
            u32 tok;
            carry.fold_at(cl, f.fold_off, t, slot, tok);
            cell = carry.plane_at<const T>(slot, tok, 0)[c];
        }
        state[(long long)k * cs + ci] = cell;
    }
    }
}

// The short conv with each row's own taps (Inkling 2's dynamic conv on its
// full-attention layers' keys and values): `own` holds `groups` runs of `K`
// taps a row (the rows `x` holds, laid as `weight`'s), each run added to the
// weight's taps of one of `groups` equal runs of channels; the sum lands with
// the row's input added back. `conv1d_chunked_row_tile`'s walk; its state
// commits as that kernel's does (`conv1d_state_commit`).
template <class T, bool RESIDUAL = true>
__global__ void short_conv_own_row_tile(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ own,
    int groups,
    T* __restrict__ y,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int C, int K,
    const int* commit_len,
    const int* begin_at,
    const u32* __restrict__ win,
    int lanes_stated)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int lanes = win != nullptr ? static_cast<int>(win[2]) : lanes_stated;
    if (lanes <= 0) return;
    const int total = static_cast<int>(qo_indptr[lanes]);
    const int tile0 = static_cast<int>(blockIdx.y) * CONV_TT;
    if (tile0 >= total) return;
    const int tile_end = min(tile0 + CONV_TT, total);
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    const int g = c / (C / groups);
    int r = 0;
    {
        int lo = 0, hi = lanes - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (static_cast<int>(qo_indptr[mid]) <= tile0) lo = mid; else hi = mid - 1;
        }
        r = lo;
    }
    for (; r < lanes; ++r) {
        int t0 = static_cast<int>(qo_indptr[r]);
        int Nr = static_cast<int>(qo_indptr[r + 1]) - t0;
        if (t0 >= tile_end) break;
        const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
        if (begin_at != nullptr) {
            int b = begin_at[rl];
            if (b > Nr) b = Nr;
            if (b > 0) { t0 += b; Nr -= b; }
        }
        if (commit_len != nullptr) {
            const int cl = commit_len[rl];
            if (cl < Nr) Nr = cl;
        }
        if (Nr <= 0) continue;
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const T* x_r = x + static_cast<long long>(t0 + row0) * C;
        T* y_r = y + static_cast<long long>(t0 + row0) * C;
        const T* own_r = own + static_cast<long long>(t0 + row0) * groups * K;
        const int cs = rows.atoms;
        const int ci = c % cs;
        T* state = rows.piece<T>(rid, c / cs);
        const int t_lo = max(tile0, t0) - t0;
        const int t_hi = min(tile_end, t0 + Nr) - t0;
        for (int t = t_lo; t < t_hi; ++t) {
            const T* taps = own_r + (static_cast<long long>(t) * groups + g) * K;
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k >= K) break;
                const int src_t = t - (K - 1 - k);
                const float xv = (src_t < 0)
                    ? Elem<T>::to_f32(state[(K + src_t) * cs + ci])
                    : Elem<T>::to_f32(x_r[static_cast<long long>(src_t) * C + c]);
                acc += (Elem<T>::to_f32(weight[c * K + k]) + Elem<T>::to_f32(taps[k])) * xv;
            }
            y_r[static_cast<long long>(t) * C + c] = Elem<T>::from_f32(
                RESIDUAL ? acc + Elem<T>::to_f32(x_r[static_cast<long long>(t) * C + c]) : acc);
        }
    }
}

// `conv1d_update` (a row a lane) with each row's own taps, as above.
template <class T, bool RESIDUAL = true>
__global__ void short_conv_own_update(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ own,
    int groups,
    StateRows rows,
    T* __restrict__ y,
    int R, int C, int K,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const u32* __restrict__ win)
{
    const int r = blockIdx.y;
    if (win != nullptr && r >= static_cast<int>(win[0])) return;
    const int r_row = win != nullptr ? r + static_cast<int>(win[1]) : r;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || c >= C) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    const int cs = rows.atoms;
    const int ci = c % cs;
    T* state = rows.piece<T>(rid, c / cs);
    const T* x_r = x + (long long)r_row * C;
    T* y_r = y + (long long)r_row * C;
    const T* taps = own + ((long long)r_row * groups + c / (C / groups)) * K;
    const float new_x = Elem<T>::to_f32(x_r[c]);
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= K) break;
        const float xv = (k < K - 1) ? Elem<T>::to_f32(state[(k + 1) * cs + ci]) : new_x;
        acc += (Elem<T>::to_f32(weight[c * K + k]) + Elem<T>::to_f32(taps[k])) * xv;
    }
    y_r[c] = Elem<T>::from_f32(RESIDUAL ? acc + new_x : acc);
    if (!folds(write_state, write_state_mask, rl)) return;
    for (int k = 0; k < K - 1; ++k) {
        state[k * cs + ci] = state[(k + 1) * cs + ci];
    }
    state[(K - 1) * cs + ci] = Elem<T>::from_f32(new_x);
}

}
