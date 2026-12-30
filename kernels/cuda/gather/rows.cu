#include <cstdint>
#include "prim/device.cuh"
#include "window.cuh"

namespace pie::gather {

template <class T>
using Elem = ::pie::Elem<T>;

template <class T>
__global__ void gather_width_concat(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int rows, int width, int world)
{
    const long long wide = static_cast<long long>(width) * world;
    const long long total = static_cast<long long>(rows) * wide;
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const long long r = idx / wide;
    const long long c = idx - r * wide;
    const long long k = c / width;
    const long long w = c - k * width;
    dst[idx] = src[(k * rows + r) * width + w];
}

template <class T>
__device__ __forceinline__ void split_q_gate_rows(Live live, const T* __restrict__ packed,
                                                  T* __restrict__ q_out, T* __restrict__ gate_out,
                                                  int N, int num_heads, int head_dim)
{
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    if (n >= N || h >= num_heads) return;

    if (live.past<int>(n)) return;

    const int twod = 2 * head_dim;
    const T* row = packed + ((long long)n * num_heads + h) * twod;
    T* q_row     = q_out   + ((long long)n * num_heads + h) * head_dim;
    T* gate_row  = gate_out + ((long long)n * num_heads + h) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        q_row[i]    = row[i];
        gate_row[i] = row[head_dim + i];
    }
}

template <class T>
__global__ void split_q_gate(const T* __restrict__ packed, T* __restrict__ q_out,
                             T* __restrict__ gate_out, int N, int num_heads, int head_dim,
                             FireWindow win)
{
    windowed<&split_q_gate_rows<T>>(win, by_rows(packed, 2 * num_heads * head_dim),
                                    by_rows(q_out, num_heads * head_dim),
                                    by_rows(gate_out, num_heads * head_dim), N, num_heads,
                                    head_dim);
}

// `split_q_gate` 16 bytes a lane: a thread moves one eight-element run of
// q and the matching run of the gate; `runs` is `head_dim / 8`.
template <class T>
__device__ __forceinline__ void split_q_gate_vec8_rows(Live live, const T* __restrict__ packed,
                                                       T* __restrict__ q_out,
                                                       T* __restrict__ gate_out, long long total,
                                                       int num_heads, int runs)
{
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long unit = i / runs;
    const int c = static_cast<int>(i - unit * runs);
    if (live.past<long long>(unit, num_heads)) return;
    const long long head_dim = static_cast<long long>(runs) * 8;
    const T* row = packed + unit * 2 * head_dim + c * 8;
    *reinterpret_cast<uint4*>(q_out + unit * head_dim + c * 8) = *reinterpret_cast<const uint4*>(row);
    *reinterpret_cast<uint4*>(gate_out + unit * head_dim + c * 8) =
        *reinterpret_cast<const uint4*>(row + head_dim);
}

template <class T>
__global__ void split_q_gate_vec8(const T* __restrict__ packed, T* __restrict__ q_out,
                                  T* __restrict__ gate_out, long long total, int num_heads,
                                  int runs, FireWindow win)
{
    windowed<&split_q_gate_vec8_rows<T>>(win, by_rows(packed, 16 * num_heads * runs),
                                         by_rows(q_out, 8 * num_heads * runs),
                                         by_rows(gate_out, 8 * num_heads * runs), total, num_heads,
                                         runs);
}

// The splits below land planes a token takes `fan` rows of (`TokensTimes(k)`;
// 1 otherwise).
template <class T>
__device__ __forceinline__ void split_rows_rows(Live live, const T* __restrict__ src,
                                                T* __restrict__ left, T* __restrict__ right,
                                                int left_dim, int right_dim, u32 fan)
{
    const int n = blockIdx.x;

    if (live.past<int>(n, fan)) return;

    const int total = left_dim + right_dim;
    const T* row = src + (long long)n * total;
    T* l = left + (long long)n * left_dim;
    T* r = right + (long long)n * right_dim;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (i < left_dim) {
            l[i] = row[i];
        } else {
            r[i - left_dim] = row[i];
        }
    }
}

template <class T>
__global__ void split_rows(const T* __restrict__ src, T* __restrict__ left, T* __restrict__ right,
                           int left_dim, int right_dim, u32 fan, FireWindow win)
{
    windowed<&split_rows_rows<T>>(win, by_rows(src, (left_dim + right_dim) * fan),
                                  by_rows(left, left_dim * fan), by_rows(right, right_dim * fan),
                                  left_dim, right_dim, fan);
}

template <class T>
__device__ __forceinline__ void split_rows_vec8_rows(Live live, const T* __restrict__ src,
                                                     T* __restrict__ left, T* __restrict__ right,
                                                     int left_dim, int right_dim, u32 fan)
{
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    constexpr int VEC = 8;

    const int n = blockIdx.x;
    if (live.past<int>(n, fan)) return;

    const int total = left_dim + right_dim;
    const int i = (blockIdx.y * blockDim.x + threadIdx.x) * VEC;
    if (i >= total) return;
    const uint4 v = *reinterpret_cast<const uint4*>(src + (long long)n * total + i);
    if (i < left_dim) {
        *reinterpret_cast<uint4*>(left + (long long)n * left_dim + i) = v;
    } else {
        *reinterpret_cast<uint4*>(right + (long long)n * right_dim + (i - left_dim)) = v;
    }
}

template <class T>
__global__ void split_rows_vec8(const T* __restrict__ src, T* __restrict__ left,
                                T* __restrict__ right, int left_dim, int right_dim, u32 fan,
                                FireWindow win)
{
    windowed<&split_rows_vec8_rows<T>>(win, by_rows(src, (left_dim + right_dim) * fan),
                                       by_rows(left, left_dim * fan),
                                       by_rows(right, right_dim * fan), left_dim, right_dim, fan);
}

template <class T>
__device__ __forceinline__ void select_rows(Live live, const T* __restrict__ table,
                                            T* __restrict__ out, int stride, int offset, int width)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const T* src = table + (long long)n * stride + offset;
    T* dst = out + (long long)n * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = src[i];
    }
}

template <class T>
__global__ void select(const T* __restrict__ table, T* __restrict__ out, int stride, int offset,
                       int width, FireWindow win)
{
    windowed<&select_rows<T>>(win, by_rows(table, stride), by_rows(out, width), stride, offset,
                              width);
}

template <class T>
__device__ __forceinline__ void split_qkv_rows(Live live, const T* __restrict__ src,
                                               T* __restrict__ q_out, T* __restrict__ k_out,
                                               T* __restrict__ v_out, i32 q_dim, i32 kv_dim,
                                               u32 fan)
{
    const int n = static_cast<int>(blockIdx.x);

    if (live.past<int>(n, fan)) return;

    const int stride = q_dim + 2 * kv_dim;
    const T* src_row = src + static_cast<long long>(n) * stride;

    for (int j = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x); j < q_dim;
         j += static_cast<int>(blockDim.x * gridDim.y)) {
        q_out[static_cast<long long>(n) * q_dim + j] = src_row[j];
    }

    for (int j = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x); j < kv_dim;
         j += static_cast<int>(blockDim.x * gridDim.y)) {
        k_out[static_cast<long long>(n) * kv_dim + j] = src_row[q_dim + j];
    }

    for (int j = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x); j < kv_dim;
         j += static_cast<int>(blockDim.x * gridDim.y)) {
        v_out[static_cast<long long>(n) * kv_dim + j] = src_row[q_dim + kv_dim + j];
    }
}

template <class T>
__global__ void split_qkv(const T* __restrict__ src, T* __restrict__ q_out, T* __restrict__ k_out,
                          T* __restrict__ v_out, i32 q_dim, i32 kv_dim, u32 fan, FireWindow win)
{
    windowed<&split_qkv_rows<T>>(win, by_rows(src, (q_dim + 2 * kv_dim) * fan),
                                 by_rows(q_out, q_dim * fan), by_rows(k_out, kv_dim * fan),
                                 by_rows(v_out, kv_dim * fan), q_dim, kv_dim, fan);
}

// split_qkv eight columns a thread: q_dim and kv_dim are multiples of 8 and
// every plane 16-byte aligned, so each run is one 16-byte load and store.
template <class T>
__device__ __forceinline__ void split_qkv_vec8_rows(Live live, const T* __restrict__ src,
                                                    T* __restrict__ q_out, T* __restrict__ k_out,
                                                    T* __restrict__ v_out, i32 q_dim, i32 kv_dim,
                                                    u32 fan)
{
    static_assert(sizeof(T) == 2, "eight columns are one 16-byte run");
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n, fan)) return;

    const int q8 = q_dim / 8;
    const int kv8 = kv_dim / 8;
    const uint4* src_row =
        reinterpret_cast<const uint4*>(src) + static_cast<long long>(n) * (q8 + 2 * kv8);
    uint4* q_row = reinterpret_cast<uint4*>(q_out) + static_cast<long long>(n) * q8;
    uint4* k_row = reinterpret_cast<uint4*>(k_out) + static_cast<long long>(n) * kv8;
    uint4* v_row = reinterpret_cast<uint4*>(v_out) + static_cast<long long>(n) * kv8;
    const int step = static_cast<int>(blockDim.x * gridDim.y);
    const int first = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
    for (int j = first; j < q8; j += step) q_row[j] = src_row[j];
    for (int j = first; j < kv8; j += step) k_row[j] = src_row[q8 + j];
    for (int j = first; j < kv8; j += step) v_row[j] = src_row[q8 + kv8 + j];
}

template <class T>
__global__ void split_qkv_vec8(const T* __restrict__ src, T* __restrict__ q_out,
                               T* __restrict__ k_out, T* __restrict__ v_out, i32 q_dim, i32 kv_dim,
                               u32 fan, FireWindow win)
{
    windowed<&split_qkv_vec8_rows<T>>(win, by_rows(src, (q_dim + 2 * kv_dim) * fan),
                                      by_rows(q_out, q_dim * fan), by_rows(k_out, kv_dim * fan),
                                      by_rows(v_out, kv_dim * fan), q_dim, kv_dim, fan);
}

// `split_qkv_vec8` from heads narrower than the cut's: q and k heads `qk`
// columns wide in the packed row, v heads `vw`, each landing `d` wide and
// zero past its width (all whole 16-byte runs).
__device__ __forceinline__ void split_qkv_padded_vec8_rows(Live live, const bf16* __restrict__ src,
                                                           bf16* __restrict__ q_out,
                                                           bf16* __restrict__ k_out,
                                                           bf16* __restrict__ v_out, i32 q_heads,
                                                           i32 kv_heads, i32 qk, i32 vw, i32 d)
{
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n)) return;
    const int d8 = d / 8;
    const int stride8 = (q_heads * qk + kv_heads * (qk + vw)) / 8;
    const uint4* src_row = reinterpret_cast<const uint4*>(src) + static_cast<long long>(n) * stride8;
    const int out8 = (q_heads + 2 * kv_heads) * d8;
    const int step = static_cast<int>(blockDim.x * gridDim.y);
    for (int j = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x); j < out8; j += step) {
        int h = j / d8;
        const int c = j - h * d8;
        uint4* dst;
        int base8, width;
        if (h < q_heads) {
            dst = reinterpret_cast<uint4*>(q_out) + static_cast<long long>(n) * q_heads * d8;
            base8 = h * qk / 8;
            width = qk;
        } else if (h < q_heads + kv_heads) {
            h -= q_heads;
            dst = reinterpret_cast<uint4*>(k_out) + static_cast<long long>(n) * kv_heads * d8;
            base8 = (q_heads * qk + h * qk) / 8;
            width = qk;
        } else {
            h -= q_heads + kv_heads;
            dst = reinterpret_cast<uint4*>(v_out) + static_cast<long long>(n) * kv_heads * d8;
            base8 = (q_heads * qk + kv_heads * qk + h * vw) / 8;
            width = vw;
        }
        dst[h * d8 + c] = c * 8 < width ? src_row[base8 + c] : make_uint4(0, 0, 0, 0);
    }
}

__global__ void split_qkv_padded_vec8(const bf16* __restrict__ src, bf16* __restrict__ q_out,
                                      bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                      i32 q_heads, i32 kv_heads, i32 qk, i32 vw, i32 d,
                                      FireWindow win)
{
    windowed<&split_qkv_padded_vec8_rows>(win, by_rows(src, q_heads * qk + kv_heads * (qk + vw)),
                                          by_rows(q_out, q_heads * d), by_rows(k_out, kv_heads * d),
                                          by_rows(v_out, kv_heads * d), q_heads, kv_heads, qk, vw,
                                          d);
}

// tight[n] = wide[index[n]], `units` U a row, a block a row, `fan` of them a row
// of the window. Past the live rows nothing wrote `index`, and none is read.
template <class U>
__device__ __forceinline__ void gather_rows_rows(Live live, const U* __restrict__ wide,
                                                 U* __restrict__ tight,
                                                 const i32* __restrict__ index, int units, int fan)
{
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n, fan)) return;
    const U* src = wide + static_cast<long long>(index[n]) * units;
    U* dst = tight + static_cast<long long>(n) * units;
    for (int i = static_cast<int>(threadIdx.x); i < units;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

template <class U>
__global__ void gather_rows(const U* __restrict__ wide, U* __restrict__ tight,
                            const i32* __restrict__ index, int units, int fan, FireWindow win)
{
    windowed<&gather_rows_rows<U>>(win, wide, by_rows(tight, units * fan), by_rows(index, fan),
                                   units, fan);
}

template <class U>
__global__ void scatter_rows(
    const U* __restrict__ tight,
    U* __restrict__ wide,
    const i32* __restrict__ index,
    int units)
{
    const int n = static_cast<int>(blockIdx.x);
    const U* src = tight + static_cast<long long>(n) * units;
    U* dst = wide + static_cast<long long>(index[n]) * units;
    for (int i = static_cast<int>(threadIdx.x); i < units;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}


template <class U>
__device__ __forceinline__ void pack_rows_rows(Live live, const U* __restrict__ x,
                                               const i32* __restrict__ perm, U* __restrict__ o,
                                               int units)
{
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n)) return;
    const U* src = x + static_cast<long long>(perm[n]) * units;
    U* dst = o + static_cast<long long>(n) * units;
    for (int i = static_cast<int>(threadIdx.x); i < units;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

template <class U>
__global__ void pack_rows(const U* __restrict__ x, const i32* __restrict__ perm, U* __restrict__ o,
                          int units, FireWindow win)
{
    windowed<&pack_rows_rows<U>>(win, x, by_rows(perm, 1), by_rows(o, units), units);
}

template <class U>
__device__ __forceinline__ void unpack_rows_rows(Live live, const U* __restrict__ x,
                                                 const i32* __restrict__ perm, U* __restrict__ o,
                                                 int units)
{
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n)) return;
    const U* src = x + static_cast<long long>(n) * units;
    U* dst = o + static_cast<long long>(perm[n]) * units;
    for (int i = static_cast<int>(threadIdx.x); i < units;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

template <class U>
__global__ void unpack_rows(const U* __restrict__ x, const i32* __restrict__ perm,
                            U* __restrict__ o, int units, FireWindow win)
{
    windowed<&unpack_rows_rows<U>>(win, by_rows(x, units), by_rows(perm, 1), o, units);
}

// One input of a column concat: its rows' `width` bytes into `out`'s rows
// at byte `at` of each (`stride` bytes a row), 16 bytes a thread where the
// widths allow, else a byte. `fan` the rows a stated row takes.
__device__ __forceinline__ void concat_cols_rows(Live live, const unsigned char* __restrict__ x,
                                                 unsigned char* __restrict__ out, int rows,
                                                 int width, int stride, int at, int wide, int fan) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long per = wide ? width / 16 : width;
    if (i >= rows * per || live.past<long long>(i, per * fan)) return;
    const long long r = i / per;
    const int c = static_cast<int>(i % per);
    if (wide) {
        *reinterpret_cast<uint4*>(out + r * stride + at + c * 16) =
            *reinterpret_cast<const uint4*>(x + r * width + c * 16);
    } else {
        out[r * stride + at + c] = x[r * width + c];
    }
}

__global__ void concat_cols(const unsigned char* __restrict__ x, unsigned char* __restrict__ out,
                            int rows, int width, int stride, int at, int wide, int fan,
                            FireWindow win) {
    windowed<&concat_cols_rows>(win, by_rows(x, width * fan),
                                by_rows(out, stride * fan), rows,
                                width, stride, at, wide, fan);
}

template <class U>
__device__ __forceinline__ void scatter_live_rows_rows(Live live, const U* __restrict__ tight,
                                                       U* __restrict__ wide,
                                                       const i32* __restrict__ index, int units)
{
    const int n = static_cast<int>(blockIdx.x);

    if (live.past<int>(n)) return;

    const i32 at = index[n];
    if (at < 0) return;

    const U* src = tight + static_cast<long long>(n) * units;
    U* dst = wide + static_cast<long long>(at) * units;
    for (int i = static_cast<int>(threadIdx.x); i < units;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

template <class U>
__global__ void scatter_live_rows(const U* __restrict__ tight, U* __restrict__ wide,
                                  const i32* __restrict__ index, int units, FireWindow win)
{
    windowed<&scatter_live_rows_rows<U>>(win, by_rows(tight, units), wide, by_rows(index, 1),
                                         units);
}

template <class T>
__global__ void pool_rows(
    const T* __restrict__ x,
    T* __restrict__ y,
    int width,
    int block)
{
    const int out = blockIdx.x;
    const long long base = static_cast<long long>(out) * block * width;

    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < block; ++r) {
            acc += Elem<T>::to_f32(x[base + static_cast<long long>(r) * width + i]);
        }
        y[static_cast<long long>(out) * width + i] =
            Elem<T>::from_f32(acc / static_cast<float>(block));
    }
}


// One f32 row a lane of `x`'s rows, those `bounds` states for its seat
// (`[first, end)`): the first (pooling 0), the last (1) or the mean (2);
// zeros for a lane of none and past the `seats` it states. A
// lane whose bounds fall outside `x`'s rows reads NaN, not a pool of what
// is left of them: such bounds count rows `x` is not bound from.
// Block = lane, threads stride the columns.
template <class T>
__global__ void segment_pool(
    const T* __restrict__ x,
    const int* __restrict__ bounds,
    float* __restrict__ y,
    int width,
    int x_rows,
    int seats,
    int pooling)
{
    const int lane = static_cast<int>(blockIdx.x);
    float* o = y + static_cast<long long>(lane) * width;
    int lo = 0;
    int hi = 0;
    bool outside = false;
    if (lane < seats) {
        lo = bounds[2 * lane];
        hi = bounds[2 * lane + 1];
        outside = lo < 0 || hi < lo || hi > x_rows;
    }
    for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
        float v = 0.f;
        if (outside) {
            v = __int_as_float(0x7fc00000);
        } else if (hi > lo) {
            if (pooling == 0) {
                v = Elem<T>::to_f32(x[static_cast<long long>(lo) * width + c]);
            } else if (pooling == 1) {
                v = Elem<T>::to_f32(x[static_cast<long long>(hi - 1) * width + c]);
            } else {
                for (int r = lo; r < hi; ++r) {
                    v += Elem<T>::to_f32(x[static_cast<long long>(r) * width + c]);
                }
                v /= static_cast<float>(hi - lo);
            }
        }
        o[c] = v;
    }
}

template <class T>
__global__ void merge_rows(
    const T* __restrict__ x,
    T* __restrict__ y,
    int width,
    int block)
{
    const int out = blockIdx.x;
    const long long units = static_cast<long long>(block) * width;
    const T* src = x + static_cast<long long>(out) * units;
    T* dst = y + static_cast<long long>(out) * units;

    for (long long i = threadIdx.x; i < units; i += blockDim.x) {
        dst[i] = src[i];
    }
}

template <class T>
__device__ __forceinline__ void transpose_row_rows(Live live, const T* __restrict__ x,
                                                   T* __restrict__ y, int width, int d0, int d1,
                                                   int d2, int d3, int s0, int s1, int s2, int s3)
{
    const int n = static_cast<int>(blockIdx.x);
    if (live.past<int>(n)) return;
    const T* src = x + static_cast<long long>(n) * width;
    T* dst = y + static_cast<long long>(n) * width;
    for (int i = static_cast<int>(threadIdx.x); i < width; i += static_cast<int>(blockDim.x)) {
        int rem = i;
        const int i3 = rem % d3; rem /= d3;
        const int i2 = rem % d2; rem /= d2;
        const int i1 = rem % d1; rem /= d1;
        const int i0 = rem % d0;
        const int src_i = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3;
        dst[i] = src[src_i];
    }
}

template <class T>
__global__ void transpose_row(const T* __restrict__ x, T* __restrict__ y, int width, int d0, int d1,
                              int d2, int d3, int s0, int s1, int s2, int s3, FireWindow win)
{
    windowed<&transpose_row_rows<T>>(win, by_rows(x, width), by_rows(y, width), width, d0, d1, d2,
                                     d3, s0, s1, s2, s3);
}

template <class T>
__device__ __forceinline__ void split_heads_rows(Live live, const T* __restrict__ src,
                                                 T* __restrict__ left, T* __restrict__ right,
                                                 int rows, int heads, int left_dim, int right_dim)
{
    const int per = left_dim + right_dim;
    const long long total = static_cast<long long>(rows) * heads * per;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = static_cast<int>(i % per);
    const long long hn = i / per;
    const int h = static_cast<int>(hn % heads);
    const long long n = hn / heads;
    if (live.past<long long>(n)) return;
    const long long head = n * heads + h;
    const T v = src[head * per + d];
    if (d < left_dim) {
        left[head * left_dim + d] = v;
    } else {
        right[head * right_dim + (d - left_dim)] = v;
    }
}

template <class T>
__global__ void split_heads(const T* __restrict__ src, T* __restrict__ left, T* __restrict__ right,
                            int rows, int heads, int left_dim, int right_dim, FireWindow win)
{
    windowed<&split_heads_rows<T>>(win, by_rows(src, heads * (left_dim + right_dim)),
                                   by_rows(left, heads * left_dim),
                                   by_rows(right, heads * right_dim), rows, heads, left_dim,
                                   right_dim);
}

template <class T>
__device__ __forceinline__ void split_heads_vec8_rows(Live live, const T* __restrict__ src,
                                                      T* __restrict__ left, T* __restrict__ right,
                                                      int rows, int heads, int left_dim,
                                                      int right_dim)
{
    static_assert(sizeof(T) == 2, "eight columns are one 16-byte run");
    pdl_wait();
    pdl_launch();
    const int per = (left_dim + right_dim) / 8;
    const long long total = static_cast<long long>(rows) * heads * per;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = static_cast<int>(i % per) * 8;
    const long long hn = i / per;
    const int h = static_cast<int>(hn % heads);
    const long long n = hn / heads;
    if (live.past<long long>(n)) return;
    const long long head = n * heads + h;
    const uint4 v = *reinterpret_cast<const uint4*>(src + head * (left_dim + right_dim) + d);
    if (d < left_dim) {
        *reinterpret_cast<uint4*>(left + head * left_dim + d) = v;
    } else {
        *reinterpret_cast<uint4*>(right + head * right_dim + (d - left_dim)) = v;
    }
}

template <class T>
__global__ void split_heads_vec8(const T* __restrict__ src, T* __restrict__ left,
                                 T* __restrict__ right, int rows, int heads, int left_dim,
                                 int right_dim, FireWindow win)
{
    windowed<&split_heads_vec8_rows<T>>(win, by_rows(src, heads * (left_dim + right_dim)),
                                        by_rows(left, heads * left_dim),
                                        by_rows(right, heads * right_dim), rows, heads, left_dim,
                                        right_dim);
}

template <class T>
__device__ __forceinline__ void concat_repeat_rows(Live live, const T* __restrict__ x,
                                                   T* __restrict__ y, int rows, int fan, int width)
{
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(rows) * width;
    if (i >= total) return;
    const int r = static_cast<int>(i / width);
    const int c = static_cast<int>(i - static_cast<long long>(r) * width);
    if (live.past<int>(r)) return;
    const long long row = r;
    const T v = x[row * width + c];
    T* out = y + row * fan * width + c;
    for (int k = 0; k < fan; ++k) {
        out[static_cast<long long>(k) * width] = v;
    }
}

template <class T>
__global__ void concat_repeat(const T* __restrict__ x, T* __restrict__ y, int rows, int fan,
                              int width, FireWindow win)
{
    windowed<&concat_repeat_rows<T>>(win, by_rows(x, width), by_rows(y, fan * width), rows, fan,
                                     width);
}

}
