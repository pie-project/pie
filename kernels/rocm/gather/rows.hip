#pragma once

// Row gathers, splits and copies: pure data movement, 16 bytes at a time
// where the row allows it.

#include "prim/device.hip"
#include "linear/table.hip"
#include "include/window.h"

namespace pie::layout {

// y[n] = table[ids[n]] (an id outside the vocabulary reads row 0). One
// thread per element, or per 16 bytes when VEC. `rows_table` (a row
// table, `linear/table.hip`) names where each block of `block_rows` rows
// lies, null for the contiguous table; `hits` counts the rows read a block,
// null where nobody asks.
template <bool VEC, class T>
__device__ __forceinline__ void embed_rows(Live live, const i32* __restrict__ ids,
                                           const T* __restrict__ table, T* __restrict__ y,
                                           int hidden, int vocab, int rows, int per_row,
                                           const u64* __restrict__ rows_table, int block_rows,
                                           u32* __restrict__ hits, int fan)
{
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows) * per_row) return;
    const long long n = idx / per_row;
    // Routed ids hold `fan` routes a token.
    if (live.past<long long>(n, fan)) return;
    const long long row = n;
    const int h = static_cast<int>(idx % per_row);
    const i32 raw = ids[row];
    const int id = raw >= 0 && raw < vocab ? raw : 0;
    const T* src = ::pie::linear::table_row(table, hidden, rows_table, 1, 0, block_rows, id);
    if (hits != nullptr && h == 0) atomicAdd(&hits[id / block_rows], 1u);
    if constexpr (VEC) {
        reinterpret_cast<b128*>(y + row * hidden)[h] = reinterpret_cast<const b128*>(src)[h];
    } else {
        y[row * hidden + h] = src[h];
    }
}

template <bool VEC, class T>
__global__ void embed(const i32* __restrict__ ids, const T* __restrict__ table,
                      T* __restrict__ y, int hidden, int vocab, int rows, int per_row,
                      FireWindow win, const u64* __restrict__ rows_table, int block_rows,
                      u32* __restrict__ hits, int fan)
{
    windowed<&embed_rows<VEC, T>>(win, by_rows(ids, fan), table,
                               by_rows(y, hidden * fan), hidden,
                               vocab, rows, per_row, rows_table, block_rows, hits, fan);
}

// The token's embedding row, scaled and added into the residual stream:
//   e = table[id], ê = e·a, y += ê, ŷ = y·b
// with a and b rounded to bf16 first and every intermediate rounded where
// it lands, as the model computes it in bf16. One thread per element.
__device__ __forceinline__ float bf16_round(float v) { return to_f32(from_f32<bf16>(v)); }

__device__ __forceinline__ void embed_scale_add_rows(Live live, const i32* __restrict__ ids,
                                                     const bf16* __restrict__ table,
                                                     bf16* __restrict__ e, float a,
                                                     bf16* __restrict__ e_scaled,
                                                     bf16* __restrict__ y, float b,
                                                     bf16* __restrict__ y_scaled, int hidden,
                                                     int vocab, int rows)
{
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows) * hidden) return;
    const long long n = idx / hidden;
    if (live.past<long long>(n)) return;
    const long long row = n;
    const int h = static_cast<int>(idx % hidden);
    const i32 id = ids[row];
    const long long at = row * hidden + h;
    const bf16 ev = table[static_cast<long long>(id >= 0 && id < vocab ? id : 0) * hidden + h];
    e[at] = ev;
    const float es = bf16_round(to_f32(ev) * bf16_round(a));
    e_scaled[at] = from_f32<bf16>(es);
    const float yv = bf16_round(to_f32(y[at]) + es);
    y[at] = from_f32<bf16>(yv);
    y_scaled[at] = from_f32<bf16>(yv * bf16_round(b));
}

__global__ void embed_scale_add(const i32* __restrict__ ids, const bf16* __restrict__ table,
                                bf16* __restrict__ e, float a, bf16* __restrict__ e_scaled,
                                bf16* __restrict__ y, float b, bf16* __restrict__ y_scaled,
                                int hidden, int vocab, int rows, FireWindow win)
{
    windowed<&embed_scale_add_rows>(win, by_rows(ids, 1), table, by_rows(e, hidden), a,
                                    by_rows(e_scaled, hidden), by_rows(y, hidden), b,
                                    by_rows(y_scaled, hidden), hidden, vocab, rows);
}

// embed_scale_add whose residual is one layer's slice of a stacked row,
// [.. | layer col..col+hidden | ..], landing in its own plane.
__device__ __forceinline__ void embed_scale_add_select_rows(
    Live live, const i32* __restrict__ ids, const bf16* __restrict__ table, bf16* __restrict__ e,
    float a, bf16* __restrict__ e_scaled, const bf16* __restrict__ stacked, int stacked_width,
    int col, bf16* __restrict__ y_out, float b, bf16* __restrict__ y_scaled, int hidden, int vocab,
    int rows)
{
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows) * hidden) return;
    const long long n = idx / hidden;
    if (live.past<long long>(n)) return;
    const long long row = n;
    const int h = static_cast<int>(idx % hidden);
    const i32 id = ids[row];
    const long long at = row * hidden + h;
    const bf16 ev = table[static_cast<long long>(id >= 0 && id < vocab ? id : 0) * hidden + h];
    e[at] = ev;
    const float es = bf16_round(to_f32(ev) * bf16_round(a));
    e_scaled[at] = from_f32<bf16>(es);
    const float yv = bf16_round(to_f32(stacked[row * stacked_width + col + h]) + es);
    y_out[at] = from_f32<bf16>(yv);
    y_scaled[at] = from_f32<bf16>(yv * bf16_round(b));
}

__global__ void embed_scale_add_select(const i32* __restrict__ ids, const bf16* __restrict__ table,
                                       bf16* __restrict__ e, float a, bf16* __restrict__ e_scaled,
                                       const bf16* __restrict__ stacked, int stacked_width, int col,
                                       bf16* __restrict__ y_out, float b,
                                       bf16* __restrict__ y_scaled, int hidden, int vocab, int rows,
                                       FireWindow win)
{
    windowed<&embed_scale_add_select_rows>(win, by_rows(ids, 1), table, by_rows(e, hidden), a,
                                           by_rows(e_scaled, hidden),
                                           by_rows(stacked, stacked_width), stacked_width, col,
                                           by_rows(y_out, hidden), b, by_rows(y_scaled, hidden),
                                           hidden, vocab, rows);
}

// One rank's band of a vocabulary-sharded table: rows [offset, offset +
// local) gather, every other id lands zeros (the all-reduce after sums the
// bands). One block per row.
template <class T>
__device__ __forceinline__ void embed_vocab_shard_rows(Live live, const i32* __restrict__ ids,
                                                       const T* __restrict__ table,
                                                       T* __restrict__ y, int hidden, int local,
                                                       int offset)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const int id = ids[row] - offset;
    const bool mine = id >= 0 && id < local;
    const T* src = table + static_cast<long long>(mine ? id : 0) * hidden;
    T* dst = y + row * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) dst[h] = mine ? src[h] : from_f32<T>(0.f);
}

template <class T>
__global__ void embed_vocab_shard(const i32* __restrict__ ids, const T* __restrict__ table,
                                  T* __restrict__ y, int hidden, int local, int offset,
                                  FireWindow win)
{
    windowed<&embed_vocab_shard_rows<T>>(win, by_rows(ids, 1), table, by_rows(y, hidden), hidden,
                                      local, offset);
}

// An all-gather's rank-major landing, `world` planes of [rows, width], laid
// side by side: dst[r] = [src₀[r] | src₁[r] | ...]. One thread per element.
__global__ void gather_width_concat(const bf16* __restrict__ src, bf16* __restrict__ dst, int rows, int width,
                                    int world) {
    const long long wide = static_cast<long long>(width) * world;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows) * wide) return;
    const long long r = idx / wide;
    const long long c = idx - r * wide;
    const long long k = c / width;
    dst[idx] = src[(k * rows + r) * width + (c - k * width)];
}

// A fused projection row [q | k | v] into its three planes. Grid: (rows,
// blocks striding the wider of q and kv).
__device__ __forceinline__ void split_qkv_rows(Live live, const bf16* __restrict__ src,
                                               bf16* __restrict__ q, bf16* __restrict__ k,
                                               bf16* __restrict__ v, i32 q_dim, i32 kv_dim, u32 fan)
{
    if (live.past<long long>(blockIdx.x, fan)) return;
    const long long row = blockIdx.x;
    const bf16* s = src + row * (q_dim + 2 * kv_dim);
    const int first = blockIdx.y * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.y;
    for (int j = first; j < q_dim; j += stride) q[row * q_dim + j] = s[j];
    for (int j = first; j < kv_dim; j += stride) {
        k[row * kv_dim + j] = s[q_dim + j];
        v[row * kv_dim + j] = s[q_dim + kv_dim + j];
    }
}

__global__ void split_qkv(const bf16* __restrict__ src, bf16* __restrict__ q, bf16* __restrict__ k,
                          bf16* __restrict__ v, i32 q_dim, i32 kv_dim, u32 fan, FireWindow win)
{
    windowed<&split_qkv_rows>(win, by_rows(src, (q_dim + 2 * kv_dim) * fan),
                              by_rows(q, q_dim * fan), by_rows(k, kv_dim * fan),
                              by_rows(v, kv_dim * fan), q_dim, kv_dim, fan);
}

// A packed row of q, k and v heads (q and k `qk` wide, v `vw`) into heads
// `d` wide, zero past their widths, 16 bytes a thread.
__device__ __forceinline__ void split_qkv_padded_rows(Live live, const bf16* __restrict__ src,
                                                      bf16* __restrict__ q_out,
                                                      bf16* __restrict__ k_out,
                                                      bf16* __restrict__ v_out, i32 q_heads,
                                                      i32 kv_heads, i32 qk, i32 vw, i32 d)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const int d8 = d / 8;
    const uint4* s = reinterpret_cast<const uint4*>(src) + row * ((q_heads * qk + kv_heads * (qk + vw)) / 8);
    const int out8 = (q_heads + 2 * kv_heads) * d8;
    const int stride = blockDim.x * gridDim.y;
    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < out8; j += stride) {
        int h = j / d8;
        const int c = j - h * d8;
        uint4* dst;
        int base8, width;
        if (h < q_heads) {
            dst = reinterpret_cast<uint4*>(q_out) + row * q_heads * d8;
            base8 = h * qk / 8;
            width = qk;
        } else if (h < q_heads + kv_heads) {
            h -= q_heads;
            dst = reinterpret_cast<uint4*>(k_out) + row * kv_heads * d8;
            base8 = (q_heads * qk + h * qk) / 8;
            width = qk;
        } else {
            h -= q_heads + kv_heads;
            dst = reinterpret_cast<uint4*>(v_out) + row * kv_heads * d8;
            base8 = (q_heads * qk + kv_heads * qk + h * vw) / 8;
            width = vw;
        }
        dst[h * d8 + c] = c * 8 < width ? s[base8 + c] : make_uint4(0, 0, 0, 0);
    }
}

__global__ void split_qkv_padded(const bf16* __restrict__ src, bf16* __restrict__ q_out,
                                 bf16* __restrict__ k_out, bf16* __restrict__ v_out, i32 q_heads,
                                 i32 kv_heads, i32 qk, i32 vw, i32 d, FireWindow win)
{
    windowed<&split_qkv_padded_rows>(win, by_rows(src, q_heads * qk + kv_heads * (qk + vw)),
                                     by_rows(q_out, q_heads * d), by_rows(k_out, kv_heads * d),
                                     by_rows(v_out, kv_heads * d), q_heads, kv_heads, qk, vw, d);
}

// out[n] = table[n][offset .. offset + width]: one layer's slice of a
// stacked row. One block per row.
template <class T>
__device__ __forceinline__ void select_rows(Live live, const T* __restrict__ table,
                                            T* __restrict__ out, int stride, int offset, int width)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const T* src = table + row * stride + offset;
    T* dst = out + row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

template <class T>
__global__ void select(const T* __restrict__ table, T* __restrict__ out, int stride, int offset,
                       int width, FireWindow win)
{
    windowed<&select_rows<T>>(win, by_rows(table, stride), by_rows(out, width), stride, offset,
                              width);
}

// A packed row of heads [q₀ g₀ | q₁ g₁ | ...] (each head_dim wide) into q
// and gate. Grid: (rows, heads).
__device__ __forceinline__ void split_q_gate_rows(Live live, const bf16* __restrict__ packed,
                                                  bf16* __restrict__ q, bf16* __restrict__ gate,
                                                  int rows, int heads, int head_dim)
{
    if (static_cast<int>(blockIdx.x) >= rows || live.past<long long>(blockIdx.x)) return;
    const long long head = static_cast<long long>(blockIdx.x) * heads + blockIdx.y;
    const bf16* src = packed + head * 2 * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        q[head * head_dim + i] = src[i];
        gate[head * head_dim + i] = src[head_dim + i];
    }
}

__global__ void split_q_gate(const bf16* __restrict__ packed, bf16* __restrict__ q,
                             bf16* __restrict__ gate, int rows, int heads, int head_dim,
                             FireWindow win)
{
    windowed<&split_q_gate_rows>(win, by_rows(packed, 2 * heads * head_dim),
                                 by_rows(q, heads * head_dim), by_rows(gate, heads * head_dim),
                                 rows, heads, head_dim);
}

// A row [left | right] into its two halves. Grid: (rows, ⌈width / 8·block⌉);
// each thread moves 8 elements, as one 16-byte access when both halves and
// all three planes allow it.
template <class T>
__device__ __forceinline__ void split_rows_rows(Live live, const T* __restrict__ src,
                                                T* __restrict__ left, T* __restrict__ right,
                                                int left_dim, int right_dim, u32 fan)
{
    if (live.past<long long>(blockIdx.x, fan)) return;
    const long long row = blockIdx.x;
    const int total = left_dim + right_dim;
    const int i = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (i >= total) return;
    const T* s = src + row * total;
    T* l = left + row * left_dim;
    T* r = right + row * right_dim;
    const bool packed = sizeof(T) == 2 && left_dim % 8 == 0 && right_dim % 8 == 0 &&
                        aligned16(s) && aligned16(l) && aligned16(r);
    if (packed) {
        const b128 v = *reinterpret_cast<const b128*>(s + i);
        *reinterpret_cast<b128*>(i < left_dim ? l + i : r + (i - left_dim)) = v;
        return;
    }
    for (int j = i; j < min(i + 8, total); ++j) {
        if (j < left_dim) {
            l[j] = s[j];
        } else {
            r[j - left_dim] = s[j];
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

// tight[n] = wide[index[n]], `units` U a row, a block a row, `fan` of them a row
// of the window. Past the live rows nothing wrote `index`, and none is read.
template <class U>
__device__ __forceinline__ void gather_rows_rows(Live live, const U* __restrict__ wide,
                                                 U* __restrict__ tight,
                                                 const i32* __restrict__ index, int units, int fan)
{
    const long long n = blockIdx.x;
    if (live.past<long long>(n, fan)) return;
    const U* src = wide + static_cast<long long>(index[n]) * units;
    U* dst = tight + n * units;
    for (int i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

template <class U>
__global__ void gather_rows(const U* __restrict__ wide, U* __restrict__ tight,
                            const i32* __restrict__ index, int units, int fan, FireWindow win)
{
    windowed<&gather_rows_rows<U>>(win, wide, by_rows(tight, units * fan), by_rows(index, fan),
                                   units, fan);
}

// wide[index[n]] = tight[n], `units` U per row. One block per row.
template <class U>
__global__ void scatter_rows(const U* __restrict__ tight, U* __restrict__ wide,
                             const i32* __restrict__ index, int units) {
    const U* src = tight + static_cast<long long>(blockIdx.x) * units;
    U* dst = wide + static_cast<long long>(index[blockIdx.x]) * units;
    for (int i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

// o[n] = x[perm[n]], `units` U per row. One block per row.
template <class U>
__device__ __forceinline__ void pack_rows_rows(Live live, const U* __restrict__ x,
                                               const i32* __restrict__ perm, U* __restrict__ o,
                                               int units)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const U* src = x + static_cast<long long>(perm[row]) * units;
    U* dst = o + row * units;
    for (int i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

template <class U>
__global__ void pack_rows(const U* __restrict__ x, const i32* __restrict__ perm, U* __restrict__ o,
                          int units, FireWindow win)
{
    windowed<&pack_rows_rows<U>>(win, x, by_rows(perm, 1), by_rows(o, units), units);
}

// o[perm[n]] = x[n], `units` U per row: pack_rows undone. One block per row.
template <class U>
__device__ __forceinline__ void unpack_rows_rows(Live live, const U* __restrict__ x,
                                                 const i32* __restrict__ perm, U* __restrict__ o,
                                                 int units)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const U* src = x + row * units;
    U* dst = o + static_cast<long long>(perm[row]) * units;
    for (int i = threadIdx.x; i < units; i += blockDim.x) dst[i] = src[i];
}

template <class U>
__global__ void unpack_rows(const U* __restrict__ x, const i32* __restrict__ perm,
                            U* __restrict__ o, int units, FireWindow win)
{
    windowed<&unpack_rows_rows<U>>(win, by_rows(x, units), by_rows(perm, 1), o, units);
}

}  // namespace pie::layout

namespace pie::layout {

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
        *reinterpret_cast<b128*>(out + r * stride + at + c * 16) =
            *reinterpret_cast<const b128*>(x + r * width + c * 16);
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

// Permutes up to 4 static trailing dimensions within each row.
template <class T>
__device__ __forceinline__ void transpose_row_rows(Live live, const T* __restrict__ x,
                                                   T* __restrict__ y, int width, int d0, int d1,
                                                   int d2, int d3, int s0, int s1, int s2, int s3)
{
    if (live.past<long long>(blockIdx.x)) return;
    const long long row = blockIdx.x;
    const T* src = x + row * width;
    T* dst = y + row * width;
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

}  // namespace pie::layout
