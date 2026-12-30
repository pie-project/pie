#include "prim/device.cuh"
#include "linear/moe/table.cuh"
#include "window.cuh"

namespace pie::gather {

template <class T>
using Elem = ::pie::Elem<T>;

template <bool VEC, class T>
__device__ __forceinline__ void embed_rows(Live live, const i32* __restrict__ token_ids,
                                           const T* __restrict__ weight, T* __restrict__ y,
                                           int hidden, int vocab, int num_tokens, int per_row,
                                           const u64* __restrict__ rows_table, int block_rows,
                                           u32* __restrict__ hits, int fan)
{
    // `rows_table` (a row table, `linear/moe/table.cuh`) names where each
    // block of `block_rows` rows lies, null for the contiguous table; `hits`
    // counts the rows read a block, null where nobody asks. A token's `fan`
    // ids (`[tokens, fan]`) land `fan` rows.
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_tokens * per_row) return;
    const int n = idx / per_row;
    const int h = idx % per_row;

    if (live.past<int>(n, fan)) return;

    const i32 tid_raw = token_ids[n];
    const int tid = (tid_raw >= 0 && tid_raw < vocab) ? tid_raw : 0;
    const T* row = ::pie::linear::table_row(weight, hidden, rows_table, 1, 0, block_rows, tid);
    T* out = y + static_cast<long long>(n) * hidden;
    if (hits != nullptr && h == 0) atomicAdd(&hits[tid / block_rows], 1u);

    if constexpr (VEC) {
        reinterpret_cast<float4*>(out)[h] =
            reinterpret_cast<const float4*>(row)[h];
    } else {
        out[h] = row[h];
    }
}

template <bool VEC, class T>
__global__ void embed(const i32* __restrict__ token_ids, const T* __restrict__ weight,
                      T* __restrict__ y, int hidden, int vocab, int num_tokens, int per_row,
                      FireWindow win, const u64* __restrict__ rows_table, int block_rows,
                      u32* __restrict__ hits, int fan)
{
    windowed<&embed_rows<VEC, T>>(win, by_rows(token_ids, fan), weight, by_rows(y, hidden * fan),
                               hidden, vocab, num_tokens, per_row, rows_table, block_rows, hits,
                               fan);
}

// A PTQ1_0 table's rows (`g128_t3_f16_n`: 28-byte blocks of 128 ternary
// weights, their fp16 scale inline), each weight decoded as it lands: a
// block of the grid's `y` dimension a 128-wide block of the row.
__device__ __forceinline__ void embed_ptq1_0_rows(Live live, const i32* __restrict__ token_ids,
                                                  const u8* __restrict__ weight,
                                                  bf16* __restrict__ y, int hidden, int vocab)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int e = threadIdx.x;
    const int g = blockIdx.y;

    const i32 tid_raw = token_ids[n];
    const int tid = (tid_raw >= 0 && tid_raw < vocab) ? tid_raw : 0;
    const u8* blk = weight + static_cast<long long>(tid) * (hidden / 128) * 28
                    + static_cast<long long>(g) * 28;
    int byte_at, slot;
    if (e < 80) {
        byte_at = e % 16;
        slot = e / 16;
    } else if (e < 120) {
        byte_at = 16 + (e - 80) % 8;
        slot = (e - 80) / 8;
    } else {
        byte_at = 24 + (e - 120) % 2;
        slot = (e - 120) / 2;
    }
    const u32 pow3[5] = {1u, 3u, 9u, 27u, 81u};
    const u32 q = (static_cast<u32>(blk[byte_at]) * pow3[slot]) & 0xFFu;
    const float trit = static_cast<float>(static_cast<int>((q * 3u) >> 8) - 1);
    const u32 bits = static_cast<u32>(blk[26]) | (static_cast<u32>(blk[27]) << 8);
    const float d = f16_to_f32(f16{static_cast<u16>(bits)});
    y[static_cast<long long>(n) * hidden + g * 128 + e] = Elem<bf16>::from_f32(trit * d);
}

__global__ void embed_ptq1_0(const i32* __restrict__ token_ids, const u8* __restrict__ weight,
                             bf16* __restrict__ y, int hidden, int vocab, FireWindow win)
{
    windowed<&embed_ptq1_0_rows>(win, by_rows(token_ids, 1), weight, by_rows(y, hidden), hidden,
                                 vocab);
}

// A little-endian f16 of a block's bytes, widened.
__device__ __forceinline__ float kq_f16(const u8* at) {
    const u32 bits = static_cast<u32>(at[0]) | (static_cast<u32>(at[1]) << 8);
    return f16_to_f32(f16{static_cast<u16>(bits)});
}

// An offset-binary table's rows (`Dtype::I4g32`, `I8g32`: GGUF's Q4_0 and
// Q8_0 as they land, codes `q + 8` or `q + 128` a 32-weight group under its
// f16 gain), each weight `gain · (code - midpoint)` as it lands, as
// `dequantize_row_q4_0` and `_q8_0` decode it. A thread a weight.
template <int kBits>
__device__ __forceinline__ void embed_offset_binary_rows(Live live,
                                                         const i32* __restrict__ token_ids,
                                                         const u8* __restrict__ codes,
                                                         const u8* __restrict__ gains,
                                                         bf16* __restrict__ y, int rows, int hidden,
                                                         int vocab, int offset, int band)
{
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(rows) * hidden) return;
    const int n = static_cast<int>(i / hidden);
    const int w = static_cast<int>(i % hidden);
    if (live.past<int>(n)) return;

    // A vocab band (`band` rows from id `offset`, a rank's share of a table
    // cut across cards) lands zeros for the ids of the others' bands; their
    // sum over the ranks is the row.
    const i32 id = token_ids[n] - offset;
    if (band > 0 && (id < 0 || id >= band)) {
        y[static_cast<long long>(n) * hidden + w] = Elem<bf16>::from_f32(0.f);
        return;
    }
    const long long tid = (id >= 0 && id < vocab) ? id : 0;
    int code;
    if constexpr (kBits == 4) {
        const u8 byte = codes[tid * (hidden / 2) + w / 2];
        code = ((w & 1) ? (byte >> 4) : (byte & 0x0F)) - 8;
    } else {
        code = static_cast<int>(codes[tid * hidden + w]) - 128;
    }
    const float gain = kq_f16(gains + 2 * (tid * (hidden / 32) + w / 32));
    y[static_cast<long long>(n) * hidden + w] =
        Elem<bf16>::from_f32(__fmul_rn(static_cast<float>(code), gain));
}

template <int kBits>
__global__ void embed_offset_binary(const i32* __restrict__ token_ids, const u8* __restrict__ codes,
                                    const u8* __restrict__ gains, bf16* __restrict__ y, int rows,
                                    int hidden, int vocab, int offset, int band, FireWindow win)
{
    windowed<&embed_offset_binary_rows<kBits>>(win, by_rows(token_ids, 1), codes, gains,
                                               by_rows(y, hidden), rows, hidden, vocab, offset,
                                               band);
}

// A GGUF Q2_K or Q3_K table's rows (`Dtype::U2g16k`, `I3g16k`, stored as
// they are: 256-weight super-blocks laid as llama.cpp's `block_q2_K` and
// `block_q3_K`), each weight decoded as it lands, as `dequantize_row_q2_K`
// and `_q3_K` decode it: its sub-block's factor `d·scale` (and
// `dmin·min`) first, then the code, each product and difference rounded
// once (`__fmul_rn`, `__fsub_rn`: no contraction to a fused multiply-add).
// A block of the grid's `y` dimension is one super-block of the row, a
// thread one weight of it.
template <int kBits>
__device__ __forceinline__ float kq_weight(const u8* b, int e);

// Sub-block `j`'s 6-bit scale of Q3_K's twelve bytes, as stored (`- 32` is
// the caller's).
__device__ __forceinline__ int kq3_scale(int j, const u8* s) {
    const int low = (j < 8) ? (s[j % 8] & 0x0F) : (s[j % 8] >> 4);
    const int top = (s[8 + j % 4] >> (2 * (j / 4))) & 3;
    return low | (top << 4);
}

template <int kBits>
__device__ __forceinline__ float kq_weight(const u8* b, int e) {
    if constexpr (kBits == 2) {
        // scales[16], qs[64], d, dmin
        const int n = e / 128, j = (e % 128) / 32, t = e % 32;
        const int sc = b[n * 8 + j * 2 + (t >= 16)];
        const int q = (b[16 + n * 32 + t] >> (2 * j)) & 3;
        const float dl = __fmul_rn(kq_f16(b + 80), static_cast<float>(sc & 0x0F));
        const float ml = __fmul_rn(kq_f16(b + 82), static_cast<float>(sc >> 4));
        return __fsub_rn(__fmul_rn(dl, static_cast<float>(q)), ml);
    } else {
        static_assert(kBits == 3);
        // hmask[32], qs[64], scales[12], d
        const int n = e / 128, j = (e % 128) / 32, t = e % 32;
        const int q = (b[32 + n * 32 + t] >> (2 * j)) & 3;
        const int borrow = (b[t] & (1 << (n * 4 + j))) ? 0 : 4;
        const float dl = __fmul_rn(
            kq_f16(b + 108), static_cast<float>(kq3_scale(n * 8 + j * 2 + (t >= 16), b + 96) - 32));
        return __fmul_rn(dl, static_cast<float>(q - borrow));
    }
}

template <int kBits, int kBlockBytes>
__device__ __forceinline__ void embed_kquant_rows(Live live, const i32* __restrict__ token_ids,
                                                  const u8* __restrict__ weight,
                                                  bf16* __restrict__ y, int hidden, int vocab,
                                                  int offset, int band)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int g = blockIdx.y;
    const int e = threadIdx.x;

    // A vocab band lands zeros for the other bands' ids, as
    // `embed_offset_binary`'s.
    const i32 id = token_ids[n] - offset;
    bf16* out = y + static_cast<long long>(n) * hidden + g * 256 + e;
    if (band > 0 && (id < 0 || id >= band)) {
        *out = Elem<bf16>::from_f32(0.f);
        return;
    }
    const int tid = (id >= 0 && id < vocab) ? id : 0;
    const u8* blk = weight + static_cast<long long>(tid) * (hidden / 256) * kBlockBytes
                    + static_cast<long long>(g) * kBlockBytes;
    *out = Elem<bf16>::from_f32(kq_weight<kBits>(blk, e));
}

template <int kBits, int kBlockBytes>
__global__ void embed_kquant(const i32* __restrict__ token_ids, const u8* __restrict__ weight,
                             bf16* __restrict__ y, int hidden, int vocab, int offset, int band,
                             FireWindow win)
{
    windowed<&embed_kquant_rows<kBits, kBlockBytes>>(win, by_rows(token_ids, 1), weight,
                                                     by_rows(y, hidden), hidden, vocab, offset,
                                                     band);
}

template <class T>
__device__ __forceinline__ void embed_vocab_shard_rows(Live live, const i32* __restrict__ token_ids,
                                                       const T* __restrict__ weight,
                                                       T* __restrict__ y, int hidden,
                                                       int local_vocab, int vocab_offset)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;

    const i32 tid_raw = token_ids[n];
    const int local_tid = tid_raw - vocab_offset;
    const bool in_shard = local_tid >= 0 && local_tid < local_vocab;
    const T* row =
        weight + static_cast<long long>(in_shard ? local_tid : 0) * hidden;
    T* out = y + static_cast<long long>(n) * hidden;

    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        out[h] = in_shard ? row[h] : Elem<T>::from_f32(0.0f);
    }
}

template <class T>
__global__ void embed_vocab_shard(const i32* __restrict__ token_ids, const T* __restrict__ weight,
                                  T* __restrict__ y, int hidden, int local_vocab, int vocab_offset,
                                  FireWindow win)
{
    windowed<&embed_vocab_shard_rows<T>>(win, by_rows(token_ids, 1), weight, by_rows(y, hidden),
                                         hidden, local_vocab, vocab_offset);
}

template <class T>
__device__ __forceinline__ void embed_concat_rows(Live live, const int* __restrict__ ids,
                                                  const T* __restrict__ table, T* __restrict__ y,
                                                  int rows, int heads, int width, int vocab,
                                                  int held, int base)
{
    const long long i =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * width;
    if (i >= total) return;

    const int w = (int)(i % width);
    const long long rh = i / width;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    const long long at = (r * heads + h) * (long long)width + w;

    // a tensor-parallel rank holds rows [base, base + held) of the table, zeros elsewhere
    const int id = ids[r * heads + h];
    const int local = id - base;
    y[at] = (id < 0 || id >= vocab || local < 0 || local >= held)
        ? Elem<T>::from_f32(0.f)
        : table[(long long)local * width + w];
}

template <class T>
__global__ void embed_concat(const int* __restrict__ ids, const T* __restrict__ table,
                             T* __restrict__ y, int rows, int heads, int width, int vocab, int held,
                             int base, FireWindow win)
{
    windowed<&embed_concat_rows<T>>(win, by_rows(ids, heads), table, by_rows(y, heads * width),
                                    rows, heads, width, vocab, held, base);
}

struct alignas(16) EmbedTableBases {
    const u8* codes;
    const u8* scales;
    const u8* biases;
    const u8* pad;
};

template <class T>
__device__ __forceinline__ void embed_concat_mlxu4_rows(Live live, const int* __restrict__ ids,
                                                        const u8* __restrict__ codes,
                                                        const u8* __restrict__ scales,
                                                        const u8* __restrict__ biases,
                                                        T* __restrict__ y, int rows, int heads,
                                                        int width, int group, int vocab, int offset,
                                                        const EmbedTableBases* __restrict__ bases,
                                                        unsigned int* __restrict__ hits)
{
    const long long i =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * width;
    if (i >= total) return;

    if (hits != nullptr && i == 0) atomicAdd(hits, 1u);

    const u8* codes_at = codes;
    const u8* scales_at = scales;
    const u8* biases_at = biases;
    if (bases != nullptr) {
        const EmbedTableBases seat = *bases;
        codes_at = seat.codes;
        scales_at = seat.scales;
        biases_at = seat.biases;
    }

    const int w = (int)(i % width);
    const long long rh = i / width;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    const long long at = (r * heads + h) * (long long)width + w;

    const int id = ids[r * heads + h] - offset;
    if (id < 0 || id >= vocab) {
        y[at] = Elem<T>::from_f32(0.f);
        return;
    }

    const u8 byte = codes_at[(long long)id * (width / 2) + w / 2];
    const float code = (float)((w & 1) ? (byte >> 4) : (byte & 0xF));
    const long long fx = (long long)id * (width / group) + w / group;
    const bf16* s16 = reinterpret_cast<const bf16*>(scales_at);
    const bf16* b16 = reinterpret_cast<const bf16*>(biases_at);
    const float v = code * Elem<bf16>::to_f32(s16[fx]) + Elem<bf16>::to_f32(b16[fx]);
    y[at] = Elem<T>::from_f32(v);
}

template <class T>
__global__ void embed_concat_mlxu4(const int* __restrict__ ids, const u8* __restrict__ codes,
                                   const u8* __restrict__ scales, const u8* __restrict__ biases,
                                   T* __restrict__ y, int rows, int heads, int width, int group,
                                   int vocab, int offset, const EmbedTableBases* __restrict__ bases,
                                   unsigned int* __restrict__ hits, FireWindow win)
{
    windowed<&embed_concat_mlxu4_rows<T>>(win, by_rows(ids, heads), codes, scales, biases,
                                          by_rows(y, heads * width), rows, heads, width, group,
                                          vocab, offset, bases, hits);
}

template <class T>
__device__ __forceinline__ void embed_concat_mlxu8_rows(Live live, const int* __restrict__ ids,
                                                        const u8* __restrict__ codes,
                                                        const u8* __restrict__ scales,
                                                        const u8* __restrict__ biases,
                                                        T* __restrict__ y, int rows, int heads,
                                                        int width, int group, int vocab, int offset,
                                                        const EmbedTableBases* __restrict__ bases,
                                                        unsigned int* __restrict__ hits)
{
    const long long i =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * width;
    if (i >= total) return;

    if (hits != nullptr && i == 0) atomicAdd(hits, 1u);

    const u8* codes_at = codes;
    const u8* scales_at = scales;
    const u8* biases_at = biases;
    if (bases != nullptr) {
        const EmbedTableBases seat = *bases;
        codes_at = seat.codes;
        scales_at = seat.scales;
        biases_at = seat.biases;
    }

    const int w = (int)(i % width);
    const long long rh = i / width;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    const long long at = (r * heads + h) * (long long)width + w;

    const int id = ids[r * heads + h] - offset;
    if (id < 0 || id >= vocab) {
        y[at] = Elem<T>::from_f32(0.f);
        return;
    }

    const float code = (float)codes_at[(long long)id * width + w];
    const long long fx = (long long)id * (width / group) + w / group;
    const bf16* s16 = reinterpret_cast<const bf16*>(scales_at);
    const bf16* b16 = reinterpret_cast<const bf16*>(biases_at);
    const float v = code * Elem<bf16>::to_f32(s16[fx]) + Elem<bf16>::to_f32(b16[fx]);
    y[at] = Elem<T>::from_f32(v);
}

template <class T>
__global__ void embed_concat_mlxu8(const int* __restrict__ ids, const u8* __restrict__ codes,
                                   const u8* __restrict__ scales, const u8* __restrict__ biases,
                                   T* __restrict__ y, int rows, int heads, int width, int group,
                                   int vocab, int offset, const EmbedTableBases* __restrict__ bases,
                                   unsigned int* __restrict__ hits, FireWindow win)
{
    windowed<&embed_concat_mlxu8_rows<T>>(win, by_rows(ids, heads), codes, scales, biases,
                                          by_rows(y, heads * width), rows, heads, width, group,
                                          vocab, offset, bases, hits);
}

// A hashed table stored e4m3 under one f32 scale for the whole of it, read
// only at the rows its ids gather: each code widened and scaled, then
// rounded to the output dtype once.
__device__ __forceinline__ float e4m3_value(u8 b) {
    const unsigned e = (b >> 3) & 0xFu;
    const unsigned m = b & 0x7u;
    const float v = e != 0u ? __int_as_float(static_cast<int>(((e + 120u) << 23) | (m << 20)))
                            : static_cast<float>(m) * 0.001953125f;
    return (b & 0x80u) != 0u ? -v : v;
}

// `ids` `[rows, heads]` rows of a `[vocab, width]` table; `y` `[rows, heads *
// width]`, each head's row side by side. An id outside the table lands zeros.
template <class T>
__device__ __forceinline__ void embed_concat_e4m3_rows(Live live, const int* __restrict__ ids,
                                                       const u8* __restrict__ codes,
                                                       const float* __restrict__ scale,
                                                       T* __restrict__ y, int rows, int heads,
                                                       int width, int vocab)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * width;
    if (i >= total) return;

    const int w = (int)(i % width);
    const long long rh = i / width;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    const long long at = (r * heads + h) * (long long)width + w;

    const int id = ids[r * heads + h];
    y[at] = (id < 0 || id >= vocab)
        ? Elem<T>::from_f32(0.f)
        : Elem<T>::from_f32(e4m3_value(codes[(long long)id * width + w]) * scale[0]);
}

template <class T>
__global__ void embed_concat_e4m3(const int* __restrict__ ids, const u8* __restrict__ codes,
                                  const float* __restrict__ scale, T* __restrict__ y, int rows,
                                  int heads, int width, int vocab, FireWindow win)
{
    windowed<&embed_concat_e4m3_rows<T>>(win, by_rows(ids, heads), codes, scale,
                                         by_rows(y, heads * width), rows, heads, width, vocab);
}

// embed_concat_e4m3 sixteen codes a thread: `width` a multiple of 16 and the
// table 16-byte aligned, so each thread reads one 16-byte run of a row (one
// request, where the table sits in mapped host memory). Under `kMx` the
// table is MXFP8 (DeepSeek-V4.1's Engram): `scale` is its `[vocab, width /
// 32]` ue8m0 exponents, a value `code * 2^(e - 127)`; else one f32.
// When `codes_table != nullptr` (and `kMx`), row `id` is read through
// `codes_table[id / block_rows]` and `scale_table[id / block_rows]` (the
// weight cache's row tables), and `hits[id / block_rows]` counts each row
// read once (at `c == 0`).
template <class T, bool kMx>
__device__ __forceinline__ void embed_concat_e4m3_vec16_rows(
    Live live, const int* __restrict__ ids, const u8* __restrict__ codes,
    const void* __restrict__ scale, T* __restrict__ y, int rows, int heads, int width, int vocab,
    const u64* __restrict__ codes_table, const u64* __restrict__ scale_table, int block_rows,
    u32* __restrict__ hits)
{
    const int runs = width / 16;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * runs;
    if (i >= total) return;

    const int c = (int)(i % runs);
    const long long rh = i / runs;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    T* out = y + (r * heads + h) * (long long)width + c * 16;

    const int id = ids[r * heads + h];
    if (id < 0 || id >= vocab) {
#pragma unroll
        for (int k = 0; k < 16; ++k) out[k] = Elem<T>::from_f32(0.f);
        return;
    }
    const u8* row_codes;
    float s;
    if constexpr (kMx) {
        const u8* row_exps;
        if (codes_table != nullptr) {
            const int block = id / block_rows;
            const long long local_row = id % block_rows;
            row_codes = reinterpret_cast<const u8*>(codes_table[block]) + local_row * width;
            row_exps = reinterpret_cast<const u8*>(scale_table[block]) + local_row * (width / 32);
            if (hits != nullptr && c == 0) atomicAdd(&hits[block], 1u);
        } else {
            row_codes = codes + (long long)id * width;
            row_exps = static_cast<const u8*>(scale) + (long long)id * (width / 32);
        }
        const unsigned e = row_exps[c / 2];
        // 2^(e - 127) as a float's bits; e 0 (2^-127) is a subnormal's.
        s = e != 0u ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
    } else {
        row_codes = codes + (long long)id * width;
        s = static_cast<const float*>(scale)[0];
    }
    const uint4 run = *reinterpret_cast<const uint4*>(row_codes + c * 16);
    const u8* b = reinterpret_cast<const u8*>(&run);
#pragma unroll
    for (int k = 0; k < 16; ++k) out[k] = Elem<T>::from_f32(e4m3_value(b[k]) * s);
}

template <class T, bool kMx>
__global__ void embed_concat_e4m3_vec16(const int* __restrict__ ids, const u8* __restrict__ codes,
                                        const void* __restrict__ scale, T* __restrict__ y, int rows,
                                        int heads, int width, int vocab, FireWindow win,
                                        const u64* __restrict__ codes_table,
                                        const u64* __restrict__ scale_table, int block_rows,
                                        u32* __restrict__ hits)
{
    windowed<&embed_concat_e4m3_vec16_rows<T, kMx>>(win, by_rows(ids, heads), codes, scale,
                                                    by_rows(y, heads * width), rows, heads, width,
                                                    vocab, codes_table, scale_table, block_rows,
                                                    hits);
}

template <class T>
__device__ __forceinline__ void embed_weighted_rows(Live live, const i32* __restrict__ ids,
                                                    const float* __restrict__ weights,
                                                    const T* __restrict__ table, T* __restrict__ y,
                                                    int hidden, int vocab, int taps,
                                                    const u64* __restrict__ expert_table)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const i32* row_ids = ids + static_cast<long long>(n) * taps;
    const float* row_w = weights + static_cast<long long>(n) * taps;
    T* out = y + static_cast<long long>(n) * hidden;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < taps; ++t) {
            const i32 raw = row_ids[t];
            const int at = (raw >= 0 && raw < vocab) ? raw : 0;
            const T* row_tbl = expert_table != nullptr
                ? reinterpret_cast<const T*>(expert_table[at])
                : (table + static_cast<long long>(at) * hidden);
            acc += row_w[t] * Elem<T>::to_f32(row_tbl[i]);
        }
        out[i] = Elem<T>::from_f32(acc);
    }
}

template <class T>
__global__ void embed_weighted(const i32* __restrict__ ids, const float* __restrict__ weights,
                               const T* __restrict__ table, T* __restrict__ y, int hidden,
                               int vocab, int taps, FireWindow win,
                               const u64* __restrict__ expert_table)
{
    windowed<&embed_weighted_rows<T>>(win, by_rows(ids, taps), by_rows(weights, taps), table,
                                      by_rows(y, hidden), hidden, vocab, taps, expert_table);
}

template <class T>
__device__ __forceinline__ void embed_mlx_affine_rows(
    Live live,
    const int* __restrict__ ids,
    const u8* __restrict__ codes,
    const u8* __restrict__ scales,
    const u8* __restrict__ biases,
    T* __restrict__ y,
    int rows,
    int heads,
    int width,
    int group,
    int vocab,
    int offset,
    int is_u8)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * heads * width;
    if (i >= total) return;

    const int w = (int)(i % width);
    const long long rh = i / width;
    const int h = (int)(rh % heads);
    const long long r = rh / heads;

    if (live.past<long long>(r)) return;

    const long long at = (r * heads + h) * (long long)width + w;

    const int id = ids[r * heads + h] - offset;
    if (id < 0 || id >= vocab) {
        y[at] = Elem<T>::from_f32(0.f);
        return;
    }

    float code;
    if (is_u8) {
        code = (float)codes[(long long)id * width + w];
    } else {
        const u8 byte = codes[(long long)id * (width / 2) + w / 2];
        code = (float)((w & 1) ? (byte >> 4) : (byte & 0xF));
    }
    const long long fx = (long long)id * (width / group) + w / group;
    const bf16* s16 = reinterpret_cast<const bf16*>(scales);
    const bf16* b16 = reinterpret_cast<const bf16*>(biases);
    const float v = code * Elem<bf16>::to_f32(s16[fx]) + Elem<bf16>::to_f32(b16[fx]);
    y[at] = Elem<T>::from_f32(v);
}

}

extern "C" __global__ void pie_embed_concat_e4m3_bf16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const float* __restrict__ scale,
    ::pie::bf16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int vocab,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_concat_e4m3_rows<::pie::bf16>>(
        win, ::pie::by_rows(ids, heads), codes, scale, ::pie::by_rows(y, heads * width), rows, heads, width, vocab);
}

extern "C" __global__ void pie_embed_concat_e4m3_f16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const float* __restrict__ scale,
    ::pie::f16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int vocab,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_concat_e4m3_rows<::pie::f16>>(
        win, ::pie::by_rows(ids, heads), codes, scale, ::pie::by_rows(y, heads * width), rows, heads, width, vocab);
}

extern "C" __global__ void pie_embed_concat_e4m3_vec16_bf16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const float* __restrict__ scale,
    ::pie::bf16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int vocab,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_concat_e4m3_vec16_rows<::pie::bf16, false>>(
        win, ::pie::by_rows(ids, heads), codes, scale, ::pie::by_rows(y, heads * width), rows, heads, width, vocab,
        nullptr, nullptr, 0, nullptr);
}

extern "C" __global__ void pie_embed_concat_e4m3_vec16_f16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const float* __restrict__ scale,
    ::pie::f16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int vocab,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_concat_e4m3_vec16_rows<::pie::f16, false>>(
        win, ::pie::by_rows(ids, heads), codes, scale, ::pie::by_rows(y, heads * width), rows, heads, width, vocab,
        nullptr, nullptr, 0, nullptr);
}

extern "C" __global__ void pie_embed_mlx_affine_bf16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const ::pie::u8* __restrict__ scales,
    const ::pie::u8* __restrict__ biases,
    ::pie::bf16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int group,
    int vocab,
    int offset,
    int is_u8,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_mlx_affine_rows<::pie::bf16>>(
        win, ::pie::by_rows(ids, heads), codes, scales, biases, ::pie::by_rows(y, heads * width), rows, heads, width,
        group, vocab, offset, is_u8);
}

extern "C" __global__ void pie_embed_mlx_affine_f16(
    const int* __restrict__ ids,
    unsigned int codes_lo,
    unsigned int codes_hi,
    const ::pie::u8* __restrict__ scales,
    const ::pie::u8* __restrict__ biases,
    ::pie::f16* __restrict__ y,
    int rows,
    int heads,
    int width,
    int group,
    int vocab,
    int offset,
    int is_u8,
    ::pie::FireWindow win)
{
    const ::pie::u8* codes = reinterpret_cast<const ::pie::u8*>(
        (static_cast<unsigned long long>(codes_hi) << 32) | static_cast<unsigned long long>(codes_lo));
    ::pie::windowed<&::pie::gather::embed_mlx_affine_rows<::pie::f16>>(
        win, ::pie::by_rows(ids, heads), codes, scales, biases, ::pie::by_rows(y, heads * width), rows, heads, width,
        group, vocab, offset, is_u8);
}
