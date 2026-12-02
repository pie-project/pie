#include <metal_stdlib>
using namespace metal;

// Where a block of a table's rows lies: the GPU address of its first row
// (the weight cache's pool slot, or the table's own copy), written by the
// host into a buffer of these, one a block.
struct RowAt {
  const device char* at;
};

// `block_rows > 0` reads row `r` through `rows_at[r / block_rows]`, row
// `r % block_rows` of that block, `hidden` elements a row as in the table;
// `table` is then not read. `block_rows == 0` reads the contiguous `table`
// (`rows_at` and `hits` unbound). `counting != 0` adds one to
// `hits[r / block_rows]` for each row a token reads: the weight cache's use
// record.
template <typename T, bool ZERO_OOB>
[[kernel]] void embed(
    const device int* ids           [[buffer(0)]],
    const device T* table           [[buffer(1)]],
    device T* y                     [[buffer(2)]],
    const constant int& hidden      [[buffer(3)]],
    const constant int& vocab       [[buffer(4)]],
    const device RowAt* rows_at     [[buffer(5)]],
    const constant int& block_rows  [[buffer(6)]],
    device atomic_uint* hits        [[buffer(7)]],
    const constant int& counting    [[buffer(8)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);

  if (c >= hidden) {
    return;
  }
  const size_t n = size_t(tid.y);
  const int raw = ids[n];
  const bool addressable = (raw >= 0 && raw < vocab);
  const size_t at = n * size_t(hidden) + size_t(c);

  if (ZERO_OOB && !addressable) {
    y[at] = T(0);
    return;
  }
  const int row = addressable ? raw : 0;
  if (block_rows > 0) {
    const int block = row / block_rows;
    const device T* first = reinterpret_cast<const device T*>(rows_at[block].at);
    y[at] = first[size_t(row % block_rows) * size_t(hidden) + size_t(c)];
    if (counting != 0 && c == 0) {
      atomic_fetch_add_explicit(&hits[block], 1u, memory_order_relaxed);
    }
    return;
  }
  y[at] = table[size_t(row) * size_t(hidden) + size_t(c)];
}

#define instantiate_embed_dense(name, itype)                                \
  template [[host_name("embed_" #name)]]                                    \
  [[kernel]] void embed<itype, false>(                                      \
      const device int*, const device itype*, device itype*,                \
      const constant int&, const constant int&, const device RowAt*,        \
      const constant int&, device atomic_uint*, const constant int&,        \
      uint2);                                                               \
  template [[host_name("embed_concat_" #name)]]                             \
  [[kernel]] void embed<itype, true>(                                       \
      const device int*, const device itype*, device itype*,                \
      const constant int&, const constant int&, const device RowAt*,        \
      const constant int&, device atomic_uint*, const constant int&,        \
      uint2);

instantiate_embed_dense(bfloat16, bfloat)

// An MXFP8 table's rows side by side (an Engram table): e4m3 codes, one
// e8m0 exponent a 1x32 block of each row, each element decoded on the gather
// as the host decodes it (the code in f32 times `2^(e - 127)`, exact, rounded
// to `T` once). A token's id past the table lands zeros.
inline float mx_e4m3(uchar b) {
  const uint e = (b >> 3) & 0xF;
  const uint m = b & 0x7;
  if (e == 0xF && m == 0x7) {
    return NAN;
  }
  const float v = e == 0 ? float(m) * as_type<float>(uint(118) << 23)
                         : (1.0f + float(m) * 0.125f) * as_type<float>((e + 120u) << 23);
  return (b & 0x80) ? -v : v;
}

inline float mx_e8m0(uchar s) {
  return as_type<float>(s == 0 ? uint(1) << 22 : uint(s) << 23);
}

template <typename T>
[[kernel]] void embed_concat_mxfp8(
    const device int* ids        [[buffer(0)]],
    const device uchar* codes    [[buffer(1)]],
    const device uchar* exps     [[buffer(2)]],
    device T* y                  [[buffer(3)]],
    const constant int& hidden   [[buffer(4)]],
    const constant int& vocab    [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  if (c >= hidden) {
    return;
  }
  const size_t n = size_t(tid.y);
  const int raw = ids[n];
  const size_t at = n * size_t(hidden) + size_t(c);
  if (raw < 0 || raw >= vocab) {
    y[at] = T(0);
    return;
  }
  const size_t row = size_t(raw);
  const uchar code = codes[row * size_t(hidden) + size_t(c)];
  const uchar e = exps[row * size_t(hidden / 32) + size_t(c / 32)];
  y[at] = static_cast<T>(mx_e4m3(code) * mx_e8m0(e));
}

template [[host_name("embed_concat_mxfp8_bfloat16")]] [[kernel]] void embed_concat_mxfp8<bfloat>(
    const device int*, const device uchar*, const device uchar*, device bfloat*,
    const constant int&, const constant int&, uint2);

// A tensor-parallel rank's band of a vocab-split table: this rank holds rows
// `[offset, offset + local)` of the vocabulary. A token in the band lands its
// row; any other lands zeros, which the following all-reduce sums over the
// ranks into the whole embedding.
template <typename T>
[[kernel]] void embed_vocab_shard(
    const device int* ids       [[buffer(0)]],
    const device T* table       [[buffer(1)]],
    device T* y                 [[buffer(2)]],
    const constant int& hidden  [[buffer(3)]],
    const constant int& local   [[buffer(4)]],
    const constant int& offset  [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  if (c >= hidden) {
    return;
  }
  const size_t n = size_t(tid.y);
  const int row = ids[n] - offset;
  const size_t at = n * size_t(hidden) + size_t(c);
  y[at] = (row >= 0 && row < local) ? table[size_t(row) * size_t(hidden) + size_t(c)] : T(0);
}

template [[host_name("embed_vocab_shard_bfloat16")]] [[kernel]] void embed_vocab_shard<bfloat>(
    const device int*, const device bfloat*, device bfloat*, const constant int&,
    const constant int&, const constant int&, uint2);
