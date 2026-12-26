#include <metal_stdlib>
using namespace metal;

#include "../prim/state_map.h"
#include "../prim/kv_page.h"

#ifndef PIE_RS_SNAPSHOTS
#define PIE_RS_SNAPSHOTS 4
#endif

// A lane's row of a recurrent buffer's page table is `paged` ints wide
// (the load's width; 0 where the fire reads no page table).

inline float causal_conv1d_silu(float z) {
  return z / (1.0f + metal::exp(-z));
}

// A conv's `epilogue` (`conv_epilogue`): 0 its SiLU, 1 a short conv's input
// `x` added back, 2 the conv alone.
inline float causal_conv1d_out(float acc, float x, int epilogue) {
  return epilogue == 0 ? causal_conv1d_silu(acc) : epilogue == 1 ? acc + x : acc;
}

template <typename T>
[[kernel]] void causal_conv1d(
    const device T* x              [[buffer(0)]],
    const device T* weight         [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    device float* new_conv_state   [[buffer(3)]],
    const device uint* slots       [[buffer(4)]],
    device T* y                    [[buffer(5)]],
    const constant int& channels   [[buffer(6)]],
    const constant int& conv_width [[buffer(7)]],
    const constant int& dilation   [[buffer(8)]],
    const device T* bias           [[buffer(9)]],
    const constant int& has_bias   [[buffer(10)]],
    const device ulong* map        [[buffer(11)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x);
  const int r = int(pos.y);
  const size_t chans = size_t(channels);
  const size_t taps = size_t(conv_width);
  const size_t hist = size_t((conv_width - 1) * dilation + 1);
  const size_t col = size_t(c);
  const pie_state_column piece =
      pie_state_inner(map, slots + size_t(r) * pie_state_pieces(map), uint(c), uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;
  const size_t tap0 = size_t(c) * taps;

  const float fresh = float(x[size_t(r) * chans + col]);

  float acc = has_bias != 0 ? float(bias[col]) : 0.0f;
  for (size_t k = 0; k + 1 < taps; ++k) {
    acc += state_in[(k * size_t(dilation) + 1) * pitch + pcol] *
           float(weight[tap0 + k]);
  }
  acc += fresh * float(weight[tap0 + taps - 1]);
  y[size_t(r) * chans + col] = T(causal_conv1d_silu(acc));

  for (size_t k = 0; k + 1 < hist; ++k) {
    state_out[k * pitch + pcol] =
        state_in[(k + 1) * pitch + pcol];
  }
  state_out[(hist - 1) * pitch + pcol] = fresh;
}

template <typename T>
[[kernel]] void causal_conv1d_chunked(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device T* weight         [[buffer(2)]],
    const device float* conv_state [[buffer(3)]],
    device float* new_conv_state   [[buffer(4)]],
    const device uint* slots       [[buffer(5)]],
    device T* y                    [[buffer(6)]],
    const constant int& channels   [[buffer(7)]],
    const constant int& conv_width [[buffer(8)]],
    const constant int& dilation   [[buffer(9)]],
    const constant int& run_rows   [[buffer(10)]],
    const device int* snaps        [[buffer(11)]],
    const constant int& snap_lane0 [[buffer(12)]],
    const device T* bias           [[buffer(13)]],
    const constant int& has_bias   [[buffer(14)]],
    const device ulong* map        [[buffer(15)]],
    uint3 pos [[thread_position_in_grid]]) {
  // One thread a channel, a lane and a run of at least `run_rows` rows. Only
  // a run that starts before the history ends reads the carried state, and
  // runs are at least that long, so only a lane's first run reads it; that
  // run writes the new state after, as the bank may be the one it read.
  const int c = int(pos.x);
  const int r = int(pos.y);
  const int begin = indptr[r];
  const int end = indptr[r + 1];

  if (end <= begin) {
    return;
  }
  const int span = end - begin;
  const int width = conv_width;
  const int dil = dilation;
  const int hist = (width - 1) * dil + 1;

  const size_t chans = size_t(channels);
  const size_t taps = size_t(conv_width);
  const size_t col = size_t(c);

  const pie_state_column piece =
      pie_state_inner(map, slots + size_t(begin) * pie_state_pieces(map), uint(c), uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;
  const size_t tap0 = size_t(c) * taps;

  const int run = max(run_rows, hist);
  const int first = int(pos.z) * run;
  if (first >= span) {
    return;
  }
  const int last = min(span, first + run);
  const float bias_v = has_bias != 0 ? float(bias[col]) : 0.0f;
  for (int t = first; t < last; ++t) {
    float acc = bias_v;
    for (int k = 0; k < width; ++k) {
      const int src = t - (width - 1 - k) * dil;
      const float tap = (src < 0)
          ? state_in[size_t(hist + src) * pitch + pcol]
          : float(x[size_t(begin + src) * chans + col]);
      acc += tap * float(weight[tap0 + size_t(k)]);
    }
    y[size_t(begin + t) * chans + col] = T(causal_conv1d_silu(acc));
  }
  if (first != 0) {
    return;
  }

  // The state as of each snapshot row lands in a slot of its own, read
  // before the lane's own slot takes its state past the last row.
  if (snap_lane0 >= 0) {
    const device int* snap = snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS;
    for (int i = 0; i < PIE_RS_SNAPSHOTS && snap[i] > 0; ++i) {
      const auto into = pie_state_at(
          new_conv_state,
          pie_state_inner(map, snap + PIE_RS_SNAPSHOTS + i * int(pie_state_pieces(map)), uint(c),
                          uint(channels)));
      for (int s = 0; s < hist; ++s) {
        const int src = snap[i] - hist + s;
        into[size_t(s) * pitch + pcol] = (src < 0)
            ? state_in[size_t(hist + src) * pitch + pcol]
            : float(x[size_t(begin + src) * chans + col]);
      }
    }
  }

  for (int s = 0; s < hist; ++s) {
    const int src = span - hist + s;
    state_out[size_t(s) * pitch + pcol] = (src < 0)
        ? state_in[size_t(hist + src) * pitch + pcol]
        : float(x[size_t(begin + src) * chans + col]);
  }
}

// `causal_conv1d_chunked` with four adjacent channels a thread, each its
// own arithmetic: the loads are vectors and the taps stay in registers.
// Holds widths of at most `PIE_CONV_X4_TAPS`.
#define PIE_CONV_X4_TAPS 8

// Four channels' tap at row `src` of a lane, the carried window's before it.
template <typename T>
inline float4 causal_conv1d_x4_tap(
    const device T* x, const device float* state_in, size_t pitch, size_t pcol,
    size_t chans, size_t col, int begin, int hist, int src) {
  return (src < 0)
      ? *reinterpret_cast<const device float4*>(state_in + size_t(hist + src) * pitch + pcol)
      : float4(*reinterpret_cast<const device vec<T, 4>*>(x + size_t(begin + src) * chans + col));
}

template <typename T>
[[kernel]] void causal_conv1d_chunked_x4(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device T* weight         [[buffer(2)]],
    const device float* conv_state [[buffer(3)]],
    device float* new_conv_state   [[buffer(4)]],
    const device uint* slots       [[buffer(5)]],
    device T* y                    [[buffer(6)]],
    const constant int& channels   [[buffer(7)]],
    const constant int& conv_width [[buffer(8)]],
    const constant int& dilation   [[buffer(9)]],
    const constant int& run_rows   [[buffer(10)]],
    const device int* snaps        [[buffer(11)]],
    const constant int& snap_lane0 [[buffer(12)]],
    const device T* bias           [[buffer(13)]],
    const constant int& has_bias   [[buffer(14)]],
    const device ulong* map        [[buffer(15)]],
    uint3 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x) * 4;
  const int r = int(pos.y);
  const int begin = indptr[r];
  const int end = indptr[r + 1];
  if (end <= begin || c >= channels) {
    return;
  }
  const int span = end - begin;
  const int width = conv_width;
  const int dil = dilation;
  const int hist = (width - 1) * dil + 1;
  const size_t chans = size_t(channels);
  const size_t col = size_t(c);
  const pie_state_column piece =
      pie_state_inner(map, slots + size_t(begin) * pie_state_pieces(map), uint(c), uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;
  const int run = max(run_rows, hist);
  const int first = int(pos.z) * run;
  if (first >= span) {
    return;
  }
  const int last = min(span, first + run);

  float4 w[PIE_CONV_X4_TAPS];
  for (int k = 0; k < width; ++k) {
    w[k] = float4(float(weight[(col + 0) * size_t(width) + size_t(k)]),
                  float(weight[(col + 1) * size_t(width) + size_t(k)]),
                  float(weight[(col + 2) * size_t(width) + size_t(k)]),
                  float(weight[(col + 3) * size_t(width) + size_t(k)]));
  }
  const float4 bias_v = has_bias != 0
      ? float4(*reinterpret_cast<const device vec<T, 4>*>(bias + col))
      : float4(0.0f);
  for (int t = first; t < last; ++t) {
    float4 acc = bias_v;
    for (int k = 0; k < width; ++k) {
      const float4 tap = causal_conv1d_x4_tap<T>(x, state_in, pitch, pcol, chans, col, begin, hist, t - (width - 1 - k) * dil);
      acc.x += tap.x * w[k].x;
      acc.y += tap.y * w[k].y;
      acc.z += tap.z * w[k].z;
      acc.w += tap.w * w[k].w;
    }
    *reinterpret_cast<device vec<T, 4>*>(y + size_t(begin + t) * chans + col) =
        vec<T, 4>(T(causal_conv1d_silu(acc.x)), T(causal_conv1d_silu(acc.y)),
                  T(causal_conv1d_silu(acc.z)), T(causal_conv1d_silu(acc.w)));
  }
  if (first != 0) {
    return;
  }
  if (snap_lane0 >= 0) {
    const device int* snap = snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS;
    for (int i = 0; i < PIE_RS_SNAPSHOTS && snap[i] > 0; ++i) {
      const auto into = pie_state_at(
          new_conv_state,
          pie_state_inner(map, snap + PIE_RS_SNAPSHOTS + i * int(pie_state_pieces(map)), uint(c),
                          uint(channels)));
      for (int s = 0; s < hist; ++s) {
        *reinterpret_cast<device float4*>(into + size_t(s) * pitch + pcol) =
            causal_conv1d_x4_tap<T>(x, state_in, pitch, pcol, chans, col, begin, hist, snap[i] - hist + s);
      }
    }
  }
  for (int s = 0; s < hist; ++s) {
    *reinterpret_cast<device float4*>(state_out + size_t(s) * pitch + pcol) =
        causal_conv1d_x4_tap<T>(x, state_in, pitch, pcol, chans, col, begin, hist, span - hist + s);
  }
}

#define instantiate_causal_conv1d_chunked_x4(name, itype)               \
  template [[host_name("causal_conv1d_chunked_x4_" #name)]]             \
  [[kernel]] void causal_conv1d_chunked_x4<itype>(                      \
      const device itype*, const device int*, const device itype*,      \
      const device float*, device float*, const device uint*,           \
      device itype*, const constant int&, const constant int&,          \
      const constant int&, const constant int&, const device int*,      \
      const constant int&, const device itype*, const constant int&,    \
      const device ulong*, uint3);

instantiate_causal_conv1d_chunked_x4(bfloat16, bfloat)

#define instantiate_causal_conv1d(name, itype)                          \
  template [[host_name("causal_conv1d_" #name)]]                        \
  [[kernel]] void causal_conv1d<itype>(                                 \
      const device itype*, const device itype*, const device float*,    \
      device float*, const device uint*, device itype*,                 \
      const constant int&, const constant int&, const constant int&,    \
      const device itype*, const constant int&, const device ulong*,    \
      uint2);

#define instantiate_causal_conv1d_chunked(name, itype)                  \
  template [[host_name("causal_conv1d_chunked_" #name)]]                \
  [[kernel]] void causal_conv1d_chunked<itype>(                         \
      const device itype*, const device int*, const device itype*,      \
      const device float*, device float*, const device uint*,           \
      device itype*, const constant int&, const constant int&,          \
      const constant int&, const constant int&, const device int*,      \
      const constant int&, const device itype*, const constant int&,    \
      const device ulong*, uint3);

instantiate_causal_conv1d(bfloat16, bfloat)

instantiate_causal_conv1d_chunked(bfloat16, bfloat)

template <typename T>
[[kernel]] void causal_conv1d_committed(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device int* replay       [[buffer(2)]],
    const device int* commit       [[buffer(3)]],
    const device int* slots        [[buffer(4)]],
    const constant int& lane0      [[buffer(5)]],
    const device T* weight         [[buffer(6)]],
    const device float* conv_state [[buffer(7)]],
    device float* new_conv_state   [[buffer(8)]],
    device T* y                    [[buffer(9)]],
    const constant int& channels   [[buffer(10)]],
    const constant int& conv_width [[buffer(11)]],
    const constant int& dilation   [[buffer(12)]],
    const device int* snaps        [[buffer(13)]],
    const constant int& snap_lane0 [[buffer(14)]],
    const device ulong* map        [[buffer(15)]],
    const constant int& epilogue   [[buffer(16)]],
    const device T* bias           [[buffer(17)]],
    const constant int& has_bias   [[buffer(18)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x);
  const int r = int(pos.y);
  int begin = indptr[r];
  for (int j = 0; j < r; ++j) {
    begin += replay[lane0 + j];
  }
  const int span = (indptr[r + 1] - indptr[r]) + replay[lane0 + r];
  if (span <= 0) {
    return;
  }
  const int width = conv_width;
  const int dil = dilation;
  const int hist = (width - 1) * dil + 1;

  const size_t chans = size_t(channels);
  const size_t taps = size_t(conv_width);
  const size_t col = size_t(c);

  const device int* ids = slots + size_t(lane0 + r) * pie_state_pieces(map);
  if (ids[0] < 0) {
    return;
  }
  const pie_state_column piece =
      pie_state_inner(map, ids, uint(c), uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;
  const size_t tap0 = size_t(c) * taps;

  const float bias_v = has_bias != 0 ? float(bias[c]) : 0.0f;
  for (int t = 0; t < span; ++t) {
    float acc = bias_v;
    for (int k = 0; k < width; ++k) {
      const int src = t - (width - 1 - k) * dil;
      const float tap = (src < 0)
          ? state_in[size_t(hist + src) * pitch + pcol]
          : float(x[size_t(begin + src) * chans + col]);
      acc += tap * float(weight[tap0 + size_t(k)]);
    }
    y[size_t(begin + t) * chans + col] =
        T(causal_conv1d_out(acc, float(x[size_t(begin + t) * chans + col]), epilogue));
  }

  // A lane that snapshots folds its own rows, none replayed.
  if (snap_lane0 >= 0) {
    const device int* snap = snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS;
    for (int i = 0; i < PIE_RS_SNAPSHOTS && snap[i] > 0; ++i) {
      const auto into = pie_state_at(
          new_conv_state,
          pie_state_inner(map, snap + PIE_RS_SNAPSHOTS + i * int(pie_state_pieces(map)), uint(c),
                          uint(channels)));
      for (int s = 0; s < hist; ++s) {
        const int src = snap[i] - hist + s;
        into[size_t(s) * pitch + pcol] = (src < 0)
            ? state_in[size_t(hist + src) * pitch + pcol]
            : float(x[size_t(begin + src) * chans + col]);
      }
    }
  }

  int keep = commit[lane0 + r];
  if (keep > span) {
    keep = span;
  }
  if (keep <= 0) {
    return;
  }

  float next[64];
  for (int s = 0; s < hist && s < 64; ++s) {
    const int src = keep - hist + s;
    next[s] = (src < 0)
        ? state_in[size_t(hist + src) * pitch + pcol]
        : float(x[size_t(begin + src) * chans + col]);
  }
  for (int s = 0; s < hist && s < 64; ++s) {
    state_out[size_t(s) * pitch + pcol] = next[s];
  }
}

#define instantiate_causal_conv1d_committed(name, itype)                \
  template [[host_name("causal_conv1d_committed_" #name)]]              \
  [[kernel]] void causal_conv1d_committed<itype>(                       \
      const device itype*, const device int*, const device int*,        \
      const device int*, const device int*, const constant int&,        \
      const device itype*, const device float*, device float*,          \
      device itype*, const constant int&, const constant int&,          \
      const constant int&, const device int*, const constant int&,      \
      const device ulong*, const constant int&, const device itype*,    \
      const constant int&, uint2);

instantiate_causal_conv1d_committed(bfloat16, bfloat)

// Row `e` of a lane's extended rows in its buffer's plane, `slab` the
// plane's first row in the buffer's first slot: `pages` is the lane's row of
// the page table, the in-page token of its first extended row, then the
// slab slots of the pages its rows touch.
inline device uchar* rs_buffered_row(
    device uchar* slab, const device int* pages, int e, uint page_tokens, uint page_bytes,
    uint row_bytes) {
  const uint at = uint(pages[0] + e);
  return pie_page(slab, uint(pages[1 + at / page_tokens]), page_bytes, 1) +
         size_t(at % page_tokens) * row_bytes;
}

// The rows of history a thread of the verify conv holds, at most, from
// reading them to writing them back once its threadgroup has read them all.
constant constexpr int kConvVerifyHeld = 4;

// The rows of history a thread of the group fold holds: the verify conv's
// most (`CONV_VERIFY_HIST`).
constant constexpr int kConvFoldHeld = 16;

// `causal_conv1d_committed`, four channels a thread as the prompt's
// `causal_conv1d_chunked_x4`, with the rows of a lane spread over the
// threadgroup's `rows` threads of those channels: a verify window's dozen
// rows, one thread a channel walking them in turn, left the conv waiting on
// each row's loads. Every row's output lands in the extended plane `y` the
// scan reads, and a row of the window's own in `land` too, at its own row.
// The window as of `commit` rows is read before any of it is written back:
// the bank is read and written in place. Through a page table (`paged`), `x`
// is the window's own rows: the replayed rows are read from the lane's
// buffer, and the window's own rows land there for the next fire.
template <typename T>
[[kernel]] void causal_conv1d_verify(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device int* replay       [[buffer(2)]],
    const device int* commit       [[buffer(3)]],
    const device int* slots        [[buffer(4)]],
    const constant int& lane0      [[buffer(5)]],
    const device T* weight         [[buffer(6)]],
    const device float* conv_state [[buffer(7)]],
    device float* new_conv_state   [[buffer(8)]],
    device T* y                    [[buffer(9)]],
    device T* land                 [[buffer(10)]],
    const constant int& channels   [[buffer(11)]],
    const constant int& conv_width [[buffer(12)]],
    const constant int& dilation   [[buffer(13)]],
    const device int* snaps        [[buffer(14)]],
    const constant int& snap_lane0 [[buffer(15)]],
    device uchar* slab             [[buffer(16)]],
    const device int* page_table   [[buffer(17)]],
    const constant uint& page_tokens [[buffer(18)]],
    const constant uint& page_bytes [[buffer(19)]],
    const constant uint& row_bytes [[buffer(20)]],
    const constant int& paged      [[buffer(21)]],
    const device ulong* map        [[buffer(22)]],
    // A carried decode window reads no carried row's output (the carried
    // scan reads its own row alone): only the own rows' outputs are made.
    const constant int& own_only   [[buffer(23)]],
    const device int* ext_replay   [[buffer(24)]],
    const constant int& epilogue   [[buffer(25)]],
    const device T* bias           [[buffer(26)]],
    const constant int& has_bias   [[buffer(27)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 at [[thread_position_in_threadgroup]],
    uint3 shape [[threads_per_threadgroup]]) {
  const int c = int(pos.x) * 4;
  const int first = int(at.y);
  const int rows = int(shape.y);
  const int r = int(pos.z);
  const bool live = c < channels;
  int begin = indptr[r];
  // A lane's extended rows: its carried rows where it takes them
  // (`ext_replay`; a compact decode lane takes none, reading them from its
  // buffer), then its own. `begin + t` is row `t` of them.
  for (int j = 0; j < r; ++j) {
    begin += ext_replay[lane0 + j];
  }
  begin -= replay[lane0 + r] - ext_replay[lane0 + r];
  const int rep = replay[lane0 + r];
  const int span = (indptr[r + 1] - indptr[r]) + rep;
  const device int* ids = slots + size_t(lane0 + r) * pie_state_pieces(map);
  // Uniform over the threadgroup, so its barrier below is too.
  if (span <= 0 || ids[0] < 0) {
    return;
  }
  const int width = conv_width;
  const int dil = dilation;
  const int hist = (width - 1) * dil + 1;
  const size_t chans = size_t(channels);
  const size_t col = size_t(c);
  const pie_state_column piece =
      pie_state_inner(map, ids, live ? uint(c) : 0u, uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;
  const int own = indptr[r] - rep;
  const device int* pages =
      paged != 0 ? page_table + size_t(lane0 + r) * uint(paged) : nullptr;
  const bool buffers = pages != nullptr && pages[0] >= 0;
  auto buffered = [&](int e) -> device vec<T, 4>* {
    return reinterpret_cast<device vec<T, 4>*>(
        rs_buffered_row(slab, pages, e, page_tokens, page_bytes, row_bytes) +
        col * sizeof(T));
  };
  // Four channels of the lane's row `src`, the carried window's before it.
  auto tap = [&](int src) -> float4 {
    if (src < 0) {
      return *reinterpret_cast<const device float4*>(state_in + size_t(hist + src) * pitch + pcol);
    }
    if (pages == nullptr) {
      return float4(*reinterpret_cast<const device vec<T, 4>*>(x + size_t(begin + src) * chans + col));
    }
    if (src < rep) {
      return float4(*buffered(src));
    }
    return float4(*reinterpret_cast<const device vec<T, 4>*>(x + size_t(own + src) * chans + col));
  };

  if (live) {
    float4 w[PIE_CONV_X4_TAPS];
    if (width == 4) {
      // The four channels' taps side by side: four loads of a channel's.
      const device vec<T, 4>* taps = reinterpret_cast<const device vec<T, 4>*>(weight + col * 4);
      const float4 c0 = float4(taps[0]), c1 = float4(taps[1]), c2 = float4(taps[2]),
                   c3 = float4(taps[3]);
      for (int k = 0; k < 4; ++k) {
        w[k] = float4(c0[k], c1[k], c2[k], c3[k]);
      }
    } else {
      for (int k = 0; k < width; ++k) {
        w[k] = float4(float(weight[(col + 0) * size_t(width) + size_t(k)]),
                      float(weight[(col + 1) * size_t(width) + size_t(k)]),
                      float(weight[(col + 2) * size_t(width) + size_t(k)]),
                      float(weight[(col + 3) * size_t(width) + size_t(k)]));
      }
    }
    // A lane that takes no extended carried rows (a compact decode lane)
    // makes its own rows' outputs alone, as a carried window's do.
    const float4 bias_v = has_bias != 0
        ? float4(*reinterpret_cast<const device vec<T, 4>*>(bias + col))
        : float4(0.0f);
    const bool own_rows = own_only != 0 || ext_replay[lane0 + r] < rep;
    for (int t = (own_rows ? rep : 0) + first; t < span; t += rows) {
      float4 acc = bias_v;
      for (int k = 0; k < width; ++k) {
        const float4 in = tap(t - (width - 1 - k) * dil);
        acc.x += in.x * w[k].x;
        acc.y += in.y * w[k].y;
        acc.z += in.z * w[k].z;
        acc.w += in.w * w[k].w;
      }
      const float4 in = epilogue == 1 ? tap(t) : float4(0.0f);
      const vec<T, 4> out(T(causal_conv1d_out(acc.x, in.x, epilogue)),
                          T(causal_conv1d_out(acc.y, in.y, epilogue)),
                          T(causal_conv1d_out(acc.z, in.z, epilogue)),
                          T(causal_conv1d_out(acc.w, in.w, epilogue)));
      *reinterpret_cast<device vec<T, 4>*>(y + size_t(begin + t) * chans + col) = out;
      if (t >= rep) {
        *reinterpret_cast<device vec<T, 4>*>(land + size_t(own + t) * chans + col) = out;
        if (buffers) {
          *buffered(t) = *reinterpret_cast<const device vec<T, 4>*>(x + size_t(own + t) * chans + col);
        }
      }
    }
  }

  // A lane that snapshots folds its own rows, none replayed; snapshots land
  // in slots of their own, read from the bank before it is written.
  if (live && snap_lane0 >= 0) {
    const device int* snap = snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS;
    for (int i = 0; i < PIE_RS_SNAPSHOTS && snap[i] > 0; ++i) {
      const auto into = pie_state_at(
          new_conv_state,
          pie_state_inner(map, snap + PIE_RS_SNAPSHOTS + i * int(pie_state_pieces(map)), uint(c),
                          uint(channels)));
      for (int s = first; s < hist; s += rows) {
        *reinterpret_cast<device float4*>(into + size_t(s) * pitch + pcol) =
            tap(snap[i] - hist + s);
      }
    }
  }

  const int keep = min(commit[lane0 + r], span);
  float4 next[kConvVerifyHeld];
  int held = 0;
  for (int s = first; live && keep > 0 && s < hist; s += rows) {
    next[held++] = tap(keep - hist + s);
  }
  threadgroup_barrier(mem_flags::mem_device);
  held = 0;
  for (int s = first; live && keep > 0 && s < hist; s += rows) {
    *reinterpret_cast<device float4*>(state_out + size_t(s) * pitch + pcol) =
        next[held++];
  }
}

#define instantiate_causal_conv1d_verify(name, itype)                   \
  template [[host_name("causal_conv1d_verify_" #name)]]                 \
  [[kernel]] void causal_conv1d_verify<itype>(                          \
      const device itype*, const device int*, const device int*,        \
      const device int*, const device int*, const constant int&,        \
      const device itype*, const device float*, device float*,          \
      device itype*, device itype*, const constant int&,                \
      const constant int&, const constant int&, const device int*,      \
      const constant int&, device uchar*, const device int*,            \
      const constant uint&, const constant uint&, const constant uint&, \
      const constant int&, const device ulong*, const constant int&,    \
      const device int*, const constant int&, const device itype*,      \
      const constant int&, uint3, uint3, uint3);

instantiate_causal_conv1d_verify(bfloat16, bfloat)

// A beam group's conv fold: before the layer's
// step, each group's window moves on by the `n` rows every live beam shares,
// read from its first lane's buffer. That lane's page table row starts `n`
// rows past them (its replay starts at the fold), so row `t` of the fold is
// its extended row `t - n`. `folds` holds `[lane, n]` a group: the folding
// groups lead it and the first entry of no rows ends it, each thread folding
// every group in turn; a group whose lane lies outside this window's lanes
// is another window's. A thread holds its four channels' whole history, read
// before any of it is written back.
template <typename T>
[[kernel]] void causal_conv1d_group_fold(
    const device int* folds        [[buffer(0)]],
    const constant int& lane0      [[buffer(1)]],
    const constant int& lanes      [[buffer(2)]],
    const device int* slots        [[buffer(3)]],
    device float* conv_state       [[buffer(4)]],
    const constant int& channels   [[buffer(5)]],
    const constant int& conv_width [[buffer(6)]],
    const constant int& dilation   [[buffer(7)]],
    device uchar* slab             [[buffer(8)]],
    const device int* page_table   [[buffer(9)]],
    const constant uint& page_tokens [[buffer(10)]],
    const constant uint& page_bytes [[buffer(11)]],
    const constant uint& row_bytes [[buffer(12)]],
    const constant uint& page_ints [[buffer(13)]],
    const device ulong* map        [[buffer(14)]],
    uint3 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x) * 4;
  if (c >= channels) {
    return;
  }
  for (int f = 0; folds[2 * f + 1] > 0; ++f) {
  const int lane = folds[2 * f];
  const int n = folds[2 * f + 1];
  if (lane < lane0 || lane >= lane0 + lanes) {
    continue;
  }
  const device int* ids = slots + size_t(lane) * pie_state_pieces(map);
  if (ids[0] < 0) {
    continue;
  }
  const int hist = (conv_width - 1) * dilation + 1;
  const pie_state_column piece = pie_state_inner(map, ids, uint(c), uint(channels));
  const device int* pages = page_table + size_t(lane) * page_ints;
  auto tap = [&](int src) -> float4 {
    if (src < 0) {
      return *reinterpret_cast<const device float4*>(pie_state_at(conv_state, piece) + size_t(hist + src) * piece.pitch + piece.col);
    }
    return float4(*reinterpret_cast<const device vec<T, 4>*>(
        rs_buffered_row(slab, pages, src - n, page_tokens, page_bytes, row_bytes) +
        size_t(c) * sizeof(T)));
  };
  float4 next[kConvFoldHeld];
  for (int s = 0; s < hist; ++s) {
    next[s] = tap(n - hist + s);
  }
  for (int s = 0; s < hist; ++s) {
    *reinterpret_cast<device float4*>(pie_state_at(conv_state, piece) + size_t(s) * piece.pitch +
                                      piece.col) = next[s];
  }
  }
}

template [[host_name("causal_conv1d_group_fold_bfloat16")]]
[[kernel]] void causal_conv1d_group_fold<bfloat>(
    const device int*, const constant int&, const constant int&, const device int*,
    device float*, const constant int&, const constant int&, const constant int&,
    device uchar*, const device int*, const constant uint&, const constant uint&,
    const constant uint&, const constant uint&, const device ulong*, uint3);

// `causal_conv1d_verify`'s decode window (a lane's one own row, its carried
// rows read from its buffer), the prompt conv's shape: a thread a channel.
// Its taps are the state's window where they fall before the carried rows,
// the lane's buffered rows, then its own row; the own row's output lands in
// the extended plane and the window's own rows, and its input in the
// buffer. Where the lane commits, the thread moves its channel's window on
// to the commit, every tap read before any is written.
// The buffered rows a carried conv lane's threadgroup places: a chunk's
// carried rows and its own.
constant constexpr int kVerifyConvRows = 17;

template <typename T>
[[kernel]] void causal_conv1d_carried(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device int* replay       [[buffer(2)]],
    const device int* commit       [[buffer(3)]],
    const device int* slots        [[buffer(4)]],
    const constant int& lane0      [[buffer(5)]],
    const device T* weight         [[buffer(6)]],
    device float* conv_state       [[buffer(7)]],
    device T* y                    [[buffer(8)]],
    device T* land                 [[buffer(9)]],
    const constant int& channels   [[buffer(10)]],
    const constant int& conv_width [[buffer(11)]],
    const constant int& dilation   [[buffer(12)]],
    device uchar* slab             [[buffer(13)]],
    const device int* page_table   [[buffer(14)]],
    const constant uint& page_tokens [[buffer(15)]],
    const constant uint& page_bytes [[buffer(16)]],
    const constant uint& row_bytes [[buffer(17)]],
    const constant int& page_ints  [[buffer(18)]],
    const device ulong* map        [[buffer(19)]],
    const device int* ext_replay   [[buffer(20)]],
    uint2 pos [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint2 tg_at [[thread_position_in_threadgroup]],
    uint2 tg_width [[threads_per_threadgroup]]) {
  const int c = int(pos.x);
  const int r = int(pos.y);
  // The lanes before this one's extended rows, read side by side across the
  // simdgroup (one lane `r` a threadgroup row) and summed once, before any
  // thread of it leaves: a thread each read them all in turn, 63 at a
  // 64-lane fire's last lane.
  // A row's last simdgroup may be partial (a thread a channel): its
  // active lanes, the low ones, share the lanes between them.
  const int active = int(metal::simd_sum(1u));
  int before = 0;
  for (int j = int(simd_lane); j < r; j += active) {
    before += ext_replay[lane0 + j];
  }
  int begin = indptr[r] + metal::simd_sum(before);
  // Each buffered row's place once a threadgroup (a threadgroup row is one
  // lane), not a page walk a tap a thread: its rows from 0 to its own.
  threadgroup ulong row_at[kVerifyConvRows];
  {
    const int reps = min(replay[lane0 + r], kVerifyConvRows - 1);
    const device int* lane_pages = page_table + size_t(lane0 + r) * uint(page_ints);
    if (lane_pages[0] >= 0) {
      for (int e = int(tg_at.x); e <= reps; e += int(tg_width.x)) {
        row_at[e] = ulong(rs_buffered_row(slab, lane_pages, e, page_tokens, page_bytes, row_bytes) - slab);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= channels) {
    return;
  }
  begin -= replay[lane0 + r] - ext_replay[lane0 + r];
  const int rep = replay[lane0 + r];
  const int span = (indptr[r + 1] - indptr[r]) + rep;
  const device int* ids = slots + size_t(lane0 + r) * pie_state_pieces(map);
  if (indptr[r + 1] - indptr[r] != 1 || ids[0] < 0) {
    return;
  }
  const int width = conv_width;
  const int dil = dilation;
  const int hist = (width - 1) * dil + 1;
  const size_t chans = size_t(channels);
  const size_t col = size_t(c);
  const pie_state_column piece = pie_state_inner(map, ids, uint(c), uint(channels));
  const int own = indptr[r] - rep;
  const device int* pages = page_table + size_t(lane0 + r) * uint(page_ints);
  const int keep = min(commit[lane0 + r], span);
  // Its own input lands for the fires after this one, unless this fire
  // folds it into the window.
  const bool buffers = pages[0] >= 0 && keep < span;
  // A row past the table's (a carry longer than a chunk) walks its page.
  auto buffered = [&](int e) -> device T* {
    const ulong at = e < kVerifyConvRows
                         ? row_at[e]
                         : ulong(rs_buffered_row(slab, pages, e, page_tokens, page_bytes, row_bytes) - slab);
    return reinterpret_cast<device T*>(slab + at + col * sizeof(T));
  };
  auto tap = [&](int src) -> float {
    if (src < 0) {
      return pie_state_at(conv_state, piece)[size_t(hist + src) * piece.pitch + piece.col];
    }
    if (src < rep) {
      return float(*buffered(src));
    }
    return float(x[size_t(own + src) * chans + col]);
  };
  const int t = rep;
  float acc = 0.0f;
  for (int k = 0; k < width; ++k) {
    acc += tap(t - (width - 1 - k) * dil) * float(weight[col * size_t(width) + size_t(k)]);
  }
  const T out = T(causal_conv1d_silu(acc));
  y[size_t(begin + t) * chans + col] = out;
  land[size_t(own + t) * chans + col] = out;
  if (buffers) {
    *buffered(t) = x[size_t(own + t) * chans + col];
  }
  if (keep > 0) {
    float next[kConvFoldHeld];
    for (int s = 0; s < hist; ++s) {
      next[s] = tap(keep - hist + s);
    }
    for (int s = 0; s < hist; ++s) {
      pie_state_at(conv_state, piece)[size_t(s) * piece.pitch + piece.col] = next[s];
    }
  }
}

template [[host_name("causal_conv1d_carried_bfloat16")]]
[[kernel]] void causal_conv1d_carried<bfloat>(
    const device bfloat*, const device int*, const device int*, const device int*,
    const device int*, const constant int&, const device bfloat*, device float*,
    device bfloat*, device bfloat*, const constant int&, const constant int&,
    const constant int&, device uchar*, const device int*, const constant uint&,
    const constant uint&, const constant uint&, const constant int&, const device ulong*,
    const device int*, uint2, uint, uint2, uint2);
