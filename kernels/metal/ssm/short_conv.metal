// A short causal conv with no activation (`ssm.short_conv`, Inkling's and
// LFM3's): `causal_conv1d`'s state and its walk over a lane's rows, the conv's
// sum landed with the row's own input added back (`conv(x) + x`) where
// `adds_input`, else alone. Where `groups` is nonzero each row carries taps of
// its own (`coeff`, f32, `groups` runs of `conv_width` a row, laid as the
// weight's: the last tap the row's own input), each run added to the weight's
// taps of one of `groups` equal runs of channels (Inkling 2's dynamic conv on
// its full-attention layers' keys and values).
#include <metal_stdlib>
using namespace metal;

#include "../prim/state_map.h"
#include "../prim/kv_page.h"

#ifndef PIE_RS_SNAPSHOTS
#define PIE_RS_SNAPSHOTS 4
#endif

// Row `row`'s tap `k` of channel `c`.
template <typename T, typename K>
inline float short_conv_tap(const device T* weight, const device K* coeff, int groups,
                            int channels, int taps, int row, int c, int k) {
  float w = float(weight[size_t(c) * size_t(taps) + size_t(k)]);
  if (groups > 0) {
    const int g = c / (channels / groups);
    w += float(coeff[(size_t(row) * size_t(groups) + size_t(g)) * size_t(taps) + size_t(k)]);
  }
  return w;
}

// One step a lane: one row each, its state the lane's last `conv_width - 1`
// rows (the bank holds `conv_width`, the oldest the one this row drops).
template <typename T, typename K>
[[kernel]] void short_conv(
    const device T* x              [[buffer(0)]],
    const device T* weight         [[buffer(1)]],
    const device float* conv_state [[buffer(2)]],
    device float* new_conv_state   [[buffer(3)]],
    const device uint* slots       [[buffer(4)]],
    device T* y                    [[buffer(5)]],
    const constant int& channels   [[buffer(6)]],
    const constant int& conv_width [[buffer(7)]],
    const device K* coeff          [[buffer(8)]],
    const constant int& groups     [[buffer(9)]],
    const device ulong* map        [[buffer(10)]],
    const constant int& adds_input [[buffer(11)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x);
  const int r = int(pos.y);
  const size_t chans = size_t(channels);
  const size_t hist = size_t(conv_width);
  const pie_state_column piece =
      pie_state_inner(map, slots + size_t(r) * pie_state_pieces(map), uint(c), uint(channels));
  const auto state_in = pie_state_at(conv_state, piece);
  const auto state_out = pie_state_at(new_conv_state, piece);
  const size_t pitch = piece.pitch;
  const size_t pcol = piece.col;

  const float fresh = float(x[size_t(r) * chans + size_t(c)]);
  float acc = 0.0f;
  for (int k = 0; k + 1 < conv_width; ++k) {
    acc += state_in[size_t(k + 1) * pitch + pcol] *
           short_conv_tap(weight, coeff, groups, channels, conv_width, r, c, k);
  }
  acc += fresh * short_conv_tap(weight, coeff, groups, channels, conv_width, r, c, conv_width - 1);
  y[size_t(r) * chans + size_t(c)] = T(adds_input != 0 ? acc + fresh : acc);

  for (size_t k = 0; k + 1 < hist; ++k) {
    state_out[k * pitch + pcol] = state_in[(k + 1) * pitch + pcol];
  }
  state_out[(hist - 1) * pitch + pcol] = fresh;
}

// A lane's rows in runs of at least `run_rows`, one thread a channel, a lane
// and a run: `causal_conv1d_chunked`'s walk, its snapshots landed alike.
template <typename T, typename K>
[[kernel]] void short_conv_chunked(
    const device T* x              [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device T* weight         [[buffer(2)]],
    const device float* conv_state [[buffer(3)]],
    device float* new_conv_state   [[buffer(4)]],
    const device uint* slots       [[buffer(5)]],
    device T* y                    [[buffer(6)]],
    const constant int& channels   [[buffer(7)]],
    const constant int& conv_width [[buffer(8)]],
    const constant int& run_rows   [[buffer(9)]],
    const device int* snaps        [[buffer(10)]],
    const constant int& snap_lane0 [[buffer(11)]],
    const device K* coeff          [[buffer(12)]],
    const constant int& groups     [[buffer(13)]],
    const device ulong* map        [[buffer(14)]],
    const constant int& adds_input [[buffer(15)]],
    uint3 pos [[thread_position_in_grid]]) {
  const int c = int(pos.x);
  const int r = int(pos.y);
  const int begin = indptr[r];
  const int end = indptr[r + 1];
  if (end <= begin) {
    return;
  }
  const int span = end - begin;
  const int width = conv_width;
  const int hist = width;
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
  for (int t = first; t < last; ++t) {
    float acc = 0.0f;
    for (int k = 0; k < width; ++k) {
      const int src = t - (width - 1 - k);
      const float tap = (src < 0) ? state_in[size_t(hist + src) * pitch + pcol]
                                  : float(x[size_t(begin + src) * chans + col]);
      acc += tap * short_conv_tap(weight, coeff, groups, channels, width, begin + t, c, k);
    }
    const float own = adds_input != 0 ? float(x[size_t(begin + t) * chans + col]) : 0.0f;
    y[size_t(begin + t) * chans + col] = T(acc + own);
  }
  if (first != 0) {
    return;
  }
  if (snap_lane0 >= 0) {
    const device int* snap =
        snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS;
    for (int i = 0; i < PIE_RS_SNAPSHOTS && snap[i] > 0; ++i) {
      const auto into = pie_state_at(
          new_conv_state,
          pie_state_inner(map, snap + PIE_RS_SNAPSHOTS + i * int(pie_state_pieces(map)), uint(c),
                          uint(channels)));
      for (int s = 0; s < hist; ++s) {
        const int src = snap[i] - hist + s;
        into[size_t(s) * pitch + pcol] =
            (src < 0) ? state_in[size_t(hist + src) * pitch + pcol]
                      : float(x[size_t(begin + src) * chans + col]);
      }
    }
  }
  for (int s = 0; s < hist; ++s) {
    const int src = span - hist + s;
    state_out[size_t(s) * pitch + pcol] =
        (src < 0) ? state_in[size_t(hist + src) * pitch + pcol]
                  : float(x[size_t(begin + src) * chans + col]);
  }
}

#define instantiate_short_conv(name, itype, kname, ktype)                         \
  template [[host_name("short_conv_" #name #kname)]] [[kernel]] void               \
  short_conv<itype, ktype>(                                                        \
      const device itype*, const device itype*, const device float*, device float*, \
      const device uint*, device itype*, const constant int&, const constant int&,  \
      const device ktype*, const constant int&, const device ulong*,                \
      const constant int&, uint2);                                                  \
  template [[host_name("short_conv_chunked_" #name #kname)]] [[kernel]] void       \
  short_conv_chunked<itype, ktype>(                                                \
      const device itype*, const device int*, const device itype*,                  \
      const device float*, device float*, const device uint*, device itype*,        \
      const constant int&, const constant int&, const constant int&,                \
      const device int*, const constant int&, const device ktype*,                  \
      const constant int&, const device ulong*, const constant int&, uint3);

// The row's own taps in the rows' dtype, or in f32.
instantiate_short_conv(bfloat16, bfloat, , bfloat)
instantiate_short_conv(bfloat16, bfloat, _f32, float)
