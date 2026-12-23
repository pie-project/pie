#include "grid.h"
#include "../prim/state_map.h"

// `x_base` / `y_base`: `x`'s and `y`'s row 0 in the grids' fire-wide rows.


template <typename T>
[[kernel]] void upsample_nearest(
    const device T* x                 [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device T* y                       [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& ft           [[buffer(6)]],
    const constant uint& fh           [[buffer(7)]],
    const constant uint& fw           [[buffer(8)]],
    const constant uint& keep_first   [[buffer(9)]],
    const constant uint& x_base       [[buffer(10)]],
    const constant uint& y_base       [[buffer(11)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= channels) return;
  const size_t e = size_t(row) * size_t(channels) + size_t(col);
  SpatialClip og;
  const int fire_row = int(row) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = static_cast<T>(0.0f);
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  const int ti = keep_first != 0
      ? (o.t == 0 ? 0 : (o.t - 1) / int(ft) + 1)
      : o.t / int(ft);
  const int src = ravel(ig, ti, o.h / int(fh), o.w / int(fw));
  y[e] = x[size_t(src) * size_t(channels) + size_t(col)];
}

#define instantiate_upsample(name, itype)                                  \
  template [[host_name("upsample_nearest_" #name)]]                \
  [[kernel]] void upsample_nearest<itype>(                         \
      const device itype*, const device int*, device itype*,               \
      const device int*, const constant uint&, const constant uint&,       \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint2);

instantiate_upsample(bfloat16, bfloat)
instantiate_upsample(float32, float)

template <typename T>
[[kernel]] void pixel_shuffle(
    const device T* x                 [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device T* y                       [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& r1           [[buffer(6)]],
    const constant uint& r2           [[buffer(7)]],
    const constant uint& r3           [[buffer(8)]],
    const constant uint& trim_t       [[buffer(9)]],
    const constant uint& x_base       [[buffer(10)]],
    const constant uint& y_base       [[buffer(11)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= channels) return;
  const size_t e = size_t(row) * size_t(channels) + size_t(col);
  SpatialClip og;
  const int fire_row = int(row) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = static_cast<T>(0.0f);
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  const int ot = o.t + int(trim_t);
  const int src = ravel(ig, ot / int(r1), o.h / int(r2), o.w / int(r3));
  const int block = ((ot % int(r1)) * int(r2) + (o.h % int(r2))) * int(r3) + (o.w % int(r3));
  const uint r = r1 * r2 * r3;
  const uint c_in = channels * r;
  y[e] = x[size_t(src) * size_t(c_in) + size_t(col) * size_t(r) + size_t(block)];
}

#define instantiate_shuffle(name, itype)                                   \
  template [[host_name("pixel_shuffle_" #name)]]                   \
  [[kernel]] void pixel_shuffle<itype>(                            \
      const device itype*, const device int*, device itype*,               \
      const device int*, const constant uint&, const constant uint&,       \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint2);

instantiate_shuffle(bfloat16, bfloat)
instantiate_shuffle(float32, float)

template <typename T>
[[kernel]] void pixel_unshuffle(
    const device T* x                 [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device T* y                       [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& r1           [[buffer(6)]],
    const constant uint& r2           [[buffer(7)]],
    const constant uint& r3           [[buffer(8)]],
    const constant uint& x_base       [[buffer(9)]],
    const constant uint& y_base       [[buffer(10)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint r = r1 * r2 * r3;
  const uint c_out = channels * r;
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= c_out) return;
  const size_t e = size_t(row) * size_t(c_out) + size_t(col);
  SpatialClip og;
  const int fire_row = int(row) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = static_cast<T>(0.0f);
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  const uint cin = col / r;
  const uint block = col - cin * r;
  const uint i1 = block / (r2 * r3);
  const uint i2 = (block / r3) % r2;
  const uint i3 = block % r3;
  const int src = ravel(ig, o.t * int(r1) + int(i1), o.h * int(r2) + int(i2),
                        o.w * int(r3) + int(i3));
  y[e] = x[size_t(src) * size_t(channels) + size_t(cin)];
}

#define instantiate_unshuffle(name, itype)                                 \
  template [[host_name("pixel_unshuffle_" #name)]]                 \
  [[kernel]] void pixel_unshuffle<itype>(                          \
      const device itype*, const device int*, device itype*,               \
      const device int*, const constant uint&, const constant uint&,       \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, const constant uint&, uint2);

instantiate_unshuffle(bfloat16, bfloat)
instantiate_unshuffle(float32, float)

template <typename T>
[[kernel]] void avg_down(
    const device T* x                 [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device T* y                       [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& r1           [[buffer(6)]],
    const constant uint& r2           [[buffer(7)]],
    const constant uint& r3           [[buffer(8)]],
    const constant uint& group        [[buffer(9)]],
    const constant uint& x_base       [[buffer(10)]],
    const constant uint& y_base       [[buffer(11)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint r = r1 * r2 * r3;
  const uint c_out = channels * r / group;
  const uint n = tid.x;
  const uint row = tid.y;
  if (n >= c_out) return;
  const size_t e = size_t(row) * size_t(c_out) + size_t(n);
  SpatialClip og;
  const int fire_row = int(row) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = static_cast<T>(0.0f);
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  const int pad_t = (int(r1) - ig.t % int(r1)) % int(r1);
  float acc = 0.0f;
  for (uint j = 0; j < group; ++j) {
    const uint q = n * group + j;
    const uint cin = q / r;
    const uint block = q - cin * r;
    const uint i1 = block / (r2 * r3);
    const uint i2 = (block / r3) % r2;
    const uint i3 = block % r3;
    const int ti = o.t * int(r1) + int(i1) - pad_t;
    if (ti < 0) continue;
    const int src = ravel(ig, ti, o.h * int(r2) + int(i2), o.w * int(r3) + int(i3));
    acc += float(x[size_t(src) * size_t(channels) + size_t(cin)]);
  }
  y[e] = static_cast<T>(acc / float(group));
}

#define instantiate_avg_down(name, itype)                                  \
  template [[host_name("avg_down_" #name)]]                        \
  [[kernel]] void avg_down<itype>(                                 \
      const device itype*, const device int*, device itype*,               \
      const device int*, const constant uint&, const constant uint&,       \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint2);

instantiate_avg_down(bfloat16, bfloat)

template <typename T>
[[kernel]] void cache_gather(
    const device T* slab              [[buffer(0)]],
    const device int* slot_ids        [[buffer(1)]],
    const device int* grid            [[buffer(2)]],
    device T* cache                   [[buffer(3)]],
    const constant uint& clips        [[buffer(4)]],
    const constant uint& frames       [[buffer(5)]],
    const constant uint& channels     [[buffer(6)]],
    const constant uint& slot_stride  [[buffer(7)]],
    const device ulong* map           [[buffer(8)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= channels) return;
  const size_t at_out = size_t(row) * size_t(channels) + size_t(col);

  int base = 0;
  int found = -1;
  int plane = 1;
  int at = 0;
  for (uint l = 0; l < clips; ++l) {
    const SpatialClip c = clip_at(grid, int(l));
    const int rows = int(frames) * clip_plane(c);
    if (int(row) < at + rows) {
      base = at;
      found = int(l);
      plane = clip_plane(c);
      break;
    }
    at += rows;
  }
  if (found < 0) {
    cache[at_out] = static_cast<T>(0.0f);
    return;
  }
  const size_t local = size_t(row - uint(base)) * size_t(channels) + size_t(col);
  if (local >= size_t(slot_stride)) {
    cache[at_out] = static_cast<T>(0.0f);
    return;
  }
  // A slot is `[frames][plane][channels]`, cut into pieces of whole frames.
  const uint f = (row - uint(base)) / uint(plane);
  const ulong frame = ulong(plane) * ulong(channels);
  cache[at_out] =
      pie_state_atom(slab, map, slot_ids + size_t(found) * pie_state_pieces(map), f,
                     frame)[local - ulong(f) * frame];
}

template <typename T>
[[kernel]] void cache_store(
    const device T* x                 [[buffer(0)]],
    const device T* cache             [[buffer(1)]],
    const device int* slot_ids        [[buffer(2)]],
    const device int* grid            [[buffer(3)]],
    device T* slab                    [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& frames       [[buffer(6)]],
    const constant uint& channels     [[buffer(7)]],
    const constant uint& slot_stride  [[buffer(8)]],
    const constant uint& x_base       [[buffer(9)]],
    const device ulong* map           [[buffer(10)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= channels) return;

  int base = 0;
  int found = -1;
  SpatialClip g;
  int at = 0;
  for (uint l = 0; l < clips; ++l) {
    const SpatialClip c = clip_at(grid, int(l));
    const int rows = int(frames) * clip_plane(c);
    if (int(row) < at + rows) {
      base = at;
      g = c;
      found = int(l);
      break;
    }
    at += rows;
  }
  if (found < 0) return;
  g.off -= int(x_base);
  const int local_row = int(row) - base;
  const size_t local = size_t(local_row) * size_t(channels) + size_t(col);
  if (local >= size_t(slot_stride)) return;
  const int plane = clip_plane(g);
  const int f = local_row / plane;
  const int hw = local_row - f * plane;

  const int src_t = g.t - int(frames) + f;
  T value;
  if (src_t >= 0) {
    value = x[(size_t(g.off) + size_t(src_t) * size_t(plane) + size_t(hw)) * size_t(channels)
              + size_t(col)];
  } else {
    value = cache[(size_t(base) + size_t(f + g.t) * size_t(plane) + size_t(hw))
                      * size_t(channels)
                  + size_t(col)];
  }
  const ulong frame = ulong(plane) * ulong(channels);
  pie_state_atom(slab, map, slot_ids + size_t(found) * pie_state_pieces(map), uint(f),
                 frame)[local - ulong(f) * frame] = value;
}

#define instantiate_cache_gather(name, itype)                              \
  template [[host_name("cache_gather_" #name)]]                    \
  [[kernel]] void cache_gather<itype>(                             \
      const device itype*, const device int*, const device int*,           \
      device itype*, const constant uint&, const constant uint&,           \
      const constant uint&, const constant uint&, const device ulong*,     \
      uint2);

instantiate_cache_gather(bfloat16, bfloat)

#define instantiate_cache_store(name, itype)                               \
  template [[host_name("cache_store_" #name)]]                     \
  [[kernel]] void cache_store<itype>(                              \
      const device itype*, const device itype*, const device int*,         \
      const device int*, device itype*, const constant uint&,              \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, const device ulong*, uint2);

instantiate_cache_store(bfloat16, bfloat)

// torch's bilinear source along an axis of `n_in` read at `o` of `n_out`:
// the two taps and the far one's weight.
inline void bilinear_taps(int n_in, int n_out, int o, bool align,
                          thread int& lo, thread int& hi, thread float& f) {
  float src;
  if (align) {
    src = n_out > 1 ? float(o) * float(n_in - 1) / float(n_out - 1) : 0.0f;
  } else {
    src = max((float(o) + 0.5f) * float(n_in) / float(n_out) - 0.5f, 0.0f);
  }
  lo = min(int(src), n_in - 1);
  hi = min(lo + 1, n_in - 1);
  f = src - float(lo);
}

// Each frame's plane resampled bilinearly onto `o_grid`'s extent, the frames
// kept.
[[kernel]] void resize_bilinear(
    const device bfloat* x            [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant uint& align        [[buffer(6)]],
    const constant uint& x_base       [[buffer(7)]],
    const constant uint& y_base       [[buffer(8)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const size_t e = size_t(tid.y) * channels + tid.x;
  SpatialClip og;
  const int fire_row = int(tid.y) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = 0.0bf;
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  if (ig.h <= 0 || ig.w <= 0 || og.t > ig.t) {
    y[e] = 0.0bf;
    return;
  }
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  int h0, h1, w0, w1;
  float a, b;
  bilinear_taps(ig.h, og.h, o.h, align != 0, h0, h1, a);
  bilinear_taps(ig.w, og.w, o.w, align != 0, w0, w1, b);
  const device bfloat* from = x + tid.x;
  const float x00 = float(from[size_t(ravel(ig, o.t, h0, w0)) * channels]);
  const float x01 = float(from[size_t(ravel(ig, o.t, h0, w1)) * channels]);
  const float x10 = float(from[size_t(ravel(ig, o.t, h1, w0)) * channels]);
  const float x11 = float(from[size_t(ravel(ig, o.t, h1, w1)) * channels]);
  const float top = x00 + (x01 - x00) * b;
  const float bottom = x10 + (x11 - x10) * b;
  y[e] = bfloat(top + (bottom - top) * a);
}

// Each channel's largest value over its `r1 x r2 x r3` block (`avg_down`'s
// box): a clip's time axis padded at its front to whole blocks, a padded
// frame holding nothing the max reads.
[[kernel]] void max_down(
    const device bfloat* x            [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const device int* o_grid          [[buffer(3)]],
    const constant uint& channels     [[buffer(4)]],
    const constant uint& clips        [[buffer(5)]],
    const constant int& r1            [[buffer(6)]],
    const constant int& r2            [[buffer(7)]],
    const constant int& r3            [[buffer(8)]],
    const constant uint& x_base       [[buffer(9)]],
    const constant uint& y_base       [[buffer(10)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const size_t e = size_t(tid.y) * channels + tid.x;
  SpatialClip og;
  const int fire_row = int(tid.y) + int(y_base);
  const int l = clip_of(o_grid, int(clips), fire_row, og);
  if (l < 0) {
    y[e] = 0.0bf;
    return;
  }
  SpatialClip ig = clip_at(grid, l);
  ig.off -= int(x_base);
  const SpatialVoxel o = unravel(og, fire_row - og.off);
  const int pad_t = (r1 - ig.t % r1) % r1;
  float best = -INFINITY;
  for (int t = max(o.t * r1 - pad_t, 0); t < (o.t + 1) * r1 - pad_t; ++t) {
    for (int h = o.h * r2; h < (o.h + 1) * r2; ++h) {
      for (int w = o.w * r3; w < (o.w + 1) * r3; ++w) {
        best = max(best, float(x[size_t(ravel(ig, t, h, w)) * channels + tid.x]));
      }
    }
  }
  y[e] = bfloat(best);
}

// A tiling of each frame's plane into `wh x ww` windows (an axis of 0: one
// window across it), padded at the bottom and right to whole windows: the
// window-major rows run clip by clip, frame by frame, window by window, each
// window's rows in raster order (`poem_ir::Tiling`).
struct Tiles {
  int wh;
  int ww;
  int nh;
  int nw;

  int windows(SpatialClip g) const { return g.t * nh * nw; }
  int per() const { return wh * ww; }
};

inline Tiles tiles_of(SpatialClip g, int wh, int ww) {
  Tiles s;
  s.wh = wh > 0 ? wh : g.h;
  s.ww = ww > 0 ? ww : g.w;
  s.nh = s.wh > 0 ? (g.h + s.wh - 1) / s.wh : 0;
  s.nw = s.ww > 0 ? (g.w + s.ww - 1) / s.ww : 0;
  return s;
}

// `x`'s raster rows window-major, a padding row (or a row past every clip's)
// zero. `y`'s rows start at the first clip's.
[[kernel]] void windows(
    const device bfloat* x            [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const constant uint& channels     [[buffer(3)]],
    const constant uint& clips        [[buffer(4)]],
    const constant int& wh            [[buffer(5)]],
    const constant int& ww            [[buffer(6)]],
    const constant uint& x_base       [[buffer(7)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const size_t e = size_t(tid.y) * channels + tid.x;
  y[e] = 0.0bf;
  int local = int(tid.y);
  for (uint l = 0; l < clips; ++l) {
    const SpatialClip g = clip_at(grid, int(l));
    const Tiles s = tiles_of(g, wh, ww);
    const int rows = s.windows(g) * s.per();
    if (local < rows) {
      const int window = local / s.per();
      const int in = local % s.per();
      const int at = window % (s.nh * s.nw);
      const int h = at / s.nw * s.wh + in / s.ww;
      const int w = at % s.nw * s.ww + in % s.ww;
      if (h < g.h && w < g.w) {
        const int src = ravel(g, window / (s.nh * s.nw), h, w) - int(x_base);
        y[e] = x[size_t(src) * channels + tid.x];
      }
      return;
    }
    local -= rows;
  }
}

// Each window's first window-major row, then the end of the last, repeated
// to the bounds' end.
[[kernel]] void window_bounds(
    const device int* grid            [[buffer(0)]],
    device int* indptr                [[buffer(1)]],
    const constant uint& clips        [[buffer(2)]],
    const constant int& wh            [[buffer(3)]],
    const constant int& ww            [[buffer(4)]],
    uint k                            [[thread_position_in_grid]]) {
  int base = 0;
  int local = int(k);
  for (uint l = 0; l < clips; ++l) {
    const SpatialClip g = clip_at(grid, int(l));
    const Tiles s = tiles_of(g, wh, ww);
    const int here = min(local, s.windows(g));
    base += here * s.per();
    local -= here;
    if (local == 0) break;
  }
  indptr[k] = base;
}

// `windows`' inverse: each raster row of `grid` from its window-major row,
// the padding dropped.
[[kernel]] void unwindows(
    const device bfloat* x            [[buffer(0)]],
    const device int* grid            [[buffer(1)]],
    device bfloat* y                  [[buffer(2)]],
    const constant uint& channels     [[buffer(3)]],
    const constant uint& clips        [[buffer(4)]],
    const constant int& wh            [[buffer(5)]],
    const constant int& ww            [[buffer(6)]],
    const constant uint& y_base       [[buffer(7)]],
    const constant uint& x_rows       [[buffer(8)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const size_t e = size_t(tid.y) * channels + tid.x;
  SpatialClip g;
  const int fire_row = int(tid.y) + int(y_base);
  const int l = clip_of(grid, int(clips), fire_row, g);
  if (l < 0) {
    y[e] = 0.0bf;
    return;
  }
  int base = 0;
  for (int k = 0; k < l; ++k) {
    const SpatialClip before = clip_at(grid, k);
    const Tiles s = tiles_of(before, wh, ww);
    base += s.windows(before) * s.per();
  }
  const Tiles s = tiles_of(g, wh, ww);
  const SpatialVoxel v = unravel(g, fire_row - g.off);
  const int window = (v.t * s.nh + v.h / s.wh) * s.nw + v.w / s.ww;
  const int src = base + window * s.per() + v.h % s.wh * s.ww + v.w % s.ww;
  y[e] = uint(src) < x_rows ? x[size_t(src) * channels + tid.x] : 0.0bf;
}
