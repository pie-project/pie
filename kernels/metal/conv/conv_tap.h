#ifndef PIE_CONV_TAP_METAL
#define PIE_CONV_TAP_METAL

#include "grid.h"

struct ConvGeom {
    int c_in;
    int c_out;
    int kt, kh, kw;
    int st, sh, sw;

    int pt;
    int ph, pw;

    int causal;

    int replicate, reflect;
    int clips;
    int rows_out;

    int has_cache;

    int dt, dh, dw;
};

// The first cached voxel of clip `clip`: each clip before it holds `pt` frames.
inline int conv_cache_base(thread const ConvGeom& g, const device int* grid, int clip) {
  if (g.has_cache == 0) return 0;
  int planes = 0;
  for (int j = 0; j < clip; ++j) planes += clip_plane(clip_at(grid, j));
  return planes * g.pt;
}

// Where an index `at` past an edge of an axis of `n` reads: the edge voxel, or
// the one mirrored inside it, the edge not repeated (torch's `reflect`), where
// `reflect` is set. Clamped into the axis: no clip too small to mirror is served.
inline int conv_past_edge(int at, int n, int reflect) {
  if (reflect != 0) at = at < 0 ? -at : 2 * (n - 1) - at;
  return min(max(at, 0), n - 1);
}

inline int conv_tap_row(
    thread ConvGeom& g,
    SpatialClip in,
    SpatialVoxel o,
    int cache_base,
    int it, int ih, int iw,
    thread bool& from_cache) {
  from_cache = false;
  int hi = o.h * g.sh - g.ph + ih * g.dh;
  int wi = o.w * g.sw - g.pw + iw * g.dw;
  const int padded = g.replicate | g.reflect;
  if (hi < 0 || hi >= in.h) {
    if ((padded & 2) == 0) return -1;
    hi = conv_past_edge(hi, in.h, g.reflect & 2);
  }
  if (wi < 0 || wi >= in.w) {
    if ((padded & 4) == 0) return -1;
    wi = conv_past_edge(wi, in.w, g.reflect & 4);
  }
  int ti = o.t * g.st - g.pt + it * g.dt;
  if (ti < 0) {
    if (g.causal != 0 && g.has_cache != 0) {
      from_cache = true;
      return cache_base + ((ti + g.pt) * in.h + hi) * in.w + wi;
    }
    if ((padded & 1) == 0) return -1;
    ti = conv_past_edge(ti, in.t, g.reflect & 1);
  } else if (ti >= in.t) {
    if (g.causal != 0 || (padded & 1) == 0) return -1;
    ti = conv_past_edge(ti, in.t, g.reflect & 1);
  }
  return ravel(in, ti, hi, wi);
}

#endif
