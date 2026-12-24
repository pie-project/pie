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

    int replicate;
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
  // Past a spatial edge: the edge voxel where the axis replicates.
  if (hi < 0 || hi >= in.h) {
    if ((g.replicate & 2) == 0) return -1;
    hi = min(max(hi, 0), in.h - 1);
  }
  if (wi < 0 || wi >= in.w) {
    if ((g.replicate & 4) == 0) return -1;
    wi = min(max(wi, 0), in.w - 1);
  }
  int ti = o.t * g.st - g.pt + it * g.dt;
  if (ti < 0) {
    if (g.causal != 0 && g.has_cache != 0) {
      from_cache = true;
      return cache_base + ((ti + g.pt) * in.h + hi) * in.w + wi;
    }
    if ((g.replicate & 1) == 0) return -1;
    ti = 0;
  }
  if (ti >= in.t) {

    if (g.causal != 0 || (g.replicate & 1) == 0) return -1;
    ti = in.t - 1;
  }
  return ravel(in, ti, hi, wi);
}

#endif
