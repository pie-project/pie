#ifndef PIE_VOXEL_WINDOW_H
#define PIE_VOXEL_WINDOW_H
#include "../conv/grid.h"

// What `attn.voxel_window`'s launches read (`kernels_metal::attn::voxel_window`).
struct VoxelWindow {
  int3 window;
  int clips;
  int rows;
  int width;
  // The fire-wide row of the planes' first, and the launch's first of theirs.
  int base;
  int first;
  float sm_scale;
};

#define PIE_VOXEL_WINDOW_ARGS                                                                      \
  const constant int &window_t [[buffer(5)]], const constant int &window_h [[buffer(6)]],          \
      const constant int &window_w [[buffer(7)]], const constant int &clips [[buffer(8)]],         \
      const constant int &rows [[buffer(9)]], const constant int &width [[buffer(10)]],            \
      const constant int &base [[buffer(11)]], const constant int &first [[buffer(12)]],           \
      const constant float &sm_scale [[buffer(13)]]
#define PIE_VOXEL_WINDOW_TYPES                                                                     \
  const constant int &, const constant int &, const constant int &, const constant int &,          \
      const constant int &, const constant int &, const constant int &, const constant int &,      \
      const constant float &
#define PIE_VOXEL_WINDOW                                                                           \
  VoxelWindow{int3(window_t, window_h, window_w), clips, rows, width, base, first, sm_scale}

// The first of the cells that cell `at` of `n` reads through a side of `window`.
inline int box_from(int at, int window, int n) {
  return clamp(at - window / 2, 0, n - min(window, n));
}

// Sixteen keys along the width, from the voxel `[t, h, w]`.
struct VoxelRun {
  int t, h, w;
};

// One voxel of a tile: its row, whether the clip holds it, and its box.
struct VoxelBox {
  int row;
  bool live;
  int t, h, w;
  int3 sides;

  bool holds(VoxelRun run, int key) const {
    const int at = run.w + key;
    return run.t >= t && run.t < t + sides.x && run.h >= h && run.h < h + sides.y && at >= w &&
           at < w + sides.z;
  }
};

// Sixteen voxels of a clip that share their keys: four frames of four along
// the width, cut from the clip's own first voxel, so that a voxel's keys are
// walked in one order whatever rows a launch covers. A tile is its first
// voxel's row's; every other row is some tile's and launches nothing.
struct VoxelTile {
  SpatialClip clip;
  SpatialVoxel corner;
  int3 window;
  // Its boxes' sides, no wider than the clip, and their union.
  int3 sides;
  int t0, t1, h0, h1, w0, w1;

  bool at(const device int *grid, const thread VoxelWindow &p, int nth) {
    const int row = p.first + nth;
    if (row >= p.rows || clip_of(grid, p.clips, row + p.base, clip) < 0)
      return false;
    clip.off -= p.base;
    corner = unravel(clip, row - clip.off);
    if ((corner.t & 3) != 0 || (corner.w & 3) != 0)
      return false;
    window = p.window;
    sides = min(window, int3(clip.t, clip.h, clip.w));
    t0 = box_from(corner.t, window.x, clip.t);
    t1 = box_from(min(corner.t + 4, clip.t) - 1, window.x, clip.t) + sides.x;
    h0 = box_from(corner.h, window.y, clip.h);
    h1 = h0 + sides.y;
    w0 = box_from(corner.w, window.z, clip.w);
    w1 = box_from(min(corner.w + 4, clip.w) - 1, window.z, clip.w) + sides.z;
    return true;
  }

  // Its voxel `nth`: past the clip's end, the nearest it holds, not `live`.
  VoxelBox box(int nth) const {
    const int t = corner.t + nth / 4, w = corner.w + nth % 4;
    VoxelBox of;
    of.live = t < clip.t && w < clip.w;
    const int tt = min(t, clip.t - 1), ww = min(w, clip.w - 1);
    of.row = ravel(clip, tt, corner.h, ww);
    of.t = box_from(tt, window.x, clip.t);
    of.h = h0;
    of.w = box_from(ww, window.z, clip.w);
    of.sides = sides;
    return of;
  }

  // The runs that cover the union of its boxes, in order.
  VoxelRun first() const { return {t0, h0, w0}; }
  bool holds(VoxelRun run) const { return run.t < t1; }
  void step(thread VoxelRun &run) const {
    run.w += 16;
    if (run.w >= w1) {
      run.w = w0;
      if (++run.h >= h1) {
        run.h = h0;
        ++run.t;
      }
    }
  }
  int row(VoxelRun run) const { return ravel(clip, run.t, run.h, run.w); }
};
#endif
