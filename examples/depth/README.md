# depth

Estimates per-pixel depth from one or more images, writing `depth.png` (brighter
= nearer) and `depth.f32` (little-endian row-major floats).

## Single image

```bash
ztensor import <checkpoint> --arch depth_anything2.poem -a size=small -o depth.zt
cargo build -p depth --release   # from examples
pie run depth --file image=room.jpg -o ./out
```

- Response field `nearer` indicates depth ordering.
- With VGGT (`--arch vggt.poem -a size=1b`), outputs also include
  `confidence.f32` (and `x.f32`, `y.f32`, `z.f32` in camera space with
  `--head points`).

## Multi-view & point tracking (VGGT)

```bash
# Multi-view depth + camera poses (first image is world reference)
pie run depth --file a=left.jpg --file b=right.jpg -o ./out -- --image "a;b"

# Track 2D points from the first image across views
pie run depth --file a=left.jpg --file b=right.jpg -- --image "a;b" --points "120,80;300,95"
```

- Outputs are prefixed per image (`a-depth.png`, etc.).
- Each entry in `pictures` includes `camera` (`translation`, quaternion
  `rotation` `[x, y, z, w]`, and `[height, width]` `fov` in radians) and, when
  `--points` is passed, tracked `points` with `visibility` and `confidence`
  (0–1).
