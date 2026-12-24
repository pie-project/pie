# depth

The depth of each pixel of a picture: `depth.png` (nearer is brighter) and
`depth.f32`, the model's own numbers, a little-endian f32 a pixel of the
picture, row by row.

```bash
ztensor import <checkpoint> --arch depth_anything2.poem -a size=small -o depth.zt
cargo build -p depth --release   # from examples
pie run depth --file image=room.jpg -o ./out
```

The answer's `nearer` says which way the numbers run. VGGT (`--arch vggt.poem
-a size=1b`) also gives each pixel's `confidence.f32`, and with `--head points`
its `x.f32`, `y.f32` and `z.f32` in the camera's space.
