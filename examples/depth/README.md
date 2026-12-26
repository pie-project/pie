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

VGGT reads several pictures of one scene together, the first the reference:

```bash
pie run depth --file a=left.jpg --file b=right.jpg -o ./out -- --image "a;b"
```

The answer is then `pictures`, one each in that order, and each file is named
after its picture (`a-depth.png`). A picture's `camera` is the pose of the
camera that took it, world to camera (x right, y down, z forward), the world
being the first picture's camera: `translation`, `rotation` a quaternion
`[x, y, z, w]`, and `fov` the angles in radians, height then width, of the
square the picture is padded to.
