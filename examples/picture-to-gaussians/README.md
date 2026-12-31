# picture-to-gaussians

A picture of one object to 3D Gaussians, `object.ply`, as Gaussian splat
viewers read it. The object is told from its background by a mask, a picture
of the same size, white on it and black elsewhere
([`promptable-segmentation`](../promptable-segmentation) draws one). No mesh
is made.

A Gaussian is 236 bytes, so 600,000 are a 140 MB file and the most the model
reads, 32,768 cells of 64, are 495 MB; the program holds it twice and the
server once more, for every request in flight.

FLiTo is imported from a directory of its checkpoint. The import fetches what
other releases hold (`hf`, of `pip install huggingface_hub`), or says the
commands that do: `model.safetensors` of `facebook/dinov2-with-registers-large`
and `ckpts/ss_dec_conv3d_16l8_fp16.safetensors` of
`microsoft/TRELLIS-image-large`.
Apple licenses its weights for non-commercial research only.

```bash
ztensor import <directory> --arch flito.poem -a size=1step -o flito.zt
cargo build -p picture-to-gaussians --release   # from examples
pie run picture-to-gaussians --file image=chair.png --file mask=chair_mask.png -o ./out
```
