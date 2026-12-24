# promptable-segmentation

Masks from point and box prompts with SAM 2.1 (`facebook/sam2.1-hiera-tiny`).
Answers each mask's predicted IoU and area, and sends the masks as PNGs at the
picture's size.

```bash
ztensor import <checkpoint> --arch sam2.poem -a size=tiny -o sam2-tiny.zt
cargo build -p promptable-segmentation --release   # from examples
pie run promptable-segmentation --file image=truck.jpg -o ./out -- --points 500,375
pie run promptable-segmentation --file image=truck.jpg -o ./out -- --box 75,275,1725,850 --multimask
```

Points are `x,y;x,y` in the picture's pixels, with `--labels 1;0` (1 on the
object, 0 off it; all 1 if unstated). `--multimask` answers the three masks of
an ambiguous prompt in place of the one the model is surest of.
