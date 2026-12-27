# promptable-segmentation

Masks from point and box prompts with SAM 2.1 (`facebook/sam2.1-hiera-tiny`),
of a picture or of an object followed through a clip. Answers each mask's
object score, predicted IoU and area, and sends the masks as PNGs at the
picture's size.

```bash
ztensor import <checkpoint> --arch sam2.poem -a size=tiny -o sam2-tiny.zt
cargo build -p promptable-segmentation --release   # from examples
pie run promptable-segmentation --file image=truck.jpg -o ./out -- --points 500,375
pie run promptable-segmentation --file image=truck.jpg -o ./out -- --box 75,275,1725,850 --multimask
ffmpeg -i in.mp4 -pix_fmt yuv420p clip.y4m
pie run promptable-segmentation --file image=clip.y4m -o ./out -- --points 500,375
```

Points are `x,y;x,y` in the picture's pixels, with `--labels 1;0` (1 on the
object, 0 off it; all 1 if unstated). `--multimask` answers the three masks of
an ambiguous prompt in place of the one the model is surest of. A clip's (a
y4m or a GIF) prompts are on its first frame, and each frame answers a mask,
`mask_<frame>.png`, empty where the object is out of sight.
