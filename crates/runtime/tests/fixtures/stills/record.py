#!/usr/bin/env python3
"""Records how reference processors lay a still on its padded canvas.

    uv run --with torch --with torchvision --with 'transformers==5.27.1' \\
        --with numpy --with pillow crates/runtime/tests/fixtures/stills/record.py

Each source still is drawn by `still`, which the test that reads these
(`a_padded_still_is_its_processor_s`) draws alike. Writes, beside itself,
`stills.json` and a PNG of each canvas: the whole of it, or for a large one
`BLOCKS` of its 28-pixel blocks stacked in the order `blocks` lists them.

- `glm5_next_*`: zai-org/GLM-5.3-Flash's processor, configured by the
  release's `processor_config.json` at the commit below, its
  `pixel_values` put back together and their normalization undone;
- `openpi_*` and `lerobot_*`: lerobot's `resize_with_pad_torch` (Pi0) and
  `resize_with_pad` (SmolVLA), at the commit below;
- `pil_*`: Pillow's `ImageOps.pad` (Unlimited-OCR's global view).
"""

import json
import pathlib
import re
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

HERE = pathlib.Path(__file__).parent
GLM = "https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/processor_config.json"
LEROBOT = "https://raw.githubusercontent.com/huggingface/lerobot/15b19df7dbdbe00781a3b4c0dd2fbad0571e76da/src/lerobot/policies/common/vla_utils.py"
BLOCK = 28
BLOCKS = 48


def fetched(url):
    with urllib.request.urlopen(url) as reply:
        return reply.read().decode()


def still(h, w):
    """Red a ramp across, green hard-edged squares over a ramp down, blue
    rings ever finer from the top left."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    ring = (x * x + y * y) // 64 % 256
    rgb = [x * 255 // w, (x // 9 + y // 9) % 2 * 180 + y * 75 // h, np.where(ring < 128, ring, 255 - ring) * 2]
    return np.stack(rgb, -1).astype(np.uint8)


def glm():
    config = json.loads(fetched(GLM))["image_processor"]
    config.pop("image_processor_type")
    return Glm5NextImageProcessor(**config)


def glm_canvas(processor, rgb):
    out = processor(images=[Image.fromarray(rgb)], return_tensors="pt")
    _, gh, gw = out["image_grid_thw"][0].tolist()
    p, m = processor.patch_size, processor.merge_size
    # Both of a patch's frames are the still.
    v = out["pixel_values"].reshape(gh // m, gw // m, m, m, 3, processor.temporal_patch_size, p, p)
    assert torch.equal(v[:, :, :, :, :, 0], v[:, :, :, :, :, 1])
    v = v[:, :, :, :, :, 0].permute(0, 2, 5, 1, 3, 6, 4).reshape(gh * p, gw * p, 3)
    v = v * torch.tensor(processor.image_std) + torch.tensor(processor.image_mean)
    return (v * 255).round().to(torch.uint8).numpy()


def lerobot():
    source = fetched(LEROBOT)
    scope = {"torch": torch, "F": torch.nn.functional, "Tensor": torch.Tensor}
    for name in ("resize_with_pad_torch", "resize_with_pad"):
        exec(re.search(rf"^def {name}\(.*?(?=^\S(?!.*->.*:$)|\Z)", source, re.M | re.S).group(0), scope)
    return scope


def main():
    rows = []

    def record(name, rgb, canvas):
        row = {"name": name, "still": list(rgb.shape[:2]), "canvas": list(canvas.shape[:2])}
        if canvas.size > 2_000_000:
            rows_, cols = canvas.shape[0] // BLOCK, canvas.shape[1] // BLOCK
            at = [i * 7919 % (rows_ * cols) for i in range(BLOCKS - 1)] + [rows_ * cols - 1]
            row["blocks"] = [[i // cols, i % cols] for i in at]
            canvas = np.concatenate([canvas[r * BLOCK :][:BLOCK, c * BLOCK :][:, :BLOCK] for r, c in row["blocks"]])
        Image.fromarray(canvas).save(HERE / f"{name}.png", optimize=True)
        rows.append(row)

    processor = glm()
    for h, w in [(480, 640), (512, 512), (90, 70), (2400, 3600)]:
        record(f"glm5_next_{h}x{w}", still(h, w), glm_canvas(processor, still(h, w)))
    ours = lerobot()
    for h, w, side in [(150, 200, 112), (40, 30, 112), (720, 1280, 224)]:
        floats = torch.from_numpy(still(h, w)).permute(2, 0, 1)[None].float() / 255
        for name, out in [
            ("openpi", ours["resize_with_pad_torch"](floats, side, side)),
            ("lerobot", ours["resize_with_pad"](floats, side, side, pad_value=0)),
        ]:
            bytes_ = (out[0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            record(f"{name}_{h}x{w}", still(h, w), bytes_)
        padded = ImageOps.pad(Image.fromarray(still(h, w)), (side, side), color=(127, 127, 127))
        record(f"pil_{h}x{w}", still(h, w), np.asarray(padded))
    (HERE / "stills.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
