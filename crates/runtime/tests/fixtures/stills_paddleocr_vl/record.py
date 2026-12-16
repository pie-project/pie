"""Records how PaddleOCR-VL 1.8's processor resizes a still, thin ones it
first widens included: beside itself, a PNG of each as resized, its
`pixel_values` put back together and their normalization undone.

    uv run --with torch --with torchvision --with 'transformers==5.27.1' \
        --with numpy --with pillow record.py

Each source still is drawn by `still`, which the test that reads these
(`a_still_is_resized_as_paddleocr_vl_resizes_it`) draws alike.
"""

import json
import pathlib
import urllib.request

import numpy as np
import torch
from PIL import Image
from transformers.models.paddleocr_vl.image_processing_paddleocr_vl import PaddleOCRVLImageProcessor

HERE = pathlib.Path(__file__).parent
CONFIG = "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/resolve/104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5/preprocessor_config.json"


def still(h, w):
    """Red a ramp across, green hard-edged squares over a ramp down, blue
    rings."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    ring = (x * x + y * y) // 64 % 256
    rgb = [x * 255 // w, (x // 9 + y // 9) % 2 * 180 + y * 75 // h, np.where(ring < 128, ring, 255 - ring) * 2]
    return np.stack(rgb, -1).astype(np.uint8)


with urllib.request.urlopen(CONFIG) as reply:
    config = json.load(reply)
known = ("image_mean", "image_std", "max_pixels", "merge_size", "min_pixels", "patch_size", "resample", "temporal_patch_size")
processor = PaddleOCRVLImageProcessor(**{k: config[k] for k in known})
for h, w in [(1, 148), (148, 1), (27, 27), (28, 28), (120, 200)]:
    out = processor(images=[Image.fromarray(still(h, w))], return_tensors="pt")
    _, gh, gw = out["image_grid_thw"][0].tolist()
    p = processor.patch_size
    v = out["pixel_values"].reshape(gh, gw, 3, p, p).permute(0, 3, 1, 4, 2).reshape(gh * p, gw * p, 3)
    v = v * torch.tensor(processor.image_std) + torch.tensor(processor.image_mean)
    image = (v * 255).round().to(torch.uint8).numpy()
    print(h, w, image.shape)
    Image.fromarray(image).save(HERE / f"{h}x{w}.png", optimize=True)
