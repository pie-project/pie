"""Records `frames.json`: the size `transformers`' `smart_resize` (Qwen2-VL's
processor, which Qwen 2.5-VL, 3-VL, 3.5 and 3.6 read stills with) gives each
still of a grid, its ties between two multiples included, and the size
PaddleOCR-VL's gives it, which first widens a side under 28.

    uv run --with transformers --with torch --with torchvision record.py
"""

import json
import pathlib

from transformers.models.paddleocr_vl.image_processing_paddleocr_vl import smart_resize as paddle
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

# The rule, then factor, min_pixels, max_pixels and min_side: what the chat
# drivers' `vision` frames a family's still by.
KINDS = [
    (smart_resize, 32, 65536, 16777216, None),
    (smart_resize, 28, 3136, 12845056, None),
    (paddle, 28, 112896, 1003520, 28),
]
SIDES = [1, 10, 14, 16, 27, 28, 31, 42, 48, 70, 80, 112, 148, 224, 333, 336, 400, 480, 500, 640, 720, 728, 1008, 1080, 1280, 1400, 1920, 4096, 6000]


def frame(h, w, kind):
    try:
        return list(kind[0](h, w, *kind[1:4]))
    except ValueError:
        return None


kinds = [
    {"factor": k[1], "min_pixels": k[2], "max_pixels": k[3], "min_side": k[4], "frames": [[frame(h, w, k) for w in SIDES] for h in SIDES]}
    for k in KINDS
]
out = json.dumps({"sides": SIDES, "kinds": kinds}, separators=(",", ":"))
pathlib.Path(__file__).with_name("frames.json").write_text(out.replace("]],", "]],\n") + "\n")
