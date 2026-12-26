"""Compares what `zz_others` and `zz_marks` dumped on two engines: `zz_compare.py DIR`."""

import os
import sys

import numpy as np

DIR = sys.argv[1]
# The lanes of each fire of `zz_ringed::past_the_ring`, a row of logits a lane.
LANES = np.array([lane for fire in [(0,), (0,), (1,)] + [(0, 1)] * 47 for lane in fire])
FAMILIES = (
    [(f, "ringed") for f in ("deepseek4", "ernie5", "hunyuan4")]
    + [("deepseek4", "floored")]
    + [(f, "other") for f in ("muse_spark", "inkling2", "inkling", "minimax_m3", "deepseek3", "glm5_next")]
)
# These pick blocks or groups by score, so one row may tip on a near tie.
PICKS = ("minimax_m3", "deepseek3", "glm5_next")
# What is let through whatever CUDA's own drift is: the ring test's own bound.
FLOOR = 0.03


def rows(name, count):
    path = os.path.join(DIR, name)
    return np.fromfile(path, dtype=np.float32).reshape(count, -1).astype(np.float64) if os.path.exists(path) else None


def apart(a, b):
    """Each row's widest gap over that row's widest logit."""
    return np.abs(a - b).max(-1) / np.maximum(np.abs(b).max(-1), 1e-3)


def say(x):
    return f"worst {x.max():.4f} median {np.median(x):.4f}"


for family, kind in FAMILIES:
    vulkan, cuda, fresh = (
        rows(name, len(LANES))
        for name in (f"{family}-{kind}.bin", f"cuda-{family}-{kind}.bin", f"cuda-{family}-{kind}-fresh.bin")
    )
    print(f"== {family} {kind}")
    if vulkan is None or cuda is None or fresh is None:
        print("   NOT JUDGED: no dump of", [n for n, v in (("vulkan", vulkan), ("cuda", cuda), ("fresh", fresh)) if v is None])
        continue
    if not all(np.isfinite(v).all() for v in (vulkan, cuda, fresh)):
        print("   BAD: a value is not finite")
        continue
    own, off = apart(cuda, fresh), apart(vulkan, cuda)
    other = apart(np.roll(cuda, 2, 0), cuda)
    limit = max(FLOOR, 2 * own.max())
    over = np.flatnonzero(off > limit)
    print(f"   CUDA, several fires against one: {say(own)}")
    print(f"   Vulkan against CUDA: long lane {say(off[LANES == 0])}, short lane {say(off[LANES == 1])}")
    print(f"   another step's row, for scale: median {np.median(other):.3f}")
    if limit > np.median(other) / 4:
        print("   NOT JUDGED: CUDA's own drift is as wide as the gap between two steps")
    elif not len(over):
        print(f"   GOOD: every row within {limit:.4f}")
    elif family in PICKS and len(over) <= 3:
        print(f"   LOOK: rows {over.tolist()} past {limit:.4f}, {off[over].round(3).tolist()}: a pick may have tipped")
    else:
        print(f"   BAD: {len(over)} rows past {limit:.4f}, first {over[:6].tolist()} of lanes {LANES[over[:6]].tolist()}")

# A picture, a text, six steps of both, a picture beside a step, six more, the
# first picture unmarked.
vulkan, cuda = rows("marks.bin", 29), rows("cuda-marks.bin", 29)
print("== unlimited_ocr marks")
if vulkan is None or cuda is None:
    print("   NOT JUDGED: a dump is missing")
else:
    off = apart(vulkan, cuda)
    read = [apart(v[:1], v[28:])[0] for v in (vulkan, cuda)]
    print(f"   Vulkan against CUDA: {say(off)}; marked against unmarked: Vulkan {read[0]:.3f}, CUDA {read[1]:.3f}")
    if min(read) < 10 * FLOOR:
        print("   NOT JUDGED: the marks move the answer too little to tell")
    else:
        print("   GOOD" if off.max() <= FLOOR else f"   BAD: rows {np.flatnonzero(off > FLOOR).tolist()}")
