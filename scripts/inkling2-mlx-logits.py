#!/usr/bin/env python3
"""mlx-lm's logits over a teacher-forced text, the reference
`the_packed_inkling_2_experts_answer_mlx_lm` (backend-metal) holds Pie's to.

mlx-lm serves mlx-community's Inkling-2-Mini-4bit with its experts packed as
released (NVFP4 and MXFP8, dequantized inside its kernels); with its
activations in f32 it is an exact reading of the same planes that neither of
Pie's deployments shares.

Usage:
  python3 scripts/inkling2-mlx-logits.py <release dir> <out file> [steps (32)]

Writes, little-endian: u32 tokens, u32 steps, u32 vocab; the tokens (u32);
then `steps` rows of `vocab` f32 logits, the last `steps` positions'.
"""

import struct
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load

TEXT = (
    "The lighthouse keeper climbed the spiral stairs each evening, counting the "
    "one hundred and twelve steps as his father had taught him. At the top he "
    "trimmed the wick, polished the great lens, and watched the fishing boats "
    "turn for home before the tide came in. Some nights the fog rolled so thick "
    "that the beam seemed to stop an arm's length from the glass, and on those "
    "nights he sounded the horn until dawn."
)


def main():
    release, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    model, tokenizer = load(release)
    # Activations in f32: the codes and scales stay packed (mlx-lm dequantizes
    # them inside its kernels), so the reference carries no bfloat rounding.
    model.set_dtype(mx.float32)
    tokens = tokenizer.encode(TEXT, add_special_tokens=False)
    logits = model(mx.array([tokens])).astype(mx.float32)
    mx.eval(logits)
    rows = logits[0, -steps:, :]
    vocab = rows.shape[-1]
    with open(out, "wb") as f:
        f.write(struct.pack("<III", len(tokens), steps, vocab))
        f.write(struct.pack(f"<{len(tokens)}I", *tokens))
        f.write(np.array(rows, dtype="<f4").tobytes())


if __name__ == "__main__":
    main()
