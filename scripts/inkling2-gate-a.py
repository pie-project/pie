#!/usr/bin/env python3
"""Gate A for Inkling-2-Mini: Pie's teacher-forced logits against the
transformers reference (`inkling2-hf-reference.py`).

  pie debug logits --model <artifact.zt> --tokens <ids{i} comma-joined> \
      --prefill 1 --dump-logits pie{i}.f32
  inkling2-gate-a.py ref.npz 0:pie0.f32 1:pie1.f32 ...

Each dump holds one f32 row a position (`--prefill 1`). Prints per prompt and
overall: top-1 agreement, |Δ logprob| of the reference's top-1, and the
logits' relative RMS error.
"""
import sys

import numpy as np


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def main():
    ref = np.load(sys.argv[1])
    agree = total = 0
    deltas, rels = [], []
    for arg in sys.argv[2:]:
        i, path = arg.split(":", 1)
        want = ref[f"logits{i}"]
        got = np.fromfile(path, dtype=np.float32).reshape(-1, want.shape[1])[: want.shape[0]]
        a = 0
        for h, p in zip(want, got):
            t = int(h.argmax())
            a += int(p.argmax() == t)
            deltas.append(abs(logsoftmax(h)[t] - logsoftmax(p)[t]))
            rels.append(np.sqrt(((p - h) ** 2).mean() / (h ** 2).mean()))
        agree += a
        total += len(got)
        print(f"prompt {i}: top1 {a}/{len(got)}")
    d, r = np.array(deltas), np.array(rels)
    print(
        f"top1 {agree}/{total}  |dlogprob| max {d.max():.4f} mean {d.mean():.4f}  "
        f"rel_rmse max {r.max():.4f} mean {r.mean():.4f}"
    )


if __name__ == "__main__":
    main()
