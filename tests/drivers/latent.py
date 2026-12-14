#!/usr/bin/env python3
"""The latent driver against text-to-media, on a server that has both
installed (drivers/latent as `latent`, examples/text-to-media as
`text-to-media`; driver-e2e.sh's PIE_E2E_INSTALL), both launched raw.

A picture is not byte-reproducible run to run (device numerics), so the
gate is a tolerance drawn from text-to-media itself:

1. text-to-media N times, each its own tenant: every pair's mean |Δ| and
   PSNR; the worst of them is the self-variance bound.
2. the driver M times: every driver/text-to-media pair must keep
   mean |Δ| <= worst * 1.5 and PSNR >= worst PSNR - 1 dB.
3. a negative control: text-to-media at seed + 1, which the bound must
   tell apart (reported).
4. the inputs each hands the host (`trace: true`: shape, seeds, schedule,
   guidance, prompt tokens, passes) must be the same, byte for byte.
5. the reply's shape (b64_json, n, created) and its refusals.
6. timing, alternated (ABAB).

    uv run --with pillow --with numpy tests/drivers/latent.py BASE [--n 5] [--m 3] [--abab 4]
"""
import argparse
import base64
import io
import itertools
import json
import math
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

PROMPT = "a red fox sitting in fresh snow, morning light"
SIZE = 512
SEED = 0


def launch(base, name, inp, tenant):
    """The process's return value and the files it sent, by name."""
    msg = {"type": "launch_process", "corr_id": 1, "inferlet": name, "input": json.dumps(inp),
           "capture_outputs": True, "props": {}, "session": None, "files": {}}
    req = urllib.request.Request(base + "/v1/generate", data=json.dumps(msg).encode(),
                                 headers={"content-type": "application/json",
                                          "x-pie-identity": f"{tenant}/latent-gate"})
    value, files, bufs, error = None, {}, {}, None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            m = json.loads(line[6:])
            if m.get("type") == "process_event":
                if m["event"] == "return":
                    value = m.get("value")
                elif m["event"] == "error":
                    error = m.get("value")
            elif m.get("type") == "file":
                buf = bufs.setdefault(m["file_hash"], bytearray())
                buf += bytes(m["chunk_data"])
                if m["chunk_index"] == m["total_chunks"] - 1:
                    files[m.get("name") or m["file_hash"]] = bytes(buf)
    if value is None:
        raise RuntimeError(f"{name}: no return value ({error})")
    return value, files


def pixels(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float64)


def diff(a, b):
    d = np.abs(a - b)
    mse = float((d ** 2).mean())
    return float(d.mean()), (math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse))


def t2m(base, tenant, seed=SEED, trace=False):
    inp = {"prompt": PROMPT, "width": SIZE, "height": SIZE, "seed": seed, "trace": trace}
    value, files = launch(base, "text-to-media", inp, tenant)
    out = json.loads(value) if isinstance(value, str) else value
    return pixels(files[out["file"]]), out


def driver(base, tenant, body):
    envelope = {"method": "POST", "path": "/v1/images/generations", "body": body}
    value, _ = launch(base, "latent", envelope, tenant)
    return json.loads(value)


def driver_png(base, tenant, trace=False):
    reply = driver(base, tenant, {"prompt": PROMPT, "size": f"{SIZE}x{SIZE}", "seed": SEED,
                                  "response_format": "b64_json", "trace": trace})
    return pixels(base64.b64decode(reply["data"][0]["b64_json"])), reply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--abab", type=int, default=4)
    a = ap.parse_args()
    ok = True

    ref = [t2m(a.base, f"t2m-{i}")[0] for i in range(a.n)]
    pairs = [diff(x, y) for x, y in itertools.combinations(ref, 2)]
    for (i, j), (mad, psnr) in zip(itertools.combinations(range(a.n), 2), pairs):
        print(f"text-to-media {i} / {j}: mean|d| {mad:.4f}, PSNR {psnr:.2f} dB")
    worst_mad = max(p[0] for p in pairs)
    worst_psnr = min(p[1] for p in pairs)
    print(f"self-variance (text-to-media x{a.n}): mean|d| worst {worst_mad:.4f}, PSNR worst {worst_psnr:.2f} dB")
    bound_mad, bound_psnr = worst_mad * 1.5, worst_psnr - 1
    print(f"bound: mean|d| <= {bound_mad:.4f}, PSNR >= {bound_psnr:.2f} dB")

    for j in range(a.m):
        d, _ = driver_png(a.base, f"drv-{j}")
        for i, r in enumerate(ref):
            mad, psnr = diff(d, r)
            good = mad <= bound_mad and psnr >= bound_psnr
            ok &= good
            print(f"driver {j} / text-to-media {i}: mean|d| {mad:.4f}, PSNR {psnr:.2f} dB {'ok' if good else 'OUT'}")

    neg, _ = t2m(a.base, "t2m-neg", seed=SEED + 1)
    mad, psnr = diff(neg, ref[0])
    told = mad > bound_mad and psnr < bound_psnr
    print(f"negative control (seed+1): mean|d| {mad:.4f}, PSNR {psnr:.2f} dB "
          f"{'told apart' if told else 'NOT TOLD APART'}")
    ok &= told

    _, out = t2m(a.base, "trace-t2m", trace=True)
    _, reply = driver_png(a.base, "trace-drv", trace=True)
    want = json.dumps(out["trace"], sort_keys=True)
    got = json.dumps(reply["trace"], sort_keys=True)
    same = want == got
    ok &= same
    print(f"input trace: {'same' if same else 'DIFFERENT'} ({len(want)} bytes; "
          f"{len(out['trace']['passes'])} passes, {len(out['trace']['timesteps'])} timesteps)")
    if not same:
        print("  text-to-media:", want[:600])
        print("  driver:       ", got[:600])

    two = driver(a.base, "shape", {"prompt": PROMPT, "size": "256x256", "n": 2})
    shape = (set(two) == {"created", "data"} and isinstance(two["created"], int)
             and len(two["data"]) == 2 and all(set(d) == {"b64_json"} for d in two["data"])
             and all(Image.open(io.BytesIO(base64.b64decode(d["b64_json"]))).size == (256, 256)
                     for d in two["data"]))
    seeds_differ = two["data"][0]["b64_json"] != two["data"][1]["b64_json"]
    print(f"shape (n=2, 256x256): {'ok' if shape else 'WRONG'}; the two pictures differ: {seeds_differ}")
    ok &= shape and seeds_differ
    for body, param in [({"prompt": PROMPT, "response_format": "url"}, "response_format"),
                        ({"prompt": ""}, "prompt"), ({"prompt": PROMPT, "n": 0}, "n")]:
        try:
            r = driver(a.base, "refuse", body)
            print(f"refusal {param}: NOT REFUSED {str(r)[:100]}")
            ok = False
        except RuntimeError as e:
            print(f"refusal {param}: refused ({str(e)[:120]})")

    times = {"text-to-media": [], "driver": []}
    for r in range(a.abab):
        for who in ("text-to-media", "driver"):
            t = time.monotonic()
            (t2m if who == "text-to-media" else driver_png)(a.base, f"abab-{who}-{r}")
            times[who].append(time.monotonic() - t)
    for who, ts in times.items():
        mean = sum(ts) / len(ts)
        sd = (sum((x - mean) ** 2 for x in ts) / len(ts)) ** 0.5
        print(f"timing {who}: {mean:.3f} +- {sd:.3f} s ({', '.join(f'{x:.3f}' for x in ts)})")

    print("GATE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
