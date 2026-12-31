#!/usr/bin/env python3
"""Teacher-forced logit comparison harness for Pie (`poem3` vs `main`).

Usage:
  1. Direct binary comparison (both branches built with `pie-doctor logits`):
       pie-doctor logits --model ./qwen3-0.6b.cuda.zt --tokens 151644,872,198,9707 \
           --prefill 1 --out poem3.jsonl --dump-logits poem3.f32
       python3 scripts/teacher-forced-compare.py diff main.jsonl poem3.jsonl \
           --logits-a main.f32 --logits-b poem3.f32

  2. Compare `pie-doctor logits` (or two servers) against an unmodified `main`
     `pie-server` instance over OpenAI `/v1/completions` (greedy + logprobs):
       python3 scripts/teacher-forced-compare.py serve \
           --url http://127.0.0.1:8080 --model Qwen/Qwen3-0.6B \
           --tokens 151644,872,198,9707 --prefill 1 --out main.jsonl
"""

import argparse
import json
import math
import struct
import sys
import urllib.request


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_f32_rows(path, steps, vocab):
    with open(path, "rb") as f:
        data = f.read()
    expected = steps * vocab * 4
    if len(data) != expected:
        raise ValueError(
            f"{path}: expected {expected} bytes ({steps} x {vocab} f32), got {len(data)}"
        )
    rows = []
    stride = vocab * 4
    fmt = f"<{vocab}f"
    for i in range(steps):
        rows.append(struct.unpack_from(fmt, data, i * stride))
    return rows


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def cmd_diff(args):
    a_rows = load_jsonl(args.a)
    b_rows = load_jsonl(args.b)
    if len(a_rows) != len(b_rows):
        print(
            f"ERROR: step count mismatch: {args.a}={len(a_rows)} vs {args.b}={len(b_rows)}",
            file=sys.stderr,
        )
        return 2

    n = len(a_rows)
    if n == 0:
        print("No steps to compare.")
        return 0

    full_a = full_b = None
    if args.logits_a and args.logits_b:
        vocab = int(a_rows[0]["vocab_size"])
        full_a = load_f32_rows(args.logits_a, n, vocab)
        full_b = load_f32_rows(args.logits_b, n, vocab)

    top1_match = 0
    first_div = None
    d_top1_logits = []
    d_top1_lps = []
    d_next_lps = []
    max_vocab_deltas = []
    sq_err_sum = 0.0
    vocab_count = 0

    header = f"{'pos':>4} {'phase':<7} {'top1_a':>8} {'top1_b':>8} {'match':>5} {'|dTop1Lp|':>10} {'|dNextLp|':>10}"
    if full_a is not None:
        header += f" {'max|dLogit|':>12}"
    print(header)
    print("-" * len(header))

    for i, (ra, rb) in enumerate(zip(a_rows, b_rows)):
        pos = ra.get("pos", i)
        phase = ra.get("phase", "?")
        ta = ra.get("top1_id", ra.get("top1_token"))
        tb = rb.get("top1_id", rb.get("top1_token"))
        same = ta == tb
        if same:
            top1_match += 1
        elif first_div is None:
            first_div = (pos, ta, tb)

        dt_lp = abs(float(ra.get("top1_logprob", 0.0)) - float(rb.get("top1_logprob", 0.0)))
        d_top1_lps.append(dt_lp)
        if "top1_logit" in ra and "top1_logit" in rb:
            d_top1_logits.append(abs(float(ra["top1_logit"]) - float(rb["top1_logit"])))

        dn_lp = None
        if ra.get("next_logprob") is not None and rb.get("next_logprob") is not None:
            dn_lp = abs(float(ra["next_logprob"]) - float(rb["next_logprob"]))
            d_next_lps.append(dn_lp)

        line = (
            f"{pos:>4} {phase:<7} {str(ta):>8} {str(tb):>8} "
            f"{'YES' if same else 'NO':>5} {dt_lp:>10.6f} "
            f"{(f'{dn_lp:.6f}' if dn_lp is not None else '-'):>10}"
        )
        if full_a is not None:
            va = full_a[i]
            vb = full_b[i]
            step_max = 0.0
            for x, y in zip(va, vb):
                d = abs(x - y)
                if d > step_max:
                    step_max = d
                sq_err_sum += d * d
            vocab_count += len(va)
            max_vocab_deltas.append(step_max)
            line += f" {step_max:>12.6f}"
        print(line)

    print()
    print(f"Summary ({n} positions):")
    print(f"  top-1 agreement : {top1_match}/{n} ({100.0 * top1_match / n:.2f}%)")
    if first_div is not None:
        print(f"  first top-1 diff: pos={first_div[0]} (a={first_div[1]} vs b={first_div[2]})")
    if d_top1_logits:
        print(
            f"  |dTop1Logit|    : p50={percentile(d_top1_logits, 0.5):.6f} "
            f"p95={percentile(d_top1_logits, 0.95):.6f} max={max(d_top1_logits):.6f}"
        )
    print(
        f"  |dTop1Logprob|  : p50={percentile(d_top1_lps, 0.5):.6f} "
        f"p95={percentile(d_top1_lps, 0.95):.6f} max={max(d_top1_lps):.6f}"
    )
    if d_next_lps:
        print(
            f"  |dNextLogprob|  : p50={percentile(d_next_lps, 0.5):.6f} "
            f"p95={percentile(d_next_lps, 0.95):.6f} max={max(d_next_lps):.6f}"
        )
    if max_vocab_deltas:
        rmse = math.sqrt(sq_err_sum / max(1, vocab_count))
        print(
            f"  full-vocab |dL| : max={max(max_vocab_deltas):.6f} "
            f"p95_step_max={percentile(max_vocab_deltas, 0.95):.6f} rmse={rmse:.6f}"
        )
    return 0


def cmd_serve(args):
    tokens = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    if not tokens:
        print("ERROR: --tokens is empty", file=sys.stderr)
        return 2
    prefill = max(1, min(args.prefill, len(tokens)))
    url = args.url.rstrip("/") + "/v1/completions"
    out_f = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for pos in range(prefill - 1, len(tokens)):
            prefix = tokens[: pos + 1]
            payload = {
                "model": args.model,
                "prompt": prefix,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": args.top_k,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            lp_info = choice.get("logprobs") or {}
            top_lps_list = lp_info.get("top_logprobs") or [{}]
            top_lps = top_lps_list[0] if top_lps_list else {}
            sorted_top = sorted(top_lps.items(), key=lambda kv: -float(kv[1]))
            top1_tok = sorted_top[0][0] if sorted_top else choice.get("text", "")
            top1_lp = float(sorted_top[0][1]) if sorted_top else float((lp_info.get("token_logprobs") or [0.0])[0] or 0.0)
            row = {
                "pos": pos,
                "input_token": tokens[pos],
                "phase": "prefill" if pos == prefill - 1 else "decode",
                "top1_token": top1_tok,
                "top1_logprob": top1_lp,
                "next_token_id": tokens[pos + 1] if pos + 1 < len(tokens) else None,
                "top_k": [{"token": k, "logprob": float(v)} for k, v in sorted_top],
            }
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
    finally:
        if args.out:
            out_f.close()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Compare two teacher-forced JSONL (and optional .f32) dumps")
    p_diff.add_argument("a", help="Baseline JSONL (e.g. main)")
    p_diff.add_argument("b", help="Candidate JSONL (e.g. poem3)")
    p_diff.add_argument("--logits-a", help="Optional baseline raw f32 logits binary")
    p_diff.add_argument("--logits-b", help="Optional candidate raw f32 logits binary")
    p_diff.set_defaults(func=cmd_diff)

    p_serve = sub.add_parser("serve", help="Collect teacher-forced top-1/logprobs from `pie-server` /v1/completions")
    p_serve.add_argument("--url", default="http://127.0.0.1:8080")
    p_serve.add_argument("--model", required=True)
    p_serve.add_argument("--tokens", required=True, help="Comma-separated token IDs")
    p_serve.add_argument("--prefill", type=int, default=1)
    p_serve.add_argument("--top-k", type=int, default=5)
    p_serve.add_argument("--timeout", type=float, default=60.0)
    p_serve.add_argument("--out", help="Output JSONL path (default: stdout)")
    p_serve.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
