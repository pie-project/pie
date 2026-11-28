#!/usr/bin/env python3
"""Track D Real Serving Gate 1:
Real `pie serve` CPU E2E with >= 64 generated tokens + concurrent multi-prompt
requests across `PP=1xTP=1`, `PP=2xTP=1`, and `PP=2xTP=2`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PIE_BIN = os.environ.get("PIE_BIN", "/root/pie-dist/target/release/pie")
PIE_HOME = Path(os.environ.get("PIE_CPU_E2E_HOME", "/tmp/pie-cpu-e2e-home"))
ARTIFACT_SRC = Path("/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B")
PORT = int(os.environ.get("PIE_CPU_E2E_PORT", "18631"))
MODEL = os.environ.get("PIE_CPU_E2E_MODEL", "Qwen/Qwen3-0.6B")
MAX_TOKENS = int(os.environ.get("PIE_CPU_E2E_MAX_TOKENS", "64"))


def ensure_home(port: int) -> None:
    PIE_HOME.mkdir(parents=True, exist_ok=True)
    art_dir = PIE_HOME / "artifacts"
    art_dir.mkdir(exist_ok=True)
    target = art_dir / "Qwen--Qwen3-0.6B"
    if not target.exists() and ARTIFACT_SRC.exists():
        target.symlink_to(ARTIFACT_SRC)

    (PIE_HOME / "config.toml").write_text(
        f"""[server]
listen = "127.0.0.1:{port}"
[model]
name = "default"
source = "{MODEL}"
[engine]
type = "cpu"
device = ["cpu:0"]
max_context = 512
[sandbox]
allow_fs = false
allow_network = false
"""
    )


def wait_ready(proc: subprocess.Popen, log_path: Path, timeout_s: float = 300.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3500:]
            raise RuntimeError(f"pie serve exited early ({proc.returncode}):\n{tail}")
        if log_path.exists():
            txt = log_path.read_text(errors="replace")
            if "Server ready" in txt:
                return
            if "panicked" in txt:
                raise RuntimeError(f"pie serve panicked:\n{txt[-3500:]}")
        time.sleep(0.5)
    raise TimeoutError(f"pie serve did not become ready in {timeout_s}s")


def complete(port: int, prompt: str, max_tokens: int) -> tuple[str, int]:
    body = json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = obj["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    usage = obj.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens", 0))
    return text, completion_tokens


def run_case(pp: int, tp: int, prompts: list[str]) -> list[tuple[str, int]]:
    ensure_home(PORT)
    log_path = Path(f"/tmp/pie-cpu-e2e-pp{pp}-tp{tp}.log")
    if log_path.exists():
        log_path.unlink()

    env = os.environ.copy()
    env["PIE_HOME"] = str(PIE_HOME)
    env["RUST_LOG"] = os.environ.get("RUST_LOG", "info")

    cmd = [
        PIE_BIN,
        "--config",
        str(PIE_HOME / "config.toml"),
        "serve",
        "--pp",
        str(pp),
        "--tp",
        str(tp),
    ]
    print(f"=== Starting {' '.join(cmd)} (concurrent={len(prompts)}, max_tokens={MAX_TOKENS}) ===", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w") as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_ready(proc, log_path)
        print(f"  ready in {time.perf_counter() - t0:.2f}s", flush=True)
        ts = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            futs = [ex.submit(complete, PORT, p, MAX_TOKENS) for p in prompts]
            results = [f.result() for f in futs]
        dt = time.perf_counter() - ts
        print(f"  completed {len(prompts)} concurrent prompts in {dt:.2f}s:", flush=True)
        for idx, (text, toks) in enumerate(results):
            print(f"    prompt[{idx}] ({toks} tok, {len(text)} chars): {text[:120]!r}...", flush=True)
        return results
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        time.sleep(0.5)


def main() -> int:
    prompts = [
        "Explain pipeline parallelism in distributed LLM inference step by step.",
        "List five key properties of a binary search tree and explain each.",
        "Write a concise summary of how TCP congestion control works.",
    ]
    oracle = run_case(1, 1, prompts)
    for idx, (_txt, toks) in enumerate(oracle):
        assert toks >= 64, f"prompt[{idx}] generated only {toks} tokens (< 64)"

    pp2 = run_case(2, 1, prompts)
    pp2_tp2 = run_case(2, 2, prompts)

    ok = True
    oracle_texts = [t for t, _ in oracle]
    pp2_texts = [t for t, _ in pp2]
    pp2_tp2_texts = [t for t, _ in pp2_tp2]

    if pp2_texts != oracle_texts:
        print("FAIL: PP=2xTP=1 mismatch!")
        for i, (a, b) in enumerate(zip(oracle_texts, pp2_texts)):
            if a != b:
                print(f"  prompt[{i}]:\n    oracle={a!r}\n    pp2   ={b!r}")
        ok = False
    else:
        print(f"PASS: pie serve --pp 2 matches PP=1xTP=1 100% identically across {len(prompts)} concurrent 64-token prompts!")

    if pp2_tp2_texts != oracle_texts:
        print("FAIL: PP=2xTP=2 mismatch!")
        for i, (a, b) in enumerate(zip(oracle_texts, pp2_tp2_texts)):
            if a != b:
                print(f"  prompt[{i}]:\n    oracle ={a!r}\n    pp2_tp2={b!r}")
        ok = False
    else:
        print(f"PASS: pie serve --pp 2 --tp 2 matches PP=1xTP=1 100% identically across {len(prompts)} concurrent 64-token prompts!")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
