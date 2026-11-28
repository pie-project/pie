#!/usr/bin/env python3
"""Phase 3e Gate: 20-cycle `pie up -> infer -> pie down` RSS & GPU VRAM leak test.

Runs a live `pie node` supervisor against a real CUDA RTX PRO 4500 model
(`Qwen/Qwen3-0.6B`), executing 20 full lifecycle cycles of:
  1. `pie up` (spawns managed CUDA `pie serve` process group)
  2. Real HTTP `/v1/chat/completions` inference on GPU
  3. `pie down` (graceful SIGTERM process-group teardown + reap)
  4. `pie ps` (verifies 0 lingering managed models)

Enforces:
  - |RSS_20 - RSS_1| <= 4 MiB on the long-lived `pie node` supervisor
  - GPU VRAM delta after cycle 20 vs pre-cycle baseline == 0 MiB (0 leaked GPU bytes)
  - 0 lingering child processes
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PIE_BIN = os.environ.get("PIE_BIN", "/root/pie-dist/target/release/pie")
ARTIFACT_SRC = Path("/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B")
MODEL = os.environ.get("PIE_LEAK_MODEL", "Qwen/Qwen3-0.6B")
ENGINE = os.environ.get("PIE_LEAK_ENGINE", "cuda")
DEVICE = os.environ.get("PIE_LEAK_DEVICE", "cuda:0")
CYCLES = int(os.environ.get("PIE_LEAK_CYCLES", "20"))
PORT = int(os.environ.get("PIE_LEAK_PORT", "18741"))


def read_vm_rss_kib(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError(f"VmRSS not found for pid {pid}")


def read_gpu_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0].strip())


def count_children(pid: int) -> int:
    count = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("PPid:"):
                    if int(line.split()[1]) == pid:
                        count += 1
                    break
        except OSError:
            continue
    return count


def wait_node_ready(proc: subprocess.Popen, sock: Path, log_path: Path, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"pie node exited early ({proc.returncode}):\n{log_path.read_text(errors='replace')}")
        if sock.exists():
            return
        time.sleep(0.1)
    raise TimeoutError(f"pie node socket {sock} not created within {timeout_s}s")


def run_infer(port: int, cycle: int) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Reply with the number {cycle} in words."}],
            "max_tokens": 16,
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = obj["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    if not text.strip():
        raise RuntimeError(f"empty completion on cycle {cycle}: {obj}")
    return text.strip()


def main() -> int:
    if not Path(PIE_BIN).exists():
        raise FileNotFoundError(f"PIE_BIN not found: {PIE_BIN}")

    with tempfile.TemporaryDirectory(prefix="pie-node-leak-") as tmp:
        home = Path(tmp)
        art_dir = home / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        if ARTIFACT_SRC.exists():
            (art_dir / ARTIFACT_SRC.name).symlink_to(ARTIFACT_SRC)

        sock = home / "node.sock"
        node_log = home / "node.log"
        env = os.environ.copy()
        env["PIE_HOME"] = str(home)
        env["RUST_LOG"] = os.environ.get("RUST_LOG", "warn")

        gpu_baseline = read_gpu_mem_mib() if ENGINE == "cuda" else 0
        print(f"Baseline GPU memory: {gpu_baseline} MiB (engine={ENGINE}, cycles={CYCLES})", flush=True)

        with node_log.open("w") as lf:
            node_proc = subprocess.Popen(
                [PIE_BIN, "node", "--socket", str(sock)],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )

        rss_samples: list[int] = []
        gpu_samples: list[int] = []

        try:
            wait_node_ready(node_proc, sock, node_log)
            node_target = f"unix://{sock}"
            print(f"pie node PID={node_proc.pid} ready at {node_target}", flush=True)

            for cycle in range(1, CYCLES + 1):
                t0 = time.perf_counter()
                up_cmd = [
                    PIE_BIN,
                    "up",
                    MODEL,
                    "--name",
                    "leaktest",
                    "--engine",
                    ENGINE,
                    "--device",
                    DEVICE,
                    "--listen",
                    f"127.0.0.1:{PORT}",
                    "--max-context",
                    "512",
                    "--no-measure",
                    "--node",
                    node_target,
                ]
                subprocess.run(up_cmd, env=env, check=True, capture_output=True, text=True)

                text = run_infer(PORT, cycle)

                subprocess.run(
                    [PIE_BIN, "down", "leaktest", "--node", node_target],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )

                ps_out = subprocess.check_output(
                    [PIE_BIN, "ps", "--node", node_target],
                    env=env,
                    text=True,
                )
                if "(no managed models running)" not in ps_out:
                    raise RuntimeError(f"cycle {cycle}: model still listed in pie ps:\n{ps_out}")

                # Allow CUDA driver context release to settle.
                time.sleep(0.3)
                rss_kib = read_vm_rss_kib(node_proc.pid)
                gpu_mib = read_gpu_mem_mib() if ENGINE == "cuda" else 0
                kids = count_children(node_proc.pid)
                if kids != 0:
                    raise RuntimeError(f"cycle {cycle}: {kids} lingering child process(es) under pie node")

                rss_samples.append(rss_kib)
                gpu_samples.append(gpu_mib)
                dt = time.perf_counter() - t0
                print(
                    f"  cycle {cycle:02d}/{CYCLES}: {dt:.2f}s | node RSS={rss_kib / 1024:.2f} MiB | "
                    f"GPU={gpu_mib} MiB (delta={gpu_mib - gpu_baseline:+d}) | reply={text[:40]!r}",
                    flush=True,
                )

            rss_1 = rss_samples[0]
            rss_last = rss_samples[-1]
            rss_delta_mib = abs(rss_last - rss_1) / 1024.0
            gpu_delta_mib = gpu_samples[-1] - gpu_baseline

            print(
                f"\nSUMMARY ({CYCLES} cycles): RSS_1={rss_1 / 1024:.2f} MiB, "
                f"RSS_{CYCLES}={rss_last / 1024:.2f} MiB, |RSS_{CYCLES} - RSS_1|={rss_delta_mib:.2f} MiB (limit <= 4.00 MiB) | "
                f"GPU baseline={gpu_baseline} MiB, GPU_{CYCLES}={gpu_samples[-1]} MiB, delta={gpu_delta_mib:+d} MiB (limit == 0)",
                flush=True,
            )

            assert rss_delta_mib <= 4.0, f"RSS leak exceeded 4 MiB: {rss_delta_mib:.2f} MiB"
            assert gpu_delta_mib <= 0, f"GPU VRAM leaked: {gpu_delta_mib:+d} MiB"
            print("PASS: 20-cycle pie up -> infer -> pie down leak gate PASSED!", flush=True)
            return 0
        finally:
            node_proc.send_signal(signal.SIGTERM)
            try:
                node_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                node_proc.kill()
                node_proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
