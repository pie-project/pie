#!/usr/bin/env python3
"""Not for merge. How much slower a constrained token is than a free one.

    python3 constrained_probe.py --server target/release/pie-server --model QWEN3_0P6B_DIR --tree REPO

Starts the server (cuda:0 unless --device says) once for each run-ahead
setting: the default, then frames of one step with one in flight. Each serves
the same 100 tokens free, under a json_schema and under json_object, in turns,
so one load meets all three. Prints, for each setting and kind, the median ms
a token (its least and most), the CPU time and the time spent waiting for a
CPU of each server thread a token, and how many of the container's scheduler
periods were throttled (any at all spoils the wall times). Needs only the
standard library; stops the server it starts; leaves out.json and the logs in
--out.
"""

import argparse
import collections
import glob
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request

KINDS = ("free", "schema", "object")
TOKENS = 100
SETTINGS = {
    "default": "",
    "one step a frame, one in flight": "frame_size = 1\nframe_dispatch_depth = 1\n",
}


def throttled():
    """(periods, throttled periods) of this container, None where unstated."""
    for path in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat"):
        if os.path.exists(path):
            stat = dict(line.split() for line in open(path) if len(line.split()) == 2)
            if "nr_periods" in stat:
                return int(stat["nr_periods"]), int(stat["nr_throttled"])
    return None


def threads(pid):
    """Each thread's name, CPU ns and ns waiting for a CPU."""
    found = {}
    for task in glob.glob(f"/proc/{pid}/task/*"):
        try:
            cpu, wait, _ = map(int, open(task + "/schedstat").read().split())
            found[task] = (open(task + "/comm").read().strip(), cpu, wait)
        except OSError:
            pass
    return found


def ask(base, kind):
    body = {
        "model": "default",
        "temperature": 0,
        "max_tokens": TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "user", "content": "Write a long story about a lighthouse keeper in Brittany."}
        ],
    }
    if kind == "schema":
        schema = {
            "type": "object",
            "properties": {"story": {"type": "string"}},
            "required": ["story"],
            "additionalProperties": False,
        }
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": schema},
        }
    elif kind == "object":
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = last = tokens = None
    with urllib.request.urlopen(request, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            frame = json.loads(line[6:])
            now = time.perf_counter()
            if (frame.get("choices") or [{}])[0].get("delta", {}).get("content"):
                first, last = first or now, now
            tokens = (frame.get("usage") or {}).get("completion_tokens", tokens)
    if first is None or not tokens:
        raise SystemExit(f"{kind}: the reply had no content or no usage")
    return {
        "kind": kind,
        "tokens": tokens,
        "ms_a_token": 1000 * (last - first) / max(1, tokens - 1),
        "first_s": first - start,
        "load": os.getloadavg()[0],
    }


def measure(base, pid, rounds):
    for kind in KINDS:
        ask(base, kind), ask(base, kind)
    rows, spent = [], {kind: collections.defaultdict(lambda: [0, 0]) for kind in KINDS}
    before = throttled()
    for i in range(rounds):
        turn = i % len(KINDS)
        for kind in KINDS[turn:] + KINDS[:turn]:
            was = threads(pid)
            rows.append(ask(base, kind))
            for task, (name, cpu, wait) in threads(pid).items():
                old = was.get(task, (name, 0, 0))
                spent[kind][name][0] += cpu - old[1]
                spent[kind][name][1] += wait - old[2]
    after = throttled()
    periods = [b - a for a, b in zip(before, after)] if before else None
    medians = {}
    for kind in KINDS:
        own = [row for row in rows if row["kind"] == kind]
        ms = sorted(row["ms_a_token"] for row in own)
        total = sum(row["tokens"] for row in own)
        medians[kind] = statistics.median(ms)
        loads = [row["load"] for row in own]
        print(
            f"  {kind:7} {medians[kind]:6.1f} ms a token ({ms[0]:.1f} to {ms[-1]:.1f}), "
            f"{medians[kind] / medians['free']:.2f} of free, {own[0]['tokens']} tokens, "
            f"load {min(loads):.0f} to {max(loads):.0f}"
        )
        for name, (cpu, wait) in sorted(spent[kind].items(), key=lambda t: -t[1][0])[:8]:
            print(
                f"          {name:16} cpu {cpu / 1e6 / total:6.2f} ms, "
                f"waiting for a cpu {wait / 1e6 / total:6.2f} ms a token"
            )
    print(f"  throttled periods: {f'{periods[1]} of {periods[0]}' if periods else 'not stated here'}")
    return {
        "rows": rows,
        "throttled": periods,
        "threads_ns": {kind: dict(names) for kind, names in spent.items()},
    }


def main():
    parse = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parse.add_argument("--server", required=True, help="the pie-server binary (a release build)")
    parse.add_argument("--model", required=True, help="Qwen3 0.6B: its directory or artifact")
    parse.add_argument("--tree", default=".", help="the repository, the server's directory")
    parse.add_argument("--device", default="cuda:0")
    parse.add_argument("--budget-device", default="12000000000", help="bytes of the card")
    parse.add_argument("--port", type=int, default=18931)
    parse.add_argument("--rounds", type=int, default=12)
    parse.add_argument("--out", default="constrained-probe-out")
    args = parse.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    server, model = (str(pathlib.Path(p).resolve()) for p in (args.server, args.model))
    base, results = f"http://127.0.0.1:{args.port}", {}
    for i, (setting, runtime) in enumerate(SETTINGS.items()):
        config = out / f"config-{i}.toml"
        config.write_text(
            f'[server]\nlisten = "127.0.0.1:{args.port}"\n'
            f'[model]\nname = "default"\nsource = "{model}"\n'
            f'[runtime]\n{runtime}cache_dir = "{out}/cache"\n'
            f'[engine]\ntype = "cuda"\ndevice = ["{args.device}"]\n'
        )
        log = out / f"server-{i}.log"
        command = [server, "-c", str(config), "--budget-device", args.budget_device]
        command += ["--max-context", "16384", "--budget-host", "2000000000"]
        with open(log, "w") as sink:
            run = subprocess.Popen(command, cwd=args.tree, stdout=sink, stderr=sink)
        try:
            for _ in range(900):
                if run.poll() is not None:
                    raise SystemExit(f"the server ended as it started: see {log}")
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=5) as reply:
                        if b'"id"' in reply.read():
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise SystemExit(f"the server never answered: see {log}")
            print(f"{setting}:", flush=True)
            results[setting] = measure(base, run.pid, args.rounds)
        finally:
            run.terminate()
            try:
                run.wait(60)
            except subprocess.TimeoutExpired:
                run.kill()
                run.wait()
    (out / "out.json").write_text(json.dumps(results))


main()
