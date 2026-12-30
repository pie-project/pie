#!/usr/bin/env python3
"""Agentic loops under a low, moving device budget, on a hybrid model in
the flexible memory mode (the shard's VM pool): every request ends, served
or failed by name, and none waits with nothing in flight (the planner's
"the queue's head fits the pool alone and is unserved with nothing in
flight", the field's stall on qwen3.8-27b).

Start the server first, its budget forced low and its pressure read from a
file this script moves:

    PIE_PRESSURE_FILE=/tmp/pie-pressure pie-server --config budget_stall.toml

with, in the config, a hybrid model (qwen3.8-27b, or a smaller qwen3.5 /
qwen3.6 hybrid) and `[engine.memory] budget_device` a little past the
weights, so a few lanes' kv and state fill it. Then:

    tests/budget_stall/e2e.py --pressure-file /tmp/pie-pressure --procs 4

Each process runs `--steps` steps of a short reply and `--tool-min` to
`--tool-max` tokens of tool output. The pressure file swings between
`--low` and `--high` every `--swing` seconds, so the stated budget falls
under what is held and recovers, mid-fire. Exit 0: every process ended,
each either served or failed with a named error (`[starved]`,
`[tiers_full]`, ...). Exit 1: a process made no progress for
`--quiet-for` seconds (the server's log then names the stalled head)."""
import argparse, asyncio, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "packages/python/client/src"))
from pie_client import PieClient

a = argparse.ArgumentParser()
a.add_argument("--uri", default="ws://127.0.0.1:8080")
a.add_argument("--pressure-file", required=True)
a.add_argument("--procs", type=int, default=4)
a.add_argument("--steps", type=int, default=12)
a.add_argument("--system", type=int, default=2000)
a.add_argument("--reply", type=int, default=48)
a.add_argument("--tool-min", type=int, default=1500)
a.add_argument("--tool-max", type=int, default=4000)
a.add_argument("--low", type=float, default=0.2)
a.add_argument("--high", type=float, default=0.85)
a.add_argument("--swing", type=float, default=0.7)
a.add_argument("--quiet-for", type=float, default=120.0)
a.add_argument("--seed", type=int, default=1)
args = a.parse_args()

NAMED = ("[starved]", "[tiers_full]", "[admission_refused]")


async def swing(path, stop):
    rng = random.Random(args.seed)
    while not stop.is_set():
        Path(path).write_text(f"{rng.uniform(args.low, args.high):.3f}\n")
        await asyncio.sleep(args.swing * rng.uniform(0.5, 1.5))
    Path(path).write_text("0\n")


async def one(c, prog, i, ends):
    inp = {"seed": args.seed * 100 + i, "system": args.system, "steps": args.steps,
           "reply": args.reply, "tool_min": args.tool_min, "tool_max": args.tool_max}
    try:
        out = await (await c.launch_process(prog, input=json.dumps(inp))).result()
        out = json.loads(out) if isinstance(out, str) else out
        ends[i] = ("served", out.get("context"))
    except Exception as error:  # the process's error text
        text = str(error)
        ends[i] = ("named" if any(code in text for code in NAMED) else "error", text[:300])


async def main():
    c = PieClient(args.uri)
    await c.connect()
    prog = await c.install_program_bytes((HERE / "inferlet.py").read_bytes(), "budget-stall.py")
    stop = asyncio.Event()
    mover = asyncio.create_task(swing(args.pressure_file, stop))
    ends = {}
    tasks = [asyncio.create_task(one(c, prog, i, ends)) for i in range(args.procs)]
    seen, last = 0, time.monotonic()
    hung = False
    while not all(t.done() for t in tasks):
        await asyncio.sleep(1.0)
        if len(ends) != seen:
            seen, last = len(ends), time.monotonic()
        elif time.monotonic() - last > args.quiet_for:
            # Detection only: the server's log names the head it holds.
            hung = True
            break
    stop.set()
    await mover
    for i in range(args.procs):
        print(f"proc {i}: {ends.get(i, ('NO END', 'waiting with no end'))}", flush=True)
    for t in tasks:
        t.cancel()
    await c.close()
    bad = hung or any(end[0] == "error" for end in ends.values())
    print("FAIL" if bad else "PASS", flush=True)
    sys.exit(1 if bad else 0)


asyncio.run(main())
