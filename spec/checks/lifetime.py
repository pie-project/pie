"""Generate short event histories with Z3 and replay them on the actual shard."""
from pathlib import Path
import re
import subprocess

# Same domain as pie-project/design at 68c99ff, engineering/examples/checks/traces.py.
# One retire at most, fresh uses before retirement, consistent reports after admission.
EVENTS = (
    "retire", "track(1)", "track(2)", "Unknown(1)", "Unknown(2)",
    "Stopped(1)", "Stopped(2)", "NeverSubmitted(1)", "NeverSubmitted(2)",
)


def seen(event, end):
    """Has the event occurred before this position?"""
    if not end:
        return "false"
    return "(or " + " ".join(f"(= e{t} {event})" for t in range(end)) + ")"


def histories(depth):
    with subprocess.Popen(
        ["z3", "-in"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as solver:
        def send(command):
            print(command, file=solver.stdin, flush=True)

        def read():
            line = solver.stdout.readline().strip()
            if not line or line.startswith("(error"):
                raise RuntimeError(f"Unexpected Z3 response {line!r}")
            return line

        for t in range(depth):
            send(f"(declare-const e{t} Int)")
            send(f"(assert (and (<= 0 e{t}) (<= e{t} 8)))")
            send(f"(assert (=> (= e{t} 0) (not {seen(0, t)})))")
            for i in (1, 2):
                fresh = f"(not (or {seen(0, t)} {seen(i, t)}))"
                send(f"(assert (=> (= e{t} {i}) {fresh}))")
                for report in (i + 2, i + 4, i + 6):
                    send(f"(assert (=> (= e{t} {report}) {seen(i, t)}))")
                send(f"(assert (not (and {seen(i+4, t+1)} {seen(i+6, t+1)})))")

        # The expected answer depends only on retirement and terminal evidence.
        ended = " ".join(
            f"(=> {seen(i, depth)} (or {seen(i+4, depth)} {seen(i+6, depth)}))"
            for i in (1, 2)
        )
        send(f"(define-fun safe () Bool (and {seen(0, depth)} {ended}))")
        names = " ".join(f"e{i}" for i in range(depth))
        while True:
            send("(check-sat)")
            result = read()
            if result == "unsat":
                break
            if result != "sat":
                raise RuntimeError(result)
            send(f"(get-value ({names} safe))")
            answer = read()
            while answer.count("(") > answer.count(")"):
                answer += " " + read()
            values = dict(re.findall(r"\((\w+)\s+(\w+)\)", answer))
            events = [values[f"e{i}"] for i in range(depth)]
            yield "".join(events), values["safe"]
            if not events:
                break
            # Exclude this exact history before asking for another solution.
            block = " ".join(f"(= e{i} {v})" for i, v in enumerate(events))
            send(f"(assert (not (and {block})))")
        send("(exit)")


def main():
    cases = sorted((events, answer) for depth in range(6)
                   for events, answer in histories(depth))
    if len(set(events for events, _ in cases)) != 1294 or len(cases) != 1294:
        raise SystemExit("Unexpected history domain")
    inputs = "".join(events + "\n" for events, _ in cases)
    rows = subprocess.check_output(
        ["cargo", "run", "--offline", "--locked", "--quiet", "-p", "shard",
         "--features", "draft", "--example", "lifetime_replay"],
        cwd=Path(__file__).resolve().parents[1], input=inputs, text=True,
    ).splitlines()
    if len(rows) != len(cases) or any(not re.fullmatch(r"(true|false) (true|false)", row)
                                      for row in rows):
        raise SystemExit("Incomplete replay")
    for column, name, count in ((0, "shard", 0), (1, "injected false completion", 54)):
        bad = [events for (events, expected), row in zip(cases, rows)
               if row.split()[column] != expected]
        print(f"{name} disagreed on {len(bad)} of {len(cases)} histories")
        if bad:
            print("Shortest example", " -> ".join(EVENTS[int(e)] for e in min(bad, key=len)))
        if len(bad) != count:
            raise SystemExit("Unexpected result. Check the contract, oracle and implementation.")


if __name__ == "__main__":
    main()
