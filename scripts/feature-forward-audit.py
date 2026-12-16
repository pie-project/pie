#!/usr/bin/env python3
"""Every feature of `runtime` reaches `server`, every feature of `server`
reaches `pie-server` and `pie-worker`, and every feature of `tune` reaches
`pie-tune` and `pie-doctor`: a flavor a library offers is only real once the
binaries can select it, and the forwards are copied by hand across manifests.
Read from `cargo metadata`, so this sees what Cargo resolved."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORWARDS = [
    ("runtime", "server"),
    ("server", "pie-server"),
    ("server", "pie-worker"),
    ("tune", "pie-tune"),
    ("tune", "pie-doctor"),
    ("pool", "pie-pool"),
]
# `feature -> why it is not forwarded`; an entry that stops being true fails.
EXCUSED = {
    ("server", "pie-server"): {
        "net": "the daemon depends on `server` with default features (`net`) unconditionally; it is no flag for the daemon to offer",
    },
    ("server", "pie-worker"): {
        "net": "the daemon depends on `server` with default features (`net`) unconditionally; it is no flag for the daemon to offer",
    },
}


def main() -> int:
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    features = {p["name"]: p["features"] for p in json.loads(out.stdout)["packages"]}
    problems = []
    for inner, outer in FORWARDS:
        forwarded = {
            edge.split("/", 1)[1]
            for values in features[outer].values()
            for edge in values
            if edge.startswith(f"{inner}/")
        }
        excused = EXCUSED.get((inner, outer), {})
        for feature in sorted(features[inner]):
            if feature != "default" and feature not in forwarded and feature not in excused:
                problems.append(f"`{inner}/{feature}` is not forwarded by `{outer}`")
        for feature in sorted(excused):
            if feature not in features[inner]:
                problems.append(f"`{inner}/{feature}` is excused but no longer declared; drop the entry")
            elif feature in forwarded:
                problems.append(f"`{inner}/{feature}` is excused and forwarded; drop the entry")
    for p in problems:
        print(f"feature-forward-audit: {p}", file=sys.stderr)
    if not problems:
        print("feature-forward-audit: every library feature reaches the binary")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
