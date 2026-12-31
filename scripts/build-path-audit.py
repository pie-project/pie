#!/usr/bin/env python3
"""No file pie distributes names the machine it was built on.

    scripts/build-path-audit.py ARTIFACT...
    cargo build --release --config "$(scripts/build-path-audit.py --cargo-config)"

Each ARTIFACT is a file, an archive (`.whl`, `.zip`, `.tgz`, `.tar.gz`, `.jar`,
`.aar`) or a directory, searched whole, archives within archives too, for the
absolute paths of this checkout, cargo's target directory and cargo's home.
One found is an error: a binary reading it works where it was built and nowhere
else, and it tells who built it. Build with a release profile: a debug build
names its checkout on purpose (`crates/daemon/src/paths.rs`).

`--cargo-config` prints the setting every distributed build takes: rustc then
writes those paths (a panic's file) as `/pie`, `/target` and `/cargo`. It adds
to a target's own flags, which `RUSTFLAGS` would replace. An `env!` of a path
it leaves as it is, so the search still has something to find.
`--rustflags` prints the same for `RUSTFLAGS`, which a build by maturin takes:
on macOS it sets flags of its own in the environment, which cargo reads in
place of the setting's and maturin adds to those it finds.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIPS = (".whl", ".zip", ".jar", ".aar")
TARS = (".tgz", ".tar.gz")


def spellings(path: Path) -> set[bytes]:
    """`path` as a binary may hold it: with either slash, or escaped ones."""
    text = str(path)
    return {
        s.encode()
        for s in (text, text.replace("\\", "/"), text.replace("\\", "\\\\"))
    }


def matcher(paths: list[Path]) -> re.Pattern[bytes]:
    words = sorted({s for path in paths for s in spellings(path)}, key=len, reverse=True)
    # Whole components: `/src/pie` is not in `/src/pie-web`.
    return re.compile(
        b"(?:" + b"|".join(map(re.escape, words)) + rb")(?![A-Za-z0-9_.-])[ -~]{0,120}",
        re.IGNORECASE if os.name == "nt" else 0,
    )


def files(name: str, data: bytes) -> Iterator[tuple[str, bytes]]:
    if name.endswith(ZIPS):
        with zipfile.ZipFile(io.BytesIO(data)) as held:
            for info in held.infolist():
                if not info.is_dir():
                    yield from files(f"{name}!{info.filename}", held.read(info))
    elif name.endswith(TARS):
        with tarfile.open(fileobj=io.BytesIO(data)) as held:
            for info in held:
                if info.isfile():
                    yield from files(f"{name}!{info.name}", held.extractfile(info).read())
    else:
        yield name, data


def build_paths() -> list[tuple[Path, str]]:
    """Each directory a build reads, and the name its files go by; a later one
    may lie in an earlier one, and rustc takes the last that matches."""
    paths = [(ROOT, "/pie")]
    for var in ("CARGO_TARGET_DIR", "PIE_WASM_TARGET_DIR"):
        if held := os.environ.get(var):
            paths.append((Path(os.path.abspath(held)), "/target"))
    paths.append((Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo"), "/cargo"))
    return paths


def main(artifacts: list[str]) -> int:
    if artifacts in (["--cargo-config"], ["--rustflags"]):
        flags = [f"--remap-path-prefix={path}={name}" for path, name in build_paths()]
        config = f"target.'cfg(all())'.rustflags={json.dumps(flags)}"
        print(config if artifacts == ["--cargo-config"] else " ".join(flags))
        return 0
    if not artifacts:
        print(__doc__, file=sys.stderr)
        return 2
    built = [path for path, _ in build_paths()]
    ours = matcher(built)
    searched = 0
    found: list[str] = []
    for artifact in map(Path, artifacts):
        if not artifact.exists():
            found.append(f"{artifact}: no such file")
            continue
        paths = sorted(p for p in artifact.rglob("*") if p.is_file()) if artifact.is_dir() else [artifact]
        for path in paths:
            for name, data in files(str(path), path.read_bytes()):
                searched += 1
                hits = sorted({m.group().decode("utf-8", "replace") for m in ours.finditer(data)})
                if hits:
                    more = f" (and {len(hits) - 3} more)" if len(hits) > 3 else ""
                    found.append(f"{name}: " + ", ".join(hits[:3]) + more)
    if not searched:
        found.append("no file to search")
    for line in found:
        print(f"build-path-audit: {line}", file=sys.stderr)
    print(
        f"build-path-audit: {searched} files searched for {', '.join(map(str, built))}: "
        f"{len(found)} faults"
    )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
