"""Trial imports of pinned releases, using weight headers and tokenizer files."""

import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from urllib.parse import quote

HUB = "https://huggingface.co"
HEADER_LIMIT = 100000008


def run(cmd):
    return subprocess.run(cmd, capture_output=True, timeout=600)


def hub(*args):
    result = run(["curl", "-q", "-fsSL", "--connect-timeout", "30", "--max-time", "120",
                  "--retry", "5", "--retry-all-errors", *args])
    if result.returncode:
        lines = result.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"{args[-1]}: {lines[-1] if lines else f'curl exited {result.returncode}'}")
    return result.stdout


def fetch(repo, rev, dest):
    files = json.loads(hub(f"{HUB}/api/models/{repo}/tree/{rev}?recursive=true"))
    if not any(f["type"] == "file" and f["path"].endswith(".safetensors") for f in files):
        raise ValueError("no safetensors files in listing")
    for f in files:
        path = dest / f["path"]
        if f["type"] != "file" or path.suffix not in (
            ".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken", ".vocab"):
            continue
        url = f"{HUB}/{repo}/resolve/{rev}/{quote(f['path'])}"
        path.parent.mkdir(parents=True, exist_ok=True)
        size = f["size"]
        if path.suffix == ".safetensors":
            header = struct.unpack("<Q", hub("-r", "0-7", "--max-filesize", str(HEADER_LIMIT), url))[0] + 8
            if not 8 < header <= min(size, HEADER_LIMIT):
                raise ValueError(f"{path.name}: invalid header length {header}")
            hub("-r", f"0-{header - 1}", "--max-filesize", str(HEADER_LIMIT), "-o", str(path), url)
            if path.stat().st_size != header:
                raise ValueError(f"{path.name}: incomplete header")
            os.truncate(path, size)  # The weight data occupies a sparse hole.
        else:
            hub("-o", str(path), url)
            if path.stat().st_size != size:
                raise ValueError(f"{path.name}: wrong size")


def one_line(output):
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


def main():
    ztensor = Path(sys.argv[1]).resolve()
    rows = json.loads(Path(__file__).with_suffix(".json").read_text())
    failed = False
    for repo, rev, arch, args, precision in rows:
        with tempfile.TemporaryDirectory(prefix="release-import-") as tmp:
            dest = Path(tmp) / "checkpoint"
            try:
                fetch(repo, rev, dest)
            except Exception as exc:
                status = "download failure: " + one_line(str(exc))
            else:
                cmd = [str(ztensor), "import", str(dest), "--arch", arch, "--dry-run",
                       "-o", str(Path(tmp) / "model.zt")]
                cmd.extend(word for arg in args for word in ("-a", arg))
                if precision:
                    cmd.extend(["--precision", *precision])
                try:
                    result = run(cmd)
                    status = "ok" if result.returncode == 0 else f"import failed (exit {result.returncode})"
                    detail = one_line(result.stderr.decode(errors="replace")) or one_line(result.stdout.decode(errors="replace"))
                    if result.returncode and detail:
                        status += f": {detail}"
                except subprocess.TimeoutExpired:
                    status = "import failed: no answer after 600 s"
            print(f"{repo} | {status}", flush=True)
            failed |= status != "ok"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
