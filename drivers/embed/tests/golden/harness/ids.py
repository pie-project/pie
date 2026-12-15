#!/usr/bin/env python3
"""Records the ids each embedder's own tokenizer makes of the texts.

    uv run --with tokenizers drivers/embed/tests/golden/harness/ids.py

Reads releases.json and texts.json beside this directory and writes
expected.json: for each release and text, the ids its `tokenizer.json`
encodes the text to, its post-processor's tokens included, uncut. Downloads
land in $RELEASE_DIR (default .cache/release-goldens), by revision.
"""

import hashlib
import json
import os
import pathlib
import urllib.request

import tokenizers

HERE = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path(os.environ.get("RELEASE_DIR", ".cache/release-goldens"))


def main():
    texts = json.loads((HERE / "texts.json").read_text())
    rows = []
    for release in json.loads((HERE / "releases.json").read_text()):
        repo, revision = release["repo"], release["revision"]
        path = CACHE / repo.replace("/", "--") / revision / "tokenizer.json"
        if not path.exists():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json"
            with urllib.request.urlopen(url) as reply:
                data = reply.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        t = tokenizers.Tokenizer.from_file(str(path))
        t.no_truncation()
        t.no_padding()
        rows.append(
            {
                "release": release["name"],
                "tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "ids": [t.encode(text).ids for text in texts],
            }
        )
    lines = ",\n".join(json.dumps(row) for row in rows)
    (HERE / "expected.json").write_text(f"[\n{lines}\n]\n")


main()
