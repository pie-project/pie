#!/usr/bin/env python3
"""Records the ids each embedder's own tokenizer makes of the texts.

    uv run --with tokenizers --with transformers --with sentencepiece \\
        --with protobuf drivers/embed/tests/golden/harness/ids.py

Reads releases.json, texts.json and known.json beside this directory and
writes expected.json: for each release and text, the ids its `tokenizer.json`
encodes the text to, its post-processor's tokens included, uncut. A release
that states `pad_to` is read by its own processor's tokenizer instead, cut
and padded to that length (`padding="max_length", truncation=True`).

known.json lists the texts a release's processor and its `tokenizer.json`
read differently. expected.json holds null for one of them among the texts,
and known.expected.json holds both answers of each.

Downloads land in $RELEASE_DIR (default .cache/release-goldens), by revision.
"""

import hashlib
import json
import os
import pathlib
import urllib.request

import tokenizers
import transformers

HERE = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path(os.environ.get("RELEASE_DIR", ".cache/release-goldens"))


def fetched(release, name):
    repo, revision = release["repo"], release["revision"]
    path = CACHE / repo.replace("/", "--") / revision / name
    if not path.exists():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with urllib.request.urlopen(url) as reply:
            data = reply.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def by_file(release):
    """The release's `tokenizer.json`, cut and padded as it states."""
    t = tokenizers.Tokenizer.from_file(str(fetched(release, "tokenizer.json")))
    t.no_truncation()
    t.no_padding()
    if length := release.get("pad_to"):
        pad = release["pad"]
        t.enable_truncation(length)
        t.enable_padding(length=length, pad_id=t.token_to_id(pad), pad_token=pad)
    return lambda text: t.encode(text).ids


def by_processor(release):
    """The release's own processor's tokenizer, at its one length."""
    t = transformers.AutoTokenizer.from_pretrained(
        release["repo"], revision=release["revision"]
    )
    assert t.pad_token == release["pad"], (release["name"], t.pad_token)
    at = {
        "padding": "max_length",
        "truncation": True,
        "max_length": release["pad_to"],
    }
    return lambda text: t(text, **at)["input_ids"]


def write(name, rows):
    lines = ",\n".join(json.dumps(row) for row in rows)
    (HERE / name).write_text(f"[\n{lines}\n]\n")


def main():
    texts = json.loads((HERE / "texts.json").read_text())
    known = json.loads((HERE / "known.json").read_text())
    rows, both = [], []
    for release in json.loads((HERE / "releases.json").read_text()):
        name = release["name"]
        file = by_file(release)
        own = by_processor(release) if "pad_to" in release else file
        apart = [row for row in known if row["release"] == name]
        skipped = {row["text"] for row in apart}
        data = fetched(release, "tokenizer.json").read_bytes()
        rows.append(
            {
                "release": name,
                "tokenizer_sha256": hashlib.sha256(data).hexdigest(),
                "ids": [None if text in skipped else own(text) for text in texts],
            }
        )
        both += [
            {**row, "processor": own(row["text"]), "tokenizer_json": file(row["text"])}
            for row in apart
        ]
    write("expected.json", rows)
    write("known.expected.json", both)


main()
