#!/usr/bin/env python3
"""Records the Kimi driver's render goldens from the releases' own encoder.

    uv run --with tiktoken --with jinja2 --with tokenizers tests/drivers/kimi_goldens.py drivers/kimi

Kimi K3 has no Jinja template: `encoding_k3.py`, beside the checkpoint, writes
a conversation as segments, and `tokenization_kimi.py` encodes each by itself,
text never as a control token. This runs the first at each release's pinned
commit, and does as the second does over the release's `tiktoken.model`.

Files and rows are `release_goldens.py`'s.
"""

import ast
import hashlib
import importlib.util
import json
import pathlib
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

from release_goldens import fetch


def encoder(release):
    """The release's `encoding_k3`, imported."""
    path = fetch(release, "encoding_k3.py")
    spec = importlib.util.spec_from_file_location(f"encoding_{release['name']}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def split(release):
    """The pattern `tokenization_kimi.py` splits text by, read, not run."""
    tree = ast.parse(fetch(release, "tokenization_kimi.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "pat_str":
            return "|".join(ast.literal_eval(node.value.args[0]))
    raise ValueError("tokenization_kimi.py states no `pat_str`")


def tokenizer(release):
    ranks = load_tiktoken_bpe(str(fetch(release, "tiktoken.model")))
    config = json.loads(fetch(release, "tokenizer_config.json").read_text())
    named = {int(i): token["content"] for i, token in config["added_tokens_decoder"].items()}
    first = len(ranks)
    special = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 256)}
    return tiktoken.Encoding(
        release["name"], pat_str=split(release), mergeable_ranks=ranks, special_tokens=special
    )


def asked(body):
    """The body's knobs as the encoder takes them."""
    out = {"thinking_effort": "max"}
    effort = body.get("reasoning_effort")
    if effort == "none":
        out["thinking"] = False
    elif effort:
        out["thinking_effort"] = effort
    kwargs = body.get("chat_template_kwargs", {})
    if "enable_thinking" in kwargs:
        out["thinking"] = kwargs["enable_thinking"]
    for key in ("tool_choice", "response_format"):
        if key in body:
            out[key] = body[key]
    return out


def main():
    golden = pathlib.Path(sys.argv[1]) / "tests" / "golden"
    releases = json.loads((golden / "releases.json").read_text())
    scenarios = json.loads((golden / "render.scenario.json").read_text())
    rows = []
    for release in releases:
        encode, encoding = encoder(release), tokenizer(release)
        sha = hashlib.sha256(fetch(release, "tiktoken.model").read_bytes()).hexdigest()
        for scenario in scenarios:
            body = scenario["body"]
            row = {"release": release["name"], "name": scenario["name"], "tokenizer_sha256": sha}
            try:
                segments = encode.build_chat_segments(
                    body["messages"], tools=body.get("tools"), **asked(body)
                )
                row["text"] = "".join(segment.text for segment in segments)
                row["tokens"] = [
                    token
                    for segment in segments
                    for token in encoding.encode(
                        segment.text,
                        allowed_special="all" if segment.allow_special else set(),
                        disallowed_special=(),
                    )
                ]
            except (AssertionError, ValueError) as e:
                row["refused"] = str(e)
            rows.append(row)
    lines = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    (golden / "render.expected.json").write_text(f"[\n{lines}\n]\n")
    print(f"{len(rows)} rows, {sum('refused' in r for r in rows)} refused by their encoder")


if __name__ == "__main__":
    main()
