#!/usr/bin/env python3
"""Records a driver's render goldens from the releases' own chat templates.

    uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/turns

Reads, under DRIVER/tests/golden, or the directory named where that holds a
releases.json itself:
  releases.json          [{name, repo, revision, driver_args, asks?}], each a
                         public repo at a pinned commit whose template is the
                         release's; `asks` is what its template is handed for
                         "off", "on" or an effort where that is not the usual
                         names ({"off": {"reasoning_effort": "none"}}). A
                         release without a template states `encoder`, its
                         Python file and the function that writes the text
                         ({"file": "encoding_x.py", "function": "encode"}). A
                         release whose template reads a switch of its own
                         beside the usual names states it in `efforts`
                         ({"low": {"low_effort": true}}). A release whose
                         driver writes the request's date where its template
                         writes a fixed one given none states `dated`, and is
                         handed the scenario's (`date_string`, "15 Dec 2026")
  render.scenario.json   [{name, time?, body}], each an OpenAI chat request,
                         and, with `releases`, the only releases it is for

and writes render.expected.json: for each release and scenario, the text the
release's `chat_template` renders (as transformers renders it, with its own
tokenizer's bos and eos) and the tokens the release's tokenizer encodes it
to, or the reason the template refuses the conversation. Downloads land in
$RELEASE_DIR (default .cache/release-goldens), by revision, and each
tokenizer.json's sha256 is written to the goldens.
"""

import datetime
import functools
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.request

import jinja2
import jinja2.sandbox
import tokenizers

CACHE = pathlib.Path(os.environ.get("RELEASE_DIR", ".cache/release-goldens"))


def fetch(release, name):
    """The release's file, or None where the repo has none."""
    path = CACHE / release["repo"].replace("/", "--") / release["revision"] / name
    if not path.exists():
        url = f"https://huggingface.co/{release['repo']}/resolve/{release['revision']}/{name}"
        try:
            with urllib.request.urlopen(url) as reply:
                data = reply.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def refuse(message):
    raise jinja2.TemplateError(message)


def template(release, time):
    """The release's template, in the environment transformers gives one."""
    config = json.loads(fetch(release, "tokenizer_config.json").read_text())
    file = fetch(release, "chat_template.jinja")
    source = file.read_text() if file else config["chat_template"]
    # transformers' `generation` block marks the assistant's text and writes nothing.
    source = re.sub(r"\{%(-?)\s*generation\s*(-?)%\}", r"{%\1 if true \2%}", source)
    source = re.sub(r"\{%(-?)\s*endgeneration\s*(-?)%\}", r"{%\1 endif \2%}", source)
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    now = datetime.datetime.fromtimestamp(time, datetime.timezone.utc)
    env.globals["raise_exception"] = refuse
    env.globals["strftime_now"] = now.strftime
    for role in ("bos_token", "eos_token"):
        token = config.get(role)
        env.globals[role] = token["content"] if isinstance(token, dict) else (token or "")
    return env.from_string(source)


# What runs a release's encoder: its file's path and function are argued, the
# function's arguments read as JSON and its text, or its refusal, written so.
ENCODER = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("encoder", sys.argv[1])
module = sys.modules["encoder"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    out = {"text": getattr(module, sys.argv[2])(**json.load(sys.stdin))}
except (TypeError, ValueError) as e:
    out = {"refused": str(e)}
json.dump(out, sys.stdout)
"""


def encoded(release, **arguments):
    """The text the release's own encoder writes. It is downloaded code: it
    runs isolated, in an empty directory of its own, with no environment."""
    encoder = release["encoder"]
    source = fetch(release, encoder["file"]).read_bytes()
    with tempfile.TemporaryDirectory() as code, tempfile.TemporaryDirectory() as cwd:
        file = pathlib.Path(code) / "encoder.py"
        file.write_bytes(source)
        ran = subprocess.run(
            [sys.executable, "-I", "-c", ENCODER, str(file), encoder["function"]],
            input=json.dumps(arguments).encode(),
            stdout=subprocess.PIPE,
            cwd=cwd,
            env={},
            check=True,
        )
    out = json.loads(ran.stdout)
    if "refused" in out:
        raise jinja2.TemplateError(out["refused"])
    return out["text"]


def messages(body):
    """The body's messages as transformers is handed them: a call's
    arguments an object, not its JSON text, and a picture an `image` part."""
    out = json.loads(json.dumps(body["messages"]))
    for message in out:
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        if isinstance(message.get("content"), list):
            message["content"] = [
                {"type": "image"} if part["type"] == "image_url" else part
                for part in message["content"]
            ]
    return out


def dated(release, time):
    """The date a `dated` release's template is handed: the scenario's, as
    its driver writes it."""
    if not release.get("dated"):
        return {}
    now = datetime.datetime.fromtimestamp(time, datetime.timezone.utc)
    return {"date_string": now.strftime("%d %b %Y")}


def options(body, asks=None, efforts=None):
    """What the body says of thinking, under the names the releases' templates
    read, as the drivers read it: an effort asks for thinking, `none` for none.
    `asks` are the release's own names for it, where it has any, in place of
    the usual ones; `efforts` its own switches, beside them."""
    effort = body.get("reasoning_effort")
    thinks = None if effort is None else effort != "none"
    thinks = (body.get("chat_template_kwargs") or {}).get("enable_thinking", thinks)
    said = {
        key: value
        for key, value in (body.get("chat_template_kwargs") or {}).items()
        if key == "preserve_thinking"
    }
    asked = {False: "off", True: "on", None: None}[thinks]
    if thinks and effort is not None:
        asked = effort
    if asked in (asks or {}):
        return said | asks[asked]
    out = said
    if thinks is not None:
        out["enable_thinking"] = thinks
        out["thinking_mode"] = "enabled" if thinks else "disabled"
    if effort not in (None, "none"):
        out["reasoning_effort"] = effort
        out |= (efforts or {}).get(effort, {})
    return out


def main():
    golden = pathlib.Path(sys.argv[1])
    if not (golden / "releases.json").exists():
        golden = golden / "tests" / "golden"
    releases = json.loads((golden / "releases.json").read_text())
    scenarios = json.loads((golden / "render.scenario.json").read_text())
    rows = []
    for release in releases:
        file = fetch(release, "tokenizer.json")
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        tokenizer = tokenizers.Tokenizer.from_file(str(file))
        for scenario in scenarios:
            if release["name"] not in scenario.get("releases", [release["name"]]):
                continue
            body = scenario["body"]
            row = {"release": release["name"], "name": scenario["name"], "tokenizer_sha256": sha}
            try:
                render = (
                    functools.partial(encoded, release)
                    if "encoder" in release
                    else template(release, scenario.get("time", 0)).render
                )
                row["text"] = render(
                    messages=messages(body),
                    tools=body.get("tools"),
                    add_generation_prompt=True,
                    **options(body, release.get("asks"), release.get("efforts")),
                    **dated(release, scenario.get("time", 0)),
                )
                row["tokens"] = tokenizer.encode(row["text"], add_special_tokens=False).ids
            except jinja2.TemplateError as e:
                row["refused"] = str(e)
            rows.append(row)
    lines = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    (golden / "render.expected.json").write_text(f"[\n{lines}\n]\n")
    print(f"{len(rows)} rows, {sum('refused' in r for r in rows)} refused by their template")


if __name__ == "__main__":
    main()
