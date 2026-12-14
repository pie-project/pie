#!/usr/bin/env python3
"""Build the deepseek golden harness: a copy of crates/builtins/inferlets in
WORK_DIR whose prompt and demux run natively, their host boundary served by
the host's own DeepSeek template (dsh.rs). The repo's compat crates are
never touched. See README.md.

    python3 setup.py WORK_DIR
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
SRC = REPO / "crates/builtins/inferlets"
if len(sys.argv) != 2:
    sys.exit("usage: setup.py WORK_DIR (outside the repo)")
WORK = Path(sys.argv[1]).resolve()
if REPO in WORK.parents or WORK == REPO:
    sys.exit("WORK_DIR must be outside the repo")


def sub(path, old, new, count=1):
    p = WORK / path
    s = p.read_text()
    if old not in s:
        sys.exit(f"{path}: pattern not found: {old!r}")
    p.write_text(s.replace(old, new, count))


if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("target"))
for toml in WORK.glob("**/Cargo.toml"):
    toml.write_text(toml.read_text().replace('path = "../../../../crates/', f'path = "{REPO}/crates/'))

# compat: the host's template behind the prompt's and the demux's host calls.
sub("compat/Cargo.toml", "[dependencies]",
    f'[dependencies]\nchat-template = {{ path = "{REPO}/crates/chat-template" }}\ntokenizer = {{ path = "{REPO}/crates/tokenizer" }}')
shutil.copy(HERE / "dsh.rs", WORK / "compat/src/dsh.rs")
sub("compat/src/lib.rs", "pub mod demux;", "pub mod demux;\npub mod dsh;")
sub("compat/src/lib.rs", """    inferlet::runtime::instance_id()
        .chars()""", """    "SHORTID00000"
        .chars()""")
sub("compat/src/prompt.rs", "use inferlet::pie::inferlet::tools;", "use crate::dsh::tools;")
sub("compat/src/prompt.rs", "use inferlet::{chat, media, model};", "use crate::dsh::chat;\nuse inferlet::media;")
p = WORK / "compat/src/prompt.rs"
p.write_text(p.read_text().replace("model::encode(", "crate::dsh::encode("))
sub("compat/src/demux.rs", "use inferlet::chat;", "use crate::dsh::chat;")
sub("compat/src/demux.rs", "use inferlet::pie::inferlet::{reasoning, tools};", "use crate::dsh::{reasoning, tools};")
sub("compat/src/demux.rs", "pub(crate) struct Demux", "pub struct Demux")
p = WORK / "compat/src/prompt.rs"
p.write_text(p.read_text().replace("pub(crate) fn thinks(", "pub fn thinks(").replace("\nfn thinks(", "\npub fn thinks("))

# compat-openai: its request parser, and the golden test.
sub("compat-openai/src/chat_completions.rs", "fn parse(body: Value)", "pub fn parse(body: Value)")
shutil.copy(HERE / "golden.rs", WORK / "compat-openai/src/golden.rs")
p = WORK / "compat-openai/src/lib.rs"
p.write_text(p.read_text() + "\n#[cfg(test)]\nmod golden;\n")
print(f"harness ready: {WORK}")
