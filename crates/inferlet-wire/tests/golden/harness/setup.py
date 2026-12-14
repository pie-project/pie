#!/usr/bin/env python3
"""Build the golden harness: a copy of crates/builtins/inferlets, in WORK_DIR,
with its host boundary stubbed (see harness.rs and README.md). The repo's
compat crates are never touched.

    python3 setup.py WORK_DIR
"""
import re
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

# Path dependencies resolve against the real repo.
for toml in WORK.glob("**/Cargo.toml"):
    s = toml.read_text().replace('path = "../../../../crates/', f'path = "{REPO}/crates/')
    toml.write_text(s)

# compat: the harness module, its run, its frames, its short id.
shutil.copy(HERE / "harness.rs", WORK / "compat/src/harness.rs")
sub("compat/src/lib.rs", "pub mod run;", "pub mod run;\npub mod harness;")
sub("compat/src/lib.rs", "pub use run::{Finish, Outcome, run};", "pub use harness::run;\npub use run::{Finish, Outcome};")
sub("compat/src/lib.rs", """    inferlet::runtime::instance_id()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(12)
        .collect()""", "    harness::short_id()")
s = (WORK / "compat/src/continuation.rs").read_text()
s = s.replace("inferlet::session::send(&frame.to_string());", "crate::harness::capture(frame.to_string());")
(WORK / "compat/src/continuation.rs").write_text(s)

# Adapters: the model's name, a token's text, the prefix, the prompt length.
for f in ["compat-openai/src/chat_completions.rs", "compat-openai/src/completions.rs",
          "compat-openai/src/responses.rs", "compat-anthropic/src/lib.rs", "compat-gemini/src/lib.rs"]:
    p = WORK / f
    p.write_text(p.read_text().replace("inferlet::model::name()", "compat::harness::model_name()"))
sub("compat-openai/src/lib.rs", "let text = inferlet::model::decode(&[token]).unwrap_or_default();",
    "let text = compat::harness::decode(token);")
sub("compat-openai/src/completions.rs", "let prefix = inferlet::chat::prefix().len();",
    "let prefix = compat::harness::prefix_len();")
sub("compat-anthropic/src/lib.rs", "let prompt_tokens = compat::prompt::build(&req)?.tokens.len();",
    "let prompt_tokens = compat::harness::prompt_len();")

# Each adapter's main is callable, and a golden test drives it.
for crate, adapter in [("compat-openai", "openai"), ("compat-anthropic", "anthropic"), ("compat-gemini", "gemini")]:
    p = WORK / crate / "src/lib.rs"
    s = p.read_text()
    s = re.sub(r"#\[inferlet::main\]\s*async fn main\(", "pub async fn main(", s)
    s += f"""
#[cfg(test)]
mod golden {{
    #[test]
    fn golden() {{
        compat::harness::goldens("{adapter}", |input| super::main(input));
    }}
}}
"""
    p.write_text(s)
print(f"harness ready: {WORK}")
