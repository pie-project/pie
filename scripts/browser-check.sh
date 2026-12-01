#!/usr/bin/env bash
# The tab's crates on wasm32-unknown-unknown, the wgpu feature natively (the
# workspace jobs lint default features), and the pages' scripts.
set -euo pipefail
cd "$(dirname "$0")/.."

WASM_CRATES=(pie-browser runtime backend-wgpu backend-gpu kernels-slang web-std wasmtime-web
  checkpoint ztensor ztensor-compat tokenizer grammar chat-template
  pie-poem-ir pie-poem pie-poem-compiler engine shard pie-poem-exec pie-eta-ir pie-eta-dsl eta-compiler
  eta-exec waker ids pie-dtype)
NATIVE_CRATES=(pie-browser runtime backend-wgpu kernels-slang web-std wasmtime-web)

pkgs() { for c in "$@"; do printf -- '-p %s ' "$c"; done; }

echo "== wasm32: feature-leak audit"
python3 scripts/dag-audit.py

echo "== wasm32: clippy"
# The tab's lint: the workspace's, plus std's clocks, which panic there.
export CLIPPY_CONF_DIR="$PWD/scripts/clippy-wasm32"
CARGO_TARGET_DIR=target-wasm cargo clippy --target wasm32-unknown-unknown \
  $(pkgs "${WASM_CRATES[@]}") --features backend-wgpu/wgpu -- -D warnings
# Crates whose default feature enables `net` (excluded on wasm32):
CARGO_TARGET_DIR=target-wasm cargo clippy --target wasm32-unknown-unknown \
  -p pie-client --no-default-features -- -D warnings
CARGO_TARGET_DIR=target-wasm cargo clippy --target wasm32-unknown-unknown \
  -p server --no-default-features --features server/wgpu -- -D warnings

unset CLIPPY_CONF_DIR

echo "== native, wgpu feature: clippy + tests"
cargo clippy $(pkgs "${NATIVE_CRATES[@]}") --features backend-wgpu/wgpu -- -D warnings
cargo test -q $(pkgs "${NATIVE_CRATES[@]}") --features backend-wgpu/wgpu

echo "== javascript"
for f in packages/javascript/server-web/src/*.mjs tests/browser/*.mjs tests/browser/tools/*.mjs; do
  node --check "$f"
done
for f in tests/browser/*.html crates/kernels-slang/tools/*.html; do
  node -e '
    const fs = require("fs");
    const m = fs.readFileSync(process.argv[1], "utf8").match(/<script type="module">([\s\S]*?)<\/script>/);
    if (!m) process.exit(0);
    const tmp = require("os").tmpdir() + "/pie-page-check.mjs";
    fs.writeFileSync(tmp, m[1]);
    const r = require("child_process").spawnSync(process.execPath, ["--check", tmp], { stdio: "inherit" });
    process.exit(r.status);
  ' "$f"
done
echo "== ok"
