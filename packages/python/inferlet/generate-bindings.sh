#!/usr/bin/env bash
# Regenerates `src/inferlet/bindings` from `crates/inferlet/wit`. CI and the
# release run it and refuse a tree it changes.
#
# By one version of componentize-py: another's output differs, and 0.26 renamed
# the `wit_world` bindings this package imports.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$here/src/inferlet/bindings"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
uv tool run --from componentize-py==0.25.1 componentize-py \
  -d "$here/../../../crates/inferlet/wit" -w inferlet bindings "$work/bindings"
# asyncio over WASI 0.2 polling, which this world does not import.
rm -f "$work/bindings/poll_loop.py"
rm -rf "$out"
mv "$work/bindings" "$out"
