#!/usr/bin/env bash
# pie-server's sdist, able to build where it is unpacked: maturin packs the
# crates the package depends on, and this adds what their builds read beside
# them: the kernels, the models, and the runtime's own inferlets with the
# library they are written on.
#
#   packages/python/server/build-sdist.sh [OUT_DIR]     (default: dist)
#
# Run `scripts/build-share.sh packages/python/server/python/pie/share/pie`
# first: a build from the sdist ships the `share/pie` packed in it.
set -euo pipefail
cd "$(dirname "$0")"

out="${1:-dist}"
root="$(git rev-parse --show-toplevel)"
test -d python/pie/share/pie/drivers || { echo "no share/pie: run scripts/build-share.sh first" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 -m maturin sdist --out "$work/packed"
packed="$(echo "$work"/packed/*.tar.gz)"
name="$(basename "$packed" .tar.gz)"
tar -xzf "$packed" -C "$work"
git -C "$root" archive --format=tar HEAD -- \
  LICENSE NOTICE rust-toolchain.toml kernels models \
  crates/server/inferlets crates/inferlet crates/inferlet-macros |
  tar -xf - -C "$work/$name"
mkdir -p "$out"
tar -czf "$out/$name.tar.gz" -C "$work" "$name"
ls -la "$out/$name.tar.gz"
