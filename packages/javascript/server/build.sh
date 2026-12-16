#!/usr/bin/env bash
# Build the native addon and place it beside index.mjs as
# pie-server.<platform>-<arch>.node, with the share/pie it
# loads its policies, drivers and models from.
#
#   packages/javascript/server/build.sh [release|dev] [--features <list>]
#
# The engine features default to this crate's defaults (`cuda`); pass e.g.
# `--features metal` on macOS or `--no-default-features` for an engine-less
# build.
set -euo pipefail
cd "$(dirname "$0")/../../.."

profile="${1:-release}"
shift || true
case "$profile" in
  release) flag="--release"; dir=release ;;
  dist) flag="--profile dist"; dir=dist ;;
  dev) flag=""; dir=debug ;;
  *) echo "usage: $0 [release|dist|dev] [cargo flags...]" >&2; exit 2 ;;
esac

echo "== addon ($profile)"
remap=()
[ "$profile" = dev ] || remap=(--config "$(python3 scripts/build-path-audit.py --cargo-config)")
cargo build -p pie-server-node $flag ${remap[@]+"${remap[@]}"} "$@"

case "$(uname -s)" in
  Linux)  lib="libpie_server.so" ;;
  Darwin) lib="libpie_server.dylib" ;;
  MINGW*|MSYS*|CYGWIN*) lib="pie_server.dll" ;;
  *) echo "unknown platform $(uname -s)" >&2; exit 1 ;;
esac
platform="$(node -p 'process.platform + "-" + process.arch')"
out="packages/javascript/server/pie-server.$platform.node"
cp "${CARGO_TARGET_DIR:-target}/$dir/$lib" "$out"
bash scripts/build-share.sh packages/javascript/server/share/pie
ls -la "$out"
[ "$profile" = dev ] || python3 scripts/build-path-audit.py "$out"
echo "== done"
