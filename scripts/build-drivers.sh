#!/usr/bin/env bash
# Build the drivers (`drivers/`) as components, for a pie installation's
# `<prefix>/share/pie/drivers/<name>.wasm`, where pie loads a driver named by
# name (`crates/daemon/src/paths.rs`), with `drivers/README.md` beside them.
# `inferlet-prefill`, the runtime's own inferlet, is built and shipped beside
# them.
#
#   scripts/build-drivers.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default:
#               drivers/target/wasm32-wasip3/release, where they are staged in
#               any case, and where a debug build of this checkout finds them,
#               and a release build under it. For a release build in a target
#               directory elsewhere, give <target>/share/pie/drivers).
#
# A build of pie builds no driver: a checkout's tests that read one read
# what this staged.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib-wasm.sh
source "$root/scripts/lib-wasm.sh"
staged="$root/drivers/target/wasm32-wasip3/release"
out="${1:-$staged}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

build_workspace "$root/drivers" wasm32-wasip3 "$staged"

mkdir -p "$out"
count=0
for name in $(wasm_components "$root/drivers"); do
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
  count=$((count + 1))
done
# The table of the driver each model takes, which a server with none
# configured reads to say which.
cp "$root/drivers/README.md" "$out/README.md"
echo "== $count components in $out"
