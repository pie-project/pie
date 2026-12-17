#!/usr/bin/env bash
# Build the runtime's own inferlets (`inferlets/`) as components, for a pie
# installation's `<prefix>/share/pie/inferlets/<name>.wasm`, where the server
# reads them (`crates/daemon/src/paths.rs`).
#
#   scripts/build-inferlets.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default:
#               inferlets/target/wasm32-wasip3/release, where they are staged in
#               any case, and where a debug build of this checkout finds them,
#               and a release build under it. For a release build in a target
#               directory elsewhere, give <target>/share/pie/inferlets).

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib-wasm.sh
source "$root/scripts/lib-wasm.sh"
staged="$root/inferlets/target/wasm32-wasip3/release"
out="${1:-$staged}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

build_workspace "$root/inferlets" wasm32-wasip3 "$staged"

mkdir -p "$out"
count=0
for name in $(wasm_components "$root/inferlets"); do
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
  count=$((count + 1))
done
echo "== $count components in $out"
