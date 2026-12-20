#!/usr/bin/env bash
# Build the stock PLEX policies (`policies/`), for a pie installation's
# `<prefix>/share/pie/policies/<name>.wasm`, where pie loads a policy named by
# name (`crates/daemon/src/paths.rs`).
#
#   scripts/build-policies.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default: policies/target/components,
#               where they are staged in any case, and where a debug build of
#               this checkout finds them, and a release build under it. For a
#               release build in a target directory elsewhere, give
#               <target>/share/pie/policies).
#
# Each is the core module the workspace builds for wasm32-unknown-unknown,
# carrying its component type; the policy host makes it the component as it
# loads it. The `test-*` policies are staged, not copied out.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib-wasm.sh
source "$root/scripts/lib-wasm.sh"
staged="$root/policies/target/components"
out="${1:-$staged}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

build_workspace "$root/policies" wasm32-unknown-unknown "$staged"

mkdir -p "$out"
count=0
for name in $(wasm_components "$root/policies"); do
  case "$name" in test-*) continue ;; esac
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
  count=$((count + 1))
done
echo "== $count policies in $out"
