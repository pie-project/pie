#!/usr/bin/env bash
# Build the stock PLEX policies (`policies/`) as components, for a pie
# installation's `<prefix>/share/pie/policies/<name>.wasm`, where pie loads
# a policy named by name (`crates/daemon/src/paths.rs`).
#
#   scripts/build-policies.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default: policies/target/components,
#               where they are built in any case, and where a debug build of
#               this checkout finds them, and a release build under it. For a
#               release build in a target directory elsewhere, give
#               <target>/share/pie/policies).
#
# The build is `builtins`' build script with `test-policies` (the one the
# policy hosts' tests take): it builds the policies workspace for
# wasm32-unknown-unknown, makes each a component, and stages it in
# policies/target/components. The `test-*` policies are not copied out.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
staged="$root/policies/target/components"
out="${1:-$staged}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

# The outer target and flags are for the host; the policies build for wasm
# from inside the build script regardless.
build() { (cd "$root" && env -u CARGO_BUILD_TARGET cargo check --quiet -p builtins --features test-policies); }
build
# Staged components deleted since: cargo would not rerun the build script
# for that alone.
if ! [ -f "$staged/default.wasm" ]; then
  touch "$root/policies/Cargo.toml"
  build
fi

mkdir -p "$out"
count=0
for manifest in "$root"/policies/*/Cargo.toml; do
  grep -Eq '^crate-type *=.*cdylib' "$manifest" || continue
  name="$(basename "$(dirname "$manifest")")"
  case "$name" in test-*) continue ;; esac
  [ -f "$staged/$name.wasm" ] || { echo "policy $name was not built ($staged/$name.wasm)" >&2; exit 1; }
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
  count=$((count + 1))
done
echo "== $count policies in $out"
