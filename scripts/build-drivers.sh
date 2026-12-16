#!/usr/bin/env bash
# Build the drivers (`drivers/`) as components, for a pie installation's
# `<prefix>/share/pie/drivers/<name>.wasm`, where pie loads a driver named by
# name (`crates/daemon/src/paths.rs`), with `drivers/README.md` beside them.
#
#   scripts/build-drivers.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default:
#               drivers/target/wasm32-wasip3/release, where they are staged in
#               any case, and where a debug build of this checkout finds them,
#               and a release build under it. For a release build in a target
#               directory elsewhere, give <target>/share/pie/drivers).
#
# The build is `builtins`' build script, which every build of pie runs; it is
# asked for as `scripts/build-policies.sh` asks, so the two share one run.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
staged="$root/drivers/target/wasm32-wasip3/release"
out="${1:-$staged}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

names=()
for manifest in "$root"/drivers/*/Cargo.toml; do
  grep -Eq '^crate-type *=.*cdylib' "$manifest" || continue
  names+=("$(basename "$(dirname "$manifest")")")
done
[ "${#names[@]}" -gt 0 ] || { echo "no crate under $root/drivers builds a component" >&2; exit 1; }

build() { (cd "$root" && env -u CARGO_BUILD_TARGET -u PIE_BUILTINS cargo check --quiet -p builtins --features test-policies); }
build
# Staged components deleted since: cargo would not rerun the build script
# for that alone.
for name in "${names[@]}"; do
  if ! [ -f "$staged/$name.wasm" ]; then
    touch "$root/drivers/Cargo.toml"
    build
    break
  fi
done

mkdir -p "$out"
for name in "${names[@]}"; do
  [ -f "$staged/$name.wasm" ] || { echo "driver $name was not built ($staged/$name.wasm)" >&2; exit 1; }
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
done
# The table of the driver each model takes, which a server with none
# configured reads to say which.
cp "$root/drivers/README.md" "$out/README.md"
echo "== ${#names[@]} drivers in $out"
