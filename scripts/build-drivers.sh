#!/usr/bin/env bash
# Build the drivers (`drivers/`) as components, for a pie installation's
# `<prefix>/share/pie/drivers/<name>.wasm`, where pie loads a driver named by
# name (`crates/daemon/src/paths.rs`).
#
#   scripts/build-drivers.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default:
#               drivers/target/wasm32-wasip3/release, where a debug build of
#               this checkout finds them, and where they are built in any case).
#               A release build under this checkout finds them there too; for
#               one in a target directory elsewhere, give
#               <target>/share/pie/drivers.
#
# Environment:
#   PIE_BUILTINS_TARGET_DIR   the cargo target directory they build in, as
#                             `builtins`' build script takes it

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="${PIE_BUILTINS_TARGET_DIR:-$root/drivers/target}"
built="$target/wasm32-wasip3/release"
out="${1:-$root/drivers/target/wasm32-wasip3/release}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

# The outer toolchain, target and flags are for the host; the drivers are wasm.
(cd "$root/drivers" && env -u RUSTUP_TOOLCHAIN -u RUSTC -u RUSTC_WORKSPACE_WRAPPER \
  -u CARGO_BUILD_TARGET -u CARGO_BUILD_RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS \
  RUSTFLAGS= CARGO_TARGET_DIR="$target" \
  cargo build --quiet --release --target wasm32-wasip3)

mkdir -p "$out"
count=0
for manifest in "$root"/drivers/*/Cargo.toml; do
  grep -Eq '^crate-type *=.*cdylib' "$manifest" || continue
  name="$(basename "$(dirname "$manifest")")"
  [ -f "$built/$name.wasm" ] || { echo "driver $name was not built ($built/$name.wasm)" >&2; exit 1; }
  if [ "$out" != "$built" ]; then
    cp "$built/$name.wasm" "$out/$name.wasm"
  fi
  count=$((count + 1))
done
[ "$count" -gt 0 ] || { echo "no crate under $root/drivers builds a component" >&2; exit 1; }
echo "== $count drivers in $out"
