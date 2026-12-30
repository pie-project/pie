#!/usr/bin/env bash
# Build the drivers (`drivers/`) as components, for a pie installation's
# `<prefix>/share/pie/drivers/<name>.wasm`, where pie loads a driver named by
# name (`crates/daemon/src/paths.rs`), with `drivers/README.md` beside them and
# the files a driver ships (`drivers/<name>/share/`) as `<name>.share/`, where
# it asks the runtime for them (`system.shared`).
#
#   scripts/build-drivers.sh [OUT_DIR]
#     OUT_DIR   where the `<name>.wasm` go (default:
#               drivers/target/wasm32-wasip3/release, where they are staged in
#               any case, and where a debug build of this checkout finds them,
#               and a release build under it. For a release build in a target
#               directory elsewhere, give <target>/share/pie/drivers).
#
# It asks for python3, and once for the network (`scripts/bake.py`).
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

# `zonos.wasm` starts with its text normalizer made ready for English, which a
# request would else build for over a second: the driver is asked its `passes`,
# as a load asks it, and its memory laid into the file. Another language's is
# built by each request that speaks it.
python3 "$root/scripts/bake.py" "$staged/zonos.wasm" \
  '{"text": {"spoken": {"language": "en", "languages": {"en": "en"}}}}'

mkdir -p "$out"
count=0
for name in $(wasm_components "$root/drivers"); do
  if [ "$out" != "$staged" ]; then
    cp "$staged/$name.wasm" "$out/$name.wasm"
  fi
  for dir in "$staged" "$out"; do
    rm -rf "$dir/$name.share"
    if [ -d "$root/drivers/$name/share" ]; then
      cp -R "$root/drivers/$name/share" "$dir/$name.share"
    fi
  done
  count=$((count + 1))
done
# The table of the driver each model takes, which a server with none
# configured reads to say which.
cp "$root/drivers/README.md" "$out/README.md"
echo "== $count components in $out"
