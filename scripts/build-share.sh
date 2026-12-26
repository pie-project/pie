#!/usr/bin/env bash
# Fill a `share/pie` with what pie reads: the policies and the drivers,
# built, the models, and the importers `ztensor import` reads a release by. Every package and archive ships one, and
# `crates/daemon/src/paths.rs` says where pie looks for it.
#
#   scripts/build-share.sh SHARE_DIR     e.g. <prefix>/share/pie

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?usage: $0 SHARE_DIR}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

# Afresh, so a file renamed or removed since is not shipped.
rm -rf "$out/policies" "$out/drivers" "$out/models" "$out/importers"
bash "$root/scripts/build-policies.sh" "$out/policies"
bash "$root/scripts/build-drivers.sh" "$out/drivers"
mkdir -p "$out/models"
cp "$root"/models/*.poem "$out/models/"
cp -R "$root/models/lib" "$out/models/lib"
echo "== models in $out/models"
mkdir -p "$out/importers"
# The importers, and the tokenizers they read a release that holds none with.
(cd "$root/importers" && find . \( -name '*.poem' -o -path './tokenizers/*' -type f \) | tar -cf - -T -) | (cd "$out/importers" && tar -xf -)
test -f "$out/importers/lib/codec.poem"
test -f "$out/importers/tokenizers/clip/merges.txt"
echo "== importers in $out/importers"
python3 "$root/scripts/build-path-audit.py" "$out"
