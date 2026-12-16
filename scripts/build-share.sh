#!/usr/bin/env bash
# Fill a `share/pie` with what pie reads at run time: the policies and drivers,
# built, the models, and the importers `ztensor import` reads a release by.
# Every package and archive ships one, and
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
cp -R "$root/importers" "$out/importers"
echo "== models in $out/models, importers in $out/importers"
python3 "$root/scripts/build-path-audit.py" "$out"
