#!/usr/bin/env bash
# Fill a `share/pie` with what pie reads: the policies, the drivers and the
# runtime's own inferlets, built, the models, and the importers `ztensor
# import` reads a release by (where the checkout has them). Every package and archive ships one, and
# `crates/daemon/src/paths.rs` says where pie looks for it.
#
#   scripts/build-share.sh SHARE_DIR     e.g. <prefix>/share/pie

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?usage: $0 SHARE_DIR}"
case "$out" in /* | [A-Za-z]:*) ;; *) out="$PWD/$out" ;; esac

# Afresh, so a file renamed or removed since is not shipped.
rm -rf "$out/policies" "$out/drivers" "$out/inferlets" "$out/models" "$out/importers"
bash "$root/scripts/build-policies.sh" "$out/policies"
bash "$root/scripts/build-drivers.sh" "$out/drivers"
bash "$root/scripts/build-inferlets.sh" "$out/inferlets"
mkdir -p "$out/models"
cp "$root"/models/*.poem "$out/models/"
cp -R "$root/models/lib" "$out/models/lib"
echo "== models in $out/models"
if [ -d "$root/importers" ]; then
  mkdir -p "$out/importers"
  (cd "$root/importers" && find . -name '*.star' | tar -cf - -T -) | (cd "$out/importers" && tar -xf -)
  echo "== importers in $out/importers"
fi
python3 "$root/scripts/build-path-audit.py" "$out"
