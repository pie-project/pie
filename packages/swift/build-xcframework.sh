#!/usr/bin/env bash
# Builds ../c (pie's C library) for every Apple slice and bundles them, with
# its include/pie.h as the PieServerCore module, into
# build/PieServerCore.xcframework, which Package.swift links. The share/pie the
# library loads its policies from goes into PieServer's Resources/.
#
#   ./build-xcframework.sh [release|dev]
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"

profile="${1:-release}"
case "$profile" in
  release) flag="--release"; dir=release ;;
  dist) flag="--profile dist"; dir=dist ;;
  dev) flag=""; dir=debug ;;
  *) echo "usage: $0 [release|dist|dev]" >&2; exit 2 ;;
esac

# Package.swift's platforms, for the C dependencies too.
export IPHONEOS_DEPLOYMENT_TARGET=26.0 IPHONESIMULATOR_DEPLOYMENT_TARGET=26.0 MACOSX_DEPLOYMENT_TARGET=26.0

slices=(aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin)
for triple in "${slices[@]}"; do
  echo "== $triple ($profile)"
  rustup target add "$triple" >/dev/null
  (cd "$root" && CARGO_TARGET_DIR="$root/target-apple" cargo build --target "$triple" -p pie-c --lib $flag)
done

headers="build/headers"
rm -rf "$headers" build/PieServerCore.xcframework
mkdir -p "$headers"
cp ../c/include/pie.h "$headers/"
cat > "$headers/module.modulemap" <<'MAP'
module PieServerCore {
    header "pie.h"
    link "pie"
    export *
}
MAP

args=()
for triple in "${slices[@]}"; do
  args+=(-library "$root/target-apple/$triple/$dir/libpie.a" -headers "$headers")
done
xcodebuild -create-xcframework "${args[@]}" -output build/PieServerCore.xcframework >/dev/null
du -sh build/PieServerCore.xcframework/*/libpie.a
echo "== build/PieServerCore.xcframework"
bash "$root/scripts/build-policies.sh" "$PWD/Sources/PieServer/Resources/share/pie/policies"
