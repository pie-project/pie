#!/usr/bin/env bash
# Build the Rust core (core/, `pie-kotlin-core`) for Android into
# server/src/main/jniLibs/arm64-v8a, where the AAR picks it up, and the
# share/pie it loads its policies from into the AAR's Java resources, with
# `share.index` naming each file (a resource directory cannot be listed).
# `PieServer.start` writes them to disk and tells the runtime where.
#
#   ./build-native.sh
#
# Needs the NDK (ANDROID_NDK_HOME), cargo-ndk (`cargo install cargo-ndk`),
# the aarch64-linux-android Rust target, and slangc (or PIE_SLANGC) for the
# Vulkan kernels.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARGO_PROFILE_DIST_STRIP=symbols cargo ndk -t arm64-v8a -P 29 -o "$here/server/src/main/jniLibs" \
  build --profile dist --manifest-path "$here/core/Cargo.toml"
ls -la "$here/server/src/main/jniLibs/arm64-v8a"

resources="$here/server/src/main/resources/org/pieproject/server"
rm -rf "$resources/share"
bash "$here/../../scripts/build-policies.sh" "$resources/share/pie/policies"
(cd "$resources" && find share -type f | LC_ALL=C sort > share.index && cat share.index)
