#!/usr/bin/env bash
# Build the Rust core (core/, `pie-kotlin-core`) for Android into
# server/src/main/jniLibs/arm64-v8a, where the AAR picks it up, and the
# share/pie it loads its policies, drivers and models from into the AAR's Java resources, with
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
  build --profile dist --config "$(python3 "$here/../../scripts/build-path-audit.py" --cargo-config)" \
  --manifest-path "$here/core/Cargo.toml"
ls -la "$here/server/src/main/jniLibs/arm64-v8a"
python3 "$here/../../scripts/build-path-audit.py" "$here/server/src/main/jniLibs"

resources="$here/server/src/main/resources/org/pieproject/server"
bash "$here/../../scripts/build-share.sh" "$resources/share/pie"
(cd "$resources" && find share -type f | LC_ALL=C sort > share.index && cat share.index)
