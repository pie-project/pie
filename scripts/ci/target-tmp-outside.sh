#!/usr/bin/env bash
# Lays `target/tmp` (CARGO_TARGET_TMPDIR) outside the cached `target`, behind
# a link the cache archives as a link: tests lay sparse scratch files there,
# which an archive holds in a few bytes and a restore writes out whole, past
# the runner's disk. A glob exclusion drops only the directory's own entry,
# not the files under it.
set -euo pipefail
dir="${1:-target}"
rm -rf "$dir/tmp"
mkdir -p "$RUNNER_TEMP/cargo-target-tmp" "$dir"
ln -s "$RUNNER_TEMP/cargo-target-tmp" "$dir/tmp"
