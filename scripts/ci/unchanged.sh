#!/usr/bin/env bash
# Fails, with the difference, where the paths given are not as committed: a
# generated tree that was not regenerated. A new file counts.
set -euo pipefail
git add --intent-to-add -- "$@"
git diff --exit-code -- "$@"
