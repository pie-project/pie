#!/usr/bin/env bash
set -euo pipefail

# The unused Microsoft feed sometimes returns HTTP 403 and blocks apt updates.
source_file=/etc/apt/sources.list.d/microsoft-prod.list
[[ -f "$source_file" ]] || exit 0
sudo mv "$source_file" "$RUNNER_TEMP/"
