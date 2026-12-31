#!/usr/bin/env bash
# Build the Python language component: the one wasm every Python inferlet
# runs in. It bundles CPython, the `inferlet` Python package and the WIT
# world's bindings, snapshotted after import so a program starts warm.
#
#   packages/python/inferlet/language/build.sh [OUT]
#
#   OUT               defaults to target/languages/python.wasm in the repo root.
#   COMPONENTIZE_PY   the componentize-py to run, as given (default: the one
#                     on PATH if it is 0.25.x, else 0.25.x through `uv tool
#                     run`). componentize-py 0.25 is required: the world is
#                     component-model async, and 0.26 renamed the `wit_world`
#                     bindings the `inferlet` package imports (to `wit`, its
#                     interfaces namespaced by package).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
out="${1:-$root/target/languages/python.wasm}"
held=">=0.25,<0.26"

if [ -n "${COMPONENTIZE_PY:-}" ]; then
  cpy=("$COMPONENTIZE_PY")
else
  cpy=(componentize-py)
  case "$(componentize-py --version 2>/dev/null)" in
    "componentize-py 0.25."*) ;;
    *)
      if command -v uv >/dev/null 2>&1; then
        # Under uv's own Python: macOS kills it under Apple's.
        cpy=(uv tool run --python-preference only-managed --from "componentize-py$held" componentize-py)
      else
        echo "componentize-py 0.25.x not found; \`uv tool install 'componentize-py$held'\` installs it" >&2
        exit 1
      fi
      ;;
  esac
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp "$here/app.py" "$work/app.py"
cp -R "$root/packages/python/inferlet/src/inferlet" "$work/inferlet"

case "$out" in
  /*) ;;
  *) out="$PWD/$out" ;;
esac
mkdir -p "$(dirname "$out")"

echo "== componentize ($("${cpy[@]}" --version))"
(cd "$work" && "${cpy[@]}" -d "$root/crates/inferlet/wit" -w inferlet componentize -p "$work" -o "$out" app) || {
  status=$?
  [ "$status" != 137 ] || echo "killed: macOS kills componentize-py under its own /usr/bin/python3; run it under another Python (uv's: UV_PYTHON_PREFERENCE=only-managed)" >&2
  exit "$status"
}
ls -la "$out"
