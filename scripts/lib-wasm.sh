# Sourced by build-drivers.sh and build-policies.sh: builds
# a wasm cargo workspace and stages each of its components as `<crate dir>.wasm`.
#
#   build_workspace WORKSPACE TARGET STAGED
#
# The build goes to WORKSPACE/target, or `$PIE_WASM_TARGET_DIR` where set (a
# short root for Windows' path limit), on the toolchain the repository pins.
# Paths into this checkout and cargo's home are remapped, so a component
# names neither.

wasm_components() {
  local workspace="$1" manifest
  for manifest in "$workspace"/*/Cargo.toml; do
    grep -Eq '^crate-type *=.*cdylib' "$manifest" || continue
    basename "$(dirname "$manifest")"
  done
}

# `$1` as rustc spells it: Git Bash names `C:\a\pie` `/c/a/pie`.
native_path() {
  if command -v cygpath >/dev/null; then cygpath -w "$1"; else printf '%s' "$1"; fi
}

build_workspace() {
  local workspace="$1" target="$2" staged="$3"
  local root target_dir cargo_home name
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  target_dir="${PIE_WASM_TARGET_DIR:-$workspace/target}"
  cargo_home="${CARGO_HOME:-$HOME/.cargo}"
  local flags=$'--remap-path-prefix='"$(native_path "$root")"$'=/pie\x1f--remap-path-prefix='"$(native_path "$cargo_home")"'=/cargo'
  if [ -n "${PIE_WASM_TARGET_DIR:-}" ]; then
    flags+=$'\x1f--remap-path-prefix='"$(native_path "$PIE_WASM_TARGET_DIR")"'=/target'
  fi
  (
    cd "$workspace"
    env -u RUSTUP_TOOLCHAIN -u RUSTC -u RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS \
      -u CARGO_BUILD_TARGET -u RUSTC_WRAPPER -u RUSTC_WORKSPACE_WRAPPER \
      MSYS2_ENV_CONV_EXCL=CARGO_ENCODED_RUSTFLAGS CARGO_ENCODED_RUSTFLAGS="$flags" \
      CARGO_TARGET_DIR="$target_dir" \
      cargo build --quiet --release --workspace --target "$target"
  )
  mkdir -p "$staged"
  for name in $(wasm_components "$workspace"); do
    local package
    package="$(sed -n 's/^name *= *"\(.*\)"/\1/p' "$workspace/$name/Cargo.toml" | head -n 1)"
    local built="$target_dir/$target/release/${package//-/_}.wasm"
    [ -f "$built" ] || { echo "$name was not built ($built)" >&2; return 1; }
    if [ "$built" != "$staged/$name.wasm" ]; then
      cp "$built" "$staged/$name.wasm"
    fi
  done
}
