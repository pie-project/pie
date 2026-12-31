#!/usr/bin/env bash
# pie installer — served at https://pie-project.org/install.sh
#
#   curl -fsSL https://pie-project.org/install.sh | bash
#   curl -fsSL https://pie-project.org/install.sh | PIE_FLAVOR=cuda13.0 bash
#   curl -fsSL https://pie-project.org/install.sh | PIE_VERSION=0.7.0 bash
#
# Environment overrides:
#   PIE_VERSION       Release tag (default: the latest release).
#   PIE_FLAVOR        metal|wgpu (macOS arm64) | cuda13.0|vulkan|wgpu (Linux, WSL included). Auto-detected when unset.
#   PIE_INSTALL_DIR   Install location for Pie binaries (default: ~/.local/bin).
#   PIE_REPO          GitHub owner/name (default: pie-project/pie).
#   PIE_DOWNLOAD_BASE Override the asset base URL (default: GitHub releases).

set -euo pipefail

PIE_REPO="${PIE_REPO:-pie-project/pie}"
# Unset, the latest release: GitHub redirects `releases/latest/download/` to
# it, so no tag is written here to go stale ahead of a release.
PIE_VERSION="${PIE_VERSION:-latest}"
PIE_INSTALL_DIR="${PIE_INSTALL_DIR:-${HOME}/.local/bin}"
if [ "$PIE_VERSION" = latest ]; then
  PIE_DOWNLOAD_BASE="${PIE_DOWNLOAD_BASE:-https://github.com/${PIE_REPO}/releases/latest/download}"
else
  PIE_DOWNLOAD_BASE="${PIE_DOWNLOAD_BASE:-https://github.com/${PIE_REPO}/releases/download/${PIE_VERSION}}"
fi
PIE_DETECTED_FLAVOR=""
PIE_FLAVOR_REASON=""

bold=""; dim=""; red=""; green=""; yellow=""; reset=""
if [ -t 2 ] && [ -z "${NO_COLOR:-}" ] && [ "${TERM:-}" != "dumb" ]; then
  bold=$'\033[1m'
  dim=$'\033[2m'
  red=$'\033[31m'
  green=$'\033[32m'
  yellow=$'\033[33m'
  reset=$'\033[0m'
fi

heading() { printf '\n%s%s%s\n' "$bold" "$*" "$reset" >&2; }
detail()  { printf '  %s%s%s\n' "$dim" "$*" "$reset" >&2; }
step()    { printf '%s==>%s %s\n' "$bold" "$reset" "$*" >&2; }
ok()      { printf '%ssuccess:%s %s\n' "$green" "$reset" "$*" >&2; }
warn()    { printf '%swarning:%s %s\n' "$yellow" "$reset" "$*" >&2; }
err()     { printf '%serror:%s %s\n' "$red" "$reset" "$*" >&2; exit 1; }
debug()   { if [ -n "${PIE_VERBOSE:-}" ]; then detail "$*"; fi; }

if command -v curl >/dev/null 2>&1; then
  if [ -t 2 ]; then
    fetch() { curl -fL --progress-bar --retry 3 -o "$2" "$1"; }
  else
    fetch() { curl -fsSL --retry 3 -o "$2" "$1"; }
  fi
elif command -v wget >/dev/null 2>&1; then
  if [ -t 2 ]; then
    fetch() { wget -q --show-progress -O "$2" "$1"; }
  else
    fetch() { wget -q -O "$2" "$1"; }
  fi
else
  err "neither curl nor wget found; install one and re-run"
fi

for tool in uname tar mktemp install; do
  command -v "$tool" >/dev/null 2>&1 || err "missing required tool: $tool"
done

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------

os_raw="$(uname -s)"
arch_raw="$(uname -m)"

case "$os_raw" in
  Linux)               os=linux ;;
  Darwin)              os=darwin ;;
  MINGW*|MSYS*|CYGWIN*)
    err "on Windows, run install.ps1 in PowerShell (irm https://pie-project.org/install.ps1 | iex), or run this script inside WSL for the Linux build" ;;
  *)
    err "unsupported operating system: $os_raw" ;;
esac

case "$arch_raw" in
  x86_64|amd64)        arch=x86_64 ;;
  aarch64|arm64)       arch=aarch64 ;;
  *)
    err "unsupported architecture: $arch_raw" ;;
esac

if [ "$os" = darwin ] && [ "$arch" != aarch64 ]; then
  err "Intel Macs are not supported; Apple Silicon (arm64) only."
fi

# ---------------------------------------------------------------------------
# Auto-pick flavor
#
# CUDA 13.0 needs driver 580.65.06 or later on Linux.
# Picks CUDA where the installed driver supports it. Without such a driver
# none is picked: PIE_FLAVOR names one of the others.
# ---------------------------------------------------------------------------

detect_cuda_flavor() {
  command -v nvidia-smi >/dev/null 2>&1 || {
    PIE_FLAVOR_REASON="no NVIDIA driver detected"
    return 0
  }
  local driver major
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  [ -n "$driver" ] || {
    PIE_FLAVOR_REASON="could not read NVIDIA driver version"
    return 0
  }
  major="${driver%%.*}"
  case "$major" in
    *[!0-9]*|"")
      PIE_FLAVOR_REASON="could not parse NVIDIA driver version '$driver'"
      return 0
      ;;
  esac
  if [ "$major" -ge 580 ]; then
    PIE_FLAVOR_REASON="NVIDIA driver $driver supports CUDA 13"
    PIE_DETECTED_FLAVOR=cuda13.0
  else
    # pie ships the CUDA 13 ABI only, which needs the r580 driver.
    PIE_FLAVOR_REASON="NVIDIA driver $driver is below 580 (the CUDA 13 minimum)"
  fi
}

if [ -z "${PIE_FLAVOR:-}" ]; then
  if [ "$os" = linux ] && { [ "$arch" = x86_64 ] || [ "$arch" = aarch64 ]; }; then
    detect_cuda_flavor || true
    PIE_FLAVOR="${PIE_DETECTED_FLAVOR:-}"
  elif [ "$os" = darwin ] && [ "$arch" = aarch64 ]; then
    PIE_FLAVOR=metal
  fi
fi

# Map (os, arch, flavor) -> the release asset's name (mirrors what
# .github/workflows/build.yml uploads). CUDA device code is compiled at
# runtime by NVRTC, so one CUDA build per architecture (glibc 2.28 floor)
# serves every compute capability.
asset_for() {
  case "$os/$arch/$1" in
    darwin/aarch64/metal)             echo "pie-aarch64-macos-metal.tar.gz" ;;
    darwin/aarch64/wgpu)              echo "pie-aarch64-macos-wgpu.tar.gz" ;;
    linux/x86_64/vulkan)              echo "pie-x86_64-linux-vulkan.tar.gz" ;;
    linux/aarch64/vulkan)             echo "pie-aarch64-linux-vulkan.tar.gz" ;;
    linux/x86_64/wgpu)                echo "pie-x86_64-linux-wgpu.tar.gz" ;;
    linux/x86_64/cuda13.0 | linux/aarch64/cuda13.0)
      echo "pie-${arch}-linux-${1}.tar.gz" ;;
    *) return 1 ;;
  esac
}

asset="$(asset_for "$PIE_FLAVOR")" || err \
  "no prebuilt 'pie' binary for $os/$arch (flavor '${PIE_FLAVOR:-unset}'). Published builds: macOS arm64 -> metal, wgpu; Linux x86_64 -> cuda13.0 (NVIDIA GPU required, driver r580+), vulkan, wgpu; Linux aarch64 -> cuda13.0 (NVIDIA GPU required, driver r580+), vulkan. Set PIE_FLAVOR to pick one.${PIE_FLAVOR_REASON:+ [$PIE_FLAVOR_REASON]}"

heading "Installing Pie"
detail "Version:  ${PIE_VERSION}"
detail "Platform: ${os}/${arch}"
detail "Flavor:   ${PIE_FLAVOR}"
[ -n "$PIE_FLAVOR_REASON" ] && detail "Reason:   ${PIE_FLAVOR_REASON}"
detail "Target:   ${PIE_INSTALL_DIR}/pie"

# ---------------------------------------------------------------------------
# Download + install
# ---------------------------------------------------------------------------

tmp="$(mktemp -d -t pie-install.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT

step "Downloading release archive"
url="${PIE_DOWNLOAD_BASE}/${asset}"
if ! fetch "$url" "${tmp}/${asset}"; then
  err "download failed for ${url}. Check PIE_VERSION=${PIE_VERSION} and PIE_FLAVOR=${PIE_FLAVOR}, then try again."
fi
debug "Asset:    ${url}"

step "Verifying archive"
if ! tar -tzf "${tmp}/${asset}" >/dev/null; then
  err "downloaded file is not a valid gzip tar archive: ${url}"
fi

tar -C "${tmp}" -xzf "${tmp}/${asset}"
[ -f "${tmp}/pie" ] || err "archive did not contain a 'pie' binary"
lacking=""
for kind in policies drivers models importers; do
  [ -d "${tmp}/share/pie/${kind}" ] || lacking="${lacking:+${lacking}, }${kind}"
done
[ -z "$lacking" ] || err "the archive of ${PIE_VERSION} carries no ${lacking}: ${url}. Nothing was installed. This script installs 0.7.0 and later: set PIE_VERSION to one of those, or leave it unset for the latest."

step "Installing binaries"
if ! mkdir -p "${PIE_INSTALL_DIR}"; then
  err "could not create install directory: ${PIE_INSTALL_DIR}"
fi
installed_bins=()
for bin_name in pie pie-server pie-worker pie-controller pie-gateway pie-pool ztensor pie-tune pie-doctor; do
  if [ -f "${tmp}/${bin_name}" ]; then
    if ! install -m 0755 "${tmp}/${bin_name}" "${PIE_INSTALL_DIR}/${bin_name}"; then
      err "could not install ${bin_name} to ${PIE_INSTALL_DIR}/${bin_name}. Try a user-writable PIE_INSTALL_DIR, for example: PIE_INSTALL_DIR=\"\$HOME/.local/bin\""
    fi
    installed_bins+=("${bin_name}")
  fi
done

ok "Installed ${installed_bins[*]} to ${PIE_INSTALL_DIR}"

# What pie loads at run time lives in `<prefix>/share/pie/` adjacent to
# `<prefix>/bin/` (`<exe_dir>/../share/pie/`), so Pie remains 100%
# stateless with no `~/.pie` directory.
PIE_PREFIX_DIR="$(cd "${PIE_INSTALL_DIR}/.." && pwd)"
PIE_SHARE_DIR="${PIE_PREFIX_DIR}/share/pie"

# In the binary archive: the scheduling policies and the drivers
# (`<name>.wasm`), the models (`<entry>.poem` and the `lib/` they load), and
# the importers `ztensor import` reads a release by (`<family>.poem`).
for kind in policies drivers models importers; do
  step "Installing ${kind}"
  mkdir -p "${PIE_SHARE_DIR}/${kind}" || err "could not create ${PIE_SHARE_DIR}/${kind}"
  cp -R "${tmp}/share/pie/${kind}/." "${PIE_SHARE_DIR}/${kind}/" \
    || err "could not install the ${kind} to ${PIE_SHARE_DIR}/${kind}"
  ok "${kind} were installed to ${PIE_SHARE_DIR}/${kind}"
done

# Python and JavaScript inferlets run under a language component per
# language. Each archive extracts into `<prefix>/share/pie/languages/`.
step "Installing Python and JavaScript support"
for language in python javascript; do
  lang_url="${PIE_DOWNLOAD_BASE}/pie-language-${language}.tar.gz"
  debug "Trying:   ${lang_url}"
  if fetch "$lang_url" "${tmp}/pie-language-${language}.tar.gz" && tar -tzf "${tmp}/pie-language-${language}.tar.gz" >/dev/null 2>&1; then
    mkdir -p "${PIE_SHARE_DIR}" || err "could not create ${PIE_SHARE_DIR}"
    tar -C "${PIE_SHARE_DIR}" -xzf "${tmp}/pie-language-${language}.tar.gz"
    ok "${language} support was installed to ${PIE_SHARE_DIR}/languages"
  else
    warn "no pie-language-${language}.tar.gz for ${PIE_VERSION}; ${language} inferlets need ${language}.wasm in ${PIE_SHARE_DIR}/languages (or [runtime] languages_dir in config.toml)"
  fi
done

path_for_shell() {
  case "${PIE_INSTALL_DIR}" in
    "${HOME}") printf '$HOME' ;;
    "${HOME}"/*) printf '$HOME/%s' "${PIE_INSTALL_DIR#"${HOME}/"}" ;;
    *) printf '%s' "${PIE_INSTALL_DIR}" ;;
  esac
}

profile_hint() {
  local shell_name
  shell_name="$(basename "${SHELL:-}")"
  case "$shell_name" in
    zsh)  printf '%s' "$HOME/.zshrc" ;;
    bash)
      if [ "$os" = darwin ]; then
        printf '%s' "$HOME/.bash_profile"
      else
        printf '%s' "$HOME/.bashrc"
      fi
      ;;
    fish) printf '%s' "$HOME/.config/fish/config.fish" ;;
    *)    printf '%s' "$HOME/.profile" ;;
  esac
}

case ":${PATH}:" in
  *":${PIE_INSTALL_DIR}:"*) ;;
  *)
    shell_name="$(basename "${SHELL:-}")"
    install_dir_expr="$(path_for_shell)"
    profile="$(profile_hint)"
    warn "${PIE_INSTALL_DIR} is not on your PATH yet"
    printf '\nTo use pie in this terminal, run:\n' >&2
    if [ "$shell_name" = fish ]; then
      printf '  set -gx PATH "%s" $PATH\n' "$install_dir_expr" >&2
      printf '\nTo make that permanent, run:\n' >&2
      printf '  mkdir -p "%s"\n' "${profile%/*}" >&2
      printf '  echo '\''fish_add_path "%s"'\'' >> "%s"\n' "$install_dir_expr" "$profile" >&2
    else
      printf '  export PATH="%s:$PATH"\n' "$install_dir_expr" >&2
      printf '\nTo make that permanent, run:\n' >&2
      printf '  echo '\''export PATH="%s:$PATH"'\'' >> "%s"\n' "$install_dir_expr" "$profile" >&2
    fi
    ;;
esac

# The CUDA build loads these from the system; the driver alone lacks them.
if [ "$os" = linux ]; then
  case "$PIE_FLAVOR" in
    cuda*)
      known="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)"
      missing=
      for lib in libcudart.so.13 libnvrtc.so.13 libcublas.so.13 libcublasLt.so.13; do
        found=
        case "$known" in *"$lib "*) found=1 ;; esac
        IFS=: read -ra dirs <<< "${LD_LIBRARY_PATH:-}"
        for dir in ${dirs[@]+"${dirs[@]}"}; do
          [ -z "$dir" ] || [ ! -e "$dir/$lib" ] || found=1
        done
        [ -n "$found" ] || missing="$missing $lib"
      done
      if [ -n "$missing" ]; then
        warn "pie-server will not start on CUDA yet: the loader does not find$missing"
        detail "Install the CUDA 13 toolkit (https://developer.nvidia.com/cuda-downloads),"
        detail "or add its lib directory to LD_LIBRARY_PATH if it is installed already,"
        detail "or install the Vulkan build, which needs the driver only: PIE_FLAVOR=vulkan"
      fi
      ;;
  esac
fi

heading "Next steps"
detail "pie --version && pie-server --version"
detail "pie-doctor"
detail "ztensor import --arch <family>.poem -a size=... ./checkpoint -o ./model.zt"
detail "pie-server --arch <family>.poem -a size=... --weights ./model.zt --driver chatml.wasm"
