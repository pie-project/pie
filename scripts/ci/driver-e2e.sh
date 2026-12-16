#!/usr/bin/env bash
# A driver (drivers/<name>) on a real GPU, end to end: the compat API suite
# (tests/builtins/test_compat.py) run against the driver in place of the
# built-in compat inferlets.
#
# A model whose program states a driver (`model(..., driver = "chatml")`) is
# served by it with no script: pie embeds `drivers/*`, and the API routes'
# names (compat-openai, compat-anthropic, compat-gemini) run it. This script
# runs any driver over any model instead, such as one its program does not
# state, or over a package: a program the operator installs under a name
# shadows the built-in of that name, so the worker runs with an on-disk
# `inferlets_dir` seeded, before it starts, with the driver's component
# installed under all three names. With PIE_DRIVER=none nothing is installed,
# and the routes run what pie itself routes them to.
#
# The host cover's warm run launches `compat-openai` too, so it runs the
# driver: a raw completion of token ids, or an estimate where it serves none.
#
#   bash scripts/ci/driver-e2e.sh            # the chatml driver
#   PIE_DRIVER=none bash scripts/ci/driver-e2e.sh   # what pie routes to by itself
#   PIE_E2E_RECORD=out.jsonl ...             # also record tests/drivers/compare.py's replies
#   PIE_E2E_BENCH=out.json ...               # also time greedy generation (compare.py bench)
#   PIE_E2E_PROBE='python3 probe.py' ...     # also run a command, given the base URL
#   PIE_E2E_BOOT_SECS=900 ...               # wait longer for the server to come up (default 240)
#   PIE_E2E_ARTIFACT=model.zt ...            # serve this artifact instead of Qwen3.5-0.8B
#   PIE_E2E_SPEC=qwen35_d0p8b ...            # serve Qwen3.5-0.8B's checkpoint by this program
#                                            # (`[model] spec`), not its imported artifact
#   PIE_E2E_INSTALL="name=file.wasm ..." ... # also install programs (system) under names
#   PIE_E2E_SUITE=0 ...                      # skip the compat API suite
#   PIE_E2E_RELEASE=1 ...                    # the daemons built --release (for timing)
#   PIE_E2E_DIAG="nan-check,..." ...         # the engine's diagnostics words ([engine] diagnostics)
set -euo pipefail
cd "$(dirname "$0")/../.."
driver="${PIE_DRIVER:-chatml}"
cache_root="${PIE_E2E_CACHE:-${HOME}/.cache/pie-e2e}"
work="${RUNNER_TEMP:-/tmp}/pie-driver-e2e-$$"
mkdir -p "$cache_root" "$work/cache" "$work/inferlets"
port=${PIE_E2E_PORT:-18527}
ctrl_port=$((port + 1))
worker_port=$((port + 2))
profile=debug
cargo_profile=()
if [ "${PIE_E2E_RELEASE:-0}" = 1 ]; then profile=release; cargo_profile=(--release); fi
target_dir=${CARGO_TARGET_DIR:-target}/$profile
controller=$target_dir/pie-controller
gateway=$target_dir/pie-gateway
worker=$target_dir/pie-worker
ztensor=$target_dir/ztensor

cargo build "${cargo_profile[@]}" -p pie-controller -p pie-gateway -p ztensor-cli
cargo build "${cargo_profile[@]}" -p pie-worker --features cuda
# Beside the profile's directory, as an install's: the target directory may lie outside the checkout.
bash scripts/build-policies.sh "${CARGO_TARGET_DIR:-target}/share/pie/policies"

# The driver, installed under the built-in names it stands in for.
if [ "$driver" != none ]; then
    (cd drivers && cargo build -q --release -p "$driver")
    wasm=$(cd drivers && cargo metadata --format-version 1 --no-deps | jq -r .target_directory)/wasm32-wasip3/release/$driver.wasm
    hash=$(uv run -q --with blake3 python3 -c 'import sys, blake3; print(blake3.blake3(open(sys.argv[1], "rb").read()).hexdigest())' "$wasm")
    mkdir -p "$work/inferlets/blobs"
    cp "$wasm" "$work/inferlets/blobs/$hash.wasm"
    for name in compat-openai compat-anthropic compat-gemini; do
        mkdir -p "$work/inferlets/system/$name"
        date +%s > "$work/inferlets/system/$name/$hash"
    done
    echo "== $driver ($hash) installed as compat-openai, compat-anthropic, compat-gemini"
fi

for pair in ${PIE_E2E_INSTALL:-}; do
    name=${pair%%=*}
    wasm=${pair#*=}
    hash=$(uv run -q --with blake3 python3 -c 'import sys, blake3; print(blake3.blake3(open(sys.argv[1], "rb").read()).hexdigest())' "$wasm")
    mkdir -p "$work/inferlets/blobs" "$work/inferlets/system/$name"
    cp "$wasm" "$work/inferlets/blobs/$hash.wasm"
    date +%s > "$work/inferlets/system/$name/$hash"
    echo "== $wasm ($hash) installed as $name"
done

spec="${PIE_E2E_SPEC:-}"
artifact="${PIE_E2E_ARTIFACT:-}"
if [ -z "$artifact" ]; then
    snap="$cache_root/sources/Qwen--Qwen3.5-0.8B"
    artifact="$cache_root/Qwen--Qwen3.5-0.8B.cuda.zt"
    if [ ! -f "$snap/config.json" ]; then
        uvx --from huggingface_hub hf download Qwen/Qwen3.5-0.8B --local-dir "$snap"
    fi
    if [ -n "$spec" ]; then
        # A program serves the checkpoint itself, as stored.
        artifact="$snap"
    else
        [ -f "$artifact" ] || "$ztensor" import "$snap" --platform cuda --out "$artifact"
    fi
fi
model_spec=""
if [ -n "$spec" ]; then
    model_spec="spec = \"$spec\""
    echo "== serving $artifact by the program $spec"
fi

cat > "$work/config.toml" <<TOML
[server]
listen = "127.0.0.1:$port"
[model]
name = "default"
source = "$artifact"
$model_spec
[runtime]
cache_dir = "$work/cache"
inferlets_dir = "$work/inferlets"
[engine]
type = "cuda"
device = ["cuda:0"]
${PIE_E2E_DIAG:+diagnostics = \"$PIE_E2E_DIAG\"}
[sandbox]
allow_fs = false
allow_network = true
network_allowed_hosts = ["*"]
TOML

log="$work/pie-worker.log"
ctrl_log="$work/pie-controller.log"
gw_log="$work/pie-gateway.log"
"$controller" --listen "127.0.0.1:$ctrl_port" > "$ctrl_log" 2>&1 &
ctrl_pid=$!
"$gateway" --listen "127.0.0.1:$port" --worker-listen "127.0.0.1:$worker_port" --controller "127.0.0.1:$ctrl_port" > "$gw_log" 2>&1 &
gw_pid=$!
"$worker" -c "$work/config.toml" --controller "127.0.0.1:$ctrl_port" > "$log" 2>&1 &
serve=$!
keep="${PIE_E2E_KEEP_LOGS:-}"
trap 'kill $serve $gw_pid $ctrl_pid 2>/dev/null || true; [ -n "$keep" ] && cp "$log" "$keep" || true; rm -rf "$work"' EXIT
for _ in $(seq 1 $(( ${PIE_E2E_BOOT_SECS:-240} / 2 ))); do grep -q "Cluster runtime ready\|✗" "$log" && break; sleep 2; done
grep -q "Cluster runtime ready" "$log" || { echo "the server did not come up"; tail -30 "$log"; tail -20 "$gw_log"; exit 1; }
for _ in $(seq 1 30); do curl -fsS "http://127.0.0.1:$port/v1/models" 2>/dev/null | grep -q '"id"' && break; sleep 0.5; done

base="http://127.0.0.1:$port"
status=0
if [ "${PIE_E2E_SUITE:-1}" != 0 ]; then
    echo "== compat API suite against $driver"
    uv run --with openai --with anthropic --with google-genai python tests/builtins/test_compat.py --base-url "$base" || status=$?
fi
if [ -n "${PIE_E2E_RECORD:-}" ]; then
    echo "== recording replies to $PIE_E2E_RECORD"
    python3 tests/drivers/compare.py record "$base" "$PIE_E2E_RECORD" || status=$?
fi
if [ -n "${PIE_E2E_BENCH:-}" ]; then
    echo "== greedy throughput to $PIE_E2E_BENCH"
    python3 tests/drivers/compare.py bench "$base" "$PIE_E2E_BENCH" || status=$?
fi
if [ -n "${PIE_E2E_PROBE:-}" ]; then
    echo "== probe"
    $PIE_E2E_PROBE "$base" || status=$?
fi
if grep -q 'panicked at' "$log"; then echo "the server panicked"; grep -A3 'panicked at' "$log"; exit 1; fi
exit $status
