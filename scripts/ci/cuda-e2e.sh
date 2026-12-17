#!/usr/bin/env bash
# Stateless Pie on a real GPU, end to end: `ztensor import` packs Qwen3.5-0.8B
# into an explicit `.zt` artifact; `pie-worker` serves it with `pie-controller`
# and `pie-gateway`; the compat API suite runs against it; inferlets are
# uploaded and replaced live via thin client `pie`; and `pie run` resolves an
# installed bare name over WebSocket.
#
# PIE_E2E_BOOT_SECS (default 240) bounds the wait for the server to come up;
# raise it on a loaded machine, where the kernel JIT is slow.
set -euo pipefail
cd "$(dirname "$0")/../.."
cache_root="${PIE_E2E_CACHE:-${HOME}/.cache/pie-e2e}"
work="${RUNNER_TEMP:-/tmp}/pie-cuda-e2e-$$"
mkdir -p "$cache_root" "$work/cache"
port=${PIE_E2E_PORT:-18517}
ctrl_port=$((port + 1))
worker_port=$((port + 2))
target_dir=${CARGO_TARGET_DIR:-target}/debug
controller=$target_dir/pie-controller
gateway=$target_dir/pie-gateway
worker=$target_dir/pie-worker
pie=$target_dir/pie
ztensor=$target_dir/ztensor
doctor=$target_dir/pie-doctor

cargo build -p pie -p pie-controller -p pie-gateway -p ztensor-cli
cargo build -p pie-server -p pie-worker -p pie-doctor --features cuda
bash scripts/build-policies.sh  # the daemons load them from policies/target/components
bash scripts/build-drivers.sh   # the route below serves chatml from drivers/target/wasm32-wasip3/release
(cd examples && cargo build -q --release -p text-completion -p naive-baseline)

# Download local checkpoint snapshot into the runner cache if needed, then pack `.zt`.
# The artifact is named by the architecture and arguments it is imported for,
# and `ztensor import` rebuilds a cached one whose records (pie.source/2,
# its layout) are not this import's.
snap="$cache_root/sources/Qwen--Qwen3.5-0.8B"
artifact="$cache_root/Qwen--Qwen3.5-0.8B.qwen35-size=d0p8b.cuda.zt"
if [ ! -f "$snap/config.json" ]; then
    uvx --from huggingface_hub hf download Qwen/Qwen3.5-0.8B --local-dir "$snap"
fi
"$ztensor" import --arch qwen35.poem -a size=d0p8b "$snap" --platform cuda --out "$artifact"
"$ztensor" info "$artifact"

cat > "$work/config.toml" <<TOML
[server]
listen = "127.0.0.1:$port"
[model]
name = "default"
arch = "qwen35.poem"
args = { size = "d0p8b" }
weights = "$artifact"
[runtime]
cache_dir = "$work/cache"
[engine]
type = "cuda"
device = ["cuda:0"]
[sandbox]
allow_fs = false
allow_network = true
network_allowed_hosts = ["*"]
[routes]
"/" = { driver = "$PWD/drivers/target/wasm32-wasip3/release/chatml.wasm", args = { format = "qwen35" } }
TOML
"$doctor" -c "$work/config.toml" || true

log="$work/pie-worker.log"
ctrl_log="$work/pie-controller.log"
gw_log="$work/pie-gateway.log"
"$controller" --listen "127.0.0.1:$ctrl_port" > "$ctrl_log" 2>&1 &
ctrl_pid=$!
"$gateway" --listen "127.0.0.1:$port" --worker-listen "127.0.0.1:$worker_port" --controller "127.0.0.1:$ctrl_port" > "$gw_log" 2>&1 &
gw_pid=$!
"$worker" -c "$work/config.toml" --controller "127.0.0.1:$ctrl_port" > "$log" 2>&1 &
serve=$!
trap 'kill $serve $gw_pid $ctrl_pid 2>/dev/null || true; rm -rf "$work"' EXIT
for _ in $(seq 1 $(( ${PIE_E2E_BOOT_SECS:-240} / 2 ))); do grep -q "Cluster runtime ready\|✗" "$log" && break; sleep 2; done
grep -q "Cluster runtime ready" "$log" || { echo "the server did not come up"; tail -30 "$log"; tail -20 "$gw_log"; tail -20 "$ctrl_log"; exit 1; }
for _ in $(seq 1 30); do curl -fsS "http://127.0.0.1:$port/_pie/health" 2>/dev/null | grep -q ok && break; sleep 0.5; done
curl -fsS "http://127.0.0.1:$port/_pie/health" | grep -q ok || { echo "gateway did not see the worker"; tail -20 "$gw_log"; tail -20 "$ctrl_log"; exit 1; }

echo "== compat API suite"
uv run --with openai --with anthropic --with google-genai python tests/builtins/test_compat.py --base-url "http://127.0.0.1:$port"

echo "== install and replace live while serving"
submit() { uv run --project packages/python/client python scripts/ci/launch.py "ws://127.0.0.1:$port" "$1" || true; }
wasm=$(cd examples && cargo metadata --format-version 1 --no-deps | jq -r .target_directory)/wasm32-wasip3/release
tc=$wasm/text_completion.wasm
nb=$wasm/naive_baseline.wasm
submit text-completion | grep -q '^error' || { echo "expected: not installed"; exit 1; }
"$pie" -c "$work/config.toml" install "$tc"
submit text-completion | grep -q "^ok.*Paris" || { echo "expected: Paris"; exit 1; }
"$pie" -c "$work/config.toml" install "$nb"
submit naive-baseline | grep -q "^ok.*sampler" || { echo "expected: the second program's output"; exit 1; }
"$pie" -c "$work/config.toml" install "$tc"
submit text-completion | grep -q "^ok.*Paris" || { echo "expected: Paris after the replacement"; exit 1; }

echo "== thin client pie run by bare name"
"$pie" -c "$work/config.toml" run text-completion | grep -q Paris
"$pie" -c "$work/config.toml" ping

if grep -q 'panicked at' "$log"; then echo "the server panicked"; grep -A3 'panicked at' "$log"; exit 1; fi
kill $serve $gw_pid $ctrl_pid 2>/dev/null || true
wait $serve $gw_pid $ctrl_pid 2>/dev/null || true
echo "cuda e2e: ok"
