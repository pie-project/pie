#!/usr/bin/env bash
# pie on a real GPU, end to end: a debug `pie` with the CUDA engine serves
# Qwen3.5-0.8B; the compat API suite runs against it; an inferlet is
# installed, replaced and removed while it runs; `pie run` resolves a bare
# name. PIE_HOME holds the model between runs (the runner's volume).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PIE_HOME="${PIE_HOME:-$HOME/.pie}"
port=${PIE_E2E_PORT:-18517}
ctrl_port=$((port + 1))
worker_port=$((port + 2))
target_dir=${CARGO_TARGET_DIR:-target}/debug
controller=$target_dir/pie-controller
gateway=$target_dir/pie-gateway
pie=$target_dir/pie

cargo build -p pie-controller -p pie-gateway
cargo build -p pie --features cuda --bin pie
(cd inferlets && cargo build -q --release -p text-completion -p naive-baseline)

# Download local checkpoint snapshot if not already cached, then import into PIE_HOME.
snap="$PIE_HOME/sources/Qwen--Qwen3.5-0.8B"
if [ ! -f "$snap/config.json" ]; then
    uvx --from huggingface_hub hf download Qwen/Qwen3.5-0.8B --local-dir "$snap"
fi
"$pie" model import "$snap"
"$pie" model list
mkdir -p "$PIE_HOME"
cat > "$PIE_HOME/config.toml" <<TOML
[server]
listen = "127.0.0.1:$port"
[model]
name = "default"
source = "Qwen/Qwen3.5-0.8B"
[engine]
type = "cuda"
device = ["cuda:0"]
[sandbox]
allow_fs = false
allow_network = true
network_allowed_hosts = ["*"]
TOML
"$pie" doctor || true

"$pie" inferlet remove text-completion >/dev/null 2>&1 || true
log="${RUNNER_TEMP:-/tmp}/pie-serve.log"
ctrl_log="${RUNNER_TEMP:-/tmp}/pie-controller.log"
gw_log="${RUNNER_TEMP:-/tmp}/pie-gateway.log"
"$controller" --listen "127.0.0.1:$ctrl_port" > "$ctrl_log" 2>&1 &
ctrl_pid=$!
"$gateway" --listen "127.0.0.1:$port" --worker-listen "127.0.0.1:$worker_port" --controller "127.0.0.1:$ctrl_port" > "$gw_log" 2>&1 &
gw_pid=$!
"$pie" -c "$PIE_HOME/config.toml" serve --controller "127.0.0.1:$ctrl_port" > "$log" 2>&1 &
serve=$!
trap 'kill $serve $gw_pid $ctrl_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do grep -q "Cluster runtime ready\|✗" "$log" && break; sleep 2; done
grep -q "Cluster runtime ready" "$log" || { echo "the server did not come up"; tail -30 "$log"; tail -20 "$gw_log"; tail -20 "$ctrl_log"; exit 1; }
for _ in $(seq 1 30); do curl -fsS "http://127.0.0.1:$port/v1/models" 2>/dev/null | grep -q '"id"' && break; sleep 0.5; done
curl -fsS "http://127.0.0.1:$port/v1/models" | grep -q '"id"' || { echo "gateway did not see the worker"; tail -20 "$gw_log"; tail -20 "$ctrl_log"; exit 1; }

echo "== compat API suite"
uv run --with openai --with anthropic --with google-genai python tests/builtins/test_compat.py --base-url "http://127.0.0.1:$port"

echo "== install, replace and remove while serving"
submit() { uv run --project packages/python/client python scripts/ci/launch.py "ws://127.0.0.1:$port" "$1" || true; }
wasm=$(cd inferlets && cargo metadata --format-version 1 --no-deps | jq -r .target_directory)/wasm32-wasip3/release
tc=$wasm/text_completion.wasm
nb=$wasm/naive_baseline.wasm
submit text-completion | grep -q '^error' || { echo "expected: not installed"; exit 1; }
"$pie" inferlet install "$tc"
submit text-completion | grep -q "^ok.*Paris" || { echo "expected: Paris"; exit 1; }
"$pie" inferlet install "$nb"
submit naive-baseline | grep -q "^ok.*sampler" || { echo "expected: the second program's output"; exit 1; }
"$pie" inferlet install "$tc"
submit text-completion | grep -q "^ok.*Paris" || { echo "expected: Paris after the replacement"; exit 1; }
"$pie" inferlet remove text-completion
submit text-completion | grep -q '^error' || { echo "expected: removed"; exit 1; }
"$pie" inferlet remove naive-baseline
if grep -q 'panicked at' "$log"; then echo "the server panicked"; grep -A3 'panicked at' "$log"; exit 1; fi
kill $serve $gw_pid $ctrl_pid 2>/dev/null || true
wait $serve $gw_pid $ctrl_pid 2>/dev/null || true

echo "== pie run by bare name"
"$pie" -c "$PIE_HOME/config.toml" run text-completion | grep -q Paris
echo "cuda e2e: ok"
