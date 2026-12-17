#!/usr/bin/env bash
# The engine end to end without a GPU: a random-weight miniature of Qwen3.5
# served by `pie` on Mesa's lavapipe (CPU Vulkan), then the inferlet library
# corner cases, one compat API call, and — when PIE_LANGUAGES_DIR
# holds the two pie-language-*.tar.gz — a Python and a JavaScript inferlet.
#
#   PIE_ENGINE          wgpu (default) or vulkan
#   PIE_TOKENIZER_DIR   a directory with Qwen3.5's tokenizer files
#   PIE_LANGUAGES_DIR   where pie-language-python.tar.gz and -javascript.tar.gz are
# With no argument the script builds and serves. CI times `build` and `serve` separately.
set -euo pipefail
cd "$(dirname "$0")/../.."

engine=${PIE_ENGINE:-wgpu}

build() {
  echo "== pie daemons + thin client + ztensor ($engine engine)"
  cargo build --release -p pie -p pie-controller -p pie-gateway -p ztensor-cli
  cargo build --release -p pie-worker --features "$engine"
  echo "== inferlets (wasm32-wasip3)"
  (cd inferlets && cargo build -q --release -p text-completion -p naive-baseline)
}

case "${1:-}" in
  build) build; exit ;;
  ""|serve) ;;
  *) echo "usage: $0 [build|serve]" >&2; exit 2 ;;
esac

work=${PIE_LAVAPIPE_WORK:-$(mktemp -d)}
mkdir -p "$work/cache"
port=${PIE_LAVAPIPE_PORT:-28419}
ctrl_port=$((port + 1))
worker_port=$((port + 2))
ws="ws://127.0.0.1:$port/v1/ws"
http="http://127.0.0.1:$port"

echo "== a random-weight snapshot"
tok=()
if [ -n "${PIE_TOKENIZER_DIR:-}" ]; then tok=(--tokenizer "$PIE_TOKENIZER_DIR"); fi
python3 scripts/tiny_qwen35.py "$work/snapshot" "${tok[@]}"

if [[ $# == 0 ]]; then build; fi
controller=./target/release/pie-controller
gateway=./target/release/pie-gateway
worker=./target/release/pie-worker
pie=./target/release/pie
ztensor=./target/release/ztensor

echo "== ztensor import"
artifact="$work/tiny.$engine.zt"
"$ztensor" import "$work/snapshot" --platform "$engine" --deployment qwen35-tiny-u4g64-kv-bf16 --out "$artifact"

lang_toml=""
if [ -n "${PIE_LANGUAGES_DIR:-}" ]; then
  mkdir -p "$work/lang-root"
  for language in python javascript; do
    tar -C "$work/lang-root" -xzf "$PIE_LANGUAGES_DIR/pie-language-$language.tar.gz"
  done
  lang_toml="languages_dir = \"$work/lang-root/languages\""
fi

# llvmpipe is too slow to time the roofline rates on (a measuring boot ran
# past seven minutes and its fences timed out): the load measures nothing
# (`[engine] measure = false`, each rate served by the estimate, named in the
# log), so the budget holds only the model and its pools, as main's did.

case "$engine" in
  wgpu)   engine_toml=$'type = "wgpu"\nbackends = "vulkan"\ndevice = ["wgpu:0"]' ;;
  vulkan) engine_toml=$'type = "vulkan"\ndevice = ["vulkan:0"]' ;;
  *) echo "PIE_ENGINE must be wgpu or vulkan"; exit 2 ;;
esac
cat > "$work/config.toml" <<TOML
[server]
listen = "127.0.0.1:$port"
[model]
name = "default"
source = "$artifact"
[runtime]
cache_dir = "$work/cache"
$lang_toml
[engine]
$engine_toml
measure = false
[engine.memory]
budget_device = "1GiB"
[sandbox]
allow_fs = false
allow_network = true
network_allowed_hosts = ["*"]
TOML

echo "== serve on lavapipe"
icd=${PIE_VULKAN_ICD:-$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)}
if [ -z "$icd" ]; then echo "no lavapipe ICD under /usr/share/vulkan/icd.d (install mesa-vulkan-drivers)"; exit 1; fi
"$controller" --listen "127.0.0.1:$ctrl_port" > "$work/controller.log" 2>&1 &
ctrl_pid=$!
"$gateway" --listen "127.0.0.1:$port" --worker-listen "127.0.0.1:$worker_port" --controller "127.0.0.1:$ctrl_port" > "$work/gateway.log" 2>&1 &
gw_pid=$!
VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd" "$worker" -c "$work/config.toml" --controller "127.0.0.1:$ctrl_port" > "$work/serve.log" 2>&1 &
server=$!
trap 'kill $server $gw_pid $ctrl_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do
  grep -q "Cluster runtime ready" "$work/serve.log" && break
  if ! kill -0 $server 2>/dev/null; then sed 's/\x1b\[[0-9;]*m//g' "$work/serve.log" | grep -v "RPC{" | tail -20; exit 1; fi
  sleep 1
done
grep -q "Cluster runtime ready" "$work/serve.log" || { echo "the server did not come up"; tail -20 "$work/serve.log"; tail -20 "$work/gateway.log"; tail -20 "$work/controller.log"; exit 1; }
for _ in $(seq 1 30); do
  curl -fsS "$http/v1/models" 2>/dev/null | grep -q '"id"' && break
  sleep 0.5
done
curl -fsS "$http/v1/models" | grep -q '"id"' || { echo "gateway did not see the worker"; tail -20 "$work/gateway.log"; tail -20 "$work/controller.log"; exit 1; }

echo "== corners"
PIE_CORNERS_FIXTURE=1 node tests/browser/tools/native.mjs "$ws" | grep -v "^RESULT" | cut -c1-160
echo "== compat API: one chat completion through the built-in inferlet"
curl -fsS -X POST "$http/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["choices"][0]["message"]["role"]=="assistant", r; print("chat completion:", json.dumps(r["choices"][0]["message"])[:120])'

if [ -n "${PIE_LANGUAGES_DIR:-}" ]; then
  echo "== a Python and a JavaScript inferlet, uploaded live over WebSocket"
  "$pie" -c "$work/config.toml" install inferlets/text-completion-py/main.py
  "$pie" -c "$work/config.toml" install inferlets/text-completion-js/index.js
  for name in text-completion-py text-completion-js; do
    uv run --project packages/python/client python scripts/ci/launch.py "$ws" "$name" | tee /dev/stderr | grep -q '^ok' || exit 1
  done
fi

sed 's/\x1b\[[0-9;]*m//g' "$work/serve.log" | grep -v "RPC{" | grep -E "ERROR|panic" | head -5 || true
echo "== done"
