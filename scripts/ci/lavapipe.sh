#!/usr/bin/env bash
# The engine end to end without a GPU: a random-weight miniature of Qwen3.5
# (`qwen35.poem` at the widths its arguments state over its 0.8B)
# served by `pie` on Mesa's lavapipe (CPU Vulkan), then the inferlet library
# corner cases, one compat API call, and — when PIE_LANGUAGES_DIR
# holds the two pie-language-*.tar.gz — a Python and a JavaScript inferlet.
#
#   PIE_ENGINE          wgpu (default) or vulkan
#   PIE_TOKENIZER_DIR   a directory with Qwen3.5's tokenizer files
#   PIE_LANGUAGES_DIR   where pie-language-python.tar.gz and -javascript.tar.gz are
set -euo pipefail
cd "$(dirname "$0")/../.."

engine=${PIE_ENGINE:-wgpu}
work=${PIE_LAVAPIPE_WORK:-$(mktemp -d)}
mkdir -p "$work/cache"
port=${PIE_LAVAPIPE_PORT:-28419}
ctrl_port=$((port + 1))
worker_port=$((port + 2))
ws="ws://127.0.0.1:$port/_pie/ws"
http="http://127.0.0.1:$port"

echo "== a random-weight snapshot"
tok=()
if [ -n "${PIE_TOKENIZER_DIR:-}" ]; then tok=(--tokenizer "$PIE_TOKENIZER_DIR"); fi
python3 scripts/tiny_qwen35.py "$work/snapshot" "${tok[@]}"

echo "== pie daemons + thin client + ztensor ($engine engine)"
cargo build --release -p pie -p pie-controller -p pie-gateway -p ztensor-cli
cargo build --release -p pie-worker --features "$engine"
bash scripts/build-policies.sh  # the worker and controller load them from policies/target/components
bash scripts/build-drivers.sh   # the route below serves chatml from drivers/target/wasm32-wasip3/release
controller=./target/release/pie-controller
gateway=./target/release/pie-gateway
worker=./target/release/pie-worker
pie=./target/release/pie
ztensor=./target/release/ztensor
echo "== inferlets (wasm32-wasip3)"
(cd examples && cargo build -q --release -p text-completion -p naive-baseline)

echo "== ztensor import"
artifact="$work/tiny.$engine.zt"
"$ztensor" import --arch qwen35.poem -a size=d0p8b -a vision=false -a hidden=256 -a layers=4 -a q_heads=4 -a head_dim=64 -a rotary_dim=32 -a k_heads=4 -a v_heads=8 -a inter=512 -a trunk_dtype=u4g64 "$work/snapshot" --out "$artifact"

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
arch = "qwen35.poem"
args = { size = "d0p8b", vision = false, hidden = 256, layers = 4, q_heads = 4, head_dim = 64, rotary_dim = 32, k_heads = 4, v_heads = 8, inter = 512, trunk_dtype = "u4g64" }
weights = "$artifact"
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
[routes]
"/" = { driver = "$PWD/drivers/target/wasm32-wasip3/release/chatml.wasm", args = { format = "qwen35" } }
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
  curl -fsS "$http/_pie/health" 2>/dev/null | grep -q ok && break
  sleep 0.5
done
curl -fsS "$http/_pie/health" | grep -q ok || { echo "gateway did not see the worker"; tail -20 "$work/gateway.log"; tail -20 "$work/controller.log"; exit 1; }

echo "== corners"
PIE_CORNERS_FIXTURE=1 node tests/browser/tools/native.mjs "$ws" | grep -v "^RESULT" | cut -c1-160
echo "== compat API: one chat completion through the route's driver"
curl -fsS -X POST "$http/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["choices"][0]["message"]["role"]=="assistant", r; print("chat completion:", json.dumps(r["choices"][0]["message"])[:120])'

if [ -n "${PIE_LANGUAGES_DIR:-}" ]; then
  echo "== a Python and a JavaScript inferlet, uploaded live over WebSocket"
  "$pie" -c "$work/config.toml" install examples/text-completion-py/main.py
  "$pie" -c "$work/config.toml" install examples/text-completion-js/index.js
  for name in text-completion-py text-completion-js; do
    uv run --project packages/python/client python scripts/ci/launch.py "$ws" "$name" | tee /dev/stderr | grep -q '^ok' || exit 1
  done
fi

sed 's/\x1b\[[0-9;]*m//g' "$work/serve.log" | grep -v "RPC{" | grep -E "ERROR|panic" | head -5 || true
echo "== done"
