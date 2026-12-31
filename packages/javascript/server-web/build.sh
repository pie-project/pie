#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

profile="${1:-release}"
case "$profile" in
  release) flag="--release"; dir=release ;;
  dist) flag="--profile dist"; dir=dist ;;
  min) flag="--profile release-min"; dir=release-min ;;
  dev) flag=""; dir=debug ;;
  *) echo "usage: $0 [release|dist|min|dev]" >&2; exit 2 ;;
esac

echo "== host (wasm32-unknown-unknown, $profile)"
CARGO_TARGET_DIR=target-wasm cargo build --target wasm32-unknown-unknown -p pie-browser $flag \
  --config "$(CARGO_TARGET_DIR=target-wasm python3 scripts/build-path-audit.py --cargo-config)"

echo "== wasm-bindgen"
rm -rf packages/javascript/server-web/pkg
wasm-bindgen --target web --out-dir packages/javascript/server-web/pkg --out-name pie_browser \
  "target-wasm/wasm32-unknown-unknown/$dir/pie_browser.wasm"
cp packages/javascript/server-web/src/platform.mjs packages/javascript/server-web/pkg/platform.mjs
# wasm-bindgen 0.2.128 stores a string-returning import's (ptr, len) through the
# signed i32 `arg0`, so an out-pointer above 2 GiB throws; coerce it unsigned.
n=$(grep -c 'setInt32(arg0 + 4 \* ' packages/javascript/server-web/pkg/pie_browser.js || true)
sed -i.orig 's/setInt32(arg0 + 4 \* /setInt32((arg0 >>> 0) + 4 * /g' packages/javascript/server-web/pkg/pie_browser.js
rm packages/javascript/server-web/pkg/pie_browser.js.orig
echo "glue: $n out-pointer stores made unsigned"
ls -la packages/javascript/server-web/pkg/pie_browser_bg.wasm

echo "== models"
node - models packages/javascript/server-web/pkg/models.mjs <<'JS'
// Every poem file of models/, by its path there: what the page serves from.
const fs = require("node:fs");
const [root, out] = process.argv.slice(2);
const files = fs.readdirSync(root, { recursive: true })
  .map((file) => file.replaceAll("\\", "/"))
  .filter((file) => file.endsWith(".poem"))
  .sort();
const models = Object.fromEntries(files.map((file) => [file, fs.readFileSync(`${root}/${file}`, "utf8")]));
fs.writeFileSync(out, `export default ${JSON.stringify(models)};\n`);
console.log(`${files.length} files`);
JS

echo "== drivers"
# Each a file beside the bundle, fetched by name when a boot binds it.
rm -rf packages/javascript/server-web/pkg/drivers
scripts/build-drivers.sh packages/javascript/server-web/pkg/drivers
node - packages/javascript/server-web/pkg/drivers packages/javascript/server-web/pkg/drivers.mjs <<'JS'
// The drivers' names, which the runtime refuses any other by, and the files
// they ship beside them (`<name>.share/<file>`).
const fs = require("node:fs");
const [dir, out] = process.argv.slice(2);
const names = fs.readdirSync(dir).filter((file) => file.endsWith(".wasm")).map((file) => file.slice(0, -5)).sort();
const shared = names.map((name) => `${name}.share`).filter((folder) => fs.existsSync(`${dir}/${folder}`))
  .flatMap((folder) => fs.readdirSync(`${dir}/${folder}`).sort().map((file) => `${folder}/${file}`));
fs.writeFileSync(out, `export default ${JSON.stringify(names)};\nexport const shared = ${JSON.stringify(shared)};\n`);
console.log(`${names.length} drivers, ${shared.length} files beside them`);
JS

echo "== bundle"
[ -x packages/javascript/node_modules/.bin/esbuild ] || npm --prefix packages/javascript install --include=dev --no-audit --no-fund
npm --prefix packages/javascript/server-web run -s bundle
ls -la packages/javascript/server-web/dist/
[ "$profile" = dev ] || python3 scripts/build-path-audit.py packages/javascript/server-web/dist
echo "== done"
