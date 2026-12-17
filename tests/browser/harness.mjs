import * as pie from "../../packages/javascript/server-web/dist/pie.mjs";

export const DEFAULT_MODEL = "models/qwen--qwen3-5-0-8b.qwen35_d0p8b.wgpu.zt";
export const SHORT = "The capital of France is";

export function page() {
  const out = document.getElementById("out");
  const log = (s) => { out.textContent += s + "\n"; console.log(s); };
  const params = new URLSearchParams(location.search);
  const modelUrl = params.get("model") ?? DEFAULT_MODEL;
  const results = [];
  const verdict = (name, ok, detail) => {
    results.push({ name, ok, detail: String(detail) });
    log(`${ok ? "ok  " : "FAIL"} ${name}: ${String(detail).slice(0, 180)}`);
    return ok;
  };
  const check = async (name, fn, expect) => {
    let detail;
    let ok;
    try {
      detail = await fn();
      ok = expect ? expect(detail) : true;
    } catch (e) {
      detail = `threw: ${e.message ?? e}`;
      ok = expect ? expect(detail) : false;
    }
    return verdict(name, ok, detail);
  };
  const finish = (status) => window.__pie_done?.(status);
  const fail = (e) => { log(`failed: ${e.stack ?? e}`); finish(1); };
  return { log, params, modelUrl, results, check, verdict, finish, fail };
}

/** The `packages` param (JSON: a path under a models directory, such as
 * `tiny_qwen35.poem`, to the URL of its text from the page) as the texts a
 * boot lays over the models the package ships. */
export async function packagesOf(params) {
  const urls = Object.entries(JSON.parse(params.get("packages") ?? "{}"));
  return Object.fromEntries(await Promise.all(urls.map(async ([path, url]) => {
    const r = await fetch(new URL(url, location.href));
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return [path, await r.text()];
  })));
}

export function loadRuntime(params) {
  return pie.load({ log: params.get("log") ?? undefined, worker: params.get("worker") !== "0" });
}

const LANGUAGE = { wasm: null, py: "python", js: "javascript" };

export async function inferletBytes(name) {
  const stem = name.replace(/-/g, "_");
  for (const ext of Object.keys(LANGUAGE)) {
    const r = await fetch(`inferlets/${stem}.${ext}`);
    if (r.ok) return { bytes: new Uint8Array(await r.arrayBuffer()), file: `${name}.${ext}`, language: LANGUAGE[ext] };
  }
  throw new Error(`no inferlets/${stem}.{wasm,py,js} beside the page; tools/inferlets.sh copies them from examples`);
}

const languages = new Map();

/** Install a language component once per page. */
export async function ensureLanguage(language) {
  if (!languages.has(language)) {
    languages.set(language, (async () => {
      const r = await fetch(`languages/${language}.wasm`);
      if (!r.ok) throw new Error(`no ${language} language component beside the page (languages/${language}.wasm); tools/inferlets.sh copies it from target/languages`);
      await pie.installLanguage(language, new Uint8Array(await r.arrayBuffer()));
    })());
  }
  return languages.get(language);
}

export async function installInferlet(name) {
  const { bytes, file, language } = await inferletBytes(name);
  if (language) await ensureLanguage(language);
  return { program: await pie.install(bytes, file), bytes, file };
}

export const connect = pie.connect;

export async function run(client, program, input, onEvent) {
  const proc = await client.launchProcess(program, input);
  for (;;) {
    const m = await proc.recv();
    onEvent?.(m);
    if (m.event === "return" || m.event === "error") return m;
  }
}

export async function complete(program, input) {
  const client = await connect();
  const t = performance.now();
  try {
    const last = await run(client, program, input);
    return { event: last.event, value: last.value, ms: performance.now() - t };
  } finally {
    await client.close();
  }
}
