// `@pie-project/server`: what `pie serve` boots, inside a Node process.
//
//   import { Server } from '@pie-project/server';
//   const server = await Server.start({ server: { listen: '127.0.0.1:0' }, model: { name: 'default', arch: 'qwen35.poem', weights: './qwen35-0.8b.zt' } });
//   const client = await server.connect();
//   ...
//   await server.shutdown();
//
// The engine is a napi-rs addon: `pie-server.<platform>-<arch>.node` beside
// this file when built from source (`build.sh`), else the platform package
// `@pie-project/server-<platform>-<arch>` npm installed as an optional
// dependency; this wrapper loads it and adds `connect()`.

import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { PieClient, programFile } from '@pie-project/client';
import { attachLanguages } from '@pie-project/server-web/languages';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const target = `${process.platform}-${process.arch}`;

/** The addon this platform loads: a local build, else the platform package; null when neither is present. */
export function addonPath() {
  const local = join(here, `pie-server.${target}.node`);
  if (existsSync(local)) return local;
  try {
    return require.resolve(`@pie-project/server-${target}`);
  } catch {
    return null;
  }
}

/** `share/pie` beside the addon, which the runtime loads its policies, drivers and models from; null when it was built without. */
export function shareDir() {
  const addon = addonPath();
  const share = addon && join(dirname(addon), 'share', 'pie');
  return share && existsSync(share) ? share : null;
}

let native = null;
function load() {
  if (native) return native;
  const path = addonPath();
  if (!path) {
    throw new Error(
      `@pie-project/server: no native addon for ${target}: npm did not install @pie-project/server-${target} ` +
        '(no build for this platform, or optional dependencies were skipped), and none is built beside ' +
        `${here} (\`npm run build\` builds one; it needs the Rust toolchain)`,
    );
  }
  native = require(path);
  return native;
}

function isBytes(source) {
  return source instanceof Uint8Array || source instanceof ArrayBuffer;
}

function urlOf(source) {
  if (source instanceof URL) return source;
  try {
    return new URL(String(source));
  } catch {
    return pathToFileURL(String(source));
  }
}

/** Bytes from what `install*` accept: bytes, or a file/http URL to read. */
async function bytesOf(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  const url = urlOf(source);
  if (url.protocol === 'file:') return new Uint8Array(await readFile(fileURLToPath(url)));
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
  return new Uint8Array(await response.arrayBuffer());
}

/** Under Node a language package that is installed need not be imported by hand: importing it here registers it. */
async function importInstalledLanguages() {
  for (const language of ['python', 'javascript']) {
    try {
      await import(`@pie-project/language-${language}`);
    } catch (error) {
      if (error?.code !== 'ERR_MODULE_NOT_FOUND') throw error;
    }
  }
}

function inprocSocketClass(handle) {
  return class InprocSocket extends EventTarget {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;

    constructor(url) {
      super();
      this.url = url;
      this.binaryType = 'blob';
      this.readyState = InprocSocket.CONNECTING;
      this.onopen = null;
      this.onmessage = null;
      this.onerror = null;
      this.onclose = null;
      this.session = null;
      queueMicrotask(() => {
        if (this.readyState !== InprocSocket.CONNECTING) return;
        try {
          this.session = handle.openSession();
          this.readyState = InprocSocket.OPEN;
          this.onopen?.(new Event('open'));
          this.pump();
        } catch (error) {
          this.readyState = InprocSocket.CLOSED;
          this.onerror?.(error);
        }
      });
    }

    send(data) {
      if (this.readyState !== InprocSocket.OPEN) throw new Error('socket is not open');
      const buf = Buffer.isBuffer(data) ? data : Buffer.from(data);
      try {
        handle.sendFrame(this.session, buf);
      } catch (error) {
        this.onerror?.(error);
      }
    }

    async pump() {
      while (this.readyState === InprocSocket.OPEN) {
        let frames;
        try {
          frames = await handle.recvFrames(this.session, 1000, 64);
        } catch (error) {
          if (this.readyState === InprocSocket.OPEN) this.onerror?.(error);
          break;
        }
        if (frames.length === 0 && !handle.running) break;
        for (const frame of frames) {
          const data = this.binaryType === 'blob'
            ? new Blob([frame])
            : frame.buffer.slice(frame.byteOffset, frame.byteOffset + frame.byteLength);
          this.onmessage?.({ data });
        }
      }
    }

    close() {
      if (this.readyState === InprocSocket.CLOSED) return;
      this.readyState = InprocSocket.CLOSED;
      if (this.session !== null) handle.closeSession(this.session);
      this.onclose?.(new Event('close'));
    }
  };
}

/** A running pie engine in this process. */
export class Server {
  #handle;
  #clients = [];
  #detach = null;

  constructor(handle) {
    this.#handle = handle;
  }

  /**
   * Boot the engine. `{ model, config }` names the `.zt` artifact served
   * (`[model] weights`) and gives the rest of `pie serve`'s config as an
   * object, its architecture in `config.model` (`arch`, `args`); a bare
   * config — TOML text, or an object of the file's shape — is accepted as
   * well. `server.listen` at port 0 asks the OS
   * for a free port; `url` says which. Resolves once the engine is serving,
   * with every registered language component installed.
   */
  static async start(options) {
    let config = options;
    if (options && typeof options === 'object' && typeof options.model === 'string') {
      const { model, config: rest = {}, packages = {}, cacheDir } = options;
      if (Object.keys(packages).length > 0) {
        throw new Error('Server.start: `packages` is for the browser; under Node, set `config.runtime.models_dir`');
      }
      if (rest === null || typeof rest !== 'object' || Array.isArray(rest)) {
        throw new Error('Server.start: with `model`, `config` must be a plain object');
      }
      const runtime = cacheDir ? { ...(rest.runtime ?? {}), cache_dir: cacheDir } : rest.runtime;
      config = {
        ...rest,
        ...(runtime ? { runtime } : {}),
        model: { name: 'default', ...(rest.model ?? {}), weights: model },
      };
    }
    const api = load();
    const share = shareDir();
    const handle = typeof config === 'string' ? await api.startToml(config, share) : await api.start(config, share);
    const server = new Server(handle);
    try {
      await importInstalledLanguages();
      server.#detach = await attachLanguages(server);
    } catch (err) {
      await server.shutdown();
      throw err;
    }
    return server;
  }

  /** `pie://local` for the embedded in-process engine. */
  get url() {
    return this.#handle.url;
  }

  /** True until `shutdown()` resolves. */
  get running() {
    return this.#handle.running;
  }

  /** A language component (`python`, `javascript`) from bytes or a URL; a script inferlet in that language runs once this resolves. */
  async installLanguage(language, source) {
    const handle = this.#alive();
    return handle.installLanguage(language, Buffer.from(await bytesOf(source)));
  }

  async install(source, file = null) {
    const handle = this.#alive();
    if (!file) {
      if (isBytes(source)) throw new Error('Server.install: bytes need `file`, the program\'s file name (`x.wasm`, `x.py`, `x.js`)');
      file = programFile(urlOf(source));
    }
    return handle.install(Buffer.from(await bytesOf(source)), file);
  }

  /** A `PieClient` connected in-process to this engine. Closed by `shutdown()`. */
  async connect({ identity = 'default/node' } = {}) {
    const handle = this.#alive();
    const Socket = inprocSocketClass(handle);
    const client = new PieClient(handle.url, { WebSocket: Socket, identity });
    await client.connect();
    this.#clients.push(client);
    return client;
  }

  /** Close the clients from `connect()`, then stop the engine. Idempotent. */
  async shutdown() {
    this.#detach?.();
    this.#detach = null;
    for (const client of this.#clients.splice(0)) {
      try {
        await client.close();
      } catch {
        // already gone
      }
    }
    await this.#handle.shutdown();
  }

  #alive() {
    if (!this.running) throw new Error('the server is shut down');
    return this.#handle;
  }
}
