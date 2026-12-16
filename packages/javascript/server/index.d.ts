import type { PieClient } from '@pie-project/client';

/** The native addon file this platform loads, or null when none is built. */
export function addonPath(): string | null;

/** The `share/pie` directory shipped beside the addon, or null when there is none. */
export function shareDir(): string | null;

/** `pie serve`'s config: the file's shape, as an object or TOML text. */
export type Config = string | Record<string, unknown>;

export interface StartOptions {
  /** Path to a `.zt` artifact or checkpoint directory. In the browser: the artifact's URL. */
  model: string;
  /** The rest of the config (server, engine, runtime, sandbox, …), as an object. */
  config?: Record<string, unknown>;
  /** Node: optional derived-cache directory override (`[runtime] cache_dir`). */
  cacheDir?: string;
  /**
   * Browser only: poem files over the ones this build embeds, each a path under
   * a models directory to its text or a URL. Node uses `config.runtime.models_dir`,
   * and refuses this option rather than ignore it.
   */
  packages?: Record<string, string | URL>;
  /** Browser only: download progress of a lazy boot. */
  onProgress?: (served: number, total: number, from: 'network' | 'cache') => void;
}

/** A running pie engine in this process. The same class serves in Node (native engines) and in the browser (WebGPU). */
export class Server {
  /**
   * Boot the engine; resolves once it is serving, with every registered
   * language component (`import "@pie-project/language-python"`) installed.
   */
  static start(options: StartOptions | Config): Promise<Server>;
  /** `pie://local` for the embedded in-process engine. */
  readonly url: string;
  /** True until `shutdown()` resolves. */
  readonly running: boolean;
  /** A language component (`python`, `javascript`) from bytes or a URL. */
  installLanguage(language: 'python' | 'javascript' | string, source: Uint8Array | ArrayBuffer | URL | string): Promise<string>;
  /** Installs a program among the system's; resolves to its `name@<hash>`. */
  install(source: Uint8Array | ArrayBuffer | URL | string, file?: string | null): Promise<string>;
  /** A `PieClient` connected to this engine; closed by `shutdown()`. */
  connect(options?: { identity?: string }): Promise<PieClient>;
  /** Stop the engine and release it. Idempotent. */
  shutdown(): Promise<void>;
}
