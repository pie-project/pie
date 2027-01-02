import { PieClient, programFile } from "@pie-project/client";

export { PieClient, programFile };

export interface LoadInfo {
  worker: boolean;
}

export interface LoadOptions {
  worker?: boolean;
  log?: string;
  wasmUrl?: string;
  fresh?: boolean;
}

export interface BootSummary {
  model: string;
  deployment: string;
  trace: string;
  weight_bytes: number;
  kv_pages: number;
  [key: string]: unknown;
}

export function load(options?: LoadOptions): Promise<LoadInfo>;

export function bootLazy(
  url: string,
  config?: string,
  onProgress?: (served: number, total: number, from: "network" | "cache") => void,
  /** Paths under a models directory to their text. */
  packages?: Record<string, string>,
  /** Drivers already compiled, by file. */
  precompiled?: Record<string, Uint8Array>,
): Promise<BootSummary>;

export function awaitCache(): Promise<void>;

/** Installs a program among the system's; resolves to its `name@<hash>`. */
export function install(bytes: Uint8Array | ArrayBuffer, file: string): Promise<string>;

export function client(): PieClient;

export function connect(): Promise<PieClient>;

export function memoryBytes(): Promise<number>;

export { registerLanguage, registeredLanguages, attachLanguages } from "./src/languages.js";

export interface StartOptions extends LoadOptions {
  /** The URL of the `.zt` artifact, served with Range support. */
  model: string;
  /**
   * The boot config: an object, or TOML text. `arch` and `args` name the
   * architecture serving the artifact (`qwen35.poem`, `{ size: "d0p8b" }`), as
   * `[model] arch` and `args` do for `pie-server`; an object in the Node
   * host's shape (`model: { arch, args }`) is read the same, its `server`
   * table dropped. `routes` mounts the drivers
   * at path prefixes (`{ "/": { driver: "chatml.wasm", args: { format:
   * "qwen35" } } }`), as `[routes]` does (drivers/README.md gives each
   * model's); with none, the API routes answer 404. The drivers lie beside
   * the bundle (`drivers/<name>.wasm`), and only those mounted are fetched;
   * a name of none of them is refused with their list. `measure: true` times
   * the device first, minutes of it on a first visit, and picks its kernels
   * and fire sizes by that; what it measures is kept in the origin's private
   * file system, and later visits read it whether they ask or not. Unstated,
   * a tab measures nothing.
   */
  config?: Record<string, unknown> | string;
  /**
   * Poem files over the ones this package ships, as `[runtime] models_dir`
   * does for `pie-server`: a path under that directory (`qwen3.poem`,
   * `mimo2.poem`, `lib/nn.poem`) to its text, or a URL to fetch it
   * from. The boot is refused if one does not load.
   */
  packages?: Record<string, string | URL>;
  /**
   * Drivers the boot mounts, by file (`tts.wasm`), compiled by
   * `precompileComponent` (the `precompile` entry point) on this same build.
   * It spares the boot compiling them, seconds each for a large one; one that
   * does not fetch or load is compiled as before.
   */
  precompiled?: Record<string, Uint8Array | ArrayBuffer | URL | string>;
  onProgress?: (served: number, total: number, from: "network" | "cache") => void;
}

/** One running pie in this tab, with the surface of the Node host. */
export class Server {
  static start(options: StartOptions): Promise<Server>;
  readonly summary: BootSummary;
  readonly url: string;
  readonly running: boolean;
  /**
   * Resolves, with the reason, once the browser has taken the GPU from this
   * page (out of memory, a driver reset). It does not come back: every
   * request after it fails, until the page is reloaded, or shuts this server
   * down and starts another (not with `worker: false`: reload the page).
   */
  readonly lost: Promise<string>;
  /** `precompiled` is the same component from `precompileComponent` (the
   * `precompile` entry point) on this same build; it spares the first
   * script inferlet compiling the component, which takes seconds in a tab. */
  installLanguage(
    language: "python" | "javascript" | string,
    source: Uint8Array | ArrayBuffer | URL | string,
    options?: { precompiled?: Uint8Array | ArrayBuffer | URL | string },
  ): Promise<string>;
  install(source: Uint8Array | ArrayBuffer | URL | string, file?: string | null): Promise<string>;
  connect(): Promise<PieClient>;
  memoryBytes(): Promise<number>;
  awaitCache(): Promise<void>;
  shutdown(): Promise<void>;
}
