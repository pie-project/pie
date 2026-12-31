/**
 * @file pie-client.js
 * A JavaScript client library for the Pie WebSocket server (Protocol v2).
 *
 * @requires msgpack-lite
 * @requires blake3
 */

import msgpack from 'msgpack-lite';
import { blake3 } from '@noble/hashes/blake3.js';
import { bytesToHex } from '@noble/hashes/utils.js';

function closedBecause(event) {
    const why = 'WebSocket connection closed.';
    if (!event || !event.code || event.code === 1000) return why;
    return `${why} (${event.code}${event.reason ? `: ${event.reason}` : ''})`;
}

/**
 * A simple asynchronous queue.
 */
class AsyncQueue {
    constructor() {
        this._values = [];
        this._resolvers = [];
    }

    put(value) {
        if (this._resolvers.length > 0) {
            const resolve = this._resolvers.shift();
            resolve(value);
        } else {
            this._values.push(value);
        }
    }

    get() {
        return new Promise((resolve) => {
            if (this._values.length > 0) {
                resolve(this._values.shift());
            } else {
                this._resolvers.push(resolve);
            }
        });
    }

    isEmpty() {
        return this._values.length === 0;
    }
}

const CHUNK_SIZE = 256 * 1024; // 256 KiB
/** Writes an ArrayBuffer as msgpack `bin`: a Uint8Array goes out as `bin` only through a Buffer. */
const BIN = msgpack.createCodec({ binarraybuffer: true });

function hashBytes(bytes) {
    return bytesToHex(blake3(bytes));
}

const PROGRAM_EXTENSION = { wasm: 'wasm', py: 'py', js: 'js', mjs: 'js' };

export function programFile(path) {
    const text = path instanceof URL ? decodeURIComponent(path.pathname) : String(path);
    const parts = text.replace(/\\/g, '/').replace(/\/+$/, '').split('/');
    const base = parts.pop();
    const dot = base.lastIndexOf('.');
    if (dot <= 0) throw new Error(`${text} has no extension; a program is a .wasm, .py or .js file`);
    const extension = PROGRAM_EXTENSION[base.slice(dot + 1)];
    if (!extension) throw new Error(`${text} is not a program pie can install; a program is a .wasm component or a .py / .js script`);
    const stem = base.slice(0, dot);
    const name = extension !== 'wasm' && (stem === 'main' || stem === 'index') ? (parts.pop() || stem) : stem;
    return `${name.replace(/_/g, '-')}.${extension}`;
}

/**
 * One complete file an inferlet sent, with the name it suggested.
 *
 * A `Buffer` SUBCLASS, deliberately. The `file` event has always carried the
 * payload and nothing else, so every program written against this client does
 * `const [kind, data] = await proc.recv()` and then writes `data`. Returning
 * an object with `{data, name}` would break all of them to add one field.
 * Subclassing means the payload is still a Buffer -- `data.length`,
 * `fs.writeFileSync(p, data)`, `data.subarray(0, 8)` all unchanged -- and
 * `data.name` is the new fact beside it.
 *
 * `name` is `null` for `session.send-file`, which carries no name, and a
 * string for `session.send-file-as`, `send-frames` and `send-pcm`, which do.
 * It is a SUGGESTION off the wire: run it through `fileName()` before joining
 * it to a directory.
 */
const Bytes = globalThis.Buffer ?? Uint8Array;

function concatBytes(chunks) {
    if (globalThis.Buffer) return Buffer.concat(chunks);
    const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
    let at = 0;
    for (const c of chunks) { out.set(c, at); at += c.length; }
    return out;
}

export class ReceivedFile extends Bytes {
    /**
     * @param {Buffer} data The file's bytes.
     * @param {string|null} name The name the inferlet suggested, or null.
     * @returns {ReceivedFile}
     */
    // `wrap`, not `from`: `Buffer.from` is inherited here and means something
    // else, and a static that shadows it with different semantics is a trap.
    static wrap(data, name) {
        // `Object.setPrototypeOf` rather than `new`: Buffer's constructor is
        // deprecated and `Buffer.concat` is what produced these bytes, so the
        // subclass is put on afterwards rather than copying a megabyte to
        // construct it a second time.
        const file = Object.setPrototypeOf(data, ReceivedFile.prototype);
        file.name = name ?? null;
        return file;
    }

    /**
     * A name safe to join onto a directory: the directory part, `..` and NUL
     * stripped, with `fallback` standing in when nothing usable is left.
     *
     * The server sanitises on the way out too; this is the check that counts,
     * because a client does not get to assume the server it is talking to is
     * the one that wrote that code.
     *
     * @param {string} fallback
     * @returns {string}
     */
    fileName(fallback = 'file.bin') {
        const raw = this.name || '';
        const tail = raw.replace(/\\/g, '/').split('/').pop();
        const base = tail.replace(/\0/g, '').trim();
        if (base === '' || base === '.' || base === '..') return fallback;
        return base;
    }
}

export class Inferlet {
    constructor({ fn, name, source }) {
        Object.assign(this, { fn, name, source });
    }

    /** The blake3 hash of the source: the build, as the server keys it. */
    get hash() {
        return hashBytes(new TextEncoder().encode(this.source));
    }

    /** `name@<hash>`, which launches exactly this source. */
    get program() {
        return `${this.name}@${this.hash}`;
    }

    get file() {
        return `${this.name}.js`;
    }
}

/**
 * Mark a function as an inferlet. Its *source* travels (`fn.toString()`),
 * wrapped as a module that exports it, so it must be self-contained: it
 * reaches the inferlet library through the `pie` global the language component provides
 * (`pie.model.encode(...)`, `pie.eta`, ...) and everything else through
 * its one `input` argument; a closure over the caller's variables is a
 * ReferenceError on the server. The program is the hash of its source, so
 * an edit is a new build and an unchanged one is never re-uploaded.
 * @param {Function} fn
 * @returns {Inferlet}
 */
export function inferlet(fn, options = {}) {
    if (typeof fn !== 'function') throw new TypeError('inferlet() takes a function');
    const text = fn.toString();
    // A method shorthand (`{ main(input) {} }`) has no `function` keyword
    // and would not stand alone; an arrow or a function expression does.
    const isPlain = /^(async\s+)?function\b/.test(text) || /^(async\s*)?(\(|[A-Za-z_$][\w$]*\s*=>)/.test(text);
    if (!isPlain) throw new TypeError('inferlet() takes a function declaration, function expression or arrow function');
    const source = `export const main = ${text};\n`;
    // As the server names it from its file: `_` reads as `-`.
    const name = (options.name ?? (fn.name || 'inferlet')).replace(/_/g, '-');
    return new Inferlet({ fn, name, source });
}

export class Process {
    /**
     * @param {PieClient} client The PieClient that owns this process.
     * @param {string} processId The UUID of the process.
     */
    constructor(client, processId, landing = []) {
        this.client = client;
        this.processId = processId;
        // What this process gives back: it exists once the process has ended.
        this.landing = landing;
        this.eventQueue = client.processEventQueues.get(processId);
        if (!this.eventQueue) {
            throw new Error(`Internal error: No event queue for process ${processId}`);
        }
    }

    /**
     * Sends a signal/message to the process (fire-and-forget).
     * @param {string} message The message to send.
     */
    async signal(message) {
        await this.client.signalProcess(this.processId, message);
    }

    /**
     * Transfers a file to the process (fire-and-forget, chunked).
     * @param {Uint8Array|Buffer} fileBytes The file data to transfer.
     */
    async transferFile(fileBytes) {
        await this.client._transferFile(this.processId, fileBytes);
    }

    /**
     * Receives an event from the process. Blocks until an event is available.
     * @returns {Promise<{event: string, value: string|Uint8Array}>}
     */
    async recv() {
        if (!this.eventQueue) {
            throw new Error("Event queue is not available for this process.");
        }
        if (this.ended) {
            const { event, value } = this.ended;
            throw new Error(`process ${this.processId} has ended (${event}): nothing more comes; ${value}`.slice(0, 2000));
        }
        const [event, value] = await this.eventQueue.get();
        if (event === "return") {
            for (const handle of this.landing) handle.exists = true;
        }
        // How it ended, once handed out: nothing follows it.
        if (event === "return" || event === "error") this.ended = { event, value };
        return { event, value };
    }

    /**
     * Drains the process to its end and returns what it returned: parsed
     * JSON when the return is JSON, else the string. Stdout and messages are
     * collected on `this.output`; an error rejects.
     * @returns {Promise<any>}
     */
    async result() {
        this.output ??= [];
        for (;;) {
            const { event, value } = await this.recv();
            if (event === 'stdout' || event === 'message') this.output.push(value);
            else if (event === 'return') {
                if (!value) return null;
                try { return JSON.parse(value); } catch { return value; }
            } else if (event === 'error') throw new Error(value);
        }
    }

    /**
     * Requests termination of the process.
     */
    async terminate() {
        await this.client.terminateProcess(this.processId);
    }
}

/**
 * An asynchronous client for interacting with the Pie WebSocket server.
 */
/** `serverUri` with the gateway's `/_pie/ws` path when it names none. */
export function withUpgradePath(serverUri) {
    let url;
    try {
        url = new URL(serverUri);
    } catch {
        return serverUri;
    }
    if (url.pathname.replace(/\/+$/, '') === '') {
        url.pathname = '/_pie/ws';
    }
    return url.toString();
}

const HANDLE_CODES = ["unknown", "dead", "quota", "snapshot_budget", "in_use", "invalid"];

/** The code a refusal's text starts with, if it is one. */
function refusalCode(message) {
    const code = message.split(":", 1)[0];
    return HANDLE_CODES.includes(code) ? code : null;
}

/**
 * A handle op or launch was refused. `code` says how: `unknown`, `dead`,
 * `quota`, `snapshot_budget`, `in_use` or `invalid`.
 */
export class HandleError extends Error {
    constructor(message, code = null) {
        super(message);
        this.code = code ?? refusalCode(message);
    }
}

/**
 * State this session owns between processes. Lazy: nothing exists on the
 * server until a process binds it, so making one costs a name.
 */
export class Handle {
    constructor(client, name, exists = true) {
        this.client = client;
        this.name = name;
        // False for an output a process has yet to make: it can land, and
        // there is nothing yet to move in.
        this.exists = exists;
    }

    /** What the input carries where this handle goes. */
    marker(slot) {
        return { $handle: slot };
    }

    /** An independent copy of this handle as it stands. */
    async fork() {
        const child = this.client._nextHandle();
        await this.client._handleOp({ op: "fork", name: child, from: this.name });
        return new this.constructor(this.client, child);
    }

    async stat() {
        return await this.client._handleOp({ op: "stat", name: this.name });
    }

    /** Keeps this working set at rest under `snapshot`, past this session and
     *  this server. It stays as it was. */
    async save(snapshot) {
        return await this.client._handleOp({ op: "save", name: this.name, snapshot });
    }

    /** Merges `props` for the worker policy to read while this rests; null
     *  removes one. Sent while a process has it, they land with it. */
    async setProps(props) {
        await this.client._handleOp({ op: "set_props", name: this.name, props });
    }

    async close() {
        await this.client._handleOp({ op: "close", name: this.name });
    }
}

/** One sequence's model state. */
export class WorkingSet extends Handle {}

/**
 * A grammar match in progress. It stands where it stood across processes with
 * the working set it constrains: move and fork them together.
 */
export class Matcher extends Handle {
    marker(slot) {
        return { $handle: slot, kind: "matcher" };
    }
}

/**
 * Host memory a process made or a client uploaded: it moves on to another
 * process without crossing the client, and comes down only when asked.
 */
export class Media extends Handle {
    /** The whole of this handle, encoded as `format`. It stays. */
    async read(format) {
        // Picked here so the queue is open before the first chunk can arrive.
        const readerId = globalThis.crypto.randomUUID();
        this.client._openProcess(readerId);
        const reader = new Process(this.client, readerId);
        const { ok, result } = await this.client._sendMsgAndWait({
            type: "read_handle", name: this.name, format, reader: readerId,
        });
        if (!ok) {
            this.client.processEventQueues.delete(readerId);
            throw new HandleError(result);
        }
        let data = new Uint8Array();
        for (;;) {
            const { event, value } = await reader.recv();
            if (event === "file") data = value;
            if (event === "return") return data;
            if (event === "error") throw new HandleError(value);
        }
    }
}

/** Pictures, or one: `count` frames of RGB8. */
export class Frames extends Media {
    marker(slot) {
        return { $handle: slot, kind: "frames" };
    }
}

/** Sound: interleaved samples at a rate. */
export class Pcm extends Media {
    marker(slot) {
        return { $handle: slot, kind: "pcm" };
    }
}

export class PieClient {
    /**
     * @param {string} serverUri e.g. `ws://127.0.0.1:8080`; a URI with no path
     *   gets the gateway's `/_pie/ws` upgrade path appended, as the Python
     *   client does.
     * @param {{WebSocket?: typeof WebSocket, identity?: string}} [options]
     *   `identity` is the value of the `x-pie-identity` trust-edge header
     *   the gateway requires (`gateway/src/ingress/identity.rs`); a
     *   deployment terminates identity at an edge proxy, a direct client
     *   must supply it. The browser's WebSocket cannot set headers, so a
     *   direct client passes a header-capable implementation (Node's `ws`)
     *   as `WebSocket` along with `identity`.
     */
    constructor(serverUri, { WebSocket: Socket = globalThis.WebSocket, identity = null } = {}) {
        this.serverUri = withUpgradePath(serverUri);
        this.Socket = Socket;
        this.identity = identity;
        this.ws = null;
        this.corrIdCounter = 0;
        this.pendingRequests = new Map();
        this.pendingServes = new Map();
        this.processEventQueues = new Map();
        this.pendingDownloads = new Map();
        // Frames for a process before this client listens to it (a launch's
        // process can send before the launch's answer lands), by its id.
        this.early = new Map();
        this.connectionPromise = null;
    }

    /**
     * Establishes a WebSocket connection.
     * @returns {Promise<void>}
     */
    connect() {
        if (this.ws && this.ws.readyState === this.Socket.OPEN) {
            return Promise.resolve();
        }
        if (this.connectionPromise) {
            return this.connectionPromise;
        }

        this.connectionPromise = new Promise((resolve, reject) => {
            try {
                // The WHATWG constructor takes protocols, not options; only a
                // header-capable implementation (Node's `ws`) gets the identity.
                this.ws = this.identity != null && this.Socket !== globalThis.WebSocket
                    ? new this.Socket(this.serverUri, { headers: { 'x-pie-identity': this.identity } })
                    : new this.Socket(this.serverUri);
                // Read where they arrive: a Blob is read later, and a browser
                // may finish a later message's before an earlier one's.
                this.ws.binaryType = 'arraybuffer';

                this.ws.onopen = () => {
                    this._listen();
                    resolve();
                };

                this.ws.onerror = (error) => {
                    reject(new Error("WebSocket connection failed."));
                    this._rejectPendingRequests(new Error("WebSocket connection failed."));
                    this.connectionPromise = null;
                };

                this.ws.onclose = (event) => {
                    this._failConnectionWaiters(new Error(closedBecause(event)));
                    this.ws = null;
                    this.connectionPromise = null;
                };
            } catch (error) {
                reject(error);
                this.connectionPromise = null;
            }
        });

        return this.connectionPromise;
    }

    /** @private */
    async _listen() {
        this.ws.onmessage = async (event) => {
            if (!(event.data instanceof ArrayBuffer)) return;
            let message;
            try {
                message = msgpack.decode(new Uint8Array(event.data));
            } catch (e) {
                console.error("[PieClient] Failed to decode messagepack:", e);
                return;
            }
            try {
                await this._processServerMessage(message);
            } catch (e) {
                this._failMessageOwner(message, e);
            }
        };
    }

    /** @private */
    _failMessageOwner(message, error) {
        if (message === null || typeof message !== 'object') return;
        const why = `the client could not process a \`${message.type}\` message: ${error}`;
        const queue = this.processEventQueues.get(message.process_id);
        if (queue) {
            this.processEventQueues.delete(message.process_id);
            queue.put(['error', why]);
        }
        this.pendingDownloads.delete(message.file_hash);
        const pending = this.pendingRequests.get(message.corr_id);
        if (pending) {
            this.pendingRequests.delete(message.corr_id);
            pending.reject(new Error(why));
        }
    }

    /** @private */
    _failConnectionWaiters(error) {
        this._rejectPendingRequests(error);
        const queues = [...this.processEventQueues.values()];
        this.processEventQueues.clear();
        for (const queue of queues) {
            queue.put(['error', error.message]);
        }
    }

    /**
     * Routes incoming server messages (3 types: response, process_event, file).
     * @private
     */
    async _processServerMessage(message) {
        const msgType = message.type;

        if (msgType === 'response') {
            const { corr_id, ok, result } = message;
            if (this.pendingRequests.has(corr_id)) {
                const promiseControls = this.pendingRequests.get(corr_id);
                promiseControls.resolve({ ok, result });
                this.pendingRequests.delete(corr_id);
            }
        } else if (msgType === 'process_event') {
            const { process_id, event, value } = message;
            const eventTuple = [event, value || ''];

            if (this.processEventQueues.has(process_id)) {
                this.processEventQueues.get(process_id).put(eventTuple);
                // Clean up on terminal events
                if (event === 'return' || event === 'error') {
                    this.processEventQueues.delete(process_id);
                }
            } else {
                this._keepEarly(process_id, message);
            }
        } else if (msgType === 'file') {
            await this._handleFileChunk(message);
        } else if (msgType.startsWith('serve_')) {
            this._handleServed(message);
        }
    }

    /** @private */
    _handleServed(message) {
        const served = this.pendingServes.get(message.corr_id);
        if (!served) return;
        if (message.type === 'serve_head') {
            served.status = message.status;
            served.headers = message.headers;
        } else if (message.type === 'serve_chunk') {
            served.chunks.push(message.data);
        } else if (message.type === 'serve_end' || message.type === 'serve_abort') {
            this.pendingServes.delete(message.corr_id);
            this.pendingRequests.delete(message.corr_id);
            if (message.type === 'serve_abort') {
                served.reject(new Error(`serve aborted: ${message.reason}`));
            } else {
                const { status, headers } = served;
                served.resolve({ status, headers, body: concatBytes(served.chunks) });
            }
        }
    }

    /** @private */
    async _handleFileChunk(message) {
        const { process_id, file_hash, chunk_index, total_chunks, chunk_data, name } = message;

        if (!this.processEventQueues.has(process_id)) {
            this._keepEarly(process_id, message);
            return;
        }

        if (!this.pendingDownloads.has(file_hash)) {
            if (chunk_index !== 0) return;
            this.pendingDownloads.set(file_hash, {
                buffer: [],
                totalChunks: total_chunks,
                processId: process_id,
                // The name rides on every chunk; the first is the one that is
                // guaranteed to have been seen, so it is the one remembered.
                // Undefined when the inferlet named nothing -- and undefined
                // is also what a server built before the field existed sends,
                // which is why this reads as "no name" and not as an error.
                name: name ?? null,
            });
        }

        const download = this.pendingDownloads.get(file_hash);
        download.buffer.push(chunk_data);

        if (chunk_index === total_chunks - 1) {
            this.pendingDownloads.delete(file_hash);
            const completeData = concatBytes(download.buffer);
            const computedHash = hashBytes(completeData);
            if (computedHash === file_hash && this.processEventQueues.has(download.processId)) {
                const file = ReceivedFile.wrap(completeData, download.name);
                this.processEventQueues.get(download.processId).put(['file', file]);
            }
        }
    }

    /**
     * Gracefully closes the WebSocket connection.
     */
    async close() {
        return new Promise((resolve) => {
            if (!this.ws || this.ws.readyState !== this.Socket.OPEN) {
                this._failConnectionWaiters(new Error("WebSocket connection closed."));
                resolve();
                return;
            }

            const ws = this.ws;
            const previousOnClose = ws.onclose;
            ws.onclose = (event) => {
                if (previousOnClose) previousOnClose.call(ws, event);
                resolve();
            };
            ws.close();
        });
    }

    /** @private */
    _rejectPendingRequests(error) {
        for (const { reject } of this.pendingRequests.values()) {
            reject(error);
        }
        this.pendingRequests.clear();
    }

    /** @private */
    _getNextCorrId() {
        return ++this.corrIdCounter;
    }

    /**
     * Send a command and wait for a Response.
     * @private
     * @returns {Promise<{ok: boolean, result: string}>}
     */
    _sendMsgAndWait(msg) {
        return new Promise((resolve, reject) => {
            if (!this.ws || this.ws.readyState !== this.Socket.OPEN) {
                return reject(new Error("WebSocket is not connected."));
            }
            const corr_id = this._getNextCorrId();
            msg.corr_id = corr_id;
            this.pendingRequests.set(corr_id, { resolve, reject });

            try {
                const encoded = msgpack.encode(msg);
                this.ws.send(encoded);
            } catch (error) {
                this.pendingRequests.delete(corr_id);
                reject(error);
            }
        });
    }

    /** @private */
    async _sendMsg(msg) {
        if (!this.ws || this.ws.readyState !== this.Socket.OPEN) {
            throw new Error("WebSocket is not connected.");
        }
        const encoded = msgpack.encode(msg);
        this.ws.send(encoded);
    }

    // =========================================================================
    // Queries
    // =========================================================================

    /**
     * Sends a generic query to the server.
     * @param {string} subject The query subject.
     * @param {string} record The query record.
     * @returns {Promise<{ok: boolean, result: string}>}
     */
    async query(subject, record) {
        const msg = { type: "query", subject, record };
        return await this._sendMsgAndWait(msg);
    }

    /**
     * Whether `inferlet` (`name`, or `name@<hash prefix>`) names a program
     * this session can launch.
     * @param {string} inferlet
     * @returns {Promise<boolean>}
     */
    async checkProgram(inferlet) {
        const msg = { type: "check_program", inferlet };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (ok) return result === "true";
        throw new Error(`CheckProgram failed: ${result}`);
    }

    // =========================================================================
    // Program Upload
    // =========================================================================

    /**
     * Installs the program at `path` under its name, for this session's
     * tenant. Resolves to the `name@<hash>` that launches this build for
     * good; the same bytes again only make it the name's latest.
     * @param {string} path
     * @returns {Promise<string>}
     */
    async installProgram(path) {
        const fs = await import('fs');
        const { resolve } = await import('path');
        const programBytes = fs.readFileSync(path);
        return await this.installProgramBytes(programBytes, programFile(resolve(path)));
    }

    /**
     * `installProgram` for bytes, which came as `file`.
     * @param {Uint8Array} programBytes
     * @param {string} file
     * @returns {Promise<string>}
     */
    async installProgramBytes(programBytes, file) {
        // msgpack-lite encodes a Node Buffer as `bin`, which is what the
        // server's `chunk_data` is; a bare Uint8Array would go out as an
        // array of numbers and the upload would never be answered.
        if (typeof Buffer !== 'undefined' && !Buffer.isBuffer(programBytes)) {
            programBytes = Buffer.from(programBytes.buffer, programBytes.byteOffset, programBytes.byteLength);
        }
        const programHash = hashBytes(programBytes);

        const totalChunks = Math.max(1, Math.ceil(programBytes.length / CHUNK_SIZE));
        const corr_id = this._getNextCorrId();

        const installPromise = new Promise((resolve, reject) => {
            this.pendingRequests.set(corr_id, { resolve, reject });
        });

        for (let i = 0; i < totalChunks; i++) {
            const start = i * CHUNK_SIZE;
            const end = Math.min(start + CHUNK_SIZE, programBytes.length);
            const msg = {
                type: "add_program",
                corr_id,
                program_hash: programHash,
                file,
                chunk_index: i,
                total_chunks: totalChunks,
                chunk_data: programBytes.slice(start, end),
            };
            await this._sendMsg(msg);
        }

        const { ok, result } = await installPromise;
        if (!ok) {
            throw new Error(`Program install failed: ${result}`);
        }
        return result;
    }

    // =========================================================================
    // File Transfer (fire-and-forget)
    // =========================================================================

    /** @private */
    async _transferFile(processId, fileBytes) {
        const fileHash = hashBytes(fileBytes);
        const totalChunks = Math.max(1, Math.ceil(fileBytes.length / CHUNK_SIZE));

        for (let i = 0; i < totalChunks; i++) {
            const start = i * CHUNK_SIZE;
            const end = Math.min(start + CHUNK_SIZE, fileBytes.length);
            const msg = {
                type: "transfer_file",
                process_id: processId,
                file_hash: fileHash,
                chunk_index: i,
                total_chunks: totalChunks,
                chunk_data: fileBytes.slice(start, end),
            };
            await this._sendMsg(msg);
        }
    }

    // =========================================================================
    // Handles
    // =========================================================================

    /** @private */
    _keepEarly(processId, message) {
        if (!this.early.has(processId)) this.early.set(processId, []);
        this.early.get(processId).push(message);
    }

    /** The queue a process's events arrive on. */
    _openProcess(processId) {
        const queue = new AsyncQueue();
        this.processEventQueues.set(processId, queue);
        return queue;
    }

    /** What the process sent before this client listened, as it came. @private */
    _replayEarly(processId) {
        const early = this.early.get(processId) ?? [];
        this.early.delete(processId);
        // In order: routing an event or a file chunk queues it before its
        // first await.
        for (const message of early) this._processServerMessage(message);
    }

    _nextHandle() {
        this.lastHandle = (this.lastHandle ?? 0) + 1;
        return this.lastHandle;
    }

    async _handleOp(op) {
        const { ok, result } = await this._sendMsgAndWait({ type: "handles", ops: [op] });
        if (!ok) throw new HandleError(result);
        const [answer] = JSON.parse(result);
        if (answer.error) throw new HandleError(answer.error, answer.code);
        return answer;
    }

    /** A new working set as `snapshot` stands. */
    async loadSnapshot(snapshot) {
        const name = this._nextHandle();
        await this._handleOp({ op: "load", name, snapshot });
        return new WorkingSet(this, name);
    }

    /** Handles loaded from it stay. */
    async deleteSnapshot(snapshot) {
        await this._handleOp({ op: "delete_snapshot", snapshot });
    }

    /** Each snapshot under `prefix`: its name, tokens, bytes and `last_used` (Unix milliseconds). */
    async listSnapshots(prefix = "") {
        return (await this._handleOp({ op: "list_snapshots", prefix })).snapshots;
    }

    /** A new, empty working set. */
    async workingSet() {
        const name = this._nextHandle();
        await this._handleOp({ op: "new", name, kind: "working_set" });
        return new WorkingSet(this, name);
    }

    /**
     * An upload, if `data` is given: encoded pictures, which decode where a
     * process binds them. Else a name for a process to give pictures to.
     * @param {Uint8Array} [data]
     */
    async frames(data) {
        const name = this._nextHandle();
        if (data === undefined) return new Frames(this, name, false);
        // A Buffer goes out as msgpack bin; a bare Uint8Array as an extension.
        const bytes = typeof Buffer !== 'undefined' && !Buffer.isBuffer(data)
            ? Buffer.from(data.buffer, data.byteOffset, data.byteLength)
            : data;
        await this._handleOp({ op: "new", name, kind: { frames: bytes } });
        return new Frames(this, name);
    }

    /** A name for a process to give sound to. */
    pcm() {
        return new Pcm(this, this._nextHandle(), false);
    }

    /**
     * A matcher at the start of one grammar, or of any JSON given none. The
     * grammar compiles where a process binds it, and an error fails that launch.
     * It ends at the stop tokens the model's template states; a model served
     * by a program states none, so its guest must check that the matcher is
     * terminated before asking for a mask, which traps once nothing more may
     * come.
     * @param {{jsonSchema?: string, regex?: string, ebnf?: string}} [grammar]
     */
    async matcher({ jsonSchema, regex, ebnf } = {}) {
        let source = "json";
        if (jsonSchema !== undefined) source = { json_schema: jsonSchema };
        else if (regex !== undefined) source = { regex };
        else if (ebnf !== undefined) source = { ebnf };
        const name = this._nextHandle();
        await this._handleOp({ op: "new", name, kind: { matcher: source } });
        return new Matcher(this, name);
    }

    // =========================================================================
    // Process Lifecycle
    // =========================================================================

    /**
     * Sends an HTTP request to the driver its path's route mounts
     * (`[routes]`), as the gateway relays one, and resolves to the whole
     * response: `{ status, headers, body }`, `headers` as `[name, value]`
     * pairs and `body` its bytes. `body` goes inline: bytes, a string, or
     * an object sent as JSON.
     * @param {string} path e.g. `/v1/chat/completions?stream=false`
     * @param {{method?: string, headers?: Object<string, string>, body?: Uint8Array|string|Object}} [request]
     * @returns {Promise<{status: number, headers: Array<[string, string]>, body: Uint8Array}>}
     */
    serve(path, { method = "POST", headers = {}, body = "" } = {}) {
        const bytes = body instanceof Uint8Array
            ? body
            : new TextEncoder().encode(typeof body === "string" ? body : JSON.stringify(body));
        const at = path.indexOf("?");
        return new Promise((resolve, reject) => {
            if (!this.ws || this.ws.readyState !== this.Socket.OPEN) {
                return reject(new Error("WebSocket is not connected."));
            }
            const corr_id = this._getNextCorrId();
            this.pendingServes.set(corr_id, { status: 0, headers: [], chunks: [], resolve, reject });
            // A request no route takes is refused with a response.
            const settle = (error) => {
                this.pendingServes.delete(corr_id);
                reject(error);
            };
            this.pendingRequests.set(corr_id, {
                resolve: ({ result }) => settle(new Error(`serve refused: ${result}`)),
                reject: settle,
            });
            try {
                this.ws.send(msgpack.encode({
                    type: "serve",
                    corr_id,
                    method,
                    path: at < 0 ? path : path.slice(0, at),
                    query: at < 0 ? "" : path.slice(at + 1),
                    headers: Object.entries(headers),
                    // An ArrayBuffer, which `BIN` writes as `bin` with or
                    // without a Buffer (a tab has none).
                    body: { inline: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) },
                    props: {},
                    session: null,
                }, { codec: BIN }));
            } catch (error) {
                this.pendingRequests.delete(corr_id);
                settle(error);
            }
        });
    }

    /**
     * Launches a process. Returns a Process object for interaction.
     * @param {string} inferlet A name (`text-completion`), or `name@<hash>` for one build.
     * @param {Object} [input={}] Input parameters object, serialized to JSON.
     * @param {boolean} [captureOutputs=true] Stream outputs to client. False
     *   detaches the process: no event reaches this client and closing it
     *   does not end the process; `attachProcess` with the returned
     *   process's id receives what it sends from then on.
     * @param {Object<string, Uint8Array>} [files={}] Files the inferlet reads with `session.file(name)`.
     * @param {{handles?: Object<string, Handle>, returns?: Object<string, Handle>}} [moved]
     *   Handles moved into the process, and what it gives back, by the guest's names.
     * @returns {Promise<Process>}
     */
    async launchProcess(
        inferlet, input = {}, captureOutputs = true, files = {}, { handles = {}, returns = {} } = {},
    ) {
        const names = (moved) => Object.fromEntries(
            Object.entries(moved).map(([name, handle]) => [name, handle.name]),
        );
        const msg = {
            type: "launch_process",
            inferlet,
            input: JSON.stringify(input),
            capture_outputs: captureOutputs,
            files,
            handles: names(handles),
            returns: names(returns),
        };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (!ok) {
            if (refusalCode(result)) throw new HandleError(result);
            throw new Error(`Failed to launch process: ${result}`);
        }

        const processId = result;
        this._openProcess(processId);
        const process = new Process(this, processId, Object.values(returns));
        this._replayEarly(processId);
        return process;
    }

    /**
     * Launches an inferlet with `input` as its input object. A function
     * readied by `inferlet()` is installed first if the server does not
     * hold its exact source yet; a string is an installed program's name,
     * or `name@<hash>` for one build. Returns the `Process`; `await process.result()`
     * waits for what it returns.
     * @param {Inferlet|string} program
     * @param {object} input
     * @returns {Promise<Process>}
     */
    async run(program, input = {}) {
        if (program instanceof Inferlet) {
            program = (await this.checkProgram(program.program))
                ? program.program
                : await this.installProgramBytes(
                    new TextEncoder().encode(program.source), program.file,
                );
        }
        const plainObject = input !== null && typeof input === 'object' && !Array.isArray(input);
        const moved = plainObject ? Object.fromEntries(
            Object.entries(input).filter(([, arg]) => arg instanceof Handle),
        ) : {};
        if (Object.keys(moved).length === 0) return await this.launchProcess(program, input);
        const present = Object.fromEntries(
            Object.entries(moved).filter(([, arg]) => arg.exists),
        );
        const plain = Object.fromEntries(
            Object.entries(input).filter(([name]) => !(name in moved)),
        );
        const marked = Object.fromEntries(
            Object.entries(present).map(([name, arg]) => [name, arg.marker(name)]),
        );
        return await this.launchProcess(
            program, { ...plain, ...marked }, true, {}, { handles: present, returns: moved },
        );
    }

    /**
     * Attaches to an existing process.
     * @param {string} processId The UUID of the process.
     * @returns {Promise<Process>}
     */
    async attachProcess(processId) {
        const msg = {
            type: "attach_process",
            process_id: processId,
        };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (!ok) {
            throw new Error(`Failed to attach to process: ${result}`);
        }

        this._openProcess(processId);
        const process = new Process(this, processId);
        this._replayEarly(processId);
        return process;
    }

    /**
     * Sends a signal/message to a running process (fire-and-forget).
     * @param {string} processId The process UUID.
     * @param {string} message The message to send.
     */
    async signalProcess(processId, message) {
        const msg = { type: "signal_process", process_id: processId, message };
        await this._sendMsg(msg);
    }

    /**
     * Terminates a running process.
     * @param {string} processId The process UUID.
     */
    async terminateProcess(processId) {
        const msg = { type: "terminate_process", process_id: processId };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (!ok) {
            throw new Error(`Failed to terminate process: ${result}`);
        }
    }

    /**
     * Lists running processes.
     * @returns {Promise<string[]>} List of process UUID strings.
     */
    async listProcesses() {
        const msg = { type: "list_processes" };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (!ok) {
            throw new Error(`List processes failed: ${result}`);
        }
        try {
            return JSON.parse(result);
        } catch {
            return result ? [result] : [];
        }
    }

    /**
     * Pings the server.
     */
    async ping() {
        const msg = { type: "ping" };
        const { ok, result } = await this._sendMsgAndWait(msg);
        if (!ok) {
            throw new Error(`Ping failed: ${result}`);
        }
    }
}
