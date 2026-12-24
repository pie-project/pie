/** @module Interface pie:inferlet/session@0.3.0 **/
/**
 * Sends a message to the remote user client
 */
export function send(message: string): void;
/**
 * Receives an incoming message from the remote user client
 * Sends a file to the remote user client, under a suggested file name
 * if it has one.
 * 
 * The bytes are already a guest value here -- that is what makes this
 * `send-file` and not `send-frames`. The name says WHAT THE FILE IS:
 * `pie run -o DIR` writes an unnamed file as `file-0000.bin`, which is
 * the right answer for a blob nobody described and the wrong one for a
 * guest that knows it just produced `image.latent.f32`.
 * 
 * `name` is a suggestion and not a path, exactly as in `send-frames`:
 * the host keeps the last component and the client sanitises again.
 */
export function sendFile(data: Blob, name: string | undefined): void;
/**
 * Receives an incoming file from the remote user client
 * The file the client attached to this run under `name`
 * (`pie run --file name=path`), or none.
 */
export function file(name: string): Blob | undefined;
/**
 * The handle of `kind` the launch moved in under `name`, once; none if
 * it moved no such handle, and one of another kind stays where it is.
 * A working set is new if nothing has written it yet; a matcher stands
 * where the client left it, or at the start of the grammar it wrote;
 * frames and pcm are a process's output, or a client's upload, decoded.
 */
export function take(name: string, kind: HandleKind): Handle | undefined;
/**
 * Hands `h` to the client as what the launch named `name` in its
 * returns. It lands in the client's session when this process ends,
 * once its last fire has settled; frames and pcm never cross linear
 * memory. Refused if the launch expects no such return, or has one
 * already; `h` is dropped either way it fails.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function give(name: string, h: Handle): void;
/**
 * Encodes `f` and streams the bytes to the client under `name`, WITHOUT
 * the encoded file ever entering WASM linear memory.
 * 
 * This is `send-file` for a handle rather than a buffer, and the
 * difference is the whole point: `send-file(f.encode(format))` produces
 * the same file having first copied every byte of it into the guest's
 * heap. A 121-frame clip is tens of megabytes; a guest that only wants
 * the client to have it should never hold it.
 * 
 * `sound` is the clip's sound track, as `frames.encode` takes it.
 * 
 * `name` is a suggested file name, carried beside the bytes to the
 * client (`pie run -o DIR` writes it there under this name). It is a
 * suggestion, not a path: the client sanitises it.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function sendFrames(f: Frames, format: ImageFormat, sound: Pcm | undefined, name: string): void;
/**
 * `send-frames` for audio. Same statute: the samples are encoded
 * host-side and streamed out, never materialized in linear memory.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function sendPcm(p: Pcm, format: AudioFormat, name: string): void;
/**
 * `receive` for a guest that cannot lower an `async func` (see
 * `channel.take-blocking`): the guest's task blocks until a message
 * arrives.
 */
export function receiveBlocking(): string | undefined;
/**
 * `receive-file` for the same guests.
 */
export function receiveFileBlocking(): Blob | undefined;
/**
 * Merges `props`, a JSON object, into this process's PLEX props; a `null`
 * removes a name. `cluster/` names are the cluster policy's, left as they
 * are; props over the limits are refused.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function setProps(props: string): void;
/**
 * Prompt tokens this process's passes found already cached, and so
 * mapped in rather than computed, so far: what a usage report calls
 * cached.
 */
export function cachedTokens(): number;
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
export type Frames = import('./pie-inferlet-frames.js').Frames;
export type Pcm = import('./pie-inferlet-frames.js').Pcm;
export type ImageFormat = import('./pie-inferlet-frames.js').ImageFormat;
export type AudioFormat = import('./pie-inferlet-frames.js').AudioFormat;
export type WorkingSet = import('./pie-inferlet-working-set.js').WorkingSet;
export type Matcher = import('./pie-inferlet-grammar.js').Matcher;
/**
 * What a launch moves in, and a process gives back, by kind.
 * # Variants
 * 
 * ## `"working-set"`
 * 
 * ## `"matcher"`
 * 
 * ## `"frames"`
 * 
 * ## `"pcm"`
 */
export type HandleKind = "working-set" | "matcher" | "frames" | "pcm";
/**
 * One handle a launch moved in, or one a process gives back.
 */
export type Handle = HandleWorkingSet | HandleMatcher | HandleFrames | HandlePcm;
export interface HandleWorkingSet {
  tag: 'working-set',
  val: WorkingSet,
}
export interface HandleMatcher {
  tag: 'matcher',
  val: Matcher,
}
export interface HandleFrames {
  tag: 'frames',
  val: Frames,
}
export interface HandlePcm {
  tag: 'pcm',
  val: Pcm,
}
