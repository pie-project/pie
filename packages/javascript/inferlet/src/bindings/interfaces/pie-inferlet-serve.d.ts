/** @module Interface pie:inferlet/serve@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
/**
 * # Variants
 * 
 * ## `"get"`
 * 
 * ## `"head"`
 * 
 * ## `"post"`
 * 
 * ## `"put"`
 * 
 * ## `"delete"`
 * 
 * ## `"patch"`
 * 
 * ## `"options"`
 */
export type Method = "get" | "head" | "post" | "put" | "delete" | "patch" | "options";
/**
 * The next of a body: over a WebSocket a message as its side sent it,
 * else bytes, cut anywhere.
 */
export type Message = MessageText | MessageBinary;
export interface MessageText {
  tag: 'text',
  val: string,
}
export interface MessageBinary {
  tag: 'binary',
  val: Uint8Array,
}
export interface Request {
  method: Method,
  path: string,
  query: string,
  headers: Array<[string, string]>,
  /**
   * Whether the client asks for a WebSocket: a body stream opened
   * with status 101 accepts, any other response refuses it.
   */
  websocket: boolean,
  body: Body,
}

/**
* A request's body. A client that goes before its end ends the driver:
* a body cut short is never taken for a whole one. (No `stream`: its end
* does not tell the two apart, and all of it would cross into the guest.)
*/
export class Body {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
}

/**
* A body sent as it is written (SSE, NDJSON, chunked audio, fMP4, a
* WebSocket's messages): its status and headers go out at `open`.
* Dropped without `finish`, the client's stream is aborted, never taken
* for a whole one.
*/
export class BodyStream {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static open(status: number, headers: Array<[string, string]>): BodyStream;
  /**
  * Waits, and the whole guest with it, where the client has not read
  * what was written before: `ready` waits as one task.
  */
  write(message: Message): void;
  writeBlob(chunk: Blob): void;
  static finish(this_: BodyStream): Response;
}

/**
* A whole response, or the end of a streamed one.
*/
export class Response {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  static bytes(status: number, headers: Array<[string, string]>, body: Uint8Array): Response;
  static blob(status: number, headers: Array<[string, string]>, body: Blob): Response;
}
