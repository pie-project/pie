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
export interface Request {
  method: Method,
  path: string,
  query: string,
  headers: Array<[string, string]>,
  body: Blob,
}

/**
* A body sent as it is written (SSE, NDJSON, chunked audio, fMP4): its
* status and headers go out at `open`. Dropped without `finish`, the
* client's stream is aborted, never taken for a whole one.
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
  write(chunk: Uint8Array): void;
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
