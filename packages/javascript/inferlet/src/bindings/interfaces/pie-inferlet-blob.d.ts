/** @module Interface pie:inferlet/blob@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;

/**
* Bytes the host holds: a request's body, an encoded picture, a clip.
* A guest reads them only when it asks, and a slice copies nothing.
*/
export class Blob {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  static fromBytes(data: Uint8Array, contentType: string): Blob;
  len(): bigint;
  contentType(): string;
  /**
  * `len` bytes from `offset`, the same bytes, not a copy.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  slice(offset: bigint, len: bigint, contentType: string): Blob;
  /**
  * At most `max-len` bytes from `offset`; fewer at the end.
  */
  read(offset: bigint, maxLen: number): Uint8Array;
  bytes(): Uint8Array;
  /**
  * Where `needle` first starts at or after `start`, searched where
  * the bytes are: a guest finds a form's boundaries without reading
  * the parts between them.
  */
  find(needle: Uint8Array, start: bigint): bigint | undefined;
}
