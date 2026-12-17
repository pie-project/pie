/** @module Interface pie:inferlet/media@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
export type Frames = import('./pie-inferlet-frames.js').Frames;
/**
 * A visual span's extent in merged-token units.
 */
export interface MergedGrid {
  t: number,
  h: number,
  w: number,
}

/**
* A host-side handle to a preprocessed audio clip: the model's log-mel
* features, which the engine's audio encoder + projector turn into
* soft-token KV. Like `image`, an encoded clip becomes ordinary context
* KV.
*/
export class Audio {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * Encoded audio (WAV / RIFF) held in `b`, decoded where it is: the
  * host decodes to mono PCM, resamples to the model's rate, and
  * computes its log-mel features. Errors if the model has no audio
  * front-end or the bytes don't decode.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static decode(b: Blob): Audio;
  /**
  * A stable content hash of the PREPROCESSED clip — log-mel features,
  * not source bytes. The cache statute in this interface's header binds
  * audio runs exactly as it binds visual ones. 32 bytes.
  */
  digest(): Uint8Array;
  /**
  * The token rows this clip occupies == audio soft tokens.
  */
  tokenCount(): number;
  /**
  * How far the 1-D sequence cursor advances past this clip.
  */
  positionSpan(): number;
}

/**
* A host-side handle to a cut still image, so the layout queries below
* are answerable synchronously, before the span is ever fed to a forward
* pass.
*/
export class Image {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * A one-frame `frames`, cut as it is into the bound model's patches
  * and blocks. Errors if the model reads no stills, on more than one
  * frame, or on a side that is no whole number of the model's blocks:
  * sizing it so is the caller's.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromFrames(f: Frames): Image;
  /**
  * A stable content hash of the PREPROCESSED span — patches, not source
  * bytes, so two encodings of one image collide correctly and two
  * images do not. 32 bytes. See the cache statute above.
  */
  digest(): Uint8Array;
  /**
  * The token rows this visual span occupies: the run a driver puts in
  * its tokens for it, at the offset it binds it at.
  */
  tokenCount(): number;
  /**
  * How far the 1-D sequence cursor advances past this span. Equals
  * token-count for a model placing its tokens in sequence; equals
  * max(t, h, w) for one placing them by M-RoPE, where the next text
  * token's three components all begin.
  */
  positionSpan(): number;
  /**
  * Extent in merged-token units.
  */
  grid(): MergedGrid;
}
