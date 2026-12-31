/** @module Interface pie:inferlet/media@0.7.0 **/
/**
 * A stable content hash of a run, as `image.digest` is of a still's:
 * every still's digest, where each is laid or placed and its time, the
 * run's rows, its marks and which of them are text (not the text's
 * tokens, which a key over its rows holds besides). 32 bytes. See the
 * cache statute above.
 */
export function stillsDigest(run: StillsRun): Uint8Array;
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
export type Frames = import('./pie-inferlet-frames.js').Frames;
export type Channel = import('./pie-inferlet-channel.js').Channel;
/**
 * A visual span's extent in merged-token units.
 */
export interface MergedGrid {
  t: number,
  h: number,
  w: number,
}
/**
 * A still laid in a run: block `(r, c)` of its grid lands at run row
 * `offset + r * stride + c`.
 */
export interface Strided {
  offset: number,
  stride: number,
}
/**
 * Where a still the model's program alone reads sits in the program's
 * own mosaic of the run: row `row`, column `col`. Its blocks land at no
 * row of the run.
 */
export interface Place {
  row: number,
  col: number,
}
/**
 * Where a still of a run goes: its blocks laid at rows of the run, or
 * placed in the program's mosaic.
 */
export type Lay = LayAt | LayPlaced;
export interface LayAt {
  tag: 'at',
  val: Strided,
}
export interface LayPlaced {
  tag: 'placed',
  val: Place,
}
/**
 * A still of a run, where it goes, and its time among the frames of a
 * clip its tower reads together: its patches' first position
 * (`inputs.patch_positions()`), 0 of a picture. A run with a still past
 * time 0 is read whole, by one fire.
 */
export interface LaidStill {
  still: Image,
  laid: Lay,
  time: number,
}
/**
 * One run of `rows` tokens several stills fill. `row-ends` and `ends`
 * are the run's rows whose embedding the program itself makes, by mark
 * (`inputs.image_marks()`: 1 for `row-ends`, 2 for `ends`); the program
 * gives them their meaning. `text` are its rows between the stills that
 * are the prompt's own tokens, embedded as any are. Every row of the run
 * is one laid still's block, one mark or one of `text`. Refused by name
 * at `forward-pass.media`: no stills, a still of more than one row laid
 * at a stride under its width, a row filled twice, blocks, marks and text
 * that are not `rows` rows, a row past the run, two stills on one place,
 * or any run on a model placing its tokens by M-RoPE.
 */
export interface StillsRun {
  rows: number,
  stills: Array<LaidStill>,
  rowEnds: Uint32Array,
  ends: Uint32Array,
  text: Uint32Array,
}

/**
* A host-side handle to a clip as its model hears it: its log-mel,
* `mels` bands of `frames` frames, the figures (rate, bands, window,
* hop) the model's program states under `meta.audio`. A model reads it
* through its own readings: a driver puts runs of it on a channel a pass
* binds as an input, and the features never enter linear memory.
*/
export class Audio {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * Encoded audio (WAV of integer PCM or float; FLAC, MP3, AAC, bare or in
  * an MP4; Vorbis or Opus, in Ogg or WebM; any channels and rate) held
  * in `b`, told by its bytes and decoded where it is: the host mixes it to mono,
  * resamples it to the model's rate, pads it where the model's
  * `meta.audio` says (`pad_to`) and computes its log-mel, or keeps the
  * samples themselves (`"features": "samples"`: one band, a frame a
  * sample). Errors
  * if the model states no `meta.audio`, the bytes are no sound it reads or
  * a broken one, or the clip is shorter than a frame.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static decode(b: Blob): Audio;
  /**
  * A stable content hash of the log-mel, not the source bytes, so two
  * encodings of one clip collide. 32 bytes.
  */
  digest(): Uint8Array;
  /**
  * Its bands.
  */
  mels(): number;
  /**
  * Its frames, one a hop.
  */
  frames(): number;
  /**
  * Its length, in seconds of the samples decoded.
  */
  seconds(): number;
  /**
  * Its samples, at the model's rate, as decoded (before any padding).
  */
  length(): number;
  /**
  * `len` of its samples from `start`, as decoded. A span past the
  * clip is refused by name.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  samples(start: number, len: number): Float32Array;
  /**
  * The samples `start..start + len` heard as a clip of their own, as
  * `decode` hears one (its log-mel, and any normalization, over them
  * alone). A span past the clip is refused by name.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  piece(start: number, len: number): Audio;
  /**
  * Put `count` runs of `len` frames from frame `start` into `ch`'s
  * cell, each `[mels][len]` row-major (or, `by-frame`, `[len][mels]`:
  * each frame's bands together) and one after the next, as f32:
  * `channel.put`'s seed, for a pass that binds `ch` as an input. A
  * run past the clip, or a channel that is not this many f32, is
  * refused by name.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  toChannel(ch: Channel, start: number, len: number, count: number, byFrame: boolean): void;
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
  * and blocks; or, of a model whose patches hold several frames of a
  * clip, as many or fewer, the last repeated. Errors if the model
  * reads no stills, on more frames than that, or on a side that is no
  * whole number of the model's blocks: sizing it so is the caller's.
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
