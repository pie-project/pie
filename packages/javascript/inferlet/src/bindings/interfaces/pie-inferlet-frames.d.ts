/** @module Interface pie:inferlet/frames@0.7.0 **/
/**
 * The frames `format` is encoded at on this engine, as its encoder
 * answers them, so a guest refuses a size or a format before it runs a
 * pass for it. Only `mp4` is bounded: NVENC answers its card's and
 * driver's own H.264 bounds (`nvEncGetEncodeCaps`), the software AV1
 * encoder its own where the card has none, and `nothing` in the browser;
 * VideoToolbox states no bounds, nor does any other format (`any`). A
 * card with an encoder that cannot answer is an error by name.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function encodeBounds(format: ImageFormat): Encodes;
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
export type Channel = import('./pie-inferlet-channel.js').Channel;
/**
 * How a `frames` handle is serialized.
 * 
 * `png`, `jpeg` and `webp` are STILLS: they are valid only when
 * `count() == 1`, and a multi-frame handle refuses them by name rather
 * than silently encoding frame 0. `webp` is the lossless VP8L encoder
 * (pure Rust); it is not the animated form.
 * 
 * `raw-rgb8` is the parity format — exactly the bytes the handle holds,
 * `count * height * width * 3`, no header — so a test can compare against
 * what it put in. `y4m` is the parity format for a clip: an uncompressed
 * sequence any decoder reads, which is what makes an mp4 regression
 * provable rather than merely visible.
 * 
 * `mp4` is the real video format, muxed into ISO base media: H.264 High
 * profile (avc1 + avcC) by the card's encoder where it has one (NVENC
 * on a CUDA server, VideoToolbox on a Metal one under macOS), else AV1
 * (av01 + av1C) in software on any native server. The browser's engine
 * encodes none and refuses by name.
 * # Variants
 * 
 * ## `"png"`
 * 
 * ## `"jpeg"`
 * 
 * ## `"webp"`
 * 
 * ## `"raw-rgb8"`
 * 
 * ## `"y4m"`
 * 
 * ## `"mp4"`
 */
export type ImageFormat = "png" | "jpeg" | "webp" | "raw-rgb8" | "y4m" | "mp4";
/**
 * How `resize` resamples. Every filter but the `-no-antialias` ones is
 * Pillow's to the byte: its weights over every source pixel a target one
 * covers (so a shrunk picture is antialiased), held to 22 bits, a pass
 * across and then one down, each rounded to bytes.
 * `bilinear-no-antialias` reads the four source pixels about a target
 * one's center however many it covers (torch's bilinear `interpolate`),
 * and `bicubic-no-antialias` the sixteen (OpenCV's `INTER_CUBIC`).
 * # Variants
 * 
 * ## `"box"`
 * 
 * ## `"bilinear"`
 * 
 * ## `"hamming"`
 * 
 * ## `"bicubic"`
 * 
 * ## `"lanczos"`
 * 
 * ## `"bilinear-no-antialias"`
 * 
 * ## `"bicubic-no-antialias"`
 */
export type Filter = "box" | "bilinear" | "hamming" | "bicubic" | "lanczos" | "bilinear-no-antialias" | "bicubic-no-antialias";
/**
 * How `mirror` reads a picture past its edge: `reflect` about the edge
 * pixel (`d c b | a b c d | c b a`), `symmetric` about the edge
 * (`c b a | a b c d | d c b`), as numpy's `pad` modes of those names.
 * # Variants
 * 
 * ## `"reflect"`
 * 
 * ## `"symmetric"`
 */
export type MirrorEdge = "reflect" | "symmetric";
/**
 * The frame sizes an encoder takes: its smallest and largest width and
 * height, each inclusive.
 */
export interface FrameBounds {
  minWidth: number,
  minHeight: number,
  maxWidth: number,
  maxHeight: number,
}
/**
 * The frames a format is encoded at on this engine: of any size, within
 * its encoder's bounds, or none, the engine having no such encoder (its
 * reason).
 */
export type Encodes = EncodesAny | EncodesWithin | EncodesNothing;
export interface EncodesAny {
  tag: 'any',
}
export interface EncodesWithin {
  tag: 'within',
  val: FrameBounds,
}
export interface EncodesNothing {
  tag: 'nothing',
  val: string,
}
/**
 * How a `pcm` handle is serialized. `wav` is 16-bit PCM RIFF (the form
 * every player takes); `raw-f32` is the parity format — the samples as
 * little-endian f32, interleaved, no header.
 * # Variants
 * 
 * ## `"wav"`
 * 
 * ## `"raw-f32"`
 */
export type AudioFormat = "wav" | "raw-f32";

/**
* A client's clip, its frames found and none decoded: a file of few
* bytes holds gigabytes of them. `frames` decodes those asked for, each
* at the size asked for. Read on every server: a y4m, a GIF, an mp4 or
* QuickTime file of H.264; on a native one with `ffmpeg` installed,
* HEVC, AV1, VP8 and VP9 too, in those, WebM, Matroska and AVI.
*/
export class Clip {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * The clip `b` holds, its format sniffed from its bytes. Errors by
  * name where they are no clip, or one no decoder here reads.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static open(b: Blob): Clip;
  /**
  * Its frames' size, upright as the file says they are shown.
  */
  width(): number;
  height(): number;
  /**
  * How many frames it shows.
  */
  count(): number;
  /**
  * Its mean frame rate; 0 where it states no time.
  */
  fps(): number;
  /**
  * Whether its file holds sound beside the frames.
  */
  hasSound(): boolean;
  /**
  * The frames at the places `at` holds, in its order and as often as
  * it does, each resampled by `filter` to `width` x `height`, their
  * rate 0. Errors past the last frame, on a zero side, and past the
  * host's bounds on their bytes and on the time to decode them.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  frames(at: Uint32Array, width: number, height: number, filter: Filter): Frames;
}

/**
* A host-side handle to decoded pixels: `count` frames of `width` x
* `height` interleaved RGB8, in presentation order.
* 
* A handle may hold an alpha beside its colours, a byte a pixel: a still
* read by `decode-rgba`, or pixels built four wide. Every verb carries
* it; what reads three colours reads them as the file or the model states
* them, the alpha unread. `png` and `webp` keep it; `raw-rgb8` leaves it
* out; any other format shows the picture over white.
* 
* Self-describing: the guest never hardcodes a model's
* latent geometry or frame rate, it asks. A still image is a handle with
* `count() == 1`; `fps()` is then meaningless and reads 0.
*/
export class Frames {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * Build a handle from raw interleaved RGB8. `bytes` must be exactly
  * `count * height * width * 3` long, or `* 4`, an alpha after each
  * pixel's colours; every other length is refused by name with both
  * figures.
  * 
  * This is the constructor that lets a test, or a guest holding pixels
  * it made itself, reach the encoders before a VAE decode pass
  * exists to produce a handle the other way.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromRgb8(bytes: Uint8Array, width: number, height: number, count: number, fps: number): Frames;
  /**
  * Build a handle from a channel's committed cell, WITHOUT the pixels
  * entering linear memory. This is the VAE road: a
  * VAE decode pass's epilogue reads its pixels output and puts
  * the plane on `ch`; this takes that cell host-side, the way
  * `channel.take` would, and turns it into frames.
  * 
  * The cell must be `count * height * width * 3` f32 (or `* 4`, a
  * decoder's that draws an alpha) in the model's own range, [-1, 1] —
  * what the `pixels` seam lands for an RGB decoder —
  * one row per output voxel in `(t, h, w)` order, `w` fastest, which is
  * exactly presentation order. Values are mapped to RGB8 by
  * `(x + 1) / 2` and CLAMPED, so a decoder that overshoots produces a
  * saturated pixel rather than an error. Any other length, or a channel
  * that is not f32, is refused by name with both figures.
  * 
  * The cell is CONSUMED, like `take`: the same channel feeds the next
  * fire. It blocks on an empty cell under the same discipline as
  * `channel.take-blocking` — the guest's task waits for the fire that
  * fills it, and a poisoned channel surfaces that fire's failure.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromChannel(ch: Channel, width: number, height: number, count: number, fps: number): Frames;
  /**
  * **THE WAY IN**: decode an encoded still (PNG / JPEG / WebP), an
  * animated GIF (every frame; `fps` the rate its first delay states,
  * 0 for none) or a y4m clip (4:2:0; an mp4 is refused with the ffmpeg
  * line to convert it) held in `b` into a handle, host-side: the encoded
  * bytes never enter linear memory. The format is SNIFFED from the bytes — a caller
  * holding a file holds its magic too, and a stated format that
  * disagreed with the bytes would be one more thing to get wrong.
  * 
  * This is `encode`'s pair, and it is what lets a guest hand a
  * PICTURE to a VAE encode pass: img2img, inpainting, a
  * reference lane. It is the vision tower's way in too: a driver
  * decodes here, sizes the picture by `resize` and `crop` as its model
  * reads it, and cuts it by `media.image.from-frames`.
  * 
  * Errors, by name and with the byte count, when the bytes decode to
  * nothing. A picture that did not decode is not a black picture.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static decode(b: Blob): Frames;
  /**
  * `decode`, a still's alpha kept where a pixel of it shows through:
  * for a model that reads one. `decode` leaves it out.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static decodeRgba(b: Blob): Frames;
  /**
  * Join `parts`, in order, into one handle host-side; parts must share
  * width, height and fps, and an empty list is refused.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static concat(parts: Array<Frames>): Frames;
  /**
  * **THE VAE ROAD, RUN BACKWARDS**: put these pixels into `ch`'s
  * cell, the inverse of `from-channel` and to the same statute — the
  * bytes do not enter linear memory.
  * 
  * The cell is written as `count * height * width * 3` f32 (or, where
  * the channel is that wide, `* 4`, an opaque frame's alpha 1) in the
  * model's own range, [-1, 1], one row per voxel in `(t, h, w)`
  * order with `w` fastest, which is what a VAE encode pass's
  * pixel input reads. RGB8 maps by `2 * (x / 255) - 1`, exactly
  * undoing `from-channel`'s `(x + 1) / 2`.
  * 
  * The put is `channel.put`'s — the SEED a channel takes before its
  * first fire, not `set`'s rewrite of a cell already in the ring
  * (a channel has no ring until a fire has run). So this is a
  * channel a pass binds as an INPUT, seeded exactly once, and not
  * one an epilogue writes. A channel whose declared shape is not
  * this many f32 is refused by name with both figures.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  toChannel(ch: Channel): void;
  /**
  * Every frame resampled by `filter` to `width` x `height`. A frame
  * already that size is copied as it is. A zero side is refused.
  * 
  * The host sizes nothing: what size a model reads a picture at is
  * its driver's arithmetic, and this is the pixels' half of it.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  resize(width: number, height: number, filter: Filter): Frames;
  /**
  * Every frame cut to the `width` x `height` window whose top left is
  * the pixel (`left`, `top`) of it. A window reaching past the frame
  * (a negative `left` or `top`, or a side past its edge) reads `fill`
  * there, as RGB, so a crop pads as well: a picture set on a larger
  * canvas is the canvas-sized window around it. A zero side is
  * refused.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  crop(left: number, top: number, width: number, height: number, fill: [number, number, number]): Frames;
  /**
  * Every frame set at the pixel (`left`, `top`) of a `width` x
  * `height` canvas, the canvas past it the frame mirrored about its
  * edges by `edge` (again and again, where the canvas reaches past
  * a side's length). A zero side is refused.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  mirror(left: number, top: number, width: number, height: number, edge: MirrorEdge): Frames;
  /**
  * Every frame set over the colour `fill` by its alpha, and opaque; one
  * with no alpha as it is.
  */
  over(fill: [number, number, number]): Frames;
  /**
  * `over`, on a ground of `side`-pixel squares of the two greys by
  * turns, the first at the top left; a blend is rounded to the
  * `nearest` byte, else down.
  */
  overCheckers(greys: [number, number], side: number, nearest: boolean): Frames;
  /**
  * The `index`-th frame, alone: a still out of a clip. Errors past the
  * last frame.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  frame(index: number): Frames;
  /**
  * Frame width in pixels.
  */
  width(): number;
  /**
  * Frame height in pixels.
  */
  height(): number;
  /**
  * Number of frames. 1 for a still.
  */
  count(): number;
  /**
  * Frames per second. 0 for a still, and for a clip whose producer
  * stated no rate.
  */
  fps(): number;
  /**
  * Encode into `format`, as a host-resident blob whose content type is
  * the format's.
  * 
  * `sound` is the clip's sound track, muxed beside the pictures: it
  * starts with the first frame and is cut, or padded with silence, to
  * last what the frames last, to the sample. Only `mp4` carries
  * one (16-bit PCM today); a sound beside any other format is refused
  * by name rather than dropped.
  * 
  * Errors: a still format against a multi-frame handle, a sound beside
  * a format that carries none, `mp4` in the browser,
  * or an encoder failure — each by name.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  encode(format: ImageFormat, sound: Pcm | undefined): Blob;
}

/**
* A host-side handle to decoded audio: interleaved f32 samples in
* [-1, 1] at `rate` Hz. The audio half of the same statute — the samples
* stay host-side and `session.send-pcm` streams the encoded file out
* without them entering linear memory.
*/
export class Pcm {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * Build a handle from interleaved f32 samples. `channels` must divide
  * the sample count.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromF32(samples: Float32Array, rate: number, channels: number): Pcm;
  /**
  * Sample rate in Hz.
  */
  rate(): number;
  /**
  * Channel count (interleaved).
  */
  channels(): number;
  /**
  * Encode into `format`, as a host-resident blob. Total,
  * because both formats are a header plus a transcode of samples the
  * handle already holds: there is nothing here that can fail.
  */
  encode(format: AudioFormat): Blob;
}
