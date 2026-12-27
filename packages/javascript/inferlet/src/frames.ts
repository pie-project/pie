// Pictures and sound the host holds — `pie:inferlet/frames`.
//
// They stay out of linear memory: a guest makes them from a channel or bytes,
// decodes, resizes and crops them, and hands them to the client or to
// `media.Image.fromFrames`, or takes them as a client moved them in. A still
// is frames of one.

import * as _blob from 'pie:inferlet/blob@0.3.0';
import * as _frames from 'pie:inferlet/frames@0.3.0';
import * as _session from 'pie:inferlet/session@0.3.0';

export class FramesError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'FramesError';
  }
}

function wit<T>(what: string, f: () => T): T {
  try {
    return f();
  } catch (e: unknown) {
    const payload = (e as { payload?: unknown })?.payload;
    throw new FramesError(`${what}: ${typeof payload === 'string' ? payload : String(e)}`);
  }
}

/** How `resize` resamples: as Pillow does (`bilinear-no-antialias`: torch's bilinear; `bicubic-no-antialias`: OpenCV's cubic). */
export type Filter = _frames.Filter;

/** The kinds `encodeBounds` is asked of. */
export type ImageFormat = _frames.ImageFormat;
/** The frame sizes an encoder takes, each inclusive. */
export type FrameBounds = _frames.FrameBounds;
/** Any size, sizes `within` bounds, or `nothing`, with the reason. */
export type Encodes = _frames.Encodes;

/**
 * The frames `format` is encoded at on this engine. Ask before the passes
 * that make a clip, not after.
 */
export function encodeBounds(format: ImageFormat): Encodes {
  return wit('encodeBounds', () => _frames.encodeBounds(format));
}

/** `count` frames of `width` x `height` RGB8, held by the host. */
export class Frames {
  /** @internal */
  constructor(readonly handle: _frames.Frames) {}

  /**
   * An encoded picture (PNG, JPEG, GIF or WebP) or y4m clip; an animated GIF
   * is every frame. A blob is decoded where it is, on the host.
   */
  static decode(data: Uint8Array | _blob.Blob): Frames {
    const blob = data instanceof Uint8Array ? _blob.Blob.fromBytes(data, '') : data;
    return new Frames(wit('decode', () => _frames.Frames.decode(blob)));
  }

  /** Every frame resampled to `width` x `height` by `filter`. */
  resize(width: number, height: number, filter: Filter): Frames {
    return new Frames(wit('resize', () => this.handle.resize(width, height, filter)));
  }

  /**
   * The `width` x `height` window of every frame whose top left is
   * `(left, top)`; past the picture, `fill`. A negative offset pads.
   */
  crop(
    left: number,
    top: number,
    width: number,
    height: number,
    fill: [number, number, number] = [0, 0, 0],
  ): Frames {
    return new Frames(wit('crop', () => this.handle.crop(left, top, width, height, fill)));
  }

  /** Frame `index` alone, a still. */
  frame(index: number): Frames {
    return new Frames(wit('frame', () => this.handle.frame(index)));
  }

  static fromRgb8(data: Uint8Array, width: number, height: number, count = 1, fps = 0): Frames {
    return new Frames(wit('frames', () => _frames.Frames.fromRgb8(data, width, height, count, fps)));
  }

  /** The handle the launch moved in under `name`, once. */
  static take(name: string): Frames {
    const handle = _session.take(name, 'frames');
    if (handle?.tag !== 'frames') throw new FramesError(`the launch moved in no frames \`${name}\``);
    return new Frames(handle.val);
  }

  /** Hands these pictures to the client under the launch's `name`. Unusable after. */
  give(name: string): void {
    wit('give', () => _session.give(name, { tag: 'frames', val: this.handle }));
  }

  get width(): number {
    return this.handle.width();
  }
  get height(): number {
    return this.handle.height();
  }
  get count(): number {
    return this.handle.count();
  }
  get fps(): number {
    return this.handle.fps();
  }
}

/** Sound held by the host: interleaved samples at `rate`. */
export class Pcm {
  /** @internal */
  constructor(readonly handle: _frames.Pcm) {}

  static fromF32(samples: Float32Array, rate: number, channels = 1): Pcm {
    return new Pcm(wit('pcm', () => _frames.Pcm.fromF32(samples, rate, channels)));
  }

  /** The handle the launch moved in under `name`, once. */
  static take(name: string): Pcm {
    const handle = _session.take(name, 'pcm');
    if (handle?.tag !== 'pcm') throw new FramesError(`the launch moved in no pcm \`${name}\``);
    return new Pcm(handle.val);
  }

  /** Hands this sound to the client under the launch's `name`. Unusable after. */
  give(name: string): void {
    wit('give', () => _session.give(name, { tag: 'pcm', val: this.handle }));
  }

  get rate(): number {
    return this.handle.rate();
  }
  get channels(): number {
    return this.handle.channels();
  }
}
