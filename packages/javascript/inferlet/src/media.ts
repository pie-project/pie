// Multimodal input — `pie:inferlet/media`.
//
// The host decodes and resamples (`Frames.decode`, `resize`, `crop`) and
// cuts a still a driver laid out into the bound model's patches
// (`Image.fromFrames`); what size a family reads a still at, and the tokens
// its run is spelled with, are the driver's. The handle crosses again beside
// the tokens at its run's offset (`fwd.media(0, [[offset, img]])`).

import * as _blob from 'pie:inferlet/blob@0.3.0';
import * as _media from 'pie:inferlet/media@0.3.0';
import type * as _frames from 'pie:inferlet/frames@0.3.0';

export class MediaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MediaError';
  }
}

function wit<T>(what: string, f: () => T): T {
  try {
    return f();
  } catch (e: unknown) {
    const payload = (e as { payload?: unknown })?.payload;
    throw new MediaError(`${what}: ${typeof payload === 'string' ? payload : String(e)}`);
  }
}

export interface MergedGrid {
  t: number;
  h: number;
  w: number;
}

export class Image {
  /** @internal */
  constructor(readonly handle: _media.Image) {}

  /** One still, cut as it is: a size the bound model's patches and blocks do not divide is refused. */
  static fromFrames(frames: { readonly handle: _frames.Frames }): Image {
    return new Image(wit('image', () => _media.Image.fromFrames(frames.handle)));
  }

  digest(): Uint8Array {
    return this.handle.digest();
  }
  /** The rows of the span's run. */
  tokenCount(): number {
    return this.handle.tokenCount();
  }
  positionSpan(): number {
    return this.handle.positionSpan();
  }
  grid(): MergedGrid {
    return this.handle.grid();
  }
}

export class Audio {
  /** @internal */
  constructor(readonly handle: _media.Audio) {}

  /** Encoded audio (WAV), decoded on the host; a blob where it is. */
  static decode(data: Uint8Array | _blob.Blob): Audio {
    const blob = data instanceof Uint8Array ? _blob.Blob.fromBytes(data, '') : data;
    return new Audio(wit('audio', () => _media.Audio.decode(blob)));
  }

  digest(): Uint8Array {
    return this.handle.digest();
  }
  /** Its log-mel bands. */
  mels(): number {
    return this.handle.mels();
  }
  /** Its log-mel frames, one a hop. */
  frames(): number {
    return this.handle.frames();
  }
  /** Its length in seconds. */
  seconds(): number {
    return this.handle.seconds();
  }
}
