// The bound model's tokenizers, over the `pie:inferlet/tokenizer` interface;
// `model` carries identity and memory-shaping capabilities.
//
// `get` gives one by the name the model gives it (`names` lists them). The
// other functions answer for the model's only tokenizer, and trap for a model
// of none or of several.

import * as _tokenizer from 'pie:inferlet/tokenizer@0.3.0';

/** A piece of a prompt, marked by who wrote it: `control` or `data`. */
export type Piece = _tokenizer.Piece;

/** Text the inferlet's template wrote: added tokens in it are matched. */
export function control(text: string): Piece {
  return { mark: 'control', text };
}

/** Text the request gave: no added token in it is matched, but one of
 *  whitespace alone. */
export function data(text: string): Piece {
  return { mark: 'data', text };
}

/** One of the model's tokenizers, from `get`. */
export class Tokenizer {
  /** @internal */
  constructor(readonly inner: _tokenizer.Handle) {}

  /** Encodes text into token IDs, every added token it spells matched. */
  encode(text: string): Uint32Array {
    return this.inner.encode(text);
  }

  /** Encodes the pieces of `run` as one text. An added token is matched where
   *  all of it is control. */
  encodeMarked(run: Piece[]): Uint32Array {
    return this.inner.encodeMarked(run);
  }

  /** Decodes token IDs back into text. */
  decode(tokens: ArrayLike<number>): string {
    return this.inner.decode(Uint32Array.from(tokens));
  }

  /** The id of the token `literal` spells. */
  tokenId(literal: string): number | undefined {
    return this.inner.tokenId(literal);
  }

  /** The byte sequence of each token id. */
  tokenBytes(tokens: ArrayLike<number>): Uint8Array[] {
    return this.inner.tokenBytes(Uint32Array.from(tokens));
  }

  /** Every token id whose bytes start with `prefix`. */
  tokensWithPrefix(prefix: Uint8Array): Uint32Array {
    return this.inner.tokensWithPrefix(prefix);
  }

  /** Returns special tokens: [tokenIds, byteSequences]. */
  specialTokens(): [Uint32Array, Uint8Array[]] {
    return split(this.inner.specialTokens());
  }

  /** How many ids it has. */
  vocabSize(): number {
    return this.inner.vocabSize();
  }

  /** The id of the token the model gives `name` (pad, bos, eos...). */
  role(name: string): number | undefined {
    return this.inner.role(name);
  }
}

/** The names of the model's tokenizers, in order: empty for a model that reads
 *  no text. */
export function names(): string[] {
  return _tokenizer.list();
}

/** The tokenizer the model names `name`, undefined where it names no such. */
export function get(name: string): Tokenizer | undefined {
  const inner = _tokenizer.get(name);
  return inner && new Tokenizer(inner);
}

/** Encodes text into token IDs. */
export function encode(text: string): Uint32Array {
  return _tokenizer.encode(text);
}

/** Decodes token IDs back into text. Takes any array of ids (a plain
 *  `number[]` of sampled tokens, or the `Uint32Array` `encode` returns). */
export function decode(tokens: ArrayLike<number>): string {
  return _tokenizer.decode(Uint32Array.from(tokens));
}

function split(tokens: _tokenizer.Token[]): [Uint32Array, Uint8Array[]] {
  return [Uint32Array.from(tokens, (t) => t.id), tokens.map((t) => t.bytes)];
}

/** Returns the full vocabulary: [tokenIds, byteSequences]. */
export function vocabs(): [Uint32Array, Uint8Array[]] {
  return split(_tokenizer.vocabs());
}

/** The byte sequence of each token id. */
export function tokenBytes(tokens: ArrayLike<number>): Uint8Array[] {
  return _tokenizer.tokenBytes(Uint32Array.from(tokens));
}

/** Every token id whose bytes start with `prefix`. */
export function tokensWithPrefix(prefix: Uint8Array): Uint32Array {
  return _tokenizer.tokensWithPrefix(prefix);
}

/** Returns the split regex used by the tokenizer. */
export function splitRegex(): string {
  return _tokenizer.splitRegex();
}

/** Returns special tokens: [tokenIds, byteSequences]. */
export function specialTokens(): [Uint32Array, Uint8Array[]] {
  return split(_tokenizer.specialTokens());
}

/** The id of the token the model gives `name` (pad, bos, eos...), undefined
 *  where it gives that role none. */
export function role(name: string): number | undefined {
  return _tokenizer.role(name);
}
