/** @module Interface pie:inferlet/tokenizer@0.7.0 **/
/**
 * The tokenizer the model names `name`, none where it names no such.
 */
export function get(name: string): Handle | undefined;
/**
 * The names of the model's tokenizers, in order: empty for a model that
 * reads no text.
 */
export function list(): Array<string>;
/**
 * What follows answers for the model's only tokenizer, and fails for a
 * model of none or of several, which are asked for by name (`get`).
 * Converts input text into a list of token IDs
 */
export function encode(text: string): Uint32Array;
/**
 * Converts token IDs back into a decoded string, the special tokens
 * written out but the roles `pad` and `unk`, which say nothing
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function decode(tokens: Uint32Array): string;
/**
 * Returns the model's vocabulary
 * 
 * IT IS THE EXPENSIVE DOOR, AND MOST CALLERS WANT ONE OF THE TWO BELOW.
 * A vocabulary is a quarter of a million records; lowering that list
 * across this boundary and looping over it guest-side cost token healing
 * ~115 ms on every launch (palo build log 23), to answer a byte-prefix
 * question the host can answer by scanning a table it already holds.
 */
export function vocabs(): Array<Token>;
/**
 * The raw bytes each of `tokens` stands for, in order. An id the
 * vocabulary does not hold answers an empty list, which is what indexing
 * a table built from `vocabs` gave for the same id.
 */
export function tokenBytes(tokens: Uint32Array): Array<Uint8Array>;
/**
 * Every token id whose bytes begin with `prefix`, ascending.
 * 
 * The host-side spelling of the loop a caller would otherwise write over
 * `vocabs`, and the answer is the same set. An empty prefix matches every
 * token in the vocabulary, because every byte string starts with nothing.
 */
export function tokensWithPrefix(prefix: Uint8Array): Uint32Array;
/**
 * Returns the split regular expression used by the tokenizer
 */
export function splitRegex(): string;
/**
 * Returns the special tokens recognized by the model
 */
export function specialTokens(): Array<Token>;
/**
 * The id of the token the model gives `name` (HF's pad, bos, eos...): an
 * open set of roles the model states and the host gives no meaning to.
 * None when the model gives that role no token; `unk` it need not state,
 * the tokenizer holding it.
 */
export function role(name: string): number | undefined;
export type Error = import('./pie-inferlet-types.js').Error;
/**
 * Who wrote a piece of a prompt.
 * # Variants
 * 
 * ## `"control"`
 * 
 * The inferlet's template: the added tokens it spells are those
 * tokens.
 * ## `"data"`
 * 
 * The request: text, whatever it spells.
 */
export type Mark = "control" | "data";
export interface Piece {
  mark: Mark,
  text: string,
}
/**
 * One entry of a token table: the id the model uses and the raw bytes it
 * stands for. A record rather than two parallel lists, so a caller cannot
 * zip them wrong and no comment is needed to say which is which.
 */
export interface Token {
  id: number,
  bytes: Uint8Array,
}

/**
* One of the model's tokenizers.
*/
export class Handle {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * The ids of `text`, every added token it spells matched.
  */
  encode(text: string): Uint32Array;
  /**
  * The ids of `run`'s pieces as one text. An added token is matched
  * where its whole literal is control, so data opens and closes no
  * turn; one of whitespace alone is matched anywhere. Where data
  * spells none, these are `encode`'s ids of the joined text.
  * 
  * A run is encoded whole because a token may straddle two pieces,
  * and some tokenizers mark the first word of what they are given.
  */
  encodeMarked(run: Array<Piece>): Uint32Array;
  /**
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  decode(tokens: Uint32Array): string;
  /**
  * The id of the token `literal` spells.
  */
  tokenId(literal: string): number | undefined;
  /**
  * As the functions of these names below.
  */
  tokenBytes(tokens: Uint32Array): Array<Uint8Array>;
  tokensWithPrefix(prefix: Uint8Array): Uint32Array;
  specialTokens(): Array<Token>;
  /**
  * How many ids it has.
  */
  vocabSize(): number;
  /**
  * The id of the token the model gives `name` in this tokenizer.
  */
  role(name: string): number | undefined;
}
