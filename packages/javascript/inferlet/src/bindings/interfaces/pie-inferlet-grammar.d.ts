/** @module Interface pie:inferlet/grammar@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;

/**
* Describes the structure that the LLM output must conform to.
* Constructed via static factory methods for each supported format.
*/
export class Grammar {
  /**
   * This type does not have a public constructor.
   */
  private constructor();
  /**
  * Construct from a JSON Schema string.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromJsonSchema(schema: string): Grammar;
  /**
  * Construct a built-in free-form JSON grammar (any valid JSON).
  */
  static json(): Grammar;
  /**
  * Construct from a regular expression pattern.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromRegex(pattern: string): Grammar;
  /**
  * Construct from an EBNF grammar string.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  static fromEbnf(ebnf: string): Grammar;
  /**
  * Debug representation of the grammar. Format is unspecified and
  * may differ across grammar kinds; do not parse.
  */
  toString(): string;
}

/**
* Stateful matcher that walks the grammar automaton as tokens are
* accepted, producing a bitmask of valid next tokens at each step.
* The host compiles and may cache the grammar when its resource is
* constructed; matcher construction reuses that compiled result.
*/
export class Matcher {
  /**
  * Create a new matcher from a grammar. `stop-tokens` are the tokens
  * that end the output: `mask` allows them exactly where the grammar
  * could end, and accepting one there ends the match. The host gives
  * no token that meaning itself; a caller states its model's, as
  * `chat.stop-tokens` answers them or as its own template has them.
  * 
  * With an empty list nothing ends the output in-grammar: the mask
  * never allows an end, and the caller watches `is-terminated` (see
  * `mask` for one that does not). An id past the tokenizer's
  * vocabulary, which is what a mask covers, traps with an error
  * naming it.
  */
  constructor(grammar: Grammar, stopTokens: Uint32Array)
  /**
  * Accept one or more decoded tokens, advancing the matcher state.
  * Returns an error if any token violates the grammar.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  acceptTokens(tokenIds: Uint32Array): void;
  /**
  * The packed allowed-token bitmask at the current position: a
  * `[ceil(vocab/32)]` u32 array where bit `j` (word `j/32`, bit `j%32`)
  * is 1 iff token `j` is allowed, 0 if disallowed. Applied in-program
  * by the sampler's `mask-apply` op (the de-hardwired grammar mask
  * channel); multiple constraints compose by word-wise bitwise-AND
  * host-side. Replaces the removed BRLE `next-token-logit-mask`.
  * 
  * Traps where the matcher has no stop tokens and nothing may come
  * next, as after a complete JSON object: the mask would allow no
  * token, and a sampler under it answers an arbitrary one. A caller
  * with no stop tokens checks `is-terminated` first. With stop tokens
  * a complete grammar allows those, and once one is accepted the
  * mask is all zeros.
  */
  mask(): Uint32Array;
  /**
  * Whether the output could end here: what was accepted is complete.
  * Not whether it must: the grammar may still go on, as a JSON number
  * does after its first digit.
  */
  isTerminated(): boolean;
  /**
  * Reset the matcher to its initial state so it can be reused.
  */
  reset(): void;
  /**
  * Split off an independent matcher positioned exactly where this one
  * is. The two matchers do not share state afterwards. Search
  * algorithms that branch -- beam search, tree drafting, speculative
  * decoding -- need one grammar state per live branch; without this,
  * a branch has to be replayed token by token from a fresh matcher.
  */
  fork(): Matcher;
  /**
  * Undo the last `num-tokens` accepted tokens, returning the matcher
  * to the state it had before them. Values above
  * `rollback-capacity` undo as much history as is retained. This is
  * the reject path of speculative decoding: the drafter proposes k
  * tokens, the verifier accepts j < k, and the matcher must give back
  * the other k - j.
  */
  rollback(numTokens: number): void;
  /**
  * How many accepted tokens `rollback` can still undo. History is
  * bounded, so a caller that drafts deeply should check this rather
  * than assume an unlimited undo log.
  */
  rollbackCapacity(): number;
}
