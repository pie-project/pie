/** @module Interface pie:inferlet/chat@0.3.0 **/
/**
 * The tokens a conversation or a raw completion prompt starts with —
 * `<bos>` where the model needs one, empty otherwise. The role fillers
 * below include it; a raw prompt is `prefix() ++ encode(text)`.
 */
export function prefix(): Uint32Array;
/**
 * Fill roles for history replay
 */
export function system(message: string): Uint32Array;
export function firstUser(message: string): Uint32Array;
export function user(message: string): Uint32Array;
export function assistant(message: string): Uint32Array;
/**
 * The system turn a conversation opens with, as the template writes it
 * from the request's system message, its tools, and the reasoning effort
 * of a request the model answers with thinking (`none` for one it
 * answers without). Some templates fold the tools, or the effort, into
 * the system turn, so this is the one way to open with them.
 */
export function open(system: string | undefined, tools: Array<string>, effort: ReasoningEffort | undefined): Uint32Array;
/**
 * Cue the model to generate (fills generation header)
 */
export function cue(): Uint32Array;
/**
 * `cue` for a turn the model answers without thinking: an empty thinking
 * block where the model has one, as its template renders
 * `enable_thinking: false`.
 */
export function cueWithoutThinking(): Uint32Array;
/**
 * Seal the current turn (insert stop token)
 */
export function seal(): Uint32Array;
/**
 * Returns the stop token IDs for the model
 */
export function stopTokens(): Uint32Array;
export type Error = import('./pie-inferlet-types.js').Error;
export type Event = EventDelta | EventInterrupt | EventDone;
/**
 * Generated text chunk
 */
export interface EventDelta {
  tag: 'delta',
  val: string,
}
/**
 * Special token encountered (token ID)
 */
export interface EventInterrupt {
  tag: 'interrupt',
  val: number,
}
/**
 * Generation complete (full accumulated text)
 */
export interface EventDone {
  tag: 'done',
  val: string,
}
/**
 * The reasoning effort a thinking request names.
 * # Variants
 * 
 * ## `"xhigh"`
 * 
 * The template's default.
 * ## `"medium"`
 * 
 * ## `"low"`
 */
export type ReasoningEffort = "xhigh" | "medium" | "low";

/**
* Classifies generated tokens.
*/
export class Decoder {
  constructor()
  /**
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  feed(tokens: Uint32Array): Event;
  reset(): void;
}
