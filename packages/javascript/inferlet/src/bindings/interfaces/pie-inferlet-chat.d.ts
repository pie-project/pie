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
 * Where the template writes the leading system message. For `turn`,
 * `open` writes it; otherwise open with none, and write the user turn
 * this names with `user-with-system`.
 */
export function placeOfSystem(): SystemPlace;
/**
 * A user turn that carries the conversation's system message, as a
 * template that folds it into one writes them together; without the
 * conversation's `prefix`.
 */
export function userWithSystem(system: string, message: string): Uint32Array;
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
 * Where the template writes a conversation's leading system message.
 * 
 * # Variants
 * 
 * ## `"turn"`
 * 
 * In a turn of its own: `open` writes it.
 * ## `"first-user"`
 * 
 * Inside the conversation's first user turn (Gemma 2 and 3).
 * ## `"last-user"`
 * 
 * Inside the conversation's last message when that is a user turn,
 * and nowhere otherwise (Mistral's V3 templates).
 */
export type SystemPlace = "turn" | "first-user" | "last-user";

export class Decoder {
  constructor()
  feed(tokens: Uint32Array): Event;
  reset(): void;
}
