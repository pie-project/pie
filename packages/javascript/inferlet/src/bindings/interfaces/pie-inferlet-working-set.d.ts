/** @module Interface pie:inferlet/working-set@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;
export type Pipeline = import('./pie-inferlet-pipeline.js').Pipeline;
export type Audio = import('./pie-inferlet-media.js').Audio;
/**
 * `rows` rows of `clip` from its first, heard on a lane set to
 * `switches` (a switch at its default may be left out), `how` as the
 * pass stated it.
 */
export interface HeardRun {
  clip: Audio,
  rows: number,
  switches: Array<[string, string]>,
  how: Uint8Array,
}
/**
 * Rows of a sequence: tokens a pass embeds, or a clip's as
 * `forward-pass.heard` stated them.
 */
export type Run = RunTokens | RunHeard;
export interface RunTokens {
  tag: 'tokens',
  val: Uint32Array,
}
export interface RunHeard {
  tag: 'heard',
  val: HeardRun,
}
/**
 * Who a working set shares its frozen slots with. Each is within the
 * process's authenticated tenant, never a tenant the inferlet names:
 * `session` within its session (the one its launch named, else the
 * process alone); `tenant` within the tenant; `group(name)` within the
 * named group, which crosses tenants only where the operator's grant
 * covers this tenant, and is the tenant's own otherwise.
 */
export type ShareScope = ShareScopeSession | ShareScopeTenant | ShareScopeGroup;
export interface ShareScopeSession {
  tag: 'session',
}
export interface ShareScopeTenant {
  tag: 'tenant',
}
export interface ShareScopeGroup {
  tag: 'group',
  val: string,
}

/**
* A working set is one sequence's model state: slot `i` holds what the
* model keeps for the `i`-th token. It names no pages; the runtime owns
* where the state lives.
* 
*   [0, folded)          frozen: immutable; shared only within the
*                        scope `share` names; after release kept, moved
*                        or dropped as the worker policy's retention
*                        says.
*   [folded, reserved)   the buffer: this working set's alone; writing a
*                        slot again replaces it.
* 
* Fold what is final: free for KV, the scan for a recurrent state.
*/
export class WorkingSet {
  constructor()
  /**
  * Let passes write slots below `end`: needed only when a pass's slots
  * are computed on the device.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  reserve(end: number): void;
  /**
  * The frozen length; while a device-counted fold is in flight, the
  * length before it.
  */
  folded(): number;
  /**
  * A child that shares the frozen part and gets a copy of the buffer,
  * ordered on `on`. It shares as its parent does.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  fork(on: Pipeline): WorkingSet;
  /**
  * Publishes this set's frozen slots under `scope` and lets its passes
  * map, wait on, fetch and resume from what that scope holds. Unasked:
  * private. Asked before the set's first pass; refused after it.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  share(scope: ShareScope): void;
  /**
  * Maps in, frozen, what the set's scope holds of the sequence
  * `prefix` begins, and answers how many of its rows the set now
  * holds: the program goes on from there, and neither encodes nor
  * reads what lies before. Never the last row, nor a part of a
  * clip; on a model with a recurrent state, up to a slot one was
  * kept at (`forward-pass.checkpoints`). 0, with nothing mapped,
  * where the scope holds none of it and on a set that shares
  * nothing. Asked before the set's first pass; refused after it.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  hold(on: Pipeline, prefix: Array<Run>): number;
}
