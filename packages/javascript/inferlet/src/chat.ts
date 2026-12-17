// Chat-template templating + parsing.
//
// Two halves:
//
// 1. **Fillers** (`system`, `user`, `assistant`, `cue`, `seal`,
//    `stopTokens`) produce token sequences for the model's chat template.
//    The `Context` calls them through its `system` / `user` / `cue` /
//    `seal` methods; for inferlets that build prompts manually (no
//    Context buffering), these are the public entry points.
//
// 2. **Decoder** (`Decoder`, `Event`) parses the model's generated tokens
//    back into visible text + structural events.
//
// Both halves wrap the host's `pie:inferlet/chat` interface — chat
// template knowledge lives in the Pie runtime, not in the inferlet library.

import * as _chat from 'pie:inferlet/chat@0.3.0';

// =============================================================================
// Template fillers
// =============================================================================

/** The model's opening tokens (`<bos>` where it has one) — what goes before
 *  raw text in a non-chat prompt. */
export function prefix(): Uint32Array {
  return _chat.prefix();
}

/** Token sequence for a system-role message. */
export function system(message: string): Uint32Array {
  return _chat.system(message);
}

/** Token sequence for a user-role message. */
export function user(message: string): Uint32Array {
  return _chat.user(message);
}

/** Token sequence for the FIRST user turn (templates that fold the system
 *  slot into it). */
export function firstUser(message: string): Uint32Array {
  return _chat.firstUser(message);
}

/** Where the template writes a conversation's leading system message:
 *  `'turn'` (`open` writes it), `'first-user'` or `'last-user'` (inside that
 *  user turn, written by `userWithSystem`). */
export type SystemPlace = _chat.SystemPlace;

/** Where the model's template writes the leading system message. */
export function placeOfSystem(): SystemPlace {
  return _chat.placeOfSystem();
}

/** A user turn that carries the conversation's system message, as a
 *  template that folds it into one writes them together; without the
 *  conversation's `prefix`. */
export function userWithSystem(system: string, message: string): Uint32Array {
  return _chat.userWithSystem(system, message);
}

/**
 * A system message, then the first user turn: `open` with the message and
 * no tools, then `user` (or `firstUser` where the template opened with
 * nothing); where the template folds the system message into the user turn
 * (`placeOfSystem`), `prefix` then `userWithSystem`.
 */
export function systemUser(system: string, message: string): Uint32Array {
  const folds = placeOfSystem() !== 'turn';
  const opened = folds ? prefix() : open(system);
  const turn = folds
    ? userWithSystem(system, message)
    : opened.length
      ? user(message)
      : firstUser(message);
  const tokens = new Uint32Array(opened.length + turn.length);
  tokens.set(opened);
  tokens.set(turn, opened.length);
  return tokens;
}

/** Token sequence for an assistant-role message (history replay). */
export function assistant(message: string): Uint32Array {
  return _chat.assistant(message);
}

/** Token sequence for the generation cue (tells the model "your turn"). */
export function cue(): Uint32Array {
  return _chat.cue();
}

/**
 * `cue` for a turn the model answers without thinking: an empty thinking
 * block where the model has one, as its template renders
 * `enable_thinking: false`.
 */
export function cueWithoutThinking(): Uint32Array {
  return _chat.cueWithoutThinking();
}

/** The reasoning effort a thinking request names; `'xhigh'` is the template's default. */
export type ReasoningEffort = _chat.ReasoningEffort;

/**
 * The system turn a conversation opens with, as the model's template writes
 * it from the system message, the tools (JSON specs) and, for a request the
 * model answers with thinking, its reasoning `effort`. Some templates fold
 * the tools or the effort into the system turn, so this is the one way to
 * open with them.
 */
export function open(system?: string, tools: string[] = [], effort?: ReasoningEffort): Uint32Array {
  return _chat.open(system, tools, effort);
}

/** `cue`, or `cueWithoutThinking` when `think` is false. */
export function cueThinking(think: boolean): Uint32Array {
  return think ? cue() : cueWithoutThinking();
}

/** Token sequence that seals the current turn (inserts a stop token). */
export function seal(): Uint32Array {
  return _chat.seal();
}

/** Stop-token IDs for the model's chat template — pass to
 *  `Generator.stop()` for explicit termination control. */
export function stopTokens(): Uint32Array {
  return _chat.stopTokens();
}

// =============================================================================
// Events
// =============================================================================
//
// Per `feed()`, exactly one event fires. `Event.Idle` is the no-op
// signal — the batch was consumed but didn't cross a semantic boundary
// worth surfacing (e.g. landed on a token whose visible text is empty,
// or inside a region this decoder doesn't report on like a reasoning
// block).

/** Discriminated union of chat-decoder events. Match on `event.type`. */
export type Event =
  | EventIdle
  | EventDelta
  | EventDone
  | EventInterrupt;

/** No semantic boundary crossed in this batch. */
export interface EventIdle {
  readonly type: 'idle';
}

/** Streamed text chunk (post-detokenization, post-template-strip).
 *  Always non-empty. */
export interface EventDelta {
  readonly type: 'delta';
  readonly text: string;
}

/** End-of-turn reached — `text` is the full accumulated text since the
 *  last `reset()`. */
export interface EventDone {
  readonly type: 'done';
  readonly text: string;
}

/** The model emitted a special / control token that the chat template
 *  recognized but didn't lower to visible text. The id is surfaced raw
 *  so the caller can decide what to do.
 *
 *  Common cases this fires for:
 *  - Tool-call boundary markers (e.g. `<|tool_call|>` in some templates)
 *    — useful as an early-stop hint when you don't have `tools.Decoder`
 *    attached.
 *  - Custom control tokens injected by fine-tuned models.
 *  - Format markers (turn boundaries, role separators) the host template
 *    chose to expose rather than swallow.
 *
 *  Most callers ignore this branch. */
export interface EventInterrupt {
  readonly type: 'interrupt';
  readonly token: number;
}

// ─── Constructors ─────────────────────────────────────────────────────────

export const Event = {
  Idle: (): EventIdle => ({ type: 'idle' }),
  Delta: (text: string): EventDelta => ({ type: 'delta', text }),
  Done: (text: string): EventDone => ({ type: 'done', text }),
  Interrupt: (token: number): EventInterrupt => ({ type: 'interrupt', token }),
} as const;

// =============================================================================
// Decoder
// =============================================================================

/** Stateful chat decoder. Feed token batches in order; one event per call.
 *  `reset()` returns the decoder to its initial state. */
export class Decoder {
  readonly #inner: _chat.Decoder;

  constructor() {
    this.#inner = new _chat.Decoder();
  }

  /** Feed a token batch and get back the event that fired (one per call).
   *  Returns `Event.Idle()` when nothing semantically happened — e.g. the
   *  batch landed on a token whose visible text is empty, or inside a
   *  region this decoder doesn't report on. */
  feed(tokens: ArrayLike<number>): Event {
    const ev = this.#inner.feed(Uint32Array.from(tokens));
    switch (ev.tag) {
      case 'delta':
        // Empty delta means tokens consumed produced no visible character —
        // surface as Idle, not Delta(''), so the user doesn't need an
        // `if (text)` guard.
        return ev.val ? Event.Delta(ev.val) : Event.Idle();
      case 'done':
        return Event.Done(ev.val);
      case 'interrupt':
        return Event.Interrupt(ev.val);
    }
  }

  /** Reset to initial state. */
  reset(): void {
    this.#inner.reset();
  }
}
