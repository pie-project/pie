/** @module Interface pie:inferlet/model@0.3.0 **/
/**
 * The engine serves exactly one model; these are global functions over
 * that single bound model (no `model` resource handle). Identity + memory-
 * shaping capabilities only — the tokenizer surface (encode/decode/vocabs/
 * special-tokens/split-regex) lives in the sibling `tokenizer` interface.
 * Returns the name of the bound model
 */
export function name(): string;
/**
 * Returns the model architecture identifier (e.g. "gemma4", "qwen3_6")
 */
export function architecture(): string;
/**
 * How many tokens the model's own draft head proposes in one pass, each
 * fed the one before it: the leading entries of the `mtp.drafts` output
 * that are a chain, whatever width that output has. A guest drafting from
 * the head drafts at most this many a round. 0 for a model whose text
 * states no draft head. Static.
 */
export function draftDepth(): number;
/**
 * Every switch the bound model declares; empty for a one-path model.
 */
export function switches(): Array<SwitchDecl>;
/**
 * The lane of these `(name, value)` switches; unset ones take defaults.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function lane(switches: Array<[string, string]>): LaneDecl;
/**
 * Each input a prompt makes, in the order the model states them; empty
 * where it states none, its prompt the `text` reading's `hidden` rows.
 */
export function conditions(): Array<Condition>;
/**
 * Every fact the bound model states, in name order; empty for one that
 * states none.
 */
export function facts(): Array<Fact>;
/**
 * The most rows one pass may bind, across all its lanes. Static.
 */
export function maxPassRows(): number;
/**
 * Logits/output dimension (= hf_config.vocab_size). May EXCEED the
 * tokenizer's vocabs() token count due to padding. Use THIS for
 * sampler-program lowering and any logits-shaped op; use vocabs() only for
 * token-space work. Sourced from the model (not hardcoded) so the
 * inferlet's lowering vocab == the engine's logits / recognizer-table vocab.
 */
export function outputVocabSize(): number;
/**
 * Tokens per KV page for the bound model/engine.
 */
export function kvPageSize(): number;
/**
 * Tokens one sequence may hold before a fire growing it is refused:
 * the engine's context in whole KV pages, the least across engines; 0
 * when no engine sets one.
 */
export function maxSequenceTokens(): number;
/**
 * Waves per frame (k) for this deployment — a static constant fixed at
 * engine start, exactly like kv-page-size. `forward.submit` takes exactly
 * this many ordered slots; slot i executes in wave i. Guests must be
 * output-correct for any k: it decides submission granularity and
 * resource sizing, never token-level behavior. Never renegotiated per
 * frame and never adapted from runtime timing.
 */
export function frameSize(): number;
/**
 * Host-reader channel capacity, in cells, that lets one lane sustain the
 * engine's run-ahead without the ring becoming the bottleneck. Size every
 * host-reader channel to at least this; the staging margin is already
 * included, so guests need no arithmetic.
 * 
 * Under-sizing does not fail loudly. At k = 1 there is no frame to
 * validate, so an undersized ring simply serialises the lane with no
 * diagnostic — and because the scheduler waits for ALL lanes, a serialised
 * lane holds up every co-resident tenant, not just itself.
 * 
 * UNLIKE frame-size this is not promised to be static: it derives from the
 * host resubmit turnaround, which the runtime may later adapt. Read it,
 * don't cache it across a run.
 */
export function channelCapacity(): number;
/**
 * Fires one lane may have submitted and not yet taken -- the run-ahead
 * window, in fires. A host-reader ring of `channel-capacity` cells holds
 * exactly this many plus the visibility margin, so a guest that keeps
 * this many fires in flight never serialises and never overruns. The
 * runtime derives both numbers from one source (`engine::runahead`);
 * guests read this rather than recovering it from `channel-capacity`.
 * Not static, for the same reason `channel-capacity` is not.
 */
export function runAheadWindow(): number;
/**
 * Frames the engine keeps in flight (`[runtime] frame_dispatch_depth`, the
 * engine's `frames_in_flight`): a beam group's freed pages wait this many
 * fires before they are handed out again, so a guest sizing a beam pool
 * reads it here.
 * Static for the run.
 */
export function framesInFlight(): number;
/**
 * Size in bytes of one folded recurrent state. 0 if the model keeps
 * none (attention only, windowed or not).
 */
export function rsStateSize(): bigint;
export type Dtype = import('./pie-inferlet-types.js').Dtype;
export type Error = import('./pie-inferlet-types.js').Error;
/**
 * A switch the model declares and the values `forward-pass.switch` may
 * set it to, the first its default.
 */
export interface SwitchDecl {
  name: string,
  values: Array<string>,
}
/**
 * Whether an input or output is one per lane, per row, or per voxel of the clip.
 * # Variants
 * 
 * ## `"lane"`
 * 
 * ## `"row"`
 * 
 * ## `"voxel"`
 */
export type InputAxis = "lane" | "row" | "voxel";
/**
 * The rows a lane binding an input carries: exactly `n`, or the fewest
 * multiple of `n` holding the guest's own; the guest zero-pads to them.
 */
export type RowCount = RowCountExact | RowCountMultiple;
export interface RowCountExact {
  tag: 'exact',
  val: number,
}
export interface RowCountMultiple {
  tag: 'multiple',
  val: number,
}
/**
 * One input the model reads from its guest: `width` values of `dtype`
 * per `axis` entry; `rows` is set when the family fixes the row count
 * (Wan 2.2 attends its reference's 512 zero-padded context rows).
 */
export interface InputDecl {
  name: string,
  axis: InputAxis,
  width: number,
  dtype: Dtype,
  rows?: RowCount,
}
/**
 * One output a lane's epilogue may read, by the name the model gives it:
 * `width` values of `dtype` per `axis` entry, stacked `layers` deep when
 * the model writes it per layer (0 when it does not); at most `max-rows`
 * rows a pass. `readout`: its rows are the lane's readout rows, which
 * `forward-pass.readout` chooses. `planes`: how one entry's `width`
 * values factor, outermost first, each run contiguous: `[q-heads,
 * keys]` for `attn.scores`, so a guest folds over the heads the model
 * states. Empty when the entry is one flat run.
 */
export interface OutputDecl {
  name: string,
  axis: InputAxis,
  width: number,
  dtype: Dtype,
  layers: number,
  maxRows: number,
  readout: boolean,
  planes: Uint32Array,
}
/**
 * A lane of given switches: the inputs it binds (exactly these), whether
 * it binds `state` and `embed`, and the outputs it may read.
 */
export interface LaneDecl {
  inputs: Array<InputDecl>,
  state: boolean,
  embeds: boolean,
  outputs: Array<OutputDecl>,
}
/**
 * A prompt as the text reading `reading` writes it: tokenized by the
 * model's tokenizer `tokenizer` (`tokenizer.get`), cut or padded to
 * `tokens` ids, its output `output` read out: only the row of its last
 * token where `end-row` (where a CLIP pools), else every row.
 */
export interface Encoding {
  reading: string,
  tokenizer: string,
  output: string,
  tokens: number,
  endRow: boolean,
}
/**
 * What the denoiser's input `input` is made of from a prompt: `blocks`
 * of rows one after another, each block's encodings side by side and
 * zero-padded to `width` columns where one is given.
 */
export interface Condition {
  input: string,
  blocks: Array<Array<Encoding>>,
  width?: number,
}
/**
 * ── Stated facts ────────────────────────────────────────────────────
 * A value the model states.
 */
export type FactValue = FactValueFlag | FactValueInt | FactValueFloat | FactValueText | FactValueInts | FactValueFloats;
export interface FactValueFlag {
  tag: 'flag',
  val: boolean,
}
export interface FactValueInt {
  tag: 'int',
  val: bigint,
}
export interface FactValueFloat {
  tag: 'float',
  val: number,
}
export interface FactValueText {
  tag: 'text',
  val: string,
}
export interface FactValueInts {
  tag: 'ints',
  val: BigInt64Array,
}
export interface FactValueFloats {
  tag: 'floats',
  val: Float64Array,
}
/**
 * One fact the model states, by the name its guests read it by: what
 * its program states (`model(..., facts = ...)`: a diffusion model's
 * `latent.channels`, `latent.spatial_compression`, ...) and the block
 * drafter the engine seeds (`draft.rows`, `draft.mask_token`,
 * `draft.proposals_from`). The host reads none of them. Static.
 */
export interface Fact {
  name: string,
  value: FactValue,
}
