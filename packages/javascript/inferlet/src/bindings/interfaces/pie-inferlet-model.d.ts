/** @module Interface pie:inferlet/model@0.7.0 **/
/**
 * The engine serves exactly one model; these are global functions over
 * that single bound model (no `model` resource handle). Identity + memory-
 * shaping capabilities only — the tokenizer surface (encode/decode/vocabs/
 * special-tokens/split-regex) lives in the sibling `tokenizer` interface.
 * Returns the name of the bound model
 */
export function name(): string;
/**
 * What the model publishes of itself to its guests, as one JSON object:
 * its program's `model(..., meta = {...})` (a draft head's depth, a
 * block drafter's shape, a diffusion model's latent space and what a
 * prompt makes of its inputs, ...), `{}` where it states none. The host
 * passes it on unread. Static.
 */
export function meta(): string;
/**
 * The adapters served beside the model, by the names `forward.adapter`
 * takes; empty where none is.
 */
export function adapters(): Array<string>;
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
 * The most rows one pass may bind, across all its lanes. Static.
 */
export function maxPassRows(): number;
/**
 * The voxel clips one fire binds, 0 for no bound.
 */
export function maxPassClips(): number;
/**
 * The voxel rows one pass of lanes of these switches binds, across all
 * its clips; 0 for a lane that reads none. Static.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function maxPassVoxels(switches: Array<[string, string]>): number;
/**
 * The passes that make output `output`, of a clip of `extent` cells bound
 * to the voxel input `input` of a lane of these switches, just as one
 * pass of the whole clip makes it: that pass alone where one fire holds
 * the clip. Only its frames from `made` on, where a clip goes on from one
 * already read: `at` still counts from the whole's first, and no more of
 * the cells before is read than reaches them. Refused, naming what reads
 * the whole of it, where the clip is past a fire and can't be cut.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function cutClip(switches: Array<[string, string]>, input: string, output: string, extent: [number, number, number], made: number): ClipCut;
/**
 * Whether this deployment ever holds a pass that reads a value of `read`
 * bytes an earlier pass left in a channel, and puts one of `made` bytes
 * for the guest to take: false for one no wait makes room for. Static.
 */
export function holdsPass(read: bigint, made: bigint): boolean;
/**
 * The most blocks (one token each) one picture's run may carry: the
 * engine's patch limit over a block's patches and, where no fire may
 * hold part of a picture, its widest fire. 0 when nothing bounds it.
 */
export function maxPictureBlocks(): number;
/**
 * Logits/output dimension (the model's output vocab). May EXCEED the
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
 * the engine's context, the least across engines; 0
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
/**
 * Whether a pass of tokens can be taken back: the rows it wrote and did
 * not fold, written over, leave no trace. False where a recurrent state
 * (a short convolution's) takes in every row written: verify no guesses
 * there. Says nothing of lanes that carry audio or image frames.
 */
export function takesRowsBack(): boolean;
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
export interface MultipleUpTo {
  multiple: number,
  most: number,
}
export interface RowsPastPatches {
  rows: number,
  patches?: number,
}
/**
 * The rows a lane binding an input carries: exactly `n`, or the fewest
 * multiple of `n` holding the guest's own; the guest zero-pads to them.
 * `patches-plus`: a voxel input's clips' patches and `rows` rows after
 * them, which the program makes; the guest binds the clip alone, of
 * exactly `patches` patches where the model states them. `most`: at
 * most `n` a lane, the most the model serves (a voxel input's clips'
 * voxels, a row input's rows); more are refused by the input's name.
 * `multiple-up-to`: both, the fewest multiple of `multiple` holding the
 * guest's own, and at most `most` a lane.
 */
export type RowCount = RowCountExact | RowCountMultiple | RowCountPatchesPlus | RowCountMost | RowCountMultipleUpTo;
export interface RowCountExact {
  tag: 'exact',
  val: number,
}
export interface RowCountMultiple {
  tag: 'multiple',
  val: number,
}
export interface RowCountPatchesPlus {
  tag: 'patches-plus',
  val: RowsPastPatches,
}
export interface RowCountMost {
  tag: 'most',
  val: number,
}
export interface RowCountMultipleUpTo {
  tag: 'multiple-up-to',
  val: MultipleUpTo,
}
/**
 * One input the model reads from its guest: `width` values of `dtype`
 * per `axis` entry; `rows` is set when the family fixes the row count
 * (a model that attends a fixed number of zero-padded context rows).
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
 * A box of a clip's cells, along time, height and width.
 */
export interface Cells {
  start: [number, number, number],
  extent: [number, number, number],
}
/**
 * One pass of a clip read in several: the cells it is given, and what is
 * kept of the output it makes (counted from that output's own first
 * cell), which goes at `at` in the whole clip's.
 */
export interface ClipPiece {
  read: Cells,
  kept: Cells,
  at: [number, number, number],
}
/**
 * `extent`: the output's, of the whole clip; `settled`: the first of its
 * frames that stay as they are where the clip goes on past its end.
 */
export interface ClipCut {
  extent: [number, number, number],
  settled: number,
  pieces: Array<ClipPiece>,
}
