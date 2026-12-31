/** @module Interface pie:inferlet/forward@0.7.0 **/
/**
 * Every working set this program makes from here on, and every pass that
 * binds none, is computed with the served adapter `name`
 * (`model.adapters`); with none, by the model alone, as before the first
 * call. A set keeps the adapter it was made under, and so do its forks:
 * lanes of several may ride one pass. A set shares its rows with those of
 * its own adapter alone. Refused where no adapter of the name is served.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function adapter(name: string | undefined): void;
/**
 * Submit ONE FRAME on `on`: exactly `model.frame-size()` ordered slots.
 * Slot i executes in wave i of the frame; the composer never moves a
 * slot to another wave. `none` is a no-op for that wave. The slot list
 * may repeat the same handle (a plain decode frame is the same pass in
 * every slot) and may be heterogeneous (prefill chunks in the earliest
 * slots, decode in the rest). A frame is one call, not a resource.
 * 
 * Submission validation (deterministic, structural — never timing):
 * - `slots` must hold exactly `frame-size()` entries with at least one
 *   non-no-op slot.
 * - Every host-writer channel bound by the frame's non-no-op slots must
 *   be *staged* (it holds at least as many staged cells as the frame's
 *   fires will consume), *device-advanced* (the program contains an
 *   advance rule for it), or *latest-value* (the program only reads it —
 *   a control word; one committed cell suffices and host `set` may
 *   replace it at any time).
 * - Per host-reader channel, occupancy plus cells reserved by accepted
 *   unsettled frames plus the cells this frame will write must fit the
 *   capacity — overflow is prevented here, never by back-pressure.
 * 
 * Each non-no-op slot prepares and enqueues RUN-AHEAD in slot order,
 * without waiting for the slot before it to execute, including passes
 * that bind recurrent state, whose contents the stream orders. The
 * first submit of a pass binds seeds; steady-state resubmits carry the
 * identity hash + instance only. Staged host-writer puts coalesce into
 * the slot fires in order.
 * 
 * The result covers validation/preparation/enqueue only. A fire that
 * fails AFTER submit poisons the pass's host-reader channels (surfaced
 * at `take`/`read` with the fire's error) and fails the pass — further
 * submits of it error with the root cause. End-of-stream is a PIPELINE
 * event, not a fire attribute: call `pipeline.close` after the last
 * submit.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function submit(on: Pipeline, slots: Array<ForwardPass | undefined>): void;
/**
 * Leave the frame's wait-set on `on` until this pipeline submits again.
 * 
 * A frame batches one slot per participating pipeline and does not
 * dispatch until every member has submitted, so membership is a promise
 * to keep submitting. While its guest computes, or waits on its own
 * fires and channels, a pipeline is awaited: the frame holds for it.
 * While its guest waits on input from outside (a session receive, a
 * timer, an HTTP response), the host parks it, and its next submit
 * rejoins. `park` is how a pipeline that stops for any other reason
 * says so: it leaves the wait-set for as long as you like. A pipeline
 * whose guest computes without submitting is held for only while
 * another frame covers the device: once holding for it would leave the
 * device idle, the frame seals past it and its next submit rejoins. No
 * pipeline is terminated for being silent.
 * 
 * Ordered against this pipeline's own submits, not against the call: it
 * takes effect once every frame submitted before it has sealed, so it is
 * legal — and expected — to park with fires still outstanding. Their
 * results are delivered as usual; the exit simply follows them. There is
 * no rejoin call, because a member that had joined but not yet submitted
 * would reopen exactly the gap this closes: the next `submit` rejoins
 * the wait-set atomically with the slot it contributes.
 * 
 * Parking twice with no submit in between is a no-op, as is parking a
 * pipeline that never fired. Outside frame mode there is no wait-set and
 * this does nothing.
 */
export function park(on: Pipeline): void;
export type Error = import('./pie-inferlet-types.js').Error;
export type Data = import('./pie-inferlet-types.js').Data;
export type Channel = import('./pie-inferlet-channel.js').Channel;
export type WorkingSet = import('./pie-inferlet-working-set.js').WorkingSet;
export type Pipeline = import('./pie-inferlet-pipeline.js').Pipeline;
export type Image = import('./pie-inferlet-media.js').Image;
export type Audio = import('./pie-inferlet-media.js').Audio;
export type StillsRun = import('./pie-inferlet-media.js').StillsRun;
/**
 * The rows one fire of a pass binds, as `program` and the engine count
 * them: `total` against `model.max-pass-rows()`, `widest-lane` (the
 * most rows any one lane binds) against `model.max-sequence-tokens()`,
 * a lane's seat. `widest-lane` is none for a pass that embeds tokens:
 * its lanes' spans are the guest's own `indptr`.
 */
export interface PassRows {
  total: number,
  widestLane?: number,
}
/**
 * One attached media span, borrowed: the pass reads the payload out and
 * the guest keeps its handle, so one decoded image may feed two passes.
 */
export type MediaSpan = MediaSpanImage | MediaSpanAudio | MediaSpanStills;
export interface MediaSpanImage {
  tag: 'image',
  val: Image,
}
export interface MediaSpanAudio {
  tag: 'audio',
  val: Audio,
}
/**
 * One run several stills fill (`stills-run`). An `image` is the
 * run of that one still at offset 0, laid its own row of tokens
 * wide, with the marks its model cuts it with.
 */
export interface MediaSpanStills {
  tag: 'stills',
  val: StillsRun,
}
/**
 * A media span and where its run stands: `token-offset` is the row,
 * among the tokens the pass binds the lane, of the run's first token;
 * the run is the span's `token-count` rows from there.
 */
export interface MediaAt {
  tokenOffset: number,
  span: MediaSpan,
}
/**
 * Where a pass's rows go and what they read. Every field is optional;
 * what is left out takes the default, so a plain prefill or decode binds
 * nothing at all. Each `some` binds that channel to the program's port.
 * 
 * - `positions`: per row, the RoPE position. Default: the row's slot.
 * - `slots`: per row, the slot it writes, at or above `folded`; a lane's
 *   rows write consecutive slots. Default: after the last slot written.
 *   Writing a slot again replaces it.
 * - `kv-len`: per lane, the lane reads slots `[0, kv-len)`. Default:
 *   causal.
 * - `fold`: per lane, how many more slots freeze after this fire;
 *   `u32::MAX` folds everything. Default: none. May be computed on the
 *   device; lanes sharing a working set fold by the first one's count.
 * - `parents`: `[lanes]` u32, a beam search's: lane `b` continues lane
 *   `parents[b]` of the fire before. Every lane names the same working
 *   set, whose reserve past its frozen full pages is a pool each lane
 *   holds its own pages of; the engine keeps the lanes' page lists and
 *   reorders them by the parents before each fire reads or appends.
 *   Computed on the device by
 *   the epilogue before; the first fire ignores it. A parent past the
 *   lanes faults its lane. Default: none.
 *   A search owns its set's state: the rows every live beam shares
 *   (below the group's common ancestor) fold into the set as the search
 *   runs, so a search left without adopting
 *   a beam leaves the set folded past its prompt. A guest that wants the
 *   prompt state back forks the set before the search.
 */
export interface StateGeometry {
  positions?: Channel,
  slots?: Channel,
  kvLen?: Channel,
  fold?: Channel,
  parents?: Channel,
  /**
   * With `parents`: the slot past the search's last row (its folded
   * slots and its fires), which its page lists are laid for;
   * required there, absent otherwise.
   */
  parentsEnd?: number,
}

/**
* A forward-pass builder. Construction is empty; descriptor resources are
* attached explicitly, then `program` supplies the traced container.
* A verb taking `lane` binds that lane; row data (`embed`,
* `state-geometry`, `readout`, `mask`) is the pass's, lane after lane.
*/
export class ForwardPass {
  constructor()
  /**
  * One working set per lane, in lane order; lanes sharing one state
  * their slots. Required on a lane `model.lane` says binds `state`,
  * refused on any other.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  state(lanes: Array<WorkingSet>, geom: StateGeometry): void;
  /**
  * Slots at which a recurrent state is kept, so a later pass over the
  * same tokens resumes there: one in the scope its working set shares
  * in (`working-set.share`). Nothing on a model without one. Refused
  * on a lane whose set shares nothing, which no pass could resume.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  checkpoints(slots: Uint32Array): void;
  /**
  * States that this pass's sampled rows are final: once a fire of it
  * samples a row, the program never retracts, truncates, rolls back
  * or rewinds the working sets it writes below that row. Its lanes
  * then fold every row at fire and carry none into the next.
  * Unstated a pass is not final: on a set with a
  * recurrent state or windows its run-ahead fires fold only what the
  * program has accepted, so a stop can take the rest back. The
  * runtime never infers this; only the statement counts. The SDKs
  * state it on every pass the program does not declare retractable
  * (`ForwardPass::retractable`), so final is the inferlet's default.
  * `pipeline.retract` over a final fire is refused by name. Set
  * before `program`; refused on a pass binding `parents`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  finalRows(): void;
  /**
  * Bind embedding token ids and CSR row indptr. Both are channels.
  * Required on a lane that embeds tokens (`model.lane`'s `embeds`),
  * refused on one that does not.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  embed(tokens: Channel, indptr: Channel): void;
  /**
  * Set lane `lane`'s model switch `name` (`model.switches()`) to
  * `value`; an unset switch takes its first declared value. Set
  * before `program`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  "switch"(lane: number, name: string, value: string): void;
  /**
  * Bind lane `lane`'s model input `name` (`model.lane`) to `ch`, whose
  * committed cell is read at every submit: `[width]`, `[rows, width]`
  * or one `[t?, h, w, width]` clip. A lane binds exactly what it reads.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  input(lane: number, name: string, ch: Channel): void;
  /**
  * States that lane `lane`'s rows, which its row input feeds, are
  * `clip` as the model hears it, from its row `first` on. On a set
  * that shares they are then kept and found again as a prompt's are
  * (`working-set.hold`), by the clip's `digest`, the lane's
  * switches, `how`, and the row, among what this very program
  * stated in the set's scope: no other program's rows answer, nor
  * do a picture's or a token's.
  * 
  * THE PROMISE IS THE GUEST'S. The host sees the rows go by and
  * cannot tell what made them, so `how` must name everything else
  * that shaped them: the reading that heard the clip, a gain, a
  * language, an argument of the launch. A program that leaves one
  * out reads its own mistake back. Before `program`, once, on lane 0:
  * it counts for a pass of that lane alone.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  heard(lane: number, clip: Audio, first: number, how: Uint8Array): void;
  /**
  * A pass is of the kind its lanes read: it reads kv, and embeds,
  * where any lane does. A lane reading neither beside lanes that do
  * (a decoder's memory beside its tokens, one group) rides the pass:
  * beside kv lanes it binds a working set, geometry and embed rows
  * (ids its program never reads); in a cacheless pass its `embed`
  * span is empty and its inputs state its rows.
  * 
  * Put lane `lane` in this pass's attention group `id`: lanes naming
  * one group attend each other's rows; a lane naming none attends its
  * own. Set before `program`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  group(lane: number, id: number): void;
  /**
  * A beam search's finish: once the
  * pass's last fire has landed, its working set holds beam `beam`'s
  * hypothesis at its slots `[folded, end)` in its own order, as its
  * page list names them (its recurrent rows too, on a hybrid); the
  * other beams' pages are let go. Later passes bind the set as any
  * (no `parents`). The pass must bind `parents`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  adoptBeam(beam: number, end: number): void;
  /**
  * `[rows, n]` bools. Where lanes read kv: per row, which slots of its
  * working set's buffer and of the pass's own rows it attends. Column
  * `c` is slot `folded + c`, `folded` the set's frozen length when the
  * pass runs; `n` covers the buffer and the lane's rows. The frozen
  * part is not the mask's: every row attends it under the model's own
  * bounds. A row attends no row of its lane after it, whatever its
  * bits say. Where lanes read no kv: per row, its attention group's
  * rows in lane order; a lane whose rows no masked attention reads as
  * queries is not narrowed by it, and a model with no such attention
  * refuses the lane. Set before `program`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  mask(rows: Channel): void;
  /**
  * Bind an optional readout-index channel separately from embedding.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  readout(indices: Channel): void;
  /**
  * The media spans lane `lane`'s tokens carry, each at its run. The
  * host reads no token to find a run: what ids fill it is the
  * caller's. Runs ascend and do not overlap; one that does, or that
  * reaches past the lane's tokens, is refused at `submit`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  media(lane: number, spans: Array<MediaAt>): void;
  /**
  * Attach canonical ETA bytes and channel handles in dense declaration
  * order. Validation checks the program against what each lane reads
  * out and rejects any stage this interface does not admit.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  program(containerBytes: Data, channels: Array<Channel>): void;
  /**
  * The rows one fire of this pass binds (`pass-rows`): the tokens
  * bound to `embed` for a pass that embeds, else each lane's row
  * inputs' rows, or its clips' patches padded to its voxel input's
  * rows. A guest holds them to the deployment's limits before
  * `program` and refuses a request too large for them by the
  * figures. Refused while a lane's switches or inputs leave its rows
  * unstated.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  rows(): PassRows;
}
