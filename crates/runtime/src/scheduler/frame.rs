use crate::rt::Instant;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::stats::SchedulerStats;
use crate::engine::WorkItemCompletion;
use crate::scheduler::ProcessId;

const DEFAULT_DISPATCH_DEPTH: usize = 2;

pub(super) fn configured_dispatch_depth() -> usize {
    match DISPATCH_DEPTH.load(Ordering::Relaxed) {
        0 => DEFAULT_DISPATCH_DEPTH,
        depth => depth,
    }
}

pub(crate) fn set_dispatch_depth(depth: usize) {
    DISPATCH_DEPTH.store(depth, Ordering::Relaxed);
}

static DISPATCH_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// The next boot states its own depth.
pub(crate) fn reset() {
    DISPATCH_DEPTH.store(0, Ordering::Relaxed);
}

/// How long a frame held for lanes that have not submitted waits before it
/// says which, and again after each such span.
const HOLD_SAYS_AFTER: Duration = Duration::from_secs(5);

/// Whether a seal says what it sealed: the scheduler's debug level. Off,
/// nothing on the hot path reads a fire's program.
pub(crate) fn seal_trace() -> bool {
    tracing::enabled!(tracing::Level::DEBUG)
}

/// Says, on the seal trace, why `lane` stops being awaited: which
/// mechanism took it out of the gate.
fn trace_unawait(cause: &str, lane: ProcessId, owner: Option<ProcessId>) {
    if !seal_trace() {
        return;
    }
    let line = format!("unawait cause={cause} lane={lane} owner={owner:?}");
    tracing::debug!("{line}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameStamp {
    pub lane: ProcessId,
    pub seq: u64,
    pub slot: u32,
    pub fires: u32,
}

/// How long after the last landing a frame, with nothing executing, is held
/// for lanes whose guests compute: as long as that frame took, within these
/// ([`FramePolicy::quiet_after`]). A guest in step comes back in a small part
/// of a frame (8 to 130 us against 6 to 33 ms, as loads measure it); one
/// slower than a frame would cost the others more than its row saves them.
/// The least is what a slow host's guests need behind a short frame.
const QUIET_LEAST: Duration = Duration::from_millis(4);
const QUIET_MOST: Duration = Duration::from_millis(50);

const GATHER_POLL_US: u64 = 500;
const JOIN_HOLD_US: u64 = 2_000;

struct ArrivedFire {
    slot: u32,
    fire_id: Option<u64>,
    tokens: usize,
    rows: usize,
    readouts: usize,
    /// What the fire takes of its activation rung
    /// ([`crate::engine::FireRequest::rung_rows`]).
    rung_rows: usize,
    /// The program its instance runs, as the seal trace names it; 0 where
    /// the trace is off ([`seal_trace`]).
    program: u64,
    /// No lane of it holds kv ([`crate::engine::FireRequest::kv_less`]).
    kv_less: bool,
    /// A pass without kv submitted behind another of its own lane. It is
    /// sealed as a decode is, however many rows it runs: held behind
    /// another lane's as a prompt is, two lanes a step apart would never
    /// share one.
    step: bool,
}

impl ArrivedFire {
    /// Whether it takes a prompt in.
    fn is_prompt(&self) -> bool {
        self.fire_id.is_some() && self.tokens > self.rows.max(1) && !self.step
    }
}

struct PlacedFire {
    wave: usize,
    fire_id: u64,
    rows: usize,
    tokens: usize,
    readouts: usize,
}

struct PendingFrame {
    seq: u64,
    expected: u32,
    truncated: bool,
    park: bool,
    fires: Vec<ArrivedFire>,
    complete_at: Option<Instant>,
}

impl PendingFrame {
    fn is_complete(&self) -> bool {
        self.park || self.fires.len() >= self.expected as usize
    }
}

struct LaneState {
    owner: Option<ProcessId>,
    awaited: bool,
    served: bool,
    retired_at: Option<Instant>,
    /// Since when its next submit is expected, where no landing came after:
    /// it opened, its guest ran again after input from outside, or its
    /// owner was unblocked or resumed.
    expected_since: Instant,
    /// Its guest took longer than [`FramePolicy::quiet_after`] over its last
    /// submit, and a frame went without it: the next goes at once, until it
    /// submits in time again.
    slow: bool,
    parked: bool,
    frames: VecDeque<PendingFrame>,
    fired_this_boundary: bool,
    /// Its last sealed frame carried a prompt: its next pass is built on the
    /// host from what that prompt answers, so only decodes wait for it.
    prompting: bool,
    /// Its last sealed frame ran several rows a lane without kv: no frame
    /// waits for its next pass. Queued, that pass joins the next frame;
    /// nothing says one follows.
    rows_without_kv: bool,
    /// Its fires posted and not landed.
    posted: usize,
    /// It comes back only by a submit of its own: its pipeline closed
    /// ([`FramePolicy::on_lane_leave`]) or its guest parked it
    /// (`forward.park()`, [`FramePolicy::on_lane_park`]). Kept only while frames it submitted
    /// wait to go, and never expected again by its owner's unblock or
    /// resume. Kept parked as any other, an unblock would expect it again,
    /// and a frame would wait for good on a lane that never submits (a
    /// verified beam's rescoring pipelines, closed mid-run).
    own_submit: bool,
    /// The fires whose output it waits on, having submitted nothing since
    /// ([`FramePolicy::on_lane_waits`]): until each settles the lane submits
    /// nothing, so no frame waits on it.
    waits_on: Vec<WorkItemCompletion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateVerdict {
    Satisfied,
    Blocking,
    /// It waits on its own output from a fire not yet settled, or on input
    /// from outside the runtime: it can submit nothing before that comes,
    /// so the frame goes without it and it joins the next one it submits
    /// for.
    Waits,
}

/// Whether a fire of `fires` has not settled.
fn unsettled(fires: &[WorkItemCompletion]) -> bool {
    fires.iter().any(|completion| !completion.is_settled())
}

/// `completion` kept beside the fires of `fires` not yet settled, so a
/// wait on them holds while any is unsettled. A fire told again (each pass
/// of a read's loop tells it, each idle spell of its guest) is kept once.
fn hold(fires: &mut Vec<WorkItemCompletion>, completion: &WorkItemCompletion) {
    fires.retain(|held| !held.is_settled());
    if !fires.iter().any(|held| held.same_request(completion)) {
        fires.push(completion.clone());
    }
}

impl LaneState {
    /// Whether its next frame takes a prompt in ([`ArrivedFire::is_prompt`]).
    fn prompt_next(&self) -> bool {
        self.frames
            .front()
            .is_some_and(|front| front.fires.iter().any(ArrivedFire::is_prompt))
    }

    /// Settlement is read here, at each plan: a lane whose awaited fire
    /// settled holds the frame again until it submits. `guest_waits`:
    /// whether its whole guest waits ([`FramePolicy::guest_waits`]).
    fn gate_verdict(&self, guest_waits: bool) -> GateVerdict {
        if !self.awaited || self.frames.front().is_some_and(PendingFrame::is_complete) {
            return GateVerdict::Satisfied;
        }
        if (guest_waits || unsettled(&self.waits_on)) && self.frames.is_empty() {
            return GateVerdict::Waits;
        }
        GateVerdict::Blocking
    }
}

struct SealedFrame {
    waves: Vec<Vec<u64>>,
    members: BTreeSet<ProcessId>,
    /// The widest of its fires' rung rows: a frame sealed under the cap
    /// goes as sealed, and the rung is not lowered under it until it has.
    widest: usize,
    /// Its members whose fires in it are a prompt's.
    prompts: BTreeSet<ProcessId>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FramePlan {
    Dispatch(Vec<Vec<u64>>),
    Hold(Duration),
    Park,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct QueuedFireIds {
    ids: Vec<u64>,
}

impl QueuedFireIds {
    pub fn clear(&mut self) {
        self.ids.clear();
    }

    pub fn push(&mut self, fire_id: u64) {
        self.ids.push(fire_id);
    }

    pub fn seal(&mut self) {
        if !self.ids.windows(2).all(|pair| pair[0] <= pair[1]) {
            self.ids.sort_unstable();
        }
    }

    pub fn contains(&self, fire_id: &u64) -> bool {
        self.ids.binary_search(fire_id).is_ok()
    }
}

impl FromIterator<u64> for QueuedFireIds {
    fn from_iter<T: IntoIterator<Item = u64>>(iter: T) -> Self {
        let mut out = Self {
            ids: iter.into_iter().collect(),
        };
        out.seal();
        out
    }
}

/// Ready lanes a seal passed over, by why ([`FramePolicy::seal`]).
#[derive(Debug, Clone, Copy, Default)]
struct SealSkips {
    /// A fire cut under a cap since lowered.
    capped: usize,
    /// Past the wave's rows, tokens or readouts.
    unfit: usize,
    /// A prompt behind another in flight.
    prompt_held: usize,
    /// A lane's pass behind its own prompt in flight, kept open for the
    /// prompts that join it when that prompt lands ([`FramePolicy::seal`]).
    behind_prompt: usize,
}

pub(crate) struct FramePolicy {
    k: usize,
    max_wave_tokens: usize,
    max_wave_rows: usize,
    /// The rows a wave may read out, the engine's `max_readouts`; 0 bounds
    /// nothing.
    max_wave_readouts: usize,
    lanes: BTreeMap<ProcessId, LaneState>,
    sealed: VecDeque<SealedFrame>,
    executing_now: bool,
    last_retire_at: Option<Instant>,
    /// How long the frame that landed last executed: from its post, or from
    /// the landing before it where it was posted behind another.
    last_frame: Option<Duration>,
    pending_binds: BTreeMap<ProcessId, usize>,
    staged: BTreeSet<ProcessId>,
    /// The seal under way runs while lanes are coming off a prompt: no
    /// prompt waits for them, and the decodes ready beside them ride along.
    prompts_only: bool,
    pending_slots: u64,
    joins_in_flight: BTreeSet<ProcessId>,
    admission_queue: VecDeque<ProcessId>,
    slotted: BTreeSet<ProcessId>,
    departing: BTreeSet<ProcessId>,
    suspended: BTreeSet<ProcessId>,
    /// Owners whose whole guest waits on these fires, no task of it
    /// runnable ([`Self::on_lane_waits`], `suspended`): until it runs again
    /// ([`Self::on_guest_runs`]) or each settles, it submits on none of its
    /// lanes.
    guest_waits: BTreeMap<ProcessId, Vec<WorkItemCompletion>>,
    /// Owners whose whole guest waits on input from outside the runtime
    /// ([`Self::on_owner_away`]) until it runs again
    /// ([`Self::on_guest_runs`]).
    away: BTreeSet<ProcessId>,
    /// Lanes whose pipeline closed, by lane, with their owner: kept until
    /// the owner leaves, so a fire that raced the close rides the next seal
    /// as a straggler and never makes the lane expected again (a closed
    /// lane re-expected by such a fire would hold every later frame for
    /// good).
    closed: BTreeMap<ProcessId, Option<ProcessId>>,
    /// Lanes a frame sealed past, their guests quiet for [`Self::quiet_after`]
    /// with the device idle: each rejoins with its next submit.
    /// Named in the stall dump; cleared by that submit.
    sealed_past: BTreeSet<ProcessId>,
    /// Owners blocked on the planner or a store ([`Self::on_owner_waits`])
    /// until their wait ends ([`Self::on_owner_unblocked`]).
    blocked: BTreeSet<ProcessId>,
    /// Why the last seal that sealed nothing passed over each ready lane.
    seal_skips: SealSkips,
    /// When an unsealed complete frame with every expected lane in was last
    /// named.
    unsealed_said: Option<Instant>,
    truncated_seqs: BTreeMap<ProcessId, u64>,
    /// When a held frame last said which lanes it waits on.
    hold_said: Option<Instant>,
    /// The frame to seal next has waited on a lane that had not submitted
    /// (counted once a frame: [`super::probe::FireProbes`]'s
    /// `frames_parked_on_lane`).
    parked_on_lane: bool,
    join_hold: Option<Instant>,
    /// A frame with the device idle waits for processes just admitted
    /// ([`Self::with_arrival_hold`]).
    arrival_hold: bool,
    /// Processes admitted to execute that have not fired yet, as of their
    /// admission: each holds a frame with the device idle until its first
    /// fire, for a prompt pass at most ([`Self::arrivals_until`]).
    arriving: BTreeMap<ProcessId, Instant>,
    /// When the frame carrying the prompts last posted went to the engine.
    prompt_posted: Option<Instant>,
    /// How long the last prompt frame took from its post to its landing:
    /// how long an arrival is waited for ([`Self::arrivals_until`]). `None`
    /// until one landed.
    prompt_span: Option<Duration>,
    gather_seq: u64,
    quiesce_mark: Option<u64>,
    /// The lanes with a fire in a posted frame, exactly
    /// ([`Self::on_frame_posted`], [`Self::on_frame_retired`]).
    in_flight_lanes: BTreeSet<ProcessId>,
    /// Lanes whose prompt is executing on the engine now: posted
    /// ([`Self::on_frame_posted`]) from a frame that sealed it as a prompt,
    /// until it lands or fails ([`Self::on_frame_retired`]), its lane
    /// leaves, or its owner is suspended or leaves. Only these hold a
    /// prompt behind them: a prompt recorded in flight that no landing ever
    /// clears held every later prompt for good.
    prompts_executing: BTreeSet<ProcessId>,
    /// The prompts of the frame last handed out to post
    /// ([`FramePlan::Dispatch`]): executing once posted.
    dispatched_prompts: BTreeSet<ProcessId>,
    in_flight_since: BTreeMap<ProcessId, Instant>,
    /// The rung rows a fire sealed now may take: the activation rung's cap
    /// ([`Self::cap_fires`]).
    fire_cap: usize,
    stats: Option<Arc<SchedulerStats>>,
    /// Each pipeline's last fire posted, by its submit order (the logical
    /// fire id its pass took at submit): a fire posted behind a later one of
    /// its pipeline is refused by name ([`Self::admit_post`]). A close by
    /// a park keeps it, for fires of the lane may still be out or held
    /// for room; it goes when the lane is purged or its owner leaves.
    posted_through: HashMap<ProcessId, Posted>,
}

/// A pipeline's order record: the last fire posted, and the last landed.
#[derive(Debug, Default, Clone, Copy)]
struct Posted {
    through: u64,
    landed: Option<u64>,
}

/// Why a fire posted behind a later one of its pipeline is refused.
pub(crate) fn out_of_order(pipeline: ProcessId, fire: u64, later: u64) -> String {
    format!(
        "scheduler: fire {fire} of pipeline {pipeline} would post after its later fire {later}: \
         a pipeline's fires reach the device in the order it submitted them"
    )
}

impl FramePolicy {
    /// Admits `fire` of `pipeline` to the device if no later fire of the
    /// pipeline has posted before it, nor landed (a fire taken back,
    /// refused before any step ran, whose later fire ran meanwhile: that
    /// one read what this had not written); else names that later fire.
    pub fn admit_post(&mut self, pipeline: ProcessId, fire: u64) -> Result<(), u64> {
        let posted = self.posted_through.entry(pipeline).or_default();
        if let Some(landed) = posted.landed.filter(|&landed| landed > fire) {
            return Err(landed);
        }
        if posted.through > fire {
            return Err(posted.through);
        }
        posted.through = fire;
        Ok(())
    }

    /// Notes that `fire` of `pipeline` ran and landed. A pipeline whose
    /// record went (its lane purged, its owner gone) has nothing left to
    /// guard: none is made again.
    pub fn landed(&mut self, pipeline: ProcessId, fire: u64) {
        if let Some(posted) = self.posted_through.get_mut(&pipeline) {
            posted.landed = Some(posted.landed.map_or(fire, |landed| landed.max(fire)));
        }
    }

    /// Takes `fire` of `pipeline` back out of what has posted: the engine
    /// refused its frame before any step ran and its lanes came back, so
    /// it goes again, and so does every fire of its pipeline the frame held
    /// behind it. The pipeline has posted through the fire before it at
    /// most; posted behind a later one it would be refused by name
    /// ([`Self::admit_post`]) though nothing of the later one ran.
    pub fn unpost(&mut self, pipeline: ProcessId, fire: u64) {
        if let Some(posted) = self.posted_through.get_mut(&pipeline)
            && posted.through >= fire
        {
            match fire.checked_sub(1) {
                Some(before) => posted.through = before,
                None if posted.landed.is_some() => posted.through = 0,
                None => {
                    self.posted_through.remove(&pipeline);
                }
            }
        }
    }

    /// A frame with the device idle waits for processes just admitted that
    /// have not fired yet, for a prompt pass at most
    /// ([`Self::arrivals_until`],
    /// [`::engine::Capabilities::hold_for_arrivals`]): on an engine whose
    /// frames run long, lanes arriving together start in one frame rather
    /// than the later ones waiting out the first one's.
    pub fn with_arrival_hold(mut self, hold: bool) -> Self {
        self.arrival_hold = hold;
        self
    }

    /// Waves read out no more than `readouts` rows (the engine refuses a
    /// fire past them), a fire that alone reads more still taking a wave of
    /// its own.
    pub fn with_max_wave_readouts(mut self, readouts: usize) -> Self {
        self.max_wave_readouts = readouts;
        self
    }

    /// The worker policy's bound on a batch of passes, as it stands now;
    /// none leaves a wave the engine's one fire's tokens.
    /// Fires are cut to `rows` of the activation rung now: a lane whose
    /// next frame holds a wider fire (cut under a cap since lowered) is
    /// left out of the frames sealed from here, its frame kept whole until
    /// the cap is back; every fire of a frame sealed goes.
    pub fn cap_fires(&mut self, rows: usize) {
        self.fire_cap = rows;
    }

    /// The widest rung rows of a ready frame held out under the cap: fires
    /// cut under a wider cap before it came down, kept whole, which only a
    /// raise lets go. What the cap's owner is told
    /// ([`crate::store::shared::owe_cut_rows`]) so a hold is never on a
    /// raise nothing asks for. 0 where none is held.
    #[cfg(test)]
    #[must_use]
    pub fn cut_owed(&self) -> usize {
        self.cut_owed_by().0
    }

    /// [`Self::cut_owed`], and the process whose frame holds that widest
    /// fire: the lane's owner, whom a raise to it is funded for (the lane
    /// where it names none). Named by its lane, the raise would ask the
    /// planner for a process it does not know, be told "planner request
    /// cancelled" every pass, and the capped frames would sit for good.
    #[must_use]
    pub fn cut_owed_by(&self) -> (usize, Option<ProcessId>) {
        self.lanes
            .iter()
            .filter_map(|(&lane_id, lane)| {
                let front = lane.frames.front().filter(|front| front.is_complete())?;
                let widest = front
                    .fires
                    .iter()
                    .map(|fire| fire.rung_rows)
                    .filter(|&rows| rows > self.fire_cap)
                    .max()?;
                Some((widest, lane.owner.unwrap_or(lane_id)))
            })
            .max_by_key(|&(rows, _)| rows)
            .map_or((0, None), |(rows, pid)| (rows, Some(pid)))
    }

    /// A raise to the frames held out under the cap for `owner` refused by
    /// name (it never fits beside the owner's own state,
    /// [`crate::store::shared::refuse_owed`]): its lanes' next frames that
    /// hold a fire wider than the cap leave, and their fires are returned,
    /// for the scheduler to fail by that name rather than hold for good.
    pub fn refuse_held(&mut self, owner: ProcessId) -> Vec<u64> {
        let cap = self.fire_cap;
        let mut fires = Vec::new();
        for (&lane_id, lane) in &mut self.lanes {
            if lane.owner.unwrap_or(lane_id) != owner {
                continue;
            }
            let held = lane.frames.front().is_some_and(|front| {
                front.is_complete() && front.fires.iter().any(|fire| fire.rung_rows > cap)
            });
            if held && let Some(frame) = lane.frames.pop_front() {
                fires.extend(frame.fires.iter().filter_map(|fire| fire.fire_id));
            }
        }
        fires
    }

    /// The widest rung rows any fire queued in a lane's frames takes,
    /// complete or still gathering: the rung is not lowered under them
    /// (a frame still gathering when the lower is granted can complete
    /// wider than the cap, capped, and wait on a raise).
    #[must_use]
    pub fn queued_widest(&self) -> usize {
        self.lanes
            .values()
            .flat_map(|lane| lane.frames.iter())
            .flat_map(|frame| frame.fires.iter())
            .map(|fire| fire.rung_rows)
            .max()
            .unwrap_or(0)
    }

    /// The widest rung rows a sealed frame still to go takes; 0 where none
    /// waits. The rung is not lowered under it until it has gone.
    #[must_use]
    pub fn sealed_widest(&self) -> usize {
        self.sealed
            .iter()
            .map(|frame| frame.widest)
            .max()
            .unwrap_or(0)
    }

    /// A frame was posted to the engine with fires of `lanes`: they owe its
    /// output until it retires ([`Self::on_frame_retired`]).
    pub fn on_frame_posted(&mut self, lanes: impl IntoIterator<Item = ProcessId>, now: Instant) {
        let prompts = std::mem::take(&mut self.dispatched_prompts);
        if !prompts.is_empty() {
            self.prompt_posted = Some(now);
        }
        for lane in lanes {
            self.in_flight_lanes.insert(lane);
            self.in_flight_since.entry(lane).or_insert(now);
            if let Some(state) = self.lanes.get_mut(&lane) {
                state.posted += 1;
            }
            if prompts.contains(&lane) {
                self.prompts_executing.insert(lane);
            }
        }
    }

    pub fn new(
        k: usize,
        max_wave_rows: usize,
        max_wave_tokens: usize,
        stats: Option<Arc<SchedulerStats>>,
    ) -> Self {
        Self {
            k,
            max_wave_tokens,
            max_wave_rows,
            max_wave_readouts: 0,
            lanes: BTreeMap::new(),
            sealed: VecDeque::new(),
            executing_now: false,
            last_retire_at: None,
            last_frame: None,
            pending_binds: BTreeMap::new(),
            staged: BTreeSet::new(),
            prompts_only: false,
            pending_slots: 0,
            joins_in_flight: BTreeSet::new(),
            admission_queue: VecDeque::new(),
            slotted: BTreeSet::new(),
            departing: BTreeSet::new(),
            suspended: BTreeSet::new(),
            guest_waits: BTreeMap::new(),
            away: BTreeSet::new(),
            closed: BTreeMap::new(),
            sealed_past: BTreeSet::new(),
            blocked: BTreeSet::new(),
            seal_skips: SealSkips::default(),
            unsealed_said: None,
            truncated_seqs: BTreeMap::new(),
            hold_said: None,
            parked_on_lane: false,
            join_hold: None,
            arrival_hold: false,
            arriving: BTreeMap::new(),
            prompt_posted: None,
            prompt_span: None,
            gather_seq: 0,
            quiesce_mark: None,
            in_flight_lanes: BTreeSet::new(),
            prompts_executing: BTreeSet::new(),
            dispatched_prompts: BTreeSet::new(),
            fire_cap: usize::MAX,
            in_flight_since: BTreeMap::new(),
            stats,
            posted_through: HashMap::new(),
        }
    }

    pub fn single_slot(&self) -> bool {
        self.k == 1
    }

    /// [`Self::on_fire_reading`] for a fire that reads out one row a lane,
    /// its lanes on kv.
    #[cfg(test)]
    pub fn on_fire_enqueued(
        &mut self,
        stamp: FrameStamp,
        owner: Option<ProcessId>,
        fire_id: u64,
        tokens: usize,
        rows: usize,
    ) {
        self.on_fire_reading(stamp, owner, fire_id, tokens, rows, rows, tokens, 0, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_fire_reading(
        &mut self,
        stamp: FrameStamp,
        owner: Option<ProcessId>,
        fire_id: u64,
        tokens: usize,
        rows: usize,
        readouts: usize,
        rung_rows: usize,
        program: u64,
        kv_less: bool,
    ) {
        let accept_began = self.stats.is_some().then(Instant::now);
        self.record_arrival(
            stamp,
            owner,
            ArrivedFire {
                slot: stamp.slot,
                fire_id: Some(fire_id),
                tokens,
                rows,
                readouts,
                rung_rows,
                program,
                kv_less,
                step: kv_less
                    && (self.lanes.get(&stamp.lane))
                        .is_some_and(|lane| lane.posted > 0 || !lane.frames.is_empty()),
            },
        );
        if let (Some(began), Some(stats)) = (accept_began, &self.stats) {
            use std::sync::atomic::Ordering::Relaxed;
            stats
                .fire
                .quorum
                .accept_us
                .fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            stats.fire.quorum.accept_calls.fetch_add(1, Relaxed);
        }
    }

    pub fn on_fire_rejected_at_admission(&mut self, stamp: FrameStamp, owner: Option<ProcessId>) {
        self.record_arrival(
            stamp,
            owner,
            ArrivedFire {
                slot: stamp.slot,
                fire_id: None,
                tokens: 0,
                rows: 0,
                readouts: 0,
                rung_rows: 0,
                program: 0,
                kv_less: false,
                step: false,
            },
        );
    }

    fn record_arrival(&mut self, stamp: FrameStamp, owner: Option<ProcessId>, fire: ArrivedFire) {
        if let Some(owner) = owner {
            self.staged.remove(&owner);
            self.joins_in_flight.remove(&owner);
            self.arriving.remove(&owner);
        }
        let lane_owner = owner.or_else(|| self.lanes.get(&stamp.lane).and_then(|lane| lane.owner));
        // An owner suspended or blocked is not waited for, nor a lane whose
        // pipeline closed: a fire of theirs that raced the park or the close
        // rides the next seal, the lane not expected.
        let closed = self.closed.contains_key(&stamp.lane);
        let suspended = closed
            || lane_owner.is_some_and(|owner| {
                self.suspended.contains(&owner) || self.blocked.contains(&owner)
            });
        let late = match self.truncated_seqs.get(&stamp.lane).copied() {
            Some(seq) if seq == stamp.seq => true,
            Some(seq) if seq < stamp.seq => {
                self.truncated_seqs.remove(&stamp.lane);
                false
            }
            _ => false,
        };
        let quiet_after = self.quiet_after();
        let lane = self.lanes.entry(stamp.lane).or_insert_with(|| LaneState {
            owner,
            awaited: !suspended,
            served: false,
            retired_at: None,
            expected_since: Instant::now(),
            slow: false,
            parked: suspended,
            frames: VecDeque::new(),
            fired_this_boundary: true,
            prompting: false,
            rows_without_kv: false,
            posted: 0,
            own_submit: closed,
            waits_on: Vec::new(),
        });
        if lane.owner.is_none() {
            lane.owner = owner;
        }
        if lane.parked && !suspended {
            lane.parked = false;
            lane.awaited = true;
            lane.own_submit = false;
        }
        // Judged by the first fire of its next frame, not by those behind it.
        let passed = self.sealed_past.remove(&stamp.lane);
        if lane.frames.is_empty() {
            let since =
                (lane.retired_at).map_or(lane.expected_since, |at| at.max(lane.expected_since));
            let late = since.elapsed() >= quiet_after;
            lane.slow = passed && late;
        }
        lane.waits_on.clear();
        let for_front_frame = lane
            .frames
            .front()
            .is_none_or(|front| front.seq == stamp.seq);
        let frame = match lane.frames.iter_mut().find(|frame| frame.seq == stamp.seq) {
            Some(frame) => frame,
            None => {
                lane.frames.push_back(PendingFrame {
                    seq: stamp.seq,
                    expected: stamp.fires,
                    truncated: false,
                    park: false,
                    fires: Vec::with_capacity(stamp.fires as usize),
                    complete_at: None,
                });
                lane.frames.back_mut().expect("frame just pushed")
            }
        };
        frame.truncated |= late || suspended;
        frame.fires.push(fire);
        if for_front_frame {
            self.gather_seq = self.gather_seq.wrapping_add(1);
        }
        frame.expected = if frame.truncated {
            frame.fires.len() as u32
        } else {
            frame.expected.max(stamp.fires)
        };
        if frame.complete_at.is_none() && frame.is_complete() {
            frame.complete_at = Some(Instant::now());
        }
        let cut = frame.truncated && frame.expected < stamp.fires;
        if cut {
            self.truncated_seqs.insert(stamp.lane, stamp.seq);
        }
    }

    pub fn on_frame_truncated(&mut self, lane: ProcessId, seq: u64, submitted: u32) {
        if let Some(lane) = self.lanes.get_mut(&lane)
            && let Some(frame) = lane.frames.iter_mut().find(|frame| frame.seq == seq)
        {
            frame.expected = submitted;
            frame.truncated = true;
        }
    }

    pub fn on_lane_open(&mut self, lane: ProcessId, owner: ProcessId) {
        let suspended = self.suspended.contains(&owner);
        self.lanes.entry(lane).or_insert_with(|| LaneState {
            owner: Some(owner),
            awaited: !suspended,
            served: false,
            retired_at: None,
            expected_since: Instant::now(),
            slow: false,
            parked: suspended,
            frames: VecDeque::new(),
            fired_this_boundary: true,
            prompting: false,
            rows_without_kv: false,
            posted: 0,
            own_submit: false,
            waits_on: Vec::new(),
        });
    }

    pub fn on_lane_park(&mut self, lane: ProcessId, seq: u64) {
        let Some(state) = self.lanes.get_mut(&lane) else {
            return;
        };
        if state.frames.iter().any(|frame| frame.park) {
            return;
        }
        let at = state
            .frames
            .iter()
            .position(|frame| frame.seq > seq)
            .unwrap_or(state.frames.len());
        state.frames.insert(
            at,
            PendingFrame {
                seq,
                expected: 0,
                truncated: true,
                park: true,
                fires: Vec::new(),
                complete_at: Some(Instant::now()),
            },
        );
    }

    pub fn on_frame_retired(&mut self, lanes: impl IntoIterator<Item = ProcessId>) {
        let now = Instant::now();
        let landed_before = self.last_retire_at.replace(now);
        let mut posted_at: Option<Instant> = None;
        for lane in lanes {
            self.in_flight_lanes.remove(&lane);
            let since = self.in_flight_since.remove(&lane);
            posted_at = posted_at.into_iter().chain(since).min();
            if self.prompts_executing.remove(&lane)
                && let Some(posted) = self.prompt_posted.take()
            {
                self.prompt_span = Some(now.saturating_duration_since(posted));
            }
            if let Some(state) = self.lanes.get_mut(&lane) {
                state.retired_at = Some(now);
                state.posted = state.posted.saturating_sub(1);
            }
        }
        self.last_frame =
            (posted_at.max(landed_before)).map(|from| now.saturating_duration_since(from));
    }

    /// How long a frame is held for guests that compute, the device idle.
    fn quiet_after(&self) -> Duration {
        (self.last_frame.unwrap_or_default()).clamp(QUIET_LEAST, QUIET_MOST)
    }

    fn retire_parks(&mut self) {
        for (lane_id, state) in self.lanes.iter_mut() {
            while state.frames.front().is_some_and(|frame| frame.park) {
                state.frames.pop_front();
                if state.frames.is_empty() {
                    if state.awaited {
                        trace_unawait("park", *lane_id, state.owner);
                    }
                    state.awaited = false;
                    state.parked = true;
                    // Parked by its own guest: it comes back by its own
                    // next submit, never by its owner's unblock or resume.
                    state.own_submit = true;
                }
            }
        }
    }

    pub fn on_bind_enqueued(&mut self, pid: Option<ProcessId>) {
        if let Some(pid) = pid {
            *self.pending_binds.entry(pid).or_default() += 1;
            if !self
                .lanes
                .values()
                .any(|lane| lane.owner == Some(pid) && !lane.frames.is_empty())
            {
                self.staged.insert(pid);
                if self.slotted.contains(&pid) {
                    self.joins_in_flight.insert(pid);
                }
            }
        }
    }

    pub fn preload_free_slots(&mut self, slots: usize) {
        self.pending_slots = slots as u64;
    }

    pub fn on_execution_slot_released(&mut self, pid: ProcessId) {
        self.departing.remove(&pid);
        self.pending_slots += 1;
    }

    pub fn on_execution_slot_consumed(&mut self, pid: ProcessId) {
        if self.arrival_hold && !self.lanes.values().any(|lane| lane.owner == Some(pid)) {
            self.arriving.insert(pid, Instant::now());
        }
        self.pending_slots = self.pending_slots.saturating_sub(1);
        self.admission_queue.retain(|queued| *queued != pid);
        self.slotted.insert(pid);
        if self.staged.contains(&pid) {
            self.joins_in_flight.insert(pid);
        }
    }

    /// A process just started, its instance and its first fire still to
    /// come: under the arrival hold a frame with the device idle waits for
    /// it while that pays ([`Self::arrivals_until`]), so requests arriving together
    /// prefill in one fire rather than the later ones waiting out the
    /// first one's (one frame of prompts goes at a time). The execution
    /// gate's grant says the same where a concurrency limit is set
    /// ([`Self::on_execution_slot_consumed`]); with none, this is the only
    /// word of an arrival.
    pub fn on_process_arrived(&mut self, pid: ProcessId) {
        if self.arrival_hold && !self.lanes.values().any(|lane| lane.owner == Some(pid)) {
            self.arriving.entry(pid).or_insert_with(Instant::now);
        }
    }

    pub fn on_admission_queued(&mut self, pid: ProcessId) {
        if !self.admission_queue.contains(&pid) {
            self.admission_queue.push_back(pid);
        }
    }

    pub fn on_admission_dequeued(&mut self, pid: ProcessId) {
        self.admission_queue.retain(|queued| *queued != pid);
    }

    pub fn on_slotted_terminate(&mut self, pid: ProcessId) {
        if self.slotted.remove(&pid) {
            self.departing.insert(pid);
        }
    }

    /// Until when a frame with the device idle waits for the processes
    /// that arrived and have not fired yet; `None` where it goes now.
    ///
    /// One prompt frame goes at a time: a prompt sealed out of a frame
    /// waits out that frame's pass. So a frame waits for every process
    /// that arrived within a prompt pass (the last one measured,
    /// [`Self::prompt_span`]) and has not sent its prompt yet, and a burst
    /// goes out as one frame. An arrival older than a pass is waited for no
    /// longer: had the frame gone when it arrived, that pass would be over.
    /// With no pass measured, nothing waits.
    fn arrivals_until(&mut self, now: Instant) -> Option<Instant> {
        let span = self.prompt_span?;
        self.arriving
            .retain(|_, at| now.saturating_duration_since(*at) < span);
        self.arriving.values().min().map(|&at| at + span)
    }

    pub fn has_pending_binds(&self) -> bool {
        !self.pending_binds.is_empty()
    }

    pub fn earmarked(&self) -> impl Iterator<Item = ProcessId> + '_ {
        let slots = self.pending_slots as usize + self.departing.len();
        // The queue the execution gate grants from, in the order it grants:
        // arrival, unless a schedule ranks it.
        let mut queue: Vec<ProcessId> = self.admission_queue.iter().copied().collect();
        if let Some(schedule) = crate::policy::schedule::current() {
            queue.sort_by_key(|pid| std::cmp::Reverse(schedule.key(*pid)));
        }
        queue
            .into_iter()
            .filter(|pid| self.staged.contains(pid))
            .take(slots)
    }

    pub fn is_joining(&self) -> bool {
        !self.joins_in_flight.is_empty() || self.earmarked().next().is_some()
    }

    pub fn on_bind_completed(&mut self, pid: Option<ProcessId>) {
        if let Some(pid) = pid
            && let Some(count) = self.pending_binds.get_mut(&pid)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pending_binds.remove(&pid);
            }
        }
    }

    pub fn on_lane_leave(&mut self, lane: ProcessId, owner: Option<ProcessId>, purge_queued: bool) {
        let owner = owner.or_else(|| self.lanes.get(&lane).and_then(|state| state.owner));
        // Its prompt holds no other behind it from here, landed or not.
        self.prompts_executing.remove(&lane);
        // Its order record outlives a close by a park, its fires perhaps
        // out or held for room; it goes with its owner
        // ([`Self::on_process_leave`]), so a close with none known drops it.
        if purge_queued || owner.is_none() {
            self.posted_through.remove(&lane);
        }
        if purge_queued {
            self.lanes.remove(&lane);
            self.truncated_seqs.remove(&lane);
            self.in_flight_lanes.remove(&lane);
        } else {
            self.closed.insert(lane, owner);
            if let Some(state) = self.lanes.get_mut(&lane) {
                if state.awaited {
                    trace_unawait("close", lane, owner);
                }
                state.awaited = false;
                state.parked = true;
                state.own_submit = true;
                self.truncate_incomplete(lane);
                let drained = self
                    .lanes
                    .get(&lane)
                    .is_some_and(|state| state.frames.is_empty());
                if drained {
                    self.lanes.remove(&lane);
                }
            }
        }
        if let Some(owner) = owner {
            self.pending_binds.remove(&owner);
            self.forget_staged(owner);
        }
    }

    pub fn on_process_leave(&mut self, owner: ProcessId) {
        let owned: Vec<ProcessId> = self
            .lanes
            .iter()
            .filter(|(_, lane)| lane.owner == Some(owner))
            .map(|(id, _)| *id)
            .collect();
        for id in owned {
            self.truncated_seqs.remove(&id);
            self.in_flight_lanes.remove(&id);
            self.prompts_executing.remove(&id);
            self.posted_through.remove(&id);
        }
        self.posted_through.remove(&owner);
        self.lanes.retain(|_, lane| lane.owner != Some(owner));
        self.pending_binds.remove(&owner);
        self.suspended.remove(&owner);
        self.guest_waits.remove(&owner);
        self.away.remove(&owner);
        self.blocked.remove(&owner);
        // A lane closed by a park keeps its order record while its fires
        // are out or held ([`Self::on_lane_leave`]): it goes with its owner.
        self.closed.retain(|lane, by| {
            let theirs = *by == Some(owner);
            if theirs {
                self.posted_through.remove(lane);
            }
            !theirs
        });
        self.forget_staged(owner);
    }

    pub fn on_process_suspend(&mut self, owner: ProcessId) {
        self.suspended.insert(owner);
        // A suspended owner's prompt holds no other prompt: its fires are
        // drained or cancelled by the suspension, and whether a landing
        // for them ever reaches here is the suspension's, not the frame's.
        let owned: Vec<ProcessId> = self
            .lanes
            .iter()
            .filter(|(_, lane)| lane.owner == Some(owner))
            .map(|(id, _)| *id)
            .collect();
        for lane in owned {
            self.prompts_executing.remove(&lane);
        }
        self.prompts_executing.remove(&owner);
        self.pending_binds.remove(&owner);
        self.park_owner(owner, "suspend");
    }

    /// `owner` waits on something only the frame's firing frees: its bind
    /// waits for room for its guest state, or its pass waits for a raise of
    /// the activation rung (the room a raise is funded with is freed by the
    /// planner, never by the frame it waits behind). Until it is through
    /// the process submits nothing, so a frame does not wait on its lanes:
    /// they are parked as a suspension's are, and come back with its next
    /// submit ([`Self::record_arrival`]).
    /// For a test of the waits that park an owner: `owner`'s lane fired at
    /// a boundary another lane holds open, its next frame complete; told
    /// it waits, no frame waits on it: its frame rides the seal the other,
    /// still expected, lane completes.
    #[cfg(test)]
    pub(crate) fn parked_owner_frame_goes_at_once(owner: ProcessId) -> bool {
        Self::parked_owner_frame_goes_at_once_by(owner, false)
    }

    /// As [`Self::parked_owner_frame_goes_at_once`], the owner parked by
    /// its suspension (`suspend`: an eviction, its guest between waits)
    /// rather than by a wait of its own.
    #[cfg(test)]
    pub(crate) fn parked_owner_frame_goes_at_once_by(owner: ProcessId, suspend: bool) -> bool {
        let mut policy = Self::new(1, 64, 4096, None);
        let other = ProcessId::new_v4();
        let stamp = |lane, seq| FrameStamp {
            lane,
            seq,
            slot: 0,
            fires: 1,
        };
        policy.on_fire_enqueued(stamp(owner, 0), Some(owner), 1, 1, 1);
        policy.on_fire_enqueued(stamp(other, 0), Some(other), 2, 1, 1);
        let queued: QueuedFireIds = [1, 2].into_iter().collect();
        let now = Instant::now();
        let _ = policy.plan_dispatch(&queued, &HashSet::new(), false, now);
        policy.on_frame_posted([owner, other], now);
        policy.on_frame_retired([owner, other]);
        policy.on_fire_enqueued(stamp(owner, 1), Some(owner), 3, 1, 1);
        let queued: QueuedFireIds = [3].into_iter().collect();
        // The control, with a frame in flight: the other lane's guest
        // computes and is held for (only an idle device seals past it).
        let held = matches!(
            policy.plan_dispatch(&queued, &HashSet::new(), true, now),
            FramePlan::Dispatch(waves) if waves.iter().flatten().any(|&id| id == 3)
        );
        if suspend {
            policy.on_process_suspend(owner);
        } else {
            policy.on_owner_waits(owner);
        }
        // The other lane, still expected, submits: the parked owner's frame
        // rides the seal it completes, one frame of both.
        policy.on_fire_enqueued(stamp(other, 1), Some(other), 4, 1, 1);
        let queued: QueuedFireIds = [3, 4].into_iter().collect();
        let rides = matches!(
            policy.plan_dispatch(&queued, &HashSet::new(), false, now),
            FramePlan::Dispatch(waves)
                if waves.iter().flatten().any(|&id| id == 3)
                    && waves.iter().flatten().any(|&id| id == 4)
        );
        !held && rides
    }

    pub fn on_owner_waits(&mut self, owner: ProcessId) {
        self.blocked.insert(owner);
        self.park_owner(owner, "owner-waits");
    }

    /// Every task of `owner`'s guest waits, one of them on input from
    /// outside the runtime (its client's stream, a timer, an HTTP response)
    /// and none on a fire of its own. Nothing the frame does brings that
    /// input, so no frame waits on its lanes until the guest runs again
    /// ([`Self::on_guest_runs`]); what arrived of an incomplete frame goes
    /// as it stands. A guest that reads its client in one task while
    /// another computes or waits on a pass is not away.
    pub fn on_owner_away(&mut self, owner: ProcessId) {
        self.away.insert(owner);
        let owned: Vec<ProcessId> = (self.lanes.iter())
            .filter(|(_, lane)| lane.owner == Some(owner))
            .map(|(id, _)| *id)
            .collect();
        for lane in owned {
            self.truncate_incomplete(lane);
        }
        // Not joining while it waits: it holds no frame back as one.
        self.forget_staged(owner);
    }

    /// Parks `owner`'s lanes: none is awaited, what arrived of an
    /// incomplete frame goes as it stands.
    fn park_owner(&mut self, owner: ProcessId, cause: &str) {
        let owned: Vec<ProcessId> = self
            .lanes
            .iter()
            .filter(|(_, lane)| lane.owner == Some(owner))
            .map(|(id, _)| *id)
            .collect();
        for lane_id in owned {
            if let Some(lane) = self.lanes.get_mut(&lane_id) {
                if lane.awaited {
                    trace_unawait(cause, lane_id, Some(owner));
                }
                lane.awaited = false;
                lane.parked = true;
            }
            // Kept, drained or not: its owner's return makes it expected
            // again ([`Self::expect_again`]), before its next submit.
            self.truncate_incomplete(lane_id);
        }
        // Not joining while it waits: it holds no frame back as one.
        self.forget_staged(owner);
    }

    /// `owner`'s wait on the planner or a store ended, before control went
    /// back to its guest: its next fires are awaited as before.
    pub fn on_owner_unblocked(&mut self, owner: ProcessId) {
        self.blocked.remove(&owner);
        self.expect_again(owner);
    }

    /// `lane`'s process waits on the output of the fire `completion`
    /// settles, having submitted nothing since: it submits nothing before
    /// that fire's frame lands, so the frames sealed until then go without
    /// it. Its next submit ends the wait ([`Self::record_arrival`]), as the
    /// fire settling does.
    ///
    /// Where its whole guest waits (`suspended`: a read that holds the
    /// guest, or every task of it waiting), its other lanes with nothing
    /// queued wait too: it submits on none of them before something it
    /// waits on lands, so a frame awaiting them would wait on this fire's
    /// own landing (a group of pictures whose last pass is held for the
    /// group's next ones, the guest reading that last pass first). They
    /// wait until the guest runs again ([`Self::on_guest_runs`]) or every
    /// fire it waits on settles. A guest with a task still runnable (one
    /// lane's read among a step's joined passes) may yet submit on them, so
    /// only the waiting lane waits. Another process's lanes are not its to
    /// answer for: they still hold.
    pub fn on_lane_waits(
        &mut self,
        lane: ProcessId,
        completion: WorkItemCompletion,
        suspended: bool,
    ) {
        if completion.is_settled() {
            return;
        }
        let Some(state) = self.lanes.get_mut(&lane) else {
            return;
        };
        hold(&mut state.waits_on, &completion);
        if suspended && let Some(owner) = state.owner {
            hold(self.guest_waits.entry(owner).or_default(), &completion);
        }
    }

    /// `owner`'s guest runs again: what it submits next is its own to say,
    /// so its lanes are waited for again but where each waits on its own.
    pub fn on_guest_runs(&mut self, owner: ProcessId) {
        self.guest_waits.remove(&owner);
        if self.away.remove(&owner) {
            let now = Instant::now();
            for lane in self.lanes.values_mut() {
                if lane.owner == Some(owner) {
                    lane.expected_since = now;
                }
            }
        }
    }

    /// Whether `lane`'s whole guest waits: on a fire not settled
    /// ([`Self::on_lane_waits`]), or on the outside
    /// ([`Self::on_owner_away`]).
    fn guest_waits(&self, lane: &LaneState) -> bool {
        lane.owner.is_some_and(|owner| {
            self.away.contains(&owner)
                || (self.guest_waits.get(&owner)).is_some_and(|fires| unsettled(fires))
        })
    }

    pub fn on_process_resume(&mut self, owner: ProcessId) {
        self.suspended.remove(&owner);
        self.expect_again(owner);
    }

    /// `owner` neither suspended nor blocked now: its parked lanes are
    /// expected again, its next submit coming. Forgotten until that submit,
    /// a frame sealed at another's park went without them, and batches
    /// split at every block.
    fn expect_again(&mut self, owner: ProcessId) {
        if self.suspended.contains(&owner) || self.blocked.contains(&owner) {
            return;
        }
        for lane in self.lanes.values_mut() {
            if lane.owner == Some(owner) && lane.parked && !lane.own_submit {
                lane.parked = false;
                lane.awaited = true;
                lane.expected_since = Instant::now();
            }
        }
    }

    fn truncate_incomplete(&mut self, lane_id: ProcessId) {
        let Some(lane) = self.lanes.get_mut(&lane_id) else {
            return;
        };
        let mut cut = None;
        for frame in &mut lane.frames {
            if frame.is_complete() {
                continue;
            }
            frame.expected = frame.fires.len() as u32;
            frame.truncated = true;
            cut = Some(frame.seq);
        }
        if let Some(seq) = cut {
            self.truncated_seqs.insert(lane_id, seq);
        }
    }

    fn forget_staged(&mut self, pid: ProcessId) {
        self.arriving.remove(&pid);
        self.staged.remove(&pid);
        self.joins_in_flight.remove(&pid);
        self.in_flight_since.remove(&pid);
    }

    pub fn has_queued_frames(&self) -> bool {
        self.lanes.values().any(|lane| !lane.frames.is_empty())
    }

    pub fn debug_summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!(
            "frame k={} lanes={} awaited={} sealed={} \
pending_binds={} staged={} joins_in_flight={} departing={} suspended={} \
blocked={} away={} pending_slots={} quiet_after={:?}",
            self.k,
            self.lanes.len(),
            self.lanes.values().filter(|lane| lane.awaited).count(),
            self.sealed.len(),
            self.pending_binds.values().sum::<usize>(),
            self.staged.len(),
            self.joins_in_flight.len(),
            self.departing.len(),
            self.suspended.len(),
            self.blocked.len(),
            self.away.len(),
            self.pending_slots,
            self.quiet_after(),
        );
        let _ = write!(
            out,
            "\n  pending_bind_pids=[{}]",
            self.pending_binds
                .keys()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        for (pid, lane) in &self.lanes {
            let front_complete = lane.frames.front().is_some_and(PendingFrame::is_complete);
            let owes = self.in_flight_lanes.contains(pid)
                || lane
                    .owner
                    .is_some_and(|owner| self.pending_binds.contains_key(&owner));
            // What the lane waits on, named: its own fire or bind, its guest
            // computing, or sealed past once its guest had gone quiet (it
            // rejoins with its next submit).
            let waits = if self.sealed_past.contains(pid) {
                "sealed past: its guest went quiet with the device idle; rejoins with its next submit"
            } else if !lane.awaited || front_complete {
                "nothing"
            } else if self.in_flight_lanes.contains(pid) {
                "its fire in flight"
            } else if owes {
                "its bind"
            } else if lane.owner.is_some_and(|owner| self.away.contains(&owner)) {
                "input from outside: no frame waits on it"
            } else if !lane.frames.is_empty() {
                "the rest of its frame's fires"
            } else {
                "its guest computing"
            };
            let _ = write!(
                out,
                "\n  lane {pid}: owner={:?} awaited={} queued_frames={} front_complete={front_complete} \
                 owner_suspended={} owner_blocked={} expected={} waits={waits}",
                lane.owner,
                lane.awaited,
                lane.frames.len(),
                lane.owner
                    .is_some_and(|owner| self.suspended.contains(&owner)),
                lane.owner
                    .is_some_and(|owner| self.blocked.contains(&owner)),
                lane.awaited && !lane.parked,
            );
        }
        for (index, frame) in self.sealed.iter().enumerate() {
            let _ = write!(
                out,
                "\n  sealed[{index}]: waves={} fires={} members={}",
                frame.waves.len(),
                frame.waves.iter().map(Vec::len).sum::<usize>(),
                frame.members.len(),
            );
        }
        out
    }
}

mod seal;

#[cfg(test)]
mod tests;
