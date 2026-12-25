#[cfg(test)]
mod channel_tests;

use crate::rt::Instant;
use std::collections::HashMap;
use std::sync::Arc;

use ::engine::ChannelRegistration;

use crate::engine::{
    BoundInstance, ChannelJoin, EngineBox, RegisteredChannel, SubmissionCompletion,
};
use crate::scheduler::ProcessId;
use anyhow::{Result, anyhow};

use super::stats::SchedulerStats;
use crate::store::kv::page_table::PhysicalKvPageId;
use crate::store::registry::with_kv_lock;
use crate::store::roles::Pump;
use crate::store::vm::GuestItem;

use super::worker::{BindRespond, HostKvOp, PoolOp, PreLaunchCopy, QueuedItem};

/// How a refusal reads where the VM flush found the device short of room
/// before the frame's first step: its steps came back with it.
const VM_FLUSH_SHORT: &str = "vm memory flush: ";

/// How a refusal reads where the lane sent a frame back unfired behind a
/// fire of its pipeline or of one of its kv sets sent back before
/// ([`LaunchRefusal::behind`] names the fires it holds back): no room
/// was asked for.
pub(super) const BEHIND_SENT_BACK: &str = "behind a fire sent back: ";

/// What orders a fire behind another: its pipeline (a pipeline's fires
/// read what its earlier ones write, a step's latents the step before, kv
/// set or none), and each kv set its lanes name (a set is fired on by more
/// than one pipeline of a process: the next one reads the pages a closed
/// one's fires still out write).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Order {
    Pipeline(crate::scheduler::ProcessId),
    Set(crate::store::kv::page_table::WorkingSetId),
}

/// A frame's fire by what orders it: the key, the fire's logical id (one
/// counter over every pipeline, so ids order fires of a set across them)
/// and its completion.
type OrderFire = (Order, u64, crate::engine::WorkItemCompletion);

fn fires_by_order(frame: &crate::engine::FrameFire) -> Vec<OrderFire> {
    let mut fires = Vec::new();
    for step in &frame.steps {
        for (member, (&(id, _), completion)) in
            step.fire_stamps.iter().zip(&step.completions).enumerate()
        {
            if let Some(Some(pipeline)) = step.pipelines.get(member) {
                fires.push((Order::Pipeline(*pipeline), id, completion.clone()));
            }
            let (Some(&from), Some(&to)) = (
                step.member_lanes.get(member),
                step.member_lanes.get(member + 1),
            ) else {
                continue;
            };
            let mut sets = Vec::new();
            for lane in from..to {
                if let Some(Some(set)) = step.lane_sets.get(lane as usize)
                    && !sets.contains(set)
                {
                    sets.push(*set);
                }
            }
            for set in sets {
                fires.push((Order::Set(set), id, completion.clone()));
            }
        }
    }
    fires
}

/// The pipelines and kv sets with fires sent back unfired, each with those
/// fires: a fire fires only once none earlier of its pipeline or of any of
/// its sets is out, so a frame carrying a later one is refused unfired
/// before any flush, and is held behind them in its order
/// ([`crate::scheduler::frame`]'s `admit_post`). Every fire of a frame sent
/// back is kept, the ones sent back behind another among them, so a fire
/// that comes fresh while the earlier ones are still on their way back
/// waits too. A fire leaves once it fires, or ends another way (failed,
/// cancelled: its pipeline is let go with it). Fires of other pipelines on
/// other sets pass. A fire without a pipeline (no pipeline's order holds
/// it) is ordered by its sets alone.
#[derive(Default)]
struct RefusedForRoom {
    out: HashMap<Order, std::collections::BTreeMap<u64, crate::engine::WorkItemCompletion>>,
}

impl RefusedForRoom {
    /// Why a frame carrying `fires` goes behind fires sent back, if it
    /// does, and the fires of it that do (a later fire of a pipeline or a
    /// set with one out): every fire of the frame is sent back, and kept
    /// with them, so the next fire of another of its pipelines or sets,
    /// already with the lane, waits behind it too.
    fn behind(&mut self, fires: &[OrderFire]) -> Option<(String, Vec<u64>)> {
        self.out.retain(|_, out| {
            out.retain(|_, completion| !completion.is_settled());
            !out.is_empty()
        });
        let first_of = |key| Some(*self.out.get(key)?.first_key_value()?.0);
        let mut fenced: Vec<(u64, u64)> = fires
            .iter()
            .filter_map(|(key, id, _)| {
                let first = first_of(key)?;
                (*id > first).then_some((*id, first))
            })
            .collect();
        let &(id, first) = fenced.first()?;
        let why = format!("{BEHIND_SENT_BACK}fire {id} goes behind fire {first}");
        fenced.sort_unstable();
        fenced.dedup_by_key(|(id, _)| *id);
        self.refused(fires.to_vec());
        Some((why, fenced.into_iter().map(|(id, _)| id).collect()))
    }

    fn refused(&mut self, fires: Vec<OrderFire>) {
        for (key, id, completion) in fires {
            self.out.entry(key).or_default().insert(id, completion);
        }
    }

    /// What a frame's answer leaves of `fires`: fired, they go; sent back
    /// unfired, before any step ran (refused room at the flush, or by the
    /// engine for where state lies), they are kept, to go again first.
    fn answered(&mut self, fires: Vec<OrderFire>, result: &LaunchResult) {
        match result {
            Ok(_) => self.fired(&fires),
            Err(refusal) if !refusal.unfired.is_empty() => self.refused(fires),
            Err(_) => {}
        }
    }

    fn fired(&mut self, fires: &[OrderFire]) {
        for (key, id, _) in fires {
            if let Some(out) = self.out.get_mut(key) {
                out.remove(id);
                if out.is_empty() {
                    self.out.remove(key);
                }
            }
        }
    }
}

pub(super) type LaunchResult = std::result::Result<SubmissionCompletion, LaunchRefusal>;

/// A launch the lane did not fire: why, and, where the engine refused it
/// for where state lies (`engine::Error::Placement`), the logical chunks
/// it named: nothing was read or written, the runtime moves that state and
/// fires the launch again, failing no lane. Its steps then come back in
/// `unfired`, each holding the lanes its fires were built with: a fire is
/// fired again by them, never by the request its lanes were moved out of.
pub(super) struct LaunchRefusal {
    pub(super) message: String,
    pub(super) placement: Vec<u32>,
    pub(super) unfired: Vec<crate::engine::StepFire>,
    /// Sent back behind fires of their kv sets sent back before
    /// ([`BEHIND_SENT_BACK`]), the logical ids of the fires that wait
    /// behind them; the frame's other fires go again at once.
    pub(super) behind: Vec<u64>,
}

impl std::fmt::Debug for LaunchRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaunchRefusal")
            .field("message", &self.message)
            .field("placement", &self.placement)
            .field("unfired", &self.unfired.len())
            .finish()
    }
}

impl std::fmt::Display for LaunchRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::ops::Deref for LaunchRefusal {
    type Target = str;

    fn deref(&self) -> &str {
        &self.message
    }
}

impl From<String> for LaunchRefusal {
    fn from(message: String) -> Self {
        Self {
            message,
            placement: Vec::new(),
            unfired: Vec::new(),
            behind: Vec::new(),
        }
    }
}

type LaunchReplyTx = tokio::sync::oneshot::Sender<LaunchResult>;

pub(super) type LaunchReplyRx = tokio::sync::oneshot::Receiver<LaunchResult>;

type ControlReplyTx = tokio::sync::oneshot::Sender<LaneCommit>;

pub(super) type ControlReplyRx = tokio::sync::oneshot::Receiver<LaneCommit>;

#[derive(Clone, Copy)]
enum LaneWork {
    Launch,
    Prefill,
    Control,
}

struct LaneCharge<'a> {
    stats: &'a SchedulerStats,
    began: Instant,
    work: Option<LaneWork>,
}

impl Drop for LaneCharge<'_> {
    fn drop(&mut self) {
        let Some(work) = self.work else {
            return;
        };
        use std::sync::atomic::Ordering::Relaxed;
        let us = self.began.elapsed().as_micros() as u64;
        let q = &self.stats.fire.quorum;
        match work {
            LaneWork::Control => {
                q.lane_control_us.fetch_add(us, Relaxed);
                q.lane_control_n.fetch_add(1, Relaxed);
                q.lane_control_max_us.fetch_max(us, Relaxed);
            }
            LaneWork::Prefill => {
                q.lane_prefill_us.fetch_add(us, Relaxed);
                q.lane_prefill_n.fetch_add(1, Relaxed);
            }
            LaneWork::Launch => {
                q.lane_launch_us.fetch_add(us, Relaxed);
                q.lane_launch_n.fetch_add(1, Relaxed);
            }
        }
    }
}

enum LaneRequest {
    Launch {
        submission: crate::engine::FrameFire,
        prefill: bool,
        reply: LaunchReplyTx,
    },
    Control {
        item: Box<QueuedItem>,
        reply: ControlReplyTx,
    },
    Shutdown {
        response: crate::rt::channel::Sender<(Option<EngineBox>, ChannelJoin)>,
    },
    Landed {
        frame: ::engine::FrameId,
        step: u32,
        outcome: ::engine::StepOutcome,
    },
    /// Turns an idle lane so it takes up what its engine measures behind
    /// serving ([`open_behind`]): nothing else.
    Behind,
}

pub(super) enum LaneCommit {
    None,
    BindInstance {
        pipeline_id: Option<ProcessId>,
        bound: BoundInstance,
        respond: BindRespond,
    },
    BindFinished {
        pipeline_id: Option<ProcessId>,
        /// The bind found no room for its guest state and registered
        /// nothing: its process waits for room
        /// ([`crate::store::roles::bind_when_resident`]), off the frame.
        waits: bool,
    },
    CloseInstance {
        id: ::engine::InstanceId,
    },
    AsyncControl {
        result: std::result::Result<SubmissionCompletion, String>,
    },
}

/// The lanes a frame settled inside `submit` faulted, step by step, as its
/// engine told them before `submit` returned.
type InlineFaults = Arc<std::sync::Mutex<Vec<(usize, Vec<::engine::LaneFault>)>>>;

const LANE_PANICKED: &str = "the engine lane panicked serving this request";
const NO_BACKEND: &str = "engine has no backend installed";

impl LaneCommit {
    fn refused(message: impl Into<String>) -> Self {
        Self::AsyncControl {
            result: Err(message.into()),
        }
    }
}

/// The instance and channel slots of engine `engine_idx`'s pool, where it
/// states their shapes (the serving model's stores, model 0).
/// A step on its way through the engine: the instances it attaches, and
/// what they name in the roles, read until it lands
/// ([`crate::store::roles::Roles::reading`]).
/// A fired step's attachments and what they name in the roles, until its
/// landing takes them (`None` once landed: steps land in any order).
type LandingReads = Option<(Vec<::engine::InstanceId>, Vec<crate::store::roles::Owner>)>;

/// A lane's queues: frames to fire, controls, and the landings of the
/// steps it fired.
struct Queues {
    launch: crate::rt::channel::Receiver<LaneRequest>,
    control: crate::rt::channel::Receiver<LaneRequest>,
    landed: crate::rt::channel::Receiver<LaneRequest>,
}

/// A step the engine told landed, off its submit ([`LaneRequest::Landed`]).
struct Landing {
    frame: ::engine::FrameId,
    step: u32,
    outcome: ::engine::StepOutcome,
}

/// Takes step `step` of `frame`'s reads at its landing, and the frame's
/// entry once every step of it has landed, in whatever order they land.
fn take_landing(
    landed: &mut HashMap<::engine::FrameId, Vec<LandingReads>>,
    frame: ::engine::FrameId,
    step: usize,
) -> LandingReads {
    let steps = landed.get_mut(&frame)?;
    let taken = steps.get_mut(step).and_then(Option::take);
    if steps.iter().all(Option::is_none) {
        landed.remove(&frame);
    }
    taken
}

/// Closes instance `id`'s books on the lane once the engine answered its
/// close (`closed`, the standing guest bytes it states after): its channels
/// unbound, its role items closed (its slots go back once no step on its
/// way names them, and a pair, channel or adapter it shares is held by it
/// no more), and the pool told. A close the engine refused (an instance a
/// failed fire left unusable) is closed all the same: in the engine's eyes
/// no fire of it can run again. Kept, a failed process's items would stay
/// on the device and in its pair for good (pairs of dead processes on the
/// device and the host, a bind short with most chunks free).
pub(crate) fn close_books(
    id: ::engine::InstanceId,
    closed: anyhow::Result<u64>,
    channels: &mut crate::engine::channel::ChannelJoin,
    roles: Option<&crate::store::roles::RolesHandle>,
    shared: Option<&crate::store::shared::Shared>,
) {
    let standing = match closed {
        Ok(standing) => Some(standing),
        Err(err) => {
            tracing::warn!(
                instance_id = id.0,
                ?err,
                "scheduler close_instance failed; its slots go back all the same"
            );
            None
        }
    };
    channels.unbind(id);
    if let Some(roles) = roles {
        roles.lock().unwrap().close_instance(id);
    }
    if let Some(shared) = shared {
        let mut pool = shared.lock().unwrap();
        pool.instance_closed(id);
        if let Some(standing) = standing {
            pool.standing_stated(standing);
        }
    }
}

fn roles_of(engine_idx: usize) -> Option<crate::store::roles::RolesHandle> {
    crate::store::registry::try_get(0, engine_idx).and_then(|stores| stores.roles)
}

/// Notes the frame engine `engine` is handed (the process's `fire`th), for
/// the watch of a worker that dies in it to log ([`daemon::watch`]).
#[cfg(not(target_arch = "wasm32"))]
fn note_fire(engine: usize, fire: u64, frame: &::engine::fire::FrameSubmission) {
    if !daemon::watch::watched() {
        return;
    }
    let mut instances = [0u64; 32];
    let mut held = 0;
    for att in frame.steps.iter().flat_map(|step| &step.attachments) {
        if !instances[..held].contains(&att.instance.0) && held < instances.len() {
            instances[held] = att.instance.0;
            held += 1;
        }
    }
    daemon::watch::note_fire(&daemon::watch::Fire {
        engine: engine as u64,
        fire,
        steps: frame.steps.len() as u64,
        rows: u64::from(frame.rows()),
        lanes: frame.steps.iter().map(|step| step.lanes.len() as u64).sum(),
        instances: &instances[..held],
    });
}

/// A tab's engine has no process watching it, so nothing notes its fires.
#[cfg(target_arch = "wasm32")]
fn note_fire(_engine: usize, _fire: u64, _frame: &::engine::fire::FrameSubmission) {}

/// With `PIE_CHECK_SLOT_REFS` set, a fire whose lanes name a slot of the
/// engine's shared pool that is not handed out (its chunk not open for the
/// shape, or the slot free in it) is refused, saying which: a page table
/// entry the engine would read or write through unassigned memory.
/// A step of `frame` wider than the rung the engine holds, `held` rows
/// ([`crate::store::shared::engine_rows`]): its token rows or its lanes
/// past them. The engine lays a fire's inputs for the rung it was told, so
/// such a step would run its tables past their regions; it is refused by
/// name before the engine stages anything.
fn past_rung(held: u32, frame: &crate::engine::FrameFire) -> Option<String> {
    frame.steps.iter().enumerate().find_map(|(at, step)| {
        let rows = step.submission.rows();
        let lanes = u32::try_from(step.submission.lanes.len()).unwrap_or(u32::MAX);
        (rows > held || lanes > held).then(|| {
            format!(
                "step {at} of a fire takes {rows} token rows over {lanes} lanes, past the \
                 {held} rows of the activation rung the engine holds: no step wider than the \
                 rung the engine was told reaches it"
            )
        })
    })
}

fn unassigned_ref(engine_idx: usize, frame: &crate::engine::FrameFire) -> Option<String> {
    // In a debug build: a stale request (built before its stores let its
    // slots go, fired after) is named at its source, whatever the path.
    // Ownership exact: a slot the pool holds for another owner (its chunk
    // reused by another shape, or the page another set's) is as stale as a
    // free one.
    if !cfg!(debug_assertions) {
        return None;
    }
    unassigned_ref_of(&crate::store::registry::try_get(0, engine_idx)?, frame)
}

/// [`unassigned_ref`] against `stores`.
pub(crate) fn unassigned_ref_of(
    stores: &crate::store::registry::Stores,
    frame: &crate::engine::FrameFire,
) -> Option<String> {
    let shared = stores.shared.clone()?;
    let list = shared.lock().unwrap().list().map(|list| list.id);
    // Read off the pool's lock: the kv store and the roles take it
    // themselves. Each lane's set's pages as its table stands now, and the
    // pool slot ref each kv page a lane names holds (a page id is not one).
    let (sets, credits) = with_kv_lock(&stores.kv, "slot-ref-check", |kv| {
        let sets: HashMap<_, _> = frame
            .steps
            .iter()
            .flat_map(|step| step.lane_sets.iter().flatten().copied())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .map(|ws| (ws, kv.device_refs_of(ws)))
            .collect();
        let credits: HashMap<_, _> = frame
            .steps
            .iter()
            .flat_map(|step| &step.submission.lanes)
            .flat_map(|lane| kv_refs(lane, list))
            .map(|page| (page, kv.credit_ref(PhysicalKvPageId(page))))
            .collect();
        (sets, credits)
    });
    let instance_slots = |id: ::engine::InstanceId| {
        stores
            .roles
            .as_ref()
            .map(|roles| roles.lock().unwrap().fire_slots_of(id))
            .unwrap_or_default()
    };
    let named: Vec<
        Vec<
            Vec<(
                String,
                crate::store::slots::ShapeId,
                crate::store::slots::Slot,
            )>,
        >,
    > = frame
        .steps
        .iter()
        .map(|step| {
            let mut seen = std::collections::BTreeSet::new();
            step.instances
                .iter()
                .map(|&id| {
                    if seen.insert(id) {
                        instance_slots(id)
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        })
        .collect();
    let rs = stores.rs.lock().unwrap();
    let pool = shared.lock().unwrap();
    frame.steps.iter().enumerate().find_map(|(at, step)| {
        // The fire a lane is of: its logical id and how long ago its
        // request was handed to the scheduler.
        let fire_of = |lane: usize| {
            let member = step
                .member_lanes
                .windows(2)
                .position(|span| (span[0] as usize..span[1] as usize).contains(&lane));
            match member.and_then(|member| step.fire_stamps.get(member)) {
                Some(&(id, queued)) => format!("fire {id}, handed to the scheduler {:?} ago", queued.elapsed()),
                None => "fire unknown".to_string(),
            }
        };
        let lane_fault = step.submission.lanes.iter().enumerate().find_map(|(lane_at, lane)| {
            let instance = step.instances.get(lane_at);
            let set = step.lane_sets.get(lane_at).copied().flatten();
            let fixed: Vec<(::engine::chunk::ShapeId, Vec<u32>)> = lane
                .record
                .pieces()
                .iter()
                .map(|(shape, pairs)| (*shape, pairs.iter().flatten().copied().collect()))
                .collect();
            let credit = |shape, id| match Some(shape) {
                at if at == list => credits[&id],
                at if at == pool.window_buffer().map(|shape| shape.id) => rs.window_credit(id),
                _ => Some(id),
            };
            let tables = lane.tables.iter().flat_map(|(shape, refs)| refs.iter().map(move |&id| (*shape, id)));
            let reserve = list.into_iter().flat_map(|list| lane.reserve.iter().map(move |&page| (list, page)));
            let unlent = tables.chain(reserve).find(|&(shape, id)| {
                credit(shape, id).is_none_or(|credit| pool.unassigned(&[(shape, vec![credit])]).is_some())
            });
            let held = [
                ("its tables or reserve", unlent),
                ("its record", pool.unassigned(&fixed)),
            ]
            .into_iter()
            .find_map(|(what, found)| found.map(|found| (what, found, "which the pool has not handed out to its shape")));
            if !lane.reserve.is_empty() {
                tracing::debug!(
                    lane = lane_at,
                    ?instance,
                    ?set,
                    reserve = lane.reserve.len(),
                    first = ?lane.reserve.iter().take(8).collect::<Vec<_>>(),
                    "a beam lane at the engine's door: its stamping set and reserve"
                );
            }
            // A lane whose set's table does not resolve now (its pages below,
            // or the set gone) names pages its set no longer holds there: it
            // does not fire (skipped, the check was passed by a fire whose
            // set had been suspended since its stamp).
            if let Some(ws) = set
                && sets.get(&ws).is_some_and(Option::is_none)
            {
                return Some(format!(
                    "step {at}'s lane {lane_at} (instance {instance:?}, set {ws:?}, {}) names its \
                     set's pages, and its set's table does not resolve now (its pages below or \
                     the set released): a request built before its set moved",
                    fire_of(lane_at)
                ));
            }
            // Its kv refs (its list's translation or pages, its reserve) are
            // pages its own set holds now, not merely someone's.
            let owned = || {
                let pages = sets.get(&set?)?.as_ref()?;
                kv_refs(lane, list)
                    .find(|slot_ref| !pages.contains(slot_ref))
                    .map(|slot_ref| ("its kv list or reserve", (list.unwrap_or_default(), slot_ref), "which its set's table no longer holds"))
            };
            let (what, (shape, slot_ref), why) = held.or_else(owned)?;
            Some(format!(
                "step {at}'s lane {lane_at} (instance {instance:?}, set {set:?}, {}) names slot ref \
                 {slot_ref} of shape {shape:?} in {what}, {why}: a request built before its \
                 stores let the slot go",
                fire_of(lane_at)
            ))
        });
        lane_fault.or_else(|| {
            named.get(at)?.iter().flatten().find_map(|(what, shape, slot)| {
                (!pool.pool().is_held(*shape, *slot)).then(|| {
                    format!(
                        "step {at} binds {what} on slot {slot:?}, which the pool does not hold for \
                         its shape: an instance's part named past its release"
                    )
                })
            })
        })
    })
}

/// The kv page ids `lane` names: its kv list table's and its reserve's.
fn kv_refs(
    lane: &::engine::Lane,
    list: Option<::engine::chunk::ShapeId>,
) -> impl Iterator<Item = u32> + '_ {
    lane.tables
        .iter()
        .filter(move |(shape, _)| Some(*shape) == list)
        .flat_map(|(_, refs)| refs)
        .chain(&lane.reserve)
        .copied()
}

/// Fails the fires of `steps[at]` whose lanes the engine `refused`, each
/// by its first such lane's reason, and every later fire of their
/// instances, which reads what they would have left; and takes them out of
/// `rest` (the submissions of `steps[at..]`, which never ran), dropping a
/// step left with no lane. What stays of `rest` goes to the engine again:
/// nothing of it ran, so nothing of it is lost or run twice.
fn refuse_lanes(
    steps: &mut Vec<crate::engine::StepFire>,
    at: usize,
    mut rest: Vec<::engine::Step>,
    refused: &[::engine::LaneFault],
) -> std::result::Result<Vec<::engine::Step>, String> {
    use crate::engine::completion;

    let named = || {
        refused
            .iter()
            .map(|fault| format!("lane {}: {}", fault.lane, fault.reason))
            .collect::<Vec<_>>()
            .join("; ")
    };
    if rest.len() != steps.len().saturating_sub(at) || rest.is_empty() {
        return Err(format!(
            "the engine refused lanes of a step past the frame's end: {}",
            named()
        ));
    }
    let mut gone: Vec<(::engine::InstanceId, String)> = Vec::new();
    for (offset, step) in rest.iter_mut().enumerate() {
        let fire = &mut steps[at + offset];
        let members = fire.member_lanes.len().saturating_sub(1);
        let mut why: Vec<Option<String>> = vec![None; members];
        for (member, slot) in why.iter_mut().enumerate() {
            let lanes = fire.member_lanes[member]..fire.member_lanes[member + 1];
            let instance = fire.instances.get(lanes.start as usize).copied();
            if offset == 0
                && let Some(fault) = refused.iter().find(|fault| lanes.contains(&fault.lane))
            {
                *slot = Some(format!(
                    "engine: lane {} refused: {}",
                    fault.lane, fault.reason
                ));
            } else if let Some((_, reason)) = gone
                .iter()
                .find(|(gone, _)| instance.is_some_and(|instance| instance == *gone))
            {
                *slot = Some(format!(
                    "an earlier fire of this instance in its frame was refused: {reason}"
                ));
            }
        }
        if offset == 0 && why.iter().all(Option::is_none) {
            return Err(format!(
                "the engine refused lanes no fire of the step holds: {}",
                named()
            ));
        }
        for (member, reason) in why.iter().enumerate() {
            let Some(reason) = reason else { continue };
            let start = fire.member_lanes[member] as usize;
            if let Some(&instance) = fire.instances.get(start)
                && !gone.iter().any(|(gone, _)| *gone == instance)
            {
                gone.push((instance, reason.clone()));
            }
            tracing::warn!(%reason, "a fire's lanes were refused; it fails alone");
            if let Some(cell) = fire.terminal_cells.get(member) {
                completion::settle(
                    std::slice::from_ref(cell),
                    completion::TERMINAL_OUTCOME_FAILED,
                );
            }
            if let Some(completion) = fire.completions.get(member) {
                completion.reject_unsubmitted(reason.clone());
            }
        }
        strip_members(fire, step, &why);
        // Its members stripped, the step is of the stated shape its kept
        // lanes make: stated again, a gap a runtime bug named.
        if !step.lanes.is_empty() && why.iter().any(Option::is_some) {
            step.shape = match crate::scheduler::batch::restated_shape(fire.shapes, &step.lanes) {
                Ok(shape) => shape,
                Err(gap) => {
                    debug_assert!(false, "a step stripped of refused members is {gap}");
                    return Err(format!(
                        "a step stripped of refused members is {gap} (a runtime bug)"
                    ));
                }
            };
        }
    }
    let mut kept = Vec::with_capacity(rest.len());
    let mut index = at;
    for step in rest {
        if step.lanes.is_empty() {
            steps.remove(index);
        } else {
            kept.push(step);
            index += 1;
        }
    }
    Ok(kept)
}

/// Takes the members `drop` marks out of a step: their lanes, their cells
/// and completions, their attachments and media, every lane index after
/// them renumbered, and the lane groups left packed in order.
fn strip_members(
    fire: &mut crate::engine::StepFire,
    step: &mut ::engine::Step,
    drop: &[Option<String>],
) {
    if drop.iter().all(Option::is_none) {
        return;
    }
    let lanes = step.lanes.len();
    // Each old lane's new index, `None` where it goes.
    let mut to: Vec<Option<u32>> = vec![None; lanes];
    let mut member_lanes = vec![0u32];
    let mut next = 0u32;
    for (member, dropped) in drop.iter().enumerate() {
        let span = fire.member_lanes[member] as usize..fire.member_lanes[member + 1] as usize;
        if dropped.is_none() {
            for lane in span {
                if let Some(slot) = to.get_mut(lane) {
                    *slot = Some(next);
                    next += 1;
                }
            }
            member_lanes.push(next);
        }
    }
    let keep = |lane: u32| to.get(lane as usize).copied().flatten();
    let mut kept_lanes = Vec::with_capacity(next as usize);
    let mut instances = Vec::with_capacity(next as usize);
    for (lane, moved) in std::mem::take(&mut step.lanes).into_iter().enumerate() {
        if to[lane].is_some() {
            kept_lanes.push(moved);
            instances.extend(fire.instances.get(lane).copied());
        }
    }
    // A pass's group id is unique in its step: the kept ones, packed.
    let mut ids: Vec<u32> = kept_lanes.iter().filter_map(|lane| lane.group).collect();
    ids.sort_unstable();
    ids.dedup();
    for lane in &mut kept_lanes {
        lane.group = lane
            .group
            .and_then(|id| ids.binary_search(&id).ok())
            .map(|at| u32::try_from(at).unwrap_or(u32::MAX));
    }
    step.lanes = kept_lanes;
    step.attachments
        .retain_mut(|attachment| match keep(attachment.lane) {
            Some(lane) => {
                attachment.lane = lane;
                true
            }
            None => false,
        });
    step.media.retain_mut(|media| match keep(media.lane) {
        Some(lane) => {
            media.lane = lane;
            true
        }
        None => false,
    });
    step.voxels.retain_mut(|voxels| match keep(voxels.lane) {
        Some(lane) => {
            voxels.lane = lane;
            true
        }
        None => false,
    });
    let mut member = 0;
    fire.terminal_cells.retain(|_| {
        let kept = drop.get(member).is_none_or(Option::is_none);
        member += 1;
        kept
    });
    let mut member = 0;
    fire.completions.retain(|_| {
        let kept = drop.get(member).is_none_or(Option::is_none);
        member += 1;
        kept
    });
    fire.member_lanes = member_lanes;
    fire.instances = instances;
}

/// What each engine's lane is in now, and since when: a stall dump names
/// the call a lane is held in (its controls posted and unanswered behind
/// it), never only that they are unanswered.
static LANE_NOW: std::sync::Mutex<
    std::collections::BTreeMap<usize, (std::borrow::Cow<'static, str>, Instant)>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The call engine `engine`'s lane is in, said.
pub(super) fn lane_now(engine: usize) -> String {
    match LANE_NOW.lock().unwrap().get(&engine) {
        Some((what, since)) => format!("lane: in {what} for {:?}", since.elapsed()),
        None => "lane: waiting for work".to_string(),
    }
}

/// The lane is in `what` until this drops.
struct InCall(usize);

impl InCall {
    fn new(engine: usize, what: std::borrow::Cow<'static, str>) -> Self {
        LANE_NOW
            .lock()
            .unwrap()
            .insert(engine, (what, Instant::now()));
        Self(engine)
    }
}

impl Drop for InCall {
    fn drop(&mut self) {
        LANE_NOW.lock().unwrap().remove(&self.0);
    }
}

/// A control item's call, said.
fn control_call(item: &QueuedItem) -> std::borrow::Cow<'static, str> {
    match item {
        QueuedItem::CopyTracked { plan, .. } | QueuedItem::PreLaunchCopy { plan, .. } => {
            format!("{} ({})", plan.label(), plan.describe()).into()
        }
        QueuedItem::Pool { op, .. } => format!("a pool op {}", op.name()).into(),
        _ => "a control".into(),
    }
}

fn backend(engine: &mut Option<EngineBox>) -> Result<&mut EngineBox> {
    engine.as_mut().ok_or_else(|| anyhow!(NO_BACKEND))
}

fn fail_request(request: LaneRequest, why: &str) {
    match request {
        LaneRequest::Launch { reply, .. } => {
            let _ = reply.send(Err(why.to_string().into()));
        }
        LaneRequest::Control { item, reply } => {
            match &*item {
                QueuedItem::PreLaunchCopy {
                    logical_completion, ..
                } => logical_completion.reject_unsubmitted(why),
                QueuedItem::CopyTracked { completion, .. } => {
                    completion.resolve(&Err(anyhow!("{why}")));
                }
                _ => {}
            }
            let commit = Lane::commit_on_failure(&item, why);
            match *item {
                QueuedItem::HostKv { response, .. } => {
                    let _ = response.send(Err(anyhow!("{why}")));
                }
                QueuedItem::Pool { response, .. } => {
                    let _ = response.send(Err(anyhow!("{why}")));
                }
                QueuedItem::PrepareProgram { response, .. } => {
                    let _ = response.send(Err(anyhow!("{why}")));
                }
                QueuedItem::FinishProgram { response, .. } => {
                    let _ = response.send(Err(anyhow!("{why}")));
                }
                QueuedItem::FireFacts { response, .. } => {
                    let _ = response.send(Err(anyhow!("{why}")));
                }
                _ => {}
            }
            let _ = reply.send(commit);
        }
        LaneRequest::Shutdown { .. } | LaneRequest::Landed { .. } | LaneRequest::Behind => {}
    }
}

/// The times an engine lane found nothing queued, nothing of its own in
/// flight and its scheduler parked since it last settled fires, and slept
/// on its queues until something came.
pub(crate) static LANE_SLEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The requests an engine lane found waiting at once after a slice of what
/// its engine measures behind serving (`Engine::measure_behind`): each
/// arrived while the slice ran, and waited at most its length.
pub(crate) static BEHIND_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every lane's submissions to its engine, all engines together: a point an
/// engine times behind serving that sees it move ran beside other work.
static SUBMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the runtime is ready: measuring behind serving runs only after
/// (nothing of it lengthens a boot, or lies beside the host cover's warm
/// runs).
static BEHIND_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a lane said its behind work waits for a live process.
static BEHIND_SAID_LIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Every lane turned once ([`LaneRequest::Behind`]) once the runtime is
/// ready: where the last live process's pipeline parked or closed, so a lane
/// asleep since takes up its engine's behind work without waiting for a
/// request. Nothing before ready.
pub(crate) fn turn_behind() {
    if !BEHIND_OPEN.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if let Ok(mut lanes) = LANES.try_lock() {
        lanes.retain(|lane| lane.send(LaneRequest::Behind).is_ok());
    }
}

/// The served steps' recent times, ns (each frame's submit to its first
/// step's landing, or the submit itself where the engine settles inside
/// it): the grace behind work waits after the last pipeline closes is the
/// longest of them ([`behind_grace`]).
static STEPS_SEEN: std::sync::Mutex<std::collections::VecDeque<u64>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// When each frame was submitted, by id, until its first step lands.
static SUBMITTED_AT: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<u64, crate::rt::Instant>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Whether any engine stated behind work at its lane's last idle turn: no
/// delayed turn is started without.
static BEHIND_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The served steps kept for the grace.
const STEPS_KEPT: usize = 16;

/// A served step of `ns`.
pub(crate) fn note_step(ns: u64) {
    let mut seen = STEPS_SEEN.lock().unwrap();
    if seen.len() == STEPS_KEPT {
        seen.pop_front();
    }
    seen.push_back(ns);
}

/// How long behind work waits after the last pipeline parks or closes: the
/// longest recent served step on this runtime (derived from the load's own
/// steps; none before any step is served).
#[must_use]
pub(crate) fn behind_grace() -> std::time::Duration {
    std::time::Duration::from_nanos(
        STEPS_SEEN
            .lock()
            .unwrap()
            .iter()
            .copied()
            .max()
            .unwrap_or(0),
    )
}

/// The last pipeline parked or closed: the lanes are turned once the grace
/// ([`behind_grace`]) has passed with no pipeline opening, never before.
/// A pipeline opening meanwhile cancels the turn. Nothing where no engine
/// has behind work left.
pub(crate) fn turn_behind_after() {
    if !BEHIND_OPEN.load(std::sync::atomic::Ordering::Acquire)
        || !BEHIND_PENDING.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    let grace = behind_grace();
    let opened = crate::pipeline::opened();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = crate::rt::thread::Builder::new()
            .name("pie-behind-grace".into())
            .spawn(move || {
                std::thread::sleep(grace);
                if crate::pipeline::none_active() && crate::pipeline::opened() == opened {
                    turn_behind();
                }
            });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (grace, opened);
        turn_behind();
    }
}

/// Whether a lane said its behind work waits for ready.
static BEHIND_SAID_EARLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

std::thread_local! {
    /// Set on an engine lane's own thread as it starts.
    static ENGINE_LANE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks this thread an engine lane ([`on_engine_lane`]).
pub(crate) fn mark_engine_lane() {
    ENGINE_LANE.with(|lane| lane.set(true));
}

/// Whether this thread is an engine lane: what runs here holds up the
/// engine's next launch.
pub(crate) fn on_engine_lane() -> bool {
    ENGINE_LANE.with(std::cell::Cell::get)
}

/// Every lane's control queue, to turn it once the runtime is ready
/// ([`open_behind`]).
static LANES: std::sync::Mutex<Vec<crate::rt::channel::Sender<LaneRequest>>> =
    std::sync::Mutex::new(Vec::new());

/// The runtime is ready: the engines' lanes may run what their engines
/// measure behind serving, where they idle. Each is turned once, so a lane
/// asleep since before ready takes it up without waiting for a request;
/// from there an idle lane keeps turning while its engine has a slice to
/// run, and sleeps once it has none.
pub(crate) fn open_behind() {
    BEHIND_OPEN.store(true, std::sync::atomic::Ordering::Release);
    // A lane that has shut down drops out.
    let mut lanes = LANES.lock().unwrap();
    lanes.retain(|lane| lane.send(LaneRequest::Behind).is_ok());
    tracing::info!(
        lanes = lanes.len(),
        "behind serving: ready; each engine lane turned once to take up its behind work"
    );
    drop(lanes);
    // A pipeline that closed before ready (the load's warm run) turned no
    // lane, and its grace may still hold the turn above off.
    turn_behind_after();
}

/// The times an engine lane found nothing queued and stayed awake: a fire
/// of its own owed its landing, or fires it settled that its scheduler has
/// not parked since.
pub(crate) static LANE_AWAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Forgets the boot's lanes, their calls, counts and behind-serving state,
/// for [`crate::bootstrap::reset`]: the next boot is not ready until it
/// says so.
pub(crate) fn reset() {
    use std::sync::atomic::Ordering::Relaxed;
    LANE_NOW.lock().unwrap().clear();
    LANES.lock().unwrap().clear();
    STEPS_SEEN.lock().unwrap().clear();
    SUBMITTED_AT.lock().unwrap().clear();
    for count in [&LANE_SLEEPS, &BEHIND_WAITS, &SUBMITS, &LANE_AWAITS] {
        count.store(0, Relaxed);
    }
    for flag in [
        &BEHIND_OPEN,
        &BEHIND_SAID_LIVE,
        &BEHIND_PENDING,
        &BEHIND_SAID_EARLY,
    ] {
        flag.store(false, Relaxed);
    }
}

pub(super) struct Lane {
    launch_tx: crate::rt::channel::Sender<LaneRequest>,
    control_tx: crate::rt::channel::Sender<LaneRequest>,
    thread: Option<crate::rt::thread::JoinHandle<()>>,
    parks: Arc<SchedulerParks>,
}

/// How many times the lane's scheduler has parked (waited for its mailbox,
/// a reply or a settlement): told by the scheduler as it parks, read by the
/// lane to tell a scheduler still acting on fires the lane settled from
/// one done with them.
#[derive(Default)]
pub(super) struct SchedulerParks(std::sync::atomic::AtomicU64);

impl SchedulerParks {
    /// The scheduler is about to park.
    pub(super) fn parking(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn count(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }
}

#[derive(Default)]
struct LaneTurn {
    launch_run: u32,
    control_run: u32,
}

impl LaneTurn {
    const LAUNCH_RUN_BEFORE_CONTROL: u32 = 2;

    const CONTROL_RUN_MAX: u32 = 32;

    const fn control_due(&self) -> bool {
        self.launch_run >= Self::LAUNCH_RUN_BEFORE_CONTROL
            && self.control_run < Self::CONTROL_RUN_MAX
    }

    fn took_launch(&mut self) {
        self.launch_run = self.launch_run.saturating_add(1);
    }

    fn took_control(&mut self) {
        self.control_run = self.control_run.saturating_add(1);
        if self.control_run >= Self::CONTROL_RUN_MAX {
            self.end_control_turn();
        }
    }

    fn end_control_turn(&mut self) {
        self.launch_run = 0;
        self.control_run = 0;
    }
}

impl Lane {
    pub(super) fn spawn(
        engine_idx: usize,
        engine: Option<EngineBox>,
        stats: Arc<SchedulerStats>,
    ) -> Self {
        let (launch_tx, launch_rx) = crate::rt::channel::unbounded::<LaneRequest>();
        let (control_tx, control_rx) = crate::rt::channel::unbounded::<LaneRequest>();
        let (landed_tx, landed_rx) = crate::rt::channel::unbounded::<LaneRequest>();
        let parks = Arc::new(SchedulerParks::default());
        let lane_parks = Arc::clone(&parks);
        LANES.lock().unwrap().push(control_tx.clone());
        let thread = crate::rt::thread::Builder::new()
            .name(format!("pie-engine-{engine_idx}"))
            .spawn(move || {
                mark_engine_lane();
                Self::run(
                    engine_idx,
                    engine,
                    Queues {
                        launch: launch_rx,
                        control: control_rx,
                        landed: landed_rx,
                    },
                    landed_tx,
                    &lane_parks,
                    stats,
                )
            })
            .expect("spawn pie-engine lane thread");
        Self {
            launch_tx,
            control_tx,
            thread: Some(thread),
            parks,
        }
    }

    /// What the scheduler tells as it parks.
    pub(super) fn parks(&self) -> &SchedulerParks {
        &self.parks
    }

    fn post(&self, request: LaneRequest) {
        let queue = match &request {
            LaneRequest::Launch { .. } => &self.launch_tx,
            _ => &self.control_tx,
        };
        let _ = queue.send(request);
    }

    pub(super) fn fire(
        &self,
        submission: crate::engine::FrameFire,
        prefill: bool,
    ) -> LaunchReplyRx {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.post(LaneRequest::Launch {
            submission,
            prefill,
            reply: reply_tx,
        });
        reply_rx
    }

    pub(super) fn control(&self, item: QueuedItem) -> ControlReplyRx {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.post(LaneRequest::Control {
            item: Box::new(item),
            reply: reply_tx,
        });
        reply_rx
    }

    pub(super) fn shutdown(&mut self) -> (Option<EngineBox>, ChannelJoin) {
        let (response_tx, response_rx) = crate::rt::channel::bounded(1);
        let _ = self.control_tx.send(LaneRequest::Shutdown {
            response: response_tx,
        });
        let state = response_rx
            .recv()
            .unwrap_or_else(|_| (None, ChannelJoin::new()));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        state
    }

    /// The lane's next request: a landing first, then launches and controls
    /// in the turn's order. With the queues empty the lane waits as its
    /// state says. It stays awake on the queues while it
    /// is `awake`: a fire of its own is owed its landing (which comes to it
    /// on the landing queue), or fires it settled have not yet been acted on
    /// by its scheduler (which has not parked since), whose next launch
    /// follows from them. Either way the request that comes is taken with no
    /// wake. With neither, it sleeps in the select over the queues until one
    /// has a request.
    fn next_request(
        queues: &Queues,
        turn: &mut LaneTurn,
        awake: impl Fn() -> bool,
        mut behind: impl FnMut(&mut bool) -> Option<std::time::Duration>,
    ) -> std::result::Result<LaneRequest, ()> {
        use crate::rt::channel::TryRecvError;
        use std::sync::atomic::Ordering::Relaxed;
        let mut awaited = false;
        // The slice of measuring behind serving that just ran: a request
        // found at once after it arrived while it ran, and waited at most
        // its length.
        let mut sliced: Option<std::time::Duration> = None;
        let waited = |sliced: Option<std::time::Duration>| {
            if let Some(slice) = sliced {
                BEHIND_WAITS.fetch_add(1, Relaxed);
                tracing::info!(
                    waited_most_ms = slice.as_secs_f64() * 1e3,
                    waits = BEHIND_WAITS.load(Relaxed),
                    "a request arrived while the engine measured behind serving: it waited one \
                     slice at most"
                );
            }
        };
        let Queues {
            launch: launch_rx,
            control: control_rx,
            landed: landed_rx,
        } = queues;
        loop {
            // A landing first: a guest waits on what it put, and it takes
            // no turn from either queue.
            if let Ok(request) = landed_rx.try_recv() {
                waited(sliced);
                return Ok(request);
            }
            if turn.control_due() {
                match control_rx.try_recv() {
                    Ok(request) => {
                        turn.took_control();
                        waited(sliced);
                        return Ok(request);
                    }
                    Err(TryRecvError::Disconnected) => {
                        return launch_rx.try_recv().map_err(|_| ());
                    }
                    Err(TryRecvError::Empty) => turn.end_control_turn(),
                }
            }
            match launch_rx.try_recv() {
                Ok(request) => {
                    turn.took_launch();
                    waited(sliced);
                    return Ok(request);
                }
                Err(TryRecvError::Disconnected) => {
                    return control_rx.try_recv().map_err(|_| ());
                }
                Err(TryRecvError::Empty) => {}
            }
            match control_rx.try_recv() {
                Ok(request) => {
                    turn.took_control();
                    waited(sliced);
                    return Ok(request);
                }
                Err(TryRecvError::Disconnected) => {
                    return launch_rx.try_recv().map_err(|_| ());
                }
                Err(TryRecvError::Empty) => {}
            }
            // A browser's lane is a worker whose landings reach it through
            // the page's event loop: it never holds itself awake.
            if cfg!(not(target_arch = "wasm32")) && awake() {
                if !awaited {
                    awaited = true;
                    LANE_AWAITS.fetch_add(1, Relaxed);
                }
                std::hint::spin_loop();
                continue;
            }
            // Idle: one slice of what the engine measures behind serving,
            // then the channels again; asleep once it has none to run.
            let mut poll = false;
            sliced = behind(&mut poll);
            if sliced.is_some() {
                continue;
            }
            LANE_SLEEPS.fetch_add(1, Relaxed);
            let mut select = crate::rt::channel::Select::new();
            select.recv(launch_rx);
            select.recv(control_rx);
            select.recv(landed_rx);
            #[cfg(not(target_arch = "wasm32"))]
            if poll {
                let _ = select.ready_timeout(std::time::Duration::from_millis(250));
                continue;
            }
            select.ready();
        }
    }

    /// One slice of what the engine measures behind serving, where it has
    /// any: the slice's length where it fired. Where its next slice fires
    /// on the pool ([`::engine::Engine::behind_need`]), the slots one point
    /// takes are taken for it first ([`take_behind`]) and given back after.
    /// A fault in it ends that measuring, said; serving goes on.
    fn measure_behind(
        _engine_idx: usize,
        _engine: &mut Option<EngineBox>,
        _arrived: &dyn Fn() -> bool,
    ) -> Option<std::time::Duration> {
        None
    }

    fn run(
        engine_idx: usize,
        mut engine: Option<EngineBox>,
        queues: Queues,
        landed_tx: crate::rt::channel::Sender<LaneRequest>,
        parks: &SchedulerParks,
        stats: Arc<SchedulerStats>,
    ) {
        let mut channels = ChannelJoin::new();
        // The pool's instance and channel slots, looked up at the first
        // fire (the stores are registered before any process runs).
        let roles = std::cell::OnceCell::new();
        let mut landed_instances: HashMap<::engine::FrameId, Vec<LandingReads>> = HashMap::new();
        let broker = crate::engine::CompletionBroker::new();
        let settlements = crate::engine::completion::FrameSettlements::new();
        let inline_faults: InlineFaults = Arc::default();
        if let Some(engine) = engine.as_mut() {
            if let Err(error) = engine.bind_thread() {
                tracing::error!(engine_idx, %error, "engine lane could not bind its thread");
            }
            if engine.supports_taps() {
                engine.subscribe_taps(crate::offload::stream::sink());
            }
            let asynchronous = crate::engine::verbs::settles_asynchronously(engine);
            if asynchronous {
                engine.on_complete(std::sync::Arc::new(
                    move |at: engine::StepDone, mut outcome: engine::StepOutcome| {
                        // What lanes wrote is kept before their step is published
                        // settled, so the fires that asked find it.
                        let writes = std::mem::take(&mut outcome.wrote);
                        if !writes.is_empty() {
                            crate::pipeline::fire::record_kv_writes(writes);
                        }
                        crate::pipeline::fire::record_beam_common(std::mem::take(
                            &mut outcome.beam_common,
                        ));
                        let _ = landed_tx.send(LaneRequest::Landed {
                            frame: at.frame,
                            step: at.step,
                            outcome,
                        });
                    },
                ));
            } else {
                // A frame settled inside `submit` answers through its
                // result. What its lanes wrote, and which faulted, is told
                // here before `submit` returns, so it is kept before the
                // frame's cells settle.
                let faulted = Arc::clone(&inline_faults);
                engine.on_complete(std::sync::Arc::new(
                    move |at: engine::StepDone, outcome: engine::StepOutcome| {
                        crate::pipeline::fire::record_beam_common(outcome.beam_common);
                        if !outcome.wrote.is_empty() {
                            crate::pipeline::fire::record_kv_writes(outcome.wrote);
                        }
                        if !outcome.faulted.is_empty() {
                            faulted
                                .lock()
                                .unwrap()
                                .push((at.step as usize, outcome.faulted));
                        }
                    },
                ));
            }
        }
        let mut stash: Option<LaneRequest> = None;
        let mut lane_turn = LaneTurn::default();
        let mut refused = RefusedForRoom::default();
        // The scheduler's parks when the lane last settled fires (a launch
        // settled inside the submit, or a step landed): until it parks
        // again it is acting on them.
        let mut settled_at: Option<u64> = None;
        let mut outside = 0.0;
        let mut trim_epoch = 0;
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let vm = crate::store::vm::tracker(engine_idx);
        let take_trim = || vm.as_ref().map_or(0, |vm| vm.trim_epoch.swap(0, AcqRel));
        loop {
            let request = match stash.take() {
                Some(stashed) => {
                    lane_turn.took_launch();
                    stashed
                }
                None => {
                    let owed = !landed_instances.is_empty();
                    let awake = || owed || settled_at == Some(parks.count());
                    // An arrival: a request queued on the lane, or a process
                    // opening a pipeline (a request the scheduler is still
                    // binding reaches the lane only later).
                    let arrived = || {
                        !queues.launch.is_empty()
                            || !queues.control.is_empty()
                            || !queues.landed.is_empty()
                            || !crate::pipeline::none_active()
                    };
                    // Idle, nothing in flight: the VM mutations queued since
                    // the last fire (a released set's unpins and frees) reach
                    // the engine now, in order, rather than ahead of the
                    // next fire's submit.
                    let behind = |poll: &mut bool| {
                        if let Some(engine) = engine.as_mut() {
                            use crate::policy::{Event, report, retention::TRIM_EPOCH};
                            let flushed = crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())
                                .inspect_err(|error| tracing::debug!(%error, "vm flush while idle; the next fire flushes"));
                            trim_epoch = trim_epoch.max(take_trim());
                            let wanted = || trim_epoch == TRIM_EPOCH.load(Acquire) && !arrived();
                            let claim = || {
                                let idle = crate::pipeline::IDLE_TRIM.try_lock().ok()?;
                                wanted().then_some(idle)
                            };
                            let trim = (flushed.is_ok() && wanted()).then_some(&claim as &_);
                            let reading = engine.idle_pressure(trim);
                            if !wanted() || reading.is_none_or(|pressure| pressure <= 0.0) {
                                trim_epoch = 0;
                            }
                            *poll = reading.is_some();
                            let reading = reading.unwrap_or(0.0);
                            if reading != outside {
                                TRIM_EPOCH.fetch_add(u64::from(reading == 0.0), AcqRel);
                                outside = reading;
                                report(Event::OutsidePressure(reading));
                            }
                        }
                        Self::measure_behind(engine_idx, &mut engine, &arrived)
                    };
                    match Self::next_request(&queues, &mut lane_turn, awake, behind) {
                        Ok(request) => request,
                        Err(()) => break,
                    }
                }
            };
            if matches!(
                request,
                LaneRequest::Launch { .. } | LaneRequest::Landed { .. }
            ) {
                settled_at = Some(parks.count());
                trim_epoch = 0;
                take_trim();
            }
            let work = match &request {
                LaneRequest::Control { .. } => Some(LaneWork::Control),
                LaneRequest::Launch { prefill: true, .. } => Some(LaneWork::Prefill),
                LaneRequest::Launch { .. } => Some(LaneWork::Launch),
                LaneRequest::Shutdown { .. } | LaneRequest::Landed { .. } | LaneRequest::Behind => {
                    None
                }
            };
            let _lane_charge = LaneCharge {
                stats: &stats,
                began: Instant::now(),
                work,
            };
            // A wasm32 host cannot unwind at all; a panic there ends the tab.
            #[cfg(all(panic = "abort", not(target_arch = "wasm32")))]
            compile_error!(
                "the engine lane answers its owed frame from the panic path, \
                 which requires unwinding; under `panic = \"abort\"` a panic \
                 in one lane takes down every session the runtime is serving"
            );
            let panicked = match request {
                LaneRequest::Launch {
                    submission: mut frame,
                    reply,
                    ..
                } => {
                    let _in = InCall::new(engine_idx, "a frame's fire".into());
                    let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let fires = fires_by_order(&frame);
                        if let Some((message, behind)) = refused.behind(&fires) {
                            return Err(LaunchRefusal {
                                message,
                                placement: Vec::new(),
                                unfired: std::mem::take(&mut frame.steps),
                                behind,
                            });
                        }
                        let mut placement = Vec::new();
                        let fault = past_rung(
                            crate::store::shared::engine_rows(engine_idx),
                            &frame,
                        )
                        .or_else(|| {
                            let stale = unassigned_ref(engine_idx, &frame);
                            if let Some(why) = &stale {
                                tracing::error!(engine = engine_idx, %why, "a fire names a slot the pool has not handed out: refused before the engine reads it");
                            }
                            stale
                        });
                        let result = match engine.as_mut() {
                            // A fire wider than the rung the engine holds,
                            // or naming a slot nobody was handed, is refused
                            // before the engine reads it.
                            _ if fault.is_some() => Err(fault.unwrap_or_default().into()),
                            Some(engine) => {
                                crate::probe_fire!(stats.fire.execute.engine_fire_us, {
                                    Self::fire_frame(
                                        engine_idx,
                                        engine,
                                        &channels,
                                        roles.get_or_init(|| roles_of(engine_idx)).as_ref(),
                                        &mut frame,
                                        &queues,
                                        &mut stash,
                                        &broker,
                                        &settlements,
                                        &inline_faults,
                                        &mut landed_instances,
                                        &mut placement,
                                    )
                                })
                                .map_err(|message| {
                                    let placement = std::mem::take(&mut placement);
                                    // Refused for placement, the frame's
                                    // steps hold their lanes again: they go
                                    // back with the refusal, the fires'
                                    // lanes to fire them again by.
                                    // So do those of a frame the VM
                                    // flush refused before its first step.
                                    let unfired = if placement.is_empty()
                                        && !message.starts_with(VM_FLUSH_SHORT)
                                    {
                                        Vec::new()
                                    } else {
                                        std::mem::take(&mut frame.steps)
                                    };
                                    LaunchRefusal {
                                        message,
                                        placement,
                                        unfired,
                                        behind: Vec::new(),
                                    }
                                })
                            }
                            None => Err(NO_BACKEND.to_string().into()),
                        };
                        // Refused for where state lies, nothing was read or
                        // written: its fires are fired again once the state
                        // moves, so none of their cells is failed.
                        refused.answered(fires, &result);
                        if result.as_ref().is_err_and(|refusal| {
                            refusal.placement.is_empty() && refusal.unfired.is_empty()
                        }) {
                            let cells: Vec<_> = frame.terminal_cells().collect();
                            crate::engine::completion::settle(
                                &cells,
                                crate::engine::completion::TERMINAL_OUTCOME_FAILED,
                            );
                        }
                        result
                    }));
                    let panicked = served.is_err();
                    let _ = reply
                        .send(served.unwrap_or_else(|_| Err(LANE_PANICKED.to_string().into())));
                    panicked
                }
                LaneRequest::Control { item, reply } => {
                    let _in = InCall::new(engine_idx, control_call(&item));
                    let on_panic = Self::commit_on_failure(&item, LANE_PANICKED);
                    // A control call may put work on the device (a copy, an
                    // evacuation): counted beside the fires.
                    SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Release);
                    let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        Self::execute_control(
                            engine_idx,
                            &mut engine,
                            &mut channels,
                            &broker,
                            *item,
                            !landed_instances.is_empty(),
                        )
                    }));
                    let panicked = served.is_err();
                    let _ = reply.send(served.unwrap_or(on_panic));
                    panicked
                }
                LaneRequest::Shutdown { response } => {
                    let _ = response.send((engine.take(), std::mem::take(&mut channels)));
                    return;
                }
                // Nothing to do but turn: the lane, idle again, runs what
                // its engine measures behind serving.
                LaneRequest::Behind => false,
                LaneRequest::Landed {
                    frame,
                    step,
                    outcome,
                } => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Self::land(
                        engine.as_mut(),
                        &channels,
                        roles.get_or_init(|| roles_of(engine_idx)).as_ref(),
                        &mut landed_instances,
                        &settlements,
                        &broker,
                        Landing {
                            frame,
                            step,
                            outcome,
                        },
                    );
                }))
                .is_err(),
            };
            if panicked {
                tracing::error!(
                    "engine lane panicked mid-request; failing it and every request \
                     behind it rather than leaving them in flight"
                );
                settlements.close_all(&broker);
                // No step of the lane's lands now: what they named is read
                // no more, and goes back as their closes come.
                if let Some(roles) = roles.get_or_init(|| roles_of(engine_idx)).as_ref() {
                    let mut roles = roles.lock().unwrap();
                    for (_, reads) in landed_instances
                        .drain()
                        .flat_map(|(_, steps)| steps)
                        .flatten()
                    {
                        roles.landed(&reads);
                    }
                }
                if let Some(stashed) = stash.take() {
                    fail_request(stashed, "the engine lane is down after a panic");
                }
                Self::drain_poisoned(&queues, engine, channels);
                return;
            }
        }
        drop(engine.take());
    }

    fn commit_on_failure(item: &QueuedItem, why: &str) -> LaneCommit {
        match item {
            QueuedItem::Launch(_) => unreachable!(),
            QueuedItem::RegisterChannelsBind { pipeline_id, .. } => LaneCommit::BindFinished {
                pipeline_id: *pipeline_id,
                waits: false,
            },
            QueuedItem::PreLaunchCopy { .. } | QueuedItem::CopyTracked { .. } => {
                LaneCommit::AsyncControl {
                    result: Err(why.to_string()),
                }
            }
            QueuedItem::CloseInstance { .. }
            | QueuedItem::CloseChannels { .. }
            | QueuedItem::HostKv { .. }
            | QueuedItem::Pool { .. }
            | QueuedItem::PrepareProgram { .. }
            | QueuedItem::FinishProgram { .. }
            | QueuedItem::FireFacts { .. } => LaneCommit::None,
        }
    }

    fn drain_poisoned(queues: &Queues, engine: Option<EngineBox>, channels: ChannelJoin) {
        std::mem::forget(engine);
        drop(channels);
        let mut turn = LaneTurn::default();
        while let Ok(request) = Self::next_request(queues, &mut turn, || false, |_| None) {
            if let LaneRequest::Shutdown { response } = request {
                let _ = response.send((None, ChannelJoin::new()));
                return;
            }
            fail_request(request, "the engine lane is down after a panic");
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the lane's state a frame reads, each its own"
    )]
    fn fire_frame(
        engine_idx: usize,
        engine: &mut EngineBox,
        channels: &ChannelJoin,
        roles: Option<&crate::store::roles::RolesHandle>,
        frame: &mut crate::engine::FrameFire,
        queues: &Queues,
        stash: &mut Option<LaneRequest>,
        broker: &crate::engine::CompletionBroker,
        settlements: &std::sync::Arc<crate::engine::completion::FrameSettlements>,
        inline_faults: &InlineFaults,
        landed: &mut HashMap<::engine::FrameId, Vec<LandingReads>>,
        placement: &mut Vec<u32>,
    ) -> std::result::Result<SubmissionCompletion, String> {
        use crate::engine::completion;

        inline_faults.lock().unwrap().clear();

        if stash.is_none()
            && let Ok(queued) = queues.launch.try_recv()
        {
            *stash = Some(queued);
        }

        let mut pending: Vec<::engine::Step> = frame
            .steps
            .iter_mut()
            .map(|step| std::mem::take(&mut step.submission))
            .collect();

        for step in &pending {
            for attachment in &step.attachments {
                let instance = attachment.instance;
                if let Err(error) = crate::store::roles::pump(roles, instance, Pump::In, || {
                    channels.pump_in(engine.as_mut(), instance)
                }) {
                    return Err(format!("channel publish: {error}"));
                }
            }
        }

        let asynchronous = crate::engine::verbs::settles_asynchronously(engine.as_mut());
        // The engine frames this one took, where they settle off the
        // submit: each one's id, the steps of `frame` it fired, and the
        // waiters on what each step puts.
        let mut booked: Vec<(::engine::FrameId, std::ops::Range<usize>, Vec<Vec<u64>>)> =
            Vec::new();
        // Where `pending` starts in `frame.steps`.
        let mut at = 0usize;
        // Landings of this frame's own steps told before its books are
        // kept: landed once they are.
        let mut held: Vec<Landing> = Vec::new();
        while !pending.is_empty() {
            let submitted = ::engine::FrameSubmission { steps: pending };
            // What each step's attachments name (their instances, and the
            // pair, channels and adapter each shares) is read until the step
            // lands: let go meanwhile (a last close, a park), it waits for
            // that. A step the engine did not fire is read no more.
            let mut reads: Vec<Vec<crate::store::roles::Owner>> = submitted
                .steps
                .iter()
                .map(|step| {
                    roles.map_or_else(Vec::new, |roles| {
                        roles
                            .lock()
                            .unwrap()
                            .reading(step.attachments.iter().map(|a| a.instance))
                    })
                })
                .collect();
            let let_go = |reads: &[Vec<crate::store::roles::Owner>]| {
                if let Some(roles) = roles {
                    let mut roles = roles.lock().unwrap();
                    for reads in reads {
                        roles.landed(reads);
                    }
                }
            };
            tracing::debug!(
                steps = submitted.steps.len(),
                "submitting a frame to the engine"
            );
            // A refusal of lanes names lanes of the first step that did not
            // fire: the frame fired the steps before it (`Engine::submit`).
            let submit_start = crate::rt::Instant::now();
            if let Err(error) =
                crate::store::vm::flush_before_fire(engine_idx, engine.as_mut(), &submitted)
            {
                let_go(&reads);
                // Refused for room before any step of the frame ran, the
                // flush put its queue back and the engine read nothing: the
                // steps go back into `frame`, lanes and all, so their fires
                // can go again once room is given back. Past a step that
                // ran, going again would fire the ran steps twice.
                let error = error.to_string();
                if at == 0 && error.contains("exhausted") {
                    for (fire, step) in frame.steps.iter_mut().zip(submitted.steps) {
                        fire.submission = step;
                    }
                    return Err(format!("{VM_FLUSH_SHORT}{error}"));
                }
                return Err(format!("vm memory flush failed: {error}"));
            }
            let fire = SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Release);
            note_fire(engine_idx, fire, &submitted);
            let submit_result = engine.submit_wave(frame.wave_slot, &submitted);
            // A served step's time, for the grace behind work waits: the
            // submit itself where the engine settles inside it, else from
            // here to its first step's landing.
            match &submit_result {
                // A ticket of no step lands nothing.
                Ok(ticket) if asynchronous && ticket.steps.is_empty() => {}
                Ok(ticket) if asynchronous => {
                    SUBMITTED_AT
                        .lock()
                        .unwrap()
                        .insert(ticket.id.0, submit_start);
                }
                Ok(_) => note_step(submit_start.elapsed().as_nanos() as u64),
                Err(_) => {}
            }
            tracing::debug!(
                target: "pie::launch",
                steps = submitted.steps.len(),
                submit_us = submit_start.elapsed().as_micros() as u64,
                "engine submit"
            );
            let (ticket, refused) = match submit_result {
                Ok(mut ticket) => {
                    let refused = std::mem::take(&mut ticket.refused);
                    (Some(ticket), refused)
                }
                Err(::engine::Error::Lanes(refused)) => (None, refused),
                Err(error) if error.is_retryable() => {
                    let_go(&reads);
                    return Err(format!(
                        "frame admission answered a retryable refusal past static \
                         admission, which the frame contract forbids: {error}"
                    ));
                }
                Err(error) => {
                    let_go(&reads);
                    if matches!(
                        error,
                        ::engine::Error::Impossible(_) | ::engine::Error::Placement { .. }
                    ) {
                        crate::store::shared::programs::impossible_submission(engine_idx, &error);
                    }
                    // Refused for where state lies before any step of the
                    // frame ran: the steps go back into `frame`, lanes and
                    // all, so their fires go again whole once the state
                    // moves. Past a step that ran, the refusal fails what is
                    // left like any other: going again would fire the ran
                    // steps twice.
                    if let ::engine::Error::Placement { chunks, .. } = &error
                        && at == 0
                    {
                        placement.extend_from_slice(chunks);
                        for (fire, step) in frame.steps.iter_mut().zip(submitted.steps) {
                            fire.submission = step;
                        }
                    }
                    return Err(format!("{error}"));
                }
            };
            let fired = ticket.as_ref().map_or(0, |ticket| ticket.steps.len());
            let mut rest = submitted.steps;
            let ran: Vec<::engine::Step> = rest.drain(..fired.min(rest.len())).collect();
            // Fire tallies (`fires_folds` / `fires_buffers`) are recorded once
            // per executed step inside `ShardCore` (and mirrored to proxy `Live`
            // handles for non-local shards) so local Eta-owners never double-count.
            let ran_at = at..at + ran.len();
            let unfired = reads.split_off(ran.len().min(reads.len()));
            let_go(&unfired);

            match &ticket {
                Some(ticket) if asynchronous && !ran.is_empty() => {
                    landed.insert(
                        ticket.id,
                        ran.iter()
                            .zip(reads)
                            .map(|(step, reads)| {
                                Some((step.attachments.iter().map(|a| a.instance).collect(), reads))
                            })
                            .collect(),
                    );
                }
                // Settled inside `submit` (or nothing fired): the device is
                // done with what it named.
                _ => let_go(&reads),
            }
            let mut wakes: Vec<Vec<u64>> = vec![Vec::new(); ran.len()];
            for (step, woken) in ran.iter().zip(&mut wakes) {
                for attachment in &step.attachments {
                    let deferred = asynchronous.then_some(&mut *woken);
                    let instance = attachment.instance;
                    if let Err(error) =
                        crate::store::roles::pump(roles, instance, Pump::Out, || {
                            channels.pump_out_with(engine.as_mut(), instance, deferred)
                        })
                    {
                        return Err(format!("channel take: {error}"));
                    }
                }
            }

            if !asynchronous {
                // The lanes the engine told faulted fail their own fires;
                // every other fire of the frame commits.
                let faulted = std::mem::take(&mut *inline_faults.lock().unwrap());
                for (index, step) in frame.steps[ran_at.clone()].iter().enumerate() {
                    let faults: Vec<::engine::LaneFault> = faulted
                        .iter()
                        .filter(|(step, _)| *step == index)
                        .flat_map(|(_, faults)| faults.iter().cloned())
                        .collect();
                    if faults.is_empty() {
                        completion::settle(
                            &step.terminal_cells,
                            completion::TERMINAL_OUTCOME_SUCCESS,
                        );
                    } else {
                        completion::settle_fires(
                            &step.terminal_cells,
                            &step.completions,
                            &step.member_lanes,
                            &faults,
                            "frame settle",
                        );
                    }
                }
            } else if let Some(ticket) = &ticket
                && !ran.is_empty()
            {
                booked.push((ticket.id, ran_at.clone(), wakes));
            }

            at = ran_at.end;
            if refused.is_empty() {
                if rest.is_empty() {
                    break;
                }
                if !asynchronous {
                    return Err(format!(
                        "the engine fired {fired} of a frame's {} steps and named no lane it \
                         refused",
                        fired + rest.len()
                    ));
                }
                // The engine had no room for the next step without waiting
                // on the device (`engine::FrameTicket`): the steps that
                // landed meanwhile are told their guests now, and the rest
                // of the frame goes again. Waited inside the submit, a
                // step's token would reach its guest only with the next
                // step's, and a prompt pass's first token only once the
                // decode staged behind it was encoded. With no step fired,
                // the lane waits here for the landing the engine would have
                // waited on. Steps of this frame land after its books are
                // kept, below.
                let mut first = if fired == 0 {
                    Self::await_landing(&queues.landed)
                } else {
                    None
                };
                while let Some(request) = first.take().or_else(|| queues.landed.try_recv().ok()) {
                    let LaneRequest::Landed {
                        frame: at_frame,
                        step,
                        outcome,
                    } = request
                    else {
                        continue;
                    };
                    let landing = Landing {
                        frame: at_frame,
                        step,
                        outcome,
                    };
                    if booked.iter().any(|(id, ..)| *id == at_frame) {
                        held.push(landing);
                    } else {
                        Self::land(
                            Some(engine),
                            channels,
                            roles,
                            landed,
                            settlements,
                            broker,
                            landing,
                        );
                    }
                }
                pending = rest;
                continue;
            }
            // The refused lanes' fires fail alone, with every later fire of
            // their instances; the rest go to the engine again.
            pending = refuse_lanes(&mut frame.steps, at, rest, &refused)?;
        }

        if !asynchronous || booked.is_empty() {
            return Ok(SubmissionCompletion::ready());
        }
        let completion = broker.submission_completion(waker::FIRST_COMPLETION_EPOCH);
        let last = booked.len() - 1;
        // A launch of several frames is checked to land in order.
        let split = (last > 0).then(|| completion::SplitLaunch::new(booked.len()));
        for (index, (id, steps, wakes)) in booked.into_iter().enumerate() {
            // Each step publishes its own cells and waiters as it lands.
            let steps = frame.steps[steps]
                .iter()
                .zip(wakes)
                .map(|(step, wakes)| completion::LandingStep {
                    cells: step.terminal_cells.clone(),
                    completions: step.completions.clone(),
                    member_lanes: step.member_lanes.clone(),
                    wakes,
                })
                .collect();
            // A lane's frames land in the order they were submitted, which
            // the split launch checks: the submission is in once its last
            // frame is.
            settlements.expect(
                id,
                steps,
                (index == last).then_some(&completion),
                split.as_ref().map(|split| (Arc::clone(split), index)),
                broker,
            );
        }
        for landing in held {
            Self::land(
                Some(engine),
                channels,
                roles,
                landed,
                settlements,
                broker,
                landing,
            );
        }
        Ok(completion)
    }

    /// The next landing, waited for: the engine stopped a frame before its
    /// first step, which would have waited on the device for a step in
    /// flight to land. The wait is the engine's own, moved here so the
    /// landing reaches its guest before the next frame is encoded. The step
    /// it waits on is one the engine tells landed on this queue
    /// (`engine::Engine::submit`), so the wait ends with it.
    fn await_landing(landed: &crate::rt::channel::Receiver<LaneRequest>) -> Option<LaneRequest> {
        landed.recv().ok()
    }

    /// Step `landing.step` of engine frame `landing.frame` landed: its
    /// instances' channels are taken, what it named is let go, and its
    /// fires settle.
    fn land(
        mut engine: Option<&mut EngineBox>,
        channels: &ChannelJoin,
        roles: Option<&crate::store::roles::RolesHandle>,
        landed: &mut HashMap<::engine::FrameId, Vec<LandingReads>>,
        settlements: &crate::engine::completion::FrameSettlements,
        broker: &crate::engine::CompletionBroker,
        landing: Landing,
    ) {
        let Landing {
            frame,
            step,
            outcome,
        } = landing;
        if (::engine::StepDone { frame, step }) == ::engine::StepDone::WAKE {
            return;
        }
        if step == 0
            && let Some(at) = SUBMITTED_AT.lock().unwrap().remove(&frame.0)
        {
            note_step(at.elapsed().as_nanos() as u64);
        }
        // Taken, not read: a frame's steps land in any order (an engine
        // tells a step with no instance from its device's completion, one
        // with instances at a later harvest), and each step's reads go back
        // at its own landing.
        let (instances, reads) = take_landing(landed, frame, step as usize).unwrap_or_default();
        if let Some(engine) = engine.as_mut() {
            for instance in instances {
                if let Err(error) = crate::store::roles::pump(roles, instance, Pump::Out, || {
                    channels.pump_out(engine.as_mut(), instance)
                }) {
                    tracing::error!(frame = frame.0, step, %error, "channel take after landing");
                }
            }
        }
        // What the step named is read no more: let go under it, it goes
        // back now.
        if let Some(roles) = roles {
            roles.lock().unwrap().landed(&reads);
        }
        tracing::debug!(frame = frame.0, step, "channels pumped out after landing");
        settlements.settled(frame, step as usize, &outcome, broker);
    }

    fn execute_control(
        engine_idx: usize,
        engine: &mut Option<EngineBox>,
        channels: &mut ChannelJoin,
        broker: &crate::engine::CompletionBroker,
        item: QueuedItem,
        device_busy: bool,
    ) -> LaneCommit {
        match item {
            QueuedItem::Launch(_) => unreachable!(),
            QueuedItem::PreLaunchCopy {
                plan: _,
                logical_completion,
                ..
            } if logical_completion.is_settled() => {
                LaneCommit::refused("pre-launch copy already settled")
            }
            QueuedItem::PreLaunchCopy {
                plan: _,
                logical_completion,
                ..
            } if logical_completion.cancel_requested() => {
                logical_completion
                    .reject_unsubmitted("logical fire cancelled before pre-launch copy");
                LaneCommit::refused("logical fire cancelled before pre-launch copy")
            }
            QueuedItem::PreLaunchCopy {
                plan,
                logical_completion,
                ..
            } => {
                let operation = plan.label();
                let submitted = backend(engine).and_then(|engine| {
                    crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())?;
                    copy_settled_on_landing(engine, broker, plan)
                });
                match submitted {
                    Ok(completion) => LaneCommit::AsyncControl {
                        result: Ok(completion),
                    },
                    Err(error) => {
                        let message = format!("pre-launch {operation} rejected: {error:#}");
                        logical_completion.reject_unsubmitted(message.clone());
                        LaneCommit::refused(message)
                    }
                }
            }
            QueuedItem::PrepareProgram { program, response } => {
                // Its host codegen ran off this thread before it was sent.
                let prepared =
                    backend(engine).and_then(|engine| Ok(engine.prepare_program(&program)?));
                let _ = response.send(prepared);
                LaneCommit::None
            }
            QueuedItem::FinishProgram { prepared, response } => {
                let registered =
                    backend(engine).and_then(|engine| Ok(engine.finish_program(prepared)?));
                let _ = response.send(registered);
                LaneCommit::None
            }
            QueuedItem::FireFacts { key, response } => {
                let asked = backend(engine).and_then(|engine| {
                    let facts = engine.fire_facts(key.program)?;
                    if let Some(shared) =
                        crate::store::registry::try_get(0, engine_idx).and_then(|s| s.shared)
                    {
                        shared.lock().unwrap().fire_facts_learned(key, &facts);
                    }
                    Ok(())
                });
                let _ = response.send(asked);
                LaneCommit::None
            }
            QueuedItem::RegisterChannelsBind {
                pipeline_id,
                plans,
                bind,
                response,
            } => {
                if response.is_closed() {
                    Self::release_wait_slots([bind.pacing_wait_id]);
                    tracing::warn!(
                        operation = "register_channels_bind",
                        program_id = bind.program_id().0,
                        "scheduler RPC cancelled before resource creation"
                    );
                    return LaneCommit::BindFinished {
                        pipeline_id,
                        waits: false,
                    };
                }
                let engine = match backend(engine) {
                    Ok(engine) => engine,
                    Err(error) => {
                        if response.send(Err(error)).is_err() {
                            Self::release_wait_slots([bind.pacing_wait_id]);
                        }
                        return LaneCommit::BindFinished {
                            pipeline_id,
                            waits: false,
                        };
                    }
                };
                // Flush any pending VM frees/unpins before opening channels or binding
                // an instance so completed/failed requests never leave chunks stranded
                // in VmTracker::ops while new requests arrive continuously.
                if let Err(error) = crate::store::vm::flush_reclaim_ops(engine_idx, engine) {
                    tracing::warn!(
                        %error,
                        engine_idx,
                        "register_channels_bind: flush_reclaim_ops failed"
                    );
                }
                let tracker = crate::store::vm::tracker(engine_idx);
                let guest = tracker.as_ref().map_or(0, |tracker| tracker.guest_open());
                // Fast batched path: when the engine holds every planned channel
                // and supports programs, open all channels and bind the instance
                // in a single coalesced `Shard::apply` round-trip.
                let batch_result = if engine.supports_programs()
                    && (plans.is_empty()
                        || (engine.supports_channels()
                            && plans.iter().all(|p| engine.channel_holds(p))))
                {
                    let mut dup = None;
                    for (i, plan) in plans.iter().enumerate() {
                        if channels.contains(plan.id)
                            || plans[..i].iter().any(|prev| prev.id == plan.id)
                        {
                            dup = Some(plan.id);
                            break;
                        }
                    }
                    if let Some(id) = dup {
                        Err((Vec::new(), anyhow!("channel {id} is already registered")))
                    } else {
                        match crate::store::vm::guest_take(engine_idx, engine, |engine| {
                            engine.open_channels_and_bind(&plans, &bind.binding)
                        }) {
                            Ok((answers, raw_bound)) => {
                                let mut registered = Vec::with_capacity(plans.len());
                                let mut finish_err = None;
                                for (plan, answer) in plans.iter().zip(answers) {
                                    match crate::engine::verbs::finish_channel(
                                        engine_idx,
                                        plan,
                                        Some(answer),
                                    ) {
                                        Ok(channel) => {
                                            channels.insert(channel.clone(), plan.host_role);
                                            registered.push(channel);
                                        }
                                        Err(cause) => {
                                            finish_err = Some(cause);
                                            break;
                                        }
                                    }
                                }
                                if let Some(cause) = finish_err {
                                    let _ = engine.close_instance(raw_bound.id);
                                    let all_ids: Vec<::engine::ChannelId> =
                                        plans.iter().map(|p| p.id).collect();
                                    let _ = engine.close_channels(&all_ids);
                                    for ch in &registered {
                                        channels.remove(ch.binding.channel_id);
                                    }
                                    Self::release_registered_channel_wait_slots(&registered);
                                    Err((Vec::new(), cause))
                                } else {
                                    let standing = raw_bound.standing_guest_bytes;
                                    let bound = BoundInstance::new(&raw_bound, bind.pacing_wait_id);
                                    channels.bind(bound.instance_id, bind.binding.channels.clone());
                                    Ok((registered, bound, standing))
                                }
                            }
                            Err(error) => Err((Vec::new(), anyhow::Error::from(error))),
                        }
                    }
                } else {
                    match Self::register_channel_set(engine, engine_idx, channels, &plans) {
                        Ok(registered) => {
                            if response.is_closed() {
                                Self::rollback_channel_set(
                                    engine,
                                    channels,
                                    &registered,
                                    "register_channels_bind",
                                    true,
                                );
                                Lane::release_registered_channel_wait_slots(&registered);
                                Self::release_wait_slots([bind.pacing_wait_id]);
                                return LaneCommit::BindFinished {
                                    pipeline_id,
                                    waits: false,
                                };
                            }
                            match crate::store::vm::guest_take(engine_idx, engine, |engine| {
                                Self::bind(engine, channels, &bind)
                            }) {
                                Ok((bound, standing)) => Ok((registered, bound, standing)),
                                Err(error) => Err((registered, error)),
                            }
                        }
                        Err(error) => Err((Vec::new(), error)),
                    }
                };
                match batch_result {
                    Ok((registered, bound, standing)) => {
                        if response.is_closed() {
                            let _ = engine.close_instance(bound.instance_id);
                            channels.unbind(bound.instance_id);
                            Self::rollback_channel_set(
                                engine,
                                channels,
                                &registered,
                                "register_channels_bind",
                                true,
                            );
                            Lane::release_registered_channel_wait_slots(&registered);
                            Self::release_wait_slots([bind.pacing_wait_id]);
                            return LaneCommit::BindFinished {
                                pipeline_id,
                                waits: false,
                            };
                        }
                        if let Some(shared) =
                            crate::store::registry::try_get(0, engine_idx).and_then(|s| s.shared)
                        {
                            let mut pool = shared.lock().unwrap();
                            pool.instance_bound(
                                bound.instance_id,
                                crate::store::shared::programs::FireKey {
                                    program: bind.program_id(),
                                    extents: bind.binding.extents,
                                },
                            );
                            pool.standing_stated(standing);
                        }
                        if let Some(tracker) = &tracker {
                            let rings = registered.iter().map(|channel| channel.binding.channel_id);
                            tracker.guest_bound(
                                rings
                                    .map(GuestItem::Channel)
                                    .chain([GuestItem::Instance(bound.instance_id)]),
                                guest,
                            );
                        }
                        LaneCommit::BindInstance {
                            pipeline_id,
                            bound,
                            respond: BindRespond {
                                registered,
                                program_id: bind.program_id(),
                                response,
                            },
                        }
                    }
                    Err((registered, error)) => {
                        if !registered.is_empty() {
                            Self::rollback_channel_set(
                                engine,
                                channels,
                                &registered,
                                "register_channels_bind",
                                false,
                            );
                        }
                        if response.send(Err(error)).is_err() {
                            Self::release_registered_channel_wait_slots(&registered);
                            Self::release_wait_slots([bind.pacing_wait_id]);
                        }
                        LaneCommit::BindFinished {
                            pipeline_id,
                            waits: false,
                        }
                    }
                }
            }
            QueuedItem::CopyTracked { plan, completion } => {
                match backend(engine).and_then(|engine| {
                    crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())?;
                    copy_settled_on_landing(engine, broker, plan)
                }) {
                    Ok(native_completion) => LaneCommit::AsyncControl {
                        result: Ok(native_completion),
                    },
                    Err(error) => {
                        let message = format!("{error:#}");
                        completion.resolve(&Err(error));
                        LaneCommit::refused(message)
                    }
                }
            }
            QueuedItem::Pool { op, response } => {
                let result = backend(engine).and_then(|engine| {
                    match op {
                        PoolOp::CommitSegments(_) => Err(::engine::Error::unsupported(
                            engine.kind(),
                            "commit_segments",
                        )),
                        PoolOp::ReleaseSegments(_) => Err(::engine::Error::unsupported(
                            engine.kind(),
                            "release_segments",
                        )),
                        PoolOp::CommitSpan(_) => {
                            Err(::engine::Error::unsupported(engine.kind(), "commit_span"))
                        }
                        PoolOp::Rung { .. } => {
                            Err(::engine::Error::unsupported(engine.kind(), "set_rung"))
                        }
                        PoolOp::ReleaseSpan(_) => {
                            Err(::engine::Error::unsupported(engine.kind(), "release_span"))
                        }
                        PoolOp::Evacuate(_) => {
                            Err(::engine::Error::unsupported(engine.kind(), "evacuate"))
                        }
                        PoolOp::SettleCopies => {
                            Err(::engine::Error::unsupported(engine.kind(), "settle_copies"))
                        }
                        PoolOp::CheckTable(_) => {
                            Err(::engine::Error::unsupported(engine.kind(), "chunk_table"))
                        }
                        PoolOp::Rebind(_) => Ok(()),
                        PoolOp::ReadMemory(answer) => {
                            engine.drain_local_events();
                            let _ = answer.send(device_busy);
                            Ok(())
                        }
                        PoolOp::FlushVm => {
                            crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())
                                .map(|_| ())
                        }
                        PoolOp::PinVm(ops) => {
                            crate::store::vm::apply_vm_pins(engine_idx, engine.as_mut(), ops)
                        }
                    }
                    .map_err(anyhow::Error::from)
                });
                let _ = response.send(result);
                LaneCommit::None
            }
            QueuedItem::HostKv { op, response } => {
                let result = backend(engine).and_then(|engine| match op {
                    HostKvOp::Write(_, _) => Err(anyhow::Error::from(
                        ::engine::Error::unsupported(engine.kind(), "write_host_kv"),
                    )),
                    HostKvOp::CopyRead(_, _) => Err(anyhow::Error::from(
                        ::engine::Error::unsupported(engine.kind(), "copy_kv"),
                    )),
                    HostKvOp::Read(_) => Err(anyhow::Error::from(::engine::Error::unsupported(
                        engine.kind(),
                        "read_host_kv",
                    ))),
                    HostKvOp::ReadTier(_) => Err(anyhow::Error::from(
                        ::engine::Error::unsupported(engine.kind(), "read_tier_slots"),
                    )),
                    HostKvOp::WriteTier(_, _) => Err(anyhow::Error::from(
                        ::engine::Error::unsupported(engine.kind(), "write_tier_slots"),
                    )),
                    HostKvOp::TapGroups => {
                        let groups = engine.tap_groups();
                        Ok(serde_json::to_vec(&groups).unwrap_or_default())
                    }
                    HostKvOp::BeamList(instance, beam) => engine
                        .beam_list(instance, beam)
                        .map(|list| list.iter().flat_map(|page| page.to_le_bytes()).collect())
                        .map_err(Into::into),
                    HostKvOp::ReloadWeights(_) => Err(anyhow::Error::from(
                        ::engine::Error::unsupported(engine.kind(), "reload_weights"),
                    )),
                    HostKvOp::ExportKvToPool {
                        pool_addr,
                        logical_keys,
                        pages,
                    } => engine
                        .export_kv_to_pool(&pool_addr, &logical_keys, &pages)
                        .map(|meta| serde_json::to_vec(&meta).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::ImportKvFromPool {
                        pool_addr,
                        src_layouts,
                        logical_keys,
                        local_pages,
                    } => engine
                        .import_kv_from_pool(&pool_addr, &src_layouts, &logical_keys, &local_pages)
                        .map(|transferred| serde_json::to_vec(&transferred).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::Layout => Ok(Vec::new()),
                    // The ids a snapshot names reach the shards first: a
                    // load's fresh ones were only noted here.
                    HostKvOp::SaveSlots {
                        job,
                        space,
                        snapshot,
                        slots,
                    } => crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())
                        .and_then(|_| engine.save_slots(job, &space, &snapshot, &slots))
                        .map(|saved| serde_json::to_vec(&saved).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::LoadSlots {
                        job,
                        space,
                        snapshot,
                        slots,
                        digests,
                    } => crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())
                        .and_then(|_| engine.load_slots(job, &space, &snapshot, &slots, &digests))
                        .map(|turn| serde_json::to_vec(&turn).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::EndSlots(job) => engine
                        .end_slots(job)
                        .map(|()| Vec::new())
                        .map_err(Into::into),
                    HostKvOp::DropSlots { space, snapshot } => engine
                        .drop_slots(&space, &snapshot)
                        .map(|()| Vec::new())
                        .map_err(Into::into),
                });
                let _ = response.send(result);
                LaneCommit::None
            }
            QueuedItem::CloseInstance { id, .. } => {
                let tracker = crate::store::vm::tracker(engine_idx);
                let guest = tracker.as_ref().map_or(0, |tracker| tracker.guest_open());
                let closed = backend(engine)
                    .and_then(|engine| engine.close_instance(id).map_err(anyhow::Error::from));
                if let Some(tracker) = &tracker {
                    tracker.guest_closed([GuestItem::Instance(id)], guest);
                }
                let shared = crate::store::registry::try_get(0, engine_idx).and_then(|s| s.shared);
                close_books(
                    id,
                    closed,
                    channels,
                    roles_of(engine_idx).as_ref(),
                    shared.as_ref(),
                );
                LaneCommit::CloseInstance { id }
            }
            QueuedItem::CloseChannels { ids } => {
                let tracker = crate::store::vm::tracker(engine_idx);
                let guest = tracker.as_ref().map_or(0, |tracker| tracker.guest_open());
                let closing = ids.clone();
                let mut valid = Vec::with_capacity(ids.len());
                for id in ids {
                    if !channels.contains(id) {
                        tracing::warn!(
                            channel_id = id.0,
                            "scheduler close_channel failed: channel {id} is unknown or stale"
                        );
                    } else if channels.engine_registered(id) {
                        valid.push(id);
                    } else {
                        channels.remove(id);
                        if let Some(roles) = roles_of(engine_idx) {
                            roles.lock().unwrap().close_channel(id);
                        }
                    }
                }
                if !valid.is_empty() {
                    match backend(engine) {
                        Ok(engine) => {
                            let batch_ok = match engine.close_channels(&valid) {
                                Ok(()) | Err(engine::Error::Unsupported { .. }) => true,
                                Err(_) => false,
                            };
                            if batch_ok {
                                let roles = roles_of(engine_idx);
                                let mut roles_guard = roles.as_ref().map(|r| r.lock().unwrap());
                                for id in valid {
                                    channels.remove(id);
                                    if let Some(ref mut r) = roles_guard {
                                        r.close_channel(id);
                                    }
                                }
                            } else {
                                // Partial failure fallback: close individually so healthy channels still free.
                                for id in valid {
                                    match Self::close_channel(engine, id) {
                                        Ok(()) => {
                                            channels.remove(id);
                                            if let Some(roles) = roles_of(engine_idx) {
                                                roles.lock().unwrap().close_channel(id);
                                            }
                                        }
                                        Err(err) => {
                                            tracing::warn!(
                                                channel_id = id.0,
                                                ?err,
                                                "scheduler close_channel failed"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            for id in valid {
                                tracing::warn!(
                                    channel_id = id.0,
                                    ?err,
                                    "scheduler close_channel failed"
                                );
                            }
                        }
                    }
                }
                if let Some(tracker) = &tracker {
                    tracker.guest_closed(closing.into_iter().map(GuestItem::Channel), guest);
                }
                LaneCommit::None
            }
        }
    }

    fn bind(
        engine: &mut shard::group::ShardGroup,
        channels: &mut ChannelJoin,
        plan: &crate::engine::InstanceBindingPlan,
    ) -> Result<(BoundInstance, u64)> {
        let bound = engine.bind_instance(&plan.binding)?;
        let standing = bound.standing_guest_bytes;
        let bound = BoundInstance::new(&bound, plan.pacing_wait_id);
        channels.bind(bound.instance_id, plan.binding.channels.clone());
        Ok((bound, standing))
    }

    fn close_channel(engine: &mut EngineBox, id: ::engine::ChannelId) -> Result<()> {
        match engine.close_channel(id) {
            Ok(()) | Err(engine::Error::Unsupported { .. }) => Ok(()),
            Err(error) => Err(anyhow::Error::from(error)),
        }
    }

    fn register_channel_set(
        engine: &mut EngineBox,
        engine_idx: usize,
        channels: &mut ChannelJoin,
        plans: &[ChannelRegistration],
    ) -> Result<Vec<RegisteredChannel>> {
        let mut registered = Vec::with_capacity(plans.len());
        let mut registered_ids = Vec::with_capacity(plans.len());
        let undo =
            |engine: &mut EngineBox, channels: &mut ChannelJoin, ids: &[::engine::ChannelId]| {
                for &channel_id in ids.iter().rev() {
                    let _ = engine.close_channel(channel_id);
                    channels.remove(channel_id);
                }
            };
        for plan in plans {
            if channels.contains(plan.id) {
                undo(engine, channels, &registered_ids);
                return Err(anyhow!("channel {} is already registered", plan.id));
            }
            match crate::store::vm::guest_take(engine_idx, engine, |engine| {
                crate::engine::verbs::register_channel(engine, engine_idx, plan)
            }) {
                Ok(channel) => {
                    channels.insert(channel.clone(), plan.host_role);
                    registered_ids.push(plan.id);
                    registered.push(channel);
                }
                Err(cause) => {
                    undo(engine, channels, &registered_ids);
                    return Err(cause);
                }
            }
        }
        Ok(registered)
    }

    fn rollback_channel_set(
        engine: &mut EngineBox,
        channels: &mut ChannelJoin,
        registered: &[RegisteredChannel],
        operation: &'static str,
        cancellation: bool,
    ) {
        for channel in registered.iter().rev() {
            let channel_id = channel.binding.channel_id;
            match Self::close_channel(engine, channel_id) {
                Ok(()) => {
                    channels.remove(channel_id);
                    if let Some(roles) = roles_of(channel.engine_id) {
                        roles.lock().unwrap().close_channel(channel_id);
                    }
                }
                Err(error) => {
                    tracing::error!(
                        operation,
                        cancellation,
                        channel_id = channel_id.0,
                        ?error,
                        "scheduler cancellation rollback close_channel failed"
                    );
                }
            }
        }
        tracing::warn!(
            operation,
            cancellation,
            channel_count = registered.len(),
            "scheduler registration rollback closed registered channels"
        );
    }

    pub(super) fn release_registered_channel_wait_slots(registered: &[RegisteredChannel]) {
        Self::release_wait_slots(
            registered
                .iter()
                .flat_map(|channel| [channel.reader_wait_id, channel.writer_wait_id]),
        );
    }

    pub(super) fn release_wait_slots(wait_ids: impl IntoIterator<Item = u64>) {
        let wait_ids: Vec<u64> = wait_ids.into_iter().collect();
        let table = waker::WakerTable::global();
        table.sweep(&wait_ids);
        for wait_id in wait_ids {
            table.deregister(wait_id);
            table.free(wait_id);
        }
    }
}

/// Runs `plan` on `engine`: its completion settles once the copy has read
/// its sources, so what waits on it gives them back only then, not while the
/// copy may still read slots another owner now writes
/// ([`::engine::Tiers::copy_landing`]).
fn copy_settled_on_landing(
    engine: &mut EngineBox,
    _broker: &crate::engine::CompletionBroker,
    plan: PreLaunchCopy,
) -> anyhow::Result<SubmissionCompletion> {
    match plan {
        PreLaunchCopy::Kv(plan) => {
            if matches!(plan.src, ::engine::transfer::MemoryDomain::Device { .. })
                && plan.src == plan.dst
                && plan.moves.is_empty()
                && plan.windowed.is_empty()
                && engine.supports_vm_memory()
            {
                let pairs: Vec<(u32, u32)> = plan
                    .src_page_ids
                    .into_iter()
                    .zip(plan.dst_page_ids)
                    .collect();
                return crate::engine::verbs::settled(
                    engine.clone_pages(::engine::wire::PageKind::Kv, &pairs),
                );
            }
            crate::engine::verbs::settled(Err(::engine::Error::unsupported(
                engine.kind(),
                "copy_kv",
            )))
        }
        PreLaunchCopy::ClonePages { kind, pairs } => {
            crate::engine::verbs::settled(if engine.supports_vm_memory() {
                engine.clone_pages(kind, &pairs)
            } else {
                Err(::engine::Error::unsupported(engine.kind(), "clone_pages"))
            })
        }
        PreLaunchCopy::State(_) => crate::engine::verbs::settled(Err(
            ::engine::Error::unsupported(engine.kind(), "copy_state"),
        )),
        PreLaunchCopy::Slots(_) => Err(anyhow::Error::from(::engine::Error::unsupported(
            engine.kind(),
            "copy_slots",
        ))),
    }
}

#[cfg(test)]
mod refused_for_room_tests {
    use super::*;
    use crate::store::kv::page_table::WsMarker;

    fn sets(n: usize) -> Vec<crate::store::kv::page_table::WorkingSetId> {
        let mut map = crate::store::genmap::GenMap::<WsMarker, ()>::new();
        (0..n).map(|_| map.insert(())).collect()
    }

    fn fire(set: crate::store::kv::page_table::WorkingSetId, id: u64) -> OrderFire {
        (
            Order::Set(set),
            id,
            crate::engine::WorkItemCompletion::new(id, 0),
        )
    }

    /// Fire `id` of `pipeline`, its lanes on `sets`: one completion under
    /// each key, as [`fires_by_order`] makes them.
    fn of(
        pipeline: crate::scheduler::ProcessId,
        sets: &[crate::store::kv::page_table::WorkingSetId],
        id: u64,
    ) -> Vec<OrderFire> {
        let completion = crate::engine::WorkItemCompletion::new(id, 0);
        std::iter::once(Order::Pipeline(pipeline))
            .chain(sets.iter().map(|&set| Order::Set(set)))
            .map(|key| (key, id, completion.clone()))
            .collect()
    }

    /// A pipeline's fire N on set A is refused room: its next fire waits
    /// behind it whether it names another set (a depth decoder's) or none
    /// (a denoise step's, reading the latents N puts). Another pipeline's
    /// fire on a set of its own passes.
    #[test]
    fn a_pipeline_s_next_fire_waits_behind_its_refused_one_whatever_set_it_names() {
        let set = sets(3);
        let (a, b, own) = (set[0], set[1], set[2]);
        let (p, q) = (
            crate::scheduler::ProcessId::from_u128(1),
            crate::scheduler::ProcessId::from_u128(2),
        );
        let mut refused = RefusedForRoom::default();
        refused.refused(of(p, &[a], 10));
        let (_, behind) = refused.behind(&of(p, &[b], 11)).expect("11 of set b waits");
        assert_eq!(behind, [11]);
        assert!(
            refused.behind(&of(p, &[], 12)).is_some(),
            "12 of no set waits"
        );
        assert!(
            refused.behind(&of(q, &[own], 13)).is_none(),
            "q's own passes"
        );
    }

    /// A set fired on by another pipeline of its process (the next after
    /// one closed with fires out): its fire waits behind the closed one's
    /// fire refused on that set.
    #[test]
    fn a_pipeline_on_a_set_another_left_waits_behind_its_refused_fire() {
        let a = sets(1)[0];
        let (p, next) = (
            crate::scheduler::ProcessId::from_u128(1),
            crate::scheduler::ProcessId::from_u128(3),
        );
        let mut refused = RefusedForRoom::default();
        refused.refused(of(p, &[a], 10));
        assert!(refused.behind(&of(next, &[a], 14)).is_some());
    }

    /// A pipeline's first fire is refused room at its flush while its
    /// later ones are already with the lane: none of them may post ahead
    /// of it. Six fires of one set reach the lane
    /// in order and the first is refused: the five after it are refused
    /// unfired before any flush, behind it. Once room comes and it fires,
    /// the five fire after it, in order. A fire of another set, another
    /// pipeline of the same process among them, passes meanwhile: the
    /// order is each pipeline's own.
    #[test]
    fn a_set_s_fires_behind_one_refused_room_wait_and_go_in_order() {
        let set = sets(2);
        let (ours, other) = (set[0], set[1]);
        let mut refused = RefusedForRoom::default();
        let fires: Vec<OrderFire> = (1..=6).map(|id| fire(ours, id)).collect();
        assert!(refused.behind(&fires[..1]).is_none());
        refused.refused(vec![fires[0].clone()]);
        let mut posted = Vec::new();
        for later in &fires[1..] {
            let why = refused
                .behind(std::slice::from_ref(later))
                .expect("a later fire of its set waits behind it");
            assert!(
                why.0.starts_with(BEHIND_SENT_BACK) && !why.0.contains("exhausted"),
                "{}",
                why.0
            );
            assert_eq!(why.1, [later.1], "it, the one held back");
        }
        assert!(
            refused.behind(&[fire(other, 9)]).is_none(),
            "another set's fire passes"
        );
        // Room comes: the refused fire goes again and fires, then the
        // others, in their order.
        for f in &fires {
            assert!(
                refused.behind(std::slice::from_ref(f)).is_none(),
                "fire {}",
                f.1
            );
            refused.fired(std::slice::from_ref(f));
            posted.push(f.1);
        }
        assert_eq!(posted, vec![1, 2, 3, 4, 5, 6]);
    }

    /// Fire 1 is refused room and 2 to 6, already with the lane, are sent
    /// back behind it. Room comes and 1 fires; 7, submitted fresh, reaches
    /// the lane before 2 to 6 are back: it waits behind them, and all post
    /// in order.
    #[test]
    fn a_fresh_fire_waits_behind_fires_still_on_their_way_back() {
        let ours = sets(1)[0];
        let mut refused = RefusedForRoom::default();
        let fires: Vec<OrderFire> = (1..=7).map(|id| fire(ours, id)).collect();
        refused.refused(vec![fires[0].clone()]);
        for later in &fires[1..6] {
            assert!(refused.behind(std::slice::from_ref(later)).is_some());
        }
        assert!(refused.behind(&fires[..1]).is_none(), "1 goes again");
        refused.fired(&fires[..1]);
        assert!(
            refused.behind(&fires[6..]).is_some(),
            "7, fresh, waits behind 2 to 6"
        );
        let mut posted = vec![1];
        for f in &fires[1..] {
            assert!(
                refused.behind(std::slice::from_ref(f)).is_none(),
                "fire {}",
                f.1
            );
            refused.fired(std::slice::from_ref(f));
            posted.push(f.1);
        }
        assert_eq!(posted, (1..=7).collect::<Vec<_>>());
    }

    /// A frame of p's 801 (behind p's 800, sent back) and q's 900 is sent
    /// back whole, naming 801 alone as held back: q's 900 goes again at
    /// once. q's 901, already with the lane, waits behind 900, which was
    /// sent back with the frame; once 900 fires, 901 goes.
    #[test]
    fn another_pipeline_s_fire_sent_back_goes_at_once_and_its_next_waits_for_it() {
        let set = sets(2);
        let (p, q) = (set[0], set[1]);
        let mut refused = RefusedForRoom::default();
        refused.refused(vec![fire(p, 800)]);
        let (_, behind) = refused
            .behind(&[fire(p, 801), fire(q, 900)])
            .expect("801 waits behind 800");
        assert_eq!(behind, [801], "q's 900 is not held back");
        assert!(
            refused.behind(&[fire(q, 901)]).is_some(),
            "901 waits behind 900"
        );
        assert!(refused.behind(&[fire(q, 900)]).is_none(), "900 goes");
        refused.fired(&[fire(q, 900)]);
        assert!(refused.behind(&[fire(q, 901)]).is_none(), "901 after it");
    }

    /// A frame the engine refused for where state lies (its chunks to be
    /// moved first) comes back unfired, as one refused room does: a later
    /// fire of its set, already with the lane, waits behind it.
    #[test]
    fn a_fire_refused_for_placement_holds_its_set_s_later_fires() {
        let set = sets(1)[0];
        let mut refused = RefusedForRoom::default();
        let refusal = LaunchRefusal {
            message: "placement".into(),
            placement: vec![3],
            behind: Vec::new(),
            unfired: vec![crate::engine::StepFire {
                submission: ::engine::Step {
                    lanes: vec![::engine::Lane::decode(0, 0, 1, 0)],
                    attachments: Vec::new(),
                    media: Vec::new(),
                    voxels: Vec::new(),
                    shape: None,
                },
                terminal_cells: Vec::new(),
                completions: Vec::new(),
                member_lanes: Vec::new(),
                instances: Vec::new(),
                fire_stamps: Vec::new(),
                pipelines: Vec::new(),
                lane_sets: Vec::new(),
                shapes: None,
            }],
        };
        refused.answered(vec![fire(set, 1)], &Err(refusal));
        assert!(
            refused.behind(&[fire(set, 2)]).is_some(),
            "2 waits behind 1"
        );
    }

    /// A refused fire that ends another way (its process cancelled, its
    /// pipeline failed) holds its set no longer.
    #[test]
    fn a_refused_fire_that_ends_unfired_holds_its_set_no_longer() {
        let set = sets(1)[0];
        let mut refused = RefusedForRoom::default();
        let first = fire(set, 1);
        refused.refused(vec![first.clone()]);
        assert!(refused.behind(&[fire(set, 2)]).is_some());
        first.2.reject_unsubmitted("cancelled");
        assert!(refused.behind(&[fire(set, 2)]).is_none());
    }

    /// A step of three requests' lanes, the middle one refused by the
    /// engine (a token past the vocabulary): its request fails alone, by
    /// the lane's name and as its own to change (the code a route answers
    /// 400 for leads the reason), and the other two go to the engine again,
    /// as they were, nothing of them run.
    #[test]
    fn a_refused_lane_fails_its_own_request_alone() {
        let lane = |token: u32| ::engine::Lane {
            tokens: vec![token],
            ..::engine::Lane::default()
        };
        let step = ::engine::Step {
            lanes: vec![lane(5), lane(200_000), lane(7)],
            ..::engine::Step::default()
        };
        let completions: Vec<_> = (1..=3)
            .map(|id| crate::engine::WorkItemCompletion::new(id, 0))
            .collect();
        let mut steps = vec![crate::engine::StepFire {
            submission: step.clone(),
            terminal_cells: Vec::new(),
            completions: completions.clone(),
            member_lanes: vec![0, 1, 2, 3],
            instances: (1..=3).map(::engine::InstanceId).collect(),
            fire_stamps: Vec::new(),
            pipelines: Vec::new(),
            lane_sets: Vec::new(),
            shapes: None,
        }];
        let what = ::engine::ports::out_of_range(&[200_000], 151_936).expect("past the table");
        let reason = format!("instance 2: {what}");
        let refused = [::engine::LaneFault {
            lane: 1,
            instance: Some(::engine::InstanceId(2)),
            reason: reason.clone(),
        }];
        let again = super::refuse_lanes(&mut steps, 0, vec![step], &refused).expect("refused");
        assert_eq!(again.len(), 1);
        let tokens: Vec<u32> = again[0]
            .lanes
            .iter()
            .flat_map(|l| l.tokens.clone())
            .collect();
        assert_eq!(tokens, [5, 7], "the other two lanes go again");
        assert_eq!(
            steps[0].instances,
            [::engine::InstanceId(1), ::engine::InstanceId(3)]
        );
        assert!(!completions[0].is_settled() && !completions[2].is_settled());
        assert!(
            completions[1].is_settled(),
            "the refused request is answered"
        );
        let mut refused = std::pin::pin!(completions[1].clone());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(Err(why)) = std::future::Future::poll(refused.as_mut(), &mut cx)
        else {
            panic!("the refused request failed");
        };
        let why = format!("{why:#}");
        assert!(
            why.contains(&format!(
                "engine: lane 1 refused: instance 2: [{}] token 200000",
                ::engine::REQUEST_REFUSED
            )),
            "{why}"
        );
    }
}
