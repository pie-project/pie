use crate::rt::Instant;
use std::collections::HashMap;
use std::sync::Arc;

use ::engine::{ChannelRegistration, Engine};

use crate::engine::verbs::serve;
use crate::engine::{
    BoundInstance, ChannelJoin, EngineBox, RegisteredChannel, SubmissionCompletion,
};
use crate::scheduler::ProcessId;
use anyhow::{Result, anyhow};

use super::stats::SchedulerStats;
use crate::store::roles::Pump;

use super::worker::{BindRespond, HostKvOp, PoolOp, PreLaunchCopy, QueuedItem};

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
    let stores = crate::store::registry::try_get(0, engine_idx)?;
    let shared = stores.shared.clone()?;
    // Read off the pool's lock: the kv store and the roles take it
    // themselves. Each lane's set's pages as its table stands now.
    let sets: std::collections::HashMap<
        crate::store::kv::page_table::WorkingSetId,
        Option<std::collections::HashSet<u32>>,
    > = crate::store::registry::with_kv_lock(&stores.kv, "slot-ref-check", |kv| {
        frame
            .steps
            .iter()
            .flat_map(|step| step.lane_sets.iter().flatten().copied())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .map(|ws| (ws, kv.device_refs_of(ws)))
            .collect()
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
    let pool = shared.lock().unwrap();
    let list = pool.list().map(|list| list.id);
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
            let reserve: Vec<(::engine::chunk::ShapeId, Vec<u32>)> = list
                .filter(|_| !lane.reserve.is_empty())
                .map(|shape| (shape, lane.reserve.clone()))
                .into_iter()
                .collect();
            let held = [
                ("its tables", pool.unassigned(&lane.tables)),
                ("its record", pool.unassigned(&fixed)),
                ("its reserve (its set's page table at submit)", pool.unassigned(&reserve)),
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
                let kv_refs = lane
                    .tables
                    .iter()
                    .filter(|(shape, _)| Some(*shape) == list)
                    .flat_map(|(_, refs)| refs.iter())
                    .chain(lane.reserve.iter());
                kv_refs
                    .copied()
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

/// Settles the completion of copy `token` as the engine told it ended:
/// landed, or failed, never counted as landed (its destination is not to
/// be trusted, its sources hold what they held).
fn tell_landing(
    broker: &crate::engine::CompletionBroker,
    engine_idx: usize,
    token: u64,
    landing: ::engine::Landing,
) {
    match landing {
        ::engine::Landing::Landed => broker.notify(token, waker::FIRST_COMPLETION_EPOCH),
        ::engine::Landing::Failed(why) => {
            tracing::warn!(engine_idx, token, %why, "a tier copy failed to land");
            broker.fail(token, waker::FIRST_COMPLETION_EPOCH, why);
        }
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
                QueuedItem::StandingAfter { response, .. } => {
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

/// The slots taken for one point behind serving ([`take_behind`]), held
/// by the store until [`give_behind`].
#[derive(Default)]
pub(crate) struct BehindTaken {
    /// The kv list's shape and each lane's refs of it.
    list: Option<(crate::store::slots::ShapeId, Vec<Vec<u32>>)>,
    /// The fresh records, one a lane.
    records: Vec<u32>,
    /// What the engine names them by.
    pub(crate) seats: Vec<::engine::BehindSeat>,
}

/// The slots one point behind serving asks for (`need`: its lanes and each
/// lane's rows), taken for the store as a working set's are: each lane's
/// kv pages and, where the load holds recurrent state, a fresh record. The
/// lowest claim on the pool there is: none is taken while a waiter is
/// short of a slot (any arrival or parked process comes first), and where
/// the free slots fall short, idle cache yields what is short of it, the
/// way it yields to running work (`KvStore::reclaim_cache`: its rows' order
/// and tiers, a set at a time, no more than what is short; the rs
/// checkpoints after), never a live, parked
/// or suspended set. Taken in full, or none (empty seats: the slice that
/// fires waits for a later idle turn). Nothing is waited on: the planner
/// never sees it.
pub(crate) fn take_behind(
    stores: &crate::store::registry::Stores,
    need: ::engine::BehindNeed,
) -> BehindTaken {
    let Some(shared) = stores.shared.clone() else {
        return BehindTaken::default();
    };
    let lanes = need.lanes as usize;
    // The pages each lane's rows take, and whether the load holds records.
    let (pages, records) = {
        let pool = shared.lock().unwrap();
        if pool.pool().waiting() {
            return BehindTaken::default();
        }
        let pages = pool
            .list()
            .map_or(0, |list| need.tokens.div_ceil(list.tokens.max(1)));
        (pages, pool.holds_records())
    };
    let attempt = || -> Option<BehindTaken> {
        let mut pool = shared.lock().unwrap();
        let mut taken = BehindTaken::default();
        if let Some((shape, n)) = pool.kv_takes(pages) {
            let mut all = Vec::with_capacity(lanes);
            for _ in 0..lanes {
                match pool.take_refs(shape, n) {
                    Some(refs) => all.push(refs),
                    None => {
                        for refs in &all {
                            pool.give_refs(shape, refs);
                        }
                        return None;
                    }
                }
            }
            taken.list = Some((shape, all));
        }
        if records {
            match pool.take_records(lanes) {
                Some(ids) => taken.records = ids,
                None => {
                    if let Some((shape, all)) = &taken.list {
                        for refs in all {
                            pool.give_refs(*shape, refs);
                        }
                    }
                    return None;
                }
            }
        }
        taken.seats = (0..lanes)
            .map(|at| ::engine::BehindSeat {
                pages: taken
                    .list
                    .as_ref()
                    .map(|(_, all)| all[at].clone())
                    .unwrap_or_default(),
                record: taken
                    .records
                    .get(at)
                    .map(|&id| pool.record_refs(id))
                    .unwrap_or_default(),
            })
            .collect();
        Some(taken)
    };
    if let Some(taken) = attempt() {
        return taken;
    }
    // Short: idle cache yields one point's worth, as it does to running
    // work; then once more.
    let short = (pages as usize).saturating_mul(lanes);
    let freed = crate::store::registry::with_kv_lock(&stores.kv, "behind-reclaim-idle", |kv| {
        kv.reclaim_cache(short, crate::policy::retention::Installed)
    });
    let rs_freed = if records {
        stores
            .rs
            .lock()
            .unwrap()
            .reclaim_cache(crate::policy::retention::Installed)
    } else {
        0
    };
    tracing::debug!(
        lanes,
        pages,
        freed,
        rs_freed,
        "measuring behind serving: idle cache yielded for one point's slots"
    );
    attempt().unwrap_or_default()
}

/// The slots [`take_behind`] took go back to the pool.
pub(crate) fn give_behind(stores: &crate::store::registry::Stores, taken: BehindTaken) {
    let Some(shared) = stores.shared.as_ref() else {
        return;
    };
    let mut pool = shared.lock().unwrap();
    if let Some((shape, all)) = &taken.list {
        for refs in all {
            pool.give_refs(*shape, refs);
        }
    }
    if !taken.records.is_empty() {
        pool.give_records(&taken.records);
    }
}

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
        let landed_tx = control_tx.clone();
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
                    launch_rx,
                    control_rx,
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

    /// The lane's next request, in the turn's order. With both queues
    /// empty the lane waits as its state says, never on a timer. It stays
    /// awake on the queues while it is `awake`: a fire of its own is owed
    /// its landing (which comes to it on the control queue), or fires it
    /// settled have not yet been acted on by its scheduler (which has not
    /// parked since), whose next launch follows from them. Either way the
    /// request that comes is taken with no wake. With neither, it sleeps in
    /// the select over both queues until one has a request.
    fn next_request(
        launch_rx: &crate::rt::channel::Receiver<LaneRequest>,
        control_rx: &crate::rt::channel::Receiver<LaneRequest>,
        turn: &mut LaneTurn,
        awake: impl Fn() -> bool,
        mut behind: impl FnMut() -> Option<std::time::Duration>,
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
        loop {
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
            sliced = behind();
            if sliced.is_some() {
                continue;
            }
            LANE_SLEEPS.fetch_add(1, Relaxed);
            let mut select = crate::rt::channel::Select::new();
            select.recv(launch_rx);
            select.recv(control_rx);
            select.ready();
        }
    }

    /// One slice of what the engine measures behind serving, where it has
    /// any: the slice's length where it fired. Where its next slice fires
    /// on the pool ([`::engine::Engine::behind_need`]), the slots one point
    /// takes are taken for it first ([`take_behind`]) and given back after.
    /// A fault in it ends that measuring, said; serving goes on.
    fn measure_behind(
        engine_idx: usize,
        engine: &mut Option<EngineBox>,
        arrived: &dyn Fn() -> bool,
    ) -> Option<std::time::Duration> {
        let engine = engine.as_mut()?;
        if !engine.measures_behind() {
            return None;
        }
        BEHIND_PENDING.store(true, std::sync::atomic::Ordering::Release);
        if !BEHIND_OPEN.load(std::sync::atomic::Ordering::Acquire) {
            if !BEHIND_SAID_EARLY.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(
                    engine_idx,
                    "behind serving: waiting: the runtime is not ready yet (each lane is turned \
                     at ready)"
                );
            }
            return None;
        }
        let began = Instant::now();
        let stores = crate::store::registry::try_get(0, engine_idx);
        // Behind work of any kind runs only while no process has work
        // outstanding (no pipeline open; idle cache, resting handles and
        // snapshots are no process) and no waiter is short of a slot: never
        // between the steps of live traffic. The last pipeline to park or
        // close turns the lanes ([`turn_behind`]).
        // ...and only once a grace of one served step has passed since the
        // last pipeline parked or closed (a back-to-back request opens
        // inside it); the turn delayed by it wakes the lane then.
        let rested = match crate::pipeline::idle_for() {
            Some(idle) => idle >= behind_grace(),
            None => crate::pipeline::none_active(),
        };
        let alone = rested
            && crate::pipeline::none_active()
            && !stores
                .as_ref()
                .and_then(|stores| stores.shared.as_ref())
                .is_some_and(|shared| shared.lock().unwrap().pool().waiting());
        if !alone {
            if !BEHIND_SAID_LIVE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(
                    engine_idx,
                    "behind serving: waiting: a process has work outstanding, the last one's grace \
                     is not spent, or a waiter is short of a slot"
                );
            }
            return None;
        }
        BEHIND_SAID_LIVE.store(false, std::sync::atomic::Ordering::Relaxed);
        // A point longer than one decode step waits for no live process:
        // nothing is taken for it before then.
        let taken = engine
            .behind_need()
            .filter(|need| alone || !need.long)
            .map(|need| {
                stores
                    .as_ref()
                    .map(|stores| take_behind(stores, need))
                    .unwrap_or_default()
            });
        let others = || SUBMITS.load(std::sync::atomic::Ordering::Acquire);
        let behind = ::engine::BehindServing {
            others: &others,
            arrived,
            seats: Some(
                taken
                    .as_ref()
                    .map_or(&[][..], |taken| taken.seats.as_slice()),
            ),
            step: Some(behind_grace()).filter(|step| !step.is_zero()),
        };
        let fired = engine.measure_behind(&behind);
        if let (Some(taken), Some(stores)) = (taken, stores.as_ref()) {
            give_behind(stores, taken);
        }
        match fired {
            Ok(true) => Some(began.elapsed()),
            Ok(false) => None,
            Err(error) => {
                tracing::warn!(
                    engine_idx,
                    %error,
                    "measuring behind serving failed; it stops, and the load serves on as it stood"
                );
                None
            }
        }
    }

    fn run(
        engine_idx: usize,
        mut engine: Option<EngineBox>,
        launch_rx: crate::rt::channel::Receiver<LaneRequest>,
        control_rx: crate::rt::channel::Receiver<LaneRequest>,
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
            if let Some(taps) = engine.taps() {
                taps.subscribe(crate::offload::stream::sink());
            }
            // A copy still landing settles its tracked completion here: the
            // runtime gives its source slots back only then.
            let landed = broker.clone();
            if let Some(tiers) = engine.tiers() {
                tiers.on_landed(std::sync::Arc::new(
                    move |token: u64, landing: ::engine::Landing| {
                        // A copy that failed leaves its data at its source: its
                        // completion settles failed, never landed, and the move
                        // waiting on it is taken back (`planner::exec`).
                        tell_landing(&landed, engine_idx, token, landing);
                        // The scheduler retires the copy's completion on its next
                        // turn: woken now, not at its idle backstop, so the move
                        // waiting on it commits (and its pages come back) at once.
                        if let Ok(handle) = crate::scheduler::scheduler_handle(engine_idx) {
                            let _ = handle.nudge();
                        }
                    },
                ));
            }
            let asynchronous = crate::engine::verbs::settles_asynchronously(engine.as_mut());
            if let Some(completion) = engine.completion()
                && asynchronous
            {
                completion.on_complete(std::sync::Arc::new(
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
                if let Some(completion) = engine.completion() {
                    completion.on_complete(std::sync::Arc::new(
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
        }
        let mut stash: Option<LaneRequest> = None;
        let mut lane_turn = LaneTurn::default();
        // The scheduler's parks when the lane last settled fires (a launch
        // settled inside the submit, or a step landed): until it parks
        // again it is acting on them.
        let mut settled_at: Option<u64> = None;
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
                        !launch_rx.is_empty()
                            || !control_rx.is_empty()
                            || !crate::pipeline::none_active()
                    };
                    let behind = || Self::measure_behind(engine_idx, &mut engine, &arrived);
                    match Self::next_request(&launch_rx, &control_rx, &mut lane_turn, awake, behind)
                    {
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
                                        &launch_rx,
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
                                    let unfired = if placement.is_empty() {
                                        Vec::new()
                                    } else {
                                        std::mem::take(&mut frame.steps)
                                    };
                                    LaunchRefusal {
                                        message,
                                        placement,
                                        unfired,
                                    }
                                })
                            }
                            None => Err(NO_BACKEND.to_string().into()),
                        };
                        // Refused for where state lies, nothing was read or
                        // written: its fires are fired again once the state
                        // moves, so none of their cells is failed.
                        if result.as_ref().is_err_and(|refusal| refusal.placement.is_empty()) {
                            let cells: Vec<_> = frame.terminal_cells().collect();
                            crate::engine::completion::settle(
                                &cells,
                                crate::engine::completion::TERMINAL_OUTCOME_FAILED,
                            );
                        }
                        result
                    }));
                    let panicked = served.is_err();
                    let _ = reply.send(
                        served.unwrap_or_else(|_| Err(LANE_PANICKED.to_string().into())),
                    );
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
                    if (::engine::StepDone { frame, step }) == ::engine::StepDone::WAKE {
                        if let Some(completion) = engine.as_mut().and_then(|e| e.completion())
                            && let Err(error) = completion.publish_landed()
                        {
                            tracing::error!(%error, "publishing landed steps on a wake");
                        }
                        return;
                    }
                    if step == 0
                        && let Some(at) = SUBMITTED_AT.lock().unwrap().remove(&frame.0)
                    {
                        note_step(at.elapsed().as_nanos() as u64);
                    }
                    // Taken, not read: a frame's steps land in any order (an
                    // engine tells a step with no instance from its device's
                    // completion, one with instances at a later harvest), and
                    // each step's reads go back at its own landing.
                    let (instances, reads) =
                        take_landing(&mut landed_instances, frame, step as usize)
                            .unwrap_or_default();
                    if let Some(engine) = engine.as_mut() {
                        if let Some(completion) = engine.completion()
                            && let Err(error) = completion.publish_landed()
                        {
                            tracing::error!(frame = frame.0, step, %error, "publishing a landed step");
                        }
                        let roles = roles.get_or_init(|| roles_of(engine_idx)).as_ref();
                        for instance in instances {
                            if let Err(error) =
                                crate::store::roles::pump(roles, instance, Pump::Out, || {
                                    channels.pump_out(engine.as_mut(), instance)
                                })
                            {
                                tracing::error!(frame = frame.0, step, %error, "channel take after landing");
                            }
                        }
                    }
                    // What the step named is read no more: let go under it,
                    // it goes back now.
                    if let Some(roles) = roles.get_or_init(|| roles_of(engine_idx)).as_ref() {
                        roles.lock().unwrap().landed(&reads);
                    }
                    tracing::debug!(frame = frame.0, step, "channels pumped out after landing");
                    settlements.settled(frame, step as usize, &outcome, &broker);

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
                Self::drain_poisoned(&launch_rx, &control_rx, engine, channels);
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
            | QueuedItem::FireFacts { .. }
            | QueuedItem::StandingAfter { .. } => LaneCommit::None,
        }
    }

    fn drain_poisoned(
        launch_rx: &crate::rt::channel::Receiver<LaneRequest>,
        control_rx: &crate::rt::channel::Receiver<LaneRequest>,
        engine: Option<EngineBox>,
        channels: ChannelJoin,
    ) {
        std::mem::forget(engine);
        drop(channels);
        let mut turn = LaneTurn::default();
        while let Ok(request) =
            Self::next_request(launch_rx, control_rx, &mut turn, || false, || None)
        {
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
        launch_rx: &crate::rt::channel::Receiver<LaneRequest>,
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
            && let Ok(queued) = launch_rx.try_recv()
        {
            if let LaneRequest::Launch { submission, .. } = &queued
                && let Some(first) = submission.steps.first()
                && let Some(completion) = engine.completion()
            {
                completion.expect_fire(&first.submission);
            }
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
                return Err(format!("vm memory flush: {error}"));
            }
            SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Release);
            let submit_result = engine.submit_wave(frame.wave_slot, &submitted);
            // A served step's time, for the grace behind work waits: the
            // submit itself where the engine settles inside it, else from
            // here to its first step's landing.
            match &submit_result {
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
            // The served census: each step the engine took, by the
            // treatment its stated shape names (`fires_folds`,
            // `fires_buffers` in the model status).
            if !ran.is_empty() {
                let live = engine.live();
                for step in &ran {
                    live.fired(step.shape);
                }
            }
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
                if !rest.is_empty() {
                    return Err(format!(
                        "the engine fired {fired} of a frame's {} steps and named no lane it \
                         refused",
                        fired + rest.len()
                    ));
                }
                break;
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
        Ok(completion)
    }

    fn execute_control(
        engine_idx: usize,
        engine: &mut Option<EngineBox>,
        channels: &mut ChannelJoin,
        broker: &crate::engine::CompletionBroker,
        item: QueuedItem,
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
                let prepared = backend(engine).and_then(|engine| {
                    Ok(serve(engine, Engine::programs, "prepare_program")?.prepare(&program)?)
                });
                let _ = response.send(prepared);
                LaneCommit::None
            }
            QueuedItem::FinishProgram { prepared, response } => {
                let registered = backend(engine).and_then(|engine| {
                    let program_id =
                        serve(engine, Engine::programs, "finish_program")?.finish(prepared)?;
                    // What an instance of it holds in the pool, asked once
                    // at registration. A program whose facts are not
                    // learned is released: the registration fails whole.
                    if let Some(roles) = roles_of(engine_idx)
                        && let Err(error) =
                            crate::store::roles::learn_program(&roles, &**engine, program_id)
                    {
                        let released = serve(engine, Engine::programs, "close_program")
                            .and_then(|programs| programs.close_program(program_id));
                        return Err(match released {
                            Ok(()) => anyhow!("its facts: {error}; released"),
                            Err(also) => anyhow!(
                                "its facts: {error}; and releasing program {program_id}: {also}"
                            ),
                        });
                    }
                    Ok(program_id)
                });
                let _ = response.send(registered);
                LaneCommit::None
            }
            QueuedItem::FireFacts { key, response } => {
                let asked = backend(engine).and_then(|engine| {
                    let facts = serve(engine, Engine::programs, "fire_facts")?
                        .fire_facts(key.program, &key.extents)?;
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
            QueuedItem::StandingAfter { binding, response } => {
                let asked = backend(engine).and_then(|engine| {
                    let total = serve(engine, Engine::programs, "standing_after")?
                        .standing_after(&binding)?;
                    // The booked total is the engine's as it stands: every
                    // bind and close books its total on this lane.
                    Ok(crate::store::registry::try_get(0, engine_idx)
                        .and_then(|s| s.shared)
                        .map_or(0, |shared| shared.lock().unwrap().standing_added(total)))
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
                let roles = roles_of(engine_idx);
                let held = crate::store::roles::held_by(&**engine, &plans);
                // Everything it takes of the pool first, its rings, its
                // guest state, its tables: a bind short of room is answered
                // so before it registers anything, and waits for room
                // (`bind_when_resident`) with nothing rolled back.
                let taken = crate::store::roles::take_bind(
                    roles.as_ref(),
                    &mut **engine,
                    &bind.binding,
                    |id| channels.engine_registered(id) || held.contains(&id),
                    pipeline_id,
                    |pid| {
                        crate::planner::planner_for(0, engine_idx)
                            .is_none_or(|planner| planner.is_resident(pid))
                    },
                )
                .and_then(|taken| {
                    match crate::store::roles::take_rings(roles.as_ref(), &mut **engine, &plans) {
                        Ok(rings) => Ok((taken, rings)),
                        Err(error) => {
                            if let (Some(taken), Some(roles)) = (taken, roles.as_ref()) {
                                roles.lock().unwrap().untake(taken);
                            }
                            Err(error)
                        }
                    }
                });
                let (taken, rings) = match taken {
                    Ok(taken) => taken,
                    Err(error) => {
                        let waits = crate::store::roles::waits_for_room(&error);
                        if response.send(Err(error)).is_err() {
                            Self::release_wait_slots([bind.pacing_wait_id]);
                        }
                        return LaneCommit::BindFinished { pipeline_id, waits };
                    }
                };
                let untake = |taken: Option<crate::store::roles::Taken>| {
                    if let (Some(taken), Some(roles)) = (taken, roles.as_ref()) {
                        roles.lock().unwrap().untake(taken);
                    }
                };
                let registered = match Self::register_channel_set(
                    engine,
                    engine_idx,
                    channels,
                    &plans,
                    rings,
                    pipeline_id,
                ) {
                    Ok(registered) => registered,
                    Err(error) => {
                        untake(taken);
                        if response.send(Err(error)).is_err() {
                            Self::release_wait_slots([bind.pacing_wait_id]);
                        }
                        return LaneCommit::BindFinished {
                            pipeline_id,
                            waits: false,
                        };
                    }
                };
                if response.is_closed() {
                    untake(taken);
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
                match Self::bind(engine, channels, &bind, roles.as_ref(), pipeline_id, taken) {
                    Ok((bound, standing)) => {
                        // Its program can be in a fire until it closes, and
                        // the engine's standing guest bytes are its total.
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
                    Err(error) => {
                        Self::rollback_channel_set(
                            engine,
                            channels,
                            &registered,
                            "register_channels_bind",
                            false,
                        );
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
                        PoolOp::CommitSegments(segments) => {
                            serve(engine, Engine::pool, "commit_segments")
                                .and_then(|pool| pool.commit(segments))
                        }
                        PoolOp::ReleaseSegments(segments) => {
                            serve(engine, Engine::pool, "release_segments")
                                .and_then(|pool| pool.release(segments))
                        }
                        PoolOp::CommitSpan(segments) => serve(engine, Engine::pool, "commit_span")
                            .and_then(|pool| pool.commit_span(segments)),
                        PoolOp::Rung { from, to } => serve(engine, Engine::pool, "set_rung")
                            .and_then(|pool| pool.set_rung(from, to)),
                        PoolOp::ReleaseSpan(segments) => {
                            serve(engine, Engine::pool, "release_span")
                                .and_then(|pool| pool.release_span(segments))
                        }
                        PoolOp::Evacuate(evacuation) => serve(engine, Engine::pool, "evacuate")
                            .and_then(|pool| pool.evacuate(&evacuation)),
                        PoolOp::SettleCopies => serve(engine, Engine::tiers, "settle_copies")
                            .and_then(|tiers| tiers.settle()),
                        PoolOp::CheckTable(runtime) => serve(engine, Engine::pool, "chunk_table")
                            .and_then(|pool| pool.chunk_table())
                            .and_then(|table| {
                                match crate::store::shared::programs::table_apart(
                                    table.as_slice(),
                                    &runtime,
                                ) {
                                    Some(apart) => Err(::engine::Error::Program(apart)),
                                    None => Ok(()),
                                }
                            }),
                        PoolOp::Rebind(rebind) => crate::store::roles::rebind(
                            roles_of(engine_idx).as_ref(),
                            &mut **engine,
                            rebind,
                            |engine, instance, pump| match pump {
                                Pump::In => channels.pump_in(engine, instance),
                                Pump::Out => channels.pump_out(engine, instance),
                            },
                        ),
                        PoolOp::FlushVm => {
                            crate::store::vm::flush_pending_ops(engine_idx, engine.as_mut())
                                .map(|_| ())
                        }
                    }
                    .map_err(anyhow::Error::from)
                });
                let _ = response.send(result);
                LaneCommit::None
            }
            QueuedItem::HostKv { op, response } => {
                let result = backend(engine).and_then(|engine| match op {
                    HostKvOp::Write(slots, bytes) => serve(engine, Engine::peers, "write_host_kv")
                        .and_then(|peers| peers.write(&slots, &bytes))
                        .map(|()| Vec::new())
                        .map_err(Into::into),
                    HostKvOp::CopyRead(copy, slots) => serve(engine, Engine::tiers, "copy_kv")
                        .and_then(|tiers| tiers.copy_kv(&copy))
                        .and_then(|()| serve(engine, Engine::peers, "read_host_kv"))
                        .and_then(|peers| peers.read(&slots))
                        .map_err(Into::into),
                    HostKvOp::Read(slots) => serve(engine, Engine::peers, "read_host_kv")
                        .and_then(|peers| peers.read(&slots))
                        .map_err(Into::into),
                    HostKvOp::ReadTier(slots) => serve(engine, Engine::tiers, "read_tier_slots")
                        .and_then(|tiers| tiers.read(&slots))
                        .map_err(Into::into),
                    HostKvOp::WriteTier(slots, bytes) => {
                        serve(engine, Engine::tiers, "write_tier_slots")
                            .and_then(|tiers| tiers.write(&slots, &bytes))
                            .map(|()| Vec::new())
                            .map_err(Into::into)
                    }
                    HostKvOp::TapGroups => {
                        let groups = engine.taps().and_then(|taps| taps.groups());
                        Ok(serde_json::to_vec(&groups).unwrap_or_default())
                    }
                    HostKvOp::WeightResidency(residency) => {
                        serve(engine, Engine::weights, "weight_residency")
                            .and_then(|weights| weights.set_residency(&residency))
                            .map(|held| serde_json::to_vec(&held).unwrap_or_default())
                            .map_err(Into::into)
                    }
                    HostKvOp::WeightUses => serve(engine, Engine::weights, "weight_uses")
                        .and_then(|weights| weights.uses())
                        .map(|uses| serde_json::to_vec(&uses).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::BeamList(instance, beam) => {
                        serve(engine, Engine::programs, "beam_list")
                            .and_then(|programs| programs.beam_list(instance, beam))
                            .map(|list| list.iter().flat_map(|page| page.to_le_bytes()).collect())
                            .map_err(Into::into)
                    }
                    HostKvOp::ReloadWeights(checkpoint) => {
                        serve(engine, Engine::weights, "reload_weights")
                            .and_then(|weights| weights.reload(&::engine::Reload { checkpoint }))
                            .map(|written| serde_json::to_vec(&written).unwrap_or_default())
                            .map_err(Into::into)
                    }
                    HostKvOp::ExportKvToPool {
                        pool_addr,
                        logical_keys,
                        pages,
                    } => serve(engine, Engine::peers, "export_kv_to_pool")
                        .and_then(|peers| peers.export_kv_to_pool(&pool_addr, &logical_keys, &pages))
                        .map(|meta| serde_json::to_vec(&meta).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::ImportKvFromPool {
                        pool_addr,
                        src_layouts,
                        logical_keys,
                        local_pages,
                    } => serve(engine, Engine::peers, "import_kv_from_pool")
                        .and_then(|peers| {
                            peers.import_kv_from_pool(
                                &pool_addr,
                                &src_layouts,
                                &logical_keys,
                                &local_pages,
                            )
                        })
                        .map(|transferred| serde_json::to_vec(&transferred).unwrap_or_default())
                        .map_err(Into::into),
                    HostKvOp::Layout => Ok(engine
                        .peers()
                        .and_then(|peers| peers.layout())
                        .and_then(|layout| serde_json::to_vec(&layout).ok())
                        .unwrap_or_default()),
                });
                let _ = response.send(result);
                LaneCommit::None
            }
            QueuedItem::CloseInstance { id, .. } => {
                let closed = backend(engine).and_then(|engine| {
                    serve(engine, Engine::programs, "close_instance")
                        .and_then(|programs| programs.close(id))
                        .map_err(anyhow::Error::from)
                });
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
                for id in ids {
                    let result = if !channels.contains(id) {
                        Err(anyhow!("channel {id} is unknown or stale"))
                    } else {
                        backend(engine).and_then(|engine| {
                            Self::close_channel(engine, id).map(|()| {
                                channels.remove(id);
                                if let Some(roles) = roles_of(engine_idx) {
                                    roles.lock().unwrap().close_channel(id);
                                }
                            })
                        })
                    };
                    if let Err(err) = result {
                        tracing::warn!(channel_id = id.0, ?err, "scheduler close_channel failed");
                    }
                }
                LaneCommit::None
            }
        }
    }

    fn bind(
        engine: &mut EngineBox,
        channels: &mut ChannelJoin,
        plan: &crate::engine::InstanceBindingPlan,
        roles: Option<&crate::store::roles::RolesHandle>,
        holder: Option<ProcessId>,
        taken: Option<crate::store::roles::Taken>,
    ) -> Result<(BoundInstance, u64)> {
        let bound =
            crate::store::roles::bind_taken(roles, &mut **engine, &plan.binding, holder, taken)?;
        let standing = bound.standing_guest_bytes;
        let bound = BoundInstance::new(&bound, plan.pacing_wait_id);
        channels.bind(bound.instance_id, plan.binding.channels.clone());
        Ok((bound, standing))
    }

    fn close_channel(engine: &mut EngineBox, id: ::engine::ChannelId) -> Result<()> {
        match serve(engine, Engine::channels, "close_channel")
            .and_then(|channels| channels.close(id))
        {
            Ok(()) | Err(engine::Error::Unsupported { .. }) => Ok(()),
            Err(error) => Err(anyhow::Error::from(error)),
        }
    }

    fn register_channel_set(
        engine: &mut EngineBox,
        engine_idx: usize,
        channels: &mut ChannelJoin,
        plans: &[ChannelRegistration],
        rings: Vec<Option<crate::store::roles::TakenRing>>,
        holder: Option<ProcessId>,
    ) -> Result<Vec<RegisteredChannel>> {
        let roles = roles_of(engine_idx);
        // Each plan's ring, taken before anything was registered.
        let mut rings = rings.into_iter();
        let mut registered = Vec::with_capacity(plans.len());
        let mut registered_ids = Vec::with_capacity(plans.len());
        let undo =
            |engine: &mut EngineBox, channels: &mut ChannelJoin, ids: &[::engine::ChannelId]| {
                for &channel_id in ids.iter().rev() {
                    if let Some(open) = engine.channels() {
                        let _ = open.close(channel_id);
                    }
                    channels.remove(channel_id);
                    if let Some(roles) = &roles {
                        roles.lock().unwrap().close_channel(channel_id);
                    }
                }
            };
        for plan in plans {
            let ring = rings.next().flatten();
            if channels.contains(plan.id) {
                undo(engine, channels, &registered_ids);
                crate::store::roles::untake_rings(
                    roles.as_ref(),
                    std::iter::once(ring).chain(rings).collect(),
                );
                return Err(anyhow!("channel {} is already registered", plan.id));
            }
            match crate::store::roles::register_taken(
                roles.as_ref(),
                &mut **engine,
                plan,
                holder,
                ring,
                |engine, plan| crate::engine::verbs::register_channel(engine, engine_idx, plan),
            ) {
                Ok(channel) => {
                    channels.insert(channel.clone(), plan.host_role);
                    registered_ids.push(plan.id);
                    registered.push(channel);
                }
                Err(cause) => {
                    undo(engine, channels, &registered_ids);
                    crate::store::roles::untake_rings(roles.as_ref(), rings.collect());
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
    broker: &crate::engine::CompletionBroker,
    plan: PreLaunchCopy,
) -> anyhow::Result<SubmissionCompletion> {
    match plan {
        PreLaunchCopy::Kv(plan) => {
            if matches!(plan.src, ::engine::transfer::MemoryDomain::Device { .. })
                && plan.src == plan.dst
                && plan.moves.is_empty()
                && plan.windowed.is_empty()
                && let Some(vm) = engine.vm_memory()
            {
                let pairs: Vec<(u32, u32)> = plan
                    .src_page_ids
                    .into_iter()
                    .zip(plan.dst_page_ids)
                    .collect();
                return crate::engine::verbs::settled(
                    vm.clone_pages(::engine::wire::PageKind::Kv, &pairs),
                );
            }
            crate::engine::verbs::settled(
                serve(engine, Engine::tiers, "copy_kv").and_then(|tiers| tiers.copy_kv(&plan)),
            )
        }
        PreLaunchCopy::ClonePages { kind, pairs } => crate::engine::verbs::settled(
            serve(engine, Engine::vm_memory, "clone_pages")
                .and_then(|vm| vm.clone_pages(kind, &pairs)),
        ),
        PreLaunchCopy::State(plan) => crate::engine::verbs::settled(
            serve(engine, Engine::tiers, "copy_state").and_then(|tiers| tiers.copy_state(&plan)),
        ),
        PreLaunchCopy::Slots(plan) => {
            let landing = broker.landing_completion(waker::FIRST_COMPLETION_EPOCH);
            if serve(engine, Engine::tiers, "copy_slots")?.copy_landing(&plan, landing.wait_id())? {
                Ok(SubmissionCompletion::ready())
            } else {
                Ok(landing)
            }
        }
    }
}

#[cfg(test)]
mod landing_tests {
    use super::*;

    use ::engine::chunk::{ShapeId, SlotCopy};
    use ::engine::fire::{FrameSubmission, FrameTicket};
    use ::engine::load::{LoadRequest, Loaded};
    use ::engine::transfer::MemoryDomain;
    use ::engine::{Engine, LandingSink};

    type Told = Arc<std::sync::Mutex<Option<LandingSink>>>;

    /// A tier copy that lands inside the call, or lands only when the test
    /// says so, through the sink the lane gave it.
    struct LateCopies {
        lands_in_call: bool,
        sink: Told,
        tokens: Arc<std::sync::Mutex<Vec<u64>>>,
    }

    impl ::engine::Engine for LateCopies {
        fn committed_covers(&self) -> &'static [&'static str] {
            &[]
        }

        fn measured_at_load(&self) -> Vec<String> {
            Vec::new()
        }

        fn skips_measuring(&self) -> bool {
            false
        }

        fn kind(&self) -> &'static str {
            "fake-late-copies"
        }

        fn load(&mut self, _request: LoadRequest) -> ::engine::Result<Loaded> {
            Err(::engine::Error::Load("no model".into()))
        }

        fn submit(&mut self, _frame: &FrameSubmission) -> ::engine::Result<FrameTicket> {
            unreachable!("nothing fires here")
        }

        fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
            Ok(())
        }

        fn programs(&mut self) -> Option<&mut dyn ::engine::Programs> {
            Some(self)
        }

        fn programs_ref(&self) -> Option<&dyn ::engine::Programs> {
            Some(self)
        }

        fn pool(&mut self) -> Option<&mut dyn ::engine::Pool> {
            Some(self)
        }

        fn tiers(&mut self) -> Option<&mut dyn ::engine::Tiers> {
            Some(self)
        }
    }

    impl ::engine::Programs for LateCopies {
        fn prepare(
            &mut self,
            _registration: &::engine::program::ProgramRegistration,
        ) -> ::engine::Result<::engine::ProgramCompile> {
            Err(::engine::Error::unsupported(self.kind(), "prepare_program"))
        }

        fn finish(
            &mut self,
            _prepared: ::engine::Prepared,
        ) -> ::engine::Result<::engine::ProgramId> {
            Err(::engine::Error::unsupported(self.kind(), "finish_program"))
        }

        fn close_program(&mut self, _program: ::engine::ProgramId) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "close_program"))
        }

        fn register(
            &mut self,
            _registration: &::engine::ProgramRegistration,
        ) -> ::engine::Result<::engine::ProgramId> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "register_program",
            ))
        }

        fn bind(
            &mut self,
            _binding: &::engine::InstanceBinding,
        ) -> ::engine::Result<::engine::BoundInstance> {
            Err(::engine::Error::unsupported(self.kind(), "bind_instance"))
        }

        fn close(&mut self, _id: ::engine::InstanceId) -> ::engine::Result<u64> {
            Err(::engine::Error::unsupported(self.kind(), "close_instance"))
        }

        fn adapter(
            &mut self,
            _registration: &::engine::adapter::AdapterRegistration,
        ) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "register_adapter",
            ))
        }
    }

    impl ::engine::Pool for LateCopies {
        fn chunk_table(&self) -> ::engine::Result<::engine::chunk::ChunkTable> {
            Err(::engine::Error::unsupported(self.kind(), "chunk_table"))
        }

        fn commit(&mut self, _segments: u32) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "commit_segments"))
        }

        fn release(&mut self, _segments: u32) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "release_segments",
            ))
        }

        fn evacuate(&mut self, _evacuation: &::engine::chunk::Evacuation) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "evacuate"))
        }
    }

    impl ::engine::Tiers for LateCopies {
        fn copy(&mut self, _copy: &SlotCopy) -> ::engine::Result<()> {
            Ok(())
        }

        /// A test engine's copies land inside the call: nothing to wait for.
        fn settle(&mut self) -> ::engine::Result<()> {
            Ok(())
        }

        fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> ::engine::Result<bool> {
            ::engine::Tiers::copy(self, copy)?;
            self.tokens.lock().unwrap().push(token);
            Ok(self.lands_in_call)
        }

        fn on_landed(&mut self, sink: LandingSink) {
            *self.sink.lock().unwrap() = Some(sink);
        }

        fn read(
            &mut self,
            _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
        ) -> ::engine::Result<Vec<u8>> {
            Err(::engine::Error::unsupported(self.kind(), "read_tier_slots"))
        }

        fn write(
            &mut self,
            _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
            _bytes: &[u8],
        ) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "write_tier_slots",
            ))
        }

        fn copy_kv(&mut self, _copy: &::engine::KvCopy) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "copy_kv"))
        }
    }

    fn park() -> PreLaunchCopy {
        PreLaunchCopy::Slots(SlotCopy {
            shape: ShapeId(0),
            src: MemoryDomain::Device {
                ordinal: 0,
                reach: ::engine::DeviceReach::Peer,
            },
            dst: MemoryDomain::HostPinned,
            slots: vec![(3, 0), (4, 1)],
            runs: Vec::new(),
        })
    }

    /// The engine, the tokens of its copies, and the sink the lane gave it.
    fn engine(
        lands_in_call: bool,
        broker: &crate::engine::CompletionBroker,
    ) -> (EngineBox, Arc<std::sync::Mutex<Vec<u64>>>, Told) {
        let tokens: Arc<std::sync::Mutex<Vec<u64>>> = Arc::default();
        let sink: Told = Arc::default();
        let mut engine = LateCopies {
            lands_in_call,
            sink: Arc::clone(&sink),
            tokens: Arc::clone(&tokens),
        };
        let told = broker.clone();
        <LateCopies as ::engine::Tiers>::on_landed(
            &mut engine,
            Arc::new(move |token, landing| {
                tell_landing(&told, 0, token, landing);
            }),
        );
        (Box::new(engine), tokens, sink)
    }

    /// A copy told failed (`engine::Landing::Failed`) settles failed by
    /// name, never as landed: what waits on it takes its move back from the
    /// sources, which hold what they held.
    #[test]
    fn a_copy_told_failed_never_settles_as_landed() {
        let broker = crate::engine::CompletionBroker::new();
        let (mut late, tokens, sink) = engine(false, &broker);
        let completion =
            copy_settled_on_landing(&mut late, &broker, park()).expect("the copy is taken");
        let token = tokens.lock().unwrap()[0];
        let sink = sink.lock().unwrap().clone().expect("the lane gave a sink");
        sink(token, ::engine::Landing::Failed("event faulted".into()));
        let settled = completion.check().expect("settled");
        let error = settled.expect_err("failed, not landed");
        assert!(
            error
                .downcast_ref::<crate::engine::completion::CopyLandingFailed>()
                .is_some(),
            "{error:#}"
        );
    }
}

#[cfg(test)]
mod behind_tests {
    use super::*;

    /// The behind tests read the process-wide pipeline count: one at a time.
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use ::engine::Engine;
    use ::engine::chunk::SlotCopy;
    use ::engine::fire::{FrameSubmission, FrameTicket};
    use ::engine::load::{LoadRequest, Loaded};

    /// An engine with work left behind serving, counting the slices it ran.
    struct Pending(Arc<std::sync::atomic::AtomicUsize>);

    impl ::engine::Engine for Pending {
        fn committed_covers(&self) -> &'static [&'static str] {
            &[]
        }

        fn measured_at_load(&self) -> Vec<String> {
            Vec::new()
        }

        fn skips_measuring(&self) -> bool {
            false
        }

        fn kind(&self) -> &'static str {
            "fake-behind"
        }

        fn load(&mut self, _request: LoadRequest) -> ::engine::Result<Loaded> {
            Err(::engine::Error::Load("no model".into()))
        }

        fn submit(&mut self, _frame: &FrameSubmission) -> ::engine::Result<FrameTicket> {
            unreachable!("nothing fires here")
        }

        fn measures_behind(&self) -> bool {
            true
        }

        fn measure_behind(
            &mut self,
            _behind: &::engine::BehindServing<'_>,
        ) -> ::engine::Result<bool> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(true)
        }

        fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
            Ok(())
        }

        fn programs(&mut self) -> Option<&mut dyn ::engine::Programs> {
            Some(self)
        }

        fn programs_ref(&self) -> Option<&dyn ::engine::Programs> {
            Some(self)
        }

        fn pool(&mut self) -> Option<&mut dyn ::engine::Pool> {
            Some(self)
        }

        fn tiers(&mut self) -> Option<&mut dyn ::engine::Tiers> {
            Some(self)
        }
    }

    impl ::engine::Programs for Pending {
        fn prepare(
            &mut self,
            _registration: &::engine::program::ProgramRegistration,
        ) -> ::engine::Result<::engine::ProgramCompile> {
            Err(::engine::Error::unsupported(self.kind(), "prepare_program"))
        }

        fn finish(
            &mut self,
            _prepared: ::engine::Prepared,
        ) -> ::engine::Result<::engine::ProgramId> {
            Err(::engine::Error::unsupported(self.kind(), "finish_program"))
        }

        fn close_program(&mut self, _program: ::engine::ProgramId) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "close_program"))
        }

        fn register(
            &mut self,
            _registration: &::engine::ProgramRegistration,
        ) -> ::engine::Result<::engine::ProgramId> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "register_program",
            ))
        }

        fn bind(
            &mut self,
            _binding: &::engine::InstanceBinding,
        ) -> ::engine::Result<::engine::BoundInstance> {
            Err(::engine::Error::unsupported(self.kind(), "bind_instance"))
        }

        fn close(&mut self, _id: ::engine::InstanceId) -> ::engine::Result<u64> {
            Err(::engine::Error::unsupported(self.kind(), "close_instance"))
        }

        fn adapter(
            &mut self,
            _registration: &::engine::adapter::AdapterRegistration,
        ) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "register_adapter",
            ))
        }
    }

    impl ::engine::Pool for Pending {
        fn chunk_table(&self) -> ::engine::Result<::engine::chunk::ChunkTable> {
            Err(::engine::Error::unsupported(self.kind(), "chunk_table"))
        }

        fn commit(&mut self, _segments: u32) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "commit_segments"))
        }

        fn release(&mut self, _segments: u32) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "release_segments",
            ))
        }

        fn evacuate(&mut self, _evacuation: &::engine::chunk::Evacuation) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "evacuate"))
        }
    }

    impl ::engine::Tiers for Pending {
        fn copy(&mut self, _copy: &SlotCopy) -> ::engine::Result<()> {
            Ok(())
        }

        fn settle(&mut self) -> ::engine::Result<()> {
            Ok(())
        }

        fn copy_landing(&mut self, _copy: &SlotCopy, _token: u64) -> ::engine::Result<bool> {
            Ok(true)
        }

        fn read(
            &mut self,
            _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
        ) -> ::engine::Result<Vec<u8>> {
            Err(::engine::Error::unsupported(self.kind(), "read_tier_slots"))
        }

        fn write(
            &mut self,
            _slots: &[(::engine::chunk::ShapeId, Vec<u32>)],
            _bytes: &[u8],
        ) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(
                self.kind(),
                "write_tier_slots",
            ))
        }

        fn copy_kv(&mut self, _copy: &::engine::KvCopy) -> ::engine::Result<()> {
            Err(::engine::Error::unsupported(self.kind(), "copy_kv"))
        }
    }

    /// While a process has work outstanding (a pipeline open), the lane runs
    /// none of an engine's behind work, whatever the engine states: never
    /// between the steps of live traffic.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "the lock guards no state, so a holder that panicked left none half-written"
    )]
    fn behind_work_waits_while_a_pipeline_is_open() {
        let _alone = ALONE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        open_behind();
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut engine: Option<EngineBox> = Some(Box::new(Pending(Arc::clone(&ran))));
        let live = crate::pipeline::Pipeline::new();
        assert!(!crate::pipeline::none_active(), "an open pipeline is live");
        let sliced = Lane::measure_behind(usize::MAX, &mut engine, &|| false);
        assert!(
            sliced.is_none(),
            "no slice while a process has work outstanding"
        );
        assert_eq!(ran.load(std::sync::atomic::Ordering::Relaxed), 0);
        drop(live);
    }

    /// A pipeline that closed just before ready (the load's warm run) turned
    /// no lane: ready turns each lane again once its grace is spent, so an
    /// idle server takes up its behind work.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "the lock guards no state, so a holder that panicked left none half-written"
    )]
    fn ready_turns_the_lanes_again_after_the_warm_run_s_grace() {
        use std::sync::atomic::Ordering::Relaxed;
        let _alone = ALONE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        BEHIND_OPEN.store(false, Relaxed);
        BEHIND_PENDING.store(true, Relaxed);
        note_step(60_000_000);
        drop(crate::pipeline::Pipeline::new());
        let (tx, rx) = crate::rt::channel::unbounded();
        LANES.lock().unwrap().push(tx);
        let opened = crate::pipeline::opened();
        open_behind();
        assert!(
            matches!(rx.try_recv(), Ok(LaneRequest::Behind)),
            "ready's own turn"
        );
        let again = rx.recv_timeout(std::time::Duration::from_secs(30));
        if crate::pipeline::none_active() && crate::pipeline::opened() == opened {
            assert!(
                matches!(again, Ok(LaneRequest::Behind)),
                "the turn after the grace"
            );
        }
    }

    /// After the last pipeline closes, behind work waits a grace of the
    /// longest recent served step: a request opening inside it pays no
    /// slice; past it, the work runs (a slice at a time).
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "the lock guards no state, so a holder that panicked left none half-written"
    )]
    fn behind_work_waits_a_served_step_after_the_last_pipeline_closes() {
        let _alone = ALONE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        open_behind();
        note_step(60_000_000);
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut engine: Option<EngineBox> = Some(Box::new(Pending(Arc::clone(&ran))));
        drop(crate::pipeline::Pipeline::new());
        if !crate::pipeline::none_active() {
            // Another test holds a pipeline: nothing to read here.
            return;
        }
        // Inside the grace nothing runs: read where the measure is known
        // to have fallen inside it (the grace is still unspent after it).
        let inside = Lane::measure_behind(usize::MAX, &mut engine, &|| false);
        let unspent = crate::pipeline::idle_for().is_some_and(|idle| idle < behind_grace());
        if unspent {
            assert!(inside.is_none(), "inside the grace, nothing runs");
            assert_eq!(ran.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
        // Past it, a slice runs: wait for the grace to be spent, not for a
        // fixed time.
        let spent = || crate::pipeline::idle_for().is_some_and(|idle| idle >= behind_grace());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !spent() && crate::pipeline::none_active() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if spent() && crate::pipeline::none_active() {
            let before = ran.load(std::sync::atomic::Ordering::Relaxed);
            assert!(
                Lane::measure_behind(usize::MAX, &mut engine, &|| false).is_some(),
                "past the grace, a slice runs"
            );
            assert_eq!(
                ran.load(std::sync::atomic::Ordering::Relaxed),
                before + 1,
                "one slice a turn"
            );
        }
    }
}
