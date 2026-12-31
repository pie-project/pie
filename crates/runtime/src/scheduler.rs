pub(crate) mod batch;
pub mod cohort;
pub(crate) mod dispatch;
pub(crate) mod fire_plan;
pub(crate) mod frame;
pub(crate) mod give_back;
pub mod lane;
pub(crate) mod probe;
pub(crate) mod stats;
pub mod worker;

pub use frame::FrameStamp;
pub(crate) use give_back::{FireGiveBack, KvEpochs};

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Result, anyhow};

pub(crate) use dispatch::{clone_pages_tracked, close_channels, register_channels_bind_classified};
pub use stats::AggregateStats;
pub use worker::BatchScheduler;
use worker::SchedulerHandle;

use crate::engine::EngineId;

pub type ProcessId = uuid::Uuid;

#[derive(Clone)]
pub(crate) struct ControlCompletion {
    inner: Arc<ControlCompletionState>,
}

struct ControlCompletionState {
    result: Mutex<Option<std::result::Result<(), String>>>,
    notify: tokio::sync::Notify,
}

impl ControlCompletion {
    fn new() -> Self {
        Self {
            inner: Arc::new(ControlCompletionState {
                result: Mutex::new(None),
                notify: tokio::sync::Notify::new(),
            }),
        }
    }

    pub(crate) async fn wait(&self) -> Result<()> {
        loop {
            if let Some(result) = self.inner.result.lock().unwrap().clone() {
                return result.map_err(anyhow::Error::msg);
            }
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.inner.result.lock().unwrap().clone() {
                return result.map_err(anyhow::Error::msg);
            }
            notified.await;
        }
    }

    fn resolve(&self, result: &Result<()>) {
        let result = result
            .as_ref()
            .map(|_| ())
            .map_err(|error| format!("{error:#}"));
        *self.inner.result.lock().unwrap() = Some(result);
        self.inner.notify.notify_waiters();
    }
}

fn handle_registry() -> &'static RwLock<Vec<Option<SchedulerHandle>>> {
    static REGISTRY: std::sync::OnceLock<RwLock<Vec<Option<SchedulerHandle>>>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

pub(crate) fn install_scheduler_handle(engine_id: usize, scheduler: SchedulerHandle) {
    let mut handles = handle_registry().write().unwrap();
    if handles.len() <= engine_id {
        handles.resize_with(engine_id + 1, || None);
    }
    handles[engine_id] = Some(scheduler);
}

pub(crate) fn clear_scheduler_handle(engine_id: usize) {
    let mut handles = handle_registry().write().unwrap();
    if let Some(slot) = handles.get_mut(engine_id) {
        *slot = None;
    }
}

// A test's own scheduler for an engine, on its thread alone
// ([`worker::test_lane::TestLane`]): the copies and pool requests its
// planner and stores submit reach the test, never a lane of another test.
#[cfg(test)]
thread_local! {
    static TEST_HANDLES: std::cell::RefCell<Vec<(usize, SchedulerHandle)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Puts `handle` (or, `None`, takes it off) as `engine_id`'s scheduler on
/// this thread only.
#[cfg(test)]
pub(crate) fn set_test_handle(engine_id: usize, handle: Option<SchedulerHandle>) {
    TEST_HANDLES.with(|handles| {
        let mut handles = handles.borrow_mut();
        handles.retain(|(engine, _)| *engine != engine_id);
        if let Some(handle) = handle {
            handles.push((engine_id, handle));
        }
    });
}

pub(crate) fn scheduler_handle(engine_id: usize) -> Result<SchedulerHandle> {
    #[cfg(test)]
    if let Some(handle) = TEST_HANDLES.with(|handles| {
        handles
            .borrow()
            .iter()
            .find(|(engine, _)| *engine == engine_id)
            .map(|(_, handle)| handle.clone())
    }) {
        return Ok(handle);
    }
    handle_registry()
        .read()
        .unwrap()
        .get(engine_id)
        .and_then(|slot| slot.clone())
        .ok_or_else(|| anyhow!("engine {engine_id} has no scheduler"))
}

/// A snapshot's save or load, told to the shards as ended when it goes: done,
/// failed, or its caller gone.
#[cfg(not(target_arch = "wasm32"))]
struct SlotJob {
    handle: SchedulerHandle,
    job: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for SlotJob {
    fn drop(&mut self) {
        self.handle.end_slots(self.job);
    }
}

/// Asks `turn` again until each shard has done what is asked of the snapshot
/// job it is given: a turn at a time, the fires between them.
#[cfg(not(target_arch = "wasm32"))]
async fn slot_turns<T: serde::de::DeserializeOwned>(
    engine_id: usize,
    turn: impl Fn(u64) -> worker::HostKvOp,
) -> Result<T> {
    use ::engine::wire::SlotsTurn;
    static JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let of = SlotJob {
        handle: scheduler_handle(engine_id)?,
        job: JOBS.fetch_add(1, Ordering::Relaxed),
    };
    loop {
        match serde_json::from_slice(&of.handle.host_kv(turn(of.job)).await?)? {
            SlotsTurn::Done(answer) => return Ok(answer),
            SlotsTurn::Again { waits: false } => {}
            SlotsTurn::Again { waits: true } => {
                crate::rt::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        }
    }
}

/// Each shard keeps its share of a snapshot's units in its own store under
/// space `space`: each shard's `(digest, bytes, fresh)`, in id order.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn save_slots(
    engine_id: usize,
    space: String,
    snapshot: String,
    slots: Vec<(::engine::wire::PageKind, Vec<u32>)>,
) -> Result<Vec<([u8; 32], u64, u64)>> {
    slot_turns(engine_id, |job| worker::HostKvOp::SaveSlots {
        job,
        space: space.clone(),
        snapshot: snapshot.clone(),
        slots: slots.clone(),
    })
    .await
}

/// Each shard writes its kept share of a snapshot into fresh logical ids.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn load_slots(
    engine_id: usize,
    space: String,
    snapshot: String,
    slots: Vec<(::engine::wire::PageKind, Vec<u32>)>,
    digests: Vec<[u8; 32]>,
) -> Result<()> {
    slot_turns(engine_id, |job| worker::HostKvOp::LoadSlots {
        job,
        space: space.clone(),
        snapshot: snapshot.clone(),
        slots: slots.clone(),
        digests: digests.clone(),
    })
    .await
}

/// Each shard gives back its share of a snapshot.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn drop_slots(engine_id: usize, space: String, snapshot: String) -> Result<()> {
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::DropSlots { space, snapshot })
        .await
        .map(drop)
}

/// Exports resident KV pages directly from the shard(s) to a TCP `pie-pool`
/// without routing raw KV bytes through the Runtime process.
pub(crate) async fn export_kv_to_pool(
    engine_id: usize,
    pool_addr: String,
    logical_keys: Vec<[u8; 32]>,
    pages: Vec<u32>,
) -> Result<(u64, Vec<state::ShardLayout>)> {
    let answer = scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::ExportKvToPool {
            pool_addr,
            logical_keys,
            pages,
        })
        .await?;
    Ok(serde_json::from_slice(&answer)?)
}

/// Imports and reshards KV pages directly from a TCP `pie-pool` into the
/// shard(s) without routing raw KV bytes through the Runtime process.
pub(crate) async fn import_kv_from_pool(
    engine_id: usize,
    pool_addr: String,
    src_layouts: Vec<state::ShardLayout>,
    logical_keys: Vec<[u8; 32]>,
    local_pages: Vec<u32>,
) -> Result<u64> {
    let answer = scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::ImportKvFromPool {
            pool_addr,
            src_layouts,
            logical_keys,
            local_pages,
        })
        .await?;
    Ok(serde_json::from_slice(&answer)?)
}

pub(crate) fn schedulers() -> Vec<SchedulerHandle> {
    handle_registry()
        .read()
        .unwrap()
        .iter()
        .flatten()
        .cloned()
        .collect()
}

pub(crate) async fn reload_weights(
    scheduler: &SchedulerHandle,
    path: &std::path::Path,
) -> Result<::engine::Reloaded> {
    let answer = scheduler
        .host_kv(worker::HostKvOp::ReloadWeights(path.to_path_buf()))
        .await?;
    Ok(serde_json::from_slice(&answer)?)
}

pub(crate) async fn pool(engine_id: usize, op: worker::PoolOp) -> Result<()> {
    scheduler_handle(engine_id)?.pool(op).await
}

/// Synchronously flushes pending `VmTracker` mutations (`AllocPages`/`PinPages`/etc.)
/// on `engine_id`'s lane before shard-side data-plane operations reference those pages.
pub(crate) async fn flush_vm(engine_id: usize) -> Result<()> {
    pool(engine_id, worker::PoolOp::FlushVm).await
}

/// Has `engine_id`'s shards look at their memory budget, behind the fires
/// queued before it.
pub(crate) async fn look_at_budget(engine_id: usize) -> Result<()> {
    pool(engine_id, worker::PoolOp::LookAtBudget).await
}

pub(crate) async fn pin_vm(
    engine_id: usize,
    ops: Vec<::engine::wire::ShardMutation>,
) -> Result<()> {
    pool(engine_id, worker::PoolOp::PinVm(ops)).await
}

/// Queues a non-blocking `PoolOp::FlushVm` on `engine_id`'s lane so pending
/// `VmTracker` mutations (e.g. `UnpinPages { mode: Preserve }` from Worker PLEX
/// active-pin debt preemption) flush promptly even without an incoming `Fire`.
pub(crate) fn flush_vm_nonblocking(engine_id: usize) {
    if let Ok(handle) = scheduler_handle(engine_id) {
        handle.pool_nonblocking(worker::PoolOp::FlushVm);
    }
}

/// Forgets the boot's schedulers and what their engines answered, for
/// [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    handle_registry().write().unwrap().clear();
    FRAME_SIZE.store(0, Ordering::Relaxed);
    HOST_COVER.store(0, Ordering::Relaxed);
    RING_CELLS.store(0, Ordering::Relaxed);
    FRAME_CEILING.store(0, Ordering::Relaxed);
    frame::reset();
    lane::reset();
    worker::BACKSTOP_RETIREMENTS.store(0, Ordering::Relaxed);
}

pub fn configured_frame_size() -> usize {
    match FRAME_SIZE.load(Ordering::Relaxed) {
        0 => DEFAULT_FRAME_SIZE,
        k => k,
    }
}

pub fn set_frame_size(frame_size: usize) {
    FRAME_SIZE.store(frame_size, Ordering::Relaxed);
}

const DEFAULT_FRAME_SIZE: usize = 2;
static FRAME_SIZE: AtomicUsize = AtomicUsize::new(0);

pub fn configured_submit_depth() -> usize {
    ::engine::runahead::Runahead::unstaged(
        u8::try_from(configured_dispatch_depth()).unwrap_or(u8::MAX),
    )
    .submit_depth(host_cover())
}

/// The frames a lane's guest turnaround hides behind past the ones in
/// flight, as measured at load: the turnaround (a frame's landing to the
/// lane's next submit) over one frame's device time, rounded up, on a warm
/// run of the standard sampler before ready (`bootstrap`). The frame seal
/// waits for every lane, so too little cover idles the device: at one frame
/// of cover, 256 requests of 1024 in / 256 out on Gemma-4-31B held 378 of
/// 525 seals with the device idle; at three, 17. 0 until measured (the
/// prewarm's registrations compile the same code at any capacity, and the
/// warm run itself runs at depth 1). Held to what the engines' rings hold
/// at the frame size and depth of now ([`most_cover`]), whatever was set:
/// no channel a request takes ([`channel_capacity`]) is past a ring.
pub fn host_cover() -> usize {
    HOST_COVER
        .load(Ordering::Relaxed)
        .min(most_cover().unwrap_or(0))
}

/// Sets the measured cover (bootstrap, before ready).
pub fn set_host_cover(cover: usize) {
    HOST_COVER.store(cover, Ordering::Relaxed);
}

static HOST_COVER: AtomicUsize = AtomicUsize::new(0);

/// The most cells one channel's ring holds on every engine of the load
/// (the least an engine states, [`::engine::Capabilities::ring_cells`]);
/// `None` where none states a bound.
pub fn ring_cells() -> Option<u32> {
    match RING_CELLS.load(Ordering::Relaxed) {
        0 => None,
        cells => u32::try_from(cells).ok(),
    }
}

/// Sets the engines' bound on a ring (bootstrap, before any channel).
pub fn set_ring_cells(cells: Option<u32>) {
    RING_CELLS.store(cells.map_or(0, |c| c as usize), Ordering::Relaxed);
}

static RING_CELLS: AtomicUsize = AtomicUsize::new(0);

/// The most cover a request's channel fits the engines' rings with at the
/// frame size and dispatch depth of now
/// ([`::engine::runahead::Runahead::most_cover`]): `None` where the frames
/// in flight alone do not fit, `usize::MAX` where no engine bounds a ring.
pub fn most_cover() -> Option<usize> {
    ::engine::runahead::Runahead::unstaged(
        u8::try_from(configured_dispatch_depth()).unwrap_or(u8::MAX),
    )
    .most_cover(configured_frame_size(), ring_cells())
}

pub fn set_dispatch_depth(depth: usize) {
    frame::set_dispatch_depth(depth);
}

pub fn configured_dispatch_depth() -> usize {
    frame::configured_dispatch_depth()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconfigureRefused {
    Busy(usize),
    /// A frame size past the load's (its run-ahead window was laid for it).
    PastCeiling {
        asked: usize,
        ceiling: usize,
    },
    /// A frame size whose frames in flight alone take more cells than the
    /// engines' rings hold.
    PastRing {
        asked: usize,
        cells: u32,
    },
}

impl std::fmt::Display for ReconfigureRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(n) => write!(
                f,
                "{n} process(es) still live; these knobs can only change while \
                 the runtime is idle"
            ),
            Self::PastCeiling { asked, ceiling } => write!(
                f,
                "a frame size of {asked} is past the load's {ceiling}, which its \
                 run-ahead window was laid for; load at the larger frame size"
            ),
            Self::PastRing { asked, cells } => write!(
                f,
                "a frame size of {asked} at {} frames in flight takes more than the {cells} \
                 cells the engines' channel rings hold",
                configured_dispatch_depth()
            ),
        }
    }
}

impl std::error::Error for ReconfigureRefused {}

/// Sets the frame size while the runtime is idle. The dispatch depth is
/// the engines' stated frames in flight
/// ([`::engine::Capabilities::frames_in_flight`]) and changes only with a
/// load: a sweep over it reloads the engine at each depth.
pub fn reconfigure(frame_size: usize) -> Result<(), ReconfigureRefused> {
    let live = crate::inferlet::process::live_count();
    if live > 0 {
        return Err(ReconfigureRefused::Busy(live));
    }
    let ceiling = frame_ceiling();
    if frame_size > ceiling {
        return Err(ReconfigureRefused::PastCeiling {
            asked: frame_size,
            ceiling,
        });
    }
    if let Some(cells) = ring_cells() {
        let frames = ::engine::runahead::Runahead::unstaged(
            u8::try_from(configured_dispatch_depth()).unwrap_or(u8::MAX),
        );
        if frames.most_cover(frame_size, Some(cells)).is_none() {
            return Err(ReconfigureRefused::PastRing {
                asked: frame_size,
                cells,
            });
        }
    }
    set_frame_size(frame_size);
    Ok(())
}

/// The load's largest frame size: the frame size it boots at, which its
/// run-ahead window is laid for; a reconfigure stays at or under it.
pub fn frame_ceiling() -> usize {
    match FRAME_CEILING.load(Ordering::Relaxed) {
        0 => configured_frame_size(),
        k => k,
    }
}

/// Sets the load's largest frame size (bootstrap, before any program).
pub fn set_frame_ceiling(frame_size: usize) {
    FRAME_CEILING.store(frame_size, Ordering::Relaxed);
}

static FRAME_CEILING: AtomicUsize = AtomicUsize::new(0);

pub fn channel_capacity() -> usize {
    ::engine::runahead::Runahead::unstaged(
        u8::try_from(configured_dispatch_depth()).unwrap_or(u8::MAX),
    )
    .channel_capacity(host_cover(), configured_frame_size())
}

pub fn run_ahead_window() -> usize {
    ::engine::runahead::Runahead::unstaged(
        u8::try_from(configured_dispatch_depth()).unwrap_or(u8::MAX),
    )
    .submit_depth(host_cover())
        * configured_frame_size()
}

pub struct SchedulerShutdownHandle {
    schedulers: Vec<BatchScheduler>,
}

fn build_engine_scheduler(engine_id: EngineId, page_size: u32) -> Result<BatchScheduler> {
    let spec = crate::engine::get_spec(engine_id)?;
    let limits = spec.scheduler_limits();
    Ok(BatchScheduler::new_with_pp(
        engine_id,
        engine_id,
        page_size,
        limits,
        configured_frame_size(),
        spec.pp_stages,
    ))
}

impl SchedulerShutdownHandle {
    pub async fn shutdown(self) -> Result<()> {
        drop(self.schedulers);
        Ok(())
    }
}

pub async fn spawn(engine_indices: &[usize], page_size: u32) -> Result<SchedulerShutdownHandle> {
    let schedulers: Vec<BatchScheduler> = engine_indices
        .iter()
        .map(|&engine_id| build_engine_scheduler(engine_id, page_size))
        .collect::<Result<_>>()?;

    Ok(SchedulerShutdownHandle { schedulers })
}

pub(crate) fn nudge(engine_idx: usize) {
    if let Ok(handle) = scheduler_handle(engine_idx) {
        let _ = handle.nudge();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn submit_prebuilt_tracked_async_on(
    handle: &worker::SchedulerHandle,
    request: crate::engine::FireRequest,
    instance_id: ::engine::InstanceId,
    process_id: ProcessId,
    pipeline_id: ProcessId,
    completion: crate::engine::WorkItemCompletion,
    frame: Option<FrameStamp>,
    lora_program: bool,
    give_back: Option<Arc<FireGiveBack>>,
) -> Result<()> {
    handle.submit_prebuilt_tracked(
        request,
        instance_id,
        completion,
        process_id,
        pipeline_id,
        frame,
        lora_program,
        give_back,
    )
}

/// Takes `pid`'s fires held for room on `engine` back out of their
/// batches, with what its pipelines queued behind them, their leases and
/// touches given back ([`FireGiveBack`]); they go again once it is resident
/// again, and fail as any queued fire if it ends first. How many fires,
/// answered once their leases are given back; 0 at once where none is
/// held, or where one of them cannot give its lease back.
pub(crate) async fn give_back_held(engine: usize, pid: ProcessId) -> usize {
    let Ok(handle) = scheduler_handle(engine) else {
        return 0;
    };
    let Some(answer) = worker::ask_give_back(&handle, pid, engine) else {
        return 0;
    };
    answer.await.unwrap_or(0)
}

/// The times the engine lanes slept on their queues (nothing queued, nothing
/// of their own owed) and stayed awake for work owed them (a landing, or the
/// launch their scheduler posts from fires they settled), every lane summed.
pub fn lane_waits() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        lane::LANE_SLEEPS.load(Relaxed),
        lane::LANE_AWAITS.load(Relaxed),
    )
}

pub async fn get_stats() -> AggregateStats {
    let scheduler_stats: Vec<Arc<stats::SchedulerStats>> = handle_registry()
        .read()
        .unwrap()
        .iter()
        .filter_map(|slot| slot.as_ref().map(|handle| handle.stats()))
        .collect();
    stats::aggregate(&scheduler_stats)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn last_batch_us() -> Option<u64> {
    handle_registry()
        .read()
        .unwrap()
        .iter()
        .flatten()
        .map(|handle| {
            handle
                .stats()
                .last_batch_latency_us
                .load(std::sync::atomic::Ordering::Relaxed)
        })
        .filter(|&us| us > 0)
        .max()
}

/// The processes in each engine's last fire, summed over engines.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn last_batch_size() -> u64 {
    handle_registry()
        .read()
        .unwrap()
        .iter()
        .flatten()
        .map(|handle| {
            handle
                .stats()
                .last_batch_size
                .load(std::sync::atomic::Ordering::Relaxed)
        })
        .sum()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod slot_turn_tests {
    use ::engine::wire::SlotsTurn;
    use futures::FutureExt;

    use super::worker::test_lane::TestLane;

    /// A save is asked for again until it is done, and told as ended once:
    /// done, failed, or its caller gone in the midst of it.
    #[tokio::test(flavor = "current_thread")]
    async fn a_snapshot_job_is_ended_however_its_caller_goes() {
        const ENGINE: usize = 9_990;
        type Saved = Vec<([u8; 32], u64, u64)>;
        let mut lane = TestLane::install(ENGINE);
        let again = serde_json::to_vec(&SlotsTurn::<Saved>::Again { waits: false }).unwrap();
        let done = serde_json::to_vec(&SlotsTurn::Done(vec![([3u8; 32], 5u64, 4u64)])).unwrap();
        for (answers, whole) in [
            (vec![again.clone(), again.clone(), done], Some(true)),
            (vec![again.clone(), b"no turn".to_vec()], Some(false)),
            (vec![again.clone(), again], None),
        ] {
            let turns = answers.len();
            lane.slot_turns = answers.into();
            let mut save = Box::pin(super::save_slots(
                ENGINE,
                "t".into(),
                "s".into(),
                Vec::new(),
            ));
            let mut came = None;
            for _ in 0..turns {
                assert!(came.is_none() && lane.ended.is_empty());
                came = save.as_mut().now_or_never();
                lane.take();
            }
            came = came.or_else(|| whole.and_then(|_| save.as_mut().now_or_never()));
            assert_eq!(came.map(|saved| saved.is_ok()), whole);
            drop(save);
            lane.take();
            assert_eq!(std::mem::take(&mut lane.ended).len(), 1, "{whole:?}");
        }
    }
}
