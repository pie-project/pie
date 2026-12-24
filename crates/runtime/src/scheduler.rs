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
pub(crate) use give_back::FireGiveBack;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Result, anyhow};

pub(crate) use dispatch::{
    TierKind, TierMove, clone_pages_tracked, close_channels, copy_tier_tracked,
    register_channels_bind_classified,
};
pub(crate) use lane::open_behind;
pub use stats::{AggregateStats, HostSubmitStats};
pub use worker::BatchScheduler;
use worker::SchedulerHandle;

use crate::engine::EngineId;

pub type ProcessId = uuid::Uuid;

#[derive(Clone)]
pub(crate) struct ControlCompletion {
    inner: Arc<ControlCompletionState>,
}

struct ControlCompletionState {
    result: Mutex<Option<std::result::Result<(), (String, Refused)>>>,
    notify: tokio::sync::Notify,
}

/// An engine refused a control (a copy) before reading or writing any of
/// it: its submission was impossible as stated (`engine::Error::Impossible`).
/// What it would have moved lies where it lay.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct RefusedUntouched(pub String);

/// A copy down a tier failed writing to that tier because it is full
/// (`engine::Error::TierFull`): nothing on the device changed, so it is
/// refused untouched too, and the waiter takes the move back by name.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct TierBelowFull(pub String);

/// A copy the engine answered as still landing did not land
/// ([`::engine::Landing::Failed`]): its destination is not to be trusted
/// and its sources hold what they held, so the move is taken back from
/// them, never committed.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct LandingFailed(pub String);

/// How an engine refused a control, read from its error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// It failed: what it moved may be partly written.
    Failed,
    /// Refused before reading or writing any of it.
    Untouched,
    /// The tier it copied down to is full; nothing on the device changed.
    TierFull,
    /// It did not land: its sources hold what they held.
    LandingFailed,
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
                return result.map_err(Self::error);
            }
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.inner.result.lock().unwrap().clone() {
                return result.map_err(Self::error);
            }
            notified.await;
        }
    }

    fn error((message, refused): (String, Refused)) -> anyhow::Error {
        match refused {
            Refused::Untouched => anyhow::Error::new(RefusedUntouched(message)),
            Refused::TierFull => anyhow::Error::new(TierBelowFull(message)),
            Refused::LandingFailed => anyhow::Error::new(LandingFailed(message)),
            Refused::Failed => anyhow::Error::msg(message),
        }
    }

    fn resolve(&self, result: &Result<()>) {
        let result = result.as_ref().map(|_| ()).map_err(|error| {
            let refused = error
                .chain()
                .find_map(|cause| {
                    if cause
                        .downcast_ref::<crate::engine::completion::CopyLandingFailed>()
                        .is_some()
                    {
                        return Some(Refused::LandingFailed);
                    }
                    match cause.downcast_ref::<::engine::Error>() {
                        Some(::engine::Error::TierFull(_)) => Some(Refused::TierFull),
                        Some(
                            ::engine::Error::Impossible(_) | ::engine::Error::Placement { .. },
                        ) => Some(Refused::Untouched),
                        _ => None,
                    }
                })
                .unwrap_or(Refused::Failed);
            (format!("{error:#}"), refused)
        });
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

/// Device pages `device` copied into host slots `slots`, and those slots'
/// bytes.
pub(crate) async fn read_device_kv(
    engine_id: usize,
    device: Vec<u32>,
    slots: Vec<u32>,
) -> Result<Vec<u8>> {
    let copy = ::engine::KvCopy {
        src: device_domain(engine_id),
        dst: ::engine::MemoryDomain::HostPinned,
        src_page_ids: device,
        dst_page_ids: slots.clone(),
        moves: Vec::new(),
        windowed: Vec::new(),
    };
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::CopyRead(copy, slots))
        .await
}

/// Pages on `tier` copied into host slots `slots`, and those slots' bytes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_tier_kv(
    engine_id: usize,
    tier: ::engine::MemoryDomain,
    pages: Vec<u32>,
    slots: Vec<u32>,
) -> Result<Vec<u8>> {
    let copy = ::engine::KvCopy {
        src: tier,
        dst: ::engine::MemoryDomain::HostPinned,
        src_page_ids: pages,
        dst_page_ids: slots.clone(),
        moves: Vec::new(),
        windowed: Vec::new(),
    };
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::CopyRead(copy, slots))
        .await
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_host_kv(engine_id: usize, slots: Vec<u32>) -> Result<Vec<u8>> {
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::Read(slots))
        .await
}

/// The bytes of host tier slots, shape by shape, in order (CONTRACT-BC 22).
#[cfg_attr(
    target_arch = "wasm32",
    allow(dead_code, reason = "the browser has no host or disk tier")
)]
pub(crate) async fn read_tier_slots(
    engine_id: usize,
    slots: Vec<(::engine::chunk::ShapeId, Vec<u32>)>,
) -> Result<Vec<u8>> {
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::ReadTier(slots))
        .await
}

#[cfg_attr(
    target_arch = "wasm32",
    allow(dead_code, reason = "the browser has no host or disk tier")
)]
pub(crate) async fn write_tier_slots(
    engine_id: usize,
    slots: Vec<(::engine::chunk::ShapeId, Vec<u32>)>,
    bytes: Vec<u8>,
) -> Result<()> {
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::WriteTier(slots, bytes))
        .await
        .map(drop)
}

pub(crate) async fn write_host_kv(engine_id: usize, slots: Vec<u32>, bytes: Vec<u8>) -> Result<()> {
    scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::Write(slots, bytes))
        .await
        .map(drop)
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

/// Exports resident KV (+ hybrid) pages directly from the shard(s) to a TCP `pie-pool`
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

/// Imports and reshards KV (+ hybrid) pages directly from a TCP `pie-pool` into the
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

/// Waits until every copy engine `engine_id` was handed has landed: what an
/// aborted move waits for before it gives back slots a copy may still write.
pub(crate) async fn settle_copies(engine_id: usize) -> Result<()> {
    pool(engine_id, worker::PoolOp::SettleCopies).await
}

/// Gives back an aborted move's slots once every copy it handed the engine
/// has landed: its copies' completions (which may settle before a copy has
/// written its destinations), then `settled`, every copy landed. A copy that
/// did not settle keeps the slots out (`false`): reused under a late write,
/// they would hold another owner's bytes.
pub(crate) async fn abort_once_landed(
    in_flight: Vec<ControlCompletion>,
    settled: impl std::future::Future<Output = anyhow::Result<()>>,
    abort: impl FnOnce(),
) -> std::result::Result<(), String> {
    for completion in in_flight {
        let _ = completion.wait().await;
    }
    settled.await.map_err(|error| format!("{error:#}"))?;
    abort();
    Ok(())
}

/// Tells engine `engine_id` where moved pool slots lie now, on its lane
/// ahead of every fire queued after it.
pub(crate) async fn rebind_slots(engine_id: usize, rebind: ::engine::Rebind) -> Result<()> {
    pool(engine_id, worker::PoolOp::Rebind(rebind)).await
}

static LAYOUTS: std::sync::Mutex<Vec<Option<Option<state::PageLayout>>>> =
    std::sync::Mutex::new(Vec::new());

/// The engine's host-tier layout, once asked.
pub(crate) async fn host_kv_layout(engine_id: usize) -> Option<state::PageLayout> {
    if let Some(Some(known)) = LAYOUTS.lock().unwrap().get(engine_id) {
        return known.clone();
    }
    let bytes = scheduler_handle(engine_id)
        .ok()?
        .host_kv(worker::HostKvOp::Layout)
        .await
        .ok()?;
    let layout: Option<state::PageLayout> = serde_json::from_slice(&bytes).ok();
    let mut layouts = LAYOUTS.lock().unwrap();
    if layouts.len() <= engine_id {
        layouts.resize(engine_id + 1, None);
    }
    layouts[engine_id] = Some(layout.clone());
    layout
}

type Known = Option<Option<::engine::TapGroups>>;
static GROUPS: std::sync::Mutex<Vec<Known>> = std::sync::Mutex::new(Vec::new());

/// The groups the engine reads a tapped page's planes out in, as spans of a
/// host slot; `None` where it taps nothing. Once asked, known.
pub(crate) async fn tap_groups(engine_id: usize) -> Result<Option<::engine::TapGroups>> {
    if let Some(Some(known)) = GROUPS.lock().unwrap().get(engine_id) {
        return Ok(known.clone());
    }
    let bytes = scheduler_handle(engine_id)?
        .host_kv(worker::HostKvOp::TapGroups)
        .await
        .map_err(|error| anyhow!("engine {engine_id}'s tap groups: {error}"))?;
    let groups: Option<::engine::TapGroups> = serde_json::from_slice(&bytes)
        .map_err(|error| anyhow!("engine {engine_id}'s tap groups did not parse: {error}"))?;
    let mut known = GROUPS.lock().unwrap();
    if known.len() <= engine_id {
        known.resize(engine_id + 1, None);
    }
    known[engine_id] = Some(groups.clone());
    Ok(groups)
}

/// Forgets the boot's schedulers and what their engines answered, for
/// [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    handle_registry().write().unwrap().clear();
    LAYOUTS.lock().unwrap().clear();
    GROUPS.lock().unwrap().clear();
    FRAME_SIZE.store(0, Ordering::Relaxed);
    HOST_COVER.store(0, Ordering::Relaxed);
    RING_CELLS.store(0, Ordering::Relaxed);
    FRAME_CEILING.store(0, Ordering::Relaxed);
    frame::reset();
    probe::host_submit().reset();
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

pub(crate) fn device_domain(engine_idx: usize) -> ::engine::MemoryDomain {
    // A test's own lane names its device ([`worker::test_lane::TestLane`]).
    #[cfg(test)]
    if let Some(domain) = TEST_HANDLES.with(|handles| {
        handles
            .borrow()
            .iter()
            .find(|(engine, _)| *engine == engine_idx)
            .map(|(_, handle)| handle.device_domain())
    }) {
        return domain;
    }
    crate::engine::get_spec(engine_idx)
        .map_or(::engine::MemoryDomain::HostPinned, |s| s.device_domain)
}

pub(crate) fn nudge(engine_idx: usize) {
    if let Ok(handle) = scheduler_handle(engine_idx) {
        let _ = handle.nudge();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn submit_prebuilt_tracked_async_with_kv_and_rs_copy_on(
    handle: &worker::SchedulerHandle,
    request: crate::engine::FireRequest,
    instance_id: ::engine::InstanceId,
    process_id: ProcessId,
    pipeline_id: ProcessId,
    completion: crate::engine::WorkItemCompletion,
    copy_src: Vec<u32>,
    copy_dst: Vec<u32>,
    rs_copy: Option<::engine::StateCopy>,
    frame: Option<FrameStamp>,
    lora_program: bool,
    give_back: Option<Arc<FireGiveBack>>,
) -> Result<()> {
    let prelaunch_copy = (!copy_src.is_empty()).then_some(::engine::KvCopy {
        src: handle.device_domain(),
        dst: handle.device_domain(),
        src_page_ids: copy_src,
        dst_page_ids: copy_dst,
        moves: Vec::new(),
        windowed: Vec::new(),
    });
    handle.submit_prebuilt_tracked_with_copy(
        request,
        instance_id,
        completion,
        process_id,
        pipeline_id,
        prelaunch_copy,
        rs_copy,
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

#[cfg(test)]
mod abort_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// An aborted move's copy has settled (its completion resolved) but not
    /// landed: its slots go back only once the engine says every copy has
    /// landed, never before, and never at all if that fails.
    #[tokio::test(flavor = "current_thread")]
    async fn an_aborted_move_gives_back_its_slots_only_once_its_copies_land() {
        let copy = ControlCompletion::new();
        copy.resolve(&Ok(()));
        let (landed, landing) = tokio::sync::oneshot::channel::<anyhow::Result<()>>();
        let freed = Arc::new(AtomicBool::new(false));
        let gave = Arc::clone(&freed);
        let abort = tokio::spawn(abort_once_landed(
            vec![copy],
            async move { landing.await.expect("the test settles it") },
            move || gave.store(true, Ordering::SeqCst),
        ));
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !freed.load(Ordering::SeqCst),
            "a copy that settled but has not landed keeps its slots out"
        );
        landed.send(Ok(())).expect("the abort waits on it");
        abort.await.expect("the abort runs").expect("it settled");
        assert!(freed.load(Ordering::SeqCst), "landed, the slots go back");

        let copy = ControlCompletion::new();
        copy.resolve(&Ok(()));
        let freed = Arc::new(AtomicBool::new(false));
        let gave = Arc::clone(&freed);
        let refused = abort_once_landed(
            vec![copy],
            async { Err(anyhow::anyhow!("the engine could not settle")) },
            move || gave.store(true, Ordering::SeqCst),
        )
        .await;
        assert!(refused.is_err());
        assert!(
            !freed.load(Ordering::SeqCst),
            "copies that did not settle keep their slots out"
        );
    }
}

#[cfg(test)]
mod refused_untouched_tests {
    use super::*;

    /// An engine refusing a copy as impossible (before reading or writing
    /// any of it) is told apart from a copy that failed: the waiter can
    /// take the move back rather than fail the process.
    #[tokio::test(flavor = "current_thread")]
    async fn a_copy_refused_as_impossible_is_told_untouched() {
        let refused = ControlCompletion::new();
        refused.resolve(&Err(anyhow::Error::new(::engine::Error::Impossible(
            "state chunk 1936 lies inside the carve".into(),
        ))
        .context("kv to LocalDisk copy")));
        let error = refused.wait().await.expect_err("refused");
        assert!(
            error.downcast_ref::<RefusedUntouched>().is_some(),
            "{error:#}"
        );
        let failed = ControlCompletion::new();
        failed.resolve(&Err(anyhow::anyhow!("device lost")));
        let error = failed.wait().await.expect_err("failed");
        assert!(
            error.downcast_ref::<RefusedUntouched>().is_none(),
            "{error:#}"
        );
    }

    /// A copy down to a full disk tier (the slot file's write failing
    /// with `StorageFull`) is told as the tier below full, nothing on the
    /// device changed: never a failed copy, never a string.
    #[tokio::test(flavor = "current_thread")]
    async fn a_copy_to_a_full_tier_is_told_as_the_tier_below_full() {
        let full = ControlCompletion::new();
        full.resolve(&Err(anyhow::Error::new(::engine::Error::TierFull(
            "the disk tier's slot file is full: No space left on device".into(),
        ))
        .context("kv to LocalDisk copy")));
        let error = full.wait().await.expect_err("refused");
        assert!(error.downcast_ref::<TierBelowFull>().is_some(), "{error:#}");
        assert!(
            error.downcast_ref::<RefusedUntouched>().is_none(),
            "{error:#}"
        );
    }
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
                lane.take(&mut |_| Ok(()));
            }
            came = came.or_else(|| whole.and_then(|_| save.as_mut().now_or_never()));
            assert_eq!(came.map(|saved| saved.is_ok()), whole);
            drop(save);
            lane.take(&mut |_| Ok(()));
            assert_eq!(std::mem::take(&mut lane.ended).len(), 1, "{whole:?}");
        }
    }
}
