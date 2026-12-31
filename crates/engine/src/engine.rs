use crate::ports::GeometryClass;
use serde::{Deserialize, Serialize};

use crate::adapter::AdapterRegistration;
use crate::caps::DeviceFacts;
use crate::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use crate::chunk::{ChunkTable, Evacuation, ShapeId, SlotCopy, WeightResidency, WeightUses};
use crate::error::{Error, Result};
use crate::fire::{FrameId, FrameSubmission, FrameTicket, Step};
use crate::load::{LoadRequest, Loaded, Reload, Reloaded};
use crate::program::{
    BindExtents, BoundInstance, FireFacts, GuestState, InstanceBinding, InstanceId, ProgramFacts,
    ProgramId, ProgramRegistration, ReadoutFacts, Rebind, RingFacts,
};
use crate::transfer::{KvCopy, KvHandle, MemoryDomain, StateCopy};

/// What a program's compile made, off the engine's thread, for the engine
/// that prepared it ([`Programs::finish`]).
pub struct Prepared(pub Box<dyn std::any::Any + Send>);

/// A program's compile ([`Programs::prepare`]): run once, on any
/// thread.
pub type ProgramCompile = Box<dyn FnOnce() -> Prepared + Send>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StepDone {
    pub frame: FrameId,
    pub step: u32,
}

impl StepDone {
    /// No step: told the sink, the lane only publishes what landed
    /// ([`Completion::publish_landed`]).
    pub const WAKE: StepDone = StepDone {
        frame: FrameId(u64::MAX),
        step: u32::MAX,
    };
}

/// An instance's next tokens as its settled step left them, a lane each:
/// what [`Engine::resolve_step_control`] sets for its next step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettledTokens {
    pub instance: InstanceId,
    /// Each lane's tokens; an empty lane leaves the ones its next step
    /// states.
    pub lanes: Vec<Vec<u32>>,
    /// The tokens set the lane's first row alone (a sampled token cell);
    /// otherwise they set the lane's rows when as many as them.
    pub first_only: bool,
}

/// How a step landed: what its lanes wrote, and the lanes that faulted.
/// Every lane not in `faulted` committed, its outputs and its `wrote`
/// standing as on a step with no fault at all.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutcome {
    /// What the step's lanes wrote to the KV cache, where they report it.
    pub wrote: Vec<KvWrites>,
    /// The lanes that faulted, each once. The runtime fails each one's
    /// request by its reason, and poisons its instance; no other lane is
    /// touched.
    pub faulted: Vec<LaneFault>,
    /// Each beam group's common slot as the step's head step left it
    /// (`BEAM-PAGE-LISTS.md` §11.3): the slot below which every live beam's
    /// rows lie on the same pages, by the group's instance. Monotone; the
    /// runtime folds the group's set to the largest it has seen.
    pub beam_common: Vec<(InstanceId, u32)>,
    /// The next tokens the step left its attached instances, where a
    /// pipeline's last stage reports them with the step: a group fills the
    /// next step's control from them without asking the stage again.
    #[serde(default)]
    pub next_tokens: Vec<SettledTokens>,
    /// The cells the step's passes put on channels the host reads, each
    /// instance's in the order put, where the engine reads them with the
    /// step: the host takes them from here, and the engine's own take
    /// follows behind its earlier work.
    #[serde(default)]
    pub outbound_cells: Vec<(InstanceId, u32, Vec<u8>)>,
    /// Where the step was lost whole, by whose failure.
    #[serde(default)]
    pub lost: Option<LostBy>,
}

/// Whose failure lost a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LostBy {
    /// The step's own: what it asked was refused, or its handling failed,
    /// and the device stands.
    Request,
    /// The device of a peer it works with.
    Peer,
    /// The device it ran on.
    Device,
}

impl LostBy {
    /// Whose failure refused a step with `error`.
    #[must_use]
    pub fn of(error: &crate::Error) -> LostBy {
        match error {
            crate::Error::Device(_) => LostBy::Device,
            _ => LostBy::Request,
        }
    }
}

/// A lane of a step that faulted: lane `lane` of the step's
/// [`crate::fire::Step::lanes`], the instance whose pass faulted where one
/// did, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneFault {
    pub lane: u32,
    pub instance: Option<InstanceId>,
    pub reason: String,
}

impl StepOutcome {
    /// Every lane committed, and none reports what it wrote.
    #[must_use]
    pub fn committed() -> StepOutcome {
        StepOutcome::default()
    }

    /// Every lane committed, and these are what they wrote.
    #[must_use]
    pub fn wrote(wrote: Vec<KvWrites>) -> StepOutcome {
        StepOutcome {
            wrote,
            faulted: Vec::new(),
            beam_common: Vec::new(),
            next_tokens: Vec::new(),
            outbound_cells: Vec::new(),
            lost: None,
        }
    }

    /// The step was lost whole, by `by`'s failure (a command buffer
    /// refused, the device gone): every one of its `lanes` faulted, for
    /// `reason`.
    #[must_use]
    pub fn lost(lanes: u32, by: LostBy, reason: impl Into<String>) -> StepOutcome {
        StepOutcome {
            wrote: Vec::new(),
            faulted: every_lane(lanes, reason.into()),
            beam_common: Vec::new(),
            next_tokens: Vec::new(),
            outbound_cells: Vec::new(),
            lost: Some(by),
        }
    }

    /// Lanes `lanes` of `instance`'s pass faulted for `reason`; a lane
    /// already faulted keeps its first reason.
    pub fn fault_lanes(
        &mut self,
        lanes: std::ops::Range<u32>,
        instance: Option<InstanceId>,
        reason: &str,
    ) {
        for lane in lanes {
            if self.faulted.iter().all(|fault| fault.lane != lane) {
                self.faulted.push(LaneFault {
                    lane,
                    instance,
                    reason: reason.to_string(),
                });
            }
        }
    }
}

fn every_lane(lanes: u32, reason: String) -> Vec<LaneFault> {
    (0..lanes)
        .map(|lane| LaneFault {
            lane,
            instance: None,
            reason: reason.clone(),
        })
        .collect()
}

/// What one lane wrote to the KV cache in a step, row by row: the token it
/// embedded at its position, into the slot at `offsets[i]` of pool page
/// `pages[i]`. Rows are empty where the engine cannot place them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvWrites {
    pub tag: u64,
    pub tokens: Vec<u32>,
    pub positions: Vec<u32>,
    pub pages: Vec<u32>,
    pub offsets: Vec<u32>,
    /// The slots this fire's fold froze for the lane: a count, this fire's
    /// alone (not a running total, not a position), after the engine's
    /// clamp to the fire's end; `Some(0)` where it froze none. The runtime
    /// adds it to the set's frozen length when the fire settles, for its
    /// kv and its recurrent state alike. An engine reports it for every
    /// lane that asks a report on a fire whose fold length is the device's
    /// ([`crate::fire::FoldLen::Device`]). `None` there freezes nothing,
    /// and the runtime fails the set by name when the fire settles: the
    /// engine's record went on by a count the runtime never takes, so the
    /// set is not forked, checkpointed, exported or moved from then on, and
    /// every later fire of it carries all the lane wrote since.
    pub fold: Option<u32>,
    /// One past the last slot the lane's rows landed at, in the set's own
    /// slot numbering: a position. `None` where the engine does not tell
    /// it; the set is then taken to have written as far as it reserved
    /// ([`crate::fire::rung_holds`], device geometry). `end` and `fold` are
    /// one report: an engine that reports `end` for a lane whose fire
    /// folds on the device reports `fold` too.
    pub end: Option<u32>,
}

pub type CompletionSink = std::sync::Arc<dyn Fn(StepDone, StepOutcome) + Send + Sync>;

/// Where an engine reports a fault of its device that no step will ever
/// settle past (a CUDA context killed by an illegal address): once, with what
/// the device said. The shard turns it into its fatal fault, which fails the
/// steps in flight and ends the process in the structured fatal exit: at once,
/// from whatever thread calls it, with a step in flight or none, and past every
/// count of lost steps.
pub type DeviceFaultSink = std::sync::Arc<dyn Fn(String) + Send + Sync>;

/// What a device asked to run nothing answers ([`Completion::ask_device`]):
/// `None` where that landed, else why not.
pub type DeviceAnswer = Box<dyn FnOnce(Option<String>) + Send>;

static DEVICE_ENDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A device of this process is beyond help: lost, or given up as silent
/// ([`device_ended`]).
pub fn note_device_ended() {
    DEVICE_ENDED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether a device of this process is beyond help. A driver's clean-up at
/// an ordinary exit may wait for such a device for good, so a process that
/// serves leaves without it.
#[must_use]
pub fn device_ended() -> bool {
    DEVICE_ENDED.load(std::sync::atomic::Ordering::Acquire)
}

/// How a copy the engine answered as still landing
/// ([`Tiers::copy_landing`]) ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Landing {
    /// The copy read every source slot and wrote every destination.
    Landed,
    /// The copy did not complete (its device event faulted, or the tier
    /// could not move its bytes): the destination is not to be trusted; the
    /// sources were not given to any other owner by the engine and hold what
    /// they held before the copy. The reason names the fault.
    Failed(String),
}

/// Where an engine tells how a copy it answered as still landing
/// ([`Tiers::copy_landing`]) ended: called once with the copy's
/// token and its [`Landing`], from any thread.
pub type LandingSink = std::sync::Arc<dyn Fn(u64, Landing) + Send + Sync>;

/// A group of a tapped lane's pages, read out: each page's spans of group
/// `group` (of [`Taps::groups`]), page after page; or why not. A tap
/// that fails says so once, for its first group not told.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tapped {
    pub tag: u64,
    pub group: u32,
    pub bytes: std::result::Result<Vec<u8>, String>,
}

pub type TapSink = std::sync::Arc<dyn Fn(Tapped) + Send + Sync>;

/// The groups a tap reads a page's planes out in, each its spans `(offset,
/// bytes)` of a host kv slot.
pub type TapGroups = Vec<Vec<(u64, u64)>>;

/// What the host can still give this process now, in bytes, read afresh on
/// each call: for a device that shares the host's memory, what it has
/// available less what the platform defends past that and the floor;
/// negative by what the host is short of that line, which the process gives
/// back. An error names the reading that could not be taken.
pub type HostRoom = std::sync::Arc<dyn Fn() -> std::result::Result<i64, String> + Send + Sync>;

/// What the runtime tells an engine measuring behind serving
/// ([`Engine::measure_behind`]).
pub struct BehindServing<'a> {
    /// The runtime's count of every lane's submissions: a timed point that
    /// sees it move ran beside other work, and is discarded, never stored.
    pub others: &'a dyn Fn() -> u64,
    /// Whether a request for this engine arrived since the slice began: a
    /// slice of several frames stops at its next frame, so an arrival waits
    /// at most the one in flight.
    pub arrived: &'a dyn Fn() -> bool,
    /// The slots the runtime took for this slice's fire, one a lane, as
    /// the engine asked for them ([`Engine::behind_need`]): a fire behind
    /// serving names its slots by these refs, as a serving lane does,
    /// never by seat address. `None`: the caller holds the whole pool (no
    /// runtime: a test or a tool), and the fire may use the engine's seats.
    /// Fewer than asked (the pool had no room beyond live work): a slice
    /// that fires does not run now.
    pub seats: Option<&'a [BehindSeat]>,
    /// One served step as the runtime saw it lately (the longest of its
    /// recent steps): no fire behind serving runs longer, so an arrival
    /// never waits more than one step. `None` before any step is served.
    pub step: Option<std::time::Duration>,
}

/// One lane's slots the runtime took for a fire behind serving
/// ([`BehindServing::seats`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BehindSeat {
    /// The kv list's slot refs, as many pages as the lane's rows take.
    pub pages: Vec<u32>,
    /// A fresh record's slot refs, each fixed shape's pieces in order;
    /// empty where the load holds no recurrent state.
    pub record: Vec<(crate::chunk::ShapeId, Vec<u32>)>,
}

/// What the next slice behind serving fires ([`Engine::behind_need`]):
/// `lanes` lanes of `tokens` rows each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BehindNeed {
    pub lanes: u32,
    pub tokens: u32,
    /// Whether the point is expected to run longer than one decode step
    /// of the load (by the load's own figures): it runs only where
    /// [`BehindServing::alone`].
    pub long: bool,
}

pub trait Engine: Send {
    fn kind(&self) -> &'static str;

    fn device_facts(&self) -> Option<&DeviceFacts> {
        None
    }

    /// Whether the engine keeps a disk kv tier. One that keeps none is not
    /// handed the default `disk_kv_dir`; a stated one it still refuses.
    fn disk_kv_tier(&self) -> bool {
        true
    }

    /// The widest fire this shell serves, where it has no planner to
    /// derive its rungs from the device: asked of the opened engine before
    /// its load, which the worker budgets by it. `None`, the default: the
    /// load derives its fires from the device.
    fn fire_ceiling(&self) -> Option<crate::load::FireCeiling> {
        None
    }

    /// Whether the runtime holds work in flight on this engine (a
    /// sequence's state pinned): a fire is coming, so a device that drops
    /// what it keeps resident when idle keeps it. Told on each change; the
    /// default ignores it.
    fn hold_warm(&mut self, _held: bool) {}

    /// What the runtime's host cover depends on in this engine (`runtime`'s
    /// `measure_host_cover`): its device and driver, and the kernels and
    /// guest code a sampler's fire runs on it, as one fingerprint. A boot
    /// whose engines state the same fingerprints, for the same deployment,
    /// sampler program and frame shape, reads the cover an earlier boot
    /// measured instead of measuring it again. `None`, the default: the
    /// cover is measured at every load.
    fn cover_fingerprint(&self) -> Option<String> {
        None
    }

    /// Deterministic 32-byte BLAKE3 kernel catalog consensus digest once
    /// loaded (`poem_compiler::kernels::catalog_consensus_digest`). Multi-rank
    /// groups compare this across ranks in `ShardGroup::open` to catch
    /// mismatched `<kernels_dir>/` overlays or mutated kernel assets
    /// before launching collectives.
    fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
        None
    }

    /// The host covers committed for this engine's device
    /// (`<device>.covers.json` beside its committed measured profile,
    /// written by `pie-tune export`): each file's text, a JSON list of the
    /// cover cache's own entries (`key`, `cover`, `frame_us`,
    /// `turnaround_us`). A boot whose cover key matches one takes it where
    /// the home's own cache holds none. Every engine states its own (none
    /// where it keys no cover), so one that forgets is a build error.
    fn committed_covers(&self) -> &'static [&'static str];

    /// Whether this engine's load skips measuring (`[engine] measure =
    /// false`): the runtime then takes its own estimates in place of its
    /// load-time measurements too, by name. Every engine states it.
    fn skips_measuring(&self) -> bool;

    /// What this engine's load timed, each by name (empty: it measured
    /// nothing): what the load's last line says ("load: measured 0" where
    /// every engine states none). Every engine states its own.
    fn measured_at_load(&self) -> Vec<String>;

    /// The reader of what the host can still give this process, where the
    /// device shares the host's memory and no budget of the device's says
    /// what it has: the runtime's governor reads it on its tick and holds
    /// the pool within what the pool holds plus it. `None`, the default:
    /// the device has memory of its own, sized at load.
    fn host_room(&self) -> Option<HostRoom> {
        None
    }

    /// The device memory this engine holds now, which a host-pressure
    /// reading counts as its own, not the system's
    /// ([`crate::pressure::Source::sample_beside`]); `None` where it cannot
    /// say.
    fn own_memory_in_use(&self) -> Option<u64> {
        None
    }

    /// What it counts while it serves, read by the runtime from load on
    /// ([`crate::live`]): the fires served other than by a captured body.
    /// Nothing of arming: which rungs are armed and which eager is a load
    /// fact ([`crate::chunk::ChunkFacts::eager_rungs`]).
    fn live(&self) -> crate::live::Live {
        crate::live::Live::armed()
    }

    /// Pipeline-parallel stage count (`P >= 1`; `1` for non-pipelined replicas).
    /// Tells the runtime scheduler how many `W = pp_stages` wait-all cohorts
    /// and `WaveSlot`s to schedule concurrently.
    fn pp_stages(&self) -> u32 {
        1
    }

    fn bind_thread(&mut self) -> Result<()> {
        Ok(())
    }

    /// Configures the shard's mesh coordinate and host-bridged `comm` channels
    /// prior to [`Engine::load`] (invoked by [`shard::EngineBackendAdapter::open`]).
    fn configure_shard(
        &mut self,
        coord: crate::wire::ShardCoord,
        comm: &comm::CommConfig,
        auth_token: Option<&str>,
    ) -> Result<()> {
        let _ = (coord, comm, auth_token);
        Ok(())
    }

    /// See [`crate::driver::DeviceDriver::abort_comm`]: fails this shard's
    /// host-bridged communicators on both ends. Idempotent.
    fn abort_comm(&mut self, reason: &str) {
        let _ = reason;
    }

    /// Resolves dynamic Eta prologue/envelope control inputs (such as sampled
    /// next tokens) into `control` before a multi-shard wave fires.
    fn resolve_step_control(
        &mut self,
        step: &Step,
        control: crate::wire::StepControl,
    ) -> Result<crate::wire::StepControl> {
        let _ = step;
        Ok(control)
    }

    fn load(&mut self, request: LoadRequest) -> Result<Loaded>;

    /// What the rows a fire reads out take ([`ReadoutFacts`]): the bytes a
    /// row beside the model's activation, or none where they land inside
    /// the span already, and the rows a fixed store holds, if any. Asked
    /// once, after load. A sibling of [`Programs::fire_facts`], not a field
    /// of it: every fire reads out, programs or none, so the facts are the
    /// engine's, not a (program, extents) pair's. The default states the
    /// rows inside the span and no store: no term, no bound, nothing
    /// changes.
    fn readout_facts(&self) -> Result<ReadoutFacts> {
        Ok(ReadoutFacts::default())
    }

    /// Submits a frame's steps. A submit that returns `Err` refused the
    /// frame before any of its lanes ran, and fails the pipeline of every
    /// lane in it. A fault an engine can place on lanes (a guest pass
    /// faulting, a guard, a row out of bounds) is not an `Err`: the step
    /// settles with those lanes in [`StepOutcome::faulted`], each failing
    /// its own pipeline, and every other lane commits. The sets a failed
    /// pipeline owns cannot be claimed by another. Nothing replays from
    /// what such a step left. A position an engine keeps by slot
    /// still goes back where a refused step found it: the slot outlives
    /// the set, and its next tenant must not meet it.
    ///
    /// A refusal a step's lanes earn for their own sake (a lane's word,
    /// mask, positions, adapter or payload this load does not serve as
    /// stated) names those lanes, never the frame: refused at the frame's
    /// first step it is [`Error::Lanes`], nothing of the frame having run;
    /// refused at a later step, the frame stops there and answers a ticket
    /// of the steps before it with the lanes in
    /// [`FrameTicket::refused`]. The runtime fails those lanes' fires alone
    /// and submits what is left again.
    ///
    /// An asynchronous engine ([`Completion::asynchronous`]) with no room
    /// for a step, short of waiting on the device for a step in flight to
    /// land, may stop the frame there: a ticket of the steps before it,
    /// refusing none, of no step where that is the frame's first. The step
    /// it would have waited on is one it tells landed through its
    /// completion sink ([`Completion::on_complete`]), so the caller, with
    /// no step fired, waits for that landing as the engine would have. The
    /// caller lands what landed meanwhile and submits the rest again;
    /// waited inside the submit, the landing it waited on would reach its
    /// guest only once the submit returned.
    fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket>;

    /// Submits a frame stamped with its scheduled pipeline `wave_slot` (`0` for `P = 1`).
    fn submit_wave(&mut self, wave_slot: u32, frame: &FrameSubmission) -> Result<FrameTicket> {
        let _ = wave_slot;
        self.submit(frame)
    }

    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()>;

    /// Whether the load left measuring to run behind serving
    /// ([`Engine::measure_behind`]): a dense settle no stored or committed
    /// entry of its key decided. The default: none.
    fn measures_behind(&self) -> bool {
        false
    }

    /// What the next slice behind serving fires, where it fires on the
    /// pool: the runtime takes one point's slots for it (taking idle cache
    /// where the pool has no room for them, never live work) and hands
    /// them over in [`BehindServing::seats`]. `None`: the next slice fires
    /// nothing on the pool.
    fn behind_need(&self) -> Option<BehindNeed> {
        None
    }

    /// One slice of the measuring the load left behind serving. The
    /// engine's lane calls it only where it would otherwise sleep (no fire
    /// or call waits, nothing landing is owed); a slice that fires on the
    /// pool fires on the slots the runtime took for it
    /// ([`BehindServing::seats`], [`Engine::behind_need`]). Nothing it does changes what the
    /// load serves, records or builds; what it decides is stored for the
    /// next load ([`BehindServing`] says what the runtime tells it). Whether
    /// it fired (`false`: nothing left, or nothing it can fire now).
    fn measure_behind(&mut self, behind: &BehindServing<'_>) -> Result<bool> {
        let _ = behind;
        Ok(false)
    }

    /// Where steps land, where the engine tells it ([`Completion`]).
    fn completion(&mut self) -> Option<&mut dyn Completion> {
        None
    }

    fn programs(&mut self) -> Option<&mut dyn Programs> {
        None
    }

    fn channels(&mut self) -> Option<&mut dyn Channels> {
        None
    }

    /// [`Self::programs`] for a read: the facts a family states of its
    /// programs (`&self` methods) are asked without the engine's `&mut`.
    /// An engine that answers one answers the other.
    fn programs_ref(&self) -> Option<&dyn Programs> {
        None
    }

    /// [`Self::channels`] for a read ([`Self::programs_ref`]).
    fn channels_ref(&self) -> Option<&dyn Channels> {
        None
    }

    fn pool(&mut self) -> Option<&mut dyn Pool> {
        None
    }

    fn weights(&mut self) -> Option<&mut dyn WeightCache> {
        None
    }

    fn tiers(&mut self) -> Option<&mut dyn Tiers> {
        None
    }

    fn peers(&mut self) -> Option<&mut dyn Peers> {
        None
    }

    fn taps(&mut self) -> Option<&mut dyn Taps> {
        None
    }
}

/// Capacity & active-pin debt telemetry emitted by a VM-managed shard.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CapacityUpdate {
    pub target_capacity_pages: u32,
    /// The chunks of guest state (instances' tables, channels' rings,
    /// adapters) the target is net of: the shard's state chunks less these
    /// (and less what the state shapes' open chunks hold free) make the
    /// target. A pool that holds the guest's chunks beside its state counts
    /// those it holds against these, never against the target again.
    pub guest_chunks: u32,
    /// The chunks guest state holds open now, no reserve kept for it among
    /// them.
    pub guest_open: u32,
    /// The segments the shard's pool ends at because its device refused to
    /// back the next: another program holds the memory, and may let it go
    /// ([`crate::wire::ShardMutation::BackMore`]). `None` where none was
    /// refused.
    pub refused_at: Option<u32>,
    pub pinned_pages: u32,
    pub max_fire_tokens: u32,
    pub pressure: f32,
    pub host_room: Option<i64>,
}

/// Callback invoked when a VM-managed shard autonomously evicts `Droppable` pages.
pub type EvictionSink = std::sync::Arc<dyn Fn(crate::wire::PageKind, Vec<u32>) + Send + Sync>;

/// Callback invoked when a VM-managed shard updates its capacity / active-pin debt.
pub type CapacitySink = std::sync::Arc<dyn Fn(CapacityUpdate) + Send + Sync>;

pub trait Completion: Engine {
    /// Where a step's outcome goes. An engine that settles asynchronously
    /// answers every step here. One that settles inside
    /// [`Engine::submit`] tells here, before `submit` returns, each step
    /// whose lanes wrote or faulted; a step it does not tell committed.
    fn on_complete(&mut self, sink: CompletionSink);

    /// Where a fault of the device itself goes ([`DeviceFaultSink`]). An
    /// engine whose device cannot die under it (the host's) needs nothing.
    fn on_device_fault(&mut self, _sink: DeviceFaultSink) {}

    /// Submits work that does nothing, behind what is in flight, and has
    /// `told` hear whether it landed: how a device that lost several steps
    /// in a row is asked whether it stands. It does not wait. An engine that
    /// cannot ask answers `Unsupported`, and its device is not given up for
    /// the steps it lost.
    fn ask_device(&mut self, _told: DeviceAnswer) -> Result<()> {
        Err(crate::Error::unsupported("engine", "ask_device"))
    }

    /// Whether a step lands after [`Engine::submit`] returns, told through
    /// [`Self::on_complete`] (`true`), or settles inside `submit`, which
    /// tells the sink only of steps whose lanes wrote or faulted. Every
    /// engine that answers [`Engine::completion`] states it.
    fn asynchronous(&self) -> bool;

    /// Publishes what the guests' programs of the steps already landed put
    /// on their channels, without waiting on a step still in flight. An
    /// engine that publishes as each step lands needs nothing here.
    fn publish_landed(&mut self) -> Result<()> {
        Ok(())
    }

    fn expect_fire(&mut self, submission: &Step) {
        let _ = submission;
    }
}

pub trait Programs: Engine {
    fn register(&mut self, registration: &ProgramRegistration) -> Result<ProgramId>;

    /// Builds what registering each of `registrations` would build (a
    /// backend's compiled guest code), without registering any: the
    /// runtime's prewarm of the programs its standard samplers register,
    /// before ready, so a registration of one of them builds nothing
    /// (`crate::live::Tally::BuiltAtRegister`). The default builds nothing.
    fn prewarm(&mut self, registrations: &[ProgramRegistration]) -> Result<()> {
        let _ = registrations;
        Ok(())
    }

    /// A registration in two steps, so the thread that fires does not
    /// wait out a program's compile: this, on the engine's thread and
    /// quick, hands back the program's compile, which the runtime runs on a
    /// worker thread while the engine fires on; [`Programs::finish`],
    /// on the engine's thread again, takes what the compile made and
    /// answers the program's id. The program binds no instance until then.
    fn prepare(&mut self, registration: &ProgramRegistration) -> Result<ProgramCompile>;

    /// The second half of [`Programs::prepare`]: the program's id,
    /// from what its compile made; a compile that refused refuses here, by
    /// the program's name.
    fn finish(&mut self, prepared: Prepared) -> Result<ProgramId>;

    /// Releases a registered program no instance binds: its id answers
    /// nothing after. The runtime closes one it could not learn the facts
    /// of, so no registration that fails leaves a program behind.
    fn close_program(&mut self, program: ProgramId) -> Result<()>;

    /// What an instance of a registered program holds in the pool's
    /// `Instance` and `Channel` slots, asked before the runtime takes them
    /// and binds. The default states none: the engine keeps its tables and
    /// rings itself.
    fn facts(&self, program: ProgramId) -> Result<ProgramFacts> {
        let _ = program;
        Ok(ProgramFacts::default())
    }

    /// The adapter an instance bound by `binding` lands, by its content: a
    /// digest of its planes (every bank, in bank-name order). Asked before
    /// the runtime takes the binding's slots: bindings with one key share
    /// one set of `Adapter` slots ([`InstanceBinding::adapter_slots`]),
    /// landed once, freed at the last close. `None`: it lands none.
    fn adapter_key(&self, binding: &InstanceBinding) -> Result<Option<u128>> {
        let _ = binding;
        Ok(None)
    }

    /// What a fire holding lanes of `program` bound at `extents` needs
    /// beside the model's activation, asked before the first bind of those
    /// extents is sent. The facts are the pair's; what a rung backs is a
    /// fire's ([`crate::GuestTerm`]): the worst fire of the rung's lanes
    /// over the pairs bound, each paying for the members the fire gives it
    /// and nothing where it gives none. The default states none.
    fn fire_facts(&self, program: ProgramId, extents: &BindExtents) -> Result<FireFacts> {
        let _ = (program, extents);
        Ok(FireFacts::default())
    }

    /// What `program` bound at `extents` holds as state ([`GuestState`]):
    /// each instance's scratch and the pair's, taken in the `Instance` role
    /// at the bind ([`crate::ScratchPlace`]), held while bound, and told to
    /// the engine in the binding ([`InstanceBinding::scratch`],
    /// [`InstanceBinding::pair`]) and in every [`Rebind::Instance`]. Asked
    /// at every bind, on the lane, before it is sent. The default states
    /// none: an engine that lays its guests' scratch in the fire's span
    /// ([`Programs::fire_facts`]) states it there until it moves it here.
    /// `class` is the geometry class the instance is bound at
    /// ([`InstanceBinding::geometry`]): the engine states its scratch arms
    /// per class ([`GuestState::scratch_arms`]).
    fn guest_state(
        &self,
        program: ProgramId,
        extents: &BindExtents,
        class: GeometryClass,
    ) -> Result<GuestState> {
        let _ = (program, extents, class);
        Ok(GuestState::default())
    }

    /// The standing guest bytes the engine would hold once `binding` is
    /// bound: the span bytes it keeps for the live instances of registered
    /// programs beside every fire (Metal: the batch tables it lays once a
    /// set, every set together), computed without changing any state. The
    /// total changes only at a bind and a close; a set shared by instances
    /// counts once, so a bind that joins a set already laid adds nothing.
    /// Asked before every bind is sent: the runtime backs the total below
    /// the carve, beside the fire term, before the engine lays it. The
    /// total a bind leaves is [`BoundInstance::standing_guest_bytes`], the
    /// one a close leaves what [`Programs::close`] returns. The
    /// default keeps none.
    fn standing_after(&self, binding: &InstanceBinding) -> Result<u64> {
        let _ = binding;
        Ok(0)
    }

    /// An instance's or a channel's pool slots moved: the runtime parked
    /// them on another tier and copied them back into the fresh refs
    /// `rebind` names, each shape apart. Called before the next fire that
    /// reads them, which must address the new slots. A park itself is said
    /// too ([`Rebind::Parked`]): the instance's old slots are another
    /// owner's from then on. A channel closed with
    /// an instance still bound on it is still registered
    /// ([`Channels::close`]): its rebind is served like an open one's.
    /// The default does nothing: an engine that states no `Instance` or
    /// `Channel` shape is never asked.
    fn rebind(&mut self, rebind: Rebind) -> Result<()> {
        let _ = rebind;
        Ok(())
    }

    fn bind(&mut self, binding: &InstanceBinding) -> Result<BoundInstance>;

    /// Closes instance `id`: the engine's standing guest bytes after the
    /// close ([`Programs::standing_after`]), less any set no live instance
    /// shares any more. A closed channel this was the last instance bound
    /// on is released with it ([`Channels::close`]): once this
    /// returns, the runtime gives the channel's `Channel` slots back.
    fn close(&mut self, id: InstanceId) -> Result<u64>;

    /// Beam `beam`'s page list of instance `instance`'s beam group, as its
    /// last fire left it (`BEAM-PAGE-LISTS.md` §6.6): the pool page of each
    /// column, the group's list width of them (columns past the last fire's
    /// unspecified). Read once a search ends, after its fires have landed;
    /// an engine waits for them.
    fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        let _ = (instance, beam);
        Err(Error::unsupported(self.kind(), "beam_list"))
    }

    fn adapter(&mut self, registration: &AdapterRegistration) -> Result<()>;
}

pub trait Channels: Engine {
    /// Whether [`Channels::open`] takes `registration`: the
    /// engine then holds the channel's ring (in its `Channel` slots, or
    /// itself, as a host mirror), and an instance bound on the channel
    /// reads that ring. `false` where it answers `Unsupported`: the runtime
    /// keeps the channel alone, and each instance holds its own ring in
    /// slots of its own ([`InstanceBinding::ring_slots`]). A fact of the
    /// registration, asked before anything of a bind is taken, so a bind
    /// that registers a channel takes its instance's rings by it. The
    /// default holds none, as the default `register_channel` takes none.
    fn holds(&self, registration: &ChannelRegistration) -> bool {
        let _ = registration;
        false
    }

    /// The `Channel` slots a registered channel's ring takes, asked before
    /// [`Channels::open`]. `None`: the engine keeps the ring
    /// itself.
    fn ring_facts(&self, registration: &ChannelRegistration) -> Result<Option<RingFacts>> {
        let _ = registration;
        Ok(None)
    }

    fn open(&mut self, registration: &ChannelRegistration) -> Result<RegisteredChannel>;

    /// Closes channel `id`. With no instance bound on it, the channel and
    /// its endpoint are released now. With an instance still bound on it,
    /// the channel is only closing: its registration, endpoint and ring
    /// stay, every instance bound on it keeps reading and writing it, a
    /// [`Programs::rebind`] of its ring (the runtime parked and
    /// restored it with those instances) is served as an open channel's,
    /// and an evacuation that moves its slots rebases it; no new instance
    /// binds on it. The last such instance's [`Programs::close`]
    /// releases it. The runtime keeps the channel's `Channel` slots owned
    /// until then, and gives them back only after that close returns, so
    /// the engine never addresses slots the runtime handed elsewhere.
    fn close(&mut self, id: ChannelId) -> Result<()>;

    fn publish(&mut self, instance: InstanceId, channel: u32, cell: &[u8]) -> Result<bool>;

    fn take(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>>;
}

pub trait Pool: Engine {
    /// Backs the pool's first `segments` segments
    /// ([`crate::chunk::ChunkFacts::segments`]), ahead of the runtime
    /// handing out any of their chunks; never on a fire's path. A refusal
    /// leaves what was committed standing.
    fn commit(&mut self, segments: u32) -> Result<()>;

    /// Gives back every segment at and past `segments`. The runtime has
    /// evacuated their chunks and waited out every frame that named them;
    /// an [`Pool::evacuate`] copy that still reads them, the engine waits
    /// out here.
    fn release(&mut self, segments: u32) -> Result<()>;

    /// Backs the top `segments` segments of the span under the largest
    /// rung's activation, counted from the top of the pool, ahead of the
    /// runtime opening any chunk of theirs for state; never on a fire's
    /// path. Monotone as [`Pool::commit`]' prefix, from the other
    /// end. Only where [`crate::chunk::ChunkFacts::span_backed_on_demand`];
    /// the engine backs its own activation carve itself.
    fn commit_span(&mut self, segments: u32) -> Result<()> {
        let _ = segments;
        Ok(())
    }

    /// Keeps the top `segments` span segments backed and gives back the
    /// span segments below them, which hold no state chunk and which no
    /// rung lends any more ([`Pool::commit_span`]'s counting). Whatever of
    /// them the engine's own activation carve uses stays its own to back.
    fn release_span(&mut self, segments: u32) -> Result<()> {
        let _ = segments;
        Ok(())
    }

    /// The activation rung moves from `from`, the rung the engine was last
    /// told (the smallest, from the load), to `to` tokens; only where
    /// [`crate::chunk::ChunkFacts::span_backed_on_demand`], through the
    /// lane, never on a fire's path, and only where the two differ. A raise
    /// (`to > from`) comes before any fire of the wider rung, and before
    /// the raise's [`Pool::evacuate`] where it moves state: the engine
    /// backs its carve for `to` here, and a refusal (`Error::Exhausted`)
    /// takes the raise back, no fire passing `from`. A lower (`to < from`)
    /// is a notice once every fire wider than `to` has retired: the engine
    /// may give back the carve above `to`; a failed notice is logged, not
    /// fatal.
    ///
    /// A guest term that grows at a standing rung is no rung change and
    /// sends none: the runtime sets the room aside before it sends the bind
    /// that grows it, and the engine covers it inside that bind, both
    /// counting the same [`crate::GuestTerm`]. An engine that cannot cover
    /// it answers the bind with what it lacks (`Error::Impossible`), and
    /// the runtime gives the room back when the bind is through.
    fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
        let _ = (from, to);
        Ok(())
    }

    /// Copies each moved chunk's bytes onto its new physical chunk and
    /// updates the engine's [`crate::chunk::ChunkTable`], stream-ordered
    /// before the next fire; the slot refs the runtime holds stand. The
    /// copy has a completion of its own, which [`Pool::release`]
    /// waits on before the evacuated segment goes: the runtime waits on no
    /// later fire for it, so an idle engine's segment goes too.
    ///
    /// All or nothing. `Err` means nothing moved: the engine's chunk table,
    /// claims, program bindings and device bytes are as before the call
    /// (the runtime takes the move back on that word). An engine resolves
    /// everything the move needs (its rebind of every table, cell and
    /// state the moved chunks hold included) against the moved table
    /// before it commits any copy; a failure after it committed is a bug
    /// (a fault, not a refusal).
    fn evacuate(&mut self, evacuation: &Evacuation) -> Result<()>;

    /// The engine's chunk table as it holds it now ([`ChunkTable`], the
    /// identity until an evacuation moves chunks): a plain read, no fire
    /// waited on, which the runtime checks its own logical to physical map
    /// against where an evacuation was refused ([`Pool::evacuate`]). One
    /// table, the state pool's; an engine whose pool moves no chunk answers
    /// its identity, one that keeps no pool `Error::Unsupported`. Stated by
    /// every engine: no default.
    fn chunk_table(&self) -> Result<ChunkTable>;

    /// Test builds (`test-slot-fill`): the queue the runtime pushes the
    /// pool's given-back byte ranges to ([`crate::chunk::PoisonQueue`]). An
    /// engine that takes it fills them before its next verb; the default
    /// leaves them as they are.
    fn poison_queue(&mut self, queue: crate::chunk::PoisonQueue) {
        let _ = queue;
    }
}

pub trait WeightCache: Engine {
    /// Which atoms of the streamable weights
    /// ([`crate::chunk::ChunkFacts::weights`]) are resident from the next
    /// fire on, and in which pool slots; the whole set each time. The
    /// runtime calls it once a governor tick at most, ordered before the
    /// next fire; the engine fills slots newly named (from its host copy)
    /// before a fire reads them. A use of an atom not named is the
    /// engine's: it streams through a staging slot and is not kept.
    ///
    /// Answers the bytes the engine holds back of the chunks it stated
    /// ([`crate::chunk::ChunkFacts::held_bytes`]) once it has taken the
    /// set. An engine that armed nothing at load arms at the residency the
    /// load starts with and settles its fit there, so it holds less from
    /// then on than its load stated; the runtime lifts the pool's hold-back
    /// by that answer before the load returns. Nothing moves what is held
    /// after that: every later answer repeats it.
    fn set_residency(&mut self, residency: &WeightResidency) -> Result<u64>;

    /// How often fires read each streamable atom, resident or not: the
    /// record the runtime orders the weight cache by. An engine may answer
    /// a call behind (the reads between the two calls before, its use
    /// counters read without waiting for the device), every read counted
    /// once.
    fn uses(&mut self) -> Result<WeightUses>;

    fn reload(&mut self, reload: &Reload) -> Result<Reloaded> {
        let _ = reload;
        Err(Error::unsupported(self.kind(), "reload_weights"))
    }
}

pub trait Tiers: Engine {
    /// Copies slots of one shape between tiers or within one; replaces
    /// [`Tiers::copy_kv`] and [`Tiers::copy_state`] once every backend
    /// serves it.
    ///
    /// Tiers (CONTRACT-BC 22): an engine that states
    /// [`crate::chunk::ChunkFacts::host_chunks`] moves whole slots of every
    /// state shape between its device domain and
    /// [`crate::transfer::MemoryDomain::HostPinned`], a host ref `r` of
    /// shape `s` at [`crate::chunk::SlotShape::tier_offset`] of its host
    /// chunks, laid out as the device slot (one span a slot); one that
    /// states [`crate::chunk::ChunkFacts::disk_chunks`] moves whole slots
    /// of every state shape between the device (or the host tier) and
    /// [`crate::transfer::MemoryDomain::LocalDisk`], a disk ref laid out
    /// in its disk chunks as a host ref is in its host chunks. Token runs are device to device only. Each copy
    /// is ordered after every fire submitted before it and before every one
    /// after (a stream-ordered copy, or a drain), and copies in submission
    /// order: the runtime names a destination again as soon as the call
    /// returns. A source slot's memory may go to any other slot, of any
    /// shape, which anything the engine does may write (a bind's seeds, a
    /// channel's cells, a guest's stage, not a fire alone), so the runtime
    /// gives a source slot back only once the copy has read it: at once
    /// after this call, or when [`Tiers::copy_landing`] tells it.
    fn copy(&mut self, copy: &SlotCopy) -> Result<()>;

    /// Moves one record within the device `domain`: `from` and `to` are its
    /// pieces shape by shape in the record's order (its ring's pieces
    /// first, then its state's), as the pool states them to a lane, and a
    /// piece at the same slot in both stays where it is. Ordered as
    /// [`Tiers::copy`] is: fires submitted before it read and write `from`,
    /// every later one names `to`, and a slot of `from` may go back at once
    /// (the pool hands it on as the call returns), so whatever the engine
    /// writes there next is ordered behind the copy, by the stream it runs
    /// on, not by a wait. After it the record is the one `to`
    /// names, and nothing the engine keeps of it is kept under `from` any
    /// more: an engine that keeps a record by its first piece (what a fold
    /// left ahead of the runtime's count, the pieces a lane named it by)
    /// carries that to `to`'s first piece and forgets `from`'s, so the
    /// record that takes `from`'s first piece next inherits nothing. This
    /// default copies the pieces that move whole, shape by shape; it keeps
    /// nothing by key.
    fn move_record(
        &mut self,
        domain: MemoryDomain,
        from: &[(ShapeId, Vec<u32>)],
        to: &[(ShapeId, Vec<u32>)],
    ) -> Result<()> {
        for ((shape, src), (_, dst)) in from.iter().zip(to) {
            let slots: Vec<(u32, u32)> = src
                .iter()
                .zip(dst)
                .filter(|(src, dst)| src != dst)
                .map(|(&src, &dst)| (src, dst))
                .collect();
            if slots.is_empty() {
                continue;
            }
            self.copy(&SlotCopy {
                shape: *shape,
                src: domain,
                dst: domain,
                slots,
                runs: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// [`Tiers::copy`], answering whether its source slots may go
    /// back now (`true`): the copy has read them, or every write that could
    /// reach them after they go back is ordered behind the copy. `false`:
    /// the copy may still read them, and the engine calls the sink
    /// [`Tiers::on_landed`] gave it with `token` once it has read every
    /// source slot. The sink is called with [`Landing::Failed`] where the
    /// copy faulted; its sources then still hold their bytes (an engine never
    /// hands them on before telling). Every engine
    /// states it: an answer of `true` for a copy still reading its sources
    /// hands their memory to its next owner under the copy.
    fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool>;

    /// Where [`Tiers::copy_landing`] tells a copy landed.
    fn on_landed(&mut self, sink: LandingSink) {
        let _ = sink;
    }

    /// Returns once every copy submitted so far has read its sources and
    /// written its destinations: what a move that gives back slots a copy
    /// was still writing (an aborted restore's destinations) waits for, so
    /// no late write reaches them once they are another's. Every engine
    /// states it.
    fn settle(&mut self) -> Result<()>;

    /// The bytes of host tier slots (CONTRACT-BC 22): for each `(shape,
    /// refs)` in order, each ref's slot of that shape at
    /// [`crate::chunk::SlotShape::tier_offset`] of the host chunks, laid out
    /// as the device slot (what [`Tiers::copy`] moves whole), one
    /// slot after another; once every copy into them has landed (the
    /// runtime waits on that copy's completion first). What a shared pool's
    /// snapshot reads of a set's state: its record's pieces (the windowed
    /// layers' rings among them) and its rs list or window buffer slots,
    /// parked on the host.
    fn read(&mut self, slots: &[(crate::chunk::ShapeId, Vec<u32>)]) -> Result<Vec<u8>>;

    /// Writes `bytes`, laid out as [`Tiers::read`] returns
    /// them, into host tier slots `slots`; a later [`Tiers::copy`]
    /// from the host tier reads them.
    fn write(&mut self, slots: &[(crate::chunk::ShapeId, Vec<u32>)], bytes: &[u8]) -> Result<()>;

    /// The bytes of each device slot `(shape, slot ref)` whole, one entry a
    /// slot, once every fire before has landed: a snapshot's share of this
    /// engine ([`crate::driver::DeviceDriver::read_slots`]).
    fn read_slots(&mut self, slots: &[(crate::chunk::ShapeId, u32)]) -> Result<Vec<Vec<u8>>> {
        let _ = slots;
        Err(Error::unsupported(self.kind(), "read_slots"))
    }

    /// Writes `bytes[i]` over device slot `slots[i]` whole
    /// ([`crate::driver::DeviceDriver::write_slots`]).
    fn write_slots(
        &mut self,
        slots: &[(crate::chunk::ShapeId, u32)],
        bytes: &[Vec<u8>],
    ) -> Result<()> {
        let _ = (slots, bytes);
        Err(Error::unsupported(self.kind(), "write_slots"))
    }

    fn copy_kv(&mut self, copy: &KvCopy) -> Result<()>;

    fn copy_state(&mut self, copy: &StateCopy) -> Result<()> {
        let _ = copy;
        Err(Error::unsupported(self.kind(), "copy_state"))
    }
}

pub trait Peers: Engine {
    fn export(&self) -> Option<KvHandle>;

    /// How [`Peers::read`] lays out pages, when another engine of
    /// another layout should be able to take them; `None` when this one
    /// cannot say.
    fn layout(&self) -> Option<state::PageLayout>;

    /// The bytes of host kv slots `slots`, one slot after another, laid out
    /// as this engine lays a slot out, once every copy into them has landed.
    /// What one worker's slots hold, another worker of the same layout takes
    /// with [`Peers::write`].
    fn read(&mut self, slots: &[u32]) -> Result<Vec<u8>>;

    /// Writes `bytes`, laid out as [`Peers::read`] returns them, into
    /// host kv slots `slots`.
    fn write(&mut self, slots: &[u32], bytes: &[u8]) -> Result<()>;

    /// Reads resident device KV pages `pages` directly into canonical `ShardLayout`
    /// byte order for shard-side data-plane export (called inside the Shard process/actor).
    fn read_device_kv_bytes(&mut self, pages: &[u32]) -> Result<Vec<u8>> {
        let _ = pages;
        Err(Error::unsupported(self.kind(), "read_device_kv_bytes"))
    }

    /// Writes canonical `ShardLayout` bytes directly into resident device KV pages
    /// `pages` for shard-side data-plane import (called inside the Shard process/actor).
    fn write_device_kv_bytes(&mut self, pages: &[u32], bytes: &[u8]) -> Result<()> {
        let _ = (pages, bytes);
        Err(Error::unsupported(self.kind(), "write_device_kv_bytes"))
    }

    /// Exports local KV pages directly from shard(s) to a TCP `pie-pool`
    /// without routing raw KV bytes through the Runtime process, and `record`
    /// with them ([`crate::wire::ShardMutation::ExportKvToPool`]).
    fn export_kv_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: &[u32],
        record: Option<u32>,
    ) -> Result<(u64, Vec<state::ShardLayout>)> {
        let _ = (pool_addr, logical_keys, pages, record);
        Err(Error::unsupported(self.kind(), "export_kv_to_pool"))
    }

    /// Imports and reshards KV pages directly from a TCP `pie-pool` into
    /// shard(s) without routing raw KV bytes through the Runtime process.
    fn import_kv_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        local_pages: &[u32],
        record: Option<u32>,
    ) -> Result<u64> {
        let _ = (pool_addr, src_layouts, logical_keys, local_pages, record);
        Err(Error::unsupported(self.kind(), "import_kv_from_pool"))
    }
}

pub trait Taps: Engine {
    /// The groups a tapped page's planes are read out in, each as spans
    /// `(offset, bytes)` of a host kv slot, in the order they land; `None`:
    /// this engine taps nothing.
    fn groups(&self) -> Option<TapGroups>;

    fn subscribe(&mut self, sink: TapSink);
}

// `Engine` stays object safe: the runtime holds engines as `dyn Engine`.
const _: Option<&dyn Engine> = None;
