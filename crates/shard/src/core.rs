//! Canonical shard backend (`ShardCore<D: DeviceDriver>`) owning `VmPool`,
//! shard-local OS-pressure memory governance, remote weight slice streaming,
//! direct shard-to-pool KV resharding, and direct `FrameId` execution without
//! any `FrameIdMap` or `Engine` adapter indirection.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use engine::driver::{DeviceDriver, DriverLoaded};
use engine::error::{Error, Result};
use engine::fire::FrameSubmission;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, EventSink, FrameAck, FramePacket, PageKind, ShardEvent,
    ShardFacts, ShardLoadPlan, ShardMutation,
};
use engine::{LostBy, StepDone, StepOutcome};

use crate::vm_pool::GuestNeed;

/// Backs at boot the activation span state can be placed in, where the
/// driver backs the span on demand, and leaves the driver at its first
/// (narrowest) activation rung: fires raise it through `EnsureFireTokens`
/// to the rung that holds them, as the runtime's own pool does. A rung
/// armed wider than a fire needs changes which recorded body serves it, and
/// on a backend whose kernels are chosen per rung (Metal's dense ladder)
/// that changes the logits.
///
/// State is placed below the top the pool keeps for the activation (the
/// current rung's chunks, or the whole span where the driver states one).
/// Where the driver states one, no state reaches the span and nothing is
/// backed here: the rung's carve is the driver's own to back (`set_rung`),
/// so an idle process holds the narrowest rung's activation, not the
/// widest's. Where it states none, state may lie in the span above the
/// narrowest rung, and the widest rung's chunks are backed for it.
fn commit_boot_activation_span(
    driver: &mut dyn DeviceDriver,
    act_rungs: &[(u32, u32)],
    span_on_demand: bool,
    seg_chunks: u32,
    act_span_chunks: Option<u32>,
) {
    let Some(&(_, widest_chunks)) = act_rungs.last() else {
        return;
    };
    if span_on_demand && act_span_chunks.is_none() && widest_chunks > 0 {
        let _ = driver.commit_span(widest_chunks.div_ceil(seg_chunks));
    }
}

fn push_event(
    sink: &Arc<Mutex<Option<EventSink>>>,
    events: &Arc<Mutex<Vec<ShardEvent>>>,
    ev: ShardEvent,
) {
    if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
        cb(ev);
    } else {
        events.lock().unwrap().push(ev);
    }
}

/// Direct shard backend wrapping any concrete [`DeviceDriver`].
pub struct ShardCore<D: DeviceDriver> {
    driver: D,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    losses: Arc<Mutex<crate::losses::Losses>>,
    /// How long the device is waited for once it is asked whether it stands.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    silence: std::time::Duration,
    sync_frame: Arc<AtomicU64>,
    sync_emitted: Arc<AtomicU32>,
    vm_pool: crate::vm_pool::VmPool,
    auth_token: Option<String>,
    checkpoint_override: Option<std::path::PathBuf>,
    /// This machine's device budget ([`Self::with_device_budget`]).
    device_budget: Option<u64>,
    blob_cache_dir: Option<std::path::PathBuf>,
    /// Where this machine keeps its shards' shares of snapshots
    /// ([`crate::snapshot_store`]); `None` keeps none.
    snapshot_dir: Option<std::path::PathBuf>,
    /// The snapshots being kept and written back, by job
    /// ([`engine::wire::SnapshotSlots::job`]).
    #[cfg(not(target_arch = "wasm32"))]
    saving: std::collections::HashMap<u64, crate::snapshot_store::Saving>,
    #[cfg(not(target_arch = "wasm32"))]
    loading: std::collections::HashMap<u64, crate::snapshot_store::Loading>,
    multi_shard: bool,
    stated_steps: engine::StatedSteps,
    shard_layout: Option<state::ShardLayout>,
    asynchronous: bool,
    has_completion: bool,
    supports_peers: bool,
    supports_programs: bool,
    supports_channels: bool,
    page_size: u32,
    /// What the engine was last told of work in flight
    /// ([`engine::Engine::hold_warm`]).
    warm: bool,
}

/// The bytes a snapshot's save or load moves at once between the device and
/// its shard.
#[cfg(not(target_arch = "wasm32"))]
const SNAPSHOT_PIECE: u64 = 8 << 20;

/// How long a turn of a save or load goes on past its first piece, which has
/// waited for the fires in flight: the rest only copies, while the engine's
/// next fires wait for it.
#[cfg(not(target_arch = "wasm32"))]
const SNAPSHOT_TURN: std::time::Duration = std::time::Duration::from_millis(3);

/// Moves `piece` after `piece` for a turn, until one has nothing to move or
/// another would outlast the turn: whether any had. `quickest` is the least a
/// piece past a turn's first took its job, none known yet at the start: where
/// the host's memory is slow to fill, one alone may take longer than a turn.
#[cfg(not(target_arch = "wasm32"))]
fn snapshot_turn(
    quickest: &mut Option<std::time::Duration>,
    mut piece: impl FnMut() -> Result<bool>,
) -> Result<bool> {
    if !piece()? {
        return Ok(false);
    }
    let first = std::time::Instant::now();
    let mut at = first.elapsed();
    while at + quickest.unwrap_or_default() < SNAPSHOT_TURN && piece()? {
        let after = first.elapsed();
        let took = after - at;
        *quickest = Some(quickest.map_or(took, |least| least.min(took)));
        at = after;
    }
    Ok(true)
}

/// Whether a sequence's record holds `layer`, and no page.
#[cfg(not(target_arch = "wasm32"))]
fn is_kept(layer: &state::LayerLayout) -> bool {
    use state::LayerKind::{Recurrent, WindowedKv};
    matches!(layer.kind, Recurrent { .. } | WindowedKv { .. })
}

/// `record` as the one unit of a snapshot.
#[cfg(not(target_arch = "wasm32"))]
fn the_record(record: u32) -> engine::wire::SnapshotSlots {
    engine::wire::SnapshotSlots {
        job: 0,
        space: String::new(),
        snapshot: String::new(),
        shard: 0,
        slots: vec![(PageKind::Record, vec![record])],
    }
}

/// The layout a record of `bytes` lies in a pool under: one state, whole.
#[cfg(not(target_arch = "wasm32"))]
fn record_layout(of: &state::ShardLayout, bytes: u64) -> state::ShardLayout {
    state::ShardLayout {
        layers: vec![state::LayerLayout {
            layer: 0,
            kind: state::LayerKind::Recurrent { state_bytes: bytes },
            planes: 0,
            heads: state::HeadDistribution::Replicated,
            head_dim: 0,
            axis_order: state::PageAxisOrder::Nhd,
            encoding: state::ElementEncoding::Dense { dtype_bits: 8 },
        }],
        hybrid_boundary: None,
        ..of.clone()
    }
}

fn step_of(frame: engine::fire::FrameId, step: usize) -> StepDone {
    StepDone {
        frame,
        step: u32::try_from(step).unwrap_or(u32::MAX),
    }
}

/// `len` units of `share` from its `from`-th on.
#[cfg(not(target_arch = "wasm32"))]
fn part_of(
    share: &engine::wire::SnapshotSlots,
    from: usize,
    len: usize,
) -> engine::wire::SnapshotSlots {
    let (mut skip, mut left) = (from, len);
    let mut slots = Vec::new();
    for (kind, lids) in &share.slots {
        let first = skip.min(lids.len());
        let take = left.min(lids.len() - first);
        (skip, left) = (skip - first, left - take);
        if take > 0 {
            slots.push((*kind, lids[first..first + take].to_vec()));
        }
    }
    engine::wire::SnapshotSlots {
        slots,
        ..share.clone()
    }
}

/// The budget a load takes: the coordinator's `stated` and this machine's
/// `own`, the lesser where both are stated, either where one is.
fn lesser_budget(stated: Option<u64>, own: Option<u64>) -> Option<u64> {
    match (stated, own) {
        (Some(stated), Some(own)) => Some(stated.min(own)),
        (stated, own) => stated.or(own),
    }
}

impl<D: DeviceDriver> ShardCore<D> {
    pub fn new(driver: D) -> Self {
        Self {
            driver,
            sink: Arc::new(Mutex::new(None)),
            events: Arc::new(Mutex::new(Vec::new())),
            losses: Arc::default(),
            silence: engine::silence::RULE.ends,
            sync_frame: Arc::new(AtomicU64::new(u64::MAX)),
            sync_emitted: Arc::new(AtomicU32::new(0)),
            vm_pool: crate::vm_pool::VmPool::new(),
            auth_token: None,
            checkpoint_override: None,
            device_budget: None,
            blob_cache_dir: None,
            snapshot_dir: None,
            #[cfg(not(target_arch = "wasm32"))]
            saving: std::collections::HashMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            loading: std::collections::HashMap::new(),
            multi_shard: false,
            warm: false,
            stated_steps: engine::StatedSteps::default(),
            shard_layout: None,
            asynchronous: false,
            has_completion: false,
            supports_peers: false,
            supports_programs: false,
            supports_channels: false,
            page_size: 16,
        }
    }

    #[must_use]
    pub fn with_auth_token(mut self, token: String) -> Self {
        self.auth_token = Some(token);
        self
    }

    #[must_use]
    pub fn with_checkpoint_override(mut self, path: std::path::PathBuf) -> Self {
        self.checkpoint_override = Some(path);
        self
    }

    /// This machine's device budget: every load, and every budget the
    /// runtime moves later, takes the lesser of it and the coordinator's.
    /// A cluster's machines differ; each states what its own device gives.
    #[must_use]
    pub fn with_device_budget(mut self, bytes: u64) -> Self {
        self.device_budget = Some(bytes);
        self
    }

    /// `stated` bounded by this machine's own budget, where it states one.
    fn own_budget(&self, stated: Option<u64>) -> Option<u64> {
        lesser_budget(stated, self.device_budget)
    }

    /// This shard keeps its snapshot shares under `dir`, and first takes
    /// back what a crash left there.
    pub fn with_snapshot_dir(mut self, dir: std::path::PathBuf) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(error) = crate::snapshot_store::sweep(&dir) {
                tracing::warn!(%error, "snapshots: leftovers of a crash stay on disk");
            }
        }
        self.snapshot_dir = Some(dir);
        Ok(self)
    }

    /// Space `space` of this shard's snapshot store: one path component, in
    /// the store this machine names.
    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_space(&self, space: &str) -> Result<std::path::PathBuf> {
        crate::snapshot_store::component(space)?;
        let dir = self.snapshot_dir.as_ref().ok_or_else(|| {
            Error::unsupported(
                self.driver.kind(),
                "snapshots: this shard names no snapshot store",
            )
        })?;
        Ok(dir.join(space))
    }

    #[must_use]
    pub fn with_blob_cache_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.blob_cache_dir = Some(dir);
        self
    }

    pub fn into_inner(self) -> D {
        self.driver
    }

    pub fn inner(&self) -> &D {
        &self.driver
    }

    /// Primes the completion sinks and captures capabilities from a pre-built
    /// [`DriverLoaded`] without invoking [`DeviceDriver::load`] (used by unit-test mocks).
    pub fn prime_without_load(&mut self, info: DriverLoaded) -> ShardFacts {
        self.install_sinks();
        self.has_completion = info.has_completion;
        self.asynchronous = info.asynchronous;
        self.supports_peers = info.supports_peers;
        self.supports_programs = info.supports_programs;
        self.supports_channels = info.supports_channels;
        ShardFacts {
            kind: self.driver.kind().to_string(),
            page_size: self.page_size,
            loaded: info.loaded,
            device_facts: info.device_facts,
            readout_facts: info.readout_facts,
            fire_ceiling: info.fire_ceiling,
            cover_fingerprint: info.cover_fingerprint,
            kernel_consensus_digest: info
                .kernel_consensus_digest
                .or_else(|| self.driver.kernel_consensus_digest()),
            committed_covers: info
                .committed_covers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            skips_measuring: info.skips_measuring,
            measured_at_load: info.measured_at_load,
            asynchronous: info.asynchronous,
            disk_kv_tier: info.disk_kv_tier,
            supports_programs: info.supports_programs,
            supports_channels: info.supports_channels,
            channel_hold_policy: info.channel_hold_policy,
            supports_peers: info.supports_peers,
            supports_vm_memory: false,
            vm_packs_records: false,
            vm_swap_pages: 0,
            vm_host_chunks: 0,
            vm_disk_chunks: 0,
            shard_layout: None,
        }
    }

    fn emit(&self, event: ShardEvent) {
        push_event(&self.sink, &self.events, event);
    }

    /// [`crate::vm_pool::VmPool::channel_need`] and
    /// [`crate::vm_pool::VmPool::instance_need`] over `mutations`: what its
    /// guest takes open at most, in the shape they lay it.
    fn guest_need(&mut self, mutations: &[ShardMutation]) -> Result<GuestNeed> {
        let opening: Vec<engine::ChannelId> = mutations
            .iter()
            .filter_map(|m| match m {
                ShardMutation::OpenChannel(reg) => Some(reg.id),
                _ => None,
            })
            .collect();
        let mut need = GuestNeed::default();
        for m in mutations {
            match m {
                ShardMutation::OpenChannel(reg) => {
                    self.vm_pool
                        .channel_need(&mut self.driver, reg, &mut need)?;
                }
                ShardMutation::BindInstance(binding) => {
                    self.vm_pool
                        .instance_need(&mut self.driver, binding, &opening, &mut need)?;
                }
                _ => {}
            }
        }
        Ok(need)
    }

    /// The pressure tick ahead of what the shard does next. A tick refused
    /// leaves what it could not move where it was; a later one tries again,
    /// ever longer apart, and each try refused is said.
    fn tick_pressure(&mut self) {
        if self.vm_pool.is_initialized()
            && let Err(error) = self.run_vm(|vm, d, evs| vm.tick_pressure(d, evs))
        {
            tracing::warn!(%error, "the pressure tick could not move the pool to its budget");
        }
    }

    fn run_vm<T>(
        &mut self,
        f: impl FnOnce(
            &mut crate::vm_pool::VmPool,
            &mut dyn DeviceDriver,
            &mut Vec<ShardEvent>,
        ) -> Result<T>,
    ) -> Result<T> {
        let mut evs = Vec::new();
        let res = f(&mut self.vm_pool, &mut self.driver, &mut evs);
        for ev in evs {
            self.emit(ev);
        }
        res
    }

    /// A turn of keeping `share`: its next units read off the device,
    /// the rest its writer's.
    #[cfg(not(target_arch = "wasm32"))]
    fn save_turn(&mut self, share: &engine::wire::SnapshotSlots) -> Result<ApplyResult> {
        use crate::snapshot_store::Saving;
        let count = share.slots.iter().map(|(_, lids)| lids.len()).sum();
        let mut saving = match self.saving.remove(&share.job) {
            Some(saving) => saving,
            None => Saving::begin(
                &self.snapshot_space(&share.space)?,
                &share.snapshot,
                share.shard,
                count,
            )?,
        };
        let mut waits = true;
        if saving.taken < count && !saving.failed() {
            let mut quickest = saving.quickest;
            waits = !snapshot_turn(&mut quickest, || {
                let more = saving.taken < count && !saving.failed() && !saving.behind();
                if more {
                    let units = self.piece_of(share, saving.taken)?;
                    saving.take(self.snapshot_units(&units, None)?);
                }
                Ok(more)
            })?;
            saving.quickest = quickest;
        } else if let Some((digest, bytes, fresh)) = saving.kept()? {
            self.saving.insert(share.job, saving);
            return Ok(ApplyResult::SlotsSaved {
                digest,
                bytes,
                fresh,
            });
        }
        self.saving.insert(share.job, saving);
        Ok(ApplyResult::SlotsPending { waits })
    }

    /// A turn of writing a kept share back: what its reader has ready.
    #[cfg(not(target_arch = "wasm32"))]
    fn load_turn(
        &mut self,
        share: &engine::wire::SnapshotSlots,
        digest: [u8; 32],
    ) -> Result<ApplyResult> {
        use crate::snapshot_store::Loading;
        let count = share.slots.iter().map(|(_, lids)| lids.len()).sum();
        let mut loading = match self.loading.remove(&share.job) {
            Some(loading) => loading,
            None => Loading::begin(
                &self.snapshot_space(&share.space)?,
                &share.snapshot,
                share.shard,
                digest,
                count,
            )?,
        };
        let mut quickest = loading.quickest;
        let waits = !snapshot_turn(&mut quickest, || {
            let from = loading.taken;
            let units = loading.next(SNAPSHOT_PIECE)?;
            let more = !units.is_empty();
            if more {
                let slots = part_of(share, from, units.len());
                self.snapshot_units(&slots, Some(units))?;
            }
            Ok(more)
        })?;
        loading.quickest = quickest;
        let done = loading.taken == count;
        self.loading.insert(share.job, loading);
        Ok(if done {
            ApplyResult::Unit
        } else {
            ApplyResult::SlotsPending { waits }
        })
    }

    /// The units of `share` from its `from`-th read at once: one, then as
    /// many as stay within [`SNAPSHOT_PIECE`].
    #[cfg(not(target_arch = "wasm32"))]
    fn piece_of(
        &self,
        share: &engine::wire::SnapshotSlots,
        from: usize,
    ) -> Result<engine::wire::SnapshotSlots> {
        let kinds = (share.slots.iter()).flat_map(|(kind, lids)| lids.iter().map(move |_| *kind));
        let (mut len, mut bytes) = (0, 0);
        for kind in kinds.skip(from) {
            bytes += self.vm_pool.unit_bytes(kind)?;
            if len > 0 && bytes > SNAPSHOT_PIECE {
                break;
            }
            len += 1;
        }
        Ok(part_of(share, from, len))
    }

    /// A snapshot's units on this shard, pinned for the while: read (`write`
    /// `None`), each its slots' bytes, or written from `write`, unit for
    /// unit; then unpinned where this pinned them.
    #[cfg(not(target_arch = "wasm32"))]
    fn snapshot_units(
        &mut self,
        share: &engine::wire::SnapshotSlots,
        write: Option<Vec<Vec<Vec<u8>>>>,
    ) -> Result<Vec<Vec<Vec<u8>>>> {
        self.run_vm(|vm, driver, events| {
            let saved = write.as_deref().unwrap_or_default();
            let (units, pinned) = vm.pin_units(driver, &share.slots, saved, events)?;
            let moved = (|| -> Result<Vec<Vec<Vec<u8>>>> {
                let slots: Vec<_> = units.iter().flatten().copied().collect();
                match write {
                    None => {
                        let mut bytes = driver.read_slots(&slots)?.into_iter();
                        Ok(units
                            .iter()
                            .map(|unit| bytes.by_ref().take(unit.len()).collect())
                            .collect())
                    }
                    Some(kept) => {
                        if kept.len() != units.len()
                            || kept.iter().zip(&units).any(|(k, u)| k.len() != u.len())
                        {
                            return Err(Error::Invalid(
                                "a snapshot's units are not of this load's slots".into(),
                            ));
                        }
                        let bytes: Vec<Vec<u8>> = kept.into_iter().flatten().collect();
                        driver.write_slots(&slots, &bytes)?;
                        Ok(Vec::new())
                    }
                }
            })();
            let released = vm.release_units(driver, &pinned, events);
            let moved = moved?;
            released?;
            Ok(moved)
        })
    }

    /// This shard's layout, and of it the layers whose rows its pages hold,
    /// for a run moved through a pool: a load whose sequences keep more in a
    /// record names it, any other names none.
    #[cfg(not(target_arch = "wasm32"))]
    fn moved_layouts(
        &self,
        what: &str,
        record: Option<u32>,
    ) -> Result<(state::ShardLayout, state::ShardLayout)> {
        let layout = (self.shard_layout.clone())
            .ok_or_else(|| Error::Invalid(format!("{what} before Open")))?;
        match (layout.hybrid_boundary.is_some(), record) {
            (true, None) => {
                return Err(Error::Invalid(format!(
                    "{what}: a sequence of this load keeps a recurrent state or a window no page \
                     holds, and its record is not named"
                )));
            }
            (false, Some(record)) => {
                return Err(Error::Invalid(format!(
                    "{what}: a sequence of this load keeps no record, and {record} is named"
                )));
            }
            _ => {}
        }
        let paged = layout.of_layers(|l| !is_kept(l));
        Ok((layout, paged))
    }

    /// `pages`, and what `record` holds, pushed to the pool at `pool_addr`.
    /// The layout answered states the record's bytes.
    #[cfg(not(target_arch = "wasm32"))]
    fn export_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: Vec<u32>,
        record: Option<u32>,
    ) -> Result<ApplyResult> {
        use transport::reshard::{packed, push_shard_to_pool_sync, record_key};
        let (mut layout, paged) = self.moved_layouts("ExportKvToPool", record)?;
        let phys = self.translate_kv_pages(pages)?;
        let data = self.driver.read_device_kv_bytes(&phys)?;
        let mut bytes_transferred = push_shard_to_pool_sync(pool_addr, &paged, logical_keys, data)
            .map_err(Error::Device)?;
        if let Some((record, key)) = record.zip(record_key(logical_keys)) {
            let held = packed(&self.snapshot_units(&the_record(record), None)?.concat());
            let whole = record_layout(&layout, held.len() as u64);
            if let Some(boundary) = &mut layout.hybrid_boundary {
                boundary.recurrent_state_bytes = held.len() as u64;
            }
            bytes_transferred +=
                push_shard_to_pool_sync(pool_addr, &whole, &[key], held).map_err(Error::Device)?;
        }
        Ok(ApplyResult::KvExported {
            bytes_transferred,
            layout: Box::new(layout),
        })
    }

    /// A run [`Self::export_to_pool`] pushed, fetched into `pages` and
    /// `record`. Pages are cut anew between groups of any two widths; a
    /// record is this engine's own bytes, and goes to the rank that holds the
    /// same share of it.
    #[cfg(not(target_arch = "wasm32"))]
    fn import_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        pages: Vec<u32>,
        record: Option<u32>,
    ) -> Result<ApplyResult> {
        use transport::reshard::{fetch_resharded_from_pool_sync, record_key, unpacked};
        let (layout, paged) = self.moved_layouts("ImportKvFromPool", record)?;
        let sources: Vec<state::ShardLayout> = (src_layouts.iter())
            .map(|src| src.of_layers(|l| !is_kept(l)))
            .collect();
        let phys = self.translate_kv_pages(pages)?;
        let (buf, mut bytes_transferred) =
            fetch_resharded_from_pool_sync(pool_addr, &sources, &paged, logical_keys)
                .map_err(Error::Device)?;
        let share = |of: &state::ShardLayout| (of.pp_stage, of.tp_rank, of.tp_size);
        let held = match record.zip(record_key(logical_keys)) {
            None => None,
            Some((record, key)) => {
                let src = (src_layouts.iter())
                    .find(|src| share(src) == share(&layout) && src.layers == layout.layers)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "ImportKvFromPool: a record moves between groups cut alike, and none \
                             of the {} sources holds rank {} of {}'s share",
                            src_layouts.len(),
                            layout.tp_rank,
                            layout.tp_size
                        ))
                    })?;
                let bytes =
                    (src.hybrid_boundary.as_ref()).map_or(0, |held| held.recurrent_state_bytes);
                let (held, moved) = fetch_resharded_from_pool_sync(
                    pool_addr,
                    &[record_layout(src, bytes)],
                    &record_layout(&layout, bytes),
                    &[key],
                )
                .map_err(Error::Device)?;
                bytes_transferred += moved;
                let pieces = unpacked(&held).ok_or_else(|| {
                    Error::Invalid("ImportKvFromPool: the pool's record is not one".into())
                })?;
                Some((record, pieces))
            }
        };
        self.driver.write_device_kv_bytes(&phys, &buf)?;
        if let Some((record, pieces)) = held {
            self.snapshot_units(&the_record(record), Some(vec![pieces]))?;
        }
        Ok(ApplyResult::KvImported { bytes_transferred })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn translate_kv_pages(&self, pages: Vec<u32>) -> Result<Vec<u32>> {
        if self.vm_pool.is_initialized() {
            pages
                .iter()
                .map(|&p| self.vm_pool.translate_kv_page(p))
                .collect()
        } else {
            Ok(pages)
        }
    }

    /// Refuses a fire on a device that lost several rounds of steps in a row
    /// and does not land an empty one now: beyond help, which is told the
    /// shard's fault sink. One whose engine cannot ask it is not given up for
    /// that. A page keeps no thread that could wait for it.
    #[cfg(not(target_arch = "wasm32"))]
    fn device_stands(&mut self) -> Result<()> {
        let Some(last) = self.losses.lock().expect("losses poisoned").asks() else {
            return Ok(());
        };
        let (told, answer) = std::sync::mpsc::channel();
        let asked = self.driver.ask_device(Box::new(move |refused| {
            let _ = told.send(refused);
        }));
        let refused = match asked {
            Ok(()) => (answer.recv_timeout(self.silence))
                .unwrap_or_else(|_| Some(format!("nothing within {:?}", self.silence))),
            Err(Error::Unsupported { .. }) => {
                tracing::warn!(
                    engine = self.driver.kind(),
                    %last,
                    "the device lost several rounds of steps; this engine cannot ask whether it \
                     stands, and serves on"
                );
                self.losses.lock().expect("losses poisoned").stands();
                return Ok(());
            }
            Err(error) => Some(error.to_string()),
        };
        let Some(why) = refused else {
            tracing::warn!(%last, "the device lost several rounds of steps, and stands");
            self.losses.lock().expect("losses poisoned").stands();
            return Ok(());
        };
        let said = format!(
            "the device lost every step of several rounds (the last: {last}) and does not land \
             an empty one: {why}"
        );
        engine::note_device_ended();
        self.emit(ShardEvent::Fault(said.clone()));
        Err(Error::Device(said))
    }

    #[cfg(target_arch = "wasm32")]
    fn device_stands(&mut self) -> Result<()> {
        Ok(())
    }

    /// Submits `frame` as `id`, its steps numbered for what they say of the
    /// device ([`crate::losses`]).
    fn submit_counted(
        &mut self,
        id: engine::fire::FrameId,
        frame: &FrameSubmission,
    ) -> Result<engine::fire::FrameTicket> {
        {
            let mut losses = self.losses.lock().expect("losses poisoned");
            (0..frame.steps.len()).for_each(|step| losses.given(step_of(id, step)));
        }
        let submitted = self.driver.submit(id, frame);
        // Refused, it may have sent the device what its answer names none
        // of, and all of it goes back with that answer. Seldom: a shortage
        // of room is met at the flush, before the engine is asked.
        let refused = (submitted.as_ref()).is_ok_and(|ticket| !ticket.refused.is_empty());
        if (submitted.is_err() || refused)
            && let Err(why) = self.driver.await_device()
        {
            tracing::error!(frame = id.0, %why, "a refused frame's sent part was not waited for");
        }
        match &submitted {
            Ok(ticket) => self.never_ran(id, ticket.steps.len()..frame.steps.len()),
            Err(error) => self.failed(id, frame.steps.len(), error),
        }
        submitted
    }

    /// [`DeviceDriver::settle_frame`] of frame `id`, a failure counted as its
    /// submission's is.
    fn settle_counted(
        &mut self,
        id: engine::fire::FrameId,
        ticket: &mut engine::fire::FrameTicket,
    ) -> Result<()> {
        let settled = self.driver.settle_frame(ticket);
        if let Err(error) = &settled {
            self.failed(id, ticket.steps.len(), error);
        }
        settled
    }

    /// The `steps` steps of frame `id` failed together by `error`: one round.
    fn failed(&self, id: engine::fire::FrameId, steps: usize, error: &Error) {
        let outcome = StepOutcome::lost(1, LostBy::of(error), error.to_string());
        (self.losses.lock().expect("losses poisoned")).settled(step_of(id, 0), &outcome);
        self.never_ran(id, 0..steps);
    }

    fn never_ran(&self, id: engine::fire::FrameId, steps: std::ops::Range<usize>) {
        let mut losses = self.losses.lock().expect("losses poisoned");
        steps.for_each(|step| losses.kept(step_of(id, step)));
    }

    /// Step `at` of a frame settled inside its submit committed, told by no
    /// one.
    fn commit_untold(&self, at: StepDone) {
        let outcome = StepOutcome::committed();
        (self.losses.lock().expect("losses poisoned")).settled(at, &outcome);
        self.emit(ShardEvent::StepSettled {
            done: at,
            outcome,
            outbound_cells: Vec::new(),
            outbound_drained: false,
        });
    }

    fn install_sinks(&mut self) {
        let (sink, events, losses, sync_frame, sync_emitted) = (
            Arc::clone(&self.sink),
            Arc::clone(&self.events),
            Arc::clone(&self.losses),
            Arc::clone(&self.sync_frame),
            Arc::clone(&self.sync_emitted),
        );
        self.driver
            .on_complete(Arc::new(move |done: StepDone, mut outcome: StepOutcome| {
                if done.frame.0 == sync_frame.load(Ordering::Acquire) {
                    sync_emitted.fetch_add(1, Ordering::AcqRel);
                }
                (losses.lock().expect("losses poisoned")).settled(done, &outcome);
                let outbound_cells = std::mem::take(&mut outcome.outbound_cells);
                push_event(
                    &sink,
                    &events,
                    ShardEvent::StepSettled {
                        done,
                        outcome,
                        outbound_cells,
                        outbound_drained: false,
                    },
                );
            }));
        // A device that died under the engine settles nothing more: its fault
        // is the shard's fatal fault, which fails what is in flight and ends
        // the process in the structured fatal exit.
        let (sink, events) = (Arc::clone(&self.sink), Arc::clone(&self.events));
        self.driver.on_device_fault(Arc::new(move |reason| {
            push_event(&sink, &events, ShardEvent::Fault(reason))
        }));
    }

    fn apply_one(&mut self, mutation: ShardMutation) -> Result<ApplyResult> {
        self.driver.bind_thread()?;
        let kind = self.driver.kind();
        match mutation {
            ShardMutation::RegisterProgram { reg, prewarm_only } => {
                if prewarm_only {
                    self.driver.prewarm_programs(&[reg])?;
                    Ok(ApplyResult::Unit)
                } else {
                    let id = self.driver.register_program(&reg)?;
                    Ok(ApplyResult::ProgramRegistered { id })
                }
            }
            ShardMutation::CloseProgram(id) => {
                self.driver.close_program(id)?;
                self.vm_pool.forget_program(id);
                Ok(ApplyResult::Unit)
            }
            ShardMutation::BindInstance(mut binding) => {
                let guard = if self.supports_programs {
                    self.run_vm(|vm, drv, evs| vm.prepare_instance(drv, &mut binding, evs))?
                } else {
                    None
                };
                let bound = match self.driver.bind_instance(&binding) {
                    Ok(b) => b,
                    Err(e) => {
                        self.vm_pool.release_instance_guard(guard);
                        return Err(e);
                    }
                };
                if binding.geometry == eta_ir::registry::GeometryClass::DeviceGeometry {
                    self.vm_pool.note_device_geometry(bound.id);
                }
                self.vm_pool.track_instance(bound.id, guard);
                Ok(ApplyResult::BoundInstance(bound))
            }
            ShardMutation::CloseInstance(id) => {
                self.driver.close_instance(id)?;
                self.vm_pool.release_instance(id);
                Ok(ApplyResult::Unit)
            }
            ShardMutation::BeamList { instance, beam } => {
                let phys = self.driver.beam_list(instance, beam)?;
                Ok(ApplyResult::U32Vec(
                    self.vm_pool.reverse_translate_kv_pages(phys),
                ))
            }
            ShardMutation::RegisterAdapter(reg) => {
                self.driver.register_adapter(&reg)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::OpenChannel(mut reg) => {
                let alloc = if self.supports_channels {
                    self.run_vm(|vm, drv, evs| vm.prepare_channel(drv, &mut reg, evs))?
                } else {
                    crate::vm_pool::ChannelAlloc::default()
                };
                let registered = match self.driver.open_channel(&reg) {
                    Ok(r) => r,
                    Err(e) => {
                        self.vm_pool.release_untracked_channel(alloc);
                        return Err(e);
                    }
                };
                self.vm_pool.track_channel(registered.id, alloc);
                Ok(ApplyResult::RegisteredChannel(registered))
            }
            ShardMutation::CloseChannel(id) => {
                self.driver.close_channel(id)?;
                self.vm_pool.release_channel(id);
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PublishChannel {
                instance,
                channel,
                cell,
            } => Ok(ApplyResult::Bool(
                self.driver.publish_channel(instance, channel, &cell)?,
            )),
            ShardMutation::TakeChannel { instance, channel } => Ok(ApplyResult::OptBytes(
                self.driver.take_channel(instance, channel)?,
            )),
            ShardMutation::ExportKvToPool {
                pool_addr,
                logical_keys,
                pages,
                record,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if !self.supports_peers {
                        return Err(Error::unsupported(kind, "export_kv_to_pool"));
                    }
                    self.export_to_pool(&pool_addr, &logical_keys, pages, record)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (pool_addr, logical_keys, pages, record);
                    Err(Error::unsupported(kind, "export_kv_to_pool"))
                }
            }
            ShardMutation::SaveSlots(share) => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.save_turn(&share)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = share;
                    Err(Error::unsupported(kind, "save_slots"))
                }
            }
            ShardMutation::LoadSlots { slots, digest } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.load_turn(&slots, digest)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (slots, digest);
                    Err(Error::unsupported(kind, "load_slots"))
                }
            }
            ShardMutation::EndSlots { job } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.saving.remove(&job);
                    self.loading.remove(&job);
                }
                #[cfg(target_arch = "wasm32")]
                let _ = job;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::DropSlots {
                space,
                snapshot,
                shard,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let space = self.snapshot_space(&space)?;
                    crate::snapshot_store::drop_share(&space, &snapshot, shard)?;
                    Ok(ApplyResult::Unit)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (space, snapshot, shard);
                    Err(Error::unsupported(kind, "drop_slots"))
                }
            }
            ShardMutation::ImportKvFromPool {
                pool_addr,
                src_layouts,
                logical_keys,
                local_pages,
                record,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if !self.supports_peers {
                        return Err(Error::unsupported(kind, "import_kv_from_pool"));
                    }
                    self.import_from_pool(
                        &pool_addr,
                        &src_layouts,
                        &logical_keys,
                        local_pages,
                        record,
                    )
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (pool_addr, src_layouts, logical_keys, local_pages, record);
                    Err(Error::unsupported(kind, "import_kv_from_pool"))
                }
            }
            ShardMutation::ResolveStepControl { mut step, control } => {
                if self.vm_pool.is_initialized() {
                    self.run_vm(|vm, d, evs| vm.grow_step_records(d, &step, evs))?;
                    self.vm_pool.translate_step(&mut step)?;
                }
                Ok(ApplyResult::StepControl(Box::new(
                    self.driver.resolve_step_control(&step, control)?,
                )))
            }
            ShardMutation::AllocPages {
                kind: PageKind::Record,
                pages,
            } => {
                self.run_vm(|vm, d, evs| {
                    for &id in &pages {
                        vm.alloc_record(d, id, evs)?;
                    }
                    Ok(())
                })?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::AllocPages { kind, pages } => {
                self.run_vm(|vm, d, evs| vm.alloc_pages(d, kind, &pages, evs))?;
                Ok(ApplyResult::Unit)
            }
            // (a record is copied by the fire that writes the copy)
            ShardMutation::ClonePages {
                kind: PageKind::Record,
                ..
            } => Err(Error::unsupported(
                self.driver.kind(),
                "clone_pages of records",
            )),
            ShardMutation::ClonePages { kind, pairs } => {
                self.run_vm(|vm, d, evs| vm.clone_pages(d, kind, &pairs, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::UnpinPages {
                kind: PageKind::Record,
                pages,
                mode,
            } => {
                self.run_vm(|vm, d, evs| vm.unpin_records(d, &pages, mode, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::UnpinPages { kind, pages, mode } => {
                self.run_vm(|vm, d, evs| vm.unpin_pages(d, kind, &pages, mode, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PinPages {
                kind: PageKind::Record,
                pages,
            } => {
                self.run_vm(|vm, d, evs| vm.pin_records(d, &pages, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PinPages { kind, pages } => {
                self.run_vm(|vm, d, evs| vm.pin_pages(d, kind, &pages, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::FreePages {
                kind: PageKind::Record,
                pages,
            } => {
                self.vm_pool.free_records(&pages)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::FreePages { kind, pages } => {
                self.vm_pool.free_pages(kind, &pages)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::EnsureFireTokens(tokens) => {
                Ok(ApplyResult::U32(self.run_vm(|vm, d, evs| {
                    vm.ensure_fire_tokens(d, tokens, evs)
                })?))
            }
            ShardMutation::UpdateBudget {
                device_bytes,
                yield_ratio,
            } => {
                let device_bytes = self.own_budget(device_bytes);
                self.run_vm(|vm, d, evs| vm.update_budget(d, device_bytes, yield_ratio, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::BackMore { chunks } => {
                self.run_vm(|vm, d, evs| vm.back_more(d, chunks, evs))?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::AwaitDevice => {
                self.driver.await_device()?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::TickBudget => {
                self.tick_pressure();
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CapWeightLoan(cap) => Ok(ApplyResult::U64(
                self.run_vm(|vm, d, _| vm.cap_weight_loan(d, cap))?,
            )),
        }
    }
}

impl<D: DeviceDriver> ShardCore<D> {
    fn fire_local_inner(
        &mut self,
        client_frame_id: engine::fire::FrameId,
        frame: &FrameSubmission,
        barrier: bool,
    ) -> Result<engine::fire::FrameTicket> {
        if frame.steps.is_empty() {
            return Err(Error::Invalid("FrameSubmission carries no steps".into()));
        }
        self.device_stands()?;
        self.tick_pressure();
        let needs_rewrite = self.vm_pool.is_initialized()
            || (!self.stated_steps.shapes.is_empty()
                && frame.steps.iter().any(|s| s.shape.is_none()));
        let rewritten;
        let submission: &FrameSubmission = if needs_rewrite {
            let mut steps = frame.steps.clone();
            for step in &mut steps {
                if self.vm_pool.is_initialized() {
                    self.run_vm(|vm, d, evs| vm.grow_step_records(d, step, evs))?;
                    self.vm_pool.translate_step(step)?;
                }
                if step.shape.is_none() && !self.stated_steps.shapes.is_empty() {
                    let comp = engine::StepComposition::of(&step.lanes);
                    let shape = self.stated_steps.shapes.fire_shape(&comp).map_err(|gap| {
                        Error::Invalid(format!(
                            "shard {} has no covering recorded rung for step: {gap}",
                            self.driver.kind()
                        ))
                    })?;
                    step.shape = Some(shape);
                }
            }
            rewritten = FrameSubmission {
                steps,
                cleared: frame.cleared,
            };
            &rewritten
        } else {
            frame
        };

        let sync_settle = !self.asynchronous || barrier;
        if self.has_completion {
            for s in &submission.steps {
                self.driver.expect_fire(s);
            }
        }
        if sync_settle {
            self.sync_emitted.store(0, Ordering::Release);
            self.sync_frame.store(client_frame_id.0, Ordering::Release);
        }
        let mut ticket = match self.submit_counted(client_frame_id, submission) {
            Ok(t) => {
                let live = self.driver.live();
                for step in submission.steps.iter().take(t.steps.len()) {
                    live.fired(step.shape);
                }
                t
            }
            Err(err) => {
                if sync_settle {
                    self.sync_frame.store(u64::MAX, Ordering::Release);
                }
                return Err(err);
            }
        };
        if sync_settle {
            let settle_res = self.settle_counted(client_frame_id, &mut ticket);
            if settle_res.is_ok() && self.has_completion {
                let _ = self.driver.publish_landed();
            }
            self.sync_frame.store(u64::MAX, Ordering::Release);
            settle_res?;
            let already = self.sync_emitted.load(Ordering::Acquire) as usize;
            for idx in already..ticket.steps.len() {
                self.commit_untold(step_of(client_frame_id, idx));
            }
        }
        Ok(engine::fire::FrameTicket {
            id: client_frame_id,
            steps: ticket.steps,
            refused: ticket.refused,
        })
    }
}

impl<D: DeviceDriver> ShardCore<D> {
    fn fire_packet(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if packet.steps.is_empty() {
            return Err(Error::Invalid("FramePacket carries no steps".into()));
        }
        if self.multi_shard {
            self.driver.bind_thread()?;
        }
        self.device_stands()?;
        // Shard-local OS-pressure memory governor tick (2ns no-op when yield=0 and no host_room).
        self.tick_pressure();

        let client_frame_id = packet.frame_id;
        let mut steps = Vec::with_capacity(packet.steps.len());
        let cleared = packet.cleared;
        for mut sp in packet.steps {
            let ctrl = sp.control.base();
            if ctrl.lanes() != sp.step.lanes.len() {
                return Err(Error::Invalid(format!(
                    "StepControl lane count ({}) != Step lanes ({})",
                    ctrl.lanes(),
                    sp.step.lanes.len()
                )));
            }
            if self.multi_shard
                && sp.step.attachments.is_empty()
                && !ctrl.tokens.is_empty()
                && ctrl.qo_indptr.len() == sp.step.lanes.len() + 1
            {
                for (i, lane) in sp.step.lanes.iter_mut().enumerate() {
                    let (s, e) = (ctrl.qo_indptr[i] as usize, ctrl.qo_indptr[i + 1] as usize);
                    if e <= ctrl.tokens.len() && e >= s {
                        lane.tokens.clear();
                        lane.tokens.extend_from_slice(&ctrl.tokens[s..e]);
                    }
                }
            }
            if self.vm_pool.is_initialized() {
                self.run_vm(|vm, d, evs| vm.grow_step_records(d, &sp.step, evs))?;
                self.vm_pool.translate_step(&mut sp.step)?;
            }
            if sp.step.shape.is_none() && !self.stated_steps.shapes.is_empty() {
                let comp = engine::StepComposition::of(&sp.step.lanes);
                let shape = self.stated_steps.shapes.fire_shape(&comp).map_err(|gap| {
                    Error::Invalid(format!(
                        "shard {} has no covering recorded rung for step: {gap}",
                        self.driver.kind()
                    ))
                })?;
                sp.step.shape = Some(shape);
            }
            for (instance, channel, cell) in sp.inbound_cells {
                let _ = self.driver.publish_channel(instance, channel, &cell)?;
            }
            steps.push(sp.step);
        }

        let sync_settle = !self.asynchronous || packet.barrier;
        if self.has_completion {
            for s in &steps {
                self.driver.expect_fire(s);
            }
        }
        if sync_settle {
            self.sync_emitted.store(0, Ordering::Release);
            self.sync_frame.store(client_frame_id.0, Ordering::Release);
        }
        let step_shapes: Vec<_> = steps.iter().map(|s| s.shape).collect();
        let mut ticket =
            match self.submit_counted(client_frame_id, &FrameSubmission { steps, cleared }) {
                Ok(t) => {
                    let live = self.driver.live();
                    for shape in step_shapes.into_iter().take(t.steps.len()) {
                        live.fired(shape);
                    }
                    t
                }
                Err(err) => {
                    if sync_settle {
                        self.sync_frame.store(u64::MAX, Ordering::Release);
                    }
                    return Err(err);
                }
            };

        if sync_settle {
            let settle_res = self.settle_counted(client_frame_id, &mut ticket);
            if settle_res.is_ok() && self.has_completion {
                let _ = self.driver.publish_landed();
            }
            self.sync_frame.store(u64::MAX, Ordering::Release);
            settle_res?;
            let already = self.sync_emitted.load(Ordering::Acquire) as usize;
            for idx in already..ticket.steps.len() {
                self.commit_untold(step_of(client_frame_id, idx));
            }
        }
        Ok(FrameAck {
            frame_id: client_frame_id,
            steps: ticket.steps,
            refused: ticket.refused,
            live_tallies: self.driver.live().snapshot(),
        })
    }
}

impl<D: DeviceDriver> ShardCore<D> {
    fn apply_all(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut results = Vec::with_capacity(mutations.len());
        // A batch of channel reads and writes alone moves nothing in the
        // pool: its kv target and warmth stand as the last batch left them.
        let touches_pool = mutations.iter().any(|m| {
            !matches!(
                m,
                ShardMutation::TakeChannel { .. } | ShardMutation::PublishChannel { .. }
            )
        });
        // A batch that allocates several records or kv pages grows the
        // pool for all of them at once.
        if self.vm_pool.is_initialized() {
            let (mut records, mut kv_pages) = (0u32, 0u32);
            for m in &mutations {
                if let ShardMutation::AllocPages { kind, pages } = m {
                    let n = u32::try_from(pages.len()).unwrap_or(u32::MAX);
                    match kind {
                        PageKind::Record => records = records.saturating_add(n),
                        PageKind::Kv => kv_pages = kv_pages.saturating_add(n),
                        _ => {}
                    }
                }
            }
            if records.saturating_add(kv_pages) > 0 {
                self.run_vm(|vm, d, _| vm.grow_ahead(d, records, kv_pages))?;
            }
        }
        // What the batch's guest takes (rings of the channels it opens, an
        // instance it binds) open at most, in the shape they lay it, read
        // before any is taken: a take refused short of room is refused for
        // all of it
        // ([`guest_short`]). Where it cannot be read yet (a program
        // the batch registers first), the take's own refusal stands.
        let guest_need_read = if self.vm_pool.is_initialized()
            && mutations.iter().any(|m| {
                matches!(
                    m,
                    ShardMutation::OpenChannel(_) | ShardMutation::BindInstance(_)
                )
            }) {
            self.guest_need(&mutations).ok()
        } else {
            None
        };
        if let Some(need) = &guest_need_read
            && let Err(why) = self.vm_pool.make_room_for(&mut self.driver, need)
        {
            // An engine that refuses a move has moved nothing: the takes
            // find what they find.
            tracing::warn!("the shard's guest state did not close up: {why}");
        }
        let mut prewarm_batch: Vec<engine::ProgramRegistration> = Vec::new();
        for m in mutations {
            match m {
                ShardMutation::RegisterProgram {
                    reg,
                    prewarm_only: true,
                } => {
                    prewarm_batch.push(reg);
                }
                other => {
                    if !prewarm_batch.is_empty() {
                        self.driver.bind_thread()?;
                        let count = prewarm_batch.len();
                        self.driver.prewarm_programs(&prewarm_batch)?;
                        prewarm_batch.clear();
                        results.extend(std::iter::repeat_n(ApplyResult::Unit, count));
                    }
                    let takes_guest = matches!(
                        other,
                        ShardMutation::OpenChannel(_) | ShardMutation::BindInstance(_)
                    );
                    let result = self.apply_one(other);
                    match result {
                        Ok(res) => results.push(res),
                        Err(err) => {
                            // Roll back any channels opened earlier in this batch
                            // (e.g. a batched OpenChannel* + BindInstance that failed
                            // partway through) so the shard never leaks orphan rings.
                            for prev in results.iter().rev() {
                                if let ApplyResult::RegisteredChannel(ch) = prev {
                                    let _ = self.driver.close_channel(ch.id);
                                    self.vm_pool.release_channel(ch.id);
                                }
                            }
                            if let Some(event) = self.vm_pool.capacity_event_if_changed() {
                                self.emit(event);
                            }
                            return Err(match &guest_need_read {
                                Some(need) if takes_guest => guest_short(
                                    err,
                                    need.asked(self.vm_pool.safe_state_chunks_capacity()),
                                    self.vm_pool.free_chunks_below_limit(),
                                    self.vm_pool.lacks(need),
                                ),
                                _ => err,
                            });
                        }
                    }
                }
            }
        }
        if !prewarm_batch.is_empty() {
            self.driver.bind_thread()?;
            let count = prewarm_batch.len();
            self.driver.prewarm_programs(&prewarm_batch)?;
            results.extend(std::iter::repeat_n(ApplyResult::Unit, count));
        }
        if !touches_pool {
            return Ok(ApplyAck { results });
        }
        if let Some(event) = self.vm_pool.capacity_event_if_changed() {
            self.emit(event);
        }
        let warm = self.vm_pool.holds_pinned_state();
        if warm != self.warm {
            self.warm = warm;
            self.driver.hold_warm(warm);
        }
        Ok(ApplyAck { results })
    }
}

impl<D: DeviceDriver> Backend for ShardCore<D> {
    fn kind(&self) -> &str {
        self.driver.kind()
    }

    fn open(&mut self, mut plan: ShardLoadPlan) -> Result<ShardFacts> {
        plan.handshake
            .verify(&engine::wire::ShardHandshake::default())?;
        self.install_sinks();
        self.multi_shard = plan.coord.pp_size > 1 || plan.coord.tp_size > 1;
        self.vm_pool.bar_kv_moves(self.multi_shard);
        plan.request.residency.device.budget =
            self.own_budget(plan.request.residency.device.budget);
        if let Some(ckpt) = &self.checkpoint_override {
            plan.request.checkpoint = engine::load::Checkpoint::Path(ckpt.clone());
        } else if let engine::load::Checkpoint::Remote {
            local_path,
            stream_addr,
            model_tag,
        } = &plan.request.checkpoint
        {
            let force_stream = std::env::var_os("PIE_FORCE_WEIGHT_STREAM").is_some();
            if !force_stream && local_path.is_file() {
                plan.request.checkpoint = engine::load::Checkpoint::Path(local_path.clone());
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let cache_dir = self
                        .blob_cache_dir
                        .clone()
                        .unwrap_or_else(|| std::env::temp_dir().join("pie-blob-cache"));
                    let params = plan
                        .request
                        .trace
                        .params
                        .iter()
                        .map(|p| checkpoint::stream::ParamSliceRequest {
                            name: p.name.clone(),
                            block_group: 1,
                            cut: match &p.shard {
                                poem_ir::Split::Cut {
                                    axis,
                                    segments,
                                    heads,
                                } => Some(checkpoint::stream::ParamCut {
                                    axis: *axis,
                                    segments: segments.clone(),
                                    heads: heads.clone(),
                                }),
                                _ => None,
                            },
                        })
                        .collect();
                    let req = checkpoint::stream::RankSliceRequest {
                        model_tag: model_tag.clone(),
                        tp_rank: plan.coord.tp_rank,
                        tp_world: plan.coord.tp_size.max(1),
                        params,
                        have_key: None,
                        auth_token: self.auth_token.clone(),
                    };
                    let mat = checkpoint::stream::fetch_rank_slices_to_cache(
                        stream_addr,
                        &req,
                        &cache_dir,
                        checkpoint::stream::DEFAULT_BLOB_CACHE_BYTES,
                    )
                    .map_err(|e| Error::Load(format!("remote weight slice stream: {e}")))?;
                    tracing::info!(
                        path = %mat.path.display(),
                        key = %mat.manifest_key,
                        bytes = mat.bytes_transferred,
                        cache_hit = mat.cache_hit,
                        "materialized remote shard weights"
                    );
                    plan.request.checkpoint = engine::load::Checkpoint::Path(mat.path);
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (stream_addr, model_tag);
                    return Err(Error::Load(
                        "remote weight streaming is unavailable on wasm32".into(),
                    ));
                }
            }
        }
        self.driver
            .configure_shard(plan.coord, &plan.comm, self.auth_token.as_deref())?;
        let page_size = plan.request.budgets.page_size.max(1);
        let shard_layout = Some(engine::wire::shard_layout_from_trace(
            &plan.request.trace,
            plan.coord,
            page_size,
        ));
        self.shard_layout = shard_layout.clone();

        let mut info = self.driver.load(plan.request)?;
        self.page_size = page_size;
        self.stated_steps = info.loaded.caps.steps.clone();
        self.has_completion = info.has_completion;
        self.asynchronous = info.asynchronous;
        self.supports_peers = info.supports_peers;
        self.supports_programs = info.supports_programs;
        self.supports_channels = info.supports_channels;

        let device_domain = info
            .device_facts
            .as_ref()
            .map_or(engine::transfer::MemoryDomain::HostPinned, |f| f.domain);
        if !info.loaded.caps.chunks.shapes.is_empty() {
            let (act_rungs, span_on_demand, seg_chunks, act_span_chunks) = (
                info.loaded.caps.chunks.act_chunks.clone(),
                info.loaded.caps.chunks.span_backed_on_demand,
                info.loaded.caps.chunks.segment_chunks.max(1),
                info.loaded.caps.chunks.act_span_chunks,
            );
            self.vm_pool
                .set_capabilities(info.supports_pool, info.supports_tiers);
            self.vm_pool.init(
                &info.loaded.caps.chunks,
                device_domain,
                info.initial_chunk_table.take(),
            );
            self.vm_pool
                .promise_context(info.loaded.caps.limits.max_context);
            if info.supports_pool {
                commit_boot_activation_span(
                    &mut self.driver,
                    &act_rungs,
                    span_on_demand,
                    seg_chunks,
                    act_span_chunks,
                );
                self.vm_pool.set_current_rung_idx(0);
            }
            self.vm_pool.boot_weights(&mut self.driver)?;
            info.loaded.caps.chunks = self.vm_pool.logical_chunk_facts();
        }
        let vm_active = self.vm_pool.is_initialized();

        Ok(ShardFacts {
            kind: self.driver.kind().to_string(),
            page_size,
            loaded: info.loaded,
            device_facts: info.device_facts,
            readout_facts: info.readout_facts,
            fire_ceiling: info.fire_ceiling,
            cover_fingerprint: info.cover_fingerprint,
            kernel_consensus_digest: info
                .kernel_consensus_digest
                .or_else(|| self.driver.kernel_consensus_digest()),
            committed_covers: info
                .committed_covers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            skips_measuring: info.skips_measuring,
            measured_at_load: info.measured_at_load,
            asynchronous: info.asynchronous,
            disk_kv_tier: !vm_active && info.disk_kv_tier,
            supports_programs: info.supports_programs,
            supports_channels: info.supports_channels,
            channel_hold_policy: info.channel_hold_policy,
            supports_peers: info.supports_peers,
            supports_vm_memory: vm_active,
            vm_packs_records: self.vm_pool.packs_records(),
            vm_swap_pages: self.vm_pool.swap_kv_pages(),
            vm_host_chunks: self.vm_pool.host_chunks(),
            vm_disk_chunks: self.vm_pool.disk_chunks(),
            shard_layout,
        })
    }

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let applied = self.apply_all(mutations);
        self.vm_pool.forget_windows();
        applied
    }

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let res = self.fire_packet(packet);
        if let Err(e) = &res
            && self.multi_shard
        {
            // This rank leaves the step here; ranks mid-collective with it
            // would otherwise wait on a healthy link for bytes it never sends.
            // Fail its communicators on both ends so they error out at once.
            #[cfg(not(target_arch = "wasm32"))]
            tracing::error!(error = %e, "shard fire failed; aborting its cross-rank comm");
            self.driver
                .abort_comm(&format!("peer shard fire failed: {e}"));
        }
        res
    }

    #[inline]
    fn fire_local(
        &mut self,
        client_frame_id: engine::fire::FrameId,
        frame: &FrameSubmission,
        barrier: bool,
    ) -> Result<engine::fire::FrameTicket> {
        let res = self.fire_local_inner(client_frame_id, frame, barrier);
        if let Err(e) = &res
            && self.multi_shard
        {
            #[cfg(not(target_arch = "wasm32"))]
            tracing::error!(error = %e, "shard fire failed; aborting its cross-rank comm");
            self.driver
                .abort_comm(&format!("peer shard fire failed: {e}"));
        }
        res
    }

    fn drain_events(&mut self) -> Vec<ShardEvent> {
        self.tick_pressure();
        std::mem::take(&mut *self.events.lock().unwrap())
    }

    fn idle_pressure(&mut self, release: &dyn Fn() -> bool) -> Option<(f64, bool)> {
        self.vm_pool.idle_pressure(&mut self.driver, release)
    }

    fn set_event_sink(&mut self, sink: EventSink) {
        *self.sink.lock().unwrap() = Some(sink);
    }

    fn bind_thread(&mut self) -> Result<()> {
        self.driver.bind_thread()
    }

    fn live(&self) -> engine::live::Live {
        self.driver.live()
    }

    fn host_room(&self) -> Option<engine::HostRoom> {
        self.driver.host_room()
    }

    fn fire_ceiling(&self) -> Option<engine::load::FireCeiling> {
        self.driver.fire_ceiling()
    }

    fn committed_covers_static(&self) -> &'static [&'static str] {
        self.driver.committed_covers()
    }

    fn set_piggyback_channels(&mut self, _enabled: bool) {}
}

/// A guest take refused short of room (`Exhausted` of "chunks", or of a
/// run of them) is refused for all its batch's guest takes open at most
/// ([`GuestNeed::asked`], [`Error::GuestShort`]), not the part it
/// stopped at: the parts taken before that went back with the refusal, and
/// the runtime waits for the whole bind's room before it sends it again.
/// Room for the part alone stands at once and is short again at the next
/// part; room counted in single chunks stands where a run does not. `free`:
/// the chunks free after the refusal, and `lacks` those they lack
/// ([`VmPool::lacks`]). Any other refusal stands as it is.
fn guest_short(
    err: Error,
    (runs, singles): (Vec<(u32, u32)>, u32),
    free: u32,
    lacks: u32,
) -> Error {
    match err {
        Error::Exhausted {
            resource: "chunks" | "contiguous_chunks",
            ..
        } if singles > 0 || !runs.is_empty() => Error::GuestShort {
            runs,
            singles,
            free,
            lacks,
        },
        err => err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::fire::{FrameId, FrameTicket};

    #[test]
    fn a_machines_own_budget_bounds_the_coordinators() {
        let gib = 1u64 << 30;
        // m64 states 40 GiB; the coordinator's 78 GiB (sized for the 128 GB
        // stage) does not lift it, and a smaller one still binds.
        assert_eq!(
            lesser_budget(Some(78 * gib), Some(40 * gib)),
            Some(40 * gib)
        );
        assert_eq!(
            lesser_budget(Some(30 * gib), Some(40 * gib)),
            Some(30 * gib)
        );
        assert_eq!(lesser_budget(None, Some(40 * gib)), Some(40 * gib));
        assert_eq!(lesser_budget(Some(78 * gib), None), Some(78 * gib));
        assert_eq!(lesser_budget(None, None), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_snapshot_turn_takes_no_second_piece_that_would_outlast_it() {
        let turn = |quickest: &mut Option<std::time::Duration>, slow: bool| {
            let mut pieces = 0;
            let moved = snapshot_turn(quickest, || {
                pieces += 1;
                if slow {
                    std::thread::sleep(SNAPSHOT_TURN * 2);
                }
                Ok(pieces <= 5)
            });
            assert!(moved.unwrap());
            pieces
        };
        let mut quickest = None;
        assert_eq!(turn(&mut quickest, true), 2, "how long one takes is learnt");
        assert_eq!(turn(&mut quickest, true), 1);
        assert!(quickest.is_some_and(|least| least >= SNAPSHOT_TURN));
        assert!(turn(&mut None, false) > 2, "quick ones go on");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_share_s_parts_are_its_units_in_order_across_its_kinds() {
        use engine::wire::PageKind;
        let share = engine::wire::SnapshotSlots {
            job: 7,
            space: "t".into(),
            snapshot: "s".into(),
            shard: 0,
            slots: vec![
                (PageKind::Kv, vec![1, 2, 3]),
                (PageKind::Record, vec![9]),
                (PageKind::RsBuffer, Vec::new()),
                (PageKind::WindowBuffer, vec![4, 5]),
            ],
        };
        let units = |of: &engine::wire::SnapshotSlots| -> Vec<(PageKind, u32)> {
            (of.slots.iter())
                .flat_map(|(kind, lids)| lids.iter().map(move |&lid| (*kind, lid)))
                .collect()
        };
        let whole = units(&share);
        for len in 1..=whole.len() {
            let parts: Vec<_> = (0..whole.len())
                .step_by(len)
                .flat_map(|from| units(&part_of(&share, from, len)))
                .collect();
            assert_eq!(parts, whole, "{len} at a time");
        }
    }

    /// Boot leaves a pooled driver at its first rung, and a fire raises it
    /// only to the rung that holds it: on Metal, serving a 55-token prefill
    /// at the widest rung (4096) instead of 64 changed the logits against
    /// the runtime's own pool, which raises on demand.
    #[test]
    fn boot_leaves_the_first_rung_and_a_fire_raises_only_to_its_rung() {
        use engine::chunk::{
            ChunkFacts, ChunkTable, Growth, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
        };
        struct RungDriver {
            rungs: Vec<(u32, u32)>,
            spans: Vec<u32>,
            table: ChunkTable,
        }
        impl DeviceDriver for RungDriver {
            fn kind(&self) -> &'static str {
                "mock"
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Err(Error::unsupported("mock", "load"))
            }
            fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
                Err(Error::unsupported("mock", "submit"))
            }
            fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
                self.rungs.push((from, to));
                Ok(())
            }
            fn commit_span(&mut self, segments: u32) -> Result<()> {
                self.spans.push(segments);
                Ok(())
            }
            fn evacuate(&mut self, ev: &engine::chunk::Evacuation) -> Result<()> {
                self.table.apply(ev)
            }
        }
        let act = vec![(1, 0), (16, 1), (64, 1), (4096, 2)];
        let facts = ChunkFacts {
            chunk_bytes: 2048,
            total_chunks: 8,
            segment_chunks: 8,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 1024,
                slots_per_chunk: 2,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            }],
            act_chunks: act.clone(),
            ..ChunkFacts::default()
        };
        let mut drv = RungDriver {
            rungs: Vec::new(),
            spans: Vec::new(),
            table: ChunkTable::identity(8),
        };
        let mut pool = crate::vm_pool::VmPool::new();
        pool.set_capabilities(true, false);
        pool.init(
            &facts,
            engine::transfer::MemoryDomain::Device {
                ordinal: 0,
                reach: engine::transfer::DeviceReach::Private,
            },
            Some(drv.table.clone()),
        );
        // What `open` does for a pooled driver.
        commit_boot_activation_span(&mut drv, &act, true, 8, None);
        pool.set_current_rung_idx(0);
        assert_eq!(drv.spans, vec![1], "the span is still backed at boot");
        assert!(
            drv.rungs.is_empty(),
            "boot arms no wider rung: {:?}",
            drv.rungs
        );
        assert_eq!(pool.max_fire_tokens(), 1);
        let mut events = Vec::new();
        assert_eq!(
            pool.ensure_fire_tokens(&mut drv, 55, &mut events).unwrap(),
            64
        );
        assert_eq!(drv.rungs, vec![(1, 64)]);
    }

    #[test]
    fn a_failed_fire_aborts_the_shards_comm_only_in_a_multi_shard_group() {
        struct AbortDriver {
            aborts: Arc<Mutex<Vec<String>>>,
        }
        impl DeviceDriver for AbortDriver {
            fn kind(&self) -> &'static str {
                "metal"
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Err(Error::unsupported("metal", "load"))
            }
            fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
                Err(Error::Invalid("never submitted".into()))
            }
            fn abort_comm(&mut self, reason: &str) {
                self.aborts.lock().unwrap().push(reason.to_string());
            }
        }
        let bad = || FramePacket {
            frame_id: FrameId(7),
            wave_slot: engine::wire::WaveSlot(0),
            steps: Vec::new(), // refused: a step-less packet fails the fire
            barrier: false,
            cleared: engine::fire::TOP_RUNG,
        };
        for multi in [false, true] {
            let aborts = Arc::new(Mutex::new(Vec::new()));
            let mut core = ShardCore::new(AbortDriver {
                aborts: Arc::clone(&aborts),
            });
            core.multi_shard = multi;
            assert!(Backend::fire(&mut core, bad()).is_err());
            let empty = FrameSubmission {
                steps: Vec::new(),
                cleared: engine::fire::TOP_RUNG,
            };
            assert!(Backend::fire_local(&mut core, FrameId(8), &empty, true).is_err());
            let got = aborts.lock().unwrap().clone();
            if multi {
                assert_eq!(got.len(), 2, "both fire paths abort: {got:?}");
                assert!(got.iter().all(|r| r.starts_with("peer shard fire failed")));
            } else {
                assert!(got.is_empty(), "a lone shard has no peers to fail: {got:?}");
            }
        }
    }

    /// A frame that fails, or stops at lanes a step refuses, is answered once
    /// the device is done with what it sent: its caller gives back what that
    /// reads and writes. It is the device that is waited for, not the
    /// landing, which here only this thread tells, once it has the answer.
    /// A frame that fires whole is not waited for.
    #[test]
    fn a_refused_frame_is_answered_once_the_device_is_done_with_it() {
        type Answer = fn(FrameId) -> Result<FrameTicket>;
        /// Sends a step with each submit: its device is done a while after,
        /// and its landing told at the next publish, on the caller's thread.
        struct Sending {
            answer: Answer,
            device: Option<std::thread::JoinHandle<()>>,
            sink: Option<engine::CompletionSink>,
            untold: Vec<StepDone>,
            busy: Arc<AtomicU32>,
        }
        impl DeviceDriver for Sending {
            fn kind(&self) -> &'static str {
                "mock"
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Err(Error::unsupported("mock", "load"))
            }
            fn on_complete(&mut self, sink: engine::CompletionSink) {
                self.sink = Some(sink);
            }
            fn submit(&mut self, id: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
                let busy = Arc::clone(&self.busy);
                busy.store(1, Ordering::Release);
                self.device = Some(std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    busy.store(0, Ordering::Release);
                }));
                self.untold.push(step_of(id, 0));
                (self.answer)(id)
            }
            fn await_device(&mut self) -> Result<()> {
                if let Some(device) = self.device.take() {
                    device.join().expect("the device");
                }
                Ok(())
            }
            fn publish_landed(&mut self) -> Result<()> {
                for at in self.untold.drain(..) {
                    self.sink.as_ref().expect("a sink")(at, StepOutcome::committed());
                }
                Ok(())
            }
        }
        // Whether the device was still at it when the answer came, and the
        // landings told before the answer and after.
        let fires = |answer: Answer| {
            let busy = Arc::new(AtomicU32::new(0));
            let mut core = ShardCore::new(Sending {
                answer,
                device: None,
                sink: None,
                untold: Vec::new(),
                busy: Arc::clone(&busy),
            });
            core.install_sinks();
            // (in flight past its submit, as an engine that tells landings)
            core.asynchronous = true;
            let frame = FrameSubmission {
                steps: vec![engine::Step::default(); 2],
                cleared: engine::fire::TOP_RUNG,
            };
            let _ = Backend::fire_local(&mut core, FrameId(1), &frame, false);
            let still = busy.load(Ordering::Acquire) == 1;
            let before = drained(&core);
            core.driver.publish_landed().expect("told");
            (still, before, drained(&core))
        };
        fn drained<D: DeviceDriver>(core: &ShardCore<D>) -> usize {
            (core.events.lock().unwrap().drain(..))
                .filter(|event| matches!(event, ShardEvent::StepSettled { .. }))
                .count()
        }
        // Its second step failed, the first on the device; its second step's
        // lanes were refused once a piece of it had gone.
        let failed: Answer = |_| Err(Error::Invalid("step 1".into()));
        let refused: Answer = |id| {
            let steps = vec![engine::FireTicket::default()];
            Ok(FrameTicket::of(id, steps, Some(Error::lane(0, "no room"))))
        };
        for answer in [failed, refused] {
            assert_eq!(fires(answer), (false, 0, 1), "answered with it at work");
        }
        let whole: Answer = |id| {
            let steps = vec![engine::FireTicket::default(); 2];
            Ok(FrameTicket::of(id, steps, None))
        };
        assert_eq!(
            fires(whole),
            (true, 0, 1),
            "a frame that fired is not waited for"
        );
    }

    /// A device that lost several rounds of steps is asked whether it stands
    /// before the next fire: one that does serves on, and one that says no,
    /// or nothing, is the shard's fault, told by name. One that cannot be
    /// asked serves on, and requests refused as their own never have it asked.
    #[test]
    fn a_device_that_loses_every_step_is_asked_before_it_is_given_up() {
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum Answer {
            Stands,
            Refuses,
            Silent,
            Unasked,
        }
        struct Losing {
            error: fn() -> Error,
            answer: Answer,
            asked: Arc<AtomicU32>,
            kept: Vec<engine::DeviceAnswer>,
        }
        impl DeviceDriver for Losing {
            fn kind(&self) -> &'static str {
                "mock"
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Err(Error::unsupported("mock", "load"))
            }
            fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
                Err((self.error)())
            }
            fn ask_device(&mut self, told: engine::DeviceAnswer) -> Result<()> {
                self.asked.fetch_add(1, Ordering::AcqRel);
                match self.answer {
                    Answer::Stands => told(None),
                    Answer::Refuses => told(Some("refused too".into())),
                    Answer::Silent => self.kept.push(told),
                    Answer::Unasked => return Err(Error::unsupported("mock", "ask_device")),
                }
                Ok(())
            }
        }
        let fires = |error: fn() -> Error, answer: Answer| {
            let asked = Arc::new(AtomicU32::new(0));
            let mut core = ShardCore::new(Losing {
                error,
                answer,
                asked: Arc::clone(&asked),
                kept: Vec::new(),
            });
            core.silence = std::time::Duration::from_millis(20);
            let frame = FrameSubmission {
                steps: vec![engine::Step::default()],
                cleared: engine::fire::TOP_RUNG,
            };
            let said: Vec<String> = (0..5)
                .map(|id| {
                    let fired = Backend::fire_local(&mut core, FrameId(id), &frame, false);
                    fired.expect_err("lost").to_string()
                })
                .collect();
            let told = (core.drain_events().into_iter())
                .filter(|event| matches!(event, ShardEvent::Fault(_)))
                .count();
            (asked.load(Ordering::Acquire), told, said)
        };
        let lost: fn() -> Error = || Error::Device("out of memory".into());
        for answer in [Answer::Stands, Answer::Unasked] {
            let (asked, told, said) = fires(lost, answer);
            assert_eq!((asked, told), (1, 0), "{answer:?}, it serves on: {said:?}");
            assert!(
                said.iter().all(|why| why.contains("out of memory")),
                "{said:?}"
            );
        }
        for (answer, why) in [
            (Answer::Refuses, "refused too"),
            (Answer::Silent, "nothing within"),
        ] {
            let (asked, told, said) = fires(lost, answer);
            assert_eq!((asked, told), (2, 2), "{answer:?}: each later fire too");
            assert!(!said[2].contains(why) && said[3].contains(why), "{said:?}");
            assert!(said[3].contains("out of memory"), "{said:?}");
        }
        let (asked, told, _) = fires(|| Error::Invalid("too long".into()), Answer::Refuses);
        assert_eq!((asked, told), (0, 0));
    }

    /// An engine's word that its device is beyond help is the shard's fault
    /// at once: from a thread of its own, with no step in flight, none lost
    /// before it and nothing asked of the device.
    #[test]
    fn a_device_said_to_be_beyond_help_is_the_shard_s_fault_at_once() {
        struct Telling(Arc<Mutex<Option<engine::DeviceFaultSink>>>);
        impl DeviceDriver for Telling {
            fn kind(&self) -> &'static str {
                "mock"
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Err(Error::unsupported("mock", "load"))
            }
            fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
                Err(Error::unsupported("mock", "submit"))
            }
            fn on_device_fault(&mut self, sink: engine::DeviceFaultSink) {
                *self.0.lock().unwrap() = Some(sink);
            }
            fn ask_device(&mut self, _: engine::DeviceAnswer) -> Result<()> {
                panic!("nothing is asked")
            }
        }
        let kept = Arc::new(Mutex::new(None));
        let mut core = ShardCore::new(Telling(Arc::clone(&kept)));
        core.install_sinks();
        let sink = kept.lock().unwrap().take().expect("the shard listens");
        let told = std::thread::spawn(move || sink("the pool is not to be had back".to_string()));
        told.join().unwrap();
        let said = std::mem::take(&mut *core.events.lock().unwrap());
        assert!(
            matches!(&said[..], [ShardEvent::Fault(why)] if why == "the pool is not to be had back"),
            "{said:?}"
        );
    }

    /// A batch's guest take refused short of chunks is refused for all the
    /// batch's takes open, in the shape they lay it: the bind waits for
    /// that, not for the part it stopped at. Any other refusal stands.
    #[test]
    fn a_guest_take_short_of_chunks_is_refused_for_the_whole_batch() {
        let short = |resource| Error::Exhausted {
            resource,
            wanted: 1,
            available: 0,
        };
        let need = GuestNeed {
            runs: [(3, 2)].into_iter().collect(),
            singles: 2,
        };
        for resource in ["chunks", "contiguous_chunks"] {
            let Error::GuestShort {
                runs,
                singles,
                free,
                lacks,
            } = super::guest_short(short(resource), need.asked(8), 4, 3)
            else {
                panic!("a guest refusal of {resource}");
            };
            assert_eq!((runs, singles, free, lacks), (vec![(3, 2)], 2, 4, 3));
        }
        assert!(matches!(
            super::guest_short(short("kv_pages"), need.asked(8), 4, 3),
            Error::Exhausted {
                resource: "kv_pages",
                ..
            }
        ));
        assert!(matches!(
            super::guest_short(short("chunks"), GuestNeed::default().asked(8), 4, 3),
            Error::Exhausted { .. }
        ));
        assert!(matches!(
            super::guest_short(Error::Invalid("no".into()), need.asked(8), 4, 3),
            Error::Invalid(_)
        ));
    }
}
