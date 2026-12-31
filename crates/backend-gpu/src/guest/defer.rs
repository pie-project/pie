//! A guest pass recorded behind its step's forward and landed later, as
//! every backend runs one: the cells a channel keeps on the device between
//! fires, the ring cells a pass on the queue owes the host, how a landed
//! pass's cells reach their rings, and a step's passes in one frame with one
//! submit. What is a backend's own (its frame, its berths, how a landed pass
//! is read) it supplies: [`LandedPass`], and the recording each pass makes.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use engine::channel::ChannelId;
use engine::program::{Footprint, InstanceId, ProgramId, RingFacts};
use eta_compiler::codegen::launch::LaunchPackage;
use eta_exec::{ChannelState, ExecPlan, InterpInstance, StepOutcome, Value};
use eta_ir::container::{ChanDType, HostRole};
use eta_ir::registry::{GeometryClass, Port, PortMask};

use crate::backend::{Frame as _, GpuApi};
use crate::error::{Fault, Result};
use crate::guest::held::{self, Held};
use crate::program::{Refusal, numel_of};
use crate::serve::DeviceCell;
use crate::store::Pools;
use crate::store::layout::CHANNEL;

/// Whether a pass of an instance faulted, which poisons it: `Some(why)` where
/// that was the device's failure ([`engine::device_lost`]) and no pass's.
#[derive(Debug, Default)]
pub struct Faulted(OnceLock<Option<String>>);

impl Faulted {
    /// A pass faulted, by the device's failure where `device` says why: the
    /// first stands.
    pub fn set(&self, device: Option<&str>) {
        let _ = self.0.set(device.map(engine::device_lost));
    }

    #[must_use]
    pub fn is_set(&self) -> bool {
        self.0.get().is_some()
    }

    /// What a call on `instance`, which is poisoned, is refused by.
    #[must_use]
    pub fn refused(&self, instance: InstanceId) -> Refusal {
        Refusal::Program(match self.0.get() {
            Some(Some(why)) => format!("instance {instance} is poisoned: {why}"),
            _ => format!("instance {instance} is poisoned"),
        })
    }
}

/// Ring cells passes on the queue have yet to land, of every instance of the
/// engine, each by its ring and its sequence: the ring holds a cell for each
/// from the pass's submit, and its value only once the pass's frame lands.
/// Another instance bound to the channel waits on it as the pass's own does,
/// and as well once that one closed. Each landing wakes whoever waits on one.
#[derive(Debug, Default)]
pub struct Owed {
    cells: Mutex<Vec<OwedCell>>,
    landed: Condvar,
}

/// A ring's cell, by its sequence.
pub type OwedCell = (Arc<ChannelState>, u64);

impl Owed {
    pub fn owe(&self, cells: &[OwedCell]) {
        self.cells
            .lock()
            .expect("landing lock poisoned")
            .extend(cells.iter().cloned());
    }

    fn holds(cells: &[OwedCell], ring: &ChannelState, at: u64) -> bool {
        (cells.iter())
            .any(|(owed, sequence)| *sequence == at && std::ptr::eq(&raw const **owed, ring))
    }

    /// Whether a pass has yet to land `ring`'s oldest cell.
    #[must_use]
    pub fn owes(&self, ring: &ChannelState) -> bool {
        let cells = self.cells.lock().expect("landing lock poisoned");
        Owed::holds(&cells, ring, ring.head())
    }

    /// The pass that owed `cells` landed them (or faulted).
    pub fn land(&self, cells: &[OwedCell]) {
        self.cells
            .lock()
            .expect("landing lock poisoned")
            .retain(|(ring, at)| !Owed::holds(cells, ring, *at));
        self.landed.notify_all();
    }

    /// Waits, woken by each landing, until `ring`'s oldest cell holds its
    /// value, the pass that owes it faulted (it holds none then,
    /// [`held_here`]), or the instance that reads it did.
    pub fn wait(&self, ring: &ChannelState, faulted: &Faulted) {
        let head = ring.head();
        let mut cells = self.cells.lock().expect("landing lock poisoned");
        while Owed::holds(&cells, ring, head) && !faulted.is_set() {
            #[cfg(not(target_arch = "wasm32"))]
            {
                cells = self.landed.wait(cells).expect("landing lock poisoned");
            }
            #[cfg(target_arch = "wasm32")]
            {
                drop(cells);
                crate::yield_turn("a channel cell's landing");
                cells = self.cells.lock().expect("landing lock poisoned");
            }
        }
    }
}

/// The channels `plan`'s program reads before it puts them, by a port or in a
/// stage, whose oldest cell the host holds or is to hold: every one with a
/// cell in its ring the device keeps none of.
pub fn read_here<'a, B: GpuApi>(
    plan: &'a ExecPlan,
    rings: &'a [Arc<ChannelState>],
    cells: &'a Cells<B>,
) -> impl Iterator<Item = (u32, &'a ChannelState)> + 'a {
    (plan.package.channels.iter().zip(rings).zip(0u32..))
        .filter(|((decl, _), _)| decl.readiness == Some(eta_ir::validate::Direction::NeedsFull))
        .filter(|((_, ring), at)| !ring.is_empty() && !cells.keeps(*at))
        .map(|((_, ring), at)| (at, &**ring))
}

/// Waits until each cell `instance`'s next pass and its forward read on the
/// host ([`read_here`]) holds its value, whichever instance's pass puts it.
///
/// # Errors
///
/// The pass that owed one faulted, or `instance` did (`faulted`); or a stage
/// reads a channel's oldest cell of several, and the device kept the newest,
/// which the stage would take in its place.
pub fn landed_here<B: GpuApi>(
    instance: InstanceId,
    plan: &ExecPlan,
    rings: &[Arc<ChannelState>],
    cells: &Cells<B>,
    owed: &Owed,
    faulted: &Faulted,
) -> std::result::Result<(), Refusal> {
    for (channel, ring) in read_here(plan, rings, cells) {
        owed.wait(ring, faulted);
        if faulted.is_set() {
            return Err(faulted.refused(instance));
        }
        held_here(ring, instance, &format!("channel {channel}"))?;
    }
    for stage in &plan.package.stages {
        for &channel in stage.takes.iter().chain(&stage.reads) {
            let held = rings.get(channel as usize).map_or(0, |ring| ring.size());
            if held > 1 && cells.keeps(channel) {
                return Err(Refusal::Program(format!(
                    "instance {instance}: a stage reads the oldest of the {held} cells channel \
                     {channel} holds, and the device keeps the newest alone"
                )));
            }
        }
    }
    Ok(())
}

/// The count `ring`, of `instance`'s `fold` port, holds at the fire. The next
/// fire's count is what this one's pass puts, so a fire staged while that pass
/// is on the queue finds its cell in the ring before the value is: it waits
/// for the landing, which keeps the fold exact at the cost of running such
/// fires one after another. A fire whose count is already in the ring reads it
/// at once.
pub fn fold_count(
    instance: InstanceId,
    ring: &ChannelState,
    owed: &Owed,
    faulted: &Faulted,
) -> std::result::Result<Option<u32>, Refusal> {
    owed.wait(ring, faulted);
    if faulted.is_set() {
        return Err(faulted.refused(instance));
    }
    if ring.is_empty() {
        return Err(Refusal::Program(format!(
            "instance {instance}: the `fold` ring is empty at the fire"
        )));
    }
    held_here(ring, instance, "fold")?;
    let len = match ring.front() {
        Value::U32(cells) => cells.first().copied(),
        Value::I32(cells) => cells.first().map(|&n| n.max(0) as u32),
        other => {
            return Err(Refusal::Program(format!(
                "instance {instance}: `fold` holds {:?}, not a count",
                other.dtype()
            )));
        }
    };
    len.map(Some)
        .ok_or_else(|| Refusal::Program(format!("instance {instance}: `fold` holds an empty cell")))
}

/// The parents `ring`, channel `channel` of `instance`'s `parents` port,
/// holds at the fire: each beam's parent (`crate::beam`). As with
/// [`fold_count`], the next fire's parents are what this one's pass puts, so
/// a fire staged while that pass is on the queue finds its cell in the ring
/// before the value (a placeholder of zeros, which would continue every beam
/// from beam 0): it waits for the landing. A fire whose parents are already
/// in the ring reads them at once.
pub fn parents(
    instance: InstanceId,
    ring: &ChannelState,
    owed: &Owed,
    faulted: &Faulted,
) -> std::result::Result<Vec<u32>, Refusal> {
    owed.wait(ring, faulted);
    if faulted.is_set() {
        return Err(faulted.refused(instance));
    }
    if ring.is_empty() {
        return Err(Refusal::Program(format!(
            "instance {instance}: the `parents` ring is empty at the fire"
        )));
    }
    held_here(ring, instance, "parents")?;
    match ring.front() {
        Value::U32(cells) => Ok(cells),
        Value::I32(cells) => Ok(cells.iter().map(|&p| p as u32).collect()),
        other => Err(Refusal::Program(format!(
            "instance {instance}: `parents` holds {:?}, not beams",
            other.dtype()
        ))),
    }
}

/// The cells of channels the device keeps between fires, by channel: one
/// set for the engine, so a pass reads what another program's pass kept.
/// A channel's cell lies in the `Channel` slots the runtime took for it
/// when it was registered (or its instance bound), whether or not a pass
/// keeps a cell in it now.
pub type Kept<B> = Arc<Mutex<HashMap<ChannelId, Cell<B>>>>;

/// Where a channel keeps a cell on the device.
#[derive(Debug)]
pub struct Cell<B: GpuApi> {
    place: CellPlace<B>,
    bytes: u64,
    /// A pass kept a cell here the host has not superseded.
    live: bool,
    /// Whether the instance whose pass kept it faulted since.
    faulted: Arc<Faulted>,
}

#[derive(Debug)]
enum CellPlace<B: GpuApi> {
    /// In the channel's `Channel` slots (one run where the cell is past a
    /// slot).
    Pooled(Held<B>),
    /// A cell past a chunk, which the contract states no slots for: a
    /// buffer of the engine's own.
    Own(B::Buffer),
}

impl<B: GpuApi> Cell<B> {
    /// A cell of `bytes` for channel `id` in `slots`: a run of `Channel`
    /// slots, or, past a chunk, a buffer of the engine's own on `device`.
    pub fn of(
        pools: &Pools<B>,
        device: &B::Context,
        id: ChannelId,
        bytes: u64,
        slots: &[u32],
    ) -> std::result::Result<Cell<B>, Refusal> {
        let program = Refusal::fault;
        let slot_bytes = pools.slot_bytes(CHANNEL).map_err(program)?;
        let per_chunk = pools.slots_per_chunk(CHANNEL).map_err(program)?;
        match held::item_slots(bytes, slot_bytes, per_chunk) {
            Some((need, _)) if slots.len() == need as usize => {
                Cell::pooled(pools, slots, bytes).map_err(program)
            }
            Some((need, _)) => Err(Refusal::Program(format!(
                "channel {id}'s device cell of {bytes} bytes takes {need} channel slot(s) and \
                 the binding names {slots:?}"
            ))),
            None if slots.is_empty() => Cell::own(device, bytes).map_err(program),
            None => Err(Refusal::Program(format!(
                "channel {id}'s device cell of {bytes} bytes is past a chunk, the engine's to \
                 keep, and the binding names {} channel slot(s) for it",
                slots.len()
            ))),
        }
    }

    /// A cell of `bytes` in `slots` (`Channel` slot refs, one run where
    /// `bytes` is past a slot).
    pub fn pooled(pools: &Pools<B>, slots: &[u32], bytes: u64) -> Result<Cell<B>> {
        let count = u32::try_from(slots.len()).unwrap_or(u32::MAX);
        let first = *slots.first().ok_or_else(|| Fault::Program {
            at: "guest::defer",
            why: "a channel cell placed in no Channel slots".into(),
        })?;
        if !held::consecutive(slots) {
            return Err(Fault::Program {
                at: "guest::defer",
                why: format!("a channel cell of {bytes} bytes in slots {slots:?}, not one run"),
            });
        }
        Ok(Cell {
            place: CellPlace::Pooled(Held::in_run(pools, CHANNEL, first, count, 0, bytes)?),
            bytes,
            live: false,
            faulted: Arc::default(),
        })
    }

    /// A cell past a chunk, in a buffer of its own.
    pub fn own(device: &B::Context, bytes: u64) -> Result<Cell<B>> {
        use crate::backend::Buffer as _;
        Ok(Cell {
            place: CellPlace::Own(B::Buffer::zeroed(
                device,
                bytes,
                crate::books::owners::GUEST_STATE,
            )?),
            bytes,
            live: false,
            faulted: Arc::default(),
        })
    }

    fn span(&self) -> (&B::Buffer, u64) {
        match &self.place {
            CellPlace::Pooled(held) => (held.buffer(), held.offset()),
            CellPlace::Own(buffer) => (buffer, 0),
        }
    }

    /// The cell as the forward reads it.
    #[must_use]
    pub fn device_cell(&self) -> DeviceCell<B> {
        let (buffer, at) = self.span();
        DeviceCell {
            buffer: buffer.clone(),
            at,
            bytes: self.bytes,
        }
    }

    /// Where the cell lies under `pools`' chunk table, an evacuation's not
    /// yet committed; `None` for a cell of its own buffer, which no
    /// evacuation moves. Nothing changed.
    pub fn resolve(&self, pools: &Pools<B>) -> Result<Option<Held<B>>> {
        match &self.place {
            CellPlace::Pooled(held) => {
                let mut held = held.clone();
                held.rebind(pools)?;
                Ok(Some(held))
            }
            CellPlace::Own(_) => Ok(None),
        }
    }

    /// Puts a pooled cell where [`Self::resolve`] resolved it.
    pub fn install(&mut self, held: Held<B>) {
        if let CellPlace::Pooled(place) = &mut self.place {
            *place = held;
        }
    }
}

/// An instance's view of the kept cells: its channels by their program's
/// index, over the engine's one set.
#[derive(Debug)]
pub struct Cells<B: GpuApi> {
    channels: Vec<ChannelId>,
    kept: Kept<B>,
    faulted: Arc<Faulted>,
}

/// Refuses a read on the host of `ring`'s oldest cell, `what` of `instance`,
/// where the cell holds no value: the device kept it, and has kept another of
/// the channel since, or its pass landed none.
///
/// # Errors
///
/// It holds none.
pub fn held_here(
    ring: &ChannelState,
    instance: InstanceId,
    what: &str,
) -> std::result::Result<(), Refusal> {
    if ring.is_empty() || ring.holds(ring.head()) {
        return Ok(());
    }
    Err(Refusal::Program(format!(
        "instance {instance}: the `{what}` cell this fire reads holds no value: the pass that put \
         it faulted, or kept it on the device, where a later one took its place"
    )))
}

/// A value the device alone holds of a channel the host is to read: the pass
/// that put it kept it there, its program binding the channel to no port the
/// host reads, and the ring holds zeros in its place.
#[derive(Debug)]
pub struct Unread<B: GpuApi> {
    id: ChannelId,
    kept: Kept<B>,
    cell: DeviceCell<B>,
    faulted: Arc<Faulted>,
    ring: Arc<ChannelState>,
    dtype: eta_ir::Dtype,
}

impl<B: GpuApi> Unread<B> {
    /// The channel.
    #[must_use]
    pub const fn channel(&self) -> ChannelId {
        self.id
    }

    /// Reads the value into the ring, behind the pass that put it: a pass is
    /// submitted by the step that keeps its cells, and a landing runs on the
    /// device's own thread, in the queue's order, so what this waits for
    /// never waits for the fire in hand. The ring is the channel's one
    /// holder then.
    ///
    /// # Errors
    ///
    /// The pass that put it faulted, or the device refuses the read.
    pub fn land(self, device: &B::Context) -> std::result::Result<(), Refusal> {
        use crate::backend::{Buffer as _, Context as _, Pending as _};
        let read = || -> Result<Vec<u8>> {
            let bytes = self.cell.bytes.next_multiple_of(4);
            let host = B::Buffer::host(device, bytes, crate::books::owners::GUEST)?;
            let mut frame = device.frame()?;
            frame.copy(&self.cell.buffer, self.cell.at, &host, 0, self.cell.bytes)?;
            frame.commit_async(Some(Box::new(|_| {})))?.wait()?;
            let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
            host.read(0, &mut raw)?;
            Ok(raw)
        };
        let began = crate::Instant::now();
        let raw = read().map_err(Refusal::fault)?;
        tracing::debug!(
            channel = self.id.0,
            waited_us = began.elapsed().as_micros() as u64,
            "a kept cell was read back for the host"
        );
        if self.faulted.is_set() {
            return Err(Refusal::Program(format!(
                "channel {}: the pass that put the cell this fire reads faulted",
                self.id
            )));
        }
        let value = crate::guest::run::from_heap(&raw, self.dtype, self.cell.bytes);
        let newest = self.ring.tail().saturating_sub(1);
        self.ring.encode_sequence(newest, &value);
        if let Some(cell) = (self.kept.lock().expect("kept cells lock poisoned")).get_mut(&self.id)
        {
            cell.live = false;
        }
        Ok(())
    }
}

impl<B: GpuApi> Cells<B> {
    #[must_use]
    pub fn new(channels: Vec<ChannelId>, kept: Kept<B>) -> Cells<B> {
        Cells {
            channels,
            kept,
            faulted: Arc::default(),
        }
    }

    /// Set once a pass of the instance faulted, its fire returned.
    #[must_use]
    pub fn faulted(&self) -> Arc<Faulted> {
        Arc::clone(&self.faulted)
    }

    /// The values the device alone holds of the channels `plan` binds to the
    /// ports of `read`, whose `rings` hold zeros in their place.
    #[must_use]
    pub fn unread(
        &self,
        plan: &ExecPlan,
        rings: &[Arc<ChannelState>],
        read: PortMask,
    ) -> Vec<Unread<B>> {
        let kept = self.kept.lock().expect("kept cells lock poisoned");
        let mut found: Vec<Unread<B>> = Vec::new();
        for binding in &plan.package.ports {
            let at = binding.channel as usize;
            let (Some(&id), Some(ring)) = (self.channels.get(at), rings.get(at)) else {
                continue;
            };
            if binding.is_const
                || !read.contains(binding.port)
                || ring.is_empty()
                || ring.holds(ring.tail() - 1)
                || found.iter().any(|held| held.id == id)
            {
                continue;
            }
            if let Some(cell) = kept.get(&id).filter(|cell| cell.live) {
                found.push(Unread {
                    id,
                    kept: Arc::clone(&self.kept),
                    cell: cell.device_cell(),
                    faulted: Arc::clone(&cell.faulted),
                    ring: Arc::clone(ring),
                    dtype: eta_exec::concrete_dtype(plan.package.channels[at].dtype),
                });
            }
        }
        found
    }

    /// The engine's id of the program's `channel`.
    fn channel(&self, channel: u32) -> Result<ChannelId> {
        self.channels
            .get(channel as usize)
            .copied()
            .ok_or_else(|| Fault::Program {
                at: "guest::defer",
                why: format!(
                    "channel {channel} is past the {} this instance binds",
                    self.channels.len()
                ),
            })
    }

    /// Copies `len` bytes at `at` of `heap` into the device's cell for
    /// `channel`, in place of a read back: the next fire's take of the
    /// channel restores it.
    pub fn keep(
        &self,
        frame: &mut B::Frame,
        heap: &B::Buffer,
        at: u64,
        len: u64,
        channel: u32,
    ) -> Result<()> {
        let id = self.channel(channel)?;
        let mut kept = self.kept.lock().expect("kept cells lock poisoned");
        let cell = kept.get_mut(&id).ok_or_else(|| Fault::Program {
            at: "guest::defer",
            why: format!(
                "channel {id} keeps a cell on the device and holds no place for one: its \
                 registration took no Channel slots"
            ),
        })?;
        if cell.bytes < len {
            return Err(Fault::Program {
                at: "guest::defer",
                why: format!(
                    "channel {id} keeps a {len}-byte value in a {}-byte cell",
                    cell.bytes
                ),
            });
        }
        let (into, into_at) = cell.span();
        frame.copy(heap, at, into, into_at, len)?;
        cell.live = true;
        cell.faulted = Arc::clone(&self.faulted);
        Ok(())
    }

    /// The device cell a kept channel holds.
    #[must_use]
    pub fn kept_cell(&self, channel: u32) -> Option<DeviceCell<B>> {
        let id = self.channels.get(channel as usize)?;
        self.kept
            .lock()
            .expect("kept cells lock poisoned")
            .get(id)
            .filter(|cell| cell.live)
            .map(Cell::device_cell)
    }

    #[must_use]
    pub fn keeps(&self, channel: u32) -> bool {
        self.kept_cell(channel).is_some()
    }

    /// Drops the device's cell for `channel`, so the next take reads the
    /// ring, which the host has written.
    pub fn forget(&self, channel: u32) {
        if let Some(id) = self.channels.get(channel as usize)
            && let Some(cell) = self
                .kept
                .lock()
                .expect("kept cells lock poisoned")
                .get_mut(id)
        {
            cell.live = false;
        }
    }

    /// Copies `channel`'s kept cell into `len` bytes at `at` of `heap`;
    /// false when the device keeps no cell for it.
    pub fn restore(
        &self,
        frame: &mut B::Frame,
        heap: &B::Buffer,
        at: u64,
        len: u64,
        channel: u32,
    ) -> Result<bool> {
        let Some(cell) = self.kept_cell(channel) else {
            return Ok(false);
        };
        frame.copy(&cell.buffer, cell.at, heap, at, len.min(cell.bytes))?;
        Ok(true)
    }
}

/// Whether any stage of `plan` puts into `channel`.
#[must_use]
pub fn puts_into(plan: &ExecPlan, channel: u32) -> bool {
    plan.package
        .stages
        .iter()
        .any(|stage| stage.puts.iter().any(|put| put.channel == channel))
}

/// The bytes a channel's cell takes on the device, where a pass may keep one
/// there: a channel the host does not read. A value lies in a guest heap at
/// its dtype's width an element (`eta_exec::element_bytes`, as
/// `ValueDesc::device_bytes` lays it).
#[must_use]
pub fn device_cell_bytes(shape: &[u32], dtype: ChanDType, host_role: HostRole) -> Option<u64> {
    if host_role == HostRole::Reader {
        return None;
    }
    let numel = numel_of(shape) as u64;
    let element = eta_exec::element_bytes(eta_exec::concrete_dtype(dtype));
    Some(numel.saturating_mul(element).max(4))
}

/// A channel's device cell as `Channel` slots: a slot where the cell fits
/// one, else a run of adjacent slots (`Footprint::contiguous`); none where
/// the host reads the channel, or the cell is past a chunk (the engine
/// keeps that one).
pub fn cell_facts<B: GpuApi>(
    channel: u32,
    shape: &[u32],
    dtype: ChanDType,
    capacity: u32,
    host_role: HostRole,
    pools: &Pools<B>,
) -> std::result::Result<Option<RingFacts>, Refusal> {
    let Some(bytes) = device_cell_bytes(shape, dtype, host_role) else {
        return Ok(None);
    };
    let program = Refusal::fault;
    let slot_bytes = pools.slot_bytes(CHANNEL).map_err(program)?;
    let per_chunk = pools.slots_per_chunk(CHANNEL).map_err(program)?;
    Ok(
        held::item_slots(bytes, slot_bytes, per_chunk).map(|(slots, contiguous)| RingFacts {
            channel,
            cell_bytes: eta_exec::wire_cell_bytes(eta_exec::concrete_dtype(dtype), numel_of(shape))
                as u64,
            capacity,
            footprint: Footprint {
                bytes,
                slots,
                contiguous,
            },
        }),
    )
}

/// Cells at least this large stay on the device between fires when only the
/// device reads them: a sampler's token histograms, a vocabulary wide each.
pub const KEEP_BYTES: u64 = 64 << 10;

/// Whether a pass run to completion keeps `channel`'s put of `bytes` on the
/// device: a cell only the device reads, one at a time, large enough that
/// reading it back each fire costs.
#[must_use]
pub fn keeps(package: &LaunchPackage, channel: u32, bytes: u64) -> bool {
    package.channels.get(channel as usize).is_some_and(|decl| {
        decl.capacity == 1 && decl.host_role != HostRole::Reader && bytes >= KEEP_BYTES
    })
}

/// Whether only the device touches `channel`'s cells, of `bytes` each, as
/// `package` declares it: every pass keeps what it puts there ([`keeps`],
/// [`host_reads_not`]), and the host neither writes nor seeds the channel,
/// nor reads it at a fire of this program. A channel's role, seeding,
/// capacity and shape are its own, the same in every program bound to it
/// (`eta_exec::registry`'s `check_slot`). Another program's port or a value
/// it puts from the host's side is not seen here: either leaves no live
/// cell, which a pass finds before it lays its room.
#[must_use]
pub fn device_alone(package: &LaunchPackage, channel: u32, bytes: u64) -> bool {
    keeps(package, channel, bytes)
        && package
            .channels
            .get(channel as usize)
            .is_some_and(|decl| decl.host_role == HostRole::None && !decl.seeded)
        && !package
            .ports
            .iter()
            .any(|binding| binding.channel == channel && !binding.is_const)
}

/// Whether a deferred pass keeps `channel`'s puts on the device: every one
/// the host does not read, at the fire (a port of `reads`: a `fold` count,
/// an `attn_mask`, a device-geometry descriptor) or after.
#[must_use]
pub fn host_reads_not(package: &LaunchPackage, channel: u32, reads: PortMask) -> bool {
    let read_at_fire = package.ports.iter().any(|binding| {
        binding.channel == channel && !binding.is_const && reads.contains(binding.port)
    });
    !read_at_fire
        && package
            .channels
            .get(channel as usize)
            .is_some_and(|decl| decl.host_role != HostRole::Reader)
}

/// The device cell holding lane `lane_at`'s one token, where the device
/// keeps the instance's `embed_tokens` cell: what the next forward copies
/// its token from, queued behind the pass that kept it.
pub fn token_feed<B: GpuApi>(
    plan: &ExecPlan,
    inst: &InterpInstance,
    geometry: GeometryClass,
    cells: &Cells<B>,
    lane_at: usize,
) -> Option<DeviceCell<B>> {
    if !geometry.ports().contains(Port::EmbedTokens) {
        return None;
    }
    let binding = plan
        .package
        .ports
        .iter()
        .find(|binding| binding.port == Port::EmbedTokens && !binding.is_const)?;
    // (the kept cell is the channel's newest, and a fire reads its oldest)
    if inst.channels.get(binding.channel as usize)?.size() > 1 {
        return None;
    }
    let mut cell = cells.kept_cell(binding.channel)?;
    if lane_at > 0 {
        let indptr = crate::program::embed_indptr(plan, inst);
        let start = u64::from(*indptr.get(lane_at)?);
        let end = u64::from(*indptr.get(lane_at + 1)?);
        if end != start + 1 || end * 4 > cell.bytes {
            return None;
        }
        cell.at += start * 4;
        cell.bytes = 4;
    }
    Some(cell)
}

/// A put the host reads, landing in its pass's berth.
#[derive(Clone, Copy, Debug)]
pub struct Landing {
    pub channel: u32,
    /// Its value in the stage.
    pub value: u32,
    pub dtype: eta_ir::Dtype,
    pub held: u64,
}

/// The passes of one frame, landed: `Some(why)` where they cannot be read.
pub type Then<P> = Box<dyn FnOnce(Vec<Recorded<P>>, Option<String>) + Send>;

/// A pass that landed, as its backend reads it.
pub trait LandedPass: Send + Sized + 'static {
    /// The fault code the pass's stage wrote, if any.
    fn status(&self) -> Result<Option<u32>>;

    /// The value the pass read back for `landing`.
    fn value(&self, landing: &Landing) -> Result<Value>;

    /// Makes what a landed frame's `passes` read back readable, then hands
    /// them to `then`: at once where the backend reads its berths in place,
    /// once mapped where it maps them first.
    fn readable(passes: Vec<Recorded<Self>>, then: Then<Self>) {
        then(passes, None);
    }
}

/// One attachment's pass the step's deferred frame carries: its instance,
/// its lanes, and what its fire read out for each of them.
pub struct DeferredPass<S> {
    pub instance: InstanceId,
    pub lanes: std::ops::Range<u32>,
    pub seats: S,
}

/// A pass recorded into the step's deferred frame: its berth, the ring cells
/// it owes the host, and where its instance learns it landed.
pub struct Recorded<P> {
    instance: InstanceId,
    program: ProgramId,
    lanes: std::ops::Range<u32>,
    pass: P,
    fixups: Vec<(Arc<ChannelState>, u64, Landing)>,
    owed: Vec<OwedCell>,
    owing: Arc<Owed>,
    faulted: Arc<Faulted>,
}

impl<P> Recorded<P> {
    /// The backend's pass.
    #[must_use]
    pub fn pass(&self) -> &P {
        &self.pass
    }
}

impl<P: LandedPass> Recorded<P> {
    /// An instance's pass, its cells owed from now until it lands: `rings`
    /// are the instance's channels, `owing` where every instance waits on
    /// landings, `faulted` where this one learns of a fault.
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        instance: InstanceId,
        program: ProgramId,
        lanes: std::ops::Range<u32>,
        pass: P,
        landings: Vec<Landing>,
        rings: &[Arc<ChannelState>],
        owing: &Arc<Owed>,
        faulted: &Arc<Faulted>,
    ) -> Recorded<P> {
        let fixups: Vec<(Arc<ChannelState>, u64, Landing)> = landings
            .into_iter()
            .map(|landing| {
                let ring = Arc::clone(&rings[landing.channel as usize]);
                let sequence = ring.tail().saturating_sub(1);
                (ring, sequence, landing)
            })
            .collect();
        let owed: Vec<OwedCell> = fixups
            .iter()
            .map(|(ring, sequence, _)| (Arc::clone(ring), *sequence))
            .collect();
        owing.owe(&owed);
        Recorded {
            instance,
            program,
            lanes,
            pass,
            fixups,
            owed,
            owing: Arc::clone(owing),
            faulted: Arc::clone(faulted),
        }
    }

    /// The pass never reaches the queue: what waits on its cells finds the
    /// instance poisoned rather than waiting on.
    pub fn never(self) {
        self.faulted.set(None);
        self.owing.land(&self.owed);
    }

    /// The frame landed (or the queue refused it, `refused`): the host's
    /// cells into the rings, the pass's berth given back as it drops, and
    /// why its lanes fault, if they do.
    pub fn land(self, refused: Option<String>) -> Option<String> {
        let Recorded {
            instance,
            program,
            pass,
            fixups,
            owed,
            owing,
            faulted,
            ..
        } = self;
        let lost = refused.clone();
        let mut fault = refused.or_else(|| match pass.status() {
            Ok(None) => None,
            Ok(Some(code)) => Some(format!(
                "instance {instance} (program {program}) faulted on the device with code {code}"
            )),
            Err(why) => Some(why.to_string()),
        });
        if fault.is_none() {
            for (ring, sequence, landing) in &fixups {
                match pass.value(landing) {
                    Ok(value) => ring.encode_sequence(*sequence, &value),
                    Err(why) => {
                        fault = Some(why.to_string());
                        break;
                    }
                }
            }
        }
        if fault.is_some() {
            faulted.set(lost.as_deref());
        }
        owing.land(&owed);
        drop(pass);
        fault
    }
}

/// What recording one pass into the step's frame came to: the frame to hand
/// the next pass (`None` where the pass faulted with it in hand), and the
/// pass recorded, or why it was not. `full`: the pass found no room for its
/// host bytes beside the passes the frame already carries, and recorded
/// nothing; the frame comes back as it was handed.
pub struct Recording<F, P> {
    pub frame: Option<F>,
    pub pass: std::result::Result<Option<Recorded<P>>, String>,
    pub full: bool,
}

/// The lanes a pass's host fault faults, its instance, and why.
type HostFault = (std::ops::Range<u32>, InstanceId, String);

/// A step's report while its frames land: the host faults so far, the
/// queue's refusal of any frame, the frames not yet landed (and one for the
/// recording itself), and where it is told once.
struct Report {
    faults: Vec<HostFault>,
    lost: Option<String>,
    open: usize,
    done: Option<crate::settle::Done>,
}

/// One frame of the step landed, or the recording ended (`faults` its own,
/// `lost` the queue's refusal of it): the last of them tells the step.
fn closed(report: &Mutex<Report>, faults: Vec<HostFault>, lost: Option<String>) {
    let told = {
        let mut report = report.lock().expect("report lock poisoned");
        report.faults.extend(faults);
        if report.lost.is_none() {
            report.lost = lost;
        }
        report.open -= 1;
        (report.open == 0).then(|| {
            (
                report.done.take(),
                std::mem::take(&mut report.faults),
                report.lost.take(),
            )
        })
    };
    if let Some((Some(done), faults, lost)) = told {
        if lost.is_some() {
            done.tell(lost, "guest pass");
        } else {
            tell_settled(done, faults);
        }
    }
}

/// Runs a step's passes behind its forward on the queue and returns before
/// any lands: `record` records each into the frame the passes before it
/// recorded into (or a frame of its own, for the first), and `depart` hands
/// each recorded pass's instance its submission. The passes ride one frame
/// with one submit, but where a pass finds no room for its host bytes
/// beside those the frame already carries, which land only once that frame
/// is submitted, the frame goes to the queue as it stands and the pass is
/// recorded again into a frame of its own: the queue keeps the frames in
/// order behind the forward. Each frame's landing writes its passes' host
/// cells into their rings, and the step is reported to `done` once, by the
/// last, faulting the lanes of each pass that faulted.
///
/// A pass that faults on the host faults its own lanes. Where it faulted
/// with the frame in hand, the frame is lost with it, and so are the passes
/// recorded into it before: their lanes fault, and their instances are
/// poisoned, since what they keep on the device was never written.
pub fn fire_deferred<B, P, S>(
    passes: Vec<DeferredPass<S>>,
    mut record: impl FnMut(&DeferredPass<S>, Option<B::Frame>) -> Recording<B::Frame, P>,
    done: Option<crate::settle::Done>,
    mut depart: impl FnMut(InstanceId, B::Pending),
) -> std::result::Result<(), Refusal>
where
    B: GpuApi,
    B::Pending: Clone,
    P: LandedPass,
{
    let report = Arc::new(Mutex::new(Report {
        faults: Vec::new(),
        lost: None,
        open: 1,
        done,
    }));
    let mut frame: Option<B::Frame> = None;
    let mut recorded: Vec<Recorded<P>> = Vec::new();
    let mut faults: Vec<HostFault> = Vec::new();
    let mut sent = false;
    for pass in passes {
        loop {
            let carried = frame.is_some();
            let Recording {
                frame: left,
                pass: outcome,
                full,
            } = record(&pass, frame.take());
            frame = left;
            if full && carried {
                // The frame's own passes hold the room: it goes as it
                // stands, and the pass again into a frame of its own.
                let went = frame.take().map_or(Ok(()), |held| {
                    send::<B, P>(held, std::mem::take(&mut recorded), &report, &mut depart)
                });
                match went {
                    Ok(()) => sent = true,
                    Err((why, lanes)) if sent => faults.extend(
                        lanes
                            .into_iter()
                            .map(|(lanes, instance)| (lanes, instance, why.clone())),
                    ),
                    Err((why, _)) => return Err(Refusal::Program(why)),
                }
                continue;
            }
            let (instance, lanes) = (pass.instance, pass.lanes.clone());
            let lost = carried && frame.is_none();
            match outcome {
                Ok(Some(pass)) => recorded.push(pass),
                Ok(None) if full => {
                    let why = format!(
                        "instance {instance}: its pass's host bytes find no room in the guest \
                         ring, every pass ahead of it landed"
                    );
                    tracing::warn!(instance = instance.0, %why, "a deferred guest epilogue faulted its lanes");
                    faults.push((lanes, instance, why));
                }
                Ok(None) => {}
                Err(why) => {
                    tracing::warn!(instance = instance.0, %why, "a deferred guest epilogue faulted its lanes");
                    faults.push((lanes, instance, why));
                    if lost {
                        for pass in recorded.drain(..) {
                            let why = format!(
                                "instance {} (program {}): the frame its pass was recorded into \
                                 was lost when a later pass of the step faulted",
                                pass.instance, pass.program
                            );
                            faults.push((pass.lanes.clone(), pass.instance, why));
                            pass.never();
                        }
                    }
                }
            }
            break;
        }
    }
    if let Some(held) = frame {
        match send::<B, P>(held, recorded, &report, &mut depart) {
            Ok(()) => {}
            Err((why, lanes)) if sent => faults.extend(
                lanes
                    .into_iter()
                    .map(|(lanes, instance)| (lanes, instance, why.clone())),
            ),
            Err((why, _)) => return Err(Refusal::Program(why)),
        }
    }
    closed(&report, faults, None);
    Ok(())
}

/// Submits `frame` with the step's passes `recorded` into it, its landing
/// closing one frame of `report`; `depart` hands each pass's instance the
/// submission. A frame the queue never took lands nothing: its passes never
/// land (what waits on their cells finds the instances poisoned), and why,
/// with their lanes, comes back.
#[allow(clippy::type_complexity)]
fn send<B, P>(
    frame: B::Frame,
    recorded: Vec<Recorded<P>>,
    report: &Arc<Mutex<Report>>,
    depart: &mut impl FnMut(InstanceId, B::Pending),
) -> std::result::Result<(), (String, Vec<(std::ops::Range<u32>, InstanceId)>)>
where
    B: GpuApi,
    B::Pending: Clone,
    P: LandedPass,
{
    let instances: Vec<InstanceId> = recorded.iter().map(|pass| pass.instance).collect();
    let held = Arc::new(Mutex::new(recorded));
    let landing = Arc::clone(&held);
    report.lock().expect("report lock poisoned").open += 1;
    let closing = Arc::clone(report);
    let on_done = move |refused: Option<String>| {
        let passes: Vec<Recorded<P>> = landing
            .lock()
            .expect("passes lock poisoned")
            .drain(..)
            .collect();
        // The queue refusing the buffer the passes rode is the step lost
        // whole; what each pass's own status and landing say is its lanes'.
        let lost = refused.clone();
        let refused_now = refused.is_some();
        let report = move |passes: Vec<Recorded<P>>, unread: Option<String>| {
            // (what a landed frame wrote and the host could not read is the
            // device's failure, not a pass's)
            let why = refused.or(unread.map(|why| engine::device_lost(&why)));
            let mut faults = Vec::new();
            for pass in passes {
                let (lanes, instance) = (pass.lanes.clone(), pass.instance);
                if let Some(why) = pass.land(why.clone()) {
                    faults.push((lanes, instance, why));
                }
            }
            // This runs where the frame's readback landed (the thread that
            // polls the device): the forward's fed ids, read by its own
            // landing on that thread, are joined, never waited on.
            closed(&closing, faults, lost);
        };
        if refused_now {
            report(passes, None);
        } else {
            P::readable(passes, Box::new(report));
        }
    };
    let pending = match frame.commit_async(Some(Box::new(on_done))) {
        Ok(pending) => pending,
        Err(fault) => {
            report.lock().expect("report lock poisoned").open -= 1;
            let mut lanes = Vec::new();
            for pass in held.lock().expect("passes lock poisoned").drain(..) {
                lanes.push((pass.lanes.clone(), pass.instance));
                pass.never();
            }
            return Err((
                format!(
                    "a deferred guest frame of {} pass(es): {fault}",
                    instances.len()
                ),
                lanes,
            ));
        }
    };
    for instance in instances {
        depart(instance, pending.clone());
    }
    Ok(())
}

/// Tells `done`'s sink the step once its forward's fed ids are checked, the
/// lanes `faults` names faulted beside what the forward says.
fn tell_settled(done: crate::settle::Done, faults: Vec<HostFault>) {
    done.when_settled(move |done, mut outcome| {
        for (lanes, instance, why) in &faults {
            outcome.fault_lanes(lanes.clone(), Some(*instance), why);
        }
        (done.sink)(done.at, outcome);
    });
}

/// What a deferred step's outcome says of one pass's run on the host: the
/// pass recorded, or why its lanes fault.
pub fn outcome_of<P>(
    outcome: StepOutcome,
    instance: InstanceId,
    program: ProgramId,
    recorded: impl FnOnce() -> Option<Recorded<P>>,
) -> std::result::Result<Option<Recorded<P>>, String> {
    match outcome {
        StepOutcome::Committed => Ok(recorded()),
        StepOutcome::Blocked(channel) => Err(format!(
            "instance {instance} (program {program}) blocked on channel {channel}"
        )),
        StepOutcome::Faulted(why) => Err(format!(
            "instance {instance} (program {program}) faulted: {why}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{ChannelState, Faulted, InstanceId, Owed, Value, fold_count};
    use std::sync::Arc;

    /// Two fires in flight, each folding by the count the pass before it
    /// puts: the pass's cell is in the `fold` ring from its submit, its
    /// value only once its frame lands. A fire staged behind a pass on the
    /// queue reads the count that pass lands, not the cell's placeholder,
    /// and a fire whose count is in the ring reads it at once.
    #[test]
    fn a_fire_staged_behind_a_pass_in_flight_reads_the_count_it_lands() {
        let instance = InstanceId(1);
        let ring = Arc::new(ChannelState::host(eta_ir::Dtype::U32, 1, 4));
        let owed = Arc::new(Owed::default());
        let faulted = Arc::new(Faulted::default());

        // The seeded count: the first fire reads it at once.
        assert!(ring.push(&Value::U32(vec![4])));
        assert_eq!(
            fold_count(instance, &ring, &owed, &faulted).unwrap(),
            Some(4)
        );
        assert!(ring.pop().is_some());
        // Its pass and the next fire's go to the queue: each puts a cell
        // whose value lands later.
        for _ in 0..2 {
            let sequence = ring.tail();
            assert!(ring.push(&Value::U32(vec![0])));
            owed.owe(&[(Arc::clone(&ring), sequence)]);
        }
        let lands = {
            let (ring, owed) = (Arc::clone(&ring), Arc::clone(&owed));
            std::thread::spawn(move || {
                for (sequence, count) in [(1, 4), (2, 4)] {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    ring.encode_sequence(sequence, &Value::U32(vec![count]));
                    owed.land(&[(Arc::clone(&ring), sequence)]);
                }
            })
        };
        // The second fire, staged while the first's pass is on the queue.
        assert_eq!(
            fold_count(instance, &ring, &owed, &faulted).unwrap(),
            Some(4)
        );
        assert!(ring.pop().is_some());
        // The third, staged while the second's is.
        assert_eq!(
            fold_count(instance, &ring, &owed, &faulted).unwrap(),
            Some(4)
        );
        lands.join().unwrap();
    }

    /// A call on an instance poisoned by the device's failure is told that,
    /// and one poisoned by its own pass is not.
    #[test]
    fn a_poisoned_instance_says_whose_failure_it_was() {
        let told = |by: Option<&str>| {
            let faulted = Faulted::default();
            faulted.set(by);
            let refused = faulted.refused(InstanceId(1)).to_string();
            refused.contains(&format!("[{}] ", engine::DEVICE_LOST))
        };
        assert!(told(Some("a read refused")));
        assert!(!told(None));
    }

    /// A pass that faults lands nothing; the fire waiting on its cell is
    /// refused, not left waiting.
    #[test]
    fn a_fire_behind_a_pass_that_faulted_is_refused() {
        let ring = Arc::new(ChannelState::host(eta_ir::Dtype::U32, 1, 4));
        let owed = Arc::new(Owed::default());
        let faulted = Arc::new(Faulted::default());
        assert!(ring.push(&Value::U32(vec![0])));
        owed.owe(&[(Arc::clone(&ring), 0)]);
        let faults = {
            let (ring, owed) = (Arc::clone(&ring), Arc::clone(&owed));
            let faulted = Arc::clone(&faulted);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                faulted.set(None);
                owed.land(&[(Arc::clone(&ring), 0)]);
            })
        };
        let refused = fold_count(InstanceId(1), &ring, &owed, &faulted);
        assert!(
            matches!(refused, Err(ref why) if why.to_string().contains("poisoned")),
            "{refused:?}"
        );
        faults.join().unwrap();
    }

    /// A pass of one instance owes a cell another instance's fire reads: the
    /// fire waits for it by its ring, and where the pass faults, the fire is
    /// refused though its own instance didn't. Another ring's debt holds it
    /// up for nothing.
    #[test]
    fn a_fire_waits_for_the_cell_another_instance_s_pass_owes() {
        let mine = Arc::new(Faulted::default());
        for lands in [true, false] {
            let ring = Arc::new(ChannelState::host(eta_ir::Dtype::U32, 1, 4));
            let other = Arc::new(ChannelState::host(eta_ir::Dtype::U32, 1, 4));
            let owed = Arc::new(Owed::default());
            for ring in [&ring, &other] {
                // (a pass puts a cell with no value, and lands it later)
                ring.encode_sequence(0, &Value::U32(Vec::new()));
                ring.store_tail(1);
                owed.owe(&[(Arc::clone(ring), 0)]);
            }
            let writer = {
                let (ring, owed) = (Arc::clone(&ring), Arc::clone(&owed));
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    if lands {
                        ring.encode_sequence(0, &Value::U32(vec![7]));
                    }
                    owed.land(&[(ring, 0)]);
                })
            };
            let read = fold_count(InstanceId(2), &ring, &owed, &mine);
            if lands {
                assert_eq!(read.unwrap(), Some(7));
            } else {
                assert!(
                    matches!(read, Err(ref why) if why.to_string().contains("holds no value")),
                    "{read:?}"
                );
            }
            assert!(owed.owes(&other));
            writer.join().unwrap();
        }
    }
}
