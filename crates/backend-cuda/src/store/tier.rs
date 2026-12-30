//! The host and disk tiers beside the device pool: their slots, the copies
//! between them and the device, and the kv pages read and written as bytes
//! or exported.

#[allow(clippy::wildcard_imports)]
use super::*;

/// A slot-file write failing for want of room on its file system is the
/// tier below full ([`Fault::TierFull`]): nothing on the device changed.
pub(super) fn slot_file(error: std::io::Error) -> Fault {
    if error.kind() == std::io::ErrorKind::StorageFull {
        return Fault::TierFull(error.to_string());
    }
    Fault::Integrity {
        at: "the disk tier's slot file",
        why: error.to_string(),
    }
}

/// A tier a slot copy reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Device,
    Host,
    Disk,
}

/// A move of kv pages between the device and their host slots, on the
/// swap stream: its device pages and the event it lands at.
#[derive(Debug)]
pub(super) struct Swap {
    pub(super) landed: crate::device::graph::Event,
    pub(super) paged: Vec<u32>,
    /// It holds slots a fire names by no kv run (a window list's, a
    /// record's, the rs list's): every fire waits for it.
    pub(super) wide: bool,
}

/// The disk tier below host memory: a slot file of disk
/// chunks, each a pool chunk on the direct I/O boundary
/// ([`Pools::disk_chunk_bytes`]) laid out as the device's, any state
/// shape's slots in any chunk; and the pinned stage a slot's cover (the
/// aligned blocks it lies in) moves through.
#[derive(Debug)]
pub(super) struct DiskTier {
    pub(super) file: std::sync::Arc<engine::disk::SlotFile>,
    /// Held across a slot cover's read-modify-write, here and on the host
    /// tier's landing thread ([`host::DiskMove`]).
    pub(super) io: std::sync::Arc<std::sync::Mutex<()>>,
    pub(super) stage: DiskStage,
}

/// A tell handed to the next host<->disk move ([`Pools::defer_disk_tell`]).
#[derive(Default)]
pub(super) struct DiskTell(pub(super) Option<crate::serve::landing::Told>);

impl std::fmt::Debug for DiskTell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "DiskTell(pending)"
        } else {
            "DiskTell(none)"
        })
    }
}

/// The pinned stage of the disk tier.
#[derive(Debug)]
pub(super) struct DiskStage {
    pub(super) pinned: crate::device::Pinned,
    /// The bytes it holds: the widest slot's cover.
    pub(super) room: usize,
    /// An h2d out of it may still be in flight on the stream.
    pub(super) landing: bool,
}

impl DiskStage {
    /// The stage's first `span` bytes, a slot's cover, for the host to
    /// read or write. The caller has waited out every copy on a stream
    /// that touches the stage (`landing`).
    fn staged(&mut self, span: usize) -> Result<&mut [u8]> {
        if span > self.room {
            return Err(Fault::Ceiling {
                what: "bytes of the disk tier's stage",
                need: span as u64,
                have: self.room as u64,
            });
        }
        // SAFETY: the stage is this load's pinned allocation of `room`
        // bytes, page aligned; no copy on a stream reads or writes it while
        // the host does (the caller waits out `landing` first).
        Ok(unsafe { std::slice::from_raw_parts_mut(self.pinned.host(), span) })
    }
}

/// Rank `rank`'s slot file of the disk tier.
#[must_use]
pub fn disk_file(rank: u32) -> String {
    format!("r{rank}.state")
}

/// The aligned span of the slot file the bytes `[at, at + len)` lie in:
/// its first byte, its length, and the byte `at` falls on within it.
pub(super) fn cover(at: u64, len: u64) -> (u64, usize, usize) {
    let align = engine::disk::ALIGN as u64;
    let start = at / align * align;
    let end = (at + len).next_multiple_of(align);
    (
        start,
        usize::try_from(end - start).unwrap_or(usize::MAX),
        usize::try_from(at - start).unwrap_or(usize::MAX),
    )
}

/// The bytes a cover of a slot of `slot_bytes` takes at most.
pub(super) fn cover_room(slot_bytes: u64) -> usize {
    let align = engine::disk::ALIGN as u64;
    usize::try_from(slot_bytes.next_multiple_of(align) + align).unwrap_or(usize::MAX)
}

/// Fills `span` (the cover from `start`) outside the slot's `[lead, lead +
/// len)` from the file, so writing the whole span leaves the slots beside
/// it as they are; `edge` is one aligned block of scratch. Run right before
/// the write, after any earlier write of the same blocks.
pub(super) fn keep_edges(
    file: &engine::disk::SlotFile,
    start: u64,
    span: &mut [u8],
    lead: usize,
    len: usize,
    edge: &mut engine::disk::Aligned,
) -> Result<()> {
    let align = engine::disk::ALIGN;
    let block = edge.as_mut_slice();
    if lead > 0 {
        file.read_span(start, block).map_err(slot_file)?;
        span[..lead].copy_from_slice(&block[..lead]);
    }
    let end = lead + len;
    if end < span.len() {
        let last = span.len() - align;
        file.read_span(start + last as u64, block)
            .map_err(slot_file)?;
        span[end..].copy_from_slice(&block[end - last..]);
    }
    Ok(())
}
/// What [`Pools::export_kv`] hands out: the planes' regions and the shape
/// their pages have.
#[derive(Debug, Clone)]
pub struct ExportedKv {
    pub regions: Vec<engine::KvRegion>,
    pub layers: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub dtype: Dtype,
    pub page_size: u32,
}

impl Pools {
    /// Seats the host tier of `budget` bytes: as many whole chunks of the
    /// state pool's size, in pageable memory the tier commits as moves
    /// first write it, behind the staging `ring` the load pinned before it
    /// measured the device ([`staging_ring_for`]); a tier of no chunks lets
    /// it go.
    pub fn seat_tier(&mut self, budget: u64, ring: Option<Ring>) -> Result<()> {
        // No more than the machine has free, known now: a tier stated larger
        // would fail mid-serve, at the first move past what the host holds.
        let free = crate::weights::available_memory();
        let budget = if budget > free {
            tracing::warn!(
                "the host tier's budget of {} MiB is more than this \
                 machine has free ({} MiB); the tier is seated with {} MiB",
                budget >> 20,
                free >> 20,
                free >> 20
            );
            free
        } else {
            budget
        };
        let chunk = self.chunks.layout().chunk_bytes;
        let chunks = u32::try_from(budget.checked_div(chunk).unwrap_or(0)).unwrap_or(u32::MAX);
        self.tier = match (chunks, ring) {
            (0, _) | (_, None) => None,
            (chunks, Some(ring)) => Some(host::HostTier::new(chunk, chunks, ring)?),
        };
        Ok(())
    }

    /// The host tier's chunks.
    #[must_use]
    pub fn tier_chunks(&self) -> u32 {
        self.tier.as_ref().map_or(0, host::HostTier::chunks)
    }

    /// The disk tier's chunks.
    #[must_use]
    pub fn disk_chunks(&self) -> u32 {
        self.disk.as_ref().map_or(0, |disk| disk.file.slots())
    }

    /// The pool's chunk layout: its chunk bytes and shapes.
    #[must_use]
    pub fn chunk_layout(&self) -> &crate::store::layout::Layout {
        self.chunks.layout()
    }

    /// The bytes one disk chunk takes: a pool chunk, on the slot file's
    /// direct I/O boundary, laid out as the device's.
    #[must_use]
    pub fn disk_chunk_bytes(&self) -> u64 {
        self.chunks
            .layout()
            .chunk_bytes
            .next_multiple_of(engine::disk::ALIGN as u64)
    }

    /// How the disk tier divides a disk chunk: each state shape's id, its
    /// slots a chunk and the bytes of each, packed as on the device.
    #[must_use]
    pub fn disk_division(&self) -> Vec<(engine::chunk::ShapeId, u32, u64)> {
        self.chunks
            .layout()
            .state_shapes()
            .map(|shape| (shape.id, shape.per_chunk, shape.slot_bytes))
            .collect()
    }

    /// The byte of the slot file disk ref `slot` of `kind` starts at: its
    /// place in its disk chunk, as on the device.
    pub(super) fn disk_place(&self, kind: Kind, slot: u32) -> Result<u64> {
        let shape = self.chunks.layout().shape(kind).ok_or_else(|| {
            Fault::program(
                "store::chunks",
                format!("a disk slot of a {} in a load that lays none", kind.name()),
            )
        })?;
        let (chunk, offset) = shape.tier_place(slot);
        let have = self.disk_chunks();
        if chunk >= have {
            return Err(Fault::Ceiling {
                what: "chunks of the disk tier",
                need: u64::from(chunk) + 1,
                have: u64::from(have),
            });
        }
        Ok(u64::from(chunk) * self.disk_chunk_bytes() + offset)
    }

    /// The load's shape `shape` names.
    pub(super) fn kind_of(shape: engine::chunk::ShapeId) -> Result<Kind> {
        Ok(match shape {
            layout::LIST => Kind::List,
            window if layout::window_of(window).is_some() => {
                Kind::Window(layout::window_of(window).unwrap_or(0) as u8)
            }
            layout::FIXED => Kind::Fixed,
            layout::RING => Kind::Ring,
            layout::RS => Kind::Rs,
            layout::INSTANCE => Kind::Instance,
            layout::CHANNEL => Kind::Channel,
            layout::ADAPTER => Kind::Adapter,
            other => {
                return Err(Fault::program(
                    "store::chunks",
                    format!("a slot copy names shape {other}, which this load does not state"),
                ));
            }
        })
    }

    /// Where host ref `slot` of `kind` lies in the host tier, from its
    /// start: its chunk, and its place among the chunk's slots.
    pub(super) fn tier_offset(&self, kind: Kind, slot: u32) -> Result<u64> {
        let shape = self.chunks.layout().shape(kind).ok_or_else(|| {
            Fault::program(
                "store::chunks",
                format!("a host slot of a {} in a load that lays none", kind.name()),
            )
        })?;
        let (chunk, offset) = shape.tier_place(slot);
        let have = self.tier_chunks();
        if chunk >= have {
            return Err(Fault::Ceiling {
                what: "chunks of the host tier",
                need: u64::from(chunk) + 1,
                have: u64::from(have),
            });
        }
        Ok(u64::from(chunk) * self.chunks.layout().chunk_bytes + offset)
    }

    /// The device address of slot ref `slot` of `shape`, its chunk seated
    /// for the shape: where a copy to or from a tier reads or writes it.
    pub fn slot_span(&mut self, shape: engine::chunk::ShapeId, slot: u32) -> Result<u64> {
        let kind = Self::kind_of(shape)?;
        let bytes = self
            .chunks
            .layout()
            .shape(kind)
            .map_or(0, |shape| shape.slot_bytes);
        self.seat_pages(kind, [u64::from(slot)])?;
        self.chunks.span(kind, slot, 0, bytes)
    }

    /// Copies whole slots of `shape`, `(src, dst)`, from tier `from` to tier
    /// `to`, on `stream` behind every fire enqueued on it
    /// and ahead of every one after: a device ref is the runtime's (through
    /// the chunk table), a host ref a place in the host tier, a disk ref a
    /// place in the disk tier, of any state shape. A slot is laid the same
    /// on every tier, so each moves as one span. What goes to disk is
    /// written once the stream has it; what comes from disk is read first.
    ///
    /// Between the device and the host tier the copy rides `swap` where one
    /// is given: behind what `stream` has enqueued (the fires that wrote
    /// the slots), beside the fires after, of which one that names a slot it
    /// holds waits for it ([`Pools::fence_swaps`]).
    pub fn copy_tier_slots(
        &mut self,
        stream: *mut core::ffi::c_void,
        swap: Option<*mut core::ffi::c_void>,
        shape: engine::chunk::ShapeId,
        from: Tier,
        to: Tier,
        pairs: &[(u32, u32)],
    ) -> Result<()> {
        if pairs.is_empty() || from == to {
            return Ok(());
        }
        let kind = Self::kind_of(shape)?;
        let bytes = self
            .chunks
            .layout()
            .shape(kind)
            .map(|shape| shape.slot_bytes)
            .ok_or_else(|| {
                Fault::program(
                    "store::chunks",
                    format!("a slot copy of a {} in a load that lays none", kind.name()),
                )
            })?;
        // A slot of no bytes (a kv list beside the rings) moves nothing.
        if bytes == 0 {
            return Ok(());
        }
        let len = usize::try_from(bytes).unwrap_or(usize::MAX);
        let device: Vec<u64> = pairs
            .iter()
            .filter_map(|&(src, dst)| match (from, to) {
                (Tier::Device, _) => Some(u64::from(src)),
                (_, Tier::Device) => Some(u64::from(dst)),
                _ => None,
            })
            .collect();
        self.seat_pages(kind, device.iter().copied())?;
        match (from, to) {
            (Tier::Device, Tier::Host) | (Tier::Host, Tier::Device) => {
                let to_host = to == Tier::Host;
                let mut slots = Vec::with_capacity(pairs.len());
                for &(src, dst) in pairs {
                    let (on_device, on_host) = if to_host { (src, dst) } else { (dst, src) };
                    let on_host = self.tier_offset(kind, on_host)?;
                    let on_device = self.chunks.span(kind, on_device, 0, bytes)?;
                    slots.push(if to_host {
                        (on_device, on_host, len)
                    } else {
                        (on_host, on_device, len)
                    });
                }
                // Behind the fires that wrote the slots, and behind every
                // move before it (the swap stream's own order); without a
                // swap stream, on `stream` behind every move still landing.
                let lane = match swap {
                    Some(swap) => {
                        let written = crate::device::graph::Event::new()?;
                        written.record(stream)?;
                        written.wait(swap)?;
                        swap
                    }
                    None => {
                        self.fence_all_swaps(stream)?;
                        stream
                    }
                };
                let tier = self.tier.as_mut().ok_or(Fault::Ceiling {
                    what: "chunks of the host tier",
                    need: 1,
                    have: 0,
                })?;
                let landed = if to_host {
                    tier.to_host(lane, &slots)?
                } else {
                    tier.to_device(lane, &slots)?
                };
                if let (Some(landed), Some(_)) = (landed, swap) {
                    self.swaps.push(Swap {
                        landed,
                        paged: if kind == Kind::List {
                            device.iter().map(|&slot| slot as u32).collect()
                        } else {
                            Vec::new()
                        },
                        wide: kind != Kind::List,
                    });
                }
                Ok(())
            }
            (Tier::Device, Tier::Disk) | (Tier::Disk, Tier::Device) => {
                self.fence_all_swaps(stream)?;
                let to_disk = to == Tier::Disk;
                let mut slots = Vec::with_capacity(pairs.len());
                for &(src, dst) in pairs {
                    let (on_device, on_disk) = if to_disk { (src, dst) } else { (dst, src) };
                    slots.push((
                        self.chunks.span(kind, on_device, 0, bytes)?,
                        self.disk_place(kind, on_disk)?,
                    ));
                }
                self.through_disk(stream, to_disk, &slots, bytes)
            }
            (Tier::Host, Tier::Disk) | (Tier::Disk, Tier::Host) => {
                // On the host tier's landing thread, behind every move it
                // holds (a move into or out of these host slots lands before
                // it): the engine thread only enqueues. Told later where a
                // tell was handed in ([`Pools::defer_disk_tell`]); waited out
                // here otherwise, as a copy that answers its sources read.
                let to_disk = to == Tier::Disk;
                let len = usize::try_from(bytes).unwrap_or(usize::MAX);
                let mut slots = Vec::with_capacity(pairs.len());
                for &(src, dst) in pairs {
                    let (on_host, on_disk) = if to_disk { (src, dst) } else { (dst, src) };
                    slots.push((
                        self.tier_offset(kind, on_host)?,
                        self.disk_place(kind, on_disk)?,
                        len,
                    ));
                }
                let told = self.disk_told.0.take();
                let (Some(spill), Some(tier)) = (self.disk.as_ref(), self.tier.as_mut()) else {
                    if let Some(told) = told {
                        told(engine::Landing::Landed);
                    }
                    return Ok(());
                };
                let waited = told.is_none();
                let id = tier.disk(host::DiskMove {
                    to_disk,
                    file: std::sync::Arc::clone(&spill.file),
                    io: std::sync::Arc::clone(&spill.io),
                    slots,
                    told,
                })?;
                if waited {
                    tier.wait_job(id)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Moves whole slots of `bytes` between the device and the disk tier,
    /// `(device address, disk place)` each, through the stage one slot at a
    /// time: a slot's cover read whole, and written keeping its neighbours'
    /// bytes.
    pub(super) fn through_disk(
        &mut self,
        stream: *mut core::ffi::c_void,
        to_disk: bool,
        slots: &[(u64, u64)],
        bytes: u64,
    ) -> Result<()> {
        // Behind every move between the host tier and these bytes of the
        // file, done on the tier's landing thread.
        if let Some(tier) = self.tier.as_ref() {
            tier.wait_disk(slots.iter().map(|&(_, disk)| (disk, bytes)))?;
        }
        let Some(spill) = self.disk.as_mut() else {
            return Ok(());
        };
        let len = usize::try_from(bytes).unwrap_or(usize::MAX);
        let mut edge = engine::disk::Aligned::zeroed(engine::disk::ALIGN);
        let io = std::sync::Arc::clone(&spill.io);
        // The file's lock is held for its I/O alone, never while the stream is
        // waited on: the stream may stand behind a move to the device whose
        // bytes the tier's landing thread brings only after a move into this
        // file, which takes the lock.
        for &(device, disk) in slots {
            if spill.stage.landing {
                crate::device::ctx::sync(stream)?;
                spill.stage.landing = false;
            }
            let (start, span, lead) = cover(disk, bytes);
            let at = spill.stage.pinned.host() as u64 + lead as u64;
            let staged = spill.stage.staged(span)?;
            if to_disk {
                crate::device::copy_any(stream, at, device, len)?;
                crate::device::ctx::sync(stream)?;
                let _io = io.lock().expect("the slot file's I/O");
                keep_edges(&spill.file, start, staged, lead, len, &mut edge)?;
                spill.file.write_span(start, staged).map_err(slot_file)?;
            } else {
                {
                    let _io = io.lock().expect("the slot file's I/O");
                    spill.file.read_span(start, staged).map_err(slot_file)?;
                }
                crate::device::copy_any(stream, device, at, len)?;
                spill.stage.landing = true;
            }
        }
        Ok(())
    }

    /// Opens `dir`'s slot file for this rank with `budget` bytes of disk
    /// chunks ([`Self::disk_chunk_bytes`]), any state shape's slots in any
    /// chunk, laid out as on the device; a budget short of one chunk seats
    /// none.
    pub fn seat_disk(&mut self, dir: &std::path::Path, rank: u32, budget: u64) -> Result<()> {
        let chunk = self.disk_chunk_bytes();
        let widest = self
            .chunks
            .layout()
            .state_shapes()
            .map(|shape| shape.slot_bytes)
            .max()
            .unwrap_or(0);
        let file = engine::disk::SlotFile::open(dir, &disk_file(rank), chunk, budget)
            .map_err(slot_file)?;
        let room = cover_room(widest);
        self.disk = file
            .map(|file| {
                crate::device::Pinned::mapped_uninit(room).map(|pinned| DiskTier {
                    file: std::sync::Arc::new(file),
                    io: std::sync::Arc::default(),
                    stage: DiskStage {
                        pinned,
                        room,
                        landing: false,
                    },
                })
            })
            .transpose()?;
        Ok(())
    }

    /// What `stream` has enqueued is a move still landing until it has run it.
    pub fn hold_until(&mut self, stream: *mut core::ffi::c_void) -> Result<()> {
        let landed = crate::device::graph::Event::new()?;
        landed.record(stream)?;
        self.swaps.push(Swap {
            landed,
            paged: Vec::new(),
            wide: false,
        });
        Ok(())
    }

    /// Orders `stream` behind the moves still landing that hold any of the
    /// device pages a fire names: its paged runs `(first, count)`.
    pub fn fence_swaps(
        &mut self,
        stream: *mut core::ffi::c_void,
        paged: &[(u64, u64)],
    ) -> Result<()> {
        self.prune_swaps()?;
        for swap in &self.swaps {
            let holds = swap.paged.iter().any(|&page| {
                let page = u64::from(page);
                paged
                    .iter()
                    .any(|&(first, count)| first <= page && page < first + count)
            });
            if holds || swap.wide {
                swap.landed.wait(stream)?;
            }
        }
        Ok(())
    }

    /// Where the next move between the host tier and the slot file is told
    /// how it ended, on the tier's landing thread, instead of waited out by
    /// the caller. Returns any tell no such move took since.
    pub fn defer_disk_tell(
        &mut self,
        told: Option<crate::serve::landing::Told>,
    ) -> Option<crate::serve::landing::Told> {
        std::mem::replace(&mut self.disk_told.0, told)
    }

    /// Waits, on the host, for every move still landing.
    pub fn settle_swaps(&mut self) -> Result<()> {
        for swap in self.swaps.drain(..) {
            swap.landed.settle()?;
        }
        Ok(())
    }

    /// Orders `stream` behind every move still landing: for work that reads
    /// or writes pages without naming them.
    pub fn fence_all_swaps(&mut self, stream: *mut core::ffi::c_void) -> Result<()> {
        self.prune_swaps()?;
        for swap in &self.swaps {
            swap.landed.wait(stream)?;
        }
        Ok(())
    }

    pub(super) fn prune_swaps(&mut self) -> Result<()> {
        let mut kept = Vec::with_capacity(self.swaps.len());
        for swap in self.swaps.drain(..) {
            if !swap.landed.done()? {
                kept.push(swap);
            }
        }
        self.swaps = kept;
        Ok(())
    }

    /// Reads resident device KV pages `pages` directly into canonical `ShardLayout`
    /// byte order (`NHD`, layers sorted, K plane then V plane per layer).
    pub fn read_device_kv_bytes(
        &mut self,
        stream: *mut core::ffi::c_void,
        pages: &[u32],
    ) -> Result<Vec<u8>> {
        self.ensure_kv_pages(pages)?;
        let all = self.paged_planes();
        let page_bytes: usize = all
            .iter()
            .map(|&(_, b)| usize::try_from(b).unwrap_or(0))
            .sum();
        let mut out = vec![0u8; page_bytes * pages.len()];
        let mut cursor = 0usize;
        for &d in pages {
            for &(at, bytes) in &all {
                let len = usize::try_from(bytes).unwrap_or(0);
                let on_device = self.plane_span(at, d, bytes)?;
                crate::device::alloc::copy_d2h_on(
                    stream,
                    on_device,
                    &mut out[cursor..cursor + len],
                )?;
                cursor += len;
            }
        }
        Ok(out)
    }

    /// Writes canonical `ShardLayout` bytes directly into resident device KV pages
    /// `pages` (`NHD`, layers sorted, K plane then V plane per layer).
    pub fn write_device_kv_bytes(
        &mut self,
        stream: *mut core::ffi::c_void,
        pages: &[u32],
        bytes: &[u8],
    ) -> Result<()> {
        self.ensure_kv_pages(pages)?;
        let all = self.paged_planes();
        let page_bytes: usize = all
            .iter()
            .map(|&(_, b)| usize::try_from(b).unwrap_or(0))
            .sum();
        let expected = page_bytes * pages.len();
        if bytes.len() != expected {
            return Err(Fault::Residency(format!(
                "write_device_kv_bytes: got {} bytes, expected {expected} ({} pages × {page_bytes} B)",
                bytes.len(),
                pages.len()
            )));
        }
        let mut cursor = 0usize;
        for &d in pages {
            for &(at, plane_bytes) in &all {
                let len = usize::try_from(plane_bytes).unwrap_or(0);
                let on_device = self.plane_span(at, d, plane_bytes)?;
                crate::device::alloc::copy_h2d_on(stream, on_device, &bytes[cursor..cursor + len])?;
                cursor += len;
            }
        }
        Ok(())
    }
}
