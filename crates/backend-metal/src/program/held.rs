//! Where a guest instance's state lives: its bind-time launch tables and its rings,
//! in pool slots of role `Instance` and `Channel` the runtime took for it.
//! A ring larger than a chunk lies in a run of whole adjacent chunks instead.
//!
//! A pooled [`Held`] is one slot ref's bytes, addressed through the pool's
//! view (a placement-sparse buffer) and written on the host through the
//! heaps under it: one host run a heap its bytes cross (a chunk, and a slot
//! in it, may cross a heap's end). Evacuation moves the chunk under a ref and leaves the ref, so a
//! region is [`Held::rebind`]-ed after it: its view offset and host
//! address are those of the chunk the ref sits in now.
#![allow(unsafe_code)]

use std::ptr::NonNull;

use engine::chunk::ShapeId;

use crate::device::Buffer;
use crate::error::{Fault, Result};
use crate::store::Pools;
use crate::store::layout::CHANNEL;

/// A table's alignment inside an `Instance` slot: the widest field the
/// kernels read from one (`device` address space).
pub const TABLE_ALIGN: u64 = 16;

/// A host address into a heap. The heap outlives the region: a slot's chunk
/// is given back only after the runtime evacuated it and the engine rebound.
#[derive(Debug, Clone, Copy)]
struct HostAt(NonNull<u8>);

// SAFETY: a plain address into a Shared heap, written and read only under
// the plane's `&mut` / `&` discipline, as `device::Buffer::contents` is.
unsafe impl Send for HostAt {}
// SAFETY: as above.
unsafe impl Sync for HostAt {}

/// A u32 of a held region on the host ([`Held::host_word`]), read once the
/// GPU wrote it: the region is held while a frame that writes it flies.
#[derive(Debug, Clone, Copy)]
pub struct HostWord(HostAt);

impl HostWord {
    /// The word as the GPU left it.
    #[must_use]
    pub fn read(self) -> u32 {
        // SAFETY: four 4-aligned bytes inside one host run of a mapped
        // Shared heap (`Held::host_word`), the heap outliving the region.
        unsafe { std::ptr::read_volatile(self.0.0.as_ptr().cast::<u32>()) }
    }
}

#[derive(Debug, Clone)]
enum Place {
    /// Bytes `[at, at + bytes)` of slot `slot` of shape `shape`, written
    /// on the host through `runs`: `(from, len, address)` from the region's
    /// first byte, one a placement heap the bytes cross.
    Slot {
        shape: ShapeId,
        slot: u32,
        at: u64,
        runs: Vec<(u64, u64, HostAt)>,
    },
    /// Bytes from `at` of `run` adjacent chunks from logical chunk `first`:
    /// of a ring or tables larger than a chunk; `runs` as [`Place::Slot`]'s.
    Chunks {
        first: u32,
        run: u32,
        at: u64,
        runs: Vec<(u64, u64, HostAt)>,
    },
    /// Bytes of an instance's place in the pool (a guest's resident state,
    /// `engine::GuestState::resident`), laid where its place's pieces lie
    /// now and laid again from them after any move, never repointed by
    /// itself: `runs` as [`Place::Slot`]'s.
    Pool { runs: Vec<(u64, u64, HostAt)> },
}

/// A table's or a ring's bytes as a kernel binds them: `buffer` at
/// `offset`.
#[derive(Debug, Clone)]
pub struct Held {
    buffer: Buffer,
    offset: u64,
    bytes: u64,
    place: Place,
}

impl Held {
    /// Bytes `[at, at + bytes)` of slot ref `slot` of `shape`, zeroed.
    pub fn in_slot(pools: &Pools, shape: ShapeId, slot: u32, at: u64, bytes: u64) -> Result<Held> {
        let slot_bytes = pools.slot_bytes(shape)?;
        if at.checked_add(bytes).is_none_or(|end| end > slot_bytes) {
            return Err(Fault::program(
                "program::held",
                format!(
                    "bytes {at}..{} of a {slot_bytes}-byte slot of shape {shape}: a table \
                     or a cell never straddles a slot",
                    at.saturating_add(bytes)
                ),
            ));
        }
        let (buffer, offset, runs) = pools.span_runs(shape, slot, at, bytes)?;
        let mut region = Held {
            buffer,
            offset,
            bytes,
            place: Place::Slot {
                shape,
                slot,
                at,
                runs: host_runs(runs),
            },
        };
        region.zero()?;
        Ok(region)
    }

    /// `bytes` zeroed bytes over the run of `count` slots of `shape` from
    /// `first`: adjacent slots of one chunk, so one span in the view and in
    /// the heap.
    pub fn in_run(
        pools: &Pools,
        shape: ShapeId,
        first: u32,
        count: u32,
        at: u64,
        bytes: u64,
    ) -> Result<Held> {
        let per_chunk = pools.slots_per_chunk(shape)?;
        let slot_bytes = pools.slot_bytes(shape)?;
        let last = first.checked_add(count.max(1) - 1);
        if last.is_none_or(|last| last / per_chunk != first / per_chunk)
            || at
                .checked_add(bytes)
                .is_none_or(|end| end > u64::from(count) * slot_bytes)
        {
            return Err(Fault::program(
                "program::held",
                format!(
                    "a run of {count} slot(s) of shape {shape} from {first} holding {bytes} \
                     bytes: a run lies inside one chunk of {per_chunk} slots and holds its \
                     item whole"
                ),
            ));
        }
        // `at + bytes` lies inside the run, inside the first slot's chunk.
        let (buffer, offset, runs) = pools.span_runs(shape, first, at, bytes)?;
        let mut region = Held {
            buffer,
            offset,
            bytes,
            place: Place::Slot {
                shape,
                slot: first,
                at,
                runs: host_runs(runs),
            },
        };
        region.zero()?;
        Ok(region)
    }

    /// `bytes` zeroed bytes from `at` of `run` adjacent chunks from logical
    /// chunk `first`.
    pub fn in_chunks(pools: &Pools, (first, run): (u32, u32), at: u64, bytes: u64) -> Result<Held> {
        let (buffer, offset, runs) = chunk_span(pools, (first, run), at, bytes)?;
        let mut region = Held {
            buffer,
            offset,
            bytes,
            place: Place::Chunks {
                first,
                run,
                at,
                runs,
            },
        };
        region.zero()?;
        Ok(region)
    }

    /// `bytes` of the pool from range offset `global`, bound through
    /// `buffer` at `offset` (a [`crate::store::GuestPiece`]'s view and local
    /// byte): a guest's resident state where its place lies now, not zeroed
    /// (a restore's bytes are the runtime's copy; a bind zeroes it itself).
    pub fn in_pool(
        pools: &Pools,
        buffer: Buffer,
        offset: u64,
        global: u64,
        bytes: u64,
    ) -> Result<Held> {
        Ok(Held {
            buffer,
            offset,
            bytes,
            place: Place::Pool {
                runs: host_runs(pools.host_runs(global, bytes)?),
            },
        })
    }

    fn runs(&self) -> &[(u64, u64, HostAt)] {
        match &self.place {
            Place::Slot { runs, .. } | Place::Chunks { runs, .. } | Place::Pool { runs } => runs,
        }
    }

    /// Points a pooled region at the chunk its ref sits in now. A region of
    /// an instance's place is laid again from its pieces instead
    /// ([`Held::in_pool`]), so it is left as it is.
    pub fn rebind(&mut self, pools: &Pools) -> Result<()> {
        (self.buffer, self.offset) = match &mut self.place {
            Place::Slot {
                shape,
                slot,
                at,
                runs,
            } => {
                let (buffer, offset, fresh) = pools.span_runs(*shape, *slot, *at, self.bytes)?;
                *runs = host_runs(fresh);
                (buffer, offset)
            }
            Place::Chunks {
                first,
                run,
                at,
                runs,
            } => {
                let (buffer, offset, fresh) = chunk_span(pools, (*first, *run), *at, self.bytes)?;
                *runs = fresh;
                (buffer, offset)
            }
            Place::Pool { .. } => return Ok(()),
        };
        Ok(())
    }

    /// The slot ref a pooled region lies in.
    #[must_use]
    pub fn slot(&self) -> Option<u32> {
        match self.place {
            Place::Slot { slot, .. } => Some(slot),
            Place::Chunks { .. } | Place::Pool { .. } => None,
        }
    }

    /// Moves a pooled region to slot ref `to` of its shape, whose bytes
    /// the runtime already copied there (`Engine::rebind_slots`).
    pub fn retarget(&mut self, pools: &Pools, to: u32) -> Result<()> {
        let Place::Slot { slot, .. } = &mut self.place else {
            return Err(Fault::program(
                "program::held",
                "a region of an instance's place or of whole chunks lies in no slot to retarget",
            ));
        };
        *slot = to;
        self.rebind(pools)
    }

    #[must_use]
    pub fn is_pooled(&self) -> bool {
        true
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn raw(&self) -> &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer> {
        self.buffer.raw()
    }

    fn check(&self, at: u64, len: usize) -> Result<()> {
        if at
            .checked_add(len as u64)
            .is_none_or(|end| end > self.bytes)
        {
            return Err(Fault::program(
                "program::held",
                format!(
                    "bytes {at}..{} of a {}-byte region",
                    at.saturating_add(len as u64),
                    self.bytes
                ),
            ));
        }
        Ok(())
    }

    /// Writes `from` at `at` on the host; as `Buffer::write`, the caller
    /// writes only bytes no frame in flight reads.
    pub fn write(&mut self, at: u64, from: &[u8]) -> Result<()> {
        self.check(at, from.len())?;
        let runs = self.runs();
        for (run, part) in pieces(runs, at, from.len() as u64) {
            let (from_at, host, len) = part;
            // SAFETY: `check` keeps the span inside the region, and each
            // piece inside one host run of a mapped heap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    from.as_ptr().add(usize_of(run)),
                    host.0.as_ptr().add(usize_of(from_at)),
                    usize_of(len),
                );
            }
        }
        Ok(())
    }

    pub fn read(&self, at: u64, into: &mut [u8]) -> Result<()> {
        self.check(at, into.len())?;
        let runs = self.runs();
        for (run, part) in pieces(runs, at, into.len() as u64) {
            let (from_at, host, len) = part;
            // SAFETY: as `write`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host.0.as_ptr().add(usize_of(from_at)),
                    into.as_mut_ptr().add(usize_of(run)),
                    usize_of(len),
                );
            }
        }
        Ok(())
    }

    /// Zeroes `len` bytes from `at` on the host; as [`Held::write`].
    pub fn zero_span(&mut self, at: u64, len: u64) -> Result<()> {
        if len > 0 {
            self.write(at, &vec![0u8; usize_of(len)])?;
        }
        Ok(())
    }

    fn zero(&mut self) -> Result<()> {
        let bytes = usize_of(self.bytes);
        if bytes > 0 {
            self.write(0, &vec![0u8; bytes])?;
        }
        Ok(())
    }

    /// The host address of the u32 at byte `at`, where one host run holds
    /// all four bytes: what a completion handler reads the GPU's word at,
    /// the region held for the frame's life.
    #[must_use]
    pub fn host_word(&self, at: u64) -> Option<HostWord> {
        let end = at.checked_add(4)?;
        if end > self.bytes || !at.is_multiple_of(4) {
            return None;
        }
        let runs = self.runs();
        runs.iter().find_map(|&(from, len, host)| {
            (at >= from && end <= from + len).then(|| {
                // SAFETY: `at - from` lies inside the run, checked above.
                HostWord(HostAt(unsafe { host.0.add(usize_of(at - from)) }))
            })
        })
    }

    /// The GPU address of byte `at`.
    pub fn address_at(&self, at: u64) -> Option<u64> {
        self.buffer.address_at(self.offset + at)
    }
}

fn usize_of(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// `bytes` from `at` of `run` adjacent chunks from logical chunk `first`:
/// the buffer they lie in, their offset there and their host runs.
#[allow(clippy::type_complexity)]
fn chunk_span(
    pools: &Pools,
    (first, run): (u32, u32),
    at: u64,
    bytes: u64,
) -> Result<(Buffer, u64, Vec<(u64, u64, HostAt)>)> {
    let place = engine::ScratchPlace::Chunks {
        run,
        pieces: vec![first],
    };
    let piece = pools
        .guest_pieces(&place)?
        .pop()
        .filter(|piece| at.checked_add(bytes).is_some_and(|end| end <= piece.bytes))
        .ok_or_else(|| {
            Fault::program(
                "program::held",
                format!("{bytes} bytes from {at} pass their {run} chunk(s) from {first}"),
            )
        })?;
    let runs = host_runs(pools.host_runs(piece.global + at, bytes)?);
    Ok((piece.view, piece.local + at, runs))
}

fn host_runs(runs: Vec<(u64, u64, NonNull<u8>)>) -> Vec<(u64, u64, HostAt)> {
    runs.into_iter()
        .map(|(from, len, address)| (from, len, HostAt(address)))
        .collect()
}

/// The pieces of bytes `[at, at + len)` of a region laid in host `runs`
/// (`(from, len, address)` from its first byte): each as its offset in the
/// span, and its offset and host run to copy `len` bytes at.
fn pieces(
    runs: &[(u64, u64, HostAt)],
    at: u64,
    len: u64,
) -> impl Iterator<Item = (u64, (u64, HostAt, u64))> + '_ {
    let end = at + len;
    runs.iter().filter_map(move |&(from, run_len, host)| {
        let start = at.max(from);
        let stop = end.min(from + run_len);
        (start < stop).then(|| (start - at, (start - from, host, stop - start)))
    })
}

/// Lays tables out in `Instance` slots of `slot_bytes`: each aligned to
/// [`TABLE_ALIGN`] and never straddling a slot. Returns each table's slot
/// index and offset, and the slots taken; `None` when a table is larger
/// than a slot.
#[must_use]
pub fn pack(sizes: &[u64], slot_bytes: u64) -> Option<(Vec<(u32, u64)>, u32)> {
    let mut places = Vec::with_capacity(sizes.len());
    let (mut slot, mut cursor) = (0u32, 0u64);
    let mut used = false;
    for &bytes in sizes {
        let bytes = bytes.max(1);
        if bytes > slot_bytes {
            return None;
        }
        let at = cursor.next_multiple_of(TABLE_ALIGN);
        if at + bytes > slot_bytes {
            slot += 1;
            cursor = 0;
        } else {
            cursor = at;
        }
        places.push((slot, cursor));
        cursor += bytes;
        used = true;
    }
    Some((places, if used { slot + 1 } else { 0 }))
}

/// How an instance's tables lie in its `Instance` slots: one table a slot
/// at most, packed ([`pack`]), or, where a table is larger than a slot, all
/// of them one after another in one run of adjacent slots
/// (`Footprint::contiguous`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableLayout {
    /// Each table's slot index (0 for a run) and byte in it.
    pub places: Vec<(u32, u64)>,
    pub slots: u32,
    pub run: bool,
}

impl TableLayout {
    #[must_use]
    pub fn of(sizes: &[u64], slot_bytes: u64) -> TableLayout {
        if let Some((places, slots)) = pack(sizes, slot_bytes) {
            return TableLayout {
                places,
                slots,
                run: false,
            };
        }
        let mut places = Vec::with_capacity(sizes.len());
        let mut end = 0u64;
        for &bytes in sizes {
            let at = end.next_multiple_of(TABLE_ALIGN);
            places.push((0, at));
            end = at + bytes.max(1);
        }
        TableLayout {
            places,
            slots: u32::try_from(end.div_ceil(slot_bytes)).unwrap_or(u32::MAX),
            run: true,
        }
    }
}

/// Where an instance's bind-time tables go, taken in the order
/// [`super::launch::Prepared::table_sizes`] states them, stage by stage: the
/// `Instance` slots the runtime took for them, or the run of chunks of
/// tables larger than one.
pub struct Tables<'a> {
    pools: &'a Pools,
    shape: ShapeId,
    slots: &'a [u32],
    chunks: Option<(u32, u32)>,
    run: bool,
    places: std::vec::IntoIter<(u32, u64)>,
}

impl<'a> Tables<'a> {
    /// Tables of `sizes` in `slots` (slot refs of `shape`), or in `chunks`
    /// (`engine::InstanceBinding::instance_chunks`).
    pub fn pooled(
        pools: &'a Pools,
        shape: ShapeId,
        slots: &'a [u32],
        chunks: Option<(u32, u32)>,
        sizes: &[u64],
    ) -> Result<Tables<'a>> {
        let layout = TableLayout::of(sizes, pools.slot_bytes(shape)?);
        if chunks.is_none()
            && (layout.slots as usize != slots.len() || (layout.run && !consecutive(slots)))
        {
            return Err(Fault::program(
                "program::held",
                format!(
                    "this instance's tables take {} instance slot(s){} and the binding names \
                     {slots:?}",
                    layout.slots,
                    if layout.run { " in one run" } else { "" },
                ),
            ));
        }
        Ok(Tables {
            pools,
            shape,
            slots,
            chunks,
            run: layout.run,
            places: layout.places.into_iter(),
        })
    }

    /// The next table, of `bytes`, zeroed.
    pub fn take(&mut self, bytes: u64) -> Result<Held> {
        let (slot, at) = self.places.next().ok_or_else(|| {
            Fault::program(
                "program::held",
                "a stage took more launch tables than its program's facts state",
            )
        })?;
        if let Some(chunks) = self.chunks {
            return Held::in_chunks(self.pools, chunks, at, bytes.max(1));
        }
        if self.run {
            let count = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
            return Held::in_run(
                self.pools,
                self.shape,
                self.slots[0],
                count,
                at,
                bytes.max(1),
            );
        }
        Held::in_slot(
            self.pools,
            self.shape,
            self.slots[slot as usize],
            at,
            bytes.max(1),
        )
    }

    /// Refuses tables the facts stated and the stages did not take.
    pub fn finish(mut self) -> Result<()> {
        if self.places.next().is_some() {
            return Err(Fault::program(
                "program::held",
                "a program's facts state more launch tables than its stages took",
            ));
        }
        Ok(())
    }
}

/// Where a ring's cells go: `cells` cells of `stride` bytes, `per_span` of
/// them in each region (one a slot for cells packed a slot; one for a run).
#[derive(Debug, Clone)]
pub struct Cells {
    spans: Vec<Held>,
    per_span: u64,
    stride: u64,
    cells: u64,
    /// The slots of a ring held as one run (a cell past a slot), whose one
    /// span starts at the run's first slot.
    run: Option<u32>,
}

/// The `Channel` slots a ring takes as one run where its cell is larger
/// than a slot (`Footprint::contiguous`): past a chunk's, it is given whole
/// chunks (`RingSlots::chunks`). `None` past what a u32 counts.
#[must_use]
pub fn ring_run(cells: u64, stride: u64, slot_bytes: u64) -> Option<u32> {
    u32::try_from(cells.checked_mul(stride)?.div_ceil(slot_bytes)).ok()
}

/// Whether `slots` are refs `first .. first + n` in order.
pub fn consecutive(slots: &[u32]) -> bool {
    slots
        .windows(2)
        .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
}

/// The `Channel` slots a ring of `cells` cells of `stride` bytes takes with
/// its cells packed a slot, or `None` where a cell is larger than a slot
/// (the ring then takes a run, [`ring_run`]).
#[must_use]
pub fn ring_slots(cells: u64, stride: u64, slot_bytes: u64) -> Option<u32> {
    let per = slot_bytes.checked_div(stride).filter(|&per| per > 0)?;
    u32::try_from(cells.div_ceil(per)).ok()
}

impl Cells {
    /// The ring over `run` adjacent chunks from logical chunk `first`.
    pub fn in_chunks(pools: &Pools, chunks: (u32, u32), cells: u64, stride: u64) -> Result<Cells> {
        let bytes = cells
            .checked_mul(stride)
            .ok_or_else(|| Fault::program("program::held", "a ring past what a u64 counts"))?;
        Ok(Cells {
            spans: vec![Held::in_chunks(pools, chunks, 0, bytes)?],
            per_span: cells.max(1),
            stride,
            cells,
            run: None,
        })
    }

    /// The ring in `slots` (`Channel` slot refs), cells packed whole.
    pub fn pooled(
        pools: &Pools,
        shape: ShapeId,
        slots: &[u32],
        cells: u64,
        stride: u64,
    ) -> Result<Cells> {
        let slot_bytes = pools.slot_bytes(shape)?;
        let Some(need) = ring_slots(cells, stride, slot_bytes) else {
            return Cells::run(pools, shape, slots, cells, stride);
        };
        if slots.len() != need as usize {
            return Err(Fault::program(
                "program::held",
                format!(
                    "a ring of {cells} cells of {stride} bytes takes {need} channel slot(s) \
                     and the binding names {}",
                    slots.len()
                ),
            ));
        }
        let per_span = slot_bytes / stride;
        let spans = slots
            .iter()
            .enumerate()
            .map(|(k, &slot)| {
                let here = (cells - k as u64 * per_span).min(per_span);
                Held::in_slot(pools, shape, slot, 0, here * stride)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Cells {
            spans,
            per_span,
            stride,
            cells,
            run: None,
        })
    }

    /// A ring whose cell is past a slot, in one run of `slots`.
    fn run(pools: &Pools, shape: ShapeId, slots: &[u32], cells: u64, stride: u64) -> Result<Cells> {
        let slot_bytes = pools.slot_bytes(shape)?;
        let bytes = cells
            .checked_mul(stride)
            .ok_or_else(|| Fault::program("program::held", "a ring past what a u64 counts"))?;
        let need = ring_run(cells, stride, slot_bytes)
            .ok_or_else(|| Fault::program("program::held", "a ring past what a u32 counts"))?;
        if slots.len() != need as usize || !consecutive(slots) {
            return Err(Fault::program(
                "program::held",
                format!(
                    "a ring of {cells} cells of {stride} bytes takes a run of {need} adjacent \
                     channel slots and the binding names {slots:?}"
                ),
            ));
        }
        Ok(Cells {
            spans: vec![Held::in_run(pools, shape, slots[0], need, 0, bytes)?],
            per_span: cells.max(1),
            stride,
            cells,
            run: Some(need),
        })
    }

    /// Cell `index`'s region and the byte it starts at there.
    pub fn locate(&self, index: u64) -> Result<(&Held, u64)> {
        if index >= self.cells {
            return Err(Fault::program(
                "program::held",
                format!("cell {index} of a ring of {}", self.cells),
            ));
        }
        let span = &self.spans[usize_of(index / self.per_span)];
        Ok((span, (index % self.per_span) * self.stride))
    }

    pub fn write(&mut self, index: u64, from: &[u8]) -> Result<()> {
        let (_, at) = self.locate(index)?;
        let span = usize_of(index / self.per_span);
        self.spans[span].write(at, from)
    }

    pub fn read(&self, index: u64, into: &mut [u8]) -> Result<()> {
        let (span, at) = self.locate(index)?;
        span.read(at, into)
    }

    pub fn rebind(&mut self, pools: &Pools) -> Result<()> {
        self.spans
            .iter_mut()
            .try_for_each(|span| span.rebind(pools))
    }

    /// Moves a pooled ring to where `ring` places it: its run of chunks, or
    /// its slots, one a span, in order. A ring in a run of chunks that `ring`
    /// gives no place stands where it lies: a rebind that names slots alone
    /// says nothing of it.
    pub fn retarget(&mut self, pools: &Pools, ring: &engine::RingSlots) -> Result<()> {
        if ring.chunks.is_none() && ring.slots.is_empty() && self.lies_in_chunks() {
            return self.rebind(pools);
        }
        if let Some((first, run)) = ring.chunks {
            let span = &mut self.spans[0];
            span.place = Place::Chunks {
                first,
                run,
                at: 0,
                runs: Vec::new(),
            };
            return span.rebind(pools);
        }
        let slots = ring.slots.as_slice();
        if let Some(need) = self.run {
            if slots.len() != need as usize || !consecutive(slots) {
                return Err(Fault::program(
                    "program::held",
                    format!(
                        "a ring in a run of {need} slot(s) rebound to {slots:?}, which is \
                         not a run of as many"
                    ),
                ));
            }
            let per_chunk = pools.slots_per_chunk(CHANNEL)?;
            let (first, last) = (slots[0], slots[slots.len() - 1]);
            if first / per_chunk != last / per_chunk {
                return Err(Fault::program(
                    "program::held",
                    format!("a ring's run {first}..={last} crosses a chunk"),
                ));
            }
            return self.spans[0].retarget(pools, first);
        }
        if self.spans.iter().any(|span| !span.is_pooled()) || slots.len() != self.spans.len() {
            return Err(Fault::program(
                "program::held",
                format!(
                    "a ring in {} span(s) rebound to {} channel slot(s)",
                    self.spans.len(),
                    slots.len()
                ),
            ));
        }
        self.spans
            .iter_mut()
            .zip(slots)
            .try_for_each(|(span, &slot)| span.retarget(pools, slot))
    }

    /// Whether the ring lies in a run of whole chunks.
    fn lies_in_chunks(&self) -> bool {
        matches!(self.spans[0].place, Place::Chunks { .. })
    }

    #[must_use]
    pub fn cells(&self) -> u64 {
        self.cells
    }

    /// The buffers the cells lie in, each once (a pooled ring's are all the
    /// pool's view).
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        self.spans[0].buffer()
    }
}
