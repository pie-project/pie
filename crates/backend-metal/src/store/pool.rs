//! The state pool: one buffer of `total_chunks` chunks of `chunk_bytes`,
//! physical chunk `p` at `p * chunk_bytes` from its base, every kind of held
//! state (kv pages, recurrent records, rs buffer pages) in chunks of it.
//!
//! The buffer is placement sparse (Metal 4, which the context requires): its address range is
//! the whole pool from the load on, and memory comes and goes beneath it a
//! segment (`segment_chunks` chunks) at a time, always the first `n`
//! segments ([`Pool::commit_segments`], [`Pool::release_segments`]). A
//! segment edge inside a 256 KiB tile keeps that tile mapped while either
//! side is committed.
//!
//! The activation span is the top `act` chunks (`act_chunks` of the
//! largest rung), from the segment it starts in up: the top of the sparse
//! buffer ([`elastic::Elastic::reserve_top`]), and the first `n` segments
//! grow and shrink only below it. The top is backed on demand, from the end
//! down: as deep as the widest carve a fire has taken ([`Pool::cover`]) and
//! the span segments the runtime committed to lend state
//! ([`Pool::commit_span`]), whichever reaches lower. A mapped placement heap
//! is resident whether or not a kernel touches it, so nothing is backed that
//! neither needs.
//!
//! The runtime names chunks logically; the pool places each on a physical
//! chunk through its [`ChunkTable`], so emptying the top segment
//! ([`Pool::evacuate`]) moves bytes and never renames a held slot.
#![allow(unsafe_code)]

use engine::chunk::{ChunkTable, Evacuation, Growth};

use crate::device::ctx::Frame;
#[cfg(target_vendor = "apple")]
use crate::device::elastic;
use crate::device::{Buffer, Context};
use crate::error::{Fault, Result};

/// Bytes a segment aims at: four 16 MiB placement heaps.
pub const SEGMENT_BYTES: u64 = 64 << 20;

/// The bits of a page id under its buffer index where the range spans
/// `parts` buffers: the buffer takes the bits that count them under the
/// sign bit, so every id stays a non-negative `int`, as the page tables
/// kernels read hold it (`kv_page.h`'s `pie_page` decodes the same split
/// with this as a load constant).
#[must_use]
pub const fn part_shift(parts: u32) -> u32 {
    31 - bits_for(parts)
}

thread_local! {
    /// A cap on each buffer's bytes below the device's own, for tests that
    /// spread a small range over several buffers; 0 for none. Per thread:
    /// a load runs on the thread that asks for it, and tests run beside
    /// each other on threads of their own.
    static PART_CAP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Caps each buffer of a pool this thread loads from now on at `bytes` (0
/// lifts it): a test spreads a small model's range over several buffers.
pub fn cap_parts(bytes: u64) {
    PART_CAP.with(|cap| cap.set(bytes));
}

/// The bytes one buffer of a pool holds at most on `device`: its
/// `maxBufferLength`, or less where a test caps it ([`cap_parts`]) or the
/// load's diagnostics state a `pool-part-ceiling`.
#[must_use]
pub fn part_cap(device: &Context) -> u64 {
    let device_cap = crate::diag::on()
        .pool_part_ceiling
        .map_or(device.max_buffer(), |stated| {
            stated.min(device.max_buffer())
        });
    match PART_CAP.with(std::cell::Cell::get) {
        0 => device_cap,
        cap => cap.min(device_cap),
    }
}

/// One placement sparse buffer of the range, its chunks
/// `[first, first + chunks)`.
#[derive(Debug)]
struct Part {
    first: u32,
    chunks: u32,
    /// The binding view over the sparse buffer.
    view: Buffer,
    #[cfg(target_vendor = "apple")]
    store: elastic::Elastic,
}

#[derive(Debug)]
pub struct Pool {
    /// The range's buffers, lowest chunks first; the activation span is
    /// the top of the last.
    parts: Vec<Part>,
    /// The one budget every part draws on.
    #[cfg(target_vendor = "apple")]
    arena: elastic::Arena,
    chunk_bytes: u64,
    total_chunks: u32,
    segment_chunks: u32,
    /// Chunks each part but the last holds: whole segments, as many as one
    /// buffer binds.
    part_chunks: u32,
    /// Segments backed, the first ones.
    committed: u32,
    /// The activation span's chunks, the top of the range.
    act: u32,
    /// The bytes from the range's end the current rung's carve takes.
    carve: u64,
    /// The span's segments from the top the runtime committed for state.
    span: u32,
    table: ChunkTable,
    /// How a page id splits its slot ([`Pool::split_slots`]): `None` where
    /// every paged shape's slots tile a chunk, so an id is its slot in its
    /// buffer; else the bits of a slot's index in its chunk, the chunk in
    /// its buffer over them.
    slot_shift: Option<u32>,
    /// The bits of a page id under its buffer index ([`part_shift`]).
    part_shift: u32,
}

/// The low `bits` bits of a word.
const fn low_bits(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

/// The bits that count `n` values `0 .. n`.
const fn bits_for(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

/// How a page id names a slot, as kernels resolve it (`kv_page.h`'s
/// `pie_page`) and the host does ([`PageIds::place`]): its buffer in the
/// bits over `part_shift` ([`part_shift`]); under them its slot in that
/// buffer, or, where a
/// paged shape's slots do not tile a chunk, the chunk in the buffer over
/// `shift` bits and the slot's index in that chunk under them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageIds {
    pub shift: Option<u32>,
    pub chunk_bytes: u64,
    pub part_shift: u32,
}

impl PageIds {
    /// The buffer page id `id` of a shape of `per_chunk` slots of
    /// `slot_bytes` a chunk lies in, and its first byte in that buffer.
    #[must_use]
    pub fn place(&self, id: u32, per_chunk: u32, slot_bytes: u64) -> (usize, u64) {
        let part = id.checked_shr(self.part_shift).unwrap_or(0) as usize;
        let local = id & low_bits(self.part_shift);
        let (chunk, index) = match self.shift {
            None => (local / per_chunk.max(1), local % per_chunk.max(1)),
            Some(shift) => (local >> shift, local & ((1 << shift) - 1)),
        };
        (
            part,
            u64::from(chunk) * self.chunk_bytes + u64::from(index) * slot_bytes,
        )
    }
}

/// The chunks a segment of `chunk_bytes` chunks holds: as many as fill
/// [`SEGMENT_BYTES`], one at least.
#[must_use]
pub fn segment_chunks(chunk_bytes: u64) -> u32 {
    u32::try_from((SEGMENT_BYTES / chunk_bytes.max(1)).max(1)).unwrap_or(u32::MAX)
}

/// Where the backed top starts in bytes in the buffer it lies in, that
/// buffer starting at chunk `start`: chunk `first`'s start, down to a
/// placement heap's seam (a pool chunk need not be one heap).
#[must_use]
pub fn pinned_from(first: u32, start: u32, chunk_bytes: u64) -> u64 {
    #[cfg(target_vendor = "apple")]
    let heap = elastic::CHUNK;
    #[cfg(not(target_vendor = "apple"))]
    let heap = 16 << 20;
    u64::from(first - start) * chunk_bytes / heap * heap
}

/// The first chunk of the segment the top `act` chunks start in, or `total`
/// where `act` is none.
#[must_use]
pub fn top_first(total: u32, segment_chunks: u32, act: u32) -> u32 {
    if act == 0 {
        return total;
    }
    let start = total.saturating_sub(act);
    start / segment_chunks.max(1) * segment_chunks.max(1)
}

/// The bytes a range of `total_chunks` chunks of `chunk_bytes` maps at
/// most over buffers of `per` chunks: each buffer maps whole tiles of its
/// own length (`elastic::TILE`), so a buffer whose chunks do not end on a
/// tile maps past its share of the range. The budget the buffers draw on
/// and the load's admission count this, not the range's bytes.
#[must_use]
pub fn mapped_bytes(chunk_bytes: u64, total_chunks: u32, per: u32) -> u64 {
    #[cfg(target_vendor = "apple")]
    let tile = elastic::TILE;
    #[cfg(not(target_vendor = "apple"))]
    let tile = 1u64;
    let per = per.max(1);
    (0..total_chunks.div_ceil(per))
        .map(|at| {
            let chunks = per.min(total_chunks - at * per);
            (u64::from(chunks) * chunk_bytes).next_multiple_of(tile)
        })
        .sum()
}

/// The chunks each part but the last holds when one buffer binds at most
/// `cap` bytes: whole segments, one at least.
#[must_use]
pub fn part_chunks(cap: u64, chunk_bytes: u64, segment_chunks: u32) -> u32 {
    let seg = segment_chunks.max(1);
    let fits = u32::try_from(cap / chunk_bytes.max(1)).unwrap_or(u32::MAX);
    (fits / seg * seg).max(seg)
}

impl Pool {
    /// A pool of `total_chunks` chunks of `chunk_bytes`, segments of
    /// `segment_chunks`, the top `act` of them the activation span: as many
    /// placement sparse buffers of at most `part_cap` bytes as the range
    /// takes, under one budget, nothing backed yet.
    pub fn reserve(
        device: &Context,
        chunk_bytes: u64,
        total_chunks: u32,
        segment_chunks: u32,
        act: u32,
        part_cap: u64,
    ) -> Result<Pool> {
        if act >= total_chunks {
            return Err(Fault::Ceiling {
                what: "chunks of the state pool beside the activation span",
                need: u64::from(act) + 1,
                have: u64::from(total_chunks),
            });
        }
        if chunk_bytes == 0 || total_chunks == 0 || segment_chunks == 0 {
            return Err(Fault::Ceiling {
                what: "chunks of the state pool",
                need: 1,
                have: 0,
            });
        }
        let per = part_chunks(part_cap, chunk_bytes, segment_chunks);
        let parts = total_chunks.div_ceil(per);
        let last = (parts - 1) * per;
        if act > 0 && top_first(total_chunks, segment_chunks, act) < last {
            return Err(Fault::Residency(format!(
                "the activation span's {act} chunks reach under the last of the pool's \
                 {parts} buffers, which holds {} chunks; one fire's activation lies in one \
                 buffer",
                total_chunks - last
            )));
        }
        #[cfg(target_vendor = "apple")]
        {
            let sparse = device.sparse()?;
            let arena = elastic::Arena::new(elastic::pages_up(mapped_bytes(
                chunk_bytes,
                total_chunks,
                per,
            )));
            let mut built = Vec::with_capacity(parts as usize);
            for at in 0..parts {
                let first = at * per;
                let chunks = per.min(total_chunks - first);
                let mut store = elastic::create(&sparse, &arena, u64::from(chunks) * chunk_bytes)?;
                if at + 1 == parts && act > 0 {
                    let top = top_first(total_chunks, segment_chunks, act);
                    store.reserve_top(pinned_from(top, first, chunk_bytes))?;
                }
                built.push(Part {
                    first,
                    chunks,
                    view: store.view(),
                    store,
                });
            }
            Ok(Pool {
                parts: built,
                arena,
                chunk_bytes,
                total_chunks,
                segment_chunks,
                part_chunks: per,
                committed: 0,
                act,
                carve: 0,
                span: 0,
                table: ChunkTable::identity(total_chunks),
                slot_shift: None,
                part_shift: part_shift(parts),
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = device;
            Err(Fault::Deviceless)
        }
    }

    #[must_use]
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    #[must_use]
    pub fn total_chunks(&self) -> u32 {
        self.total_chunks
    }

    #[must_use]
    pub fn segment_chunks(&self) -> u32 {
        self.segment_chunks
    }

    /// The segments the pool's range holds.
    #[must_use]
    pub fn segments(&self) -> u32 {
        self.total_chunks.div_ceil(self.segment_chunks)
    }

    #[must_use]
    pub fn committed_segments(&self) -> u32 {
        self.committed
    }

    /// The buffers the range spans.
    #[must_use]
    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    /// The chunks each buffer but the last holds.
    #[must_use]
    pub fn part_chunks(&self) -> u32 {
        self.part_chunks
    }

    /// The buffer that holds byte `offset` of the range, and where in it.
    #[must_use]
    pub fn locate(&self, offset: u64) -> (usize, u64) {
        let chunk = u32::try_from(offset / self.chunk_bytes.max(1)).unwrap_or(u32::MAX);
        let at = ((chunk / self.part_chunks.max(1)) as usize).min(self.parts.len() - 1);
        (
            at,
            offset - u64::from(self.parts[at].first) * self.chunk_bytes,
        )
    }

    /// The view of the buffer that holds byte `offset` of the range, and the
    /// offset in it: what an encoder binds or a blit names.
    #[must_use]
    pub fn view_at(&self, offset: u64) -> (&Buffer, u64) {
        let (at, local) = self.locate(offset);
        (&self.parts[at].view, local)
    }

    /// Buffer `at`'s view.
    #[must_use]
    pub fn part_view(&self, at: usize) -> &Buffer {
        &self.parts[at].view
    }

    /// Splits page ids for the paged shapes `paged` (each's slots a chunk
    /// and bytes a slot): where every one's slots tile a chunk, an id is its
    /// slot in its buffer; else its chunk in the buffer over the bits of the
    /// widest shape's index in a chunk ([`PageIds`]). Refused by name where
    /// the buffer's chunks and a chunk's slots pass the bits under the
    /// buffer index.
    pub fn split_slots(&mut self, paged: &[(u32, u64)]) -> Result<()> {
        let chunks = self.parts.iter().map(|part| part.chunks).max().unwrap_or(0);
        let room = 1u64 << self.part_shift;
        if paged
            .iter()
            .all(|&(_, bytes)| bytes > 0 && self.chunk_bytes.is_multiple_of(bytes))
        {
            if let Some(&(per, bytes)) = paged
                .iter()
                .find(|&&(per, _)| u64::from(per) * u64::from(chunks) >= room)
            {
                return Err(Fault::Residency(format!(
                    "a buffer of {chunks} chunks holds {} slots of {bytes} bytes, and a page \
                     id names {room} slots a buffer",
                    u64::from(per) * u64::from(chunks)
                )));
            }
            self.slot_shift = None;
            return Ok(());
        }
        let widest = paged.iter().map(|&(per, _)| per).max().unwrap_or(1);
        let shift = bits_for(widest);
        if shift + bits_for(chunks) > self.part_shift {
            return Err(Fault::Residency(format!(
                "a page id names a slot by its chunk in its buffer ({chunks} chunks, {} bits) \
                 and its index in the chunk ({widest} slots, {shift} bits), and holds \
                 {} bits under its buffer ({} buffers)",
                bits_for(chunks),
                self.part_shift,
                self.parts.len()
            )));
        }
        self.slot_shift = Some(shift);
        Ok(())
    }

    /// How page ids name slots ([`PageIds`]).
    #[must_use]
    pub fn page_ids(&self) -> PageIds {
        PageIds {
            shift: self.slot_shift,
            chunk_bytes: self.chunk_bytes,
            part_shift: self.part_shift,
        }
    }

    /// The id a kernel addresses physical slot `slot` of a shape with
    /// `per_chunk` slots a chunk by, where a page is one slot
    /// ([`PageIds`]): its buffer in the top bits, its slot in that buffer
    /// under them, or its chunk in the buffer and index in the chunk.
    #[must_use]
    pub fn slot_page(&self, slot: u32, per_chunk: u32) -> u32 {
        let per = per_chunk.max(1);
        let chunk = slot / per;
        let at = ((chunk / self.part_chunks.max(1)) as usize).min(self.parts.len() - 1);
        let local_chunk = chunk - self.parts[at].first;
        let id = match self.slot_shift {
            None => slot - self.parts[at].first * per,
            Some(shift) => (local_chunk << shift) | (slot % per),
        };
        if self.parts.len() == 1 {
            return id;
        }
        ((at as u32) << self.part_shift) | id
    }

    /// The bits of a page id under its buffer index ([`part_shift`]).
    #[must_use]
    pub fn part_shift(&self) -> u32 {
        self.part_shift
    }

    /// The physical slot a kernel's page id ([`Pool::slot_page`]) names.
    #[must_use]
    pub fn page_slot(&self, id: u32, per_chunk: u32) -> u32 {
        let per = per_chunk.max(1);
        let at = id.checked_shr(self.part_shift).unwrap_or(0) as usize;
        let local = id & low_bits(self.part_shift);
        let (chunk, index) = match self.slot_shift {
            None => (local / per, local % per),
            Some(shift) => (local >> shift, local & ((1 << shift) - 1)),
        };
        self.parts
            .get(at)
            .map_or(u32::MAX, |part| (part.first + chunk) * per + index)
    }

    /// Each buffer's GPU address, lowest chunks first: what a kernel reaches
    /// a page in that buffer through (`kv_page.h`'s `pie_page`).
    #[must_use]
    pub fn addresses(&self) -> Vec<u64> {
        self.parts
            .iter()
            .map(|part| crate::device::alloc::slab_address(part.view.slab()))
            .collect()
    }

    /// The GPU address of byte `offset` of the range.
    #[must_use]
    pub fn address(&self, offset: u64) -> u64 {
        let (view, local) = self.view_at(offset);
        crate::device::alloc::slab_address(view.slab()) + local
    }

    fn last(&self) -> &Part {
        self.parts.last().expect("a pool has one buffer at least")
    }

    /// The first byte of the last buffer in the range.
    fn last_start(&self) -> u64 {
        u64::from(self.last().first) * self.chunk_bytes
    }

    /// The bottom's chunks the runtime committed: the first ones, a whole
    /// number of segments, up to the span's backed segments.
    #[must_use]
    pub fn committed_chunks(&self) -> u32 {
        self.chunks_of(self.committed)
    }

    /// The bottom's chunks `segments` committed segments hold: up to the
    /// span's first chunk ([`Pool::top_first`]), which may lie past the
    /// top's heap seam ([`Pool::pinned_from`]). The bottom's own heaps stop
    /// at the seam; what lies past it, in the top's lowest heap, is held
    /// mapped for the bottom ([`Pool::hold_seam`]). The one statement of
    /// where the bottom ends: commit, release and admission all read it.
    fn chunks_of(&self, segments: u32) -> u32 {
        segments
            .saturating_mul(self.segment_chunks)
            .min(self.top_first())
    }

    /// Holds the top's heaps under the bottom's first `chunks` chunks mapped
    /// for it.
    ///
    /// # Safety
    ///
    /// No frame reads the chunks given back.
    #[cfg(target_vendor = "apple")]
    unsafe fn hold_seam(&mut self, chunks: u32) -> Result<()> {
        if self.act == 0 {
            return Ok(());
        }
        let start = self.last_start();
        let end = (u64::from(chunks) * self.chunk_bytes).saturating_sub(start);
        let part = self
            .parts
            .last_mut()
            .expect("a pool has one buffer at least");
        // SAFETY: the caller's contract above.
        unsafe { part.store.hold_low(end) }
    }

    /// Where the backed top starts in bytes ([`pinned_from`]); the range's
    /// end where there is no span.
    fn pinned_from(&self) -> u64 {
        if self.act == 0 {
            return self.bytes();
        }
        self.last_start() + pinned_from(self.top_first(), self.last().first, self.chunk_bytes)
    }

    /// The activation span's chunks.
    #[must_use]
    pub fn act_chunks(&self) -> u32 {
        self.act
    }

    /// Where the activation span starts, in bytes from the range's start.
    #[must_use]
    pub fn span_offset(&self) -> u64 {
        u64::from(self.total_chunks - self.act) * self.chunk_bytes
    }

    /// The first chunk of the segment the span starts in: the top, in the
    /// last buffer, from it on. The range's end where there is no span.
    #[must_use]
    pub fn top_first(&self) -> u32 {
        top_first(self.total_chunks, self.segment_chunks, self.act)
    }

    /// The span's segments, from the one it starts in to the range's end.
    #[must_use]
    pub fn span_segments(&self) -> u32 {
        self.segments() - self.top_first() / self.segment_chunks.max(1)
    }

    /// Where the top is to be backed from: the widest carve's start or the
    /// lowest committed span segment's, whichever is lower.
    #[cfg(target_vendor = "apple")]
    fn top_want(&self) -> u64 {
        let carve = self.bytes().saturating_sub(self.carve);
        let span = u64::from(self.segments() - self.span.min(self.span_segments()))
            * u64::from(self.segment_chunks)
            * self.chunk_bytes;
        carve.min(span).max(self.pinned_from())
    }

    /// Sets the top `bytes` of the range apart for the rung's carve, on a
    /// raise; a narrower `bytes` is no change ([`Pool::narrow`] gives back).
    /// Nothing of the carve is mapped here: a fire maps what it touches
    /// ([`Pool::touch`]), inside the bytes the runtime keeps state out of
    /// and the ledger's fire class holds reserved. A
    /// carve past the activation span the load set aside is refused by
    /// name, the carve unchanged: what it counts (the rung's model carve and
    /// its guests' terms) has nowhere to lie, and backing less than counted
    /// would hand a fire a guest region short of its members.
    pub fn cover(&mut self, bytes: u64) -> Result<()> {
        if bytes <= self.carve {
            return Ok(());
        }
        let span = self.bytes() - self.pinned_from();
        if bytes > span {
            return Err(Fault::Ceiling {
                what: "bytes of the activation span a rung's carve and its guests' terms take",
                need: bytes,
                have: span,
            });
        }
        let was = self.carve;
        self.carve = bytes;
        let backed = self.back_top();
        if backed.is_err() {
            self.carve = was;
        }
        backed
    }

    /// Refuses logical chunk `logical`, on physical chunk `physical`,
    /// where any byte of it lies inside the backed carve: state the runtime
    /// placed where the engine lays a fire's activation and its guests'
    /// tables and scratch. The two must never meet; met, a fire is refused
    /// by name rather than corrupting either.
    pub fn clear_of_carve(&self, logical: u32, physical: u32) -> Result<()> {
        let end = (u64::from(physical) + 1) * self.chunk_bytes;
        if end > self.bytes().saturating_sub(self.carve) {
            return Err(Fault::UnderCarve {
                logical,
                physical,
                carve: self.carve,
                range: self.bytes(),
            });
        }
        Ok(())
    }

    /// The bytes from the range's end the rung's carve backs.
    #[must_use]
    pub fn covered(&self) -> u64 {
        self.carve
    }

    /// Whether the top `bytes` of the range are backed for a fire's carve.
    #[must_use]
    pub fn covers(&self, bytes: u64) -> bool {
        bytes <= self.carve
    }

    /// Gives back the carve past the top `bytes`, on a lower, keeping what
    /// the span segments committed for state take.
    ///
    /// # Safety
    ///
    /// No frame reads the carve given back: the caller has drained every
    /// frame wider than the rung it lowers to.
    pub unsafe fn narrow(&mut self, bytes: u64) -> Result<()> {
        if bytes >= self.carve {
            return Ok(());
        }
        self.carve = bytes;
        #[cfg(target_vendor = "apple")]
        {
            let want = self.top_want() - self.last_start();
            let part = self
                .parts
                .last_mut()
                .expect("a pool has one buffer at least");
            // SAFETY: the caller's contract above.
            unsafe { part.store.unmap_top(want)? };
        }
        // SAFETY: as above: no frame reads the carve.
        unsafe { self.untouch() }
    }

    /// Where the carve starts, in bytes from the last buffer's start (the
    /// coordinates of the span's view).
    fn carve_local(&self) -> u64 {
        self.bytes()
            .saturating_sub(self.carve)
            .saturating_sub(self.last_start())
    }

    /// Maps what a fire touches of the carve: `ranges`, in bytes from the
    /// last buffer's start (the span's view), each inside the carve. A
    /// range past it is refused by name: the runtime keeps state out of the
    /// carve alone. Answers whether a heap was mapped, so the caller hosts
    /// its staged regions again.
    ///
    /// # Errors
    ///
    /// [`Fault::Program`] for a range outside the carve; a heap the system
    /// refuses as [`Elastic::map_top`](crate::device::elastic::Elastic::map_top).
    pub fn touch(&mut self, ranges: &[(u64, u64)]) -> Result<bool> {
        let (carve, end) = (self.carve_local(), self.bytes() - self.last_start());
        if let Some(&(at, len)) = ranges
            .iter()
            .find(|&&(at, len)| len > 0 && (at < carve || at.saturating_add(len) > end))
        {
            return Err(Fault::program(
                "store::pool",
                format!(
                    "a fire touches {len} bytes at {at} of the span's buffer, outside the \
                     carve [{carve}, {end}) the runtime keeps state out of"
                ),
            ));
        }
        #[cfg(target_vendor = "apple")]
        {
            let part = self
                .parts
                .last_mut()
                .expect("a pool has one buffer at least");
            part.store.map_ranges(ranges)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Ok(false)
        }
    }

    /// Whether every one of `ranges`, as [`Pool::touch`] takes them, is
    /// mapped.
    #[must_use]
    pub fn touched(&self, ranges: &[(u64, u64)]) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            self.parts.last().is_some_and(|part| {
                (ranges.iter()).all(|&(at, len)| len == 0 || part.store.mapped_over(at, len))
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            ranges.is_empty()
        }
    }

    /// Gives back every heap the fires mapped in the carve: a rung moved
    /// (its regions lie elsewhere) or lowered, the next fire maps what it
    /// touches afresh.
    ///
    /// # Safety
    ///
    /// No frame reads the carve: the caller has drained every frame.
    pub unsafe fn untouch(&mut self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            let carve = self.carve_local();
            let part = self
                .parts
                .last_mut()
                .expect("a pool has one buffer at least");
            // SAFETY: the caller's contract above.
            unsafe { part.store.unmap_above(carve)? };
        }
        Ok(())
    }

    /// Backs the top `segments` of the span for state the runtime opens
    /// there; fewer than are backed is no change.
    pub fn commit_span(&mut self, segments: u32) -> Result<()> {
        if segments > self.span_segments() {
            return Err(Fault::Ceiling {
                what: "segments of the activation span",
                need: u64::from(segments),
                have: u64::from(self.span_segments()),
            });
        }
        if segments <= self.span {
            return Ok(());
        }
        // Refused, the span stands as it was: a refusal says nothing was
        // backed, and a span counted backed past what is mapped had a later
        // admission take an unmapped chunk as the bottom's.
        let was = self.span;
        self.span = segments;
        self.back_top().inspect_err(|_| self.span = was)
    }

    /// Gives back the span's segments past the top `segments`, down to what
    /// the widest carve still takes.
    ///
    /// # Safety
    ///
    /// No frame reads the chunks given back: the caller has drained every
    /// frame, and the runtime holds no state in them.
    pub unsafe fn release_span(&mut self, segments: u32) -> Result<()> {
        if segments >= self.span {
            return Ok(());
        }
        self.span = segments;
        #[cfg(target_vendor = "apple")]
        {
            let want = self.top_want() - self.last_start();
            let part = self
                .parts
                .last_mut()
                .expect("a pool has one buffer at least");
            // SAFETY: the caller's contract above.
            unsafe { part.store.unmap_top(want)? };
        }
        Ok(())
    }

    /// Backs the span the runtime lends state, from [`Pool::top_want`] to
    /// the carve; the carve is mapped as fires touch it ([`Pool::touch`]).
    /// A heap the system refuses is [`Fault::Refused`], which the runtime
    /// takes as a refused lend, never a fault mid-fire.
    fn back_top(&mut self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            let want = self.top_want() - self.last_start();
            let carve = self.carve_local().max(want);
            let part = self
                .parts
                .last_mut()
                .expect("a pool has one buffer at least");
            part.store
                .map_ranges(&[(want, carve - want)])
                .map_err(|fault| match fault {
                    Fault::Ceiling { .. } => Fault::Refused {
                        bytes: carve - want,
                    },
                    other => other,
                })?;
        }
        Ok(())
    }

    /// The span's committed segments from the top.
    #[must_use]
    pub fn committed_span(&self) -> u32 {
        self.span
    }

    /// The top's bytes, backed or not: the span from the heap seam under
    /// the segment it starts in, which the ledger holds reserved. On a
    /// device, what the top's heaps map at most: the last one reaches the
    /// buffer's tile-rounded end, past the range's last byte, so the range's
    /// bytes alone are short of what the top holds once fully backed (the
    /// ledger's audit then subtracted more held than reserved).
    #[must_use]
    pub fn top_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            if self.act == 0 {
                return 0;
            }
            self.last().store.top_capacity()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            self.bytes() - self.pinned_from()
        }
    }

    /// The bytes of the heaps an unmap gave back whose unmap has yet to
    /// land: the device holds them until it has.
    #[must_use]
    pub fn top_spare_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            self.last().store.spare_held()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// The device bytes the span's backed segments hold.
    #[must_use]
    pub fn top_held_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            self.last().store.top_held()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    #[must_use]
    pub fn growth(&self) -> Growth {
        if self.act > 0 {
            Growth::TwoEnded
        } else {
            Growth::Bottom
        }
    }

    /// The first buffer's view: what a kernel binds a plane in, reaching the
    /// other buffers by [`Pool::deltas`].
    #[must_use]
    pub fn view(&self) -> &Buffer {
        &self.parts[0].view
    }

    /// The pool's whole range.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.chunk_bytes * u64::from(self.total_chunks)
    }

    /// The bytes with memory behind them now.
    #[must_use]
    pub fn committed_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            self.parts.iter().map(|part| part.store.committed()).sum()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// The device bytes behind the pool now: the placement heaps its
    /// committed segments and its top hold.
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            self.parts.iter().map(|part| part.store.held()).sum()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// The most that has had memory behind it at once.
    #[must_use]
    pub fn high_water_bytes(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            self.arena.budget().high_water
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// The physical chunk logical chunk `logical` sits on.
    pub fn physical(&self, logical: u32) -> Result<u32> {
        self.table.physical(logical).ok_or_else(|| Fault::Ceiling {
            what: "chunks of the state pool",
            need: u64::from(logical) + 1,
            have: u64::from(self.total_chunks),
        })
    }

    /// Where logical chunk `logical` starts, in bytes from the range's start.
    pub fn offset(&self, logical: u32) -> Result<u64> {
        Ok(u64::from(self.physical(logical)?) * self.chunk_bytes)
    }

    /// The logical-to-physical table, by logical chunk.
    #[must_use]
    pub fn table(&self) -> &ChunkTable {
        &self.table
    }

    /// Refuses a physical chunk with no memory behind it: one the runtime
    /// has not committed (the bottom's first chunks, or the span's), or one
    /// a heap is not mapped under every byte of. The second is read from
    /// the buffers' own mapping state ([`elastic::Elastic::mapped_over`]),
    /// never inferred from where the seams should be: a kernel that reads
    /// an unmapped tile is not faulted on this driver, it reads silently
    /// wrong bytes.
    pub fn admit(&self, physical: u32) -> Result<()> {
        let have = self.committed_chunks();
        let owned =
            physical < self.total_chunks && (physical < have || physical >= self.top_first());
        if !owned || !self.mapped_under(physical) {
            return Err(Fault::Ceiling {
                what: "committed chunks of the state pool",
                need: u64::from(physical) + 1,
                have: u64::from(have),
            });
        }
        Ok(())
    }

    /// Whether a heap is mapped under every byte of physical chunk
    /// `physical`.
    fn mapped_under(&self, physical: u32) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            let (at, local) = self.locate(u64::from(physical) * self.chunk_bytes);
            self.parts[at].store.mapped_over(local, self.chunk_bytes)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            // No device off Apple: nothing is mapped.
            let _ = physical;
            false
        }
    }

    /// Each buffer's share of the range's first `bytes`.
    #[cfg(target_vendor = "apple")]
    fn shares(&self, bytes: u64) -> Vec<u64> {
        self.parts
            .iter()
            .map(|part| {
                let start = u64::from(part.first) * self.chunk_bytes;
                bytes
                    .saturating_sub(start)
                    .min(u64::from(part.chunks) * self.chunk_bytes)
            })
            .collect()
    }

    /// Backs the first `segments` segments; what is backed already stands,
    /// and fewer than are backed is no change. Newly backed memory is zeroed
    /// before this returns, since a placement heap holds what it last held.
    pub fn commit_segments(&mut self, segments: u32) -> Result<()> {
        let max = self.segments();
        if segments > max {
            return Err(Fault::Ceiling {
                what: "segments of the state pool",
                need: u64::from(segments),
                have: u64::from(max),
            });
        }
        if segments <= self.committed {
            return Ok(());
        }
        #[cfg(target_vendor = "apple")]
        {
            let chunks = self.chunks_of(segments);
            let bytes = u64::from(chunks) * self.chunk_bytes;
            let shares = self.shares(bytes.min(self.pinned_from()));
            let mut targets: Vec<elastic::Target<'_>> = self
                .parts
                .iter_mut()
                .zip(shares)
                .map(|(part, bytes)| elastic::Target {
                    buffer: &mut part.store,
                    bytes,
                })
                .collect();
            let grown = elastic::map_all(&mut targets)?;
            // SAFETY: these chunks are no frame's yet. Defer clearing the seam
            // until all mappings succeed, then fill from the pool's old end.
            unsafe { self.hold_seam(chunks)? };
            let from = u64::from(self.committed_chunks()) * self.chunk_bytes;
            #[cfg(not(feature = "test-slot-fill"))]
            self.zero_admitted(from, bytes - from, &grown)?;
            #[cfg(feature = "test-slot-fill")]
            // SAFETY: only the newly admitted bytes are filled.
            unsafe {
                self.poison(from, bytes - from)?
            };
        }
        self.committed = segments;
        Ok(())
    }

    /// Gives back every segment at and past `segments`.
    ///
    /// # Safety
    ///
    /// No frame reads the chunks given back: the caller has drained every
    /// frame, and the runtime evacuated them first.
    pub unsafe fn release_segments(&mut self, segments: u32) -> Result<()> {
        if segments >= self.committed {
            return Ok(());
        }
        #[cfg(target_vendor = "apple")]
        {
            let chunks = self.chunks_of(segments);
            // SAFETY: the caller's contract above: the chunks given back are
            // no frame's.
            unsafe { self.hold_seam(chunks)? };
            let bytes = (u64::from(chunks) * self.chunk_bytes).min(self.pinned_from());
            let shares = self.shares(bytes);
            let mut targets: Vec<elastic::Target<'_>> = self
                .parts
                .iter_mut()
                .zip(shares)
                .map(|(part, bytes)| elastic::Target {
                    buffer: &mut part.store,
                    bytes,
                })
                .collect();
            // SAFETY: the caller's contract above.
            unsafe { elastic::shrink_all(&mut targets)? };
        }
        self.committed = segments;
        Ok(())
    }

    /// Copies `bytes` from byte `from` of the range to byte `to` in
    /// `frame`; neither side crosses a chunk, so neither crosses a buffer.
    pub fn copy(&self, frame: &mut Frame, from: u64, to: u64, bytes: u64) -> Result<()> {
        let (src, src_at) = self.view_at(from);
        let (dst, dst_at) = self.view_at(to);
        frame.copy_span(src, src_at, dst, dst_at, bytes)
    }

    /// Copies each moved chunk onto its new physical chunk in `frame`, then
    /// takes the moves into the table: the caller commits `frame` before any
    /// later fire is encoded, so the copies land first.
    pub fn evacuate(&mut self, frame: &mut Frame, evacuation: &Evacuation) -> Result<()> {
        let mut table = self.table.clone();
        table.apply(evacuation).map_err(|why| Fault::Program {
            at: "store::pool::evacuate",
            why: why.to_string(),
        })?;
        for &(logical, physical) in &evacuation.moves {
            let from = self.physical(logical)?;
            self.admit(from)?;
            self.admit(physical)?;
            if from == physical {
                continue;
            }
            self.copy(
                frame,
                u64::from(from) * self.chunk_bytes,
                u64::from(physical) * self.chunk_bytes,
                self.chunk_bytes,
            )?;
        }
        self.table = table;
        Ok(())
    }

    /// Takes back an evacuation whose copies landed ([`Self::evacuate`]):
    /// each moved chunk copied, in `frame`, from where it lies now back to
    /// where `before` (the table before it) put it, and the table restored.
    /// A move's source lay free from the evacuation until now (nothing is
    /// handed out while the verb runs), so the copies back land on bytes no
    /// one else holds.
    pub fn evacuate_back(
        &mut self,
        frame: &mut Frame,
        evacuation: &Evacuation,
        before: ChunkTable,
    ) -> Result<()> {
        for &(logical, _) in &evacuation.moves {
            let now = self.physical(logical)?;
            let was = before.physical(logical).ok_or_else(|| Fault::Ceiling {
                what: "chunks of the state pool",
                need: u64::from(logical) + 1,
                have: u64::from(self.total_chunks),
            })?;
            if now == was {
                continue;
            }
            self.copy(
                frame,
                u64::from(now) * self.chunk_bytes,
                u64::from(was) * self.chunk_bytes,
                self.chunk_bytes,
            )?;
        }
        self.table = before;
        Ok(())
    }

    /// The host address of physical chunk `physical`'s bytes, valid until
    /// the segment holding it is given back; the caller writes through it
    /// only where no frame in flight reads them.
    pub fn chunk_host(&self, physical: u32) -> Result<std::ptr::NonNull<u8>> {
        self.admit(physical)?;
        let (at, local) = self.locate(u64::from(physical) * self.chunk_bytes);
        #[cfg(target_vendor = "apple")]
        {
            self.parts[at].store.host_span(local, self.chunk_bytes)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            self.parts[at].view.host_span(local, self.chunk_bytes)
        }
    }

    /// Walks `len` bytes at byte `offset` of the range a buffer at a time,
    /// handing `piece` the buffer, the offset in it, how far into the walk
    /// and how many bytes.
    fn walk(
        &self,
        offset: u64,
        len: u64,
        mut piece: impl FnMut(&Part, u64, u64, u64) -> Result<()>,
    ) -> Result<()> {
        let mut done = 0;
        while done < len {
            let (at, local) = self.locate(offset + done);
            let part = &self.parts[at];
            let take = (len - done).min(u64::from(part.chunks) * self.chunk_bytes - local);
            piece(part, local, done, take)?;
            done += take;
        }
        Ok(())
    }

    /// Test builds (`test-slot-fill`): `len` bytes from `offset` of the
    /// range set to 0xFF on the host, NaN in every float width
    /// ([`super::super::device::elastic`]'s `poison`).
    ///
    /// # Safety
    ///
    /// No frame in flight reads or writes these bytes, and none committed
    /// after this call reads them expecting what they held.
    #[cfg(feature = "test-slot-fill")]
    pub unsafe fn poison(&self, offset: u64, len: u64) -> Result<()> {
        self.walk(offset, len, |part, local, _, take| {
            #[cfg(target_vendor = "apple")]
            {
                // SAFETY: the caller's contract.
                unsafe { part.store.poison(local, take) }
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = (part, local, take);
                Err(Fault::Deviceless)
            }
        })
    }

    /// `len` bytes from `offset` of the range as host runs `(from, len,
    /// address)`, `from` counted from `offset`: one per heap they cross,
    /// valid while those heaps stay mapped; the caller writes through them
    /// only where no frame in flight reads them.
    pub fn host_runs(
        &self,
        offset: u64,
        len: u64,
    ) -> Result<Vec<(u64, u64, std::ptr::NonNull<u8>)>> {
        let mut runs = Vec::new();
        self.walk(offset, len, |part, local, done, take| {
            #[cfg(target_vendor = "apple")]
            {
                let mut piece = 0;
                while piece < take {
                    let here = local + piece;
                    let run = (take - piece).min(elastic::CHUNK - here % elastic::CHUNK);
                    runs.push((done + piece, run, part.store.host_span(here, run)?));
                    piece += run;
                }
                Ok(())
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = (part, local, done, take, &mut runs);
                Err(Fault::Deviceless)
            }
        })?;
        Ok(runs)
    }

    /// As [`Pool::host_runs`], the runs a heap is mapped under alone: a
    /// staged region of the carve, whose heaps a fire maps as it touches
    /// them ([`Pool::touch`]), hosts what is mapped of it.
    pub fn mapped_runs(
        &self,
        offset: u64,
        len: u64,
    ) -> Result<Vec<(u64, u64, std::ptr::NonNull<u8>)>> {
        let mut runs = Vec::new();
        self.walk(offset, len, |part, local, done, take| {
            #[cfg(target_vendor = "apple")]
            {
                let mut piece = 0;
                while piece < take {
                    let here = local + piece;
                    let run = (take - piece).min(elastic::CHUNK - here % elastic::CHUNK);
                    if part.store.mapped_over(here, run) {
                        runs.push((done + piece, run, part.store.host_span(here, run)?));
                    }
                    piece += run;
                }
                Ok(())
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = (part, local, done, take, &mut runs);
                Err(Fault::Deviceless)
            }
        })?;
        Ok(runs)
    }

    /// `into.len()` bytes from `offset`, read on the host.
    pub fn read(&self, offset: u64, into: &mut [u8]) -> Result<()> {
        self.walk(offset, into.len() as u64, |part, local, done, take| {
            let into = &mut into[done as usize..(done + take) as usize];
            #[cfg(target_vendor = "apple")]
            {
                part.store.read_into(local, into)
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                part.view.read(local, into)
            }
        })
    }

    /// Writes `from` at `offset` on the host. The caller has drained every
    /// frame that touches these bytes.
    pub fn write(&mut self, offset: u64, from: &[u8]) -> Result<()> {
        self.walk(offset, from.len() as u64, |part, local, done, take| {
            let from = &from[done as usize..(done + take) as usize];
            #[cfg(target_vendor = "apple")]
            {
                // SAFETY: the caller's contract, restated on every host write.
                unsafe { part.store.write_from(local, from) }
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = (part, local, from);
                Err(Fault::Deviceless)
            }
        })
    }

    /// Zeroes `len` bytes at `offset` on the host; as [`Pool::write`].
    /// `len` bytes from `offset` of the range zeroed on the device, in
    /// `frame`: in queue order behind every frame committed before it, so no
    /// frame in flight is waited on.
    pub fn zero_in(
        &self,
        frame: &mut crate::device::ctx::Frame,
        offset: u64,
        len: u64,
    ) -> Result<()> {
        self.walk(offset, len, |part, local, _, take| {
            frame.fill_zero(part.view.slab(), local, take)
        })
    }

    /// Zeroes the `len` bytes from `offset` a commit admits, but for what
    /// its growth (`grown`, a part's each) mapped onto heap bytes never
    /// mapped before ([`elastic::Grown::fresh`]), which read zero already.
    /// What the growth did not map (the seam's heap, bytes mapped before)
    /// is zeroed, as it may hold what its last owner wrote.
    #[cfg(target_vendor = "apple")]
    fn zero_admitted(
        &mut self,
        offset: u64,
        len: u64,
        grown: &[Option<elastic::Grown>],
    ) -> Result<()> {
        let mut fresh: Vec<(u64, u64)> = self
            .parts
            .iter()
            .zip(grown)
            .flat_map(|(part, grown)| {
                let start = u64::from(part.first) * self.chunk_bytes;
                // A growth maps whole tiles, so its last may pass the
                // part's chunks: what lies past them is no chunk's.
                let end = u64::from(part.chunks) * self.chunk_bytes;
                grown
                    .iter()
                    .flat_map(|grown| &grown.fresh)
                    .map(move |&(at, bytes)| (start + at, bytes.min(end.saturating_sub(at))))
            })
            .collect();
        fresh.sort_unstable();
        let seam = self.pinned_from();
        debug_assert!(
            fresh.iter().all(|&(at, bytes)| at + bytes <= seam),
            "a growth's fresh runs {fresh:?} reach the seam at {seam}"
        );
        let end = offset + len;
        let mut from = offset;
        for (at, bytes) in fresh.into_iter().chain([(end, 0)]) {
            let (at, to) = (at.clamp(from, end), (at + bytes).min(end));
            if at > from {
                self.zero(from, at - from)?;
            }
            from = from.max(to);
        }
        Ok(())
    }

    pub fn zero(&mut self, offset: u64, len: u64) -> Result<()> {
        self.walk(offset, len, |part, local, _, take| {
            #[cfg(target_vendor = "apple")]
            {
                // SAFETY: as `write`.
                unsafe { part.store.zero(local, take) }
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = (part, local, take);
                Err(Fault::Deviceless)
            }
        })
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::{Pool, elastic};
    use crate::device::Context;

    const CHUNK: u64 = 16 << 20;

    /// State and the carve never meet: with the span's segment lent to
    /// state, a chunk the carve backs (where a fire lays its activation and
    /// its guests' tables and scratch) is refused by name for state, every
    /// chunk under the carve's bottom is not, and a narrowed carve gives its
    /// chunks back to state.
    #[test]
    fn a_state_chunk_inside_the_carve_is_refused_by_name() {
        let device = Context::bind().expect("a device");
        let mut pool = Pool::reserve(&device, CHUNK, 12, 4, 3, u64::MAX).expect("a pool");
        pool.commit_span(1)
            .expect("the span's segment, lent to state");
        for chunk in 0..12 {
            pool.clear_of_carve(chunk, chunk).expect("no carve backed");
        }
        // A carve a byte past one chunk takes the top two.
        pool.cover(CHUNK + 1).expect("a carve");
        for chunk in 0..10 {
            pool.clear_of_carve(chunk, chunk)
                .expect("under the carve's bottom");
        }
        for chunk in [10, 11] {
            let refused = pool
                .clear_of_carve(chunk, chunk)
                .expect_err("inside the carve");
            assert!(
                matches!(refused, crate::error::Fault::UnderCarve { physical, .. } if physical == chunk),
                "named: {refused}"
            );
        }
        // A logical chunk is judged where it lies.
        assert!(pool.clear_of_carve(3, 11).is_err());
        pool.clear_of_carve(11, 3).expect("placed under the carve");
        // SAFETY: nothing ran on this pool.
        unsafe { pool.narrow(1) }.expect("the rung lowers");
        pool.clear_of_carve(10, 10)
            .expect("the narrowed carve gave it back");
        assert!(pool.clear_of_carve(11, 11).is_err());
    }

    /// Committed bottom chunks past the top's heap seam lie in the top's
    /// lowest heap, which the bottom never maps itself: that heap stays
    /// mapped for them through any unmap of the top (a lowered rung, a
    /// released span), so their bytes still read back, as a slot file's
    /// copy reads them, and a chunk newly committed there is cleared. An
    /// unmap gave that heap back before, under live state: the copy was
    /// refused ("mapped bytes of an elastic buffer's top") and a fire
    /// reading it read a tile with no memory behind it.
    #[test]
    fn a_committed_chunk_past_the_seam_outlives_the_tops_unmap() {
        let device = Context::bind().expect("a device");
        // Chunks of 12 MiB, segments of 3, the top 2 the span: the span's
        // segment starts at chunk 6 (72 MiB), the top's heap seam is at
        // 64 MiB, so chunk 5 straddles it and its upper 8 MiB lie in the
        // top's lowest heap.
        let small = 12 << 20;
        let mut pool = Pool::reserve(&device, small, 10, 3, 2, u64::MAX).expect("a pool");
        assert_eq!(pool.top_first(), 6);
        assert_eq!(pool.pinned_from(), 64 << 20);
        // A carve of the whole span backs the top down to the seam.
        let span = pool.bytes() - pool.pinned_from();
        pool.cover(span).expect("the widest carve");
        pool.commit_segments(2).expect("the bottom to the span");
        assert_eq!(pool.committed_chunks(), 6);
        let mut seen = [7u8; 64];
        pool.read(5 * small + (6 << 20), &mut seen)
            .expect("a chunk newly committed past the seam");
        assert_eq!(seen, [FRESH_FILL; 64]);
        let (across, past) = (5 * small + (4 << 20) - 32, 5 * small + (6 << 20));
        pool.write(across, &[6u8; 64]).expect("across the seam");
        pool.write(past, &[8u8; 64]).expect("past the seam");
        // The rung lowers: the carve's heaps go back, the bottom's stays.
        // SAFETY: nothing ran on this pool.
        unsafe { pool.narrow(small) }.expect("the rung lowers");
        assert!(pool.admit(6).is_err(), "the span's own chunks went back");
        pool.admit(5)
            .expect("chunk 5 is the bottom's, still backed");
        pool.read(across, &mut seen)
            .expect("the host copy reads it");
        assert_eq!(seen, [6u8; 64]);
        pool.read(past, &mut seen).expect("the host copy reads it");
        assert_eq!(seen, [8u8; 64]);
        // SAFETY: nothing ran on this pool.
        unsafe { pool.release_span(0) }.expect("no span for state");
        pool.read(past, &mut seen).expect("still backed");
        assert_eq!(seen, [8u8; 64]);
        // The bottom shrinks under the seam: the held heap goes back with
        // it, past what the carve keeps.
        let held = pool.held_bytes();
        // SAFETY: nothing ran on this pool.
        unsafe { pool.release_segments(1) }.expect("the bottom shrinks");
        assert!(pool.admit(5).is_err(), "chunk 5 is no one's now");
        assert!(pool.held_bytes() < held, "and its heaps went back");
        pool.commit_segments(2).expect("the bottom again");
        pool.read(past, &mut seen).expect("backed again");
        assert_eq!(seen, [FRESH_FILL; 64]);
    }

    /// A carve past the activation span is refused by name and backs
    /// nothing; one of the whole span is backed.
    #[test]
    fn a_carve_past_the_span_is_refused_by_name() {
        let device = Context::bind().expect("a device");
        // 12 chunks, segments of 4, the top 3 the span: its segment's 4.
        let mut pool = Pool::reserve(&device, CHUNK, 12, 4, 3, u64::MAX).expect("a pool");
        let span = pool.bytes() - pool.pinned_from();
        pool.cover(CHUNK).expect("a carve under the span");
        let why = pool
            .cover(span + 1)
            .expect_err("a carve past the span is refused")
            .to_string();
        assert!(
            why.contains("activation span") && why.contains(&span.to_string()),
            "the refusal names the span and its bytes: {why}"
        );
        assert_eq!(pool.covered(), CHUNK, "the refused carve backs nothing");
        pool.cover(span).expect("the whole span is a carve");
        assert_eq!(pool.covered(), span);
    }

    #[cfg(not(feature = "test-slot-fill"))]
    const FRESH_FILL: u8 = 0;
    #[cfg(feature = "test-slot-fill")]
    const FRESH_FILL: u8 = 0xff;

    /// A commit clears on the host what its heaps held before, and never
    /// the heap bytes it maps for the first time: a placement heap is made
    /// zeroed. Chunks of a quarter heap, so a segment given back leaves its
    /// heap mapped in part and a commit maps it again.
    #[test]
    fn a_commit_clears_what_its_heaps_held_and_not_what_they_never_mapped() {
        const QUARTER: u64 = elastic::CHUNK / 4;
        let device = Context::bind().expect("a device");
        let mut pool = Pool::reserve(&device, QUARTER, 16, 1, 0, 16 * QUARTER).expect("a pool");
        let cleared = || elastic::HOST_CLEARED.with(std::cell::Cell::get);
        let at = cleared();
        pool.commit_segments(3).unwrap();
        assert_eq!(
            cleared() - at,
            0,
            "three fresh quarters clear nothing on the host"
        );
        let mut byte = [0xffu8];
        for chunk in 0..3 {
            pool.read(chunk * QUARTER, &mut byte).unwrap();
            assert_eq!(byte[0], 0, "fresh chunk {chunk} reads zero");
            pool.write(chunk * QUARTER + QUARTER - 1, &[0xa5]).unwrap();
        }
        // SAFETY: no frame holds the pool.
        unsafe { pool.release_segments(1).unwrap() };
        let at = cleared();
        pool.commit_segments(4).unwrap();
        let cleared = cleared() - at;
        for chunk in 1..4 {
            pool.read(chunk * QUARTER + QUARTER - 1, &mut byte).unwrap();
            assert_eq!(byte[0], 0, "chunk {chunk} reads zero once admitted again");
        }
        assert_eq!(
            cleared,
            2 * QUARTER,
            "the two quarters the heap held before are cleared, the fresh fourth is not"
        );
        pool.read(QUARTER - 1, &mut byte).unwrap();
        assert_eq!(byte[0], 0xa5, "the chunk kept keeps what it held");
    }

    #[test]
    fn a_smaller_commit_clears_only_the_newly_admitted_bytes() {
        let device = Context::bind().expect("a device");
        let mut pool = Pool::reserve(&device, CHUNK, 4, 1, 0, 2 * CHUNK).expect("a pool");
        pool.commit_segments(1).unwrap();
        elastic::map_all(&mut [elastic::Target {
            buffer: &mut pool.parts[1].store,
            bytes: 2 * CHUNK,
        }])
        .unwrap();
        for chunk in [0, 2, 3] {
            pool.write(chunk * CHUNK, &[0xa5]).unwrap();
        }
        pool.commit_segments(3).unwrap();
        let mut byte = [0];
        for (chunk, expected) in [(2, FRESH_FILL), (0, 0xa5), (3, 0xa5)] {
            pool.read(chunk * CHUNK, &mut byte).unwrap();
            assert_eq!(byte[0], expected, "chunk {chunk}");
        }
    }
}
