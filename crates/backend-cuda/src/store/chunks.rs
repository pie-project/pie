//! The state pool's chunks on the device: one address range
//! ([`Range`]), the table that places each logical chunk on a physical one,
//! and the ids the paged kernels read slots by.
//!
//! A lane names slots by slot ref (`logical chunk * slots a chunk + index`).
//! A lane that names no refs names page ids, and [`Seating`] seats each on a
//! slot the first time it is named: the lowest free chunk opened for its
//! shape, as the runtime's pool does.

use engine::chunk::{ChunkTable, Evacuation};

use crate::device::elastic::{Commit, PhysicalPool, Range};
use crate::error::{Fault, Result};
use crate::store::layout::{Kind, Layout, SlotShape};

const UNSEATED: u32 = u32::MAX;

/// Today's page ids of one shape, each seated on a slot ref as it is first
/// named.
#[derive(Debug, Default)]
struct Seating {
    refs: Vec<u32>,
    /// The chunk being filled and the next free index in it.
    open: Option<(u32, u32)>,
}

/// An evacuation prepared ([`Chunks::prepare_evacuation`]): its copies and
/// the table after.
pub struct Evacuated {
    table: ChunkTable,
    spans: Vec<(u64, u64, usize)>,
}

#[derive(Debug)]
pub struct Chunks {
    range: Range,
    layout: Layout,
    /// The chunks state may take: the pool's but the activation's.
    total: u32,
    /// The chunks under the range's end a fire's activation takes.
    act: u32,
    /// The bytes of them asked for: a run laid past these starts in what
    /// the last chunk has left ([`Chunks::widen_activation`]).
    act_asked: u64,
    table: ChunkTable,
    seated: [Seating; Kind::COUNT],
    /// The lowest chunk no shape has opened; chunk 0 is the null chunk.
    next: u32,
    null_zeroed: bool,
    /// The stand-in page holds NaN ([`Chunks::stand_in`]).
    junked: bool,
    /// Lanes name slot refs: nothing is seated here any more.
    refs: bool,
    /// The chunks the runtime named weight slots in: no page is seated in
    /// one ([`Chunks::keep_clear`]).
    weights: std::collections::BTreeSet<u32>,
    /// The chunks of the range the runtime never names, what it was
    /// reserved for past what the card came to back ([`Chunks::state_fitted`]):
    /// from `skip.0`, `skip.1` of them.
    skip: (u32, u32),
    /// The chunks a run of adjacent chunks may lie across, whole segments:
    /// one, but where a guest's largest item needs more ([`Chunks::keep_runs`]).
    block: u32,
}

/// What a run laid in the activation's span past its arenas starts at a
/// multiple of: a device page of any backend.
const RUN_ALIGN: u64 = 1 << 16;

impl Chunks {
    /// Reserves `total` chunks of addresses for state and, above them, the
    /// chunks `act_bytes` of activation take; nothing is backed yet.
    pub fn reserve(
        pool: &PhysicalPool,
        layout: Layout,
        total: u32,
        act_bytes: u64,
    ) -> Result<Chunks> {
        let act = u32::try_from(act_bytes.div_ceil(layout.chunk_bytes.max(1))).unwrap_or(u32::MAX);
        // A flat range (no device memory mapped on demand: ROCm) is one
        // allocation of every chunk at once, so it can hold no more chunks
        // than the pool's ceiling backs; a mapped range only reserves
        // addresses, and the fit decides how many chunks are ever backed.
        let total = if crate::device::elastic::mapped_on_demand() {
            total
        } else {
            total.min(Chunks::ceiling(pool, &layout, act))
        };
        let total = total.max(1);
        let bytes = (u64::from(total) + u64::from(act)) * layout.chunk_bytes;
        let segment = u64::from(layout.segment_chunks) * layout.chunk_bytes;
        Ok(Chunks {
            block: layout.segment_chunks.max(1),
            range: Range::reserve(pool, bytes, segment, "bytes of the state pool")?,
            layout,
            total,
            act,
            act_asked: act_bytes,
            table: ChunkTable::identity(total.saturating_add(act)),
            seated: Default::default(),
            next: 1,
            null_zeroed: false,
            junked: false,
            refs: false,
            weights: std::collections::BTreeSet::new(),
            skip: (total, 0),
        })
    }

    /// Has the pool lay runs of `chunks` adjacent chunks: they lie across as
    /// many whole segments as hold one, the range being one stretch of
    /// addresses but where the pool parts, which it does no lower
    /// ([`Chunks::parting`]). Asked before the pool is fitted.
    pub fn keep_runs(&mut self, chunks: u32) {
        let segment = self.layout.segment_chunks.max(1);
        self.block = chunks.max(1).div_ceil(segment).saturating_mul(segment);
    }

    /// The chunks a run may lie across ([`Chunks::keep_runs`]).
    #[must_use]
    pub fn run_chunks(&self) -> u32 {
        self.block
    }

    /// The chunks the pool's ceiling backs beside an activation of `act`
    /// chunks: the most a range of this layout can ever hold.
    #[must_use]
    pub fn ceiling(pool: &PhysicalPool, layout: &Layout, act: u32) -> u32 {
        let backed =
            pool.hard_pages().saturating_mul(pool.page_bytes()) / layout.chunk_bytes.max(1);
        u32::try_from(backed)
            .unwrap_or(u32::MAX)
            .saturating_sub(act)
    }

    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    #[must_use]
    pub fn base(&self) -> u64 {
        self.range.base()
    }

    #[must_use]
    pub fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.range.bytes()
    }

    /// The bytes the committed segments back; the activation's are apart.
    #[must_use]
    pub fn committed_bytes(&self) -> u64 {
        self.range.segment_bytes_committed()
    }

    /// Every byte the range has backed: its committed segments and held
    /// spans, or, a flat range once allocated, all of it.
    #[must_use]
    pub fn backed_bytes(&self) -> u64 {
        self.range.committed_bytes()
    }

    /// The unit the range is backed in.
    #[must_use]
    pub fn map_unit(&self) -> u64 {
        self.range.map_unit()
    }

    /// The chunks a fire's activation takes, under the range's end.
    #[must_use]
    pub fn act_chunks(&self) -> u32 {
        self.act
    }

    /// The bytes of the activation's span under the range's end.
    #[must_use]
    pub fn activation_bytes(&self) -> u64 {
        u64::from(self.act) * self.layout.chunk_bytes
    }

    /// The bytes of the activation's span not yet held backed: what a
    /// fire's activation will still take beside the state's chunks. None on
    /// a flat range once allocated: its one allocation backs the whole span,
    /// held or not, so no byte of it is free for the cache rows.
    #[must_use]
    pub fn activation_unheld_bytes(&self) -> u64 {
        if !crate::device::elastic::mapped_on_demand() && self.range.committed_bytes() > 0 {
            return 0;
        }
        let chunk = self.layout.chunk_bytes;
        (u64::from(self.act) * chunk).saturating_sub(self.range.held(u64::from(self.total) * chunk))
    }

    /// What backing the activation's span still takes of the card: on a
    /// range mapped on demand, its bytes in no backed unit
    /// ([`Range::unbacked_in`]), since a span held off a unit's edge backs
    /// the rest of its units too, which no later hold takes of the card
    /// again; else [`Chunks::activation_unheld_bytes`].
    #[must_use]
    pub fn activation_unbacked_bytes(&self) -> u64 {
        if !crate::device::elastic::mapped_on_demand() {
            return self.activation_unheld_bytes();
        }
        let chunk = self.layout.chunk_bytes;
        self.range
            .unbacked_in(u64::from(self.total) * chunk, u64::from(self.act) * chunk)
    }

    /// The bytes of the activation's span held backed, wherever in it: the
    /// arena's prefix, the carves laid at its end, the workspaces and the
    /// staged runs.
    #[must_use]
    pub fn activation_held_bytes(&self) -> u64 {
        self.range
            .held_past(u64::from(self.total) * self.layout.chunk_bytes)
            .min(self.activation_bytes())
    }

    /// The range's chunks under the state's end, and how many of the
    /// state's last chunks lie in one run under it.
    fn under_state(&self) -> (u32, u32) {
        let stated = self.stated();
        if self.skip.0 < stated {
            (self.total, stated - self.skip.0)
        } else {
            (stated, stated)
        }
    }

    /// Where a fire's activation starts: the range's end less its chunks.
    #[must_use]
    pub fn activation_base(&self) -> u64 {
        self.range.base() + u64::from(self.total) * self.layout.chunk_bytes
    }

    /// Backs the first `bytes` of the activation's span, and keeps them
    /// backed; `beside` the pool's budget where it refuses them.
    pub fn hold_activation(
        &mut self,
        pool: &mut PhysicalPool,
        bytes: u64,
        beside: bool,
    ) -> Result<Commit> {
        let from = u64::from(self.total) * self.layout.chunk_bytes;
        let room = u64::from(self.act) * self.layout.chunk_bytes;
        if bytes > room {
            return Err(Fault::Ceiling {
                what: "bytes of activation under the state pool's end",
                need: bytes,
                have: room,
            });
        }
        // (`unwritten-nan` fills the span as the range backs it.)
        self.range.hold(pool, from, bytes, beside)
    }

    /// Backs `bytes` of the activation's span from `offset` into it, and
    /// keeps them backed: where a carve laid at the span's top starts.
    pub fn hold_activation_at(
        &mut self,
        pool: &mut PhysicalPool,
        offset: u64,
        bytes: u64,
        beside: bool,
    ) -> Result<Commit> {
        let from = u64::from(self.total) * self.layout.chunk_bytes;
        let room = u64::from(self.act) * self.layout.chunk_bytes;
        if offset.saturating_add(bytes) > room {
            return Err(Fault::Ceiling {
                what: "bytes of activation under the state pool's end",
                need: offset.saturating_add(bytes),
                have: room,
            });
        }
        self.range.hold(pool, from + offset, bytes, beside)
    }

    /// Backs the state's chunks of the segment the runtime's activation
    /// span starts in, and keeps them backed: the runtime counts that
    /// segment committed from the load and opens state below the activation
    /// inside it. The runtime's span starts where its state chunks end
    /// ([`Chunks::stated`]).
    pub fn hold_boundary(&mut self, pool: &mut PhysicalPool) -> Result<Commit> {
        // A size-only walk backs nothing, and zeroes no null chunk it would
        // then count zeroed (`crate::sizing`).
        if crate::sizing::active() {
            return Ok(Commit::Committed);
        }
        let chunk = self.layout.chunk_bytes;
        let start = self.stated();
        let segment = self.layout.segment_chunks.max(1);
        let first = start / segment * segment;
        if first >= start {
            return Ok(Commit::Committed);
        }
        // The boundary's chunks lie in one run: the pool parts at a whole
        // segment at or under them, or past them all.
        let outcome = self.range.hold(
            pool,
            u64::from(self.at(first)) * chunk,
            u64::from(start - first) * chunk,
            false,
        )?;
        if outcome == Commit::Committed && first == 0 && !self.null_zeroed {
            crate::device::zero_span(
                self.range.span(0, chunk)?,
                usize::try_from(chunk).unwrap_or(0),
            )?;
            self.null_zeroed = true;
        }
        Ok(outcome)
    }

    /// The bytes [`Chunks::hold_boundary`] backs of a pool stated whole
    /// past its first `fitted` chunks: the state's chunks of the segment
    /// the activation starts in that lie past them and are not backed yet.
    #[must_use]
    pub fn boundary_unbacked_bytes(&self, fitted: u32) -> u64 {
        let segment = self.layout.segment_chunks.max(1);
        let first = (self.total / segment * segment).max(fitted);
        let unbacked = (first..self.total).filter(|&at| !self.backed(at)).count();
        u64::try_from(unbacked).unwrap_or(u64::MAX) * self.layout.chunk_bytes
    }

    /// Holds the state's segments to the pool's first `chunks` chunks: what
    /// the fit left the cache rows of a range reserved for more.
    pub fn limit(&mut self, chunks: u32) {
        self.range
            .limit(u64::from(chunks) * self.layout.chunk_bytes);
    }

    /// The chunk a pool of `fitted` chunks parts at ([`Chunks::state_fitted`]):
    /// the first whole block of segments a run lies across past the null chunk and every chunk the
    /// load seated weights in, which stay where they lie; `fitted` itself
    /// where that leaves no chunk above it, or the pool is to lie in one
    /// run from its base (`contiguous`: another worker reads it in place).
    #[must_use]
    pub fn parting(&self, fitted: u32, contiguous: bool) -> u32 {
        let fitted = fitted.min(self.total);
        if contiguous || fitted == self.total {
            return fitted;
        }
        self.kept().min(fitted)
    }

    /// The chunks that stay where they lie whatever the pool comes to hold,
    /// in whole blocks of the segments a run lies across: the null chunk's
    /// and those the load seated weights in.
    fn kept(&self) -> u32 {
        let kept = self.weights.last().map_or(1, |last| last + 1);
        kept.div_ceil(self.block).saturating_mul(self.block)
    }

    /// Gives back the segments past where the pool parts whatever it comes
    /// to hold ([`Chunks::parting`]): what the load's own fires seated
    /// there is read by nothing, and the chunks from there on are placed
    /// under the activation ([`Chunks::state_fitted`]).
    pub fn clear_past_parting(&mut self, pool: &mut PhysicalPool, contiguous: bool) -> Result<()> {
        if contiguous || self.skip.1 > 0 {
            return Ok(());
        }
        let segment = self.layout.segment_chunks.max(1);
        self.range.release_segments(pool, self.kept() / segment)
    }

    /// States the pool to the runtime as the `fitted` chunks the card
    /// backs, of a range reserved for more, with the activation's right
    /// above them. The range's base and the activation's span stay where
    /// they lie (a body recorded over them names both), so the chunks the
    /// range holds past `fitted` are skipped in its middle: the pool's
    /// chunks up to where it parts ([`Chunks::parting`]) lie from the
    /// base, the rest in one run that ends where the activation starts.
    /// The runtime's chunk `fitted + i` is the activation's chunk `i`, so
    /// what a smaller rung lends and the state's last chunks are one span.
    /// The skipped chunks lie under no chunk id the runtime names, and are
    /// never backed. Where the pool is `contiguous`, or too small to part,
    /// the skipped chunks are those right under the activation.
    pub fn state_fitted(&mut self, fitted: u32, contiguous: bool) -> Result<()> {
        let fitted = fitted.min(self.total);
        if self.skip.1 > 0 && self.stated() == fitted {
            return Ok(());
        }
        let parting = self.parting(fitted, contiguous);
        let chunk = self.layout.chunk_bytes;
        if parting < fitted {
            self.range.part(
                u64::from(parting) * chunk,
                u64::from(self.total - fitted) * chunk,
            )?;
        }
        self.skip = (parting, self.total - fitted);
        self.range.limit(u64::from(fitted) * chunk);
        Ok(())
    }

    /// Whether the pool's chunks lie in one run from the range's base: none
    /// skipped under any of them.
    #[must_use]
    pub fn in_one_run(&self) -> bool {
        self.skip.0 >= self.stated()
    }

    /// Whether the state's chunks end where the activation starts: only
    /// then is what a smaller rung lends one span with them.
    #[must_use]
    pub fn state_meets_activation(&self) -> bool {
        self.under_state().0 == self.total
    }

    /// The state chunks the runtime counts: the range's but those skipped
    /// ([`Chunks::state_fitted`]).
    #[must_use]
    pub fn stated(&self) -> u32 {
        self.total - self.skip.1
    }

    /// Where the runtime's physical chunk `physical` lies in the range: the
    /// same chunk under where the pool parts, past the skipped chunks from
    /// there.
    #[must_use]
    fn at(&self, physical: u32) -> u32 {
        if physical >= self.skip.0 {
            physical.saturating_add(self.skip.1)
        } else {
            physical
        }
    }

    /// Whether the range's chunk `chunk` is backed: in a committed segment,
    /// or in a span held backed.
    #[must_use]
    pub fn backed(&self, chunk: u32) -> bool {
        self.range
            .span(
                u64::from(chunk) * self.layout.chunk_bytes,
                self.layout.chunk_bytes,
            )
            .is_ok()
    }

    /// The chunks a flat range's standing allocation holds.
    fn room_chunks(&self) -> u64 {
        self.range.bytes() / self.layout.chunk_bytes.max(1)
    }

    /// Lays a flat range's chunks out anew inside its standing allocation:
    /// `total` of state and `act` (asked `act_bytes`) of activation above
    /// them, as a fresh reservation would, the activation's span held again
    /// where it then lies.
    fn relay(
        &mut self,
        pool: &mut PhysicalPool,
        total: u32,
        act: u32,
        act_bytes: u64,
        held: u64,
    ) -> Result<()> {
        self.range.unhold();
        self.total = total.max(1);
        self.act = act;
        self.act_asked = act_bytes;
        self.table = ChunkTable::identity(self.total.saturating_add(act));
        self.seated = Default::default();
        self.next = 1;
        self.null_zeroed = false;
        self.refs = false;
        self.weights = std::collections::BTreeSet::new();
        self.skip = (self.total, 0);
        if held > 0 {
            match self.hold_activation(pool, held, true)? {
                Commit::Committed => {}
                _ => {
                    return Err(Fault::program(
                        "store::chunks",
                        "the activation's span was refused the room it held",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Reserves the range anew for `total` chunks of state, before any
    /// segment is backed: the activation's span is backed again where it
    /// then lies.
    pub fn reshape(&mut self, pool: &mut PhysicalPool, total: u32) -> Result<()> {
        if !self.fresh() {
            return Err(Fault::program(
                "store::chunks",
                "the state pool reshaped under committed chunks",
            ));
        }
        let held = self
            .range
            .held(u64::from(self.total) * self.layout.chunk_bytes);
        let act_bytes = u64::from(self.act) * self.layout.chunk_bytes;
        // A flat range is allocated once, here at the fit, and laid out
        // anew inside that allocation by every fit after that fits in it;
        // only a fit that needs more (a measuring load's, past the least
        // range it armed over) allocates it again.
        if self.range.flat_allocated()
            && u64::from(total) + u64::from(self.act) <= self.room_chunks()
        {
            return self.relay(pool, total, self.act, self.act_asked, held);
        }
        self.range.release_all(pool);
        let mut fresh = Chunks::reserve(pool, self.layout.clone(), total, act_bytes)?;
        fresh.block = self.block;
        fresh.range.undefer();
        if held > 0 {
            match fresh.hold_activation(pool, held, true)? {
                Commit::Committed => {}
                _ => {
                    return Err(Fault::program(
                        "store::chunks",
                        "the activation's span was refused the room it held",
                    ));
                }
            }
        }
        *self = fresh;
        Ok(())
    }

    /// Reserves the range anew with `bytes` more of activation above what
    /// it was asked: what a load learns its fires take beside their arena
    /// (the kernels' workspaces) once it has walked them. Only while no
    /// segment is backed; the activation it held is laid again. Returns
    /// where the run starts in the span: in what its last chunk had left,
    /// so a run takes whole chunks only past that.
    pub fn widen_activation(&mut self, pool: &mut PhysicalPool, bytes: u64) -> Result<u64> {
        if !self.fresh() {
            return Err(Fault::program(
                "store::chunks",
                "the activation's span widened under committed chunks",
            ));
        }
        let chunk = self.layout.chunk_bytes;
        let held = self.range.held(u64::from(self.total) * chunk);
        let at = self.act_asked.next_multiple_of(RUN_ALIGN);
        let act_bytes = at.saturating_add(bytes);
        let act = u32::try_from(act_bytes.div_ceil(chunk.max(1))).unwrap_or(u32::MAX);
        let allocated = self.range.flat_allocated();
        if allocated && u64::from(self.total) + u64::from(act) <= self.room_chunks() {
            self.relay(pool, self.total, act, act_bytes, held)?;
            return Ok(at);
        }
        self.range.release_all(pool);
        let mut fresh = Chunks::reserve(pool, self.layout.clone(), self.total, act_bytes)?;
        fresh.block = self.block;
        if allocated {
            fresh.range.undefer();
        }
        if held > 0 {
            match fresh.hold_activation(pool, held, true)? {
                Commit::Committed => {}
                _ => {
                    return Err(Fault::program(
                        "store::chunks",
                        "the activation's span was refused the room it held",
                    ));
                }
            }
        }
        *self = fresh;
        Ok(at)
    }

    #[must_use]
    pub fn high_water_bytes(&self) -> u64 {
        self.range.high_water_bytes()
    }

    /// The most the committed segments have backed, the activation's held
    /// spans apart.
    #[must_use]
    pub fn segment_high_water_bytes(&self) -> u64 {
        self.range.segment_high_water_bytes()
    }

    #[must_use]
    pub fn committed_segments(&self) -> u32 {
        self.range.committed_segments()
    }

    /// Whether the committed segments back all they reach under the limit
    /// of now ([`Range::committed_backed`]).
    #[must_use]
    pub fn committed_backed(&self) -> bool {
        self.range.committed_backed()
    }

    /// The segments the state's chunks lie in.
    #[must_use]
    pub fn segments(&self) -> u32 {
        self.segments_for(u64::from(self.total))
    }

    /// Whether no segment is backed yet.
    #[must_use]
    pub fn fresh(&self) -> bool {
        self.range.committed_segments() == 0
    }

    /// The segments that hold the first `chunks` chunks.
    #[must_use]
    pub fn segments_for(&self, chunks: u64) -> u32 {
        u32::try_from(chunks.div_ceil(u64::from(self.layout.segment_chunks.max(1))))
            .unwrap_or(u32::MAX)
            .min(self.range.segments())
    }

    /// The pages backing the first `chunks` chunks would take beyond what
    /// is backed now ([`Range::growth_of`]): as the range lays them now,
    /// or (`placed`, with whether the pool lies in one run) as a pool of
    /// that many would be placed ([`Chunks::state_fitted`]).
    pub fn growth_for(&self, chunks: u32, placed: Option<bool>) -> Result<u64> {
        let chunk = self.layout.chunk_bytes;
        let parted = match placed {
            Some(contiguous) => {
                let chunks = chunks.min(self.total);
                let parting = self.parting(chunks, contiguous);
                if parting < chunks {
                    (
                        u64::from(parting) * chunk,
                        u64::from(self.total - chunks) * chunk,
                    )
                } else {
                    (u64::MAX, 0)
                }
            }
            None => self.range.parted(),
        };
        self.range.growth_of(
            self.segments_for(u64::from(chunks)),
            u64::from(chunks) * chunk,
            parted,
        )
    }

    /// The segments that lie wholly within the first `chunks` chunks.
    #[must_use]
    pub fn segments_under(&self, chunks: u64) -> u32 {
        u32::try_from(chunks / u64::from(self.layout.segment_chunks.max(1)))
            .unwrap_or(u32::MAX)
            .min(self.range.segments())
    }

    /// Backs the first `segments` segments, and zeroes the null chunk once
    /// it is backed: every page behind a window reads it, and a masked
    /// column still multiplies its value, so it must hold no NaN.
    pub fn commit_segments(&mut self, pool: &mut PhysicalPool, segments: u32) -> Result<Commit> {
        // As [`Chunks::hold_boundary`]: a walk counts no chunk zeroed.
        if crate::sizing::active() {
            return Ok(Commit::Committed);
        }
        // (`unwritten-nan` fills what the range backs anew: the null chunk
        // is zeroed after it, below.)
        let outcome = self.range.commit_segments(pool, segments)?;
        if outcome == Commit::Committed && !self.null_zeroed && self.backed(0) {
            let bytes = self.layout.chunk_bytes;
            crate::device::zero_span(
                self.range.span(0, bytes)?,
                usize::try_from(bytes).unwrap_or(0),
            )?;
            self.null_zeroed = true;
        }
        Ok(outcome)
    }

    /// The page a beam's rows name until the device says theirs
    /// ([`poem_exec::store::kv::stand_in`]): a slot ref, no lane's, and in a debug build
    /// NaN, so that one left standing shows.
    /// `None` where lanes are seated by slot.
    pub fn stand_in(&mut self) -> Result<Option<u32>> {
        let Some(list) = self.layout.list.as_ref().filter(|_| self.refs) else {
            return Ok(None);
        };
        let shapes = [&self.layout.instance, &self.layout.channel]
            .into_iter()
            .chain(&self.layout.windows)
            .chain(self.layout.fixed.as_ref().map(|fixed| &fixed.slot))
            .chain(self.layout.ring.as_ref().map(|ring| &ring.slot))
            .chain(self.layout.rs.as_ref().map(|rs| &rs.slot));
        let others = shapes.map(|shape| shape.slot_bytes);
        let (bytes, slot) = (
            list.slot_bytes,
            poem_exec::store::kv::stand_in(list.per_chunk, list.slot_bytes, others),
        );
        if let Some(slot) = slot
            && cfg!(debug_assertions)
            && !self.junked
        {
            let at = self.span(Kind::List, slot, 0, bytes)?;
            crate::device::fill_span(at, usize::try_from(bytes).unwrap_or(0), 0xFF)?;
            self.junked = true;
        }
        Ok(slot)
    }

    /// Gives back the segments past the first `segments`.
    pub fn release_segments(&mut self, pool: &mut PhysicalPool, segments: u32) -> Result<()> {
        if segments == 0 {
            self.null_zeroed = false;
            self.junked = false;
        }
        self.range.release_segments(pool, segments)
    }

    fn shape(&self, kind: Kind) -> Result<&SlotShape> {
        self.layout.shape(kind).ok_or_else(|| {
            Fault::program(
                "store::chunks",
                format!("a {} named in a load that lays none", kind.name()),
            )
        })
    }

    /// From here on a lane names its slots by slot ref, as the runtime's
    /// pool hands them out: what this pool seated for the load's own fires
    /// is let go, and nothing is seated again.
    pub fn take_refs(&mut self) {
        if !self.refs {
            self.refs = true;
            self.seated = Default::default();
        }
    }

    /// Whether a page this pool seated itself lies in one of `chunks`.
    #[must_use]
    pub fn seated_in(&self, chunks: &std::collections::BTreeSet<u32>) -> bool {
        !self.refs
            && Kind::ALL.iter().any(|kind| {
                let Ok(shape) = self.shape(*kind) else {
                    return false;
                };
                self.seated[kind.index()]
                    .refs
                    .iter()
                    .any(|&slot| slot != UNSEATED && chunks.contains(&(slot / shape.per_chunk)))
            })
    }

    /// Keeps the pages this pool seats itself clear of `chunks`, the ones
    /// the runtime named weight slots in. Where a seated page already lies
    /// in one, every page is let go and seated again as it is next named:
    /// what the pages held is lost, so the caller holds no lane's rows.
    pub fn keep_clear(&mut self, chunks: std::collections::BTreeSet<u32>) {
        if self.seated_in(&chunks) {
            self.seated = Default::default();
            self.next = 1;
        }
        self.weights = chunks;
    }

    /// The chunks under `chunks` the runtime named weight slots in.
    #[must_use]
    pub fn weight_chunks_under(&self, chunks: u32) -> u32 {
        u32::try_from(self.weights.range(..chunks).count()).unwrap_or(u32::MAX)
    }

    /// Whether lanes name slot refs.
    #[must_use]
    pub fn by_refs(&self) -> bool {
        self.refs
    }

    /// Seats page `id` of today's ids on a slot, opening the lowest free
    /// chunk for its shape where the one being filled is full. The windowed
    /// id 0 is the null slot. Returns the physical chunk the slot lies in.
    pub fn seat(&mut self, kind: Kind, id: u32) -> Result<u32> {
        if matches!(kind, Kind::Window(_)) && id == 0 {
            return Ok(0);
        }
        let per_chunk = self.shape(kind)?.per_chunk;
        if self.refs || kind.is_guest() {
            // A slot ref: its chunk is one the runtime opened, in a segment
            // it had backed ahead of this fire.
            let chunk = id / per_chunk;
            let named = self.stated().saturating_add(self.act);
            if chunk == 0 || chunk >= named {
                return Err(Fault::Ceiling {
                    what: "chunks of the state pool a slot ref may name",
                    need: u64::from(chunk) + 1,
                    have: u64::from(named),
                });
            }
            return Ok(self.at(self.table.physical(chunk).unwrap_or(chunk)));
        }
        let stated = self.stated();
        let seating = &mut self.seated[kind.index()];
        if let Some(&slot) = seating.refs.get(id as usize)
            && slot != UNSEATED
        {
            let chunk = slot / per_chunk;
            return Ok(self.at(self.table.physical(chunk).unwrap_or(chunk)));
        }
        let (chunk, index) = match seating.open {
            Some((chunk, index)) if index < per_chunk => (chunk, index),
            _ => {
                if self.next >= stated {
                    return Err(Fault::Ceiling {
                        what: "chunks of the state pool",
                        need: u64::from(self.next) + 1,
                        have: u64::from(stated),
                    });
                }
                // A chunk the runtime laid weights in is not this pool's
                // to open.
                while self.weights.contains(&self.next) {
                    self.next += 1;
                }
                if self.next >= stated {
                    return Err(Fault::Ceiling {
                        what: "chunks of the state pool clear of the weights' slots",
                        need: u64::from(self.next) + 1,
                        have: u64::from(stated),
                    });
                }
                self.next += 1;
                (self.next - 1, 0)
            }
        };
        seating.open = Some((chunk, index + 1));
        if seating.refs.len() <= id as usize {
            seating.refs.resize(id as usize + 1, UNSEATED);
        }
        // A ref is a u32 the kernels read: past it a product would wrap onto
        // another slot.
        seating.refs[id as usize] = chunk
            .checked_mul(per_chunk)
            .and_then(|first| first.checked_add(index))
            .ok_or(Fault::Ceiling {
                what: "slot refs of the state pool",
                need: u64::from(chunk) * u64::from(per_chunk) + u64::from(index) + 1,
                have: u64::from(u32::MAX),
            })?;
        Ok(self.at(self.table.physical(chunk).unwrap_or(chunk)))
    }

    /// The slot ref page `id` is seated on.
    pub fn slot_ref(&self, kind: Kind, id: u32) -> Result<u32> {
        if (matches!(kind, Kind::Window(_)) && id == 0) || self.refs || kind.is_guest() {
            return Ok(id);
        }
        self.seated[kind.index()]
            .refs
            .get(id as usize)
            .copied()
            .filter(|&slot| slot != UNSEATED)
            .ok_or_else(|| {
                Fault::program(
                    "store::chunks",
                    format!("{} {id} is read before it is seated", kind.name()),
                )
            })
    }

    /// The range's chunk and the index in it of page `id`'s slot.
    fn place(&self, kind: Kind, id: u32) -> Result<(u32, u32)> {
        let shape = self.shape(kind)?;
        let slot = self.slot_ref(kind, id)?;
        let logical = slot / shape.per_chunk;
        let physical = self.table.physical(logical).ok_or(Fault::Ceiling {
            what: "chunks of the state pool",
            need: u64::from(logical) + 1,
            have: u64::from(self.total),
        })?;
        Ok((self.at(physical), slot % shape.per_chunk))
    }

    /// Bytes from the pool's base to page `id`'s slot.
    pub fn slot_at(&self, kind: Kind, id: u32) -> Result<u64> {
        let (chunk, index) = self.place(kind, id)?;
        Ok(self
            .shape(kind)?
            .slot_at(self.layout.chunk_bytes, chunk, index))
    }

    /// The address of `len` bytes at `offset` of page `id`'s slot.
    pub fn span(&self, kind: Kind, id: u32, offset: u64, len: u64) -> Result<u64> {
        self.range.span(self.slot_at(kind, id)? + offset, len)
    }

    /// The address of weight slot `slot` (a slot ref) of the row-streamed
    /// table `rows`, where its chunk is backed.
    pub fn row_slot(&self, rows: &crate::store::layout::RowsShape, slot: u32) -> Result<u64> {
        self.weight_slot(rows.per_chunk, rows.slot_bytes, slot)
    }

    /// The address of weight slot `slot` (a slot ref) of a weight shape of
    /// `per_chunk` slots of `slot_bytes` a chunk, where its chunk is backed.
    pub fn weight_slot(&self, per_chunk: u32, slot_bytes: u64, slot: u32) -> Result<u64> {
        let logical = slot / per_chunk;
        let physical = self.table.physical(logical).ok_or(Fault::Ceiling {
            what: "chunks of the state pool",
            need: u64::from(logical) + 1,
            have: u64::from(self.total),
        })?;
        self.range.span(
            u64::from(self.at(physical)) * self.layout.chunk_bytes
                + u64::from(slot % per_chunk) * slot_bytes,
            slot_bytes,
        )
    }

    /// The address of a guest item of `bytes` in `refs`, slot refs of
    /// `role`'s shape: its one slot, or its run of adjacent slots of one
    /// chunk, where the chunk lies now.
    pub fn guest_span(
        &self,
        role: engine::chunk::SlotRole,
        refs: &[u32],
        bytes: u64,
    ) -> Result<u64> {
        let kind = Kind::guest(role).ok_or_else(|| {
            Fault::program("store::chunks", format!("{role:?} is not a guest role"))
        })?;
        let shape = self.shape(kind)?;
        let want = usize::try_from(bytes.div_ceil(shape.slot_bytes)).unwrap_or(usize::MAX);
        let run = refs.windows(2).all(|pair| pair[1] == pair[0] + 1)
            && refs.first().map(|first| first / shape.per_chunk)
                == refs.last().map(|last| last / shape.per_chunk);
        if refs.len() != want || refs.is_empty() || !run {
            return Err(Fault::program(
                "store::chunks",
                format!(
                    "a guest item of {bytes} bytes takes one run of {want} {role:?} slot(s) \
                     of {} bytes in one chunk, and its binding names {refs:?}",
                    shape.slot_bytes
                ),
            ));
        }
        self.span(kind, refs[0], 0, bytes)
    }

    /// The address of a guest item of `bytes` in `run` adjacent chunks from
    /// logical chunk `first` (`engine::ScratchPlace::Chunks`): the pool
    /// keeps a run's chunks at adjacent physical chunks inside one block of
    /// segments ([`Chunks::keep_runs`]).
    pub fn guest_chunks(&self, first: u32, run: u32, bytes: u64) -> Result<u64> {
        let chunk = self.layout.chunk_bytes;
        let room = u64::from(run).saturating_mul(chunk);
        let physical = self.table.physical(first).ok_or(Fault::Ceiling {
            what: "chunks of the state pool",
            need: u64::from(first) + 1,
            have: u64::from(self.total),
        })?;
        let at = self.at(physical);
        let last = physical.saturating_add(run.max(1) - 1);
        if bytes > room || self.at(last) != at + (last - physical) {
            return Err(Fault::program(
                "store::chunks",
                format!(
                    "a guest item of {bytes} bytes lies in a run of {run} chunk(s) of {chunk} \
                     bytes from logical chunk {first}, which lies at range chunk {at} and \
                     ends past a gap or its bytes"
                ),
            ));
        }
        self.range.span(u64::from(at) * chunk, room)
    }

    /// The id a paged kernel reads page `id`'s slot by.
    pub fn page_id(&self, kind: Kind, id: u32) -> Result<i32> {
        let (chunk, index) = self.place(kind, id)?;
        let q = self
            .shape(kind)?
            .page_id(self.layout.chunk_bytes, chunk, index);
        i32::try_from(q).map_err(|_| Fault::Ceiling {
            what: "page ids of the state pool",
            need: q,
            have: i32::MAX as u64,
        })
    }

    /// Rewrites today's page ids in `ids` as the ids the kernels read; an id
    /// under zero (a row that writes nothing) stays.
    pub fn page_ids(&self, kind: Kind, ids: &mut [i32]) -> Result<()> {
        for id in ids {
            if *id >= 0 {
                *id = self.page_id(kind, *id as u32)?;
            }
        }
        Ok(())
    }

    /// What moving each logical chunk of `evacuation` onto its new physical
    /// chunk takes: the copies, and the table as it stands after. Nothing
    /// moves; every check an evacuation makes of the pool is made here.
    /// The runtime names only free physical chunks as destinations.
    pub fn prepare_evacuation(&self, evacuation: &Evacuation) -> Result<Evacuated> {
        let chunk = self.layout.chunk_bytes;
        let mut spans = Vec::with_capacity(evacuation.moves.len());
        for &(logical, to) in &evacuation.moves {
            let from = self.table.physical(logical).ok_or(Fault::Ceiling {
                what: "chunks of the state pool",
                need: u64::from(logical) + 1,
                have: u64::from(self.total),
            })?;
            if from == to {
                continue;
            }
            spans.push((
                self.range.span(u64::from(self.at(to)) * chunk, chunk)?,
                self.range.span(u64::from(self.at(from)) * chunk, chunk)?,
                usize::try_from(chunk).unwrap_or(0),
            ));
        }
        let mut table = self.table.clone();
        table
            .apply(evacuation)
            .map_err(|why| Fault::program("store::chunks", why.to_string()))?;
        Ok(Evacuated { table, spans })
    }

    /// Swaps the table for the one `evacuated` leaves: twice, a dry run of
    /// what reads it ([`crate::store::Pools::as_if`]).
    pub fn swap_table(&mut self, evacuated: &mut Evacuated) {
        std::mem::swap(&mut self.table, &mut evacuated.table);
    }

    /// Moves the chunks `evacuated` names: the bytes in one batched copy on
    /// `stream`, then the table, so every fire enqueued after reads each
    /// chunk where it now lies. A copy that cannot be enqueued leaves the
    /// table as it was (what it wrote lies in free chunks).
    pub fn evacuate(&mut self, stream: *mut core::ffi::c_void, evacuated: Evacuated) -> Result<()> {
        crate::device::copy_batch_d2d(stream, &evacuated.spans)?;
        self.table = evacuated.table;
        Ok(())
    }

    /// The physical chunk logical chunk `logical` lies on.
    #[must_use]
    pub fn physical(&self, logical: u32) -> Option<u32> {
        self.table.physical(logical)
    }

    /// The chunk table as it stands (`Pool::chunk_table`).
    #[must_use]
    pub fn table(&self) -> &ChunkTable {
        &self.table
    }
}

impl Chunks {
    /// The pool as the runtime counts it: the range's chunks but those
    /// past the fit ([`Chunks::skip_past`]), the null chunk reserved, each
    /// shape free to take any chunk, and the activation's chunks right
    /// above the state's; `rungs`, each smaller rung's tokens and its
    /// activation's chunks.
    #[must_use]
    pub fn facts(
        &self,
        max_tokens: u32,
        flat: bool,
        rungs: &[(u32, u32)],
    ) -> engine::chunk::ChunkFacts {
        use engine::chunk::{
            ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, SlotKind, SlotShape,
        };
        let layout = &self.layout;
        let shape = |shape: &crate::store::layout::SlotShape, kind: SlotKind| SlotShape {
            id: shape.id,
            kind,
            slot_bytes: shape.slot_bytes,
            slots_per_chunk: shape.per_chunk,
            sets_per_working_set: kind.sets_per_working_set(),
            rows: shape.rows.iter().map(|&(row, _)| row).collect(),
            pinned: None,
            role: engine::chunk::SlotRole::State,
        };
        let mut shapes = Vec::new();
        if let Some(list) = &layout.list {
            shapes.push(shape(
                list,
                SlotKind::List {
                    tokens: list.tokens,
                    rate: 1,
                    window: None,
                },
            ));
        }
        // The record holds the rings, so the one window list is the window
        // buffer.
        for window in &layout.windows {
            let mut stated = shape(
                window,
                SlotKind::List {
                    tokens: window.tokens,
                    rate: 1,
                    window: None,
                },
            );
            stated.role = engine::chunk::SlotRole::WindowBuffer;
            shapes.push(stated);
        }
        if let Some(rs) = &layout.rs {
            let mut stated = shape(
                &rs.slot,
                SlotKind::List {
                    tokens: rs.slot.tokens,
                    rate: 1,
                    window: None,
                },
            );
            stated.role = engine::chunk::SlotRole::RsBuffer;
            shapes.push(stated);
        }
        // The ring shape, before the record's state shape.
        if let Some(ring) = &layout.ring {
            let mut stated = shape(
                &ring.slot,
                SlotKind::Fixed {
                    pieces: ring.pieces,
                },
            );
            stated.role = engine::chunk::SlotRole::Ring;
            shapes.push(stated);
        }
        if let Some(fixed) = &layout.fixed {
            shapes.push(shape(
                &fixed.slot,
                SlotKind::Fixed {
                    pieces: fixed.pieces,
                },
            ));
        }
        for role in [
            engine::chunk::SlotRole::Instance,
            engine::chunk::SlotRole::Channel,
            engine::chunk::SlotRole::Adapter,
        ] {
            if let Some(guest) = layout.guest(role) {
                let kind = SlotKind::Fixed { pieces: 1 };
                shapes.push(SlotShape {
                    id: guest.id,
                    kind,
                    slot_bytes: guest.slot_bytes,
                    slots_per_chunk: guest.per_chunk,
                    sets_per_working_set: kind.sets_per_working_set(),
                    rows: Vec::new(),
                    pinned: None,
                    role,
                });
            }
        }
        let total = self.stated().saturating_add(self.act);
        let max = u32::try_from(u64::from(total).div_ceil(u64::from(layout.segment_chunks.max(1))))
            .unwrap_or(u32::MAX);
        ChunkFacts {
            span_backed_on_demand: false,
            act_span_chunks: None,
            chunk_bytes: layout.chunk_bytes,
            total_chunks: total,
            segment_chunks: layout.segment_chunks,
            run_chunks: self.block,
            pass_room: Some(engine::chunk::PassRoom {
                chunk_bytes: layout.chunk_bytes,
                run_chunks: self.block,
                chunks: self.stated().saturating_sub(1),
            }),
            segments: SegmentFacts {
                committed: if flat { max } else { self.committed_segments() },
                max,
                growth: if flat {
                    Growth::Fixed
                } else {
                    Growth::TwoEnded
                },
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes,
            // Every rung below one fire's tokens, one lending nothing among
            // them: the stated rungs are the arena's, so the step set the
            // load states is the one its arm walk took.
            act_chunks: rungs
                .iter()
                .filter(|&&(tokens, _)| tokens < max_tokens)
                .copied()
                .chain(std::iter::once((max_tokens, self.act)))
                .collect(),
            // Each rung's replay scratch, from the rs extended run's own
            // reserve: the shell states it (`Shell::chunk_facts`).
            act_replay: Vec::new(),
            rs_compact: false,
            rs_scratch_per_fire: false,
            snapshots_per_lane: false,
            // Its fires compose a lane's table from the ring pages its rows
            // reach (`serve::ring::compose`).
            ring_grows: true,
            eager_rungs: Vec::new(),
            held_bytes: 0,
            fire_chunks: 0,
            outside_bytes: 0,
            host_chunks: 0,
            disk_chunks: 0,
            weights: layout
                .rows
                .iter()
                .map(|rows| engine::chunk::WeightShape {
                    id: rows.id,
                    kind: engine::chunk::WeightKind::Rows,
                    slot_bytes: rows.slot_bytes,
                    slots_per_chunk: rows.per_chunk,
                    count: rows.blocks,
                    floor_slots: rows.floor.min(rows.blocks),
                    name: rows.name.clone(),
                    seated: None,
                    lendable: 0,
                    reclaimable: false,
                    staged: 0,
                })
                .chain(
                    layout
                        .experts
                        .iter()
                        .map(|experts| engine::chunk::WeightShape {
                            id: experts.id,
                            kind: engine::chunk::WeightKind::Expert,
                            slot_bytes: experts.slot_bytes,
                            slots_per_chunk: experts.per_chunk,
                            count: experts.count(),
                            floor_slots: experts.floor.min(experts.count()),
                            name: format!(
                                "experts of param {}",
                                experts
                                    .banks
                                    .first()
                                    .and_then(|l| l.first())
                                    .map_or(0, |p| p.param)
                            ),
                            seated: None,
                            lendable: 0,
                            reclaimable: false,
                            staged: experts.staged(),
                        }),
                )
                .collect(),
            record_bytes: 0,
            windowed: Vec::new(),
        }
    }
}
