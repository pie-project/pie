//! The pool's slot shapes and extent, and the chunk facts the runtime counts
//! them by. The compiler's on-device Metal recipe (`poem_compiler::chunk`)
//! is the one source of the chunk size and of what a slot holds where
//! ([`crate::store::Rows`] reads it); this module only places the shapes:
//!
//! - [`LIST`]: a kv page, the recipe's list slot: `page_size` tokens of every
//!   kv row, layer-major. A kernel reads row `r` of physical page `q` at
//!   `q * slot_bytes + offset(r)` ([`crate::kernels_metal::KvPool`]'s page stride
//!   and plane offset); a chunk is a whole number of list slots, so
//!   `q = chunk * per_chunk + index`.
//! - [`FIXED`]: one piece of a working set's record, `pieces` of them a
//!   record: every state row (whole, or cut into equal pieces at one offset)
//!   and the rs buffer's `[16, width]` rows. A state kernel finds a row
//!   through its segment table ([`crate::kernels_metal::StateMap`]) by the physical
//!   ids of the pieces it lies in.
//!
//! A lane the runtime does not address by slot refs (a direct
//! [`crate::Shell::fire`]) is *seat-addressed*: seat `s` takes the list slots
//! `s * pages_per_slot ..` of a run kept for seats, and the record of fixed
//! slots `s * pieces ..` of another; those runs sit in the lowest chunks
//! after the null chunk.

use engine::chunk::{
    ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
};

use crate::error::{Fault, Result};

pub const LIST: ShapeId = ShapeId(0);
pub const FIXED: ShapeId = ShapeId(1);
/// The first window list's shape.
pub const WINDOW: ShapeId = ShapeId(2);
pub const RS: ShapeId = ShapeId(3);
/// A windowed lane's ring (`SlotRole::Ring`): its own fixed
/// shape of one slot a chunk, each piece a whole chunk tiled by window-slot
/// pages from its start (`chunks::MetalRing`). A windowed recipe pages one
/// window table, so the second window list's id is free for it.
pub const RING: ShapeId = ShapeId(4);

/// A guest instance's bind-time launch tables (`SlotRole::Instance`). The
/// weight shapes follow the guest shapes (`streamed::WEIGHTS`).
pub const INSTANCE: ShapeId = ShapeId(7);
/// A ring's cells (`SlotRole::Channel`).
pub const CHANNEL: ShapeId = ShapeId(8);
/// One plane of a landed adapter (`SlotRole::Adapter`): a bank's plane a
/// slot, shared by every instance that lands the same adapter.
pub const ADAPTER: ShapeId = ShapeId(9);

/// An `Instance` slot's bytes: every measured instance's tables in one.
/// Structural, not config.
pub const INSTANCE_SLOT: u64 = 4 << 10;
/// A `Channel` slot's bytes: every measured ring in one.
pub const CHANNEL_SLOT: u64 = 1 << 10;

/// The most window lists a load pages.
pub const MAX_WINDOWS: usize = 4;

/// Each window list's shape, in the recipe's order: the first is
/// [`WINDOW`], the others follow the rs list.
pub const WINDOWS: [ShapeId; MAX_WINDOWS] = [WINDOW, ShapeId(4), ShapeId(5), ShapeId(6)];

/// One window list's place in the pool: its slots, the rows its window
/// retains and its tokens (`T_w`) a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowList {
    pub slots: Slots,
    pub rows: u32,
    pub tokens: u32,
}

/// The chunk an on-device Metal recipe aims at.
pub const TARGET_CHUNK: u64 = 2 << 20;

/// One slot shape's place in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slots {
    pub id: ShapeId,
    pub slot_bytes: u64,
    pub per_chunk: u32,
    /// The run seat-addressed lanes take: its first chunk and its slots.
    pub seat_chunk: u32,
    pub seat_slots: u32,
}

impl Slots {
    fn of(id: ShapeId, slot_bytes: u64, chunk_bytes: u64) -> Option<Slots> {
        (slot_bytes > 0).then(|| Slots {
            id,
            slot_bytes,
            per_chunk: u32::try_from(chunk_bytes / slot_bytes).unwrap_or(u32::MAX),
            seat_chunk: 0,
            seat_slots: 0,
        })
    }

    /// The logical chunk slot ref `slot` lies in, and its index there.
    #[must_use]
    pub fn split(&self, slot: u32) -> (u32, u32) {
        (slot / self.per_chunk, slot % self.per_chunk)
    }

    /// The slot ref seat-addressed id `id` stands for.
    pub fn seat_ref(&self, id: u32) -> Result<u32> {
        if id >= self.seat_slots {
            return Err(Fault::Ceiling {
                what: "seat-addressed slots of a pool shape",
                need: u64::from(id) + 1,
                have: u64::from(self.seat_slots),
            });
        }
        Ok(self.seat_chunk * self.per_chunk + id)
    }

    fn seat_chunks(&self) -> u32 {
        self.seat_slots.div_ceil(self.per_chunk.max(1))
    }
}

/// The most activation rungs a layout states: every power of two of tokens
/// a fire can carry.
pub const MAX_RUNGS: usize = 32;

/// The pool's chunk size, its shapes and its extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub chunk_bytes: u64,
    pub total_chunks: u32,
    pub segment_chunks: u32,
    /// The list slot's tokens: the kv page size.
    pub page_size: u32,
    /// The fixed slots one record takes.
    pub pieces: u32,
    pub list: Option<Slots>,
    pub fixed: Option<Slots>,
    /// The window lists, one a distinct window: each
    /// `T_w` tokens a slot of the rows it windows, a table in its own token
    /// order a lane; slots trimmed behind the window are the null chunk.
    pub windows: [Option<WindowList>; MAX_WINDOWS],
    /// The rs list: `rs_tokens` unfolded rows of every
    /// recurrent layer's rs planes a slot.
    pub rs: Option<Slots>,
    pub rs_tokens: u32,
    /// A windowed load's rings ([`RING`]): one slot a chunk, `ring_pieces` a
    /// record, stated before the record's state shape; the window list is
    /// then its window buffer (`SlotRole::WindowBuffer`).
    pub ring: Option<Slots>,
    pub ring_pieces: u32,
    /// The seats seat-addressed lanes take.
    pub seats: u32,
    /// Guest instances' tables and rings: shapes no
    /// working set holds, taken per instance and channel.
    pub instance: Option<Slots>,
    pub channel: Option<Slots>,
    /// Landed adapters' planes, one a slot ([`Layout::with_adapter`]);
    /// none for a model with no registered banks.
    pub adapter: Option<Slots>,
    /// The activation span: `(rung tokens, chunks)` a fire of
    /// up to that many tokens takes out of the range's top, ascending, the
    /// first `act_rungs`; the last is the span. None where activation lives
    /// apart.
    pub act: [(u32, u32); MAX_RUNGS],
    pub act_rungs: usize,
    /// The engine's own tables (`Reserved::Tables`): this many chunks right
    /// after the null chunk, laid at the load ([`super::Pools::tables`]):
    /// the registered adapter banks, the weight caches' atom tables and use
    /// counters and the state maps. The seat runs lie past them.
    pub tables: u32,
    /// The fitted sequence's chunks, including the null chunk, for ref-addressed state.
    pub(crate) state_floor: u32,
}

impl Layout {
    /// The layout of `total_chunks` chunks of `chunk_bytes` for list slots
    /// of `list` bytes and fixed slots of `fixed` bytes (`pieces` a record),
    /// with seat runs for `seats` seats of `pages_per_seat` kv pages.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        chunk_bytes: u64,
        total_chunks: u32,
        segment_chunks: u32,
        page_size: u32,
        [list, fixed]: [u64; 2],
        pieces: u32,
        seats: u32,
        pages_per_seat: u32,
    ) -> Result<Layout> {
        let mut layout = Layout {
            chunk_bytes,
            total_chunks,
            segment_chunks,
            page_size,
            pieces: pieces.max(1),
            list: Slots::of(LIST, list, chunk_bytes),
            fixed: Slots::of(FIXED, fixed, chunk_bytes),
            windows: [None; MAX_WINDOWS],
            rs: None,
            rs_tokens: 0,
            ring: None,
            ring_pieces: 0,
            seats,
            instance: Slots::of(INSTANCE, INSTANCE_SLOT, chunk_bytes),
            channel: Slots::of(CHANNEL, CHANNEL_SLOT, chunk_bytes),
            adapter: None,
            act: [(0, 0); MAX_RUNGS],
            act_rungs: 0,
            tables: 0,
            state_floor: 0,
        };
        if let Some(shape) = layout.shapes().find(|s| s.per_chunk == 0) {
            return Err(Fault::Ceiling {
                what: "bytes of a pool chunk",
                need: shape.slot_bytes,
                have: chunk_bytes,
            });
        }
        let mut at = 1u32;
        let records = seats.saturating_mul(layout.pieces);
        for (shape, slots) in [
            (&mut layout.list, seats.saturating_mul(pages_per_seat)),
            (&mut layout.fixed, records),
        ] {
            if let Some(shape) = shape {
                shape.seat_chunk = at;
                shape.seat_slots = slots;
                at = at.saturating_add(shape.seat_chunks());
            }
        }
        Ok(layout)
    }

    /// This layout with a kv list of no bytes where `beside_rings` (the
    /// recipe lays every kv row in the rings and the window buffer, and no
    /// kv list): a working set still pages its tokens by it. Its slots hold
    /// no row, `pages` of them a chunk, so they take at most a chunk of the
    /// pool between them; its seat run, `pages_per_seat` slots a seat,
    /// after the others.
    #[must_use]
    pub fn paged_beside_rings(
        mut self,
        beside_rings: bool,
        pages: u32,
        pages_per_seat: u32,
    ) -> Layout {
        if beside_rings && self.list.is_none() {
            self.list = Some(Slots {
                id: LIST,
                slot_bytes: 0,
                per_chunk: pages.max(1),
                seat_chunk: 1 + self.tables + self.seat_chunks(),
                seat_slots: self.seats.saturating_mul(pages_per_seat),
            });
        }
        self
    }

    /// This layout with one more window list, of `bytes` slots of `tokens`
    /// rows retaining `rows` rows; its seat run, `pages_per_seat` slots a
    /// seat, after the others.
    pub fn with_window(
        mut self,
        bytes: u64,
        rows: u32,
        tokens: u32,
        pages_per_seat: u32,
    ) -> Result<Layout> {
        let at = self.windows.iter().take_while(|w| w.is_some()).count();
        let Some(&id) = WINDOWS.get(at) else {
            return Err(Fault::Ceiling {
                what: "window lists of a load",
                need: at as u64 + 1,
                have: MAX_WINDOWS as u64,
            });
        };
        let Some(mut window) = Slots::of(id, bytes, self.chunk_bytes) else {
            return Ok(self);
        };
        if window.per_chunk == 0 {
            return Err(Fault::Ceiling {
                what: "bytes of a pool chunk",
                need: bytes,
                have: self.chunk_bytes,
            });
        }
        let seats = self.seats;
        window.seat_chunk = 1 + self.tables + self.seat_chunks();
        window.seat_slots = seats.saturating_mul(pages_per_seat);
        self.windows[at] = Some(WindowList {
            slots: window,
            rows,
            tokens,
        });
        Ok(self)
    }

    /// A windowed load's rings: `pieces` whole chunks a record ([`RING`],
    /// one slot a chunk). The layers they hold and their bytes are the
    /// pool's to state (`Pools::chunk_facts`, `ChunkFacts::windowed`).
    #[must_use]
    pub fn with_ring(mut self, pieces: u32) -> Layout {
        if pieces == 0 {
            return self;
        }
        self.ring = Slots::of(RING, self.chunk_bytes, self.chunk_bytes);
        self.ring_pieces = pieces;
        self
    }

    /// The window lists, in order.
    pub fn window_lists(&self) -> impl Iterator<Item = &WindowList> {
        self.windows.iter().flatten()
    }

    /// Window list `k`.
    #[must_use]
    pub fn window(&self, k: usize) -> Option<&WindowList> {
        self.windows.get(k).and_then(Option::as_ref)
    }

    /// This layout with an rs list of `bytes` slots of `tokens` rows; its
    /// seat run, `pages_per_seat` slots a seat, after the others.
    /// This layout with an activation span of `rungs`, `(tokens, chunks)`
    /// ascending in both, the last the span; refused where the span leaves
    /// the range no chunk beside the null one.
    pub fn with_act(mut self, rungs: &[(u32, u32)]) -> Result<Layout> {
        if rungs.len() > MAX_RUNGS {
            return Err(Fault::Ceiling {
                what: "activation rungs",
                need: rungs.len() as u64,
                have: MAX_RUNGS as u64,
            });
        }
        let span = rungs.last().map_or(0, |&(_, chunks)| chunks);
        if span.saturating_add(1) >= self.total_chunks {
            return Err(Fault::Ceiling {
                what: "chunks of the range beside its activation span",
                need: u64::from(span) + 2,
                have: u64::from(self.total_chunks),
            });
        }
        self.act[..rungs.len()].copy_from_slice(rungs);
        self.act_rungs = rungs.len();
        Ok(self)
    }

    /// Each rung's `(tokens, chunks)`, ascending.
    #[must_use]
    pub fn act(&self) -> &[(u32, u32)] {
        &self.act[..self.act_rungs]
    }

    /// The activation span's chunks: the largest rung's.
    #[must_use]
    pub fn act_span(&self) -> u32 {
        self.act().last().map_or(0, |&(_, chunks)| chunks)
    }

    /// The chunks below the segment the activation span starts in: what
    /// state and seated weights lie in ([`super::pool::top_first`]).
    #[must_use]
    pub fn bottom_chunks(&self) -> u32 {
        super::pool::top_first(self.total_chunks, self.segment_chunks, self.act_span())
    }

    pub(crate) fn fits_held_weights(&self, first: u32, end: u32) -> bool {
        let bottom = self.bottom_chunks();
        end <= bottom
            && self.state_floor.saturating_add(end - first) <= bottom.saturating_sub(self.tables)
    }

    /// This layout with `Adapter` slots of `bytes`, the widest plane of a
    /// registered bank: a landed adapter takes one a bank.
    pub fn with_adapter(mut self, bytes: u64) -> Result<Layout> {
        if bytes == 0 {
            return Ok(self);
        }
        let slots = Slots::of(ADAPTER, bytes, self.chunk_bytes).ok_or(Fault::Ceiling {
            what: "bytes of a pool chunk an adapter plane fits in",
            need: bytes,
            have: self.chunk_bytes,
        })?;
        if slots.per_chunk == 0 {
            return Err(Fault::Ceiling {
                what: "bytes of a pool chunk an adapter plane fits in",
                need: bytes,
                have: self.chunk_bytes,
            });
        }
        self.adapter = Some(slots);
        Ok(self)
    }

    /// This layout with the engine's tables in `chunks` chunks right after
    /// the null chunk: every seat run moves past them.
    #[must_use]
    pub fn with_tables(mut self, chunks: u32) -> Layout {
        let by = chunks - self.tables;
        for shape in [&mut self.list, &mut self.fixed, &mut self.rs]
            .into_iter()
            .flatten()
            .chain(
                self.windows
                    .iter_mut()
                    .flatten()
                    .map(|window| &mut window.slots),
            )
        {
            shape.seat_chunk += by;
        }
        self.tables = chunks;
        self
    }

    /// The first chunk past the null chunk, the tables and the seat runs:
    /// where a caller addressing slots by ref starts.
    #[must_use]
    pub fn free_chunk(&self) -> u32 {
        1 + self.tables + self.seat_chunks()
    }

    pub fn with_rs(mut self, bytes: u64, tokens: u32, pages_per_seat: u32) -> Result<Layout> {
        let Some(mut rs) = Slots::of(RS, bytes, self.chunk_bytes) else {
            return Ok(self);
        };
        if rs.per_chunk == 0 {
            return Err(Fault::Ceiling {
                what: "bytes of a pool chunk",
                need: bytes,
                have: self.chunk_bytes,
            });
        }
        rs.seat_chunk = 1 + self.tables + self.seat_chunks();
        rs.seat_slots = self.seats.saturating_mul(pages_per_seat);
        self.rs = Some(rs);
        self.rs_tokens = tokens;
        Ok(self)
    }

    pub fn shapes(&self) -> impl Iterator<Item = &Slots> {
        self.list
            .iter()
            .chain(&self.fixed)
            .chain(self.window_lists().map(|window| &window.slots))
            .chain(&self.rs)
            .chain(&self.ring)
            .chain(&self.instance)
            .chain(&self.channel)
            .chain(&self.adapter)
    }

    #[must_use]
    pub fn shape(&self, id: ShapeId) -> Option<&Slots> {
        self.shapes().find(|s| s.id == id)
    }

    /// The chunks the seat runs take past the null chunk.
    #[must_use]
    pub fn seat_chunks(&self) -> u32 {
        self.shapes().map(Slots::seat_chunks).sum()
    }

    /// The state room, in bytes, a pool of this layout states for
    /// `seats` seat-addressed lanes of `pages` kv pages each and a fire's
    /// `rows_pages` pages landing past them, fired directly with no runtime
    /// (`pie tune --check-estimate`'s shells): their pages in list chunks and
    /// their records' pieces in fixed chunks, a recurrent model's state rows
    /// in its rs chunks, each window list's slots, at least one working set
    /// ([`Layout::least_chunks`]). The null chunk, the tables run and that
    /// state are rounded up to whole segments, and one more segment absorbs
    /// what a buffer's mapped tail takes back: they all lie in bottom
    /// segments a direct caller backs, none in the segment the activation
    /// span starts in.
    #[must_use]
    pub fn shell_room(&self, seats: u32, pages: u64, rows_pages: u64) -> u64 {
        let chunks = |slots: u64, shape: Option<Slots>| {
            shape.map_or(0, |shape| slots.div_ceil(u64::from(shape.per_chunk.max(1))))
        };
        let seats = u64::from(seats);
        let context = u32::try_from(pages * u64::from(self.page_size)).unwrap_or(u32::MAX);
        let ring = self.ring.is_some();
        let windows: Vec<(Slots, u32)> = self
            .window_lists()
            .map(|w| {
                (
                    w.slots,
                    Self::window_seat_pages(context, w.rows, w.tokens, ring),
                )
            })
            .collect();
        let held = chunks(seats * pages + rows_pages, self.list)
            + chunks(seats * u64::from(self.pieces), self.fixed)
            + chunks(seats * pages, self.rs)
            + windows
                .iter()
                .map(|&(slots, per_seat)| chunks(seats * u64::from(per_seat), Some(slots)))
                .sum::<u64>();
        let slot_bytes = |shape: Option<Slots>| shape.map_or(0, |shape| shape.slot_bytes);
        let least = u64::from(Self::least_chunks(
            self.chunk_bytes,
            [
                slot_bytes(self.list),
                slot_bytes(self.fixed),
                slot_bytes(self.rs),
            ],
            self.pieces,
            u32::try_from(pages).unwrap_or(u32::MAX),
            windows
                .iter()
                .map(|&(slots, per_seat)| (slots.slot_bytes, per_seat)),
        ));
        let segment = u64::from(self.segment_chunks.max(1));
        let below = 1 + u64::from(self.tables);
        let state = (below + held.max(least)).next_multiple_of(segment) + segment - below;
        state * self.chunk_bytes
    }

    /// The slots a seat of a window list retaining `rows` rows, `tokens` a
    /// slot, takes at `context` tokens: its context, or the ring's rows
    /// where a ring folds the window and they are more.
    #[must_use]
    pub fn window_seat_pages(context: u32, rows: u32, tokens: u32, ring: bool) -> u32 {
        let tokens = tokens.max(1);
        let ring = if ring {
            crate::chunks::MetalRing::rows(rows, tokens) / tokens
        } else {
            0
        };
        context.div_ceil(tokens).max(1).max(ring)
    }

    /// The chunks one working set at `pages` kv pages takes beside the null
    /// chunk: its pages, its record and one a fire writes copy-on-write, a
    /// recurrent model's state rows (a row a page) and each window list's
    /// `(slot bytes, slots)`.
    #[must_use]
    pub fn least_chunks(
        chunk_bytes: u64,
        [list, fixed, rs]: [u64; 3],
        pieces: u32,
        pages: u32,
        windows: impl IntoIterator<Item = (u64, u32)>,
    ) -> u32 {
        let chunks = |slots: u32, bytes: u64| -> u32 {
            if bytes == 0 {
                return 0;
            }
            let per = u32::try_from((chunk_bytes / bytes).max(1)).unwrap_or(u32::MAX);
            slots.div_ceil(per)
        };
        let windows: u32 = windows
            .into_iter()
            .map(|(bytes, slots)| chunks(slots, bytes))
            .sum();
        1 + chunks(pages, list)
            + chunks(Self::least_record_slots(pieces), fixed)
            + chunks(pages, rs)
            + windows
    }

    /// Slots for the active record and one checkpoint or copy-on-write record.
    pub(super) fn least_record_slots(pieces: u32) -> u32 {
        pieces.max(1).saturating_mul(2)
    }

    /// The pool as the runtime counts it: one shared chunk space, chunk 0
    /// null, segments of `segment_chunks` growing from the bottom where the
    /// pool is sparse, the activation span (where stated) the top chunks.
    #[must_use]
    pub fn facts(&self, growth: Growth, committed: u32, rows: &[Vec<u32>; 2]) -> ChunkFacts {
        let segments = self.total_chunks.div_ceil(self.segment_chunks.max(1));
        let shape = |slots: &Slots, kind: SlotKind, rows: &Vec<u32>| SlotShape {
            id: slots.id,
            kind,
            slot_bytes: slots.slot_bytes,
            slots_per_chunk: slots.per_chunk,
            sets_per_working_set: kind.sets_per_working_set(),
            rows: rows.clone(),
            pinned: None,
            role: SlotRole::State,
        };
        let mut shapes = Vec::new();
        if let Some(list) = &self.list {
            shapes.push(shape(
                list,
                SlotKind::List {
                    tokens: self.page_size,
                    rate: 1,
                    window: None,
                },
                &rows[0],
            ));
        }
        // The window lists: lists of their own slots, each with its window.
        // A windowed load's one window table is its window buffer: a list of
        // `T` unfolded rows of every windowed layer, no window of its own.
        let buffered = self.ring.is_some();
        for window in self.window_lists() {
            let listed = shape(
                &window.slots,
                SlotKind::List {
                    tokens: window.tokens,
                    rate: 1,
                    window: (!buffered).then_some(window.rows),
                },
                &Vec::new(),
            );
            shapes.push(if buffered {
                SlotShape {
                    role: SlotRole::WindowBuffer,
                    ..listed
                }
            } else {
                listed
            });
        }
        if let Some(rs) = &self.rs {
            shapes.push(SlotShape {
                role: SlotRole::RsBuffer,
                ..shape(
                    rs,
                    SlotKind::List {
                        tokens: self.rs_tokens,
                        rate: 1,
                        window: None,
                    },
                    &Vec::new(),
                )
            });
        }
        // The rings: their own fixed shape, stated before the record's state.
        if let Some(ring) = &self.ring {
            shapes.push(SlotShape {
                role: SlotRole::Ring,
                ..shape(
                    ring,
                    SlotKind::Fixed {
                        pieces: self.ring_pieces,
                    },
                    &Vec::new(),
                )
            });
        }
        if let Some(fixed) = &self.fixed {
            shapes.push(shape(
                fixed,
                SlotKind::Fixed {
                    pieces: self.pieces,
                },
                &rows[1],
            ));
        }
        for (slots, role) in [
            (&self.instance, SlotRole::Instance),
            (&self.channel, SlotRole::Channel),
            (&self.adapter, SlotRole::Adapter),
        ] {
            if let Some(slots) = slots {
                // The role, not the count, keeps these out of a working
                // set: the runtime takes them per instance and channel.
                shapes.push(SlotShape {
                    role,
                    ..shape(slots, SlotKind::Fixed { pieces: 1 }, &Vec::new())
                });
            }
        }
        ChunkFacts {
            // A mapped placement heap is resident whether touched or not:
            // the span is backed as fires and lent state need it.
            span_backed_on_demand: !self.act().is_empty(),
            // The load pins the range below the segment the largest rung's
            // carve starts in (`Pool::reserve`): a carve reaches no lower
            // (`Pool::cover`), with its guests' terms.
            act_span_chunks: (!self.act().is_empty())
                .then(|| self.total_chunks - self.bottom_chunks()),
            chunk_bytes: self.chunk_bytes,
            total_chunks: self.total_chunks,
            segment_chunks: self.segment_chunks,
            segments: SegmentFacts {
                committed: if growth == Growth::Fixed {
                    segments
                } else {
                    committed.min(segments)
                },
                max: segments,
                growth,
            },
            reserved: std::iter::once(ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            })
            .chain((self.tables > 0).then_some(ReservedRun {
                what: Reserved::Tables,
                first: 1,
                chunks: self.tables,
            }))
            .collect(),
            shapes,
            act_chunks: self.act().to_vec(),
            // Each rung's rs scratch, from its reserve: the shell states it
            // (`Shell::pool_chunk_facts`).
            act_replay: Vec::new(),
            rs_compact: false,
            rs_scratch_per_fire: false,
            // A fire's snapshot table is its lanes' (`serve::stage`: at most
            // `RS_SNAPSHOTS` rows a lane), and a windowed snapshot its own
            // copies after the forward.
            snapshots_per_lane: true,
            // A lane's table reads its ring pages for its rows `[0, end)`
            // alone (`store::windowed::WindowedLane::pages`), and its folds,
            // fills and snapshot copies stay within them: a record's ring
            // holds the pieces its rows reach, the rest padding no fire
            // touches.
            ring_grows: true,
            eager_rungs: Vec::new(),
            held_bytes: 0,
            outside_bytes: 0,
            host_chunks: 0,
            disk_chunks: 0,
            disk_persistent: false,
            disk_kept: false,
            weights: Vec::new(),
            record_bytes: 0,
            windowed: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// A kv list of 64 KiB slots, records of one 4 KiB piece, in 1 MiB
    /// chunks of 8-chunk segments: two seats of 64 pages.
    fn kv() -> Layout {
        Layout::new(MIB, 1 << 12, 8, 16, [64 << 10, 4 << 10], 1, 2, 64).expect("lays")
    }

    /// The check's shells seat a recurrent model's state rows and a
    /// windowed model's window lists as the serve does: a shell's room
    /// holds them beside its kv pages and records, at least one working set
    /// of each.
    #[test]
    fn a_shells_room_holds_its_state_rows_and_window_lists() {
        let (seats, pages) = (2u32, 64u64);
        let bare = kv().shell_room(seats, pages, 0);
        // State rows of 256 KiB, a row a page: 2 x 64 rows, 4 a chunk.
        let recurrent = kv().with_rs(256 << 10, 16, 64).expect("lays rs");
        let room = recurrent.shell_room(seats, pages, 0);
        assert!(
            room >= bare + 32 * MIB,
            "{} MiB holds no more than {} MiB without the state rows",
            room / MIB,
            bare / MIB
        );
        // A window list of 128 KiB slots of 16 tokens: 2 x 64 slots, 8 a chunk.
        let windowed = kv()
            .with_window(128 << 10, 512, 16, 64)
            .expect("lays window");
        let room = windowed.shell_room(seats, pages, 0);
        assert!(
            room >= bare + 16 * MIB,
            "{} MiB holds no more than {} MiB without the window list",
            room / MIB,
            bare / MIB
        );
    }

    /// Mistral 7B v0.1 holds windowed kv rows alone: laid as rings and a
    /// window buffer with no kv list, its pool stated 0 kv pages and a
    /// working set's first page was refused as past it.
    #[test]
    fn a_load_windowed_in_every_kv_row_pages_by_a_list_of_no_bytes() {
        // Two seats at an 8192-token context: 1024 pages of 16 tokens.
        let (seats, per_seat) = (2, 8192 / 16);
        let lay = |list: u64| {
            Layout::new(MIB, 1 << 12, 8, 16, [list, 4 << 10], 1, seats, per_seat)
                .and_then(|layout| layout.with_window(64 << 10, 4096, 16, 0))
                .map(|layout| layout.with_ring(1))
                .expect("lays")
        };
        let rings = lay(0);
        assert!(rings.list.is_none());
        let paged = rings
            .paged_beside_rings(true, seats * per_seat, per_seat)
            .with_tables(3);
        let list = paged.list.expect("a kv list");
        assert_eq!((list.slot_bytes, list.per_chunk), (0, seats * per_seat));
        // Every seat's pages lie in one chunk, past the tables.
        assert!(list.seat_chunk > paged.tables);
        let last = list.seat_ref(list.seat_slots - 1).unwrap();
        assert_eq!(list.split(last).0, list.seat_chunk);
        let facts = paged.facts(Growth::Fixed, 1 << 12, &[Vec::new(), Vec::new()]);
        let shape = facts.shapes.iter().find(|s| s.id == LIST).unwrap();
        assert_eq!(
            (shape.slot_bytes, shape.slots_per_chunk),
            (0, seats * per_seat)
        );
        // A load with a kv list lays it as before.
        let held = lay(64 << 10);
        assert_eq!(
            held.paged_beside_rings(true, seats * per_seat, per_seat),
            held
        );
        assert_eq!(
            rings.paged_beside_rings(false, seats * per_seat, per_seat),
            rings
        );
    }
}
