//! A fire's activation: the arena the compiler carves by liveness and the
//! kernel scratch rooms ([`crate::scratch`]), laid together at the top of
//! the state pool (REDESIGN 2.3, 2.4). The span is the pool's top chunks,
//! in its last segment's buffer and never across two; chunk ids are the
//! pool's.
//!
//! A rung (fires of at most so many tokens, and as many lanes) takes the
//! carve laid for its width, anchored at the span's end: the place each of
//! its values and rooms takes is fixed, so a frame recorded at a rung binds
//! the same bytes whatever the pool's rung is, and the span under the
//! current rung's carve is state's to take.
//!
//! A capturing lane's score rows (`poem_ir::Dim::Capturing`,
//! `Placement::Capture`) are no arena value and no part of the span: a fire
//! lays them in the score room of a pair it carries that reads them, state
//! of that pair in the pool (`crate::guest::state`), one key row for each
//! capturing lane in lane order and one page row for each of those whose
//! program reads pages ([`CaptureRows`]).

use crate::kernels_slang::Tensor;
use poem_compiler::{ArenaMap, Budgets, CompiledModel, FireRows, Placement};
use poem_exec::store::arena::rect;
use poem_ir::{ClassSet, Dim, Dtype, Trace, Ty, ValueId};

use crate::backend::{GpuApi, Tactics};
use crate::error::{Fault, Result};
use crate::handles::Handles;
use crate::run::{Scored, SlotTable};
use crate::scratch::{FireScratch, Rooms};
use crate::store::kv::Paging;

/// What a rung's carve and its rooms are each aligned to: no storage
/// binding a device asks more of (Vulkan's `minStorageBufferOffsetAlignment`
/// is at most 256).
pub const ALIGN: u64 = 256;

/// One rung: fires of at most `tokens` tokens and as many lanes.
#[derive(Debug)]
pub struct Rung {
    pub tokens: u32,
    map: ArenaMap,
    rooms: Rooms,
    /// The rows each value's placement holds in this carve.
    capacity: Vec<u32>,
    /// Where the rooms start, past the carve.
    rooms_at: u64,
    /// The fire's own windowed rows' slots ([`crate::ring`]), past the
    /// rooms: where they start (a unit short of their place at most, the
    /// first slot on the next unit), and how many.
    fire_at: u64,
    fire_slots: u32,
    /// Where the carve starts: past the fire slots where they lie first
    /// ([`Span::with_fire_slots`]), else at the rung's first byte.
    arena_at: u64,
    /// The carve and the rooms.
    bytes: u64,
}

/// The rungs past the widest one that lies whole, laid for fires of some
/// classes alone: a class whose own pass is within the whole ones (a text
/// encoder's) then takes no room beside a wider pass of another. A fire of a
/// lane of it brings at most `whole` rows in all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parted {
    /// The widest rung laid for every class.
    pub whole: u32,
    /// The classes the wider ones are laid for.
    pub kept: ClassSet,
}

impl Parted {
    /// How a load is parted whose rungs, as laid for every class, lie or do
    /// not (`rungs`), where a pass of `need` rows is past the widest that
    /// does; none where no class would be left out of a wider one, or every
    /// class would. A collective runs on no rows too, so a trace with one has
    /// no fire that reads nothing of a class it lacks.
    #[must_use]
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        rungs: impl Iterator<Item = (u32, bool)>,
        need: u32,
    ) -> Option<Parted> {
        let whole = rungs.filter(|&(_, lies)| lies).map(|(at, _)| at).max()?;
        let collective =
            |node: &poem_ir::Node| matches!(node.op, poem_ir::Operation::Collective(_));
        if need <= whole || trace.nodes.iter().any(collective) {
            return None;
        }
        let most = trace.pass_rows(&compiled.classes);
        let kept: Vec<usize> = (0..most.len())
            .filter(|&class| most[class].is_none_or(|rows| rows > whole))
            .collect();
        (!kept.is_empty() && kept.len() < most.len()).then(|| Parted {
            whole,
            kept: ClassSet::of(kept),
        })
    }

    /// The most rows of a fire a lane of one of `classes` is in, where the
    /// rungs bound it below the widest.
    #[must_use]
    pub fn most(&self, mut classes: impl Iterator<Item = usize>) -> Option<u32> {
        (classes.any(|class| !self.kept.contains(class))).then_some(self.whole)
    }
}

/// The score rows of a load whose trace captures (`Dim::Capturing`): a
/// capturing lane's key row is a mass a key of the load's context, and its
/// page row a mass a kv page of it. No arena slot holds either: a fire lays
/// its capturing lanes' rows in a reading pair's score room.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureRows {
    /// The keys of the load's context: a key row's f32s.
    pub keys: u32,
    /// The kv pages of that context: a page row's f32s.
    pub pages: u32,
}

/// Which row of a capturing lane a value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grain {
    Keys,
    Pages,
}

impl CaptureRows {
    /// The rows of `trace`'s captures at a load of `context` keys a lane in
    /// pages of `page_size`; `None` where it captures nothing. A capture
    /// wider than one run of the context is refused by name.
    pub fn of(trace: &Trace, context: u32, page_size: u32) -> Result<Option<CaptureRows>> {
        let mut any = false;
        for (at, decl) in trace.values.iter().enumerate() {
            let Ty::Tensor { shape, dtype } = &decl.ty else {
                continue;
            };
            if shape.first() != Some(&Dim::Capturing) {
                continue;
            }
            match (&shape[1..], dtype) {
                ([Dim::ContextTimes(1) | Dim::ContextPages], Dtype::F32) => any = true,
                _ => {
                    return Err(Fault::Program {
                        at: "arena::CaptureRows::of",
                        why: format!(
                            "value {at} is a capturing lane's row of {shape:?} {dtype:?}; this \
                             engine lays an f32 row of one run of the load's context, or of \
                             its pages"
                        ),
                    });
                }
            }
        }
        Ok(any.then(|| CaptureRows {
            keys: context,
            pages: context.div_ceil(page_size.max(1)),
        }))
    }

    /// The bytes of one key row.
    #[must_use]
    pub fn key_bytes(&self) -> u64 {
        u64::from(self.keys) * 4
    }

    /// The bytes of one page row.
    #[must_use]
    pub fn page_bytes(&self) -> u64 {
        u64::from(self.pages) * 4
    }

    /// Where the page rows start in a room of `keys` key rows and `pages`
    /// page rows, and the room's bytes: the key rows first, each run
    /// aligned.
    #[must_use]
    pub fn region(&self, keys: u32, pages: u32) -> (u64, u64) {
        let pages_at = (u64::from(keys) * self.key_bytes()).next_multiple_of(ALIGN);
        let pages = (u64::from(pages) * self.page_bytes()).next_multiple_of(ALIGN);
        (pages_at, if keys == 0 { 0 } else { pages_at + pages })
    }
}

/// Which capturing row `value` is, where `map` places it as one.
#[must_use]
pub fn grain(map: &ArenaMap, value: ValueId) -> Option<Grain> {
    match map.placements.get(map.root(value).0 as usize)? {
        Placement::Capture {
            width: Dim::ContextPages,
            ..
        } => Some(Grain::Pages),
        Placement::Capture { .. } => Some(Grain::Keys),
        _ => None,
    }
}

impl Rung {
    #[allow(clippy::too_many_arguments)]
    fn lay<T: Tactics + ?Sized>(
        trace: &Trace,
        compiled: &CompiledModel,
        budgets: &Budgets,
        tokens: u32,
        paging: Paging,
        tuning: &T,
        routers: &[u32],
        planes: &[u64],
        max_buffer: u64,
        target: crate::kernels_slang::Target,
        parted: Option<&Parted>,
    ) -> Result<Rung> {
        let kept = parted
            .filter(|parted| tokens > parted.whole)
            .map(|parted| &parted.kept);
        let map = if tokens >= budgets.tokens.max_tokens && kept.is_none() {
            compiled.arena.clone()
        } else {
            poem_compiler::arena_rung_for(trace, budgets, compiled, tokens, kept).map_err(
                |why| Fault::Program {
                    at: "arena::Rung::lay",
                    why: format!("the carve for fires of {tokens} tokens: {why}"),
                },
            )?
        };
        let rooms = Rooms::lay(
            trace, compiled, &map, budgets, tokens, paging, tuning, routers, planes, max_buffer,
            target,
        );
        let rooms_at = map.bytes.next_multiple_of(ALIGN);
        let bytes = (rooms_at + rooms.bytes()).next_multiple_of(ALIGN);
        Ok(Rung {
            tokens,
            capacity: capacities(&map),
            map,
            rooms,
            rooms_at,
            fire_at: bytes,
            fire_slots: 0,
            arena_at: 0,
            bytes,
        })
    }

    /// This rung with room for its fires' own windowed rows: the slots a
    /// fire of its tokens takes, whatever lanes bring them
    /// ([`crate::ring::fire_places`]), `slot_bytes` each, the first on
    /// a `unit` (CONTRACT-BC 19: a fire's activation holds its own folded
    /// rows' K/V for its reads).
    fn with_fire_slots(&mut self, tokens_a_slot: u32, slot_bytes: u64, unit: u64, first: bool) {
        let slots = self.tokens.div_ceil(tokens_a_slot.max(1));
        if first {
            // Under the carve: the slots the pool's binding reaches, the
            // carve and rooms past them, which it does not.
            let lead = (u64::from(slots) * slot_bytes + unit).next_multiple_of(ALIGN);
            self.fire_at = 0;
            self.fire_slots = slots;
            self.arena_at = lead;
            self.rooms_at += lead;
            self.bytes += lead;
            return;
        }
        let at = self.bytes.next_multiple_of(ALIGN);
        self.fire_at = at;
        self.fire_slots = slots;
        self.bytes = (at + u64::from(slots) * slot_bytes + unit).next_multiple_of(ALIGN);
    }

    /// The carve and the rooms, aligned.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// What of a fire of `rows` is past what this rung's carve is laid for,
    /// and how many.
    fn past(&self, rows: FireRows) -> Option<(&'static str, u64)> {
        [
            ("rows", rows.tokens),
            ("lanes", rows.lanes),
            ("rows to read out", rows.readouts),
        ]
        .into_iter()
        .find(|&(_, count)| count > u64::from(self.tokens))
    }
}

/// The activation span: every rung's carve, and the buffer and place the
/// pool gave it.
#[derive(Debug)]
pub struct Span<B: GpuApi> {
    /// Ascending; the last is the top fire's (the compiler's own carve).
    rungs: Vec<Rung>,
    /// For each rung, the carve its fires take ([`Span::widen`]).
    widest: Vec<usize>,
    /// The bytes the pool states for each rung class, by its tokens
    /// ([`Span::widen`]); none before.
    stated: Vec<(u32, u64)>,
    routers: Vec<u32>,
    /// The score rows a capturing lane takes in a pair's score room, where
    /// the trace captures.
    capture: Option<CaptureRows>,
    /// Where the rungs past one are laid without some classes.
    parted: Option<Parted>,
    /// The pool's last segment and the byte in it the span ends at: the
    /// segment is the span a fire's carve may take, and the pool states it
    /// so (`ChunkFacts::act_span_chunks`).
    place: Option<(B::Buffer, u64)>,
}

impl<B: GpuApi> Span<B> {
    /// The carve and rooms of every rung of `tokens` (ascending, the last
    /// `budgets`' own ceiling); nothing placed yet.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        trace: &Trace,
        compiled: &CompiledModel,
        budgets: &Budgets,
        tokens: &[u32],
        paging: Paging,
        tuning: &B::Tuning,
        max_buffer: u64,
        target: crate::kernels_slang::Target,
        parted: Option<Parted>,
    ) -> Result<Span<B>> {
        let routers = crate::scratch::routers(trace);
        // A projection whose bank outgrows one binding lands its logits in
        // a room of the rung's, a run of rows at a time.
        let planes = crate::weights::plane_bytes(trace)?;
        let capture = CaptureRows::of(trace, paging.context(), paging.page_size)?;
        let rungs = tokens
            .iter()
            .map(|&tokens| {
                Rung::lay(
                    trace,
                    compiled,
                    budgets,
                    tokens,
                    paging,
                    tuning,
                    &routers,
                    &planes,
                    max_buffer,
                    target,
                    parted.as_ref(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Span {
            widest: (0..rungs.len()).collect(),
            stated: Vec::new(),
            rungs,
            routers,
            capture,
            parted,
            place: None,
        })
    }

    #[must_use]
    pub fn rungs(&self) -> &[Rung] {
        &self.rungs
    }

    /// The bytes the widest rung takes: the span's.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.rungs.iter().map(Rung::bytes).max().unwrap_or(0)
    }

    /// The score rows a capturing lane takes in a pair's score room;
    /// `None` where the trace captures nothing.
    #[must_use]
    pub fn capture(&self) -> Option<CaptureRows> {
        self.capture
    }

    /// Where the rungs past one are laid without some classes.
    #[must_use]
    pub fn parted(&self) -> Option<&Parted> {
        self.parted.as_ref()
    }

    /// `(rung tokens, chunks)` of every rung, chunks of `chunk_bytes`,
    /// ascending in both (`ChunkFacts::act_chunks`).
    #[must_use]
    pub fn act_chunks(&self, chunk_bytes: u64) -> Vec<(u32, u32)> {
        let mut most = 0u32;
        self.rungs
            .iter()
            .map(|rung| {
                let chunks =
                    u32::try_from(rung.bytes.div_ceil(chunk_bytes.max(1))).unwrap_or(u32::MAX);
                most = most.max(chunks);
                (rung.tokens, most)
            })
            .collect()
    }

    /// Lays the span in `buffer`, ending at its byte `end`.
    pub fn place(&mut self, buffer: B::Buffer, end: u64) -> Result<()> {
        let end = end - end % ALIGN;
        if end < self.bytes() {
            return Err(Fault::Ceiling {
                what: "bytes of the activation span in the pool's last segment",
                need: self.bytes(),
                have: end,
            });
        }
        self.place = Some((buffer, end));
        Ok(())
    }

    fn placed(&self) -> Result<(&B::Buffer, u64)> {
        self.place
            .as_ref()
            .map(|(buffer, end)| (buffer, *end))
            .ok_or_else(|| Fault::Unbound {
                what: "the activation span, which the pool has not placed".to_string(),
            })
    }

    /// The buffer the span lies in.
    pub fn buffer(&self) -> Result<&B::Buffer> {
        Ok(self.placed()?.0)
    }

    /// The carve a fire of `rows` by lanes of `classes` takes: the widest whose bytes lie in the
    /// chunks stated for the narrowest rung that holds it ([`Span::widen`]).
    /// A fire no rung's carve holds is refused by what of it is past the
    /// widest, one with a lane of a class its carve is laid without by the
    /// widest laid for every class ([`Parted`]). The runtime lends state the chunks under the rung a step's
    /// own rows take, so no row a fire carries widens its carve: none lies
    /// in it ([`Span::carried_rung`]).
    pub fn rung_of(&self, rows: FireRows, classes: &ClassSet) -> Result<usize> {
        let narrowest = narrowest(&self.rungs, rows)?;
        let rung = self.widest.get(narrowest).copied().unwrap_or(narrowest);
        if !self.rungs[rung].map.holds(classes) {
            return Err(Fault::Ceiling {
                what: "rows of a fire with a lane of a class its wider rungs are laid without",
                need: [rows.tokens, rows.lanes, rows.readouts]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                have: self
                    .parted
                    .as_ref()
                    .map_or(0, |parted| u64::from(parted.whole)),
            });
        }
        Ok(rung)
    }

    /// The tokens a fire at rung `rung` carrying `carried` rows ahead of its
    /// own states the work on them by (its ring folds, its recurrent
    /// copies): the narrowest rung's that holds either, else the widest's.
    /// What holds carried rows lies outside the span, laid for the widest.
    #[must_use]
    pub fn carried_rung(&self, rung: usize, carried: u32) -> u32 {
        let own = self.rung_tokens(rung);
        (self.rungs.iter())
            .map(|at| at.tokens)
            .find(|&tokens| tokens >= own.max(carried))
            .or(self.rungs.last().map(|at| at.tokens))
            .unwrap_or(own)
    }

    /// Takes the rungs the pool states, `(tokens, chunks)` of `chunk_bytes`
    /// each class once: a fire then carves the widest carve that lies in
    /// its rung's stated chunks, so where rungs share their chunks (all of
    /// them, where the span lies past the kernels' state index) it lays
    /// out as at the top fire and lends nothing it would not. None widens to
    /// a carve laid without some classes: a fire's is by its rows alone.
    pub fn widen(&mut self, stated: &[(u32, u32)], chunk_bytes: u64) {
        self.stated = (stated.iter())
            .map(|&(rung, chunks)| (rung, u64::from(chunks) * chunk_bytes))
            .collect();
        let whole = self.parted.as_ref().map_or(u32::MAX, |parted| parted.whole);
        self.widest = (0..self.rungs.len())
            .map(|at| {
                let room = self.stated_for(self.rungs[at].tokens);
                (at..self.rungs.len())
                    .rev()
                    .filter(|&wide| {
                        self.rungs[at].tokens > whole || self.rungs[wide].tokens <= whole
                    })
                    .find(|&wide| self.rungs[wide].bytes <= room)
                    .unwrap_or(at)
            })
            .collect();
    }

    /// The bytes stated for fires of `tokens` tokens: the smallest rung's
    /// that holds them, the widest's past them all.
    fn stated_for(&self, tokens: u32) -> u64 {
        (self.stated.iter())
            .find(|&&(rung, _)| rung >= tokens)
            .or(self.stated.last())
            .map_or(0, |&(_, bytes)| bytes)
    }

    /// Refuses a fire at rung `rung` whose carve takes more of the pool than
    /// is stated for the `cleared` rows the runtime holds free of state for
    /// it ([`engine::FrameSubmission::cleared`]): under it lies what other
    /// lanes keep.
    pub fn cleared(&self, rung: usize, cleared: u32) -> Result<()> {
        let (need, have) = (self.rungs[rung].bytes, self.stated_for(cleared));
        if need > have {
            return Err(Fault::Ceiling {
                what: "bytes of the pool for its carve, past the rows its frame is cleared for",
                need,
                have,
            });
        }
        Ok(())
    }

    /// Where rung `rung`'s carve starts in the span's buffer: the span's
    /// end less its bytes.
    pub fn base(&self, rung: usize) -> Result<u64> {
        let (_, end) = self.placed()?;
        Ok(end - self.rungs[rung].bytes)
    }

    /// Room in every rung for its fires' own windowed rows
    /// ([`Rung::with_fire_slots`]); before the pool sizes the span. Where
    /// `first` (a pool of one segment, which a fire binds up to the start of
    /// its carve: `Shell::carve_below`), they lie under the carve, where
    /// that binding reaches them; else past its rooms.
    pub fn with_fire_slots(&mut self, tokens_a_slot: u32, slot_bytes: u64, unit: u64, first: bool) {
        for rung in &mut self.rungs {
            rung.with_fire_slots(tokens_a_slot, slot_bytes, unit, first);
        }
    }

    /// Where rung `rung`'s carve proper starts in the span's buffer: past
    /// its fire slots where they lie first, else at its first byte.
    pub fn arena_start(&self, rung: usize) -> Result<u64> {
        Ok(self.base(rung)? + self.rungs[rung].arena_at)
    }

    /// Each rung's tokens and the bytes its fire slots take in its carve
    /// (what its stated activation chunks count for them).
    #[must_use]
    pub fn fire_bytes(&self, slot_bytes: u64) -> Vec<(u32, u64)> {
        self.rungs
            .iter()
            .map(|rung| (rung.tokens, u64::from(rung.fire_slots) * slot_bytes))
            .collect()
    }

    /// The tokens rung `rung`'s fires bring at most.
    #[must_use]
    pub fn rung_tokens(&self, rung: usize) -> u32 {
        self.rungs.get(rung).map_or(0, |at| at.tokens)
    }

    /// Rung `rung`'s fire slots: the byte of the span's buffer they start
    /// at (before the unit's rounding) and how many.
    pub fn fire_slots(&self, rung: usize) -> Result<(u64, u32)> {
        let at = &self.rungs[rung];
        Ok((self.base(rung)? + at.fire_at, at.fire_slots))
    }

    /// A fire's slots at rung `rung`: its carve at its place and, where a
    /// lane of it captures (`scored`), its capturing lanes' rows in `room`
    /// (a reading pair's score room: its segment buffer, first byte and
    /// bytes): a key row for each of the fire's capturing lanes and a page
    /// row for each of those whose program reads pages. Every layer's
    /// capture is the one key row it adds into; a fire none of whose lanes
    /// captures binds no row.
    pub fn slots(
        &self,
        handles: &Handles<B>,
        rung: usize,
        rows: FireRows,
        scored: Scored,
        room: Option<(&B::Buffer, u64, u64)>,
    ) -> Result<SlotTable> {
        let (buffer, end) = self.placed()?;
        let at = &self.rungs[rung];
        let base = end - at.bytes;
        let captured = match self.capture {
            Some(capture) if scored.rows() > 0 => {
                let (pages_at, region) = capture.region(scored.rows(), scored.page_rows());
                let Some((room, room_at, room_bytes)) = room else {
                    return Err(Fault::Unbound {
                        what: format!(
                            "a score room for the {} capturing lane(s) of a fire, which no \
                             lane's pair keeps: a lane captures only where a program it \
                             runs reads its scores",
                            scored.rows()
                        ),
                    });
                };
                if region > room_bytes {
                    return Err(Fault::Ceiling {
                        what: "bytes of a pair's score room for a fire's capturing lanes",
                        need: region,
                        have: room_bytes,
                    });
                }
                let keys = Tensor::new(
                    handles.bind(
                        room,
                        room_at,
                        u64::from(scored.rows()) * capture.key_bytes(),
                    )?,
                    scored.rows(),
                    capture.keys,
                    Dtype::F32,
                );
                let pages = (scored.page_rows() > 0)
                    .then(|| {
                        Ok::<_, Fault>(Tensor::new(
                            handles.bind(
                                room,
                                room_at + pages_at,
                                u64::from(scored.page_rows()) * capture.page_bytes(),
                            )?,
                            scored.page_rows(),
                            capture.pages,
                            Dtype::F32,
                        ))
                    })
                    .transpose()?;
                Some((keys, pages))
            }
            _ => None,
        };
        let mut slots: Vec<Option<Tensor>> = Vec::with_capacity(at.map.placements.len());
        for value in 0..at.map.placements.len() {
            let value = ValueId(value as u32);
            // A fire that captures nothing lays no row: a capture's value
            // has no rectangle, so it binds none.
            let grain = captured.and_then(|_| grain(&at.map, value));
            slots.push(match (grain, captured) {
                (Some(Grain::Keys), Some((keys, _))) => Some(keys),
                (Some(Grain::Pages), Some((_, pages))) => pages,
                (Some(_), None) => None,
                (None, _) => match rect(&at.map, value, rows) {
                    // Bound at its room, what the rung's map lays for it, not
                    // at the rows this fire brings: a view then depends on
                    // where the value lies, so what a dispatch binds over it
                    // is one for every fire of the rung. The tensor's rows
                    // are the fire's own.
                    Some(rect) if rect.bytes > rect.room => {
                        return Err(Fault::Ceiling {
                            what: "bytes of a value's room at its rung a fire's rows take",
                            need: rect.bytes,
                            have: rect.room,
                        });
                    }
                    // The carve lies in the chunks the rung holds, and the
                    // span below it is lent to state (a guest's among it):
                    // a room past the carve would reach that state.
                    Some(rect) if rect.offset + rect.room > at.map.bytes => {
                        return Err(Fault::Ceiling {
                            what: "bytes of a rung's carve a value's room reaches",
                            need: rect.offset + rect.room,
                            have: at.map.bytes,
                        });
                    }
                    Some(rect) => Some(Tensor::new(
                        handles.bind(buffer, base + at.arena_at + rect.offset, rect.room)?,
                        rect.rows,
                        rect.width,
                        rect.dtype,
                    )),
                    None => None,
                },
            });
        }
        Ok(SlotTable(slots, scored))
    }

    /// A fire's rooms at rung `rung`.
    pub fn scratch(&self, rung: usize) -> Result<FireScratch<'_, B>> {
        let (buffer, _) = self.placed()?;
        let at = &self.rungs[rung];
        Ok(FireScratch::new(
            &at.rooms,
            buffer,
            self.base(rung)? + at.rooms_at,
            &at.capacity,
            &self.routers,
        ))
    }
}

/// The narrowest of `rungs` (ascending) whose carve holds a fire of `rows`.
fn narrowest(rungs: &[Rung], rows: FireRows) -> Result<usize> {
    if let Some(at) = rungs.iter().position(|rung| rung.past(rows).is_none()) {
        return Ok(at);
    }
    let widest = rungs.last();
    let (what, need) = widest
        .and_then(|rung| rung.past(rows))
        .unwrap_or(("rows", rows.tokens));
    Err(Fault::Ceiling {
        what,
        need,
        have: widest.map_or(0, |rung| u64::from(rung.tokens)),
    })
}

/// The top rung among `rungs` (`(tokens, bytes)`, the most any one of the
/// rung's reservations takes: its span, an arm's readout seat): the widest
/// whose every reservation lies in one `binding`, as the span lies in the
/// pool's last segment, no segment is past a binding, and no buffer is past
/// the device's largest. `None`: not even the least does.
#[must_use]
pub fn bound_top(rungs: &[(u32, u64)], binding: u64) -> Option<u32> {
    rungs
        .iter()
        .filter(|&&(_, bytes)| bytes <= binding)
        .map(|&(tokens, _)| tokens)
        .max()
}

/// `budget` with its fires cut to `top` tokens: the buckets past it go,
/// and where any were stated, `top` is the last; a lane carries a token,
/// so no more lanes than `top`.
#[must_use]
pub fn bounded_budget(budget: &poem_compiler::Budget, top: u32) -> poem_compiler::Budget {
    let mut buckets: Vec<u32> = budget
        .buckets
        .iter()
        .copied()
        .filter(|&bucket| bucket < top)
        .collect();
    if !budget.buckets.is_empty() {
        buckets.push(top);
    }
    poem_compiler::Budget {
        max_lanes: budget.max_lanes.min(top),
        max_tokens: top,
        buckets,
        ..budget.clone()
    }
}

#[must_use]
pub fn capacities(map: &ArenaMap) -> Vec<u32> {
    (0..map.placements.len())
        .map(|at| {
            let root = map.root(ValueId(at as u32));
            let Some(poem_compiler::Placement::Arena {
                bytes,
                width,
                dtype,
                ..
            }) = map.placements.get(root.0 as usize)
            else {
                return 0;
            };
            let row = width.saturating_mul(poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0));
            if row == 0 {
                return 0;
            }
            u32::try_from(bytes / row).unwrap_or(u32::MAX)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fire of more rows than any carve holds is refused.
    #[test]
    fn a_fire_no_rung_holds_is_refused() {
        let rung = |tokens| Rung {
            tokens,
            map: ArenaMap {
                placements: Vec::new(),
                spans: Vec::new(),
                live_in: Vec::new(),
                cover_scratch: Vec::new(),
                bytes: 0,
                classes: None,
            },
            rooms: Rooms::default(),
            capacity: Vec::new(),
            rooms_at: 0,
            fire_at: 0,
            fire_slots: 0,
            arena_at: 0,
            bytes: 0,
        };
        let rungs = [rung(4), rung(16)];
        let at = |rows| narrowest(&rungs, FireRows::text_only(rows, 1));
        assert_eq!(at(4).expect("the first holds it"), 0);
        assert_eq!(at(5).expect("the last holds it"), 1);
        let refused = at(17);
        assert!(
            matches!(
                refused,
                Err(Fault::Ceiling {
                    what: "rows",
                    need: 17,
                    have: 16
                })
            ),
            "{refused:?}"
        );
    }
}
