//! Taking slots: singly, in runs, in whole-chunk runs, where a placement
//! puts an unpark's pieces, by claim, and shared.

use super::*;

impl SlotPool {
    /// `n` fresh slots of `shape` for `holder`, from the fullest partly
    /// filled chunks first, then from chunks opened lowest address first.
    /// All or nothing.
    pub fn acquire(
        &mut self,
        holder: Holder,
        shape: ShapeId,
        n: u64,
    ) -> Result<Vec<Slot>, SlotError> {
        let state = self
            .shapes
            .get(shape as usize)
            .ok_or(SlotError::UnknownShape(shape))?;
        let spc = u64::from(state.spc());
        let fresh = n.saturating_sub(state.partial_free).div_ceil(spc);
        let room = u64::from(self.free_chunks());
        if fresh > room {
            let short = fresh - room;
            return Err(SlotError::Short {
                shape,
                slots: n - state.partial_free - room * spc,
                chunks: short as u32,
            });
        }
        let mut taken = Vec::with_capacity(n as usize);
        while (taken.len() as u64) < n {
            let chunk = match self.shapes[shape as usize].fullest(SINGLE) {
                Some(logical) => logical,
                None => self.open_chunk(shape, SINGLE),
            };
            self.fill(chunk, holder.is_live(), n - taken.len() as u64, &mut taken);
        }
        if n > 0 {
            *self.holders.entry(holder).or_default() += n;
        }
        Ok(taken)
    }

    /// The chunks of `shape`'s single slots ([`SINGLE`]), each with the
    /// slots it holds or keeps for an epoch: what a list compaction reads
    /// its sources and destinations from. `settled` is false for one a
    /// chunk move or a residency copy holds (fenced, or moving out): its
    /// slots stay where they lie meanwhile, neither a source nor a
    /// destination.
    #[must_use]
    pub fn single_chunks(&self, shape: ShapeId) -> Vec<SingleChunk> {
        self.chunks
            .iter()
            .enumerate()
            .filter(|(_, meta)| meta.shape == shape && meta.class == SINGLE)
            .map(|(logical, meta)| SingleChunk {
                logical: logical as u32,
                used: meta.used,
            })
            .collect()
    }

    /// `n` fresh slots of `shape` for `holder` from the partly filled
    /// chunks of its single slots outside `outside` (logical), fullest
    /// first, opening none: a list compaction's destinations. All or
    /// nothing.
    pub fn acquire_outside(
        &mut self,
        holder: Holder,
        shape: ShapeId,
        n: u64,
        outside: &BTreeSet<u32>,
    ) -> Option<Vec<Slot>> {
        let state = self.shapes.get(shape as usize)?;
        let order: Vec<u32> = state
            .partial
            .get(&SINGLE)
            .into_iter()
            .flatten()
            .map(|&(_, chunk)| chunk)
            .filter(|logical| !outside.contains(logical))
            .collect();
        let spc = u64::from(state.spc());
        let room: u64 = order
            .iter()
            .map(|&logical| spc - u64::from(self.chunks[logical as usize].used))
            .sum();
        if room < n {
            return None;
        }
        let mut taken = Vec::with_capacity(n as usize);
        for logical in order {
            if taken.len() as u64 == n {
                break;
            }
            self.fill(
                logical,
                holder.is_live(),
                n - taken.len() as u64,
                &mut taken,
            );
        }
        if n > 0 {
            *self.holders.entry(holder).or_default() += n;
        }
        Some(taken)
    }

    /// The free runs of `run` adjacent chunks state may open now, each
    /// inside one committed segment, below the current rung's activation
    /// and the ceiling ([`Self::state_limit`], [`Self::set_ceiling`]): each
    /// run's first physical chunk, lowest first, no two sharing a chunk,
    /// and no more than the budget's room holds ([`Self::headroom`]).
    pub(super) fn chunk_runs_for(&self, run: u32) -> Vec<u32> {
        let run = run.max(1);
        let most = (self.headroom() / run) as usize;
        let (mut firsts, mut stretch, mut last) = (Vec::new(), 0u32, None);
        for chunk in self.open.iter_in(0, self.total) {
            stretch = if last.is_some_and(|last| last + 1 == chunk) {
                stretch + 1
            } else {
                1
            };
            last = Some(chunk);
            if stretch == run {
                firsts.push(chunk + 1 - run);
                (stretch, last) = (0, None);
            }
        }
        firsts.truncate(most);
        firsts
    }

    /// Whether `pieces` free runs of `run` adjacent chunks would stand
    /// once `own` has been placed first, in order, exactly where the takes
    /// would put it, read only: a [`OwnPiece::Chunks`] as
    /// [`Self::acquire_chunk_runs`] places it (the lowest free runs), a
    /// [`OwnPiece::Slots`] as [`Self::acquire_run`] does (a chunk open for
    /// runs of its length first, else the lowest free chunk, which runs of
    /// its length placed after it share). Nothing is taken: the pool is the
    /// same after.
    #[must_use]
    pub fn chunk_runs_beside(&self, own: &[OwnPiece], run: u32, pieces: u32) -> bool {
        let placement = self.place(own);
        placement.stands() && placement.free_runs(run) >= pieces
    }

    /// The free chunks `takes` (single slots by shape, as
    /// [`Self::acquire`] places them) would open, lowest first, the shapes'
    /// partly filled chunks filled first: read only. The one placement the
    /// planner's map and need read a restore's state by, so they see the
    /// room its unpark sees once its serve has taken that state. `None`
    /// where they do not fit.
    #[must_use]
    pub fn opens_for(&self, takes: &[(ShapeId, u64)]) -> Option<Vec<u32>> {
        let own: Vec<OwnPiece> = takes
            .iter()
            .map(|&(shape, slots)| OwnPiece::Take { shape, slots })
            .collect();
        let placement = self.place(&own);
        placement
            .stands()
            .then(|| placement.opened.into_iter().collect())
    }

    /// `own` placed in order by the takes themselves ([`Self::acquire`],
    /// [`Self::acquire_run`], [`Self::acquire_chunk_runs`]) on a scratch
    /// copy of the pool: the one placement every check reads, so what
    /// stands here is what the takes find. A view that mirrored the takes
    /// counted a shape's partly filled slots once per take and stood a
    /// pending bind's runs the restore's own takes then broke
    /// (`PendingBindShort`, its unpark asking no run).
    /// It stops at the first piece the takes refuse, as a restore does.
    #[must_use]
    pub fn place(&self, own: &[OwnPiece]) -> Placement {
        let mut scratch = self.scratch();
        let mut placed = 0usize;
        for piece in own {
            let took = match *piece {
                OwnPiece::Take { shape, slots } => scratch.acquire(PLACING, shape, slots).map(drop),
                OwnPiece::Chunks { run, pieces } => scratch
                    .acquire_chunk_runs(PLACING, 0, run, pieces)
                    .map(drop),
            };
            if took.is_err() {
                break;
            }
            placed += 1;
        }
        let opened = self
            .open
            .iter_in(0, self.total)
            .filter(|&chunk| !scratch.open.get(chunk))
            .collect();
        Placement {
            opened,
            placed,
            asked: own.len(),
            scratch,
        }
    }

    /// A copy of the pool for [`Self::place`]: every field a take reads
    /// and writes, none of the bookkeeping no take reads (the slots
    /// waiting on a fire, the holders' counts, the waiters, the fences'
    /// epochs), so a placement costs the chunk tables' copy alone.
    pub(super) fn scratch(&self) -> SlotPool {
        SlotPool {
            chunk_bytes: self.chunk_bytes,
            total: self.total,
            reserved: self.reserved,
            shapes: self.shapes.clone(),
            chunks: self.chunks.clone(),
            open: self.open.clone(),
            held: self.held,
            pending: BTreeMap::new(),
            retired: self.retired,
            holders: HashMap::new(),
            waiters: HashMap::new(),
            given: std::sync::Arc::default(),
            changes: 0,
            budget: self.budget.clone(),
        }
    }

    /// Free runs of `run` adjacent chunks inside one segment live state may
    /// take now ([`Self::acquire_chunk_runs`]), counted disjoint.
    #[must_use]
    pub fn free_chunk_runs(&self, run: u32) -> u32 {
        u32::try_from(self.chunk_runs_for(run).len()).unwrap_or(u32::MAX)
    }

    /// `pieces` runs of `run` adjacent free chunks for `holder`, each run
    /// inside one range of segments, the lowest first, each chunk opened for `shape`
    /// and all its slots taken: refs in order, a run's chunks in physical
    /// order. A run longer than one is kept so (an evacuation moves it
    /// whole) until its first chunk is free again. All or nothing.
    ///
    /// # Errors
    ///
    /// [`SlotError::RunPastSegment`] where `run` is past such a
    /// range's chunks; [`SlotError::NoChunkRun`] where fewer than `pieces` such
    /// runs are free, naming what was.
    pub fn acquire_chunk_runs(
        &mut self,
        holder: Holder,
        shape: ShapeId,
        run: u32,
        pieces: u32,
    ) -> Result<Vec<Slot>, SlotError> {
        let spc = self
            .shapes
            .get(shape as usize)
            .ok_or(SlotError::UnknownShape(shape))?
            .spc();
        let run = run.max(1);
        if run > self.total {
            return Err(SlotError::RunPastSegment {
                run,
                segment: self.total,
            });
        }
        let live = holder.is_live();
        let firsts = self.chunk_runs_for(run);
        if firsts.len() < pieces as usize {
            return Err(SlotError::NoChunkRun {
                run,
                pieces,
                free_runs: u32::try_from(firsts.len()).unwrap_or(u32::MAX),
                free_chunks: self.free_chunks(),
            });
        }
        let mut taken = Vec::with_capacity((pieces * run * spc) as usize);
        for &first in &firsts[..pieces as usize] {
            for chunk in first..first + run {
                self.open_at(chunk, shape, WHOLE);
                self.fill(chunk, live, u64::from(spc), &mut taken);
            }
        }
        if !taken.is_empty() {
            *self.holders.entry(holder).or_default() += taken.len() as u64;
        }
        Ok(taken)
    }

    /// Adds `holder`'s reference to slots someone already holds.
    #[track_caller]
    pub fn share(&mut self, holder: Holder, slots: &[Slot]) {
        let live = holder.is_live();
        for &slot in slots {
            let (state, at) = self.locate(slot);
            let was = state.refs[at];
            assert!(was.live + was.cache > 0, "{slot:?} is not held");
            let mut now = was;
            if live {
                now.live += 1;
            } else {
                now.cache += 1;
            }
            state.refs[at] = now;
            state.reclassify(was, now);
        }
        if !slots.is_empty() {
            *self.holders.entry(holder).or_default() += slots.len() as u64;
        }
    }

    /// Notes that a fire at `epoch` touches `slots`: once let go, they wait
    /// for it.
    pub fn touch(&mut self, slots: &[Slot], epoch: u64) {
        for &slot in slots {
            let (state, at) = self.locate(slot);
            let refs = &mut state.refs[at];
            refs.touched = refs.touched.max(epoch);
        }
    }
}
