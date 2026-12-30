//! What the pool holds, read: a slot's ref and chunk, free and partial room
//! by shape, what fits, the demand, and the waiters short of room.

use super::*;

impl SlotPool {
    /// Committed chunks neither held nor set aside for activation, and
    /// below the ceiling ([`Self::set_ceiling`]): a committed chunk the
    /// engine binds none of yet is no room, so the walker commits ahead
    /// of a waiter rather than count it. No more than the device budget
    /// leaves ([`Self::budget_room`]): the one bound every take and every
    /// read of the room (the planner's included) goes by.
    pub fn headroom(&self) -> u32 {
        self.total
            .saturating_sub(self.reserved + self.held)
            .min(self.budget_room())
    }

    /// The chunks the device budget leaves for state past what is held
    /// ([`Self::set_budget`]); `u32::MAX` with no budget stated.
    #[must_use]
    pub fn budget_room(&self) -> u32 {
        self.budget
            .as_ref()
            .and_then(StateBudget::chunks)
            .map_or(u32::MAX, |chunks| chunks.saturating_sub(self.held))
    }

    /// Binds the pool's room to `budget` from now on. A pool bound already
    /// keeps its budget: whether this one took.
    pub fn set_budget(&mut self, budget: StateBudget) -> bool {
        if self.budget.is_some() {
            return false;
        }
        self.budget = Some(budget);
        true
    }

    /// The budget moved: the room it leaves moved with it, told as room
    /// given back is (a count, the waiters' wake, the room signal), so a
    /// head short under the old budget is planned on the new one and no
    /// reader of the room needs the budget's own figure.
    pub fn budget_moved(&self) {
        self.given.give();
        self.slots_freed();
    }

    pub fn shape(&self, shape: ShapeId) -> Option<&SlotShape> {
        self.shapes.get(shape as usize).map(|state| &state.shape)
    }

    /// The engine's slot reference: `chunk * slots_per_chunk + index`.
    pub fn slot_ref(&self, slot: Slot) -> u32 {
        let shape = self.chunks[slot.chunk as usize].shape;
        slot.chunk * self.shapes[shape as usize].spc() + slot.index
    }

    /// The slots chunk `chunk` (logical) holds or keeps for an epoch: 0 for
    /// a free chunk.
    #[must_use]
    pub fn chunk_used(&self, chunk: u32) -> u32 {
        self.chunks.get(chunk as usize).map_or(0, |meta| meta.used)
    }

    /// The open chunks a guest's state may take ([`Self::chunk_runs_for`]'s):
    /// below the activation the rung lends and the ceiling.
    #[must_use]
    pub fn state_open_chunks(&self) -> Vec<u32> {
        self.open.iter_in(0, self.total).collect()
    }

    /// Whether `slot` of `shape` is handed out: its chunk open for the shape
    /// and the slot not free in it (held, or waiting on a fire's epoch).
    pub fn is_held(&self, shape: ShapeId, slot: Slot) -> bool {
        let Some(meta) = self.chunks.get(slot.chunk as usize) else {
            return false;
        };
        let Some(state) = self.shapes.get(shape as usize) else {
            return false;
        };
        if meta.shape != shape || slot.index >= state.spc() {
            return false;
        }
        let word = meta.frame as usize * state.words + (slot.index / WORD) as usize;
        state.free[word] & (1 << (slot.index % WORD)) == 0
    }

    /// Slots `holder` holds references on.
    pub fn held_by(&self, holder: &Holder) -> u64 {
        self.holders.get(holder).copied().unwrap_or(0)
    }

    /// References on `slot`: `(working sets and snapshots, cache entries)`.
    pub fn refs(&self, slot: Slot) -> (u32, u32) {
        let meta = self.chunks[slot.chunk as usize];
        if meta.shape == NO_SHAPE {
            return (0, 0);
        }
        let shape = &self.shapes[meta.shape as usize];
        let refs = shape.refs[(meta.frame * shape.spc() + slot.index) as usize];
        (refs.live, refs.cache)
    }

    /// Free chunks a shape could open now without breaking the budget.
    pub fn free_chunks(&self) -> u32 {
        self.open.count.min(self.headroom())
    }

    /// Free slots `shape` could take now without breaking the budget.
    /// Free slots of `shape` in its partly filled chunks: what a take of
    /// its slots fills before it opens a chunk.
    #[must_use]
    pub fn partial_free(&self, shape: ShapeId) -> u64 {
        self.shapes
            .get(shape as usize)
            .map_or(0, |state| state.partial_free)
    }

    pub fn available(&self, shape: ShapeId) -> u64 {
        let Some(state) = self.shapes.get(shape as usize) else {
            return 0;
        };
        let chunks = self.free_chunks();
        state.partial_free + u64::from(chunks) * u64::from(state.spc())
    }

    /// Whether every `(shape, slots)` of `needs` could be taken at once:
    /// each shape's partly filled chunks first, then free chunks, which the
    /// shapes share.
    pub fn fits(&self, needs: &[(ShapeId, u64)]) -> bool {
        let room = u64::from(self.free_chunks());
        let mut chunks = 0u64;
        for &(shape, slots) in needs {
            let Some(state) = self.shapes.get(shape as usize) else {
                return slots == 0;
            };
            chunks += slots
                .saturating_sub(state.partial_free)
                .div_ceil(u64::from(state.spc()));
        }
        chunks <= room
    }

    pub(in crate::store) fn chunks_for(&self, needs: &[(ShapeId, u64)]) -> Option<u64> {
        let mut chunks = 0u64;
        for &(shape, slots) in needs {
            let Some(state) = self.shapes.get(shape as usize) else {
                if slots == 0 {
                    continue;
                }
                return None;
            };
            chunks += slots
                .saturating_sub(state.partial_free)
                .div_ceil(u64::from(state.spc()));
        }
        Some(chunks)
    }

    pub fn shape_demand(&self, shape: ShapeId) -> ShapeDemand {
        self.shapes
            .get(shape as usize)
            .map_or_else(ShapeDemand::default, |state| ShapeDemand {
                live: state.live,
                cached: state.cached,
                waiting: state.waiting,
            })
    }

    /// Demand counted slot by slot: what is live, and what is wanted.
    pub fn demand(&self) -> Demand {
        self.shapes.iter().fold(Demand::default(), |demand, state| {
            let bytes = state.shape.slot_bytes;
            Demand {
                live: demand.live + state.live * bytes,
                wanted: demand.wanted + (state.live + state.cached + state.waiting) * bytes,
            }
        })
    }

    /// Records that `waiter` is parked short `slots` of `shape`, replacing
    /// what it was short before.
    pub fn wait(&mut self, waiter: u64, shape: ShapeId, slots: u64) {
        self.unwait(waiter);
        if let Some(state) = self.shapes.get_mut(shape as usize) {
            state.waiting += slots;
            self.waiters.insert(waiter, (shape, slots));
        }
    }

    /// Whether no holder holds a slot of the pool: no working set, cache
    /// entry, snapshot, store table or weight lies in any chunk.
    pub fn holds_nothing(&self) -> bool {
        self.holders.is_empty()
    }

    /// Whether any waiter is parked short of a slot.
    pub fn waiting(&self) -> bool {
        self.shapes.iter().any(|state| state.waiting > 0)
    }

    pub fn unwait(&mut self, waiter: u64) {
        if let Some((shape, slots)) = self.waiters.remove(&waiter) {
            self.shapes[shape as usize].waiting -= slots;
        }
    }

    // ---- slots ----

    /// The times a chunk came open to state so far.
    #[must_use]
    pub fn room_gives(&self) -> u64 {
        self.given.gives.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The takes, gives and moves of slots so far: unmoved, the pool reads
    /// as it did.
    #[must_use]
    pub fn room_changes(&self) -> u64 {
        self.changes
    }
}
