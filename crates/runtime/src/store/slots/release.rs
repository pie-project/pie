//! Giving slots back: release, and the room signal it tells.

use super::*;

impl SlotPool {
    /// Drops `holder`'s reference on each of `slots`. A slot no one holds
    /// any more is free.
    #[track_caller]
    pub fn release(&mut self, holder: Holder, slots: &[Slot]) {
        let live = holder.is_live();
        let mut immediate = Vec::new();
        for &slot in slots {
            let (state, at) = self.locate(slot);
            let was = state.refs[at];
            let mut now = was;
            if live {
                assert!(
                    now.live > 0,
                    "{slot:?} has no live reference of {holder:?} to drop"
                );
                now.live -= 1;
            } else {
                assert!(now.cache > 0, "{slot:?} has no cache reference to drop");
                now.cache -= 1;
            }
            state.refs[at] = now;
            state.reclassify(was, now);
            if now.live + now.cache == 0 {
                immediate.push(slot);
            }
        }
        if !slots.is_empty() {
            let count = self
                .holders
                .get_mut(&holder)
                .expect("a holder releases only what it holds");
            *count -= slots.len() as u64;
            if *count == 0 {
                self.holders.remove(&holder);
            }
        }
        let freed = !immediate.is_empty();
        for slot in immediate {
            self.give_back(slot);
        }
        if freed {
            self.slots_freed();
        }
    }

    /// What is held in the first slot of each pair is held in the second
    /// from here on, by all who hold it (a cache entry beside the store),
    /// and the first is free. `taker` took the second for the move alone.
    pub fn move_holds(&mut self, taker: Holder, moves: &[(Slot, Slot)]) {
        for &(from, to) in moves {
            let (state, at) = self.locate(from);
            let held = std::mem::take(&mut state.refs[at]);
            state.reclassify(held, SlotRefs::default());
            let (state, at) = self.locate(to);
            let taken = std::mem::replace(&mut state.refs[at], held);
            state.reclassify(taken, held);
            self.give_back(from);
        }
        if !moves.is_empty() {
            let count = (self.holders.get_mut(&taker)).expect("it took the slots moved to");
            *count -= moves.len() as u64;
            self.slots_freed();
        }
    }

    /// Calls `signal` with this pool's counts each time slots come free
    /// ([`RoomGiven::signal`]), once a release however many
    /// came: set once, by the planner of the engine this pool backs, its
    /// tier and the shape whose free slots it counts.
    pub fn set_room_signal(&self, signal: RoomSignal, tier: RoomTier, counts: Option<ShapeId>) {
        let _ = self.given.signal.set((signal, tier, counts));
    }

    pub(super) fn slots_freed(&self) {
        if let Some((signal, tier, counts)) = self.given.signal.get() {
            (signal.0)(RoomCount {
                tier: *tier,
                chunks: u64::from(self.free_chunks()),
                slots: counts.map_or(0, |shape| self.available(shape)),
            });
        }
    }
}
