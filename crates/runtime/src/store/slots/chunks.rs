//! A chunk's own life: opened for a shape and class, filled, a slot given
//! back, closed.

use super::*;

impl SlotPool {
    #[track_caller]
    pub(super) fn locate(&mut self, slot: Slot) -> (&mut ShapeState, usize) {
        let meta = self.chunks[slot.chunk as usize];
        assert!(meta.shape != NO_SHAPE, "{slot:?} lies in a free chunk");
        let state = &mut self.shapes[meta.shape as usize];
        assert!(slot.index < state.spc(), "{slot:?} is past its chunk");
        let at = (meta.frame * state.spc() + slot.index) as usize;
        (state, at)
    }

    /// Opens the lowest free committed chunk for `shape`. The caller has
    /// checked the room.
    pub(super) fn open_chunk(&mut self, shape: ShapeId, class: u32) -> u32 {
        let chunk = self.open.first().expect("room was checked");
        self.open_at(chunk, shape, class);
        chunk
    }

    /// Opens free physical chunk `physical` for `shape`, to hold `class`
    /// ([`ChunkMeta::class`]); its logical id.
    #[track_caller]
    pub(super) fn open_at(&mut self, chunk: u32, shape: ShapeId, class: u32) {
        self.open.clear(chunk);
        debug_assert_eq!(self.chunks[chunk as usize].shape, NO_SHAPE);
        self.held += 1;
        let frame = self.shapes[shape as usize].open_frame();
        self.chunks[chunk as usize] = ChunkMeta {
            shape,
            frame,
            used: 0,
            class,
        };
    }

    /// Takes up to `want` of `chunk`'s lowest free slots.
    pub(super) fn fill(&mut self, chunk: u32, live: bool, want: u64, taken: &mut Vec<Slot>) {
        self.changes += 1;
        let meta = self.chunks[chunk as usize];
        let state = &mut self.shapes[meta.shape as usize];
        let base = meta.frame as usize * state.words;
        let mut got = 0u32;
        for word in 0..state.words {
            while state.free[base + word] != 0 && u64::from(got) < want {
                let bits = &mut state.free[base + word];
                let index = word as u32 * WORD + bits.trailing_zeros();
                *bits &= *bits - 1;
                let refs = state.ref_at(meta.frame, index);
                let was = *refs;
                *refs = SlotRefs {
                    live: u32::from(live),
                    cache: u32::from(!live),
                    touched: 0,
                };
                let now = *refs;
                state.reclassify(was, now);
                taken.push(Slot { chunk, index });
                got += 1;
            }
            if u64::from(got) == want {
                break;
            }
        }
        let now = meta.used + got;
        state.reposition(chunk, meta.class, meta.used, now);
        self.chunks[chunk as usize].used = now;
    }

    pub(super) fn give_back(&mut self, slot: Slot) {
        self.changes += 1;
        let meta = self.chunks[slot.chunk as usize];
        let state = &mut self.shapes[meta.shape as usize];
        let (word, bit) = Bits::locate(slot.index);
        let at = meta.frame as usize * state.words + word;
        debug_assert_eq!(state.free[at] & bit, 0, "{slot:?} freed twice");
        state.free[at] |= bit;
        let now = meta.used - 1;
        state.reposition(slot.chunk, meta.class, meta.used, now);
        self.chunks[slot.chunk as usize].used = now;
        if now == 0 {
            state.spare.push(meta.frame);
            self.close_chunk(slot.chunk);
        }
    }

    pub(super) fn close_chunk(&mut self, chunk: u32) {
        self.chunks[chunk as usize] = FREE_CHUNK;
        self.held -= 1;
        self.open.set(chunk);
        self.given.give();
    }

    // ---- the span backed on demand ----
}
