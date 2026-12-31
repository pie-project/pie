//! The pool's sizes: chunks committed, reserved and held for state, the
//! activation's rungs, a fire's and the readouts' bytes, and the runs the
//! pool could hold.

use super::*;

impl SlotPool {
    // ---- accounting ----

    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    pub fn total_chunks(&self) -> u32 {
        self.total
    }

    pub fn reserved_chunks(&self) -> u32 {
        self.reserved
    }

    /// Chunks opened for a slot shape, waiting slots included.
    pub fn state_chunks(&self) -> u32 {
        self.held
    }

    /// The longest run of adjacent chunks any arrangement of the pool lays
    /// for state: inside one range of them, past the reserved chunks, below the
    /// narrowest rung's activation. A run longer is never laid, whatever
    /// moves.
    #[must_use]
    pub fn longest_run_most(&self) -> u32 {
        self.total.saturating_sub(self.reserved)
    }
}
