//! The layer fill of a routed bank whose experts the pool does not all
//! seat ([`crate::run::ExpertFill`]): the experts a fire routes to are seated
//! in the weight cache's floor ring from the serving file before the select
//! reads them, through [`Pools::ring_seat`]. Each fill is a part of the fire
//! of its own on the pools' commit sequence: the routes were read back after
//! `sync_for_host` drained the queue, so every earlier part has landed.
//!
//! A layer's predicted routes are seated ahead of it ([`PoolFill::prefetch`]):
//! at the drain before a layer's select, the next layer's predicted experts
//! are seated and their bytes copied in apart while the device runs on. At
//! most one prefetch is in flight; every fill lands it first, and so does
//! the fire's end, so no slot it writes is read or reseated before its
//! bytes are in.

use crate::store::Pools;
use crate::store::Prefetch;

/// [`crate::run::ExpertFill`] over a load's pools.
pub(crate) struct PoolFill<'a> {
    pools: &'a Pools,
    /// The prefetch whose copy is running, if any.
    inflight: std::cell::RefCell<Option<Prefetch>>,
    /// The commit every commit up to which had landed at the last fill: a
    /// prefetch beside it must keep what that fill seated.
    landed: std::cell::Cell<u64>,
}

impl<'a> PoolFill<'a> {
    pub(crate) fn new(pools: &'a Pools) -> Self {
        Self {
            pools,
            inflight: std::cell::RefCell::new(None),
            landed: std::cell::Cell::new(pools.commit_seq()),
        }
    }

    /// Lands the prefetch in flight, if any.
    fn land(&self) -> Result<(), String> {
        match self.inflight.borrow_mut().take() {
            Some(prefetch) => self
                .pools
                .land_prefetch(prefetch)
                .map_err(|e| format!("landing a prefetch: {e}")),
            None => Ok(()),
        }
    }
}

impl Drop for PoolFill<'_> {
    fn drop(&mut self) {
        if let Err(why) = self.land() {
            tracing::warn!(backend = "metal", %why, "a prefetch left at the fire's end failed");
        }
    }
}

impl crate::run::ExpertFill for PoolFill<'_> {
    fn experts(&self, param: usize) -> Option<u32> {
        self.pools
            .routed_bank(param)
            .filter(|bank| bank.ring)
            .map(|bank| bank.experts)
    }

    fn fill(&self, param: usize, experts: &[i32]) -> Result<(), String> {
        let bank = self
            .pools
            .routed_bank(param)
            .ok_or_else(|| format!("param {param} is no routed bank a cache streams"))?;
        self.land()?;
        let atoms = atoms_of(bank.first_atom, bank.pieces, experts);
        let landed = self.pools.commit_seq();
        self.landed.set(landed);
        let seq = self.pools.next_commit_seq();
        self.pools
            .ring_seat(param, &atoms, seq, landed)
            .map_err(|e| {
                format!(
                    "seating {} routed experts of param {param}: {e}",
                    experts.len()
                )
            })
    }

    fn prefetch(&self, param: usize, experts: &[i32]) -> Result<(), String> {
        let Some(bank) = self.pools.routed_bank(param).filter(|bank| bank.ring) else {
            return Ok(());
        };
        self.land()?;
        let atoms = atoms_of(bank.first_atom, bank.pieces, experts);
        // Its own commit, behind the fill before it: what that fill seated
        // has not landed (its select runs after), so the prefetch keeps it.
        let seq = self.pools.next_commit_seq();
        let started = self
            .pools
            .ring_prefetch(param, &atoms, seq, self.landed.get())
            .map_err(|e| format!("prefetching {} experts of param {param}: {e}", experts.len()))?;
        *self.inflight.borrow_mut() = started;
        Ok(())
    }

    fn rows(&self, param: usize) -> Option<u64> {
        self.pools
            .row_bank(param)
            .filter(|bank| bank.ring)
            .map(|bank| bank.rows)
    }

    fn fill_rows(&self, param: usize, ids: &[i32]) -> Result<(), String> {
        let bank = self
            .pools
            .row_bank(param)
            .ok_or_else(|| format!("param {param} is no table a cache streams by its rows"))?;
        let atoms = blocks_of(bank.first_atom, ids, bank.rows, bank.block_rows);
        if atoms.is_empty() {
            return Ok(());
        }
        self.land()?;
        let landed = self.pools.commit_seq();
        self.landed.set(landed);
        let seq = self.pools.next_commit_seq();
        self.pools
            .ring_seat(param, &atoms, seq, landed)
            .map_err(|e| format!("seating {} row blocks of param {param}: {e}", atoms.len()))?;
        match self.pools.first_unseated(param, &atoms) {
            None => Ok(()),
            Some(block) => Err(format!(
                "the gather of table param {param} reads row block {block}, which no slot holds \
                 after its fill: a fire's rows are read from slots only, never a window over \
                 the serving file"
            )),
        }
    }

    fn unseated(&self, param: usize, experts: &[i32]) -> Option<i32> {
        let bank = self.pools.routed_bank(param)?;
        let atoms = atoms_of(bank.first_atom, bank.pieces, experts);
        let atom = self.pools.first_unseated(param, &atoms)?;
        Some(((atom - bank.first_atom) / bank.pieces.max(1)) as i32)
    }
}

/// The atoms of the blocks of `block_rows` rows the row `ids` name, each
/// once and ascending, past the table's first atom `first` in its shape; an
/// id outside `0..rows` names none.
fn blocks_of(first: u32, ids: &[i32], rows: u64, block_rows: u32) -> Vec<u32> {
    let mut blocks: Vec<u32> = ids
        .iter()
        .filter_map(|&id| u64::try_from(id).ok().filter(|id| *id < rows))
        .map(|id| first + (id / u64::from(block_rows.max(1))) as u32)
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    blocks
}

/// The atoms of `experts` of a layer whose first atom is `first`, `pieces`
/// atoms an expert: `first + e * pieces + p`.
fn atoms_of(first: u32, pieces: u32, experts: &[i32]) -> Vec<u32> {
    experts
        .iter()
        .flat_map(|&e| {
            let at = first + e as u32 * pieces;
            at..at + pieces
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_experts_atoms_are_its_pieces_past_its_layers_first() {
        assert_eq!(super::atoms_of(768, 2, &[0, 3]), vec![768, 769, 774, 775]);
    }

    #[test]
    fn a_gathers_rows_name_their_blocks_once() {
        assert_eq!(
            super::blocks_of(0, &[9, 0, 17, 8, -1, 40], 40, 8),
            vec![0, 1, 2]
        );
        assert_eq!(super::blocks_of(0, &[5, 5, 3], 6, 1), vec![3, 5]);
        // A table laid after another in its shape: its blocks are its atoms.
        assert_eq!(super::blocks_of(100, &[5, 5, 3], 6, 1), vec![103, 105]);
    }
}
