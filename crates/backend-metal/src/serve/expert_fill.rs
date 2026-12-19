//! The layer fill of a routed bank whose experts the pool does not all
//! seat ([`crate::run::ExpertFill`]): the experts a fire routes to are seated
//! in the weight cache's floor ring from the serving file before the select
//! reads them, through [`Pools::ring_seat`]. Each fill is a part of the fire
//! of its own on the pools' commit sequence: the routes were read back after
//! `sync_for_host` drained the queue, so every earlier part has landed.

use crate::store::Pools;
use engine::chunk::ShapeId;

/// [`crate::run::ExpertFill`] over a load's pools.
pub(crate) struct PoolFill<'a> {
    pub pools: &'a Pools,
    /// The bytes its fills read from the serving file.
    pub read: &'a std::cell::Cell<u64>,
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
        let atoms = atoms_of(bank.first_atom, bank.pieces, experts);
        let landed = self.pools.commit_seq();
        let seq = self.pools.next_commit_seq();
        let read = self
            .pools
            .ring_seat(param, &atoms, seq, landed)
            .map_err(|e| {
                format!(
                    "seating {} routed experts of param {param}: {e}",
                    experts.len()
                )
            })?;
        self.read.set(self.read.get() + read);
        Ok(())
    }

    fn rows(&self, param: usize) -> Option<(u64, ShapeId)> {
        self.pools
            .row_bank(param)
            .filter(|bank| bank.ring)
            .map(|bank| (bank.rows, bank.cache))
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
        let landed = self.pools.commit_seq();
        let seq = self.pools.next_commit_seq();
        let read = self
            .pools
            .ring_seat(param, &atoms, seq, landed)
            .map_err(|e| format!("seating {} row blocks of param {param}: {e}", atoms.len()))?;
        self.read.set(self.read.get() + read);
        match self.pools.first_unseated(param, &atoms) {
            None => Ok(()),
            Some(block) => Err(format!(
                "the gather of table param {param} reads row block {block}, which no slot holds \
                 after its fill: a fire's rows are read from slots only, never a window over \
                 the serving file"
            )),
        }
    }

    fn vacant(&self, param: usize) -> Option<u64> {
        self.pools.ring_vacant_at(param)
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
