//! The layer fill of a routed bank whose experts the pool does not all
//! seat ([`crate::run::ExpertFill`]): the experts a fire routes to are seated
//! in the weight cache's floor ring from the serving file before the select
//! reads them, through [`Pools::ring_seat`]. Each fill is a part of the fire
//! of its own on the pools' commit sequence: the routes were read back after
//! `sync_for_host` drained the queue, so every earlier part has landed.

use crate::store::Pools;

/// [`crate::run::ExpertFill`] over a load's pools.
pub(crate) struct PoolFill<'a> {
    pub pools: &'a Pools,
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
        self.pools
            .ring_seat(param, &atoms, seq, landed)
            .map_err(|e| {
                format!(
                    "seating {} routed experts of param {param}: {e}",
                    experts.len()
                )
            })
    }

    fn unseated(&self, param: usize, experts: &[i32]) -> Option<i32> {
        let bank = self.pools.routed_bank(param)?;
        let atoms = atoms_of(bank.first_atom, bank.pieces, experts);
        let atom = self.pools.first_unseated(param, &atoms)?;
        Some(((atom - bank.first_atom) / bank.pieces.max(1)) as i32)
    }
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
}
