//! Weight slots: the routed experts and token-id-gathered table rows (PLE)
//! a model may stream, kept in the chunk pool as read-only slots a weight
//! cache holds.
//!
//! The compiler marks a weight streamable from the op that reads it: read
//! only by a router-selected MoE op, its atom is an expert
//! ([`WeightKind::Expert`]); read only by a token-id row gather, a block of
//! rows ([`WeightKind::Rows`]). Everything else stays resident as today and
//! is never stated here.
//!
//! The runtime decides which atoms are resident, a governor tick at a time,
//! from the use record the engine reports ([`crate::WeightCache::uses`]),
//! and tells the engine the whole set ([`crate::WeightCache::set_residency`]).
//! A use of an atom that is not resident is the engine's to serve: it streams
//! the atom through one of the shape's staging slots and drops it. The
//! runtime never inserts on a miss.

use serde::{Deserialize, Serialize};

use super::ShapeId;

/// What one atom of a streamable weight is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightKind {
    /// One routed expert of one MoE layer, every plane of it.
    Expert,
    /// A block of rows of a table a token-id gather reads (per-layer
    /// embeddings).
    Rows,
}

/// One streamable weight's slot shape. Its slots come from the shared pool,
/// `slots_per_chunk` to a chunk, under an id in the same space as the state
/// shapes' ([`super::ChunkFacts::shapes`]) and apart from them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightShape {
    pub id: ShapeId,
    pub kind: WeightKind,
    /// What one atom takes.
    pub slot_bytes: u64,
    pub slots_per_chunk: u32,
    /// The atoms there are, numbered `0..count` (an expert of a layer is
    /// `layer * experts + expert`; a row block is its index).
    pub count: u32,
    /// The staging slots a fire cannot run without: for experts, the top-k
    /// of the current layer and of the next (a double buffer); for rows,
    /// the rows of one fire. Held whatever the pressure.
    pub floor_slots: u32,
    /// The trace's name for the weight, for logs.
    #[serde(default)]
    pub name: String,
    /// Where the load itself seated the shape's atoms, if it did: atom `a`
    /// lies in slot ref `seated + a`, filled and read by the engine's fires
    /// from the load on (its chunks are `seated / slots_per_chunk` through
    /// `(seated + count - 1) / slots_per_chunk`, the shape's alone). A
    /// runtime that holds the weights claims exactly these slots and names
    /// them in its first residency, so no atom moves; one it names
    /// elsewhere the engine fills again.
    #[serde(default)]
    pub seated: Option<u32>,
    /// A shape the engine fills itself (0: one the runtime names atoms of):
    /// the engine keeps its floor in slots of its own and caches its atoms,
    /// least recently read evicted, filling each miss from its serving
    /// file. The runtime names none of its atoms and never holds it whole;
    /// it may lend the cache up to this many slots of pool chunks no state
    /// needs, as the shape's `staging` in a residency, and take any of them
    /// back with a residency that leaves them out (the atoms in them are
    /// filled again on their next read). Its `floor_slots` are the slots
    /// one fire reads, which the engine holds itself: the runtime claims
    /// none of them, and weighs a loan by them (what a fire reads of the
    /// shape, not what the shape holds in all).
    #[serde(default)]
    pub lendable: u32,
    /// The part of a weight the pool could not hold whole, its rest being on
    /// the device outside the pool: the runtime lends it the chunks no state
    /// needs and state takes them back, where a shape held whole for life
    /// would leave conversations only what the weights do not take.
    #[serde(default)]
    pub reclaimable: bool,
    /// The most staging slots one read of the shape's atoms uses (a layer's
    /// experts), for an engine that copies the atoms it misses on before the
    /// op that reads them more than once; 0 for one that does not. Past the
    /// floor they are a runtime's to lend, from chunks no state needs, and
    /// to take back: with fewer, the engine reads what they do not seat where
    /// it lies.
    #[serde(default)]
    pub staged: u32,
}

impl WeightShape {
    /// Every atom resident: the bytes the weight takes unstreamed.
    #[must_use]
    pub fn all_bytes(&self) -> u64 {
        self.slot_bytes.saturating_mul(u64::from(self.count))
    }

    #[must_use]
    pub fn floor_bytes(&self) -> u64 {
        self.slot_bytes.saturating_mul(u64::from(self.floor_slots))
    }
}

/// Whether a pool of `chunks` holds `weights` chunks of streamable weights
/// for the load's life: beside them it keeps the chunks one fire's rows take
/// (`fire`, [`super::ChunkFacts::fire_chunks`]; one at least). A pool short
/// of that would hold weights no fire of the load's widest can run over, so
/// it streams them. The one test the engine that seats its weights before
/// the runtime names any and the runtime both read, over the chunks each
/// may name.
#[must_use]
pub const fn holds_whole(chunks: u32, weights: u32, fire: u32) -> bool {
    let beside = if fire == 0 { 1 } else { fire };
    weights.saturating_add(beside) <= chunks
}

/// One atom of one weight shape.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct WeightAtom {
    pub shape: ShapeId,
    pub atom: u32,
}

/// An atom resident in pool slot `slot` (a slot ref of its shape).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentWeight {
    pub atom: WeightAtom,
    pub slot: u32,
}

/// Where every streamable weight stands from the next fire on: the whole
/// set, not a change. An atom not named here is not resident, and its slot
/// may hold something else by the next fire.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightResidency {
    /// `(shape, slot refs)`: each shape's staging slots, what a miss
    /// streams through.
    pub staging: Vec<(ShapeId, Vec<u32>)>,
    /// The resident atoms, by atom.
    pub resident: Vec<ResidentWeight>,
    /// Whether the set is held for the load's life: every atom named here
    /// stays where it is named, and none is evicted (a deployment that does
    /// not stream its weights). An engine may then read a weight whose
    /// atoms are all named as it reads one that never left the device, and
    /// drop the copy it would refill an evicted atom from. A held set is
    /// never followed by one that names fewer atoms.
    #[serde(default)]
    pub held: bool,
}

/// How often fires read each atom since the engine last said, misses
/// included: `(atom, reads)`, each atom at most once.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightUses {
    pub uses: Vec<(WeightAtom, u32)>,
    /// Where each weight shape's atoms lie as this is answered, for an
    /// engine that counts them: a statistic, which residency does not read.
    #[serde(default)]
    pub held: Vec<WeightHeld>,
}

/// A weight shape's atoms by where a fire reads them now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightHeld {
    pub shape: ShapeId,
    /// Atoms in a slot of the pool.
    pub resident: u32,
    /// Atoms read from the host copy, or streamed through staging.
    pub host: u32,
}

/// The experts a fire's `routes` name, each once and ascending: what a
/// backend that seats a routed bank's experts by the fire's routes copies in
/// before its select reads them (CUDA's staged experts, Metal's layer fill).
/// A route outside `0..experts` (a pad row's leftover, a sink's) names none.
#[must_use]
pub fn routed_experts(routes: &[i32], experts: u32) -> Vec<i32> {
    let mut named: Vec<i32> = routes
        .iter()
        .copied()
        .filter(|e| u32::try_from(*e).is_ok_and(|e| e < experts))
        .collect();
    named.sort_unstable();
    named.dedup();
    named
}

#[cfg(test)]
mod routed_tests {
    use super::{holds_whole, routed_experts};

    /// Weights that fit with a chunk to spare are not held where the widest
    /// fire's rows do not fit beside them; an engine that states no fire
    /// keeps one chunk.
    #[test]
    fn a_pool_holds_its_weights_only_beside_a_fires_rows() {
        assert!(holds_whole(110, 100, 10));
        assert!(!holds_whole(109, 100, 10));
        assert!(holds_whole(101, 100, 0));
        assert!(!holds_whole(100, 100, 0));
    }

    #[test]
    fn routes_name_each_expert_once_and_pads_name_none() {
        assert_eq!(routed_experts(&[5, 2, 5, -1, 9, 2, 8], 9), vec![2, 5, 8]);
        assert!(routed_experts(&[-1, 9, 12], 9).is_empty());
        assert_eq!(routed_experts(&[0, 0, 0], 1), vec![0]);
    }
}
