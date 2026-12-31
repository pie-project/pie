//! The weight cache (CONTRACT: `ChunkFacts::weights`, `WeightCache::set_residency`,
//! `WeightCache::uses`) on unified memory: token-id-gathered table rows and
//! routed experts in read-only pool slots, read through tables of GPU
//! addresses.
//!
//! **Rows.** A table read only by the plain embedding gather, bf16, out of the
//! checkpoint, is stated as a [`WeightKind::Rows`] shape when the compiler's
//! on-device Metal recipe gives it (alone, or with the tables gathered alike:
//! gemma's per-layer tables) a rows slot. Its atoms are blocks of
//! `block_rows` token ids; a slot holds one block of every table of the
//! group, table after table (each table's `block_rows` rows laid as in the
//! table, so a row is read the same way wherever its block lies). The gather
//! (`gather/embed.metal`) reads a row through its block's address.
//!
//! **Experts.** A dense bf16 bank read only at the `bank` port of a plain
//! routed select (no bias, not quantized) is streamed an expert at a time
//! when the recipe gives its layer an expert slot of one piece and every bank
//! of every layer of the slot qualifies. The on-device recipe cuts an expert
//! larger than the chunk into `pieces` slots on its banks' output axis
//! (piece `j` holds rows `j * ceil(N / pieces) ..` of each bank's `N`): atom
//! `(layer * experts + expert) * pieces + piece`, a slot holding that piece
//! of each of the layer's banks, back to back in the recipe's order. The
//! select (`linear/moe/select.metal`) reads an output row of an expert
//! through its piece's address; a layer's reads are counted at its first
//! bank, an expert at a time, and reported for every piece of it.
//!
//! **The host copy is the weight itself, read in place.** Metal memory is
//! unified, so there is no pinned staging copy as on CUDA: an atom no slot
//! holds is read from the weight's own place (the address table names it).
//! A cold load lands each streamed weight in an allocation of its own
//! (`Weights::hosted`), so it can be given back; a warm load reads it out of
//! the checkpoint's mapped window, which the load keeps for its other
//! planes. The kernels bind only the address table under a table (never the
//! weight), so no recorded program holds the weight, and dropping it needs
//! no re-arm.
//!
//! **Residency** (`WeightCache::set_residency`): every frame drains, the atoms
//! newly named a slot are blitted from the weight into their slots, and every
//! address table is rewritten on the host before the next fire. Evacuation
//! rewrites them again. A use of an atom that is not named reads the weight
//! in place (no staging slot: on unified memory the in-place read is the
//! stream). **Held** (`WeightResidency::held`, a deployment that does not
//! stream) with every atom of every shape named is the fast path: every
//! read lands in the pool, and each weight's own allocation (the cold road's)
//! is given back; from then on a set naming a new slot for an atom, or a set
//! that is not held, is refused. The kernels do not change between the cases:
//! one kernel reads through the table whatever the entries say, and reads
//! the contiguous weight where nothing is stated, so a load that states no
//! shape runs the kernels it ran before the cache.
//!
//! The address tables and hit counters are buffers the kernels bind; a
//! weight's own allocation is reached only through addresses, so it is kept
//! in the queue's residency set while it is read (the pool's sparse buffer
//! is in that set already). A device without that set (not Metal 4) states
//! no weight shape.

use crate::kernels_metal::Tensor;
use crate::kernels_metal::gather::RowTable;
use crate::kernels_metal::linear::moe::ExpertTable;
use std::sync::atomic::Ordering;

use engine::chunk::{ShapeId, WeightAtom, WeightHeld, WeightKind, WeightShape};

/// The address table a streamed weight is read through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Streamed {
    Rows(RowTable),
    Experts(ExpertTable),
    /// A quantized routed bank's planes (codes, scales, zero points, its
    /// select's bias), at its codes param.
    Bank(crate::kernels_metal::linear::moe::BankTable),
    /// A quantized table's planes (codes, scales, zero points), at its
    /// codes param.
    BankRows(crate::kernels_metal::gather::BankRows),
}
use poem_compiler::chunk::ChunkRecipe;
use poem_ir::{Def, Operands, Operation, Trace};

use crate::device::alloc::{Slab, slab_address};
use crate::device::ctx::Frame;
use crate::device::handles::Binding;
use crate::device::{Buffer, Context, Handles};
use crate::error::{Fault, Result};

/// The first weight shape's id: past the state shapes (the kv list, the
/// fixed record, up to four window lists, the rs list) and the guest shapes
/// (`layout::INSTANCE`, `layout::CHANNEL`).
pub const WEIGHTS: u32 = 10;

/// Whether every node of `trace` that reads param `at` is one `reads`
/// accepts, and one does.
fn read_only_by(trace: &Trace, at: usize, reads: impl Fn(&Operation) -> bool) -> bool {
    let mut inputs = Vec::new();
    let mut read = false;
    for node in &trace.nodes {
        inputs.clear();
        node.op.inputs(&mut inputs);
        let touches = inputs.iter().any(|v| {
            matches!(trace.values.get(v.0 as usize).map(|d| &d.def),
                Some(Def::Weight(w)) if *w as usize == at)
        });
        if !touches {
            continue;
        }
        if !reads(&node.op) {
            return false;
        }
        read = true;
    }
    read
}

/// Whether param `at` is read, and only by nodes other than a routed
/// select ([`poem_ir::Linear::IndexedMatmul`]).
fn read_off_the_selects(trace: &Trace, at: usize) -> bool {
    read_only_by(trace, at, |op| {
        !matches!(op, Operation::Linear(poem_ir::Linear::IndexedMatmul { .. }))
    })
}

/// The tables of `trace` this engine streams by their rows, in every load
/// (the runtime then holds or streams them as it does routed banks): read
/// only by the embedding gather, out of the checkpoint (as `backend-cuda`'s
/// `layout::streamed_rows`): a bf16 plane of its own with no companion, or
/// affine 4/8-bit codes (the gather `embed_gather.metal` reads through a
/// table) with their scales and zero points; or MXFP8 rows read side by
/// side ([`mxfp8_rows`]).
#[must_use]
pub fn streamed_rows(trace: &Trace) -> Vec<usize> {
    let mut tables = token_rows(trace);
    tables.extend(mxfp8_rows(trace));
    tables.sort_unstable();
    tables.dedup();
    tables
}

/// Whether a table of `rows` rows gathered over a vocabulary of `vocab`
/// holds it: all of it, or a tensor-parallel rank's band of a vocab-split
/// table (one of `vocab / rows` equal bands), which the gather guards at
/// its rows as it does the whole.
fn banded(vocab: u64, rows: u64) -> bool {
    rows > 0 && vocab >= rows && vocab.is_multiple_of(rows)
}

/// The MXFP8 tables of `trace` (e4m3 codes beside their e8m0 exponents, one
/// a 1x32 block of a row: an Engram table) read only by the side-by-side
/// gather (`embed_concat_mxfp8`), out of the checkpoint; with their
/// exponents: the whole table, or a tensor-parallel rank's band of it.
#[must_use]
pub fn mxfp8_rows(trace: &Trace) -> Vec<usize> {
    use poem_ir::Dtype;
    use poem_ir::Gather;
    use poem_ir::residency::{Residency, leads, residency};
    let classes = residency(trace);
    let weight = |id: &poem_ir::ValueId, at: usize| {
        matches!(trace.values.get(id.0 as usize).map(|d| &d.def),
            Some(Def::Weight(w)) if *w as usize == at)
    };
    let lead = leads(trace);
    let mut tables = Vec::new();
    for at in 0..trace.params.len() {
        let param = &trace.params[at];
        if !matches!(classes[at], Residency::Rows(_))
            || param.dtype != Dtype::E4m3
            || param.shape.len() != 2
        {
            continue;
        }
        let Some(exps) = (0..trace.params.len()).find(|&q| {
            q != at
                && lead[q] == at
                && trace.params[q].dtype == Dtype::E8m0
                && true
                && trace.params[q].shape.first() == param.shape.first()
        }) else {
            continue;
        };
        let gathered = |q: usize| {
            read_only_by(trace, q, |op| {
                matches!(op, Operation::Gather(Gather::Embed {
                    table,
                    scales: Some(scales),
                    weights: None,
                    concat: true,
                    vocab,
                    ..
                }) if weight(table, at)
                    && weight(scales, exps)
                    && banded(u64::from(*vocab), param.shape[0]))
            })
        };
        if gathered(at) && gathered(exps) {
            tables.extend([at, exps]);
        }
    }
    tables
}

/// [`streamed_rows`]' tables of bf16 or affine rows.
fn token_rows(trace: &Trace) -> Vec<usize> {
    use poem_ir::Dtype;
    use poem_ir::Gather;
    use poem_ir::residency::{Residency, leads, residency};
    let classes = residency(trace);
    let mut tables: Vec<usize> = (0..trace.params.len())
        .filter(|&at| {
            let param = &trace.params[at];
            matches!(classes[at], Residency::Rows(_))
                && (param.dtype == Dtype::Bf16 || affine_rows(param.dtype))
                && param.shape.len() == 2
                && read_only_by(trace, at, |op| {
                    matches!(op, Operation::Gather(Gather::Embed {
                        weights: None,
                        scales: None,
                        vocab,
                        ..
                    }) if u64::from(*vocab) == param.shape[0])
                })
        })
        .collect();
    let lead = leads(trace);
    let companions: Vec<usize> = (0..trace.params.len())
        .filter(|&at| {
            lead[at] != at
                && tables.contains(&lead[at])
                && trace.params[lead[at]].dtype != Dtype::Bf16
                && matches!(classes[at], Residency::Rows(_))
                && true
        })
        .collect();
    tables.extend(companions);
    tables.sort_unstable();
    tables
}

fn affine_rows(dtype: poem_ir::Dtype) -> bool {
    use poem_ir::Dtype::{U4g32, U4g64, U8g32, U8g64};
    matches!(dtype, U4g32 | U4g64 | U8g32 | U8g64)
}

/// Whether a routed bank stored as `dtype` is one every routed arm reads
/// through an expert table: affine codes at 64/{2,4,8}, 32/2, 128/2 and
/// MXFP4 (`crate::kernels_metal::linear::moe::BankTable`).
fn tabled_codes(dtype: poem_ir::Dtype) -> bool {
    use poem_ir::Dtype;
    matches!(
        dtype,
        Dtype::U4g64
            | Dtype::U8g64
            | Dtype::U8g32
            | Dtype::U2g64
            | Dtype::U2g32
            | Dtype::U2g128
            | Dtype::Mxfp4
    )
}

/// The routed banks of `trace` this engine streams an expert at a time:
/// planes out of the checkpoint read only at the `bank` port of a routed
/// select whose kernels read an expert table (as `backend-cuda`'s
/// `layout::streamed_experts`, before its recipe grouping, which
/// [`Shape::experts`] applies): a dense bf16 bank of a plain select (no
/// bias, not quantized), or a quantized bank ([`tabled_codes`]) of any
/// select of no `quant` scheme; with each quantized bank its companions
/// (scales, zero points) and its select's expert bias.
#[must_use]
pub fn streamed_experts(trace: &Trace) -> Vec<usize> {
    expert_banks(trace, |dtype, plain| {
        tabled_codes(dtype) || (dtype == poem_ir::Dtype::Bf16 && plain)
    })
}

/// Every routed bank of `trace`, whatever its codes: the planes read only
/// at the `bank` port of a routed select of no `quant` scheme, with each
/// quantized bank's companions and its select's expert bias. A fire reads
/// and multiplies these an expert at a time whether or not this engine
/// streams them ([`streamed_experts`] names the ones it does).
#[must_use]
pub fn routed_banks(trace: &Trace) -> Vec<usize> {
    expert_banks(trace, |_, _| true)
}

/// The expert banks `admit` keeps of their dtype and whether their select
/// is plain (no expert bias, not quantized).
fn expert_banks(trace: &Trace, admit: impl Fn(poem_ir::Dtype, bool) -> bool) -> Vec<usize> {
    use poem_ir::Linear;
    use poem_ir::residency::{Residency, leads, residency};
    let classes = residency(trace);
    let weight = |id: &poem_ir::ValueId, at: usize| {
        matches!(trace.values.get(id.0 as usize).map(|d| &d.def),
            Some(Def::Weight(w)) if *w as usize == at)
    };
    let expert = |at: usize| {
        let param = &trace.params[at];
        matches!(classes[at], Residency::Expert(_)) && param.shape.len() >= 2
    };
    let mut banks: Vec<usize> = (0..trace.params.len())
        .filter(|&at| {
            let dtype = trace.params[at].dtype;
            expert(at)
                && read_only_by(trace, at, |op| match op {
                    Operation::Linear(Linear::IndexedMatmul {
                        bank,
                        bias,
                        quantized,
                        quant: None,
                        ..
                    }) if weight(bank, at) => admit(dtype, bias.is_none() && !*quantized),
                    _ => false,
                })
        })
        .collect();
    // A quantized bank's companions, and its selects' expert biases.
    let quantized: Vec<usize> = banks
        .iter()
        .copied()
        .filter(|&at| trace.params[at].dtype != poem_ir::Dtype::Bf16)
        .collect();
    let lead = leads(trace);
    for (at, &plane) in lead.iter().enumerate() {
        if !expert(at) || banks.contains(&at) {
            continue;
        }
        let companion = plane != at && quantized.contains(&plane);
        let bias = trace.params[at].dtype == poem_ir::Dtype::Bf16
            && read_only_by(trace, at, |op| {
                matches!(op, Operation::Linear(Linear::IndexedMatmul {
                    bank,
                    bias: Some(bias),
                    quant: None,
                    ..
                }) if weight(bias, at) && quantized.iter().any(|&b| weight(bank, b)))
            });
        if companion || bias {
            banks.push(at);
        }
    }
    banks.sort_unstable();
    banks
}

/// Every param [`streamed_rows`] or [`streamed_experts`] names: the ones a
/// cold load lands in allocations of their own.
#[must_use]
pub fn streamed(trace: &Trace) -> Vec<usize> {
    let mut all = streamed_rows(trace);
    all.extend(streamed_experts(trace));
    all.sort_unstable();
    all.dedup();
    all
}

/// What `trace`'s weights demand of the device however the runtime runs the
/// weight cache, its params' stored bytes `plane_bytes` (aligned): every
/// weight no shape of `recipe` streams, whole, and of the streamable ones
/// only the floor each shape's slots keep; and the streamable weights'
/// whole bytes, which a held set seats in pool slots and a streaming one
/// reads a few atoms of at a time. A shape with a param the load computes
/// (`computed`) has no file to fill a slot from: it is kept whole.
#[must_use]
pub fn resident_demand(
    trace: &Trace,
    recipe: &ChunkRecipe,
    plane_bytes: &[u64],
    computed: impl Fn(usize) -> bool,
) -> (u64, u64) {
    let mut shapes = Shape::of(trace, recipe);
    shapes.retain(|shape| !shape.planes.iter().any(|plane| computed(plane.param)));
    let streamed: std::collections::BTreeSet<usize> = shapes
        .iter()
        .flat_map(|shape| shape.planes.iter().map(|plane| plane.param))
        .collect();
    let aligned = |at: usize| plane_bytes[at].next_multiple_of(crate::weights::ALIGN);
    let kept: u64 = (0..plane_bytes.len())
        .filter(|at| !streamed.contains(at))
        .map(aligned)
        .sum();
    let floor: u64 = shapes
        .iter()
        .map(|s| s.minimum_bytes(recipe.chunk_bytes))
        .sum();
    let streamable: u64 = streamed.iter().map(|&at| aligned(at)).sum();
    (kept + floor, streamable)
}

/// One weight's part of a shape. Its groups (row blocks, or a layer's
/// experts) are `stride` bytes apart in the weight's own copy, each cut into
/// `pieces` runs of `piece` bytes (an expert's rows on the output axis; a
/// row block is one piece); entry `i` (group `i / pieces`, piece
/// `i % pieces`) is atom `atom + i` and lies `at` bytes into that atom's
/// slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    pub param: usize,
    pub atom: u32,
    pub entries: u32,
    pub stride: u64,
    pub pieces: u32,
    pub piece: u64,
    /// Rows a piece (experts: on the output axis); rows a block (rows).
    pub piece_rows: u32,
    pub at: u64,
    /// The weight's bytes: the last group copies what is left of them.
    pub bytes: u64,
    /// Whether its reads are the atoms' use record.
    pub counts: bool,
    /// How the weight's bytes lie in the serving file where they are not
    /// its own bytes back to back there: a tensor-parallel rank's share of
    /// a plane the artifact stores whole ([`Share`]). An entry then reads
    /// the runs of the file its bytes of the share lie in, packed back to
    /// back into its slot ([`Plane::file_runs`]), so only a slot filled from
    /// the file holds it: nothing reads it in place. `None` (every load at
    /// one rank): each entry is the one run it always was.
    pub share: Option<Share>,
}

/// A tensor-parallel rank's share of a plane the serving artifact stores
/// whole, in the plane's own bytes: `outer` blocks `pitch` bytes apart
/// (the plane's axes ahead of the cut, row-major), and of each block the
/// runs `(start, len)` the rank holds, in the order it holds them. The
/// rank's weight is those runs back to back, block after block. A cut on
/// the plane's outermost axis (or one whose outer axes are all one wide)
/// is one block; a cut further in repeats in every block (an expert's
/// half of each row: one run a row of each expert).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Share {
    pub outer: u64,
    pub pitch: u64,
    pub runs: Vec<(u64, u64)>,
}

impl Share {
    /// The bytes the rank holds.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.outer * self.block()
    }

    /// The rank's bytes of one block.
    fn block(&self) -> u64 {
        self.runs.iter().map(|&(_, len)| len).sum()
    }

    /// Where the share lies in the plane as one run: its first byte.
    #[must_use]
    pub fn contiguous(&self) -> Option<u64> {
        match self.runs.as_slice() {
            [(start, _)] if self.outer == 1 => Some(*start),
            [(0, len)] if *len == self.pitch => Some(0),
            _ => None,
        }
    }

    /// Each run the share reads, `(byte of the plane, len)`, in the order
    /// the rank holds them.
    pub fn spans(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        (0..self.outer).flat_map(move |block| {
            self.runs
                .iter()
                .map(move |&(start, len)| (block * self.pitch + start, len))
        })
    }

    /// Where bytes `at..at + len` of the rank's weight lie in the plane:
    /// each run `(byte of the plane, byte past at, len)`, in order, runs
    /// that follow one another in the plane joined.
    #[must_use]
    pub fn locate(&self, at: u64, len: u64) -> Vec<(u64, u64, u64)> {
        let block = self.block();
        let mut out: Vec<(u64, u64, u64)> = Vec::new();
        if block == 0 {
            return out;
        }
        let end = (at + len).min(self.bytes());
        let mut x = at;
        while x < end {
            let (outer, mut within) = (x / block, x % block);
            for &(start, run) in &self.runs {
                if x >= end {
                    break;
                }
                if within >= run {
                    within -= run;
                    continue;
                }
                let take = (run - within).min(end - x);
                let from = outer * self.pitch + start + within;
                match out.last_mut() {
                    Some((held, _, bytes)) if *held + *bytes == from => *bytes += take,
                    _ => out.push((from, x - at, take)),
                }
                x += take;
                within = 0;
            }
        }
        out
    }

    /// The rank's bytes of `plane` (the stored plane, whole).
    #[cfg(test)]
    #[must_use]
    pub fn gather(&self, plane: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(usize::try_from(self.bytes()).unwrap_or(0));
        for (start, len) in self.spans() {
            out.extend_from_slice(&plane[start as usize..(start + len) as usize]);
        }
        out
    }
}

impl Plane {
    fn entry_of(&self, atom: u32) -> Option<u32> {
        atom.checked_sub(self.atom)
            .filter(|&entry| entry < self.entries)
    }

    /// Where entry `entry` starts in the weight's own copy.
    fn entry_at(&self, entry: u32) -> u64 {
        let pieces = self.pieces.max(1);
        u64::from(entry / pieces) * self.stride + u64::from(entry % pieces) * self.piece
    }

    /// The bytes entry `entry` copies: its piece of what its group holds.
    fn entry_bytes(&self, entry: u32) -> u64 {
        let pieces = self.pieces.max(1);
        let group = u64::from(entry / pieces) * self.stride;
        let held = self.stride.min(self.bytes.saturating_sub(group));
        let start = u64::from(entry % pieces) * self.piece;
        self.piece.min(held.saturating_sub(start))
    }

    /// The runs of the serving file entry `entry` is filled from, each
    /// `(byte past the weight's first there, byte past the entry's place in
    /// its slot, len)`: the one run `(entry_at, 0, entry_bytes)` where the
    /// weight lies back to back in the file, else the runs its bytes of the
    /// rank's share lie in ([`Share::locate`]).
    #[must_use]
    pub fn file_runs(&self, entry: u32) -> Vec<(u64, u64, u64)> {
        let (at, bytes) = (self.entry_at(entry), self.entry_bytes(entry));
        if bytes == 0 {
            return Vec::new();
        }
        match &self.share {
            None => vec![(at, 0, bytes)],
            Some(share) => share.locate(at, bytes),
        }
    }

    /// The bytes of the file a fill reads through between two of its runs
    /// rather than read apart (`FileFills::gap`): a share's block, where
    /// the runs of one entry lie a block apart; none where an entry is one
    /// run.
    fn gap(&self) -> u64 {
        self.share.as_ref().map_or(0, |share| share.pitch)
    }
}

/// One weight shape: the planes of a recipe weight slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    pub id: ShapeId,
    pub kind: WeightKind,
    pub slot_bytes: u64,
    pub per_chunk: u32,
    /// The atoms: row blocks, or every layer's experts.
    pub count: u32,
    pub floor: u32,
    /// Hashed affine tables keep only their own ring slots.
    pub(super) floor_only: bool,
    /// Slots an expert is cut into (1 for rows): atom `group * pieces +
    /// piece`.
    pub pieces: u32,
    pub planes: Vec<Plane>,
    /// The weights' names, for logs.
    pub name: String,
}

impl Shape {
    /// The shapes of `recipe` this engine streams: rows shapes whose every
    /// table is in [`streamed_rows`], then expert shapes (one piece an
    /// expert) whose every bank of every layer is in [`streamed_experts`].
    /// A slot that holds a weight this engine does not stream is not
    /// stated, its weights read whole.
    #[must_use]
    pub fn of(trace: &Trace, recipe: &ChunkRecipe) -> Vec<Shape> {
        let mut out = Vec::new();
        let rows = streamed_rows(trace);
        let classes = poem_ir::residency::residency(trace);
        for slot in &recipe.weights {
            if slot.kind != poem_compiler::chunk::WeightKind::Rows || slot.pieces != 1 {
                continue;
            }
            if let Some(shape) = Shape::rows(trace, recipe, slot, &rows, &classes, out.len()) {
                out.push(shape);
            }
        }
        let banks = streamed_experts(trace);
        for slot in &recipe.weights {
            if slot.kind != poem_compiler::chunk::WeightKind::Expert {
                continue;
            }
            if let Some(shape) = Shape::experts(trace, recipe, slot, &banks, out.len()) {
                out.push(shape);
            }
        }
        out
    }

    fn named(trace: &Trace, params: impl Iterator<Item = usize>) -> String {
        params
            .map(|p| trace.params[p].name.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }

    fn rows(
        trace: &Trace,
        recipe: &ChunkRecipe,
        slot: &poem_compiler::chunk::WeightSlot,
        streamed: &[usize],
        classes: &[poem_ir::residency::Residency],
        at: usize,
    ) -> Option<Shape> {
        let [bank] = slot.banks.as_slice() else {
            return None;
        };
        let params: Vec<usize> = bank.params.iter().map(|&p| p as usize).collect();
        let rows = bank.atoms;
        let hashed = params.first().is_some_and(|&p| {
            params.len() == 3
                && affine_rows(trace.params[p].dtype)
                && matches!(classes[p], poem_ir::residency::Residency::Rows(rows) if rows.hashed)
        });
        // Qwen4 35B A3B's hashed rows use power-of-two blocks of at least 4 KiB.
        let (mut per, mut slot_bytes) = (slot.atoms_per_slot, slot.bytes);
        if hashed {
            per = 4096u64.div_ceil(slot.atom_bytes.max(1)).next_power_of_two();
            slot_bytes = (per * slot.atom_bytes).next_multiple_of(recipe.profile.align());
        }
        let block_rows = u32::try_from(per).ok()?;
        if params.is_empty()
            || block_rows == 0
            || rows == 0
            || !params.iter().all(|p| {
                streamed.contains(p) && trace.params[*p].shape.first().copied() == Some(rows)
            })
        {
            return None;
        }
        let blocks = u32::try_from(rows.div_ceil(u64::from(block_rows))).ok()?;
        let mut planes = Vec::with_capacity(params.len());
        let mut used = 0u64;
        for (k, &param) in params.iter().enumerate() {
            // A row's stored bytes (codes at their packed width).
            let full = poem_compiler::chunk::weights::plane_bytes(&trace.params[param]);
            let row = full.checked_div(rows)?;
            if row * rows != full {
                return None;
            }
            let stride = u64::from(block_rows) * row;
            planes.push(Plane {
                param,
                atom: 0,
                entries: blocks,
                stride,
                pieces: 1,
                piece: stride,
                piece_rows: block_rows,
                at: used,
                bytes: rows * row,
                counts: k == 0,
                share: None,
            });
            used += stride;
        }
        if used > slot_bytes || slot_bytes > recipe.chunk_bytes {
            return None;
        }
        Some(Shape {
            id: ShapeId(WEIGHTS + u32::try_from(at).ok()?),
            kind: WeightKind::Rows,
            slot_bytes,
            per_chunk: u32::try_from(recipe.chunk_bytes / slot_bytes).ok()?.max(1),
            count: blocks,
            floor: u32::try_from(slot.floor).unwrap_or(u32::MAX).min(blocks),
            floor_only: hashed,
            pieces: 1,
            name: Shape::named(trace, params.iter().copied()),
            planes,
        })
    }

    /// An expert slot: each layer's banks, an expert of each a slot (or
    /// `pieces` slots, piece `j` holding rows `j * ceil(N / pieces) ..` of
    /// every bank's `N` output rows), the banks back to back in the
    /// recipe's order inside a piece.
    fn experts(
        trace: &Trace,
        recipe: &ChunkRecipe,
        slot: &poem_compiler::chunk::WeightSlot,
        streamed: &[usize],
        at: usize,
    ) -> Option<Shape> {
        if slot.atoms_per_slot != 1 || slot.pieces == 0 || slot.bytes > recipe.chunk_bytes {
            return None;
        }
        let pieces = slot.pieces;
        let mut planes = Vec::new();
        // Each bank's atoms follow the last's: banks of one slot share an
        // expert's bytes, not their count (a draft head's banks beside the
        // trunk's).
        let mut first = 0u32;
        for bank in &slot.banks {
            let experts = bank.atoms;
            if experts == 0 || bank.params.is_empty() {
                return None;
            }
            let entries = u32::try_from(experts).ok()?.checked_mul(pieces)?;
            let mut used = 0u64;
            let layer_quantized = bank
                .params
                .iter()
                .any(|&p| poem_compiler::chunk::weights::packed(trace.params[p as usize].dtype));
            let mut counted = false;
            for &param in &bank.params {
                let param = param as usize;
                let held = &trace.params[param];
                // A scalar an expert no routed arm reads (an NVFP4 bank's
                // input scales) is not streamed: it stays a dense weight.
                // Nor is a plane no routed select reads at all (gpt-oss's
                // `down_bias`, which a route-weighted gather adds after the
                // sum): it is read whole, in place, beside the slots.
                if !streamed.contains(&param)
                    && (held.shape.len() < 2 || read_off_the_selects(trace, param))
                {
                    continue;
                }
                if !streamed.contains(&param) || held.shape.first().copied() != Some(experts) {
                    return None;
                }
                let rows = *held.shape.get(1)?;
                // A row's stored bytes: the plane's over its experts' rows
                // (codes at their packed width).
                let full = poem_compiler::chunk::weights::plane_bytes(held);
                let row = full.checked_div(experts * rows)?;
                if row * experts * rows != full {
                    return None;
                }
                // As the recipe cuts it: on whole column tiles of every
                // routed arm that reads the layer's planes.
                let grain = poem_compiler::chunk::weights::piece_grain(layer_quantized);
                let piece_rows =
                    poem_compiler::chunk::weights::piece_rows(rows, u64::from(pieces), grain);
                let piece = piece_rows * row;
                // A quantized plane lies 16-byte aligned, and its pieces hold
                // whole tiles (or every row).
                if layer_quantized
                    && (!used.is_multiple_of(16)
                        || (piece_rows < rows
                            && !piece_rows.is_multiple_of(u64::from(
                                crate::kernels_metal::linear::moe::BankTable::ROWS,
                            ))))
                {
                    return None;
                }
                planes.push(Plane {
                    param,
                    atom: first,
                    entries,
                    stride: rows * row,
                    pieces,
                    piece,
                    piece_rows: u32::try_from(piece_rows).ok()?,
                    at: used,
                    bytes: experts * rows * row,
                    counts: !counted,
                    share: None,
                });
                counted = true;
                used += piece;
            }
            if used > slot.bytes {
                return None;
            }
            first = first.checked_add(entries)?;
        }
        let count = first;
        Some(Shape {
            id: ShapeId(WEIGHTS + u32::try_from(at).ok()?),
            kind: WeightKind::Expert,
            slot_bytes: slot.bytes,
            per_chunk: u32::try_from(recipe.chunk_bytes / slot.bytes).ok()?.max(1),
            count,
            floor: u32::try_from(slot.floor).unwrap_or(u32::MAX).min(count),
            floor_only: false,
            pieces,
            name: Shape::named(trace, planes.iter().map(|plane| plane.param)),
            planes,
        })
    }

    pub(crate) fn minimum_bytes(&self, chunk_bytes: u64) -> u64 {
        if self.kind == WeightKind::Rows {
            let whole = u64::from(self.count.div_ceil(self.per_chunk)) * chunk_bytes;
            let payload = self.preferred_ring_bytes(chunk_bytes).unwrap_or(whole);
            Cache::table_bytes_for(self) + self.row_index_bytes() + payload
        } else {
            u64::from(self.floor) * self.slot_bytes
        }
    }

    pub(crate) fn preferred_ring_bytes(&self, chunk_bytes: u64) -> Option<u64> {
        let whole = u64::from(self.count.div_ceil(self.per_chunk)) * chunk_bytes;
        let ring = Cache::ring_bytes_for(self) + self.row_ring_host_bytes();
        (self.kind != WeightKind::Rows || Cache::rings_only(self) || ring < whole).then_some(ring)
    }

    pub(crate) fn row_index_bytes(&self) -> u64 {
        match self.kind {
            WeightKind::Rows => 8 * u64::from(self.count),
            WeightKind::Expert => 0,
        }
    }

    pub(crate) fn row_ring_host_bytes(&self) -> u64 {
        if self.kind != WeightKind::Rows {
            return 0;
        }
        20 * u64::from(self.count) + 17 * u64::from(Cache::ring_slots(self))
    }

    #[must_use]
    pub fn facts(&self) -> WeightShape {
        WeightShape {
            id: self.id,
            kind: self.kind,
            slot_bytes: self.slot_bytes,
            slots_per_chunk: self.per_chunk,
            count: self.count,
            floor_slots: self.floor,
            name: self.name.clone(),
            seated: None,
            lendable: 0,
            reclaimable: false,
            staged: 0,
        }
    }
}

/// The byte offset in the pool of a slot ref.
type SlotAt<'a> = &'a dyn Fn(u32) -> Result<u64>;

/// An atom's bytes a held weight's own host-visible memory gives, written
/// into its pool slot on the host ([`Cache::take`]): `len` bytes from
/// `from` of `source` to byte `to` of the pool.
pub struct HostFill {
    pub source: Slab,
    pub from: u64,
    pub to: u64,
    pub len: u64,
}

/// Whether the host reads `slab`'s bytes through `contents()`: a buffer the
/// device alone holds (private) is blitted instead.
#[cfg(target_vendor = "apple")]
fn host_readable(slab: &Slab) -> bool {
    use objc2_metal::{MTLResource as _, MTLStorageMode};
    slab.storageMode() != MTLStorageMode::Private
}

#[cfg(not(target_vendor = "apple"))]
fn host_readable(_: &Slab) -> bool {
    false
}

/// The buffer byte `offset` of the pool's range lies in, and where in it.
type PoolAt<'a> = &'a dyn Fn(u64) -> (&'a Buffer, u64);

/// A weight's own copy: where a kernel reads an atom no slot holds.
#[derive(Debug, Clone)]
struct Host {
    binding: Binding,
    /// The handle the load bound the weight at (released with the copy).
    handle: u32,
    /// Where the weight lies in the serving file, where the load reads it
    /// through a window of its own: a slot is then filled from the file on
    /// the host, which leaves the mapping's pages untouched.
    file: Option<(std::sync::Arc<crate::mapping::Mapping>, u64)>,
    /// Whether `binding` is the weight's own memory (a file weight's is a
    /// placeholder until [`Cache::open_files`]).
    opened: bool,
    /// The windows past `binding` of a weight read in place through more
    /// than one, each with the byte of the weight it starts at.
    more: Vec<(u64, Binding)>,
}

impl Host {
    /// The binding byte `at` of the weight lies in, and where in it.
    fn at(&self, at: u64) -> (&Binding, u64) {
        match window_of(self.more.iter().map(|(start, _)| *start), at) {
            Some((k, local)) => (&self.more[k].1, local),
            None => (&self.binding, at),
        }
    }
}

/// Of windows past the first starting at `starts` (ascending), the one byte
/// `at` of the weight lies in and where in it; `None` for the first.
fn window_of(
    starts: impl DoubleEndedIterator<Item = u64> + ExactSizeIterator,
    at: u64,
) -> Option<(usize, u64)> {
    starts
        .enumerate()
        .rev()
        .find(|(_, start)| *start <= at)
        .map(|(k, start)| (k, at - start))
}

#[cfg(test)]
mod windows_in_place {
    use super::window_of;

    #[test]
    fn a_block_is_read_through_the_window_that_holds_it() {
        let starts = [100u64, 250];
        assert_eq!(window_of(starts.into_iter(), 0), None);
        assert_eq!(window_of(starts.into_iter(), 99), None);
        assert_eq!(window_of(starts.into_iter(), 100), Some((0, 0)));
        assert_eq!(window_of(starts.into_iter(), 249), Some((0, 149)));
        assert_eq!(window_of(starts.into_iter(), 250), Some((1, 0)));
        assert_eq!(window_of(starts.into_iter(), 10_000), Some((1, 9_750)));
        assert_eq!(window_of(std::iter::empty(), 7), None);
    }
}

/// Slots filled on the host from the serving file, in the file's order:
/// runs of `count` entries of `len` bytes each, read one after another from
/// `from` in the file and written `stride` bytes apart from `to` in the pool
/// (a plane's entries go to consecutive slots of a chunk, a slot apart).
#[derive(Debug, Clone)]
pub struct FileFills {
    pub file: std::sync::Arc<crate::mapping::Mapping>,
    pub runs: Vec<FileRun>,
    /// The bytes of the file between two runs a fill reads through rather
    /// than read the runs apart: a rank's share of a plane stored whole
    /// reads runs a block apart (half of each row of an expert), which one
    /// read of the span serves at twice the bytes rather than one read a
    /// row. None where runs join only end to end.
    pub gap: u64,
}

/// One run of [`FileFills`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileRun {
    pub from: u64,
    pub to: u64,
    pub len: u64,
    pub count: u64,
    pub stride: u64,
}

impl FileRun {
    /// Appends the entry `(from, to, len)` to the last run of `runs` where it
    /// continues it (the next bytes of the file, `stride` past the last
    /// entry in the pool), else opens a run.
    pub fn push(runs: &mut Vec<FileRun>, from: u64, to: u64, len: u64) {
        if let Some(run) = runs.last_mut()
            && run.len == len
            && run.from + run.count * run.len == from
        {
            let last = run.to + (run.count - 1) * run.stride;
            if run.count == 1 && to > last {
                run.stride = to - last;
                run.count = 2;
                return;
            }
            if run.count > 1 && to == last + run.stride {
                run.count += 1;
                return;
            }
        }
        runs.push(FileRun {
            from,
            to,
            len,
            count: 1,
            stride: len,
        });
    }

    /// The file bytes the run reads.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.count * self.len
    }
}

impl FileFills {
    /// `bytes` bytes at `from`, read from the file (not through its
    /// mapping).
    pub fn read(&self, from: u64, bytes: u64, into: &mut Vec<u8>) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
        if into.len() < bytes {
            into.resize(bytes, 0);
        }
        self.file
            .file()
            .read_exact_at(&mut into[..bytes], from)
            .map_err(|why| Fault::Mapped {
                step: "read",
                what: self.file.path().display().to_string(),
                why: why.to_string(),
            })
    }

    /// `into.len()` bytes at `from`, read from the file into `into`.
    pub fn read_into(&self, from: u64, into: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        self.file
            .file()
            .read_exact_at(into, from)
            .map_err(|why| Fault::Mapped {
                step: "read",
                what: self.file.path().display().to_string(),
                why: why.to_string(),
            })
    }
}

/// One weight shape's cache: its address tables, its hit counters and
/// which atom each slot holds.
#[derive(Debug)]
pub struct Cache {
    pub shape: Shape,
    /// Each plane's own copy; `None` once given back.
    hosts: Vec<Option<Host>>,
    /// Each plane's address table, a u64 an entry, and its handle: laid in
    /// the pool's tables run ([`Cache::lay`]).
    tables: Vec<(crate::inputs::Region, u32)>,
    /// A u32 a group (a row block, or an expert: every piece of it), and
    /// each counting plane's handle on its groups and where they start.
    hits: crate::inputs::Region,
    hit_handles: Vec<Option<(u32, u64)>>,
    /// Each group's counter as the last [`Cache::uses`] read it.
    seen: Vec<u32>,
    /// The slot ref each atom is named, if any.
    slots: Vec<Option<u32>>,
    /// The load seated every atom itself (`WeightShape::seated`), until the
    /// runtime's first residency.
    preseated: bool,
    /// Whether the weights' own copies are in the queue's residency set
    /// (they are read in place by a miss).
    hosts_resident: bool,
    /// A ring-filled shape's slots ([`Ring`]): the engine seats each
    /// commit's atoms itself, and nothing reads a weight in place.
    ring: Option<CacheRing>,
}

/// A ring-filled cache's slots: its floor, `floor` slots of the shape's
/// bytes from pool range byte `from` (GPU address `gpu`), then one zero
/// slot an atom no ring slot holds is addressed to; past the floor, the
/// slots of pool chunks the runtime lends it (`WeightShape::lendable`):
/// ring slot `floor + k` is lent slot ref `lent[k]`, or none where that
/// slot was taken back. The ring is a cache over all of them;
/// [`Ring::reserve`] says which atom a miss evicts.
#[derive(Debug)]
struct CacheRing {
    ring: std::cell::RefCell<Ring>,
    from: u64,
    gpu: u64,
    floor: u32,
    lent: Vec<Option<u32>>,
}

/// Where a lent slot ref lies: its pool range byte and GPU address.
pub type LentAt<'a> = &'a dyn Fn(u32) -> Result<(u64, u64)>;

impl Cache {
    /// The tables run's bytes a cache of `shape` lays: each plane's address
    /// table and the hit counters, each on the arena's boundary.
    #[must_use]
    pub fn table_bytes_for(shape: &Shape) -> u64 {
        let pieces = shape.pieces.max(1);
        shape
            .planes
            .iter()
            .map(|plane| crate::arena::room(u64::from(plane.entries) * 8))
            .sum::<u64>()
            + crate::arena::room(u64::from(shape.count / pieces) * 4)
    }

    /// Lays the cache's tables in regions `table` hands out of the pool's
    /// tables run, points their handles there and writes every address
    /// table (each atom read from its weight in place).
    pub fn lay(
        &mut self,
        handles: &Handles,
        mut table: impl FnMut(u64) -> Result<crate::inputs::Region>,
    ) -> Result<()> {
        let pieces = self.shape.pieces.max(1);
        self.hits = table(u64::from(self.shape.count / pieces) * 4)?;
        for (k, plane) in self.shape.planes.iter().enumerate() {
            let region = table(u64::from(plane.entries) * 8)?;
            handles.rebind_at(self.tables[k].1, region.view(), region.at(0))?;
            self.tables[k].0 = region;
            if let Some((handle, at)) = self.hit_handles[k] {
                handles.rebind_at(handle, self.hits.view(), self.hits.at(at))?;
            }
        }
        self.stage(None)
    }

    /// The cache of `shape` over the weights the load bound (`handle_of` a
    /// param), every atom read from its weight in place; its buffers bound
    /// in `handles` (before the load seals them).
    pub fn open(
        device: &Context,
        handles: &Handles,
        shape: Shape,
        handle_of: impl Fn(usize) -> Option<u32>,
        file_of: impl Fn(usize) -> Option<(std::sync::Arc<crate::mapping::Mapping>, u64)>,
    ) -> Result<Cache> {
        let mut hosts = Vec::with_capacity(shape.planes.len());
        let mut tables = Vec::with_capacity(shape.planes.len());
        let pieces = shape.pieces.max(1);
        // The tables lie in the pool's tables run, laid once the pool is
        // ([`Cache::lay`]): until then each handle is a row of no bytes.
        let unlaid = Buffer::zeroed(device, 0)?;
        let hits = crate::inputs::Region::unplaced(0, unlaid.clone());
        let mut hit_handles = Vec::with_capacity(shape.planes.len());
        for plane in &shape.planes {
            let param = plane.param;
            let handle = handle_of(param).ok_or_else(|| Fault::Unbound {
                what: format!("param {param}, a streamed weight this load binds no plane for"),
            })?;
            let binding = handles
                .get(handle)
                .map(|b| b.clone())
                .ok_or_else(|| Fault::Unbound {
                    what: format!("handle {handle} of streamed param {param}"),
                })?;
            hosts.push(Some(Host {
                binding,
                handle,
                opened: false,
                file: file_of(param),
                more: Vec::new(),
            }));
            let bound = handles.bind(&unlaid, 0, 0)?;
            tables.push((crate::inputs::Region::unplaced(0, unlaid.clone()), bound));
            hit_handles.push(if plane.counts {
                Some((
                    handles.bind(&unlaid, 0, 0)?,
                    u64::from(plane.atom / pieces) * 4,
                ))
            } else {
                None
            });
        }
        let cache = Cache {
            slots: vec![None; shape.count as usize],
            shape,
            hosts,
            tables,
            hits,
            hit_handles,
            seen: Vec::new(),
            preseated: false,
            hosts_resident: false,
            ring: None,
        };
        Ok(cache)
    }

    /// The address table each of the shape's weights is read through, by
    /// param.
    pub fn tables(&self) -> impl Iterator<Item = (usize, Streamed)> + '_ {
        self.shape.planes.iter().enumerate().map(|(k, plane)| {
            let handle = self.tables[k].1;
            let groups = plane.entries / plane.pieces.max(1);
            let at = Tensor::new(handle, plane.entries, 1, poem_ir::Dtype::I64);
            let hits = self.hit_handles[k]
                .map(|(hits, _)| Tensor::new(hits, groups, 1, poem_ir::Dtype::U32));
            (
                plane.param,
                match self.shape.kind {
                    WeightKind::Rows => Streamed::Rows(RowTable {
                        at,
                        block_rows: plane.piece_rows,
                        hits,
                    }),
                    WeightKind::Expert => Streamed::Experts(ExpertTable {
                        at,
                        pieces: plane.pieces,
                        piece_rows: plane.piece_rows,
                        hits,
                    }),
                },
            )
        })
    }

    /// The weights' own copies the queue must keep resident: the slabs the
    /// kernels reach only through addresses.
    pub fn host_slabs(&self) -> impl Iterator<Item = &crate::device::alloc::Slab> {
        self.hosts.iter().flatten().flat_map(|host| {
            std::iter::once(host.binding.slab())
                .chain(host.more.iter().map(|(_, binding)| binding.slab()))
        })
    }

    /// Rewrites every address table: an atom named a slot reads it through
    /// `pool` (the GPU address of a slot ref), the others read their
    /// weight in place. The caller has drained every frame.
    fn stage(&mut self, pool: Option<SlotAt<'_>>) -> Result<()> {
        // Each atom's slot's address in the pool, found once for every
        // plane that reads it.
        let mut placed: Vec<Option<u64>> = vec![None; self.slots.len()];
        if let Some(ring) = &self.ring {
            // A ring shape: its ring slot (in the floor, or a lent slot of
            // the pool), else the zero slot.
            let held = ring.ring.borrow();
            let slot_bytes = self.shape.slot_bytes;
            let zero = ring.gpu + u64::from(ring.floor) * slot_bytes;
            for (atom, at) in placed.iter_mut().enumerate() {
                let slot = held.slot_of(u32::try_from(atom).unwrap_or(u32::MAX));
                *at = Some(match slot {
                    None => zero,
                    Some(slot) if slot < ring.floor => ring.gpu + u64::from(slot) * slot_bytes,
                    Some(slot) => {
                        let lent = ring
                            .lent
                            .get((slot - ring.floor) as usize)
                            .copied()
                            .flatten();
                        match (lent, pool) {
                            (Some(slot), Some(address)) => address(slot)?,
                            _ => {
                                return Err(Fault::Unbound {
                                    what: format!(
                                        "{}: ring slot {slot} holds an atom and lies in no \
                                         lent slot the pool addresses",
                                        self.shape.name
                                    ),
                                });
                            }
                        }
                    }
                });
            }
        } else if let Some(address) = pool {
            for (at, slot) in self.slots.iter().enumerate() {
                if let Some(slot) = *slot {
                    placed[at] = Some(address(slot)?);
                }
            }
        }
        for (k, (table, _)) in self.tables.iter_mut().enumerate() {
            let plane = &self.shape.planes[k];
            let host = self.hosts[k].as_ref();
            let mut bytes = Vec::with_capacity(plane.entries as usize * 8);
            for entry in 0..plane.entries {
                let address = match placed[(plane.atom + entry) as usize] {
                    Some(at) => at + plane.at,
                    None => {
                        let Some(host) = host else {
                            return Err(Fault::Unbound {
                                what: format!(
                                    "atom {} of param {}, named no slot after its weight's own \
                                     copy was given back",
                                    plane.atom + entry,
                                    plane.param
                                ),
                            });
                        };
                        // A rank's share of a plane the file stores whole
                        // lies in no one run of it: nothing reads it in
                        // place, and the address stays null until the ring
                        // is laid (`Cache::ring_lay`), which every such
                        // shape is before any fire (`Cache::rings_only`).
                        if plane.share.is_some() {
                            0
                        } else {
                            let (binding, at) = host.at(plane.entry_at(entry));
                            slab_address(binding.slab()) + binding.offset() + at
                        }
                    }
                };
                bytes.extend_from_slice(&address.to_le_bytes());
            }
            table.write(0, &bytes)?;
        }
        Ok(())
    }

    /// Takes the shape's part of a residency: atoms newly named a slot are
    /// blitted from their weights into `frame` (the pool `into`, a slot
    /// ref's byte offset by `offset`). The tables are rewritten by
    /// [`Cache::restage`] once `frame` is committed.
    ///
    /// A weight read from the serving file is not blitted: its fills are
    /// answered, for the caller to write on the host. Nor is one whose
    /// memory the host reads: its atoms go to `host_fills`, for the caller
    /// to write on the host. The caller has drained every frame.
    pub fn take(
        &mut self,
        frame: &mut Frame,
        named: Vec<Option<u32>>,
        into: PoolAt<'_>,
        offset: SlotAt<'_>,
        host_fills: &mut Vec<HostFill>,
    ) -> Result<Vec<FileFills>> {
        // Each atom newly named a slot, and the slot's byte offset.
        let mut to: Vec<Option<u64>> = vec![None; named.len()];
        for (atom, slot) in named.iter().enumerate() {
            let Some(slot) = *slot else { continue };
            if self.slots[atom] != Some(slot) {
                to[atom] = Some(offset(slot)?);
            }
        }
        // A plane at a time, its entries in order: a file weight's fills
        // follow one another in the file.
        let mut fills = Vec::new();

        for (plane, host) in self.shape.planes.iter().zip(&self.hosts) {
            let mut file_fills = Vec::new();
            for entry in 0..plane.entries {
                let atom = plane.atom + entry;
                let Some(to) = to.get(atom as usize).copied().flatten() else {
                    continue;
                };
                let Some(host) = host else {
                    return Err(Fault::Unbound {
                        what: format!(
                            "atom {atom} of param {} named a new slot after the held set's \
                             weights were given back: a held atom stays where it was named",
                            plane.param
                        ),
                    });
                };
                let bytes = plane.entry_bytes(entry);
                if bytes == 0 {
                    continue;
                }
                if let Some((_, at)) = &host.file {
                    for (from, into, len) in plane.file_runs(entry) {
                        FileRun::push(&mut file_fills, at + from, to + plane.at + into, len);
                    }
                    continue;
                }
                let (binding, at) = host.at(plane.entry_at(entry));
                // Written on the host where the weight's memory is the
                // host's: a blit an atom (a token table's row, a plane at a
                // time) leaves a resource of its command buffer's the
                // driver keeps after, and a table's hundreds of thousands
                // of them held 341 MiB (Inkling-2-Mini).
                if host_readable(binding.slab()) {
                    host_fills.push(HostFill {
                        source: binding.slab().clone(),
                        from: binding.offset() + at,
                        to: to + plane.at,
                        len: bytes,
                    });
                    continue;
                }
                let (buffer, local) = into(to + plane.at);
                frame.copy(
                    binding.slab(),
                    binding.offset() + at,
                    buffer.slab(),
                    local,
                    bytes,
                )?;
            }
            if let Some(Host {
                file: Some((file, _)),
                ..
            }) = host
                && !file_fills.is_empty()
            {
                fills.push(FileFills {
                    file: std::sync::Arc::clone(file),
                    runs: file_fills,
                    gap: plane.gap(),
                });
            }
        }
        self.slots = named;
        Ok(fills)
    }

    /// Rewrites the address tables for the slots the atoms are named now,
    /// through the pool at `base` (see [`Cache::stage`]).
    pub fn restage(&mut self, address: SlotAt<'_>) -> Result<()> {
        self.stage(Some(address))
    }

    /// The shape's facts, stating where the load seated it while it holds
    /// its own seating.
    #[must_use]
    pub fn facts(&self) -> WeightShape {
        WeightShape {
            seated: if self.preseated {
                self.slots.first().copied().flatten()
            } else {
                None
            },
            ..self.shape.facts()
        }
    }

    /// Marks the slots named as the load's own seating (or not).
    pub fn set_preseated(&mut self, preseated: bool) {
        self.preseated = preseated;
    }

    #[must_use]
    pub fn preseated(&self) -> bool {
        self.preseated
    }

    /// Whether the weights' own copies are held in the queue's residency
    /// set; marked so by the caller who put them there.
    #[must_use]
    pub fn hosts_resident(&self) -> bool {
        self.hosts_resident
    }

    pub fn set_hosts_resident(&mut self, resident: bool) {
        self.hosts_resident = resident;
    }

    /// Gives each weight read from the serving file, and bound to no
    /// memory yet, the bindings `open` answers for it (the windows over the
    /// file a miss reads in place, each with the byte of the weight it
    /// starts at), by param, handle and the bytes of an entry group no
    /// window may cut. The caller restages the tables after.
    pub fn open_files(
        &mut self,
        mut open: impl FnMut(usize, u32, u64) -> Result<Option<Vec<(u64, Binding)>>>,
    ) -> Result<()> {
        for (host, plane) in self.hosts.iter_mut().zip(&self.shape.planes) {
            let Some(host) = host else { continue };
            if host.file.is_none() || host.opened {
                continue;
            }
            if plane.share.is_some() {
                return Err(Fault::Residency(format!(
                    "{}: param {} is a tensor-parallel rank's share of a plane the serving file \
                     stores whole, and no window over the file reads it in place: only a \
                     ring-filled cache holds it",
                    self.shape.name, plane.param
                )));
            }
            if let Some(windows) = open(plane.param, host.handle, plane.stride)? {
                let mut windows = windows.into_iter();
                if let Some((_, first)) = windows.next() {
                    host.binding = first;
                }
                host.more = windows.collect();
            }
            host.opened = true;
        }
        Ok(())
    }

    /// The slots a ring of `shape` holds: its floor, and for a token-id
    /// table twice that (one fire's ids, two fires in flight), at most its
    /// atoms.
    #[must_use]
    pub fn ring_slots(shape: &Shape) -> u32 {
        let floor = shape.floor.max(1);
        match shape.kind {
            WeightKind::Rows => floor.saturating_mul(2).min(shape.count.max(1)),
            WeightKind::Expert => floor,
        }
    }

    /// The bytes `shape`'s ring takes in the tables run: its slots and the
    /// zero slot.
    #[must_use]
    pub fn ring_bytes_for(shape: &Shape) -> u64 {
        crate::arena::room((u64::from(Cache::ring_slots(shape)) + 1) * shape.slot_bytes)
    }

    pub(crate) fn fileless(&self) -> Option<usize> {
        self.hosts
            .iter()
            .position(|host| host.as_ref().is_none_or(|host| host.file.is_none()))
    }

    /// Makes this a ring-filled cache over the run `region` (from pool range
    /// byte `from`, `ring_bytes_for` its floor): every atom reads the zero
    /// slot until [`Cache::ring_seat`] seats it. Refused for a weight with no
    /// serving file to fill a slot from.
    pub fn ring_lay(&mut self, region: &crate::inputs::Region, from: u64) -> Result<()> {
        if let Some(k) = self.fileless() {
            return Err(Fault::Residency(format!(
                "{}: the pool cannot seat every atom beside the seats, so the engine fills a \
                 ring of its slots from the serving file, and param {} is read from no serving \
                 file (a cold load): serve the model's serving artifact",
                self.shape.name, self.shape.planes[k].param
            )));
        }
        let slots = Cache::ring_slots(&self.shape);
        self.ring = Some(CacheRing {
            ring: std::cell::RefCell::new(Ring::new(slots, self.shape.count)),
            from,
            gpu: slab_address(region.view().slab()) + region.at(0),
            floor: slots,
            lent: Vec::new(),
        });
        self.stage(None)
    }

    /// Whether a weight of `shape` is read only from slots the engine fills
    /// from the serving file: a tensor-parallel rank's share of a plane the
    /// file stores whole ([`Plane::share`]), which no window reads in place.
    #[must_use]
    pub fn rings_only(shape: &Shape) -> bool {
        shape.planes.iter().any(|plane| plane.share.is_some())
    }

    /// The slots of pool chunks this cache can take on loan past its floor.
    #[must_use]
    pub fn lendable(&self) -> u32 {
        self.ring
            .as_ref()
            .filter(|_| !self.shape.floor_only)
            .map_or(0, |ring| self.shape.count.saturating_sub(ring.floor))
    }

    /// The ring's slots: its floor and the lent slots it holds now.
    #[must_use]
    pub fn ring_size(&self) -> Option<(u32, u32)> {
        self.ring.as_ref().map(|ring| {
            let lent = ring.lent.iter().flatten().count();
            (ring.floor, u32::try_from(lent).unwrap_or(u32::MAX))
        })
    }

    /// Takes `lent`, the slot refs of pool chunks the runtime lends this
    /// ring-filled cache now, as its slots past the floor: a slot lent
    /// before and still lent keeps its atom; one no longer lent is given
    /// back, its atom unseated (read from the zero slot until a commit
    /// seats it again, filled anew); a newly lent slot joins empty. Answers
    /// the atoms unseated. The tables are rewritten by [`Cache::restage`],
    /// or [`Cache::ring_relend`] does it for the unseated atoms alone. No
    /// commit that read a slot given back is in flight.
    pub fn ring_lend(&mut self, lent: &[u32]) -> Vec<u32> {
        if self.shape.floor_only {
            return Vec::new();
        }
        let Some(ring) = &mut self.ring else {
            return Vec::new();
        };
        let wanted = RefSet::of(lent.iter().copied());
        let mut held = ring.ring.borrow_mut();
        let mut kept = RefSet::within(&wanted);
        let mut unseated = Vec::new();
        for (k, at) in ring.lent.iter_mut().enumerate() {
            let slot = ring.floor + u32::try_from(k).unwrap_or(u32::MAX);
            match *at {
                Some(r) if wanted.contains(r) => {
                    kept.insert(r);
                }
                Some(_) => {
                    unseated.extend(held.retire(slot));
                    *at = None;
                }
                None => {}
            }
        }
        let mut new = lent.iter().copied().filter(|&r| !kept.contains(r));
        // Slots given back before take the new loans first, then the ring
        // grows.
        for (k, at) in ring.lent.iter_mut().enumerate() {
            if at.is_some() {
                continue;
            }
            let Some(r) = new.next() else { break };
            *at = Some(r);
            held.revive(ring.floor + u32::try_from(k).unwrap_or(u32::MAX));
        }
        for r in new {
            ring.lent.push(Some(r));
            held.grow();
        }
        unseated
    }

    /// Of `lent` (as [`Cache::ring_lend`] takes it), the slot refs this
    /// ring-filled cache does not hold lent now: the ones to check before
    /// it takes them.
    #[must_use]
    pub fn ring_newly_lent(&self, lent: &[u32]) -> Vec<u32> {
        let Some(ring) = &self.ring else {
            return Vec::new();
        };
        let now = RefSet::of(ring.lent.iter().flatten().copied());
        lent.iter().copied().filter(|&r| !now.contains(r)).collect()
    }

    /// Whether a slot `lent` leaves out (as [`Cache::ring_lend`] takes it)
    /// holds an atom: a commit in flight may read it, so the caller fences
    /// them before the slot is given back.
    #[must_use]
    pub fn ring_returns_held(&self, lent: &[u32]) -> bool {
        let Some(ring) = &self.ring else {
            return false;
        };
        let wanted = RefSet::of(lent.iter().copied());
        let held = ring.ring.borrow();
        ring.lent.iter().enumerate().any(|(k, at)| {
            at.is_some_and(|r| !wanted.contains(r))
                && held
                    .holder(ring.floor + u32::try_from(k).unwrap_or(u32::MAX))
                    .is_some()
        })
    }

    /// [`Cache::ring_lend`], and the address table entries of each atom it
    /// unseats rewritten to the zero slot, every other entry left as it is:
    /// a change of the loan alone costs the slots it changes, not the
    /// tables. Answers the atoms unseated.
    pub fn ring_relend(&mut self, lent: &[u32]) -> Result<Vec<u32>> {
        let unseated = self.ring_lend(lent);
        let Some(ring) = &self.ring else {
            return Ok(unseated);
        };
        let zero = ring.gpu + u64::from(ring.floor) * self.shape.slot_bytes;
        for (k, plane) in self.shape.planes.iter().enumerate() {
            let table = &self.tables[k].0;
            for &atom in &unseated {
                let Some(entry) = plane.entry_of(atom) else {
                    continue;
                };
                table.write_through(u64::from(entry) * 8, &(zero + plane.at).to_le_bytes())?;
            }
        }
        Ok(unseated)
    }

    /// Whether the engine fills this shape's slots itself ([`Cache::ring_lay`]).
    #[must_use]
    pub fn ringed(&self) -> bool {
        self.ring.is_some()
    }

    /// The atoms no slot holds, as many as the ring has empty slots, for a
    /// load to seat ahead of the commits that will name them: the atoms of
    /// each plane's range (a layer's experts, a table's row blocks) in turn,
    /// one of each range a round, so every range is held alike. Empty where
    /// no slot is empty.
    #[must_use]
    pub fn ring_vacant(&self) -> Vec<u32> {
        let Some(ring) = &self.ring else {
            return Vec::new();
        };
        let ring = ring.ring.borrow();
        let mut room = ring.empty_slots() as usize;
        let mut ranges: Vec<(u32, u32)> = (self.shape.planes.iter())
            .map(|plane| (plane.atom, plane.entries))
            .collect();
        ranges.sort_unstable();
        ranges.dedup();
        let longest = ranges.iter().map(|&(_, n)| n).max().unwrap_or(0);
        let mut vacant = Vec::with_capacity(room);
        for k in 0..longest {
            for &(first, entries) in &ranges {
                if room == 0 {
                    return vacant;
                }
                if k < entries && ring.slot_of(first + k).is_none() {
                    vacant.push(first + k);
                    room -= 1;
                }
            }
        }
        vacant
    }

    /// Fills the reserved slots before publishing addresses or recording hits.
    pub fn ring_seat(
        &self,
        param: usize,
        atoms: &[u32],
        seq: u64,
        landed: u64,
        lent_at: LentAt<'_>,
        fill: impl FnOnce(&[FileFills]) -> Result<()>,
    ) -> Result<std::result::Result<(), RingShort>> {
        let Some(ring) = &self.ring else {
            return Ok(Ok(()));
        };
        // The mutable borrow reserves the selected slots until the fill returns.
        let mut slots = ring.ring.borrow_mut();
        let in_turn = self.shape.kind == WeightKind::Rows;
        let seated = match slots.reserve(atoms, seq, landed, in_turn) {
            Ok(seated) => seated,
            Err(short) => return Ok(Err(short)),
        };
        if seated.is_empty() {
            return Ok(Ok(()));
        }
        let slot_bytes = self.shape.slot_bytes;
        let zero = ring.gpu + u64::from(ring.floor) * slot_bytes;
        // Each seated slot's pool range byte and GPU address: in the floor,
        // or a slot of a lent chunk.
        let placed: Vec<(u64, u64)> = seated
            .iter()
            .map(|&(_, slot, _)| {
                if slot < ring.floor {
                    let to = u64::from(slot) * slot_bytes;
                    return Ok((ring.from + to, ring.gpu + to));
                }
                let lent = ring
                    .lent
                    .get((slot - ring.floor) as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| Fault::Unbound {
                        what: format!(
                            "{}: ring slot {slot} was seated and lies in no lent slot",
                            self.shape.name
                        ),
                    })?;
                lent_at(lent)
            })
            .collect::<Result<_>>()?;
        let mut fills = Vec::new();
        let mut vacate = Vec::new();
        let mut publish = [Vec::new(), Vec::new()];
        for (k, plane) in self.shape.planes.iter().enumerate() {
            let Some(Some(Host {
                file: Some((file, at)),
                ..
            })) = self.hosts.get(k)
            else {
                continue;
            };
            let table = &self.tables[k].0;
            let mut runs = Vec::new();
            for (&(atom, _, evicted), &(to, gpu)) in seated.iter().zip(&placed) {
                if let Some(gone) = evicted.and_then(|gone| plane.entry_of(gone)) {
                    vacate.push((table.atomic_word(u64::from(gone) * 8)?, zero + plane.at));
                }
                let Some(entry) = plane.entry_of(atom) else {
                    continue;
                };
                publish[usize::from(plane.param == param)]
                    .push((table.atomic_word(u64::from(entry) * 8)?, gpu + plane.at));
                for (from, into, len) in plane.file_runs(entry) {
                    FileRun::push(&mut runs, at + from, to + plane.at + into, len);
                }
            }
            if !runs.is_empty() {
                fills.push(FileFills {
                    file: std::sync::Arc::clone(file),
                    runs,
                    gap: plane.gap(),
                });
            }
        }
        for (word, vacant) in vacate {
            word.store(vacant, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        let result = fill(&fills);
        if result.is_ok() {
            // The GPU checks the triggering plane. Publish it after every companion.
            for planes in publish {
                for (word, address) in planes {
                    word.store(address, Ordering::Release);
                }
                std::sync::atomic::fence(Ordering::SeqCst);
            }
        }
        slots.finish(&seated, seq, result.is_ok());
        result.map(Ok)
    }

    /// The first of `atoms` this ring-filled cache holds in no slot (none
    /// for a cache the runtime names).
    #[must_use]
    pub fn first_unseated(&self, atoms: &[u32]) -> Option<u32> {
        self.ring
            .as_ref()
            .and_then(|ring| ring.ring.borrow().first_unseated(atoms))
    }

    /// The address an atom no slot holds names in `param`'s table: the
    /// zero slot's, at the plane's offset (a ring-filled cache's only).
    #[must_use]
    pub fn vacant_at(&self, param: usize) -> Option<u64> {
        let ring = self.ring.as_ref()?;
        let plane = self
            .shape
            .planes
            .iter()
            .find(|plane| plane.param == param)?;
        Some(ring.gpu + u64::from(ring.floor) * self.shape.slot_bytes + plane.at)
    }

    /// Whether every atom is named a slot.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.slots.iter().all(Option::is_some)
    }

    /// Gives back the weights' own copies: answers each param's handle and
    /// slab, for the caller to unbind and let go. Every atom is named.
    pub fn release(&mut self) -> Vec<(usize, u32, crate::device::alloc::Slab)> {
        if !self.whole() {
            return Vec::new();
        }
        self.hosts
            .iter_mut()
            .zip(&self.shape.planes)
            .filter_map(|(host, plane)| host.take().map(|host| (plane.param, host)))
            .flat_map(|(param, host)| {
                std::iter::once(host.binding.slab().clone())
                    .chain(host.more.iter().map(|(_, binding)| binding.slab().clone()))
                    .map(move |slab| (param, host.handle, slab))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Whether the weights' own copies were given back.
    #[must_use]
    pub fn released(&self) -> bool {
        self.hosts.iter().all(Option::is_none)
    }

    /// The atoms named a slot, and all of them.
    #[must_use]
    pub fn atoms(&self) -> (u64, u64) {
        (
            self.slots.iter().flatten().count() as u64,
            self.slots.len() as u64,
        )
    }

    /// Where the shape's atoms stand.
    #[must_use]
    pub fn held(&self) -> WeightHeld {
        let (resident, all) = self.atoms();
        WeightHeld {
            shape: self.shape.id,
            resident: u32::try_from(resident).unwrap_or(u32::MAX),
            host: u32::try_from(all - resident).unwrap_or(u32::MAX),
        }
    }

    /// Each atom's reads since the last call: a group's count for every
    /// piece of it (a route reads every piece of its expert). The counters
    /// only grow (wrapping) and are never written by the host, so this reads
    /// them while frames are in flight (unified memory) and reports what
    /// each grew by since the last read; a read a fire in flight has not
    /// reached yet counts toward the next call.
    pub fn uses(&mut self, into: &mut Vec<(WeightAtom, u32)>) -> Result<()> {
        let pieces = self.shape.pieces.max(1);
        let groups = self.slots.len() / pieces as usize;
        let mut counted = vec![0u8; groups * 4];
        self.hits.read(0, &mut counted)?;
        self.seen.resize(groups, 0);
        for (group, reads) in counted.as_chunks::<4>().0.iter().enumerate() {
            let now = u32::from_le_bytes(*reads);
            let reads = now.wrapping_sub(self.seen[group]);
            self.seen[group] = now;
            if reads == 0 {
                continue;
            }
            let first = u32::try_from(group).unwrap_or(u32::MAX) * pieces;
            into.extend((first..first + pieces).map(|atom| {
                (
                    WeightAtom {
                        shape: self.shape.id,
                        atom,
                    },
                    reads,
                )
            }));
        }
        Ok(())
    }

    /// The slot refs atoms are named, by atom.
    #[must_use]
    pub fn slots(&self) -> &[Option<u32>] {
        &self.slots
    }
}

/// Which atoms an engine-owned run of a shape's slots holds (a ring-filled
/// shape: the pool cannot seat every atom beside the seats, so the engine
/// seats each commit's atoms itself, filled from the serving file, before
/// the commit reads them). A slot last read by commit `s` is taken for
/// another atom only once `s` has landed: the fence.
#[derive(Debug, Clone)]
pub struct Ring {
    /// The atom each ring slot holds.
    holder: Vec<Option<u32>>,
    /// The commit that last read each ring slot (0: none).
    used: Vec<u64>,
    /// Each atom's last read (the commit) and the commits between its last
    /// two reads (0: read once): when it is read next, as its reads so far
    /// say. Kept past an atom's eviction, so an atom commits read again and
    /// again keeps its pace across a refill.
    /// The gap saturates (a pace past `u32::MAX` commits is no pace).
    last: Vec<u64>,
    gap: Vec<u32>,
    /// Each atom's reads as of its last, each faded by the commits since it
    /// ([`Ring::rate`]): how often the routes name it lately. Kept past its
    /// eviction like its pace.
    reads: Vec<f32>,
    /// The ring slot each atom lies in ([`UNSEATED`]: none). A row-streamed
    /// table names an atom a row, hundreds of millions of them: what the
    /// ring keeps of each atom is host memory beside the budget, so it keeps
    /// it narrow.
    at: Vec<u32>,
    /// Where the next search for a free slot starts.
    next: usize,
    /// Whether each slot may hold an atom: a lent slot taken back may not
    /// until it is lent again ([`Ring::retire`], [`Ring::revive`]).
    live: Vec<bool>,
}

/// [`Ring`]'s `at` for an atom no slot holds.
const UNSEATED: u32 = u32::MAX;

/// Why [`Ring::reserve`] seated nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingShort {
    /// Every slot not already this commit's is read by a commit in flight:
    /// seat again once commit `until` has landed.
    Wait { until: u64 },
    /// The commit names more atoms than the ring holds: it can never seat.
    Never { named: u32, slots: u32 },
}

impl Ring {
    #[must_use]
    pub fn new(slots: u32, atoms: u32) -> Ring {
        Ring {
            holder: vec![None; slots as usize],
            used: vec![0; slots as usize],
            last: vec![0; atoms as usize],
            gap: vec![0; atoms as usize],
            reads: vec![0.0; atoms as usize],
            at: vec![UNSEATED; atoms as usize],
            next: 0,
            live: vec![true; slots as usize],
        }
    }

    /// One more slot, empty.
    pub fn grow(&mut self) {
        self.holder.push(None);
        self.used.push(0);
        self.live.push(true);
    }

    /// Takes `slot` out of the ring: its atom, if any, is unseated and
    /// answered. No commit that read it is in flight.
    pub fn retire(&mut self, slot: u32) -> Option<u32> {
        let k = slot as usize;
        let gone = self.holder.get_mut(k)?.take();
        if let Some(atom) = gone {
            self.at[atom as usize] = UNSEATED;
        }
        self.live[k] = false;
        self.used[k] = 0;
        gone
    }

    /// Puts a retired `slot` back in the ring, empty.
    pub fn revive(&mut self, slot: u32) {
        if let Some(live) = self.live.get_mut(slot as usize) {
            *live = true;
        }
    }

    /// The slots that may hold an atom and hold none.
    #[must_use]
    pub fn empty_slots(&self) -> u32 {
        let empty = (self.holder.iter().zip(&self.live))
            .filter(|(held, live)| held.is_none() && **live)
            .count();
        u32::try_from(empty).unwrap_or(u32::MAX)
    }

    /// The atom `slot` holds, if any.
    #[must_use]
    pub fn holder(&self, slot: u32) -> Option<u32> {
        self.holder.get(slot as usize).copied().flatten()
    }

    /// The slots that may hold an atom now.
    #[must_use]
    pub fn live_slots(&self) -> u32 {
        u32::try_from(self.live.iter().filter(|live| **live).count()).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn slots(&self) -> u32 {
        u32::try_from(self.holder.len()).unwrap_or(u32::MAX)
    }

    /// The ring slot `atom` lies in, if it is seated.
    #[must_use]
    pub fn slot_of(&self, atom: u32) -> Option<u32> {
        self.at
            .get(atom as usize)
            .copied()
            .filter(|&slot| slot != UNSEATED)
    }

    /// Selects slots for `atoms` for commit `seq` (commits up to `landed` have landed):
    /// an atom already seated is marked read by `seq`; the others take the
    /// free slots (none read past `landed`, none this commit's), the atom
    /// a slot held evicted. Answers each newly seated `(atom, slot,
    /// evicted)` for the caller to fill and address. All or nothing: a
    /// short ring changes nothing.
    ///
    /// `in_turn` (a row-streamed table) takes the first free slots from
    /// `next` on, whatever they hold. A table has close to a million slots
    /// and a token reads a few small rows of it: weighing every slot costs
    /// more than the rows it saves, and a row read often is evicted at most
    /// once a round, then read again.
    fn reserve(
        &mut self,
        atoms: &[u32],
        seq: u64,
        landed: u64,
        in_turn: bool,
    ) -> std::result::Result<Vec<(u32, u32, Option<u32>)>, RingShort> {
        let mut named: Vec<u32> = atoms
            .iter()
            .copied()
            .filter(|&atom| (atom as usize) < self.at.len())
            .collect();
        named.sort_unstable();
        named.dedup();
        let kept: std::collections::BTreeSet<u32> = named
            .iter()
            .filter_map(|&atom| self.slot_of(atom))
            .collect();
        let missing: Vec<u32> = named
            .iter()
            .copied()
            .filter(|&atom| self.slot_of(atom).is_none())
            .collect();
        if missing.is_empty() {
            // Every atom is seated already: a hit fills nothing.
            for &slot in &kept {
                self.read(slot as usize, seq);
            }
            return Ok(Vec::new());
        }
        // The free slots: read by no commit in flight and not kept for this
        // one. Of them the empty go first, then the atoms a slot is worth
        // least for ([`Ring::worth`]), ties from `next` round. A ring larger
        // than what its commits name keeps every atom they read again; one
        // smaller, read in a sweep (a wide fire's layers in turn), keeps the
        // atoms the sweep reads soonest, where evicting the least recently
        // read would evict each atom just before its next read; and of atoms
        // due alike, the ones the routes name most.
        // No held atom is worth less than an empty slot, so the walk stops
        // once it has an empty slot for every missing atom. `in_turn` counts
        // every free slot as an empty one.
        let count = self.holder.len();
        let mut free: Vec<(f64, usize, usize)> = Vec::new();
        let mut oldest = u64::MAX;
        let mut empty = 0;
        for k in 0..count {
            if empty == missing.len() {
                break;
            }
            let slot = (self.next + k) % count;
            let slot32 = u32::try_from(slot).unwrap_or(u32::MAX);
            if kept.contains(&slot32) || !self.live[slot] {
                continue;
            }
            if self.used[slot] <= landed {
                let worth = match self.holder[slot] {
                    Some(atom) if !in_turn => self.worth(atom, seq),
                    _ => {
                        empty += 1;
                        -1.0
                    }
                };
                free.push((worth, k, slot));
            } else {
                oldest = oldest.min(self.used[slot]);
            }
        }
        if free.len() < missing.len() {
            let slots = self.live_slots();
            if named.len() > slots as usize {
                return Err(RingShort::Never {
                    named: u32::try_from(named.len()).unwrap_or(u32::MAX),
                    slots,
                });
            }
            return Err(RingShort::Wait { until: oldest });
        }
        let order = |a: &(f64, usize, usize), b: &(f64, usize, usize)| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
        };
        if free.len() > missing.len() {
            free.select_nth_unstable_by(missing.len(), order);
            free.truncate(missing.len());
        }
        free.sort_unstable_by(order);
        let free: Vec<usize> = free.into_iter().map(|(_, _, slot)| slot).collect();
        for &slot in &kept {
            self.read(slot as usize, seq);
        }
        let mut seated = Vec::with_capacity(missing.len());
        for (&atom, &slot) in missing.iter().zip(&free) {
            seated.push((
                atom,
                u32::try_from(slot).unwrap_or(u32::MAX),
                self.holder[slot],
            ));
            self.next = (slot + 1) % count;
        }
        Ok(seated)
    }

    fn finish(&mut self, seated: &[(u32, u32, Option<u32>)], seq: u64, success: bool) {
        for &(atom, slot, evicted) in seated {
            if let Some(gone) = evicted {
                self.at[gone as usize] = UNSEATED;
            }
            self.holder[slot as usize] = success.then_some(atom);
            if success {
                self.at[atom as usize] = slot;
            }
            self.read(slot as usize, if success { seq } else { 0 });
        }
    }

    /// Marks `slot`'s atom read by commit `seq`.
    fn read(&mut self, slot: usize, seq: u64) {
        self.used[slot] = seq;
        if let Some(atom) = self.holder[slot] {
            let a = atom as usize;
            if self.last[a] != 0 && self.last[a] < seq {
                self.gap[a] = u32::try_from(seq - self.last[a]).unwrap_or(u32::MAX);
            }
            if self.last[a] < seq {
                self.reads[a] = (self.rate(atom, seq) + 1.0) as f32;
            }
            self.last[a] = seq;
        }
    }

    /// `atom`'s reads faded to commit `now`: each read counts `e^(-t/T)`
    /// a read `t` commits ago, `T` the ring's atoms, the commits it takes the
    /// routes to name as many atoms as the table holds at one a commit.
    fn rate(&self, atom: u32, now: u64) -> f64 {
        let a = atom as usize;
        let since = now.saturating_sub(self.last[a]) as f64;
        f64::from(self.reads[a]) * (-since / self.at.len().max(1) as f64).exp()
    }

    /// What a slot holding `atom` is worth at commit `now`: the reads it
    /// serves each commit it is held, its rate over the commits until its
    /// next read ([`Ring::next_read`]).
    fn worth(&self, atom: u32, now: u64) -> f64 {
        let until = self.next_read(atom, now).saturating_sub(now).max(1);
        self.rate(atom, now) / until as f64
    }

    /// The commit `atom` is read next, as its reads say, at commit `now`:
    /// its last read and the gap between its last two; one overdue that far
    /// as far past `now`; one read once, as far past `now` as its read lies
    /// behind it (no pace yet, and the longer unread the later).
    fn next_read(&self, atom: u32, now: u64) -> u64 {
        let (last, gap) = (self.last[atom as usize], u64::from(self.gap[atom as usize]));
        if gap == 0 {
            return now.saturating_add(now.saturating_sub(last));
        }
        let due = last.saturating_add(gap);
        if due >= now {
            due
        } else {
            now.saturating_add(now - due)
        }
    }

    /// The first of `atoms` no ring slot holds.
    #[must_use]
    pub fn first_unseated(&self, atoms: &[u32]) -> Option<u32> {
        atoms
            .iter()
            .copied()
            .find(|&atom| self.slot_of(atom).is_none())
    }
}

#[cfg(test)]
mod ring {
    use super::{Ring, RingShort};

    impl Ring {
        fn seat(
            &mut self,
            atoms: &[u32],
            seq: u64,
            landed: u64,
        ) -> std::result::Result<Vec<(u32, u32, Option<u32>)>, RingShort> {
            let seated = self.reserve(atoms, seq, landed, false)?;
            self.finish(&seated, seq, true);
            Ok(seated)
        }
    }

    /// A slot is empty until an atom is seated in it, and a retired slot is
    /// no room at all.
    #[test]
    fn the_empty_slots_are_the_live_ones_no_atom_holds() {
        let mut ring = Ring::new(4, 8);
        assert_eq!(ring.empty_slots(), 4);
        ring.seat(&[1, 5], 1, 0).expect("two fit");
        assert_eq!(ring.empty_slots(), 2);
        let held = (0..4)
            .find(|&slot| ring.holder(slot).is_none())
            .expect("one empty");
        ring.retire(held);
        assert_eq!(ring.empty_slots(), 1);
    }

    /// A fire's layers read in turn, each naming its atoms, more of them
    /// than the ring holds: least-recently-read eviction evicts each atom
    /// just before its next read and refills every one. The ring keeps the
    /// atoms it has read most and turns over the rest in the slots left, so
    /// a sweep of 8 atoms through 6 slots hits the ones it keeps.
    #[test]
    fn a_sweep_wider_than_the_ring_keeps_most_of_it() {
        let mut ring = Ring::new(6, 8);
        let (mut seq, mut misses, mut reads) = (0u64, 0usize, 0usize);
        for sweep in 0..200u32 {
            for layer in 0..4u32 {
                seq += 1;
                let atoms = [2 * layer, 2 * layer + 1];
                let seated = ring.seat(&atoms, seq, seq - 1).expect("one layer fits");
                if sweep >= 100 {
                    misses += seated.len();
                    reads += atoms.len();
                }
            }
        }
        assert!(misses * 2 <= reads, "{misses} misses of {reads} reads");
    }

    #[test]
    fn a_seated_atom_is_not_refilled_by_the_next_commit() {
        let mut ring = Ring::new(8, 100);
        let first = ring.seat(&[3, 4, 5], 1, 0).expect("an empty ring seats");
        assert_eq!(first.len(), 3);
        let slots: Vec<_> = [3, 4, 5].iter().map(|&a| ring.slot_of(a)).collect();
        // The next commit reads the same atoms, one in flight or landed:
        // nothing is filled, and each stays in its slot.
        assert_eq!(ring.seat(&[5, 4, 3], 2, 0), Ok(Vec::new()));
        assert_eq!(ring.seat(&[3, 4, 5], 3, 2), Ok(Vec::new()));
        let again: Vec<_> = [3, 4, 5].iter().map(|&a| ring.slot_of(a)).collect();
        assert_eq!(slots, again);
        // A commit reading one new atom fills that one alone.
        let seated = ring.seat(&[3, 4, 9], 4, 3).expect("free slots remain");
        assert_eq!(seated.len(), 1);
        assert_eq!(seated[0].0, 9);
        assert_eq!(
            seated[0].2, None,
            "an empty slot is taken before a held one"
        );
    }

    #[test]
    fn a_ring_grows_into_lent_slots_and_seats_atoms_in_them() {
        let mut ring = Ring::new(2, 100);
        ring.seat(&[1, 2], 1, 0).expect("the floor seats");
        // Full, and commit 1 in flight: nothing more seats.
        assert_eq!(ring.seat(&[3], 2, 0), Err(RingShort::Wait { until: 1 }));
        ring.grow();
        ring.grow();
        let seated = ring.seat(&[3, 4], 2, 0).expect("the lent slots take them");
        let slots: Vec<u32> = seated.iter().map(|&(_, slot, _)| slot).collect();
        assert_eq!(slots, vec![2, 3], "into the grown slots, nothing evicted");
        assert!(seated.iter().all(|&(_, _, evicted)| evicted.is_none()));
        assert_eq!(ring.first_unseated(&[1, 2, 3, 4]), None);
    }

    #[test]
    fn an_atom_in_a_returned_slot_is_refilled_on_its_next_use() {
        let mut ring = Ring::new(2, 100);
        ring.grow();
        ring.seat(&[1, 2, 3], 1, 0).expect("three slots seat");
        let lent = ring.slot_of(3).expect("atom 3 seated");
        assert_eq!(lent, 2, "atom 3 lies in the lent slot");
        // The lent slot is taken back: its atom is unseated, the slot holds
        // nothing and takes nothing.
        assert_eq!(ring.retire(lent), Some(3));
        assert_eq!(ring.first_unseated(&[1, 2, 3]), Some(3));
        assert_eq!(ring.live_slots(), 2);
        // Its next use fills it again, into a live slot (evicting the atom
        // read longest ago), never the returned one.
        let seated = ring.seat(&[3], 2, 1).expect("the floor takes it");
        assert_eq!(seated.len(), 1);
        assert_ne!(seated[0].1, lent);
        // A commit naming more atoms than live slots can never seat.
        assert_eq!(
            ring.seat(&[5, 6, 7], 3, 2),
            Err(RingShort::Never { named: 3, slots: 2 })
        );
        // Lent again: the slot takes an atom anew.
        ring.revive(lent);
        let seated = ring.seat(&[5, 6, 7], 3, 2).expect("three live slots");
        assert!(seated.iter().any(|&(_, slot, _)| slot == lent));
    }

    #[test]
    fn a_returned_slot_unseats_its_own_atom_and_no_other() {
        // What a change of the loan alone rewrites: the table entries of
        // the atoms in the slots given back, every other atom seated where
        // it was.
        let mut ring = Ring::new(2, 100);
        ring.grow();
        ring.grow();
        ring.seat(&[4, 5, 6, 7], 1, 0).expect("four slots seat");
        let before: Vec<_> = [4, 5, 6, 7].map(|a| ring.slot_of(a)).to_vec();
        assert_eq!(ring.holder(3), Some(7));
        assert_eq!(ring.retire(3), Some(7));
        assert_eq!(ring.holder(3), None);
        assert_eq!(
            ring.retire(3),
            None,
            "a slot given back twice unseats nothing"
        );
        assert_eq!(
            [4, 5, 6].map(|a| ring.slot_of(a)).to_vec(),
            before[..3].to_vec()
        );
        assert_eq!(ring.first_unseated(&[4, 5, 6, 7]), Some(7));
    }

    #[test]
    fn a_full_ring_evicts_the_atom_read_longest_ago() {
        let mut ring = Ring::new(4, 100);
        ring.seat(&[0, 1, 2, 3], 1, 0).expect("an empty ring seats");
        // Atoms 0 and 2 are read again; 1 is read longest ago, then 3.
        ring.seat(&[0, 2], 2, 1).expect("hits");
        ring.seat(&[3], 3, 2).expect("a hit");
        ring.seat(&[0, 2], 4, 3).expect("hits");
        let seated = ring.seat(&[7], 5, 4).expect("every slot landed");
        assert_eq!(seated, vec![(7, seated[0].1, Some(1))]);
        // Atoms 7 and 3 are due alike; 7, read once, goes before 3, read twice.
        let seated = ring.seat(&[8], 6, 5).expect("every slot landed");
        assert_eq!(seated[0].2, Some(7));
        // The atoms read again stayed.
        assert!([0, 2, 3].iter().all(|&atom| ring.slot_of(atom).is_some()));
    }

    /// A table's rows take the slots in turn: past a slot this commit reads
    /// and one a commit in flight reads, whatever the others are worth.
    #[test]
    fn a_tables_rows_take_the_free_slots_in_turn() {
        let mut ring = Ring::new(4, 10);
        let mut seat = |atoms: &[u32], seq, landed| {
            let seated = ring.reserve(atoms, seq, landed, true)?;
            ring.finish(&seated, seq, true);
            Ok(seated)
        };
        seat(&[0, 1, 2, 3], 1, 0).expect("empty slots");
        seat(&[0], 2, 1).expect("a hit");
        // Slot 0 goes first though its atom is read most; 1 is this commit's.
        let seated = seat(&[1, 7], 3, 2).expect("landed");
        assert_eq!(seated, vec![(7, 0, Some(0))]);
        // Commit 3 in flight still reads slots 0 and 1.
        let seated = seat(&[8, 9], 4, 2).expect("two free");
        assert_eq!(seated, vec![(8, 2, Some(2)), (9, 3, Some(3))]);
        assert_eq!(seat(&[5], 5, 2), Err(RingShort::Wait { until: 3 }));
    }

    #[test]
    fn a_ring_seats_each_commits_atoms_behind_the_fence() {
        let mut ring = Ring::new(4, 10);
        // Commit 1 seats three atoms (one named twice) in free slots.
        let seated = ring.seat(&[7, 2, 7, 5], 1, 0).expect("an empty ring seats");
        assert_eq!(seated.len(), 3);
        assert!(seated.iter().all(|(_, _, evicted)| evicted.is_none()));
        for atom in [2, 5, 7] {
            assert!(ring.slot_of(atom).is_some());
        }
        // Commit 2, commit 1 in flight: one free slot; an atom commit 1
        // seated is only marked.
        let slot7 = ring.slot_of(7);
        let seated = ring.seat(&[7, 9], 2, 0).expect("one slot is free");
        assert_eq!(seated.len(), 1);
        assert_eq!(seated[0].0, 9);
        assert_eq!(ring.slot_of(7), slot7);
        // Commit 3 with 1 and 2 in flight: every slot is read, so it waits
        // for the oldest, and changes nothing.
        let before = ring.clone().at;
        assert_eq!(ring.seat(&[1], 3, 0), Err(RingShort::Wait { until: 1 }));
        assert_eq!(ring.at, before);
        // Commit 1 landed: atom 1 takes a slot commit 1 alone read (2 or 5),
        // never 7 or 9, which commit 2 still reads.
        let seated = ring.seat(&[1], 3, 1).expect("commit 1 landed");
        let (_, _, evicted) = seated[0];
        assert!(matches!(evicted, Some(2) | Some(5)), "{seated:?}");
        assert!(ring.slot_of(7).is_some() && ring.slot_of(9).is_some());
        assert_eq!(ring.first_unseated(&[7, 9, 1]), None);
        assert_eq!(ring.first_unseated(&[7, evicted.unwrap()]), evicted);
        // More atoms than slots can never seat.
        assert_eq!(
            ring.seat(&[0, 1, 2, 3, 4], 4, 3),
            Err(RingShort::Never { named: 5, slots: 4 })
        );
    }
}

/// A set of slot refs, one bit a ref over the span they lie in: a ring's
/// loan is millions of refs (a table's rows of a few hundred bytes), which
/// a loan change compares whole, so the set costs a bit a ref and a pass,
/// not a hash a ref.
struct RefSet {
    low: u32,
    bits: Vec<u64>,
}

impl RefSet {
    fn of(refs: impl Iterator<Item = u32> + Clone) -> RefSet {
        let low = refs.clone().min().unwrap_or(0);
        let high = refs.clone().max().unwrap_or(0);
        let mut set = RefSet {
            low,
            bits: vec![0; ((high - low) as usize >> 6) + 1],
        };
        for r in refs {
            set.insert(r);
        }
        set
    }

    /// An empty set over `span`'s range: only refs in it are inserted.
    fn within(span: &RefSet) -> RefSet {
        RefSet {
            low: span.low,
            bits: vec![0; span.bits.len()],
        }
    }

    fn insert(&mut self, r: u32) {
        if let Some(k) = r.checked_sub(self.low).map(|k| k as usize)
            && let Some(word) = self.bits.get_mut(k >> 6)
        {
            *word |= 1 << (k & 63);
        }
    }

    fn contains(&self, r: u32) -> bool {
        r.checked_sub(self.low)
            .map(|k| k as usize)
            .and_then(|k| self.bits.get(k >> 6).map(|word| word >> (k & 63) & 1 == 1))
            .unwrap_or(false)
    }
}
