//! Values the stepwise WGSL runtime reads where they lie: a row-local
//! chain over a readout plane that no step writes.
//!
//! A stage's epilogue often reads the logits only through row reductions,
//! a row's gather and a row's top-k of some elementwise function of them: a
//! log-softmax and what it scores, a rank among the row. Stepped one op at a
//! time, each link of that chain is a `[rows, vocab]` value of the stage's
//! heap, and the readout itself one more the host copies in, so the heap
//! grows by planes a row and a long prompt's scoring pass no longer fits
//! the segment it must lie in. None of those planes is needed: every reader
//! takes one element of the chain at a time (through the runtime's `ld_*`),
//! which it can compute from the readout's own seat, the per-row values the
//! chain's broadcasts carry, and constants.
//!
//! [`Rows::of`] finds those values by the rule Metal's streamed emitter
//! keeps (`codegen::metal::rows`): a two-dimensional f32 or bool value,
//! its last axis the row (more than one element), that is an output the
//! readout seats or an elementwise op, broadcast or view of such values and
//! of stored ones, every reader of which is another such value, a reduction
//! along the row, a row's gather or a row's top-k. No step launches its
//! node and it takes no bytes; a step reading it evaluates its chain
//! (`chain_eval` in the runtime) from the program [`Rows::table`] lays
//! after the stage's op params, each op as its own step computes an element.
//! An output read where it lies is a lane's readout rows, which lie end to
//! end in that lane's own seat: it takes no bytes, the host writes the
//! seat's window of them into the stage's config ([`CFG_SEAT_AT`],
//! [`CFG_SEAT_END`], [`CFG_SEAT_DTYPE`]) at each pass, and the steps read
//! the seat through [`SEAT_GROUP`], refused (`OUT_OF_BOUNDS`) past the
//! window: the seat holds every lane's readout of the fire, and a guest
//! reads its own rows of it alone. One window a stage: a stage that would
//! seat two outputs seats neither.
//!
//! The runtime evaluates a chain in [`CHAIN_REGISTERS`] registers, an
//! element of each of its values: a chain longer than that is written from
//! its top down until every chain fits.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use eta_ir::Dtype;
use eta_ir::artifact::{Dimension, LaunchOp, LaunchStagePlan, SymbolicExtent};
use eta_ir::op::tags;

use crate::codegen::rows::{plane_of, same_plane, single};
use crate::codegen::steps::{Call, plain_of};
use crate::codegen::wgsl_analysis::result_bases;

/// The values a chain's evaluation keeps an element of at once: the
/// runtime's register file (`CHAIN_REGISTERS` in it), a chain's length
/// bound.
pub const CHAIN_REGISTERS: usize = 16;

/// The config table's words (`eta_exec::tables::Cfg`, by word) holding the
/// seated output's window: its first byte in the seat, the byte past its
/// last, and its dtype's wire tag (f32 or bf16).
pub const CFG_SEAT_AT: u32 = 4;
pub const CFG_SEAT_END: u32 = 5;
pub const CFG_SEAT_DTYPE: u32 = 6;
/// The config table's word stating that the stage reads a value where it
/// lies, so its steps consult the chain table ([`Rows::table`]).
pub const CFG_CHAINS: u32 = 7;

/// The bind group the steps read the seat through (binding 0 of it): beside
/// the runtime's own group 0, which a backend caches per segment.
pub const SEAT_GROUP: u32 = 1;

/// The flag of an operand word naming a register of the chain (its low bits
/// the register), not a stored value.
pub const CHAIN_REGISTER: u32 = 0x8000_0000;

/// The words of a chain's entry: its node, what it computes and its
/// step's selector ([`ChainKind::word`]), its three operands.
pub const CHAIN_ENTRY_WORDS: usize = 5;

/// What a chain's entry computes, as the runtime's `chain_eval` branches
/// (its `CHAIN_*` numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ChainKind {
    /// A reshape: its source's element.
    Copy = 0,
    /// The seated output's element (`seat_f`).
    Seat = 1,
    Unary = 2,
    Arith = 3,
    Compare = 4,
    Logic = 5,
    Select = 6,
    /// Its source's element along the row (`bcast_src`).
    Broadcast = 7,
}

impl ChainKind {
    /// The kind of node `tag`'s entry, and its step's selector.
    #[must_use]
    pub fn of(tag: u8) -> (Self, u32) {
        match (tag, plain_of(tag)) {
            (tags::OUTPUT, _) => (Self::Seat, 0),
            (_, Some((Call::Unary, which))) => (Self::Unary, which),
            (_, Some((Call::Arith, which))) => (Self::Arith, which),
            (_, Some((Call::Compare, which))) => (Self::Compare, which),
            (_, Some((Call::Logic, which))) => (Self::Logic, which),
            (_, Some((Call::Select, which))) => (Self::Select, which),
            (_, Some((Call::Broadcast, which))) => (Self::Broadcast, which),
            (_, Some((_, which))) => (Self::Copy, which),
            (_, None) => (Self::Copy, 0),
        }
    }

    /// An entry's second word: the kind over the selector.
    #[must_use]
    pub fn word(self, selector: u32) -> u32 {
        ((self as u32) << 16) | (selector & 0xFFFF)
    }
}

/// The values of a stage read where they lie, by the node computing each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    /// The nodes whose (one) result no step writes.
    nodes: BTreeSet<usize>,
    /// The node each of those results is computed by.
    producer: BTreeMap<u32, usize>,
}

impl Rows {
    /// The values `plan` reads where they lie (the module's rule).
    #[must_use]
    pub fn of(plan: &LaunchStagePlan) -> Self {
        let bases = result_bases(plan);
        let types = &plan.value_types;
        let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (node, op) in plan.ops.iter().enumerate() {
            for value in op.reads() {
                readers.entry(value).or_default().push(node);
            }
        }
        let mut nodes: BTreeSet<usize> = (0..plan.ops.len())
            .filter(|&node| computes_in_place(&plan.ops[node], bases[node], types))
            .collect();
        // One window a stage ([`CFG_SEAT_AT`]): two outputs seated would
        // need two, so neither is.
        let outputs: Vec<usize> = nodes
            .iter()
            .copied()
            .filter(|&node| plan.ops[node].tag == tags::OUTPUT)
            .collect();
        if outputs.len() > 1 {
            for node in outputs {
                nodes.remove(&node);
            }
        }
        loop {
            // A value stays read where it lies while every reader of it
            // takes it so, and its chain fits the registers.
            let mut dropped: Vec<usize> = nodes
                .iter()
                .copied()
                .filter(|&node| {
                    readers.get(&bases[node]).is_some_and(|readers| {
                        readers
                            .iter()
                            .any(|&reader| !takes(plan, &bases, &nodes, reader, bases[node]))
                    })
                })
                .collect();
            if dropped.is_empty() {
                let rows = Self::over(&nodes, &bases);
                dropped = nodes
                    .iter()
                    .copied()
                    .filter(|&node| rows.chain(plan, bases[node]).len() > CHAIN_REGISTERS)
                    .collect();
                // The longest go first: what they read may fit once they
                // are written.
                let longest = dropped
                    .iter()
                    .map(|&node| rows.chain(plan, bases[node]).len())
                    .max();
                dropped.retain(|&node| Some(rows.chain(plan, bases[node]).len()) == longest);
            }
            if dropped.is_empty() {
                break;
            }
            for node in dropped {
                nodes.remove(&node);
            }
        }
        // A value no reader takes is written as before.
        nodes.retain(|&node| readers.get(&bases[node]).is_some_and(|r| !r.is_empty()));
        Self::over(&nodes, &bases)
    }

    fn over(nodes: &BTreeSet<usize>, bases: &[u32]) -> Self {
        Self {
            nodes: nodes.clone(),
            producer: nodes.iter().map(|&node| (bases[node], node)).collect(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Whether node `node`'s result is read where it lies: no step launches
    /// it.
    #[must_use]
    pub fn computes(&self, node: usize) -> bool {
        self.nodes.contains(&node)
    }

    /// The node computing `value` where it is read, if it is one.
    #[must_use]
    pub fn read_in_place(&self, value: u32) -> Option<usize> {
        self.producer.get(&value).copied()
    }

    /// The values read where they lie: no bytes of the heap.
    pub fn values(&self) -> impl Iterator<Item = u32> + '_ {
        self.producer.keys().copied()
    }

    /// The nodes evaluating `value` at an element: its own and every such
    /// node it reads, in node order (each after those it reads).
    #[must_use]
    pub fn chain(&self, plan: &LaunchStagePlan, value: u32) -> Vec<usize> {
        let mut chain = BTreeSet::new();
        let mut open = alloc::vec![value];
        while let Some(value) = open.pop() {
            let Some(node) = self.read_in_place(value) else {
                continue;
            };
            if chain.insert(node) {
                open.extend(plan.ops[node].reads());
            }
        }
        chain.into_iter().collect()
    }

    /// The stored values `value`'s chain reads: what a step reading it
    /// reads, held through that step.
    #[must_use]
    pub fn roots(&self, plan: &LaunchStagePlan, value: u32) -> Vec<u32> {
        let roots: BTreeSet<u32> = self
            .chain(plan, value)
            .iter()
            .flat_map(|&node| plan.ops[node].reads())
            .filter(|&read| self.read_in_place(read).is_none())
            .collect();
        roots.into_iter().collect()
    }

    /// The output read where it lies, if one is: the host writes its seat's
    /// window into the stage's config in place of copying its rows.
    #[must_use]
    pub fn seated(&self, plan: &LaunchStagePlan) -> Option<u32> {
        self.producer
            .iter()
            .find(|&(_, &node)| plan.ops[node].tag == tags::OUTPUT)
            .map(|(&value, _)| value)
    }

    /// The words of the chain table after a stage's op params: a word a
    /// value (0 for one stored, else its program's first word, counted
    /// from the table's), then each program: its entries' count, and an
    /// entry ([`CHAIN_ENTRY_WORDS`]) a node of its chain in order: the
    /// node, its kind and step's selector, and each operand, a register
    /// ([`CHAIN_REGISTER`] and the entry computing it) or the stored value.
    #[must_use]
    pub fn table(&self, plan: &LaunchStagePlan) -> Vec<u32> {
        let bases = result_bases(plan);
        let mut words = alloc::vec![0u32; plan.value_types.len()];
        for value in self.producer.keys().copied() {
            let chain = self.chain(plan, value);
            let start = u32::try_from(words.len()).unwrap_or(u32::MAX);
            if let Some(slot) = words.get_mut(value as usize) {
                *slot = start;
            }
            words.push(u32::try_from(chain.len()).unwrap_or(u32::MAX));
            for &node in &chain {
                let op = &plan.ops[node];
                let (kind, selector) = ChainKind::of(op.tag);
                words.push(u32::try_from(node).unwrap_or(u32::MAX));
                words.push(kind.word(selector));
                for k in 0..3 {
                    let word = op.args.get(k).map_or(u32::MAX, |&arg| {
                        match chain.iter().position(|&n| bases[n] == arg) {
                            Some(register) if self.read_in_place(arg).is_some() => {
                                CHAIN_REGISTER | u32::try_from(register).unwrap_or(0)
                            }
                            _ => arg,
                        }
                    });
                    words.push(word);
                }
            }
        }
        words
    }

    /// The table's words, a stage's own: what its op-params table holds
    /// past the params ([`Rows::table`]), fixed by the plan alone.
    #[must_use]
    pub fn table_words(plan: &LaunchStagePlan) -> usize {
        Self::of(plan).table(plan).len()
    }
}

fn is_float(types: &[eta_ir::artifact::LaunchPlanValue], value: u32) -> bool {
    types
        .get(value as usize)
        .is_some_and(|ty| matches!(ty.dtype, Dtype::F32 | Dtype::Bf16))
}

/// Whether `op`, its result `value`, can be computed where it is read, as
/// its step computes an element: a plane of f32 or bool, an output or an
/// elementwise op, broadcast or view over planes of its own rows and single
/// values, on the runtime's f32 path.
fn computes_in_place(
    op: &LaunchOp,
    value: u32,
    types: &[eta_ir::artifact::LaunchPlanValue],
) -> bool {
    let Some(ty) = types.get(value as usize) else {
        return false;
    };
    if op.result_count != 1 || plane_of(&ty.axes).is_none() {
        return false;
    }
    let f32_out = ty.dtype == Dtype::F32;
    let bool_out = ty.dtype == Dtype::Bool;
    if !f32_out && !bool_out {
        return false;
    }
    let operands_fit = || {
        op.args
            .iter()
            .all(|&arg| same_plane(types, arg, value) || single(types, arg))
    };
    let some_float = || op.args.iter().any(|&arg| is_float(types, arg));
    match op.tag {
        // A lane's readout rows, end to end in its own seat.
        tags::OUTPUT => {
            f32_out
                && matches!(
                    ty.axes.first(),
                    Some(Dimension::Symbolic(SymbolicExtent::SampledRows))
                )
        }
        tags::RESHAPE => op
            .args
            .first()
            .is_some_and(|&source| same_plane(types, source, value)),
        tags::BROADCAST => op.args.len() == 1,
        tag => match plain_of(tag) {
            Some((Call::Unary, _)) => operands_fit(),
            Some((Call::Arith, _)) => f32_out && some_float() && operands_fit(),
            Some((Call::Compare, _)) => some_float() && operands_fit(),
            Some((Call::Logic, _)) => bool_out && operands_fit(),
            Some((Call::Select, _)) => operands_fit(),
            _ => false,
        },
    }
}

/// Whether node `reader` takes `value` as read where it lies, while `nodes`
/// are: another such node, or a reduction along the row, a row's gather or
/// a row's top-k of it.
fn takes(
    plan: &LaunchStagePlan,
    bases: &[u32],
    nodes: &BTreeSet<usize>,
    reader: usize,
    value: u32,
) -> bool {
    let op = &plan.ops[reader];
    if nodes.contains(&reader) {
        // A broadcast reads its source at its own element only where the
        // source is a plane of its rows: no other shape is computed in
        // place.
        return op.tag != tags::BROADCAST || same_plane(&plan.value_types, value, bases[reader]);
    }
    let first = op.args.first() == Some(&value);
    let only_first = first && op.args.iter().skip(1).all(|&arg| arg != value);
    match op.tag {
        tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN => first,
        tags::GATHER_ROW => only_first,
        tags::TOP_K => first,
        _ => false,
    }
}

/// Whether `words` is a chain table the runtime may walk for `plan`: each
/// value's word 0 or a program's first word within the table, each program
/// at most [`CHAIN_REGISTERS`] entries within it, each entry a node of the
/// stage whose operands are values of it or registers of earlier entries.
pub fn check_table(plan: &LaunchStagePlan, words: &[u32]) -> Result<(), String> {
    let values = plan.value_types.len();
    if words.len() < values {
        return Err(format!(
            "a chain table of {} words for {values} values",
            words.len()
        ));
    }
    for (value, &start) in words[..values].iter().enumerate() {
        if start == 0 {
            continue;
        }
        let start = start as usize;
        let count = *words.get(start).ok_or_else(|| {
            format!("value {value}'s chain starts at word {start}, past the table")
        })? as usize;
        if count == 0 || count > CHAIN_REGISTERS {
            return Err(format!("value {value}'s chain of {count} entries"));
        }
        let end = start + 1 + count * CHAIN_ENTRY_WORDS;
        let entries = words
            .get(start + 1..end)
            .ok_or_else(|| format!("value {value}'s chain ends at word {end}, past the table"))?;
        for (at, entry) in entries
            .as_chunks::<CHAIN_ENTRY_WORDS>()
            .0
            .iter()
            .enumerate()
        {
            if entry[0] as usize >= plan.ops.len() {
                return Err(format!("value {value}'s chain names op {}", entry[0]));
            }
            for &operand in &entry[2..] {
                let fits = operand == u32::MAX
                    || if operand & CHAIN_REGISTER != 0 {
                        ((operand & !CHAIN_REGISTER) as usize) < at
                    } else {
                        (operand as usize) < values
                    };
                if !fits {
                    return Err(format!(
                        "value {value}'s chain entry {at} reads {operand:#x}, no value or earlier register"
                    ));
                }
            }
        }
    }
    Ok(())
}
