//! What a carve's columns hold when they are read. Values share a column (an
//! op written in place over its input, a merge's arms landing in the merge's
//! rows), so a write of one is a write over the others: a value read after
//! another was written over its rows is read wrong, and nothing else says so.
//!
//! A column's rows are each a lane's, and a lane is of one class: the writes
//! of two classes lie apart. So the columns are followed class by class, over
//! the nodes the class runs, in their order.

use poem_ir::{ClassTable, Def, Operands as _, Trace, ValueId};

use crate::arena::{Placement, root};

/// Who reads a value ([`Overwritten::by`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reader {
    Node(u32),
    /// An output of the plan, read once every node has run.
    Output(String),
}

/// A value read out of rows another value has been written over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Overwritten {
    /// The value whose rows are read (a merge's arm, where the reader names
    /// the merge), and what the reader names.
    pub value: ValueId,
    pub named: ValueId,
    pub by: Reader,
    /// The first value written over it, and the node that wrote it.
    pub over: ValueId,
    pub node: u32,
    /// Whether that node writes in place over what it reads there; else the
    /// value landed in rows it shares, as an arm of a later merge does.
    pub in_place: bool,
    /// A class of lanes this happens to.
    pub class: u32,
}

/// The value whose rows `value` names for `class`: a merge's is its arm's.
fn landed(
    trace: &Trace,
    classes: &ClassTable,
    mut value: ValueId,
    class: usize,
) -> Option<ValueId> {
    while let Def::Merge(arms) = &trace.values.get(value.0 as usize)?.def {
        let arm = (*classes.arms_of(value)?.get(class)?)?;
        value = arms.get(usize::from(arm))?.0;
    }
    Some(value)
}

/// Every value `placements` has read after its rows were written over, each
/// reader and value once.
#[must_use]
pub fn overwritten(
    trace: &Trace,
    classes: &ClassTable,
    placements: &[Placement],
) -> Vec<Overwritten> {
    // Each value's column, where it lies in one two nodes write: no other can
    // hold another value than is read.
    let mut writers = vec![0u32; placements.len()];
    let mut columns: Vec<Option<u32>> = (0u32..)
        .zip(placements)
        .map(|(at, _)| {
            let at = root(placements, ValueId(at)).0;
            matches!(placements[at as usize], Placement::Arena { .. }).then_some(at)
        })
        .collect();
    let mut ids = Vec::new();
    for node in &trace.nodes {
        ids.clear();
        node.op.outputs(&mut ids);
        for id in &ids {
            if let Some(at) = columns[id.0 as usize] {
                writers[at as usize] += 1;
            }
        }
    }
    for column in &mut columns {
        *column = column.filter(|&at| writers[at as usize] > 1);
    }
    // Those columns' reads and writes, node by node.
    let mut touched: Vec<(u32, u32, ValueId, bool)> = Vec::new();
    for (at, node) in (0u32..).zip(&trace.nodes) {
        for writes in [false, true] {
            ids.clear();
            if writes {
                node.op.outputs(&mut ids);
            } else {
                node.op.inputs(&mut ids);
            }
            touched.extend(ids.iter().filter_map(|&id| {
                let column = columns[id.0 as usize]?;
                Some((at, column, id, writes))
            }));
        }
    }
    let outputs: Vec<(&str, u32, ValueId)> = (trace.outputs.iter())
        .flat_map(|output| output.values().map(move |id| (output.name.as_str(), id)))
        .filter_map(|(name, id)| Some((name, columns[id.0 as usize]?, id)))
        .collect();

    let mut found: Vec<Overwritten> = Vec::new();
    // What each column's rows were written, in order.
    let mut written: Vec<Vec<(u32, ValueId)>> = vec![Vec::new(); placements.len()];
    for class in 0..classes.classes.len() {
        let mut read = |writes: &[(u32, ValueId)], named: ValueId, by: &dyn Fn() -> Reader| {
            let Some(value) = landed(trace, classes, named, class) else {
                return;
            };
            // (an input lies there before any node runs)
            let from = match writes.iter().rposition(|&(_, wrote)| wrote == value) {
                Some(made) => made + 1,
                None if matches!(trace.values[value.0 as usize].def, Def::Op(_)) => return,
                None => 0,
            };
            let Some(&(node, over)) = writes.get(from) else {
                return;
            };
            let by = by();
            if !(found.iter()).any(|read| read.value == value && read.by == by) {
                found.push(Overwritten {
                    value,
                    named,
                    by,
                    over,
                    node,
                    in_place: false,
                    class: class as u32,
                });
            }
        };
        for &(at, column, id, writes) in &touched {
            if !classes.node_mask[at as usize].contains(class) {
                continue;
            }
            if writes {
                written[column as usize].push((at, id));
            } else {
                read(&written[column as usize], id, &|| Reader::Node(at));
            }
        }
        for &(name, column, id) in &outputs {
            read(&written[column as usize], id, &|| {
                Reader::Output(name.to_string())
            });
        }
        for &(_, column, ..) in &touched {
            written[column as usize].clear();
        }
    }
    if !found.is_empty() {
        let aliased = poem_ir::cover::effective_aliases(trace, classes);
        for read in &mut found {
            read.in_place = aliased.iter().any(|&(out, _)| out == read.over);
        }
    }
    found
}
