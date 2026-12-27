//! A merge's arm read again. A merge lands each arm in its own column in
//! place, so an op written in place over the merge's rows writes over the
//! arm's; and two merges over a common arm would lie in one column, the later
//! one's other arms landing in rows the first is still read from.

use crate::ops::Elemwise;
use crate::{Def, Guard, Node, Operands as _, Operation, Trace, Ty, ValueDecl, ValueId};

/// `trace` with each arm that is read again copied for its merge: one a later
/// merge joins too, and one a node reads once the merge has been read, by when
/// the merge's rows may be another value's. The merge joins the copy, taken
/// where the arm is made; the arm keeps a column no merge before the last
/// writes in. (A copy at the later read would be of rows already written
/// over.) A trace with no such arm is as it was.
#[must_use]
pub fn kept(mut trace: Trace) -> Trace {
    while let Some((arm, merge, guard)) = read_again(&trace) {
        trace = copied(&trace, arm, merge, &guard);
    }
    trace
}

/// The first arm read again, the merge joining it and the rows it joins.
fn read_again(trace: &Trace) -> Option<(ValueId, usize, Guard)> {
    // Each value's reads by nodes, an output's past them all.
    let mut first = vec![u32::MAX; trace.values.len()];
    let mut last = vec![0u32; trace.values.len()];
    let mut ids = Vec::new();
    for (at, node) in (1u32..).zip(&trace.nodes) {
        ids.clear();
        node.op.inputs(&mut ids);
        for id in &ids {
            first[id.0 as usize] = first[id.0 as usize].min(at);
            last[id.0 as usize] = at;
        }
    }
    for id in trace.outputs.iter().flat_map(crate::Output::values) {
        last[id.0 as usize] = u32::MAX;
    }
    // A merge's rows lie in those of a merge that joins it: read as they are.
    let mut joined_by = vec![None; trace.values.len()];
    for (at, decl) in trace.values.iter().enumerate().rev() {
        let (Def::Merge(arms), Ty::Tensor { .. }) = (&decl.def, &decl.ty) else {
            continue;
        };
        for (arm, _) in arms {
            // (a value no op makes lies in no merge's column)
            let arm = arm.0 as usize;
            if !matches!(trace.values[arm].def, Def::Op(_) | Def::Merge(_)) {
                continue;
            }
            if matches!(trace.values[arm].def, Def::Merge(_)) {
                first[arm] = first[arm].min(first[at]);
            }
            joined_by[arm].get_or_insert(at);
        }
    }
    for (at, decl) in trace.values.iter().enumerate() {
        let (Def::Merge(arms), Ty::Tensor { .. }) = (&decl.def, &decl.ty) else {
            continue;
        };
        for (arm, guard) in arms {
            let Some(last_merge) = joined_by[arm.0 as usize] else {
                continue;
            };
            if last_merge != at || last[arm.0 as usize] > first[at] {
                return Some((*arm, at, guard.clone()));
            }
        }
    }
    None
}

/// How many nodes have run once `value`'s every row is written.
fn made(trace: &Trace, value: ValueId) -> u32 {
    match &trace.values[value.0 as usize].def {
        Def::Op(node) => node + 1,
        Def::Merge(arms) => (arms.iter())
            .map(|(arm, _)| made(trace, *arm))
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

/// `trace` with the rows of `guard` that `merge` joins of `arm` copied as
/// soon as they are made, and the copy joined for them.
fn copied(trace: &Trace, arm: ValueId, merge: usize, guard: &Guard) -> Trace {
    let node = made(trace, arm);
    let copy = ValueId(arm.0 + 1);
    let mut trace: Trace = crate::tree::renumber(trace, &|v| {
        Some(ValueId(if v.0 > arm.0 { v.0 + 1 } else { v.0 }))
    })
    .expect("a renumbering cuts no value");
    for decl in &mut trace.values {
        if let Def::Op(at) = &mut decl.def
            && *at >= node
        {
            *at += 1;
        }
    }
    for hint in &mut trace.cover_hints {
        // (a hint the copy falls inside spans it too)
        if hint.nodes.start >= node {
            hint.nodes.start += 1;
        }
        if hint.nodes.end > node {
            hint.nodes.end += 1;
        }
    }
    let ty = trace.values[arm.0 as usize].ty.clone();
    let def = Def::Op(node);
    (trace.values).insert(copy.0 as usize, ValueDecl { def, ty });
    trace.nodes.insert(
        node as usize,
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: arm, y: copy }),
            guard: guard.clone(),
        },
    );
    if let Def::Merge(arms) = &mut trace.values[merge + 1].def {
        for (joined, _) in arms.iter_mut().filter(|(joined, _)| *joined == arm) {
            *joined = copy;
        }
    }
    trace
}
