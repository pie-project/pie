//! The ops each op must follow, the one builder every pass that reorders a
//! trace reads ([`crate::units::gather`], the compiler's branch layout):
//! producers of what it reads (through merges), a merge arm written over
//! rows past its own ahead of its siblings' writes, earlier ops touching a
//! cache it touches, earlier readers of a buffer it writes into, and the
//! last collective.

use crate::{Def, Guard, Operands, Operation, Trace, ValueId};

/// Each op's direct predecessors among the ops before it. A collective
/// follows every op before it, or those `window` back where one is given
/// (a pass that only looks that far back).
#[must_use]
pub fn predecessors(trace: &Trace, window: Option<u32>) -> Vec<Vec<u32>> {
    let n = trace.nodes.len();
    let mut producer: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    for (v, decl) in trace.values.iter().enumerate() {
        if let Def::Op(i) = decl.def
            && (i as usize) < n
        {
            producer[v].push(i);
        }
    }
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
    // A merge reads every arm's producer. An arm written over rows past its
    // own (a write into its column under a guard its arm's does not imply)
    // lands in place only because it is written before every other arm (the
    // recorder copies it otherwise): it stays ahead of each of their writes.
    // Arms that keep to their rows are written in any order.
    let mut merged: Vec<Option<Vec<Write<'_>>>> = vec![None; trace.values.len()];
    for v in 0..trace.values.len() {
        if let Def::Merge(arms) = &trace.values[v].def {
            let writes: Vec<Vec<Write<'_>>> = arms
                .iter()
                .map(|(arm, _)| {
                    let mut sink = Vec::new();
                    walk(trace, *arm, &mut sink, &merged);
                    sink
                })
                .collect();
            let nodes =
                |ws: &[Write<'_>]| -> Vec<u32> { ws.iter().flatten().map(|&(at, _)| at).collect() };
            for (i, (arm, guard)) in arms.iter().enumerate() {
                let wide = writes[i]
                    .iter()
                    .flatten()
                    .filter(|(_, g)| !g.implies(guard));
                for &(w, _) in wide {
                    let others = (arms.iter().zip(&writes))
                        .filter(|((other, _), _)| other != arm)
                        .flat_map(|(_, ws)| nodes(ws));
                    for at in others {
                        if w < at {
                            preds[at as usize].push(w);
                        }
                    }
                }
            }
            let mut all = Vec::new();
            for (arm, _) in arms {
                all.extend(producer[arm.0 as usize].iter().copied());
            }
            producer[v] = all;
            merged[v] = Some(writes.concat());
        }
    }
    let is_cache = |v: ValueId| matches!(trace.values[v.0 as usize].def, Def::Cache(_));
    let mut cache_touch: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    let mut readers: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    let mut last_collective: Option<u32> = None;
    let (mut ins, mut aliases) = (Vec::new(), Vec::new());
    for (j, node) in trace.nodes.iter().enumerate() {
        let j = j as u32;
        let p = &mut preds[j as usize];
        ins.clear();
        node.op.inputs(&mut ins);
        for &v in &ins {
            if is_cache(v) {
                let touched = cache_touch.entry(v.0).or_default();
                p.extend(touched.iter().copied());
                touched.push(j);
            } else {
                p.extend(producer[v.0 as usize].iter().copied().filter(|&i| i < j));
                readers[v.0 as usize].push(j);
            }
        }
        aliases.clear();
        node.op.aliases(&mut aliases);
        for &(_, into) in &aliases {
            p.extend(readers[into.0 as usize].iter().copied().filter(|&i| i < j));
            p.extend(producer[into.0 as usize].iter().copied().filter(|&i| i < j));
        }
        if let Some(c) = last_collective {
            p.push(c);
        }
        if matches!(node.op, Operation::Collective(_)) {
            let from = window.map_or(0, |window| j.saturating_sub(window));
            p.extend(from..j);
            last_collective = Some(j);
        }
        p.sort_unstable();
        p.dedup();
    }
    preds
}

/// A write landing in a column: the node and its guard, or `None` for what
/// the fire is handed (an input, a weight), which lands before every node.
pub type Write<'t> = Option<(u32, &'t Guard)>;

/// The writes landing in `id`'s column: its op's, and those of what that op
/// is written in place over; a merge's arms'. The recorder judges a merge's
/// arms by these, and [`predecessors`] keeps the order that judgment needs.
pub fn column_writes<'t>(trace: &'t Trace, id: ValueId, sink: &mut Vec<Write<'t>>) {
    walk(trace, id, sink, &[]);
}

/// [`column_writes`], a merge's own writes taken from `merged` where it
/// holds them (a merge chain is walked once).
fn walk<'t>(
    trace: &'t Trace,
    id: ValueId,
    sink: &mut Vec<Write<'t>>,
    merged: &[Option<Vec<Write<'t>>>],
) {
    match &trace.values[id.0 as usize].def {
        Def::Op(at) if (*at as usize) < trace.nodes.len() => {
            let node = &trace.nodes[*at as usize];
            sink.push(Some((*at, &node.guard)));
            let mut pairs = Vec::new();
            node.op.aliases(&mut pairs);
            for (out, over) in pairs {
                if out == id {
                    walk(trace, over, sink, merged);
                }
            }
        }
        Def::Merge(arms) => {
            if let Some(Some(writes)) = merged.get(id.0 as usize) {
                sink.extend(writes.iter().copied());
                return;
            }
            for (arm, _) in arms {
                walk(trace, *arm, sink, merged);
            }
        }
        _ => sink.push(None),
    }
}
