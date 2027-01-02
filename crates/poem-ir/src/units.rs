//! A trace's ops laid so each row axis's run in as few stretches as they
//! allow: a program's readings may be stated in any order, and the ops over
//! one axis (a capture unit) still run as one stretch where nothing between
//! them needs another axis's.
//!
//! An op's axis is its outputs' row axis; an op of no rows (a weight's
//! cast) runs in its first reader's unit, and one that prepares a host
//! record (any output a struct) runs ahead of every unit, and has none.
//! [`gather`] reorders only where an axis's ops resume after another
//! axis's, and only as [`crate::deps::predecessors`] allow. A cover's span
//! moves whole. Where the dependencies themselves interleave the axes (a
//! patch stem, the token trunk it feeds, a patch head reading the trunk) a
//! unit resumes: it runs a stretch each side.
//!
//! An op that only feeds another axis's ops (each cross-attention's keys
//! and values, projected from a context's token rows and read by a voxel
//! block) is not drawn into its own axis's stretch ahead of them: [`sink`]
//! lays it just before its first reader, so what it writes is live only
//! from where it is needed, never across every stage before it.

use std::collections::{BTreeMap, BTreeSet};

use crate::{Def, Operands, RowAxis, Trace, Ty, ValueId};

/// The row axis of the unit an op runs in: its outputs' row axis; `None`
/// where they lie on none, or on two (which the compiler refuses by name),
/// or where the op prepares a host record.
fn axis_of(trace: &Trace, node: &crate::Node, outs: &mut Vec<ValueId>) -> Option<RowAxis> {
    outs.clear();
    node.op.outputs(outs);
    let tys = || {
        outs.iter()
            .filter_map(|value| trace.values.get(value.0 as usize).map(|d| &d.ty))
    };
    if tys().any(|ty| matches!(ty, Ty::Struct(_))) {
        return None;
    }
    let mut found = None;
    for ty in tys() {
        let Ty::Tensor { shape, .. } = ty else {
            continue;
        };
        let Some(axis) = shape.first().and_then(|dim| dim.axis()) else {
            continue;
        };
        match found {
            None => found = Some(axis),
            Some(held) if held == axis => {}
            Some(_) => return None,
        }
    }
    found
}

/// Each op's first reader: the earliest op reading one of its outputs
/// (through merges), `None` for an op no op reads.
#[must_use]
pub fn first_readers(trace: &Trace) -> Vec<Option<u32>> {
    let mut first: Vec<Option<u32>> = vec![None; trace.values.len()];
    let mut ins = Vec::new();
    for (j, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            let at = &mut first[v.0 as usize];
            *at = Some(at.map_or(j as u32, |held| held.min(j as u32)));
        }
    }
    // A merge's reader reads its arms: a later merge reads an earlier one.
    for v in (0..trace.values.len()).rev() {
        if let (Def::Merge(arms), Some(reader)) = (&trace.values[v].def, first[v]) {
            for (arm, _) in arms {
                let at = &mut first[arm.0 as usize];
                *at = Some(at.map_or(reader, |held| held.min(reader)));
            }
        }
    }
    let mut outs = Vec::new();
    trace
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            outs.clear();
            node.op.outputs(&mut outs);
            outs.iter()
                .filter_map(|v| first[v.0 as usize])
                .filter(|&j| j as usize != i)
                .min()
        })
        .collect()
}

/// Each op's unit axis: its own ([`axis_of`]), or for an op of no rows that
/// prepares no record (a weight's cast), its first reader's, as the
/// compiler launches it; `None` for a preparing op, or one no op reads.
fn unit_axes(trace: &Trace) -> Vec<Option<RowAxis>> {
    let mut outs = Vec::new();
    let mut axes: Vec<Option<RowAxis>> = Vec::with_capacity(trace.nodes.len());
    let mut prepares = Vec::with_capacity(trace.nodes.len());
    for node in &trace.nodes {
        axes.push(axis_of(trace, node, &mut outs));
        prepares.push(outs.iter().any(|v| {
            matches!(
                trace.values.get(v.0 as usize).map(|d| &d.ty),
                Some(Ty::Struct(_))
            )
        }));
    }
    let readers = first_readers(trace);
    for i in (0..trace.nodes.len()).rev() {
        if axes[i].is_none() && !prepares[i] {
            axes[i] = readers[i].and_then(|j| axes[j as usize]);
        }
    }
    axes
}

/// The stretches `axes` run in: one each time the axis changes.
fn stretches(axes: &[Option<RowAxis>]) -> usize {
    let mut last = None;
    let mut count = 0;
    for axis in axes.iter().flatten() {
        if last != Some(axis) {
            count += 1;
            last = Some(axis);
        }
    }
    count
}

/// Whether some axis's ops resume after another axis's ran.
fn interleaved(axes: &[Option<RowAxis>]) -> bool {
    let mut seen: BTreeSet<RowAxis> = BTreeSet::new();
    stretches(axes)
        > axes
            .iter()
            .flatten()
            .filter(|axis| seen.insert(**axis))
            .count()
}

/// The blocks the ops move in: a top-level cover's span whole, else one op.
fn blocks(trace: &Trace) -> Vec<std::ops::Range<u32>> {
    let n = trace.nodes.len() as u32;
    let mut spans: Vec<std::ops::Range<u32>> = crate::cover::top_level_covers(&trace.covers)
        .into_iter()
        .map(|id| trace.covers[id.0 as usize].span.clone())
        .filter(|span| !span.is_empty())
        .collect();
    spans.sort_by_key(|span| span.start);
    let mut out = Vec::new();
    let mut at = 0u32;
    for span in spans {
        out.extend((at..span.start).map(|i| i..i + 1));
        at = at.max(span.end);
        out.push(span);
    }
    out.extend((at..n).map(|i| i..i + 1));
    out
}

/// `trace` with each row axis's ops in as few stretches as its dependencies
/// allow, where it interleaved them, and each op that only feeds another
/// axis laid just before its first reader ([`sink`]); else as it is.
#[must_use]
pub fn gather(trace: Trace) -> Trace {
    let axes = unit_axes(&trace);
    let blocks = blocks(&trace);
    let mut block_of = vec![0usize; trace.nodes.len()];
    for (b, span) in blocks.iter().enumerate() {
        for i in span.clone() {
            block_of[i as usize] = b;
        }
    }
    let block_axis: Vec<Option<RowAxis>> = blocks
        .iter()
        .map(|span| span.clone().find_map(|i| axes[i as usize]))
        .collect();
    let preds = crate::deps::predecessors(&trace, None);
    let mut waits: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); blocks.len()];
    let mut follows: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (b, span) in blocks.iter().enumerate() {
        for i in span.clone() {
            for &p in &preds[i as usize] {
                let pb = block_of[p as usize];
                if pb != b && waits[b].insert(pb) {
                    follows[pb].push(b);
                }
            }
        }
    }
    let stated: Vec<usize> = (0..blocks.len()).collect();
    let gathered = if interleaved(&axes) {
        fewest_stretches(&blocks, &block_axis, waits, &follows)
            .filter(|order| {
                let laid: Vec<Option<RowAxis>> = order
                    .iter()
                    .flat_map(|&b| blocks[b].clone())
                    .map(|i| axes[i as usize])
                    .collect();
                stretches(&laid) < stretches(&axes)
            })
            .unwrap_or_else(|| stated.clone())
    } else {
        stated.clone()
    };
    let order = sink(&trace, &blocks, &block_of, &block_axis, &follows, gathered);
    if order == stated {
        return trace;
    }
    let nodes: Vec<u32> = order.iter().flat_map(|&b| blocks[b].clone()).collect();
    permute(trace, &nodes)
}

/// The blocks in the fewest stretches of each axis their dependencies
/// (`waits`, `follows`) allow; `None` where they close a cycle.
fn fewest_stretches(
    blocks: &[std::ops::Range<u32>],
    block_axis: &[Option<RowAxis>],
    mut waits: Vec<BTreeSet<usize>>,
    follows: &[Vec<usize>],
) -> Option<Vec<usize>> {
    // The axes each axis's ops depend on (through any op): an axis runs
    // after every axis it depends on has run out.
    let mut after: Vec<BTreeSet<RowAxis>> = vec![BTreeSet::new(); blocks.len()];
    let mut needs: BTreeMap<RowAxis, BTreeSet<RowAxis>> = BTreeMap::new();
    let mut left: BTreeMap<RowAxis, usize> = BTreeMap::new();
    for b in 0..blocks.len() {
        let mut held = BTreeSet::new();
        for &pb in &waits[b] {
            held.extend(after[pb].iter().copied());
            held.extend(block_axis[pb]);
        }
        if let Some(axis) = block_axis[b] {
            held.remove(&axis);
            needs.entry(axis).or_default().extend(held.iter().copied());
            *left.entry(axis).or_default() += 1;
        }
        after[b] = held;
    }
    // Ready blocks by axis, each in trace order; the current axis's run
    // first (and those of none it reaches), the next the earliest ready of
    // the axes whose own needs have run out, or of no axis.
    let mut ready: BTreeMap<Option<RowAxis>, BTreeSet<usize>> = BTreeMap::new();
    for (b, w) in waits.iter().enumerate() {
        if w.is_empty() {
            ready.entry(block_axis[b]).or_default().insert(b);
        }
    }
    let mut current: Option<RowAxis> = None;
    let mut order: Vec<usize> = Vec::with_capacity(blocks.len());
    while order.len() < blocks.len() {
        let first = |axis: Option<RowAxis>, ready: &BTreeMap<_, BTreeSet<usize>>| {
            ready.get(&axis).and_then(|set| set.first().copied())
        };
        // An op of no axis is laid beside the current axis's run only where
        // it stood ahead of that run's next op: it keeps its place in the
        // trace, never drawn ahead of where it was stated.
        let here = (current.is_some())
            .then(|| first(current, &ready))
            .flatten()
            .map(|at| first(None, &ready).map_or(at, |none| none.min(at)));
        let free = |axis: &Option<RowAxis>| {
            axis.is_none_or(|axis| {
                needs.get(&axis).is_none_or(|need| {
                    need.iter()
                        .all(|n| left.get(n).is_none_or(|&count| count == 0))
                })
            })
        };
        let next = here
            .or_else(|| {
                (ready.iter())
                    .filter(|(axis, _)| free(axis))
                    .filter_map(|(_, set)| set.first().copied())
                    .min()
            })
            .or_else(|| ready.values().filter_map(|set| set.first().copied()).min());
        // A cycle among the blocks: no order but the trace's.
        let b = next?;
        ready.entry(block_axis[b]).or_default().remove(&b);
        if let Some(axis) = block_axis[b] {
            current = Some(axis);
            *left.entry(axis).or_default() -= 1;
        }
        order.push(b);
        for &f in &follows[b] {
            waits[f].remove(&b);
            if waits[f].is_empty() {
                ready.entry(block_axis[f]).or_default().insert(f);
            }
        }
    }
    Some(order)
}

/// `order` with each block that only feeds another axis laid just before
/// its first follower: a block of an axis whose every follower is of
/// another axis, or is itself laid so (the ops that write what the
/// other axis reads, and those that only feed them). What it writes is
/// then live only from where it is first read, not from where its own
/// axis's stretch ran.
///
/// A block the other axis reads (a feed) moves only where it was laid
/// ahead of another feed's reader: what it writes would be live beside that
/// feed's, the two stacked (each block's keys and values all live across
/// the first block). A lone feed, live across none, keeps its stretch: it
/// moving would cut a stretch and spare nothing. And a block moves only
/// where none of what it reads would live longer for it: each is a runtime
/// input, a weight or a cache, is written by blocks that only feed another
/// axis too (every arm of a merge: a product and its adapter's correction
/// of it), or is read again at or past where the block lands.
fn sink(
    trace: &Trace,
    blocks: &[std::ops::Range<u32>],
    block_of: &[usize],
    block_axis: &[Option<RowAxis>],
    follows: &[Vec<usize>],
    mut order: Vec<usize>,
) -> Vec<usize> {
    // The blocks that only feed another axis, by their followers alone:
    // their followers come after them, so one pass from the last settles it.
    let mut feeds = vec![false; blocks.len()];
    for &b in order.iter().rev() {
        feeds[b] = block_axis[b].is_some_and(|axis| {
            !follows[b].is_empty()
                && follows[b]
                    .iter()
                    .all(|&f| feeds[f] || block_axis[f].is_some_and(|other| other != axis))
        });
    }
    if !feeds.iter().any(|&f| f) {
        return order;
    }
    // Each value's reading blocks (a merge's readers read its arms).
    let mut readers: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); trace.values.len()];
    let mut ins = Vec::new();
    for (i, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            readers[v.0 as usize].insert(block_of[i]);
        }
    }
    for v in (0..trace.values.len()).rev() {
        if let Def::Merge(arms) = &trace.values[v].def {
            let read = readers[v].clone();
            for (arm, _) in arms {
                readers[arm.0 as usize].extend(read.iter().copied());
            }
        }
    }
    // The feeds: blocks of an axis another axis's block follows.
    let head: Vec<bool> = (0..blocks.len())
        .map(|b| feeds[b] && follows[b].iter().any(|&f| block_axis[f] != block_axis[b]))
        .collect();
    // The feeds each block of another axis reads.
    let mut reads_feeds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for b in (0..blocks.len()).filter(|&b| head[b]) {
        for &f in &follows[b] {
            if block_axis[f] != block_axis[b] {
                reads_feeds[f].push(b);
            }
        }
    }
    let mut pos = vec![0usize; blocks.len()];
    let mut sunk = vec![false; blocks.len()];
    let mut k = order.len();
    while k > 0 {
        k -= 1;
        let b = order[k];
        if !feeds[b]
            || !follows[b]
                .iter()
                .all(|&f| sunk[f] || block_axis[f] != block_axis[b])
        {
            continue;
        }
        for (at, &held) in order.iter().enumerate() {
            pos[held] = at;
        }
        let Some(target) = follows[b].iter().map(|&f| pos[f]).min() else {
            continue;
        };
        let stacked = order[k + 1..target]
            .iter()
            .any(|&x| reads_feeds[x].iter().any(|&other| other != b));
        if head[b] && !stacked {
            continue;
        }
        let mut read = Vec::new();
        for i in blocks[b].clone() {
            ins.clear();
            trace.nodes[i as usize].op.inputs(&mut ins);
            read.extend(ins.iter().copied());
        }
        // (the arms of a merge, each written where its rows are)
        let mut written = Vec::new();
        let outlives = read.iter().all(|&v| {
            written.clear();
            writers(trace, v, &mut written);
            written.iter().all(|&i| {
                let p = block_of[i as usize];
                p == b || feeds[p]
            }) || readers[v.0 as usize]
                .iter()
                .any(|&r| r != b && pos[r] >= target)
        });
        if !outlives {
            continue;
        }
        sunk[b] = true;
        if target > k + 1 {
            order.remove(k);
            order.insert(target - 1, b);
        }
    }
    order
}

/// The ops that write `v`: its own, or those of each arm it merges; none for
/// what the fire is handed (an input, a weight, a cache).
fn writers(trace: &Trace, v: ValueId, out: &mut Vec<u32>) {
    match &trace.values[v.0 as usize].def {
        Def::Op(i) => out.push(*i),
        Def::Merge(arms) => {
            for (arm, _) in arms {
                writers(trace, *arm, out);
            }
        }
        _ => {}
    }
}

/// `trace` with its ops in `order`, a permutation of their indices that
/// keeps each cover's span contiguous.
fn permute(mut trace: Trace, order: &[u32]) -> Trace {
    let mut landed = vec![0u32; order.len()];
    for (k, &i) in order.iter().enumerate() {
        landed[i as usize] = k as u32;
    }
    let mut old: Vec<Option<crate::Node>> = std::mem::take(&mut trace.nodes)
        .into_iter()
        .map(Some)
        .collect();
    trace.nodes = order
        .iter()
        .map(|&i| {
            old[i as usize]
                .take()
                .expect("a permutation names each op once")
        })
        .collect();
    for decl in &mut trace.values {
        if let Def::Op(i) = &mut decl.def {
            *i = landed[*i as usize];
        }
    }
    let moved = |span: &std::ops::Range<u32>| {
        if span.is_empty() {
            return span.clone();
        }
        let start = landed[span.start as usize];
        start..start + (span.end - span.start)
    };
    for cover in &mut trace.covers {
        cover.span = moved(&cover.span);
    }
    trace
}

#[cfg(test)]
mod tests {
    use super::{interleaved, stretches};
    use crate::RowAxis;

    #[test]
    fn an_axis_resuming_after_another_is_interleaved() {
        let (t, v) = (Some(RowAxis::Tokens), Some(RowAxis::Voxels));
        assert!(!interleaved(&[t, None, t, v, None, v]));
        assert!(interleaved(&[t, v, t]));
        assert_eq!(stretches(&[t, None, t, v, None, v]), 2);
        assert_eq!(stretches(&[v, t, v, t]), 4);
    }
}
