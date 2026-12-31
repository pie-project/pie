//! The states a program's convolutions keep of a clip: its last frames, that
//! the next of it are read behind. A clip is read from its first frame to its
//! last by one lane, on a set of its own, and by one reading: a decoder's
//! frames and an encoder's are never held together, so they take one place in
//! a record.

use poem_ir::{CacheRow, Conv, Def, Fact, Operands, Operation, Trace};

/// The group of each cache row of `trace` that shares its place in a record
/// with other groups' rows, `None` for a row that keeps its own. The rows a
/// reading touches (the classes a lane of its switches lands in) are one
/// group, as are those of two readings that touch one row; only rows that
/// convolutions alone read are of any, and one group shares with none.
#[must_use]
pub fn groups(trace: &Trace) -> Vec<Option<u32>> {
    let mut group: Vec<Option<u32>> = vec![None; trace.caches.len()];
    let kept = kept(trace);
    if kept.iter().filter(|kept| **kept).count() < 2 {
        return group;
    }
    let Ok(classes) = poem_ir::resolve_classes(trace) else {
        return group;
    };
    let switches = (trace.facts.table.iter().enumerate())
        .filter(|(_, fact)| matches!(fact, Fact::Switch { .. }))
        .fold(0u64, |mask, (bit, _)| mask | 1 << bit);
    // Each class's settings of them: a class is many words.
    let settings: Vec<std::collections::BTreeSet<u64>> = (classes.classes.iter())
        .map(|class| class.words.iter().map(|word| word & switches).collect())
        .collect();
    // The rows each setting touches.
    let mut touched = std::collections::BTreeMap::<u64, std::collections::BTreeSet<usize>>::new();
    let mut reads = Vec::new();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        reads.clear();
        node.op.inputs(&mut reads);
        for row in reads.iter().filter_map(|id| row_of(trace, id.0)) {
            if !kept[row] {
                continue;
            }
            for &setting in mask.iter().flat_map(|class| &settings[class]) {
                touched.entry(setting).or_default().insert(row);
            }
        }
    }
    // Each row its own at first, then the least of those it is touched with.
    let mut least: Vec<usize> = (0..group.len()).collect();
    loop {
        let mut moved = false;
        for rows in touched.values() {
            let to = rows.iter().map(|&row| least[row]).min();
            for &row in rows {
                if let Some(to) = to.filter(|&to| to < least[row]) {
                    least[row] = to;
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
    let mut firsts: Vec<usize> = touched.values().flatten().map(|&row| least[row]).collect();
    firsts.sort_unstable();
    firsts.dedup();
    if firsts.len() < 2 {
        return group;
    }
    for &row in touched.values().flatten() {
        group[row] = (firsts.binary_search(&least[row]).ok()).and_then(|at| u32::try_from(at).ok());
    }
    group
}

/// The bytes a record of `trace` holds, each state row taking `bytes` (by its
/// place among the cache rows): the rows of no group, and the widest group.
#[must_use]
pub fn record_bytes(trace: &Trace, bytes: impl Fn(usize) -> u64) -> u64 {
    let mut own = 0u64;
    let mut shared = std::collections::BTreeMap::<u32, u64>::new();
    for (at, group) in groups(trace).into_iter().enumerate() {
        if matches!(trace.caches[at], CacheRow::State { .. }) {
            let sum = match group {
                Some(group) => shared.entry(group).or_default(),
                None => &mut own,
            };
            *sum = sum.saturating_add(bytes(at));
        }
    }
    own.saturating_add(shared.into_values().max().unwrap_or(0))
}

/// Whether all a record of `trace` holds is a clip's frames, no recurrent
/// state and no window's ring: its lane alone holds them and writes them in
/// place, so a sequence takes one record.
#[must_use]
pub fn alone(trace: &Trace) -> bool {
    let kept = kept(trace);
    kept.contains(&true)
        && (trace.caches.iter().zip(kept)).all(|(row, kept)| match row {
            CacheRow::State { .. } => kept,
            CacheRow::Kv { window, .. } => window.is_none(),
        })
}

/// The state rows convolutions over clips read, and nothing else does.
fn kept(trace: &Trace) -> Vec<bool> {
    let mut by = vec![[false; 2]; trace.caches.len()];
    let mut reads = Vec::new();
    for node in &trace.nodes {
        reads.clear();
        node.op.inputs(&mut reads);
        let conv = matches!(
            node.op,
            Operation::Conv(Conv::Conv3d { .. } | Conv::CacheStore { .. })
        );
        for row in reads.iter().filter_map(|id| row_of(trace, id.0)) {
            by[row][usize::from(!conv)] = true;
        }
    }
    (by.iter().zip(&trace.caches))
        .map(|(&[conv, other], row)| conv && !other && matches!(row, CacheRow::State { .. }))
        .collect()
}

fn row_of(trace: &Trace, value: u32) -> Option<usize> {
    match trace.values.get(value as usize)?.def {
        Def::Cache(row) => usize::try_from(row)
            .ok()
            .filter(|&at| at < trace.caches.len()),
        _ => None,
    }
}
