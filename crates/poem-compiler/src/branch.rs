//! Independent branches meeting at one op (a join: a MoE's shared and routed
//! experts, an attention's q, kv and index chains), laid out so the stream
//! pass can run them at once: [`split`] makes each one contiguous run just
//! ahead of its join.
//!
//! Order is kept: data dependencies, per-cache op order, writes into a buffer
//! after its earlier readers, capture-unit (`RowAxis`) boundaries, and nothing
//! crosses a collective.

use std::collections::BTreeSet;

use poem_ir::{Def, Operands, Operation, RowAxis, Trace, ValueId};

/// How far back from a join its branches are looked for, in ops.
const WINDOW: usize = 256;

/// The ops each op must follow (its direct predecessors), over the whole
/// trace: producers of what it reads (through merges), earlier ops touching
/// a cache it touches, earlier readers of a buffer it writes into, and the
/// last collective.
fn predecessors(trace: &Trace) -> Vec<Vec<u32>> {
    let n = trace.nodes.len();
    let mut producer: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    for (v, decl) in trace.values.iter().enumerate() {
        if let Def::Op(i) = decl.def
            && (i as usize) < n
        {
            producer[v].push(i);
        }
    }
    // A merge reads every arm's producer.
    for v in 0..trace.values.len() {
        if let Def::Merge(arms) = &trace.values[v].def {
            let mut all = Vec::new();
            for (arm, _) in arms {
                all.extend(producer[arm.0 as usize].iter().copied());
            }
            producer[v] = all;
        }
    }
    let is_cache = |v: ValueId| matches!(trace.values[v.0 as usize].def, Def::Cache(_));

    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut cache_touch: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    let mut readers: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    let mut last_collective: Option<u32> = None;
    let mut current_axis: Option<RowAxis> = None;
    let mut last_axis_change: Option<u32> = None;
    let (mut ins, mut outs, mut aliases) = (Vec::new(), Vec::new(), Vec::new());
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
            // A collective follows everything before it.
            p.extend(j.saturating_sub(WINDOW as u32)..j);
            last_collective = Some(j);
        }
        if let Some(b) = last_axis_change {
            p.push(b);
        }
        let axis = crate::unit::node_axis(trace, j, node, &mut outs)
            .ok()
            .flatten();
        if let (Some(prev), Some(cur)) = (current_axis, axis)
            && prev != cur
        {
            // A row-axis change opens a new capture unit: nothing from the new
            // unit may move ahead of any op from the previous unit.
            p.extend(j.saturating_sub(WINDOW as u32)..j);
            last_axis_change = Some(j);
        }
        if let Some(a) = axis {
            current_axis = Some(a);
        }
        p.sort_unstable();
        p.dedup();
    }
    // Keep every top-level Cover::span contiguous and indivisible: tie each
    // interior node to its predecessor inside the cover, and make the cover's
    // tail depend on all external predecessors of every node inside the cover.
    for cid in poem_ir::cover::top_level_covers(&trace.covers) {
        let span = &trace.covers[cid.0 as usize].span;
        for j in (span.start + 1)..span.end {
            preds[j as usize].push(j - 1);
            preds[j as usize].sort_unstable();
            preds[j as usize].dedup();
        }
    }
    preds
}

/// Whether a chain is worth a stream of its own: it multiplies.
fn heavy(trace: &Trace, nodes: &[u32]) -> bool {
    nodes.iter().any(|&i| {
        let name = trace.nodes[i as usize].op.name();
        name.contains("matmul")
            || name.starts_with("attn.pool_lse")
            || name.starts_with("linear.moe")
            || name.starts_with("fused.moe")
    })
}

/// Everything `from` follows within `[lo, from]`, itself included.
fn closure(preds: &[Vec<u32>], from: u32, lo: u32) -> BTreeSet<u32> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![from];
    while let Some(i) = stack.pop() {
        if i < lo || !seen.insert(i) {
            continue;
        }
        stack.extend(preds[i as usize].iter().copied().filter(|&p| p >= lo));
    }
    seen
}

/// The branches meeting at `join`, and the ops between them that read none:
/// `(branches, between)`, each sorted; `None` where fewer than two chains of
/// weight meet there or an op between reads one.
fn branches_at(trace: &Trace, preds: &[Vec<u32>], join: u32) -> Option<(Vec<Vec<u32>>, Vec<u32>)> {
    let lo = join.saturating_sub(WINDOW as u32);
    let direct: Vec<u32> = preds[join as usize]
        .iter()
        .copied()
        .filter(|&p| p >= lo)
        .collect();
    if direct.len() < 2 {
        return None;
    }
    let closures: Vec<BTreeSet<u32>> = direct.iter().map(|&p| closure(preds, p, lo)).collect();
    let mut branches: Vec<Vec<u32>> = Vec::new();
    for (k, c) in closures.iter().enumerate() {
        let own: Vec<u32> = c
            .iter()
            .copied()
            .filter(|i| {
                closures
                    .iter()
                    .enumerate()
                    .all(|(q, other)| q == k || !other.contains(i))
            })
            .collect();
        // A chain of one op is left in place: it is one launch either way,
        // and a fork around it costs more than it overlaps.
        if own.len() >= 2 && heavy(trace, &own) {
            branches.push(own);
        }
    }
    // One chain may feed the join twice (two of its ops): keep each once.
    branches.sort();
    branches.dedup();
    if branches.len() < 2 {
        return None;
    }
    let in_branch: BTreeSet<u32> = branches.iter().flatten().copied().collect();
    let start = *in_branch.first()?;
    let mut between = Vec::new();
    for i in start..join {
        if in_branch.contains(&i) {
            continue;
        }
        // An op between that follows a branch op cannot move ahead of it.
        if preds[i as usize].iter().any(|p| in_branch.contains(p))
            || closure(preds, i, start)
                .iter()
                .any(|p| in_branch.contains(p))
        {
            return None;
        }
        if matches!(trace.nodes[i as usize].op, Operation::Collective(_)) {
            return None;
        }
        between.push(i);
    }
    // Branches in the order they start.
    branches.sort_by_key(|b| b[0]);
    Some((branches, between))
}

/// The trace with each join's branches laid contiguous, in the order they
/// started, just ahead of it; the ops between them that read none first.
#[must_use]
pub fn split(mut trace: Trace) -> Trace {
    let mut at = 0usize;
    // Each pass lays out the first join from `at` that needs it; the ops from
    // that join on keep their places, so the next pass starts past it.
    while let Some((join, order)) = next_layout(&trace, at) {
        trace = permute(trace, &order);
        at = join + 1;
    }
    trace
}

/// The first join at or after `at` whose branches are not yet laid out, and
/// the order that lays them.
fn next_layout(trace: &Trace, at: usize) -> Option<(usize, Vec<u32>)> {
    let preds = predecessors(trace);
    (at..trace.nodes.len()).find_map(|join| {
        let (branches, between) = branches_at(trace, &preds, join as u32)?;
        let start = branches.iter().map(|b| b[0]).min().unwrap_or(join as u32);
        let mut order: Vec<u32> = (0..start).collect();
        order.extend(between.iter().copied());
        for b in &branches {
            order.extend(b.iter().copied());
        }
        order.extend(join as u32..trace.nodes.len() as u32);
        // Never break a Cover's contiguous span during branch reordering.
        if !trace.covers.is_empty() {
            let mut landed = vec![0u32; order.len()];
            for (k, &i) in order.iter().enumerate() {
                landed[i as usize] = k as u32;
            }
            let keeps_covers = trace.covers.iter().all(|c| {
                let first = landed[c.span.start as usize];
                (c.span.start..c.span.end)
                    .enumerate()
                    .all(|(off, old)| landed[old as usize] == first + off as u32)
            });
            if !keeps_covers {
                return None;
            }
        }
        order
            .iter()
            .enumerate()
            .any(|(k, &i)| k as u32 != i)
            .then_some((join, order))
    })
}

/// `trace` with its ops in `order` (a permutation of their indices).
fn permute(mut trace: Trace, order: &[u32]) -> Trace {
    let mut landed = vec![0u32; order.len()];
    for (k, &i) in order.iter().enumerate() {
        landed[i as usize] = k as u32;
    }
    let mut old: Vec<Option<poem_ir::Node>> = std::mem::take(&mut trace.nodes)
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
        if let Def::Op(i) = &mut decl.def
            && let Some(&to) = landed.get(*i as usize)
        {
            *i = to;
        }
    }
    for cover in &mut trace.covers {
        let start = landed[cover.span.start as usize];
        let len = cover.span.end - cover.span.start;
        cover.span = start..(start + len);
    }
    trace
}

#[cfg(test)]
mod tests {
    use super::split;
    use crate::budget::{Budget, Budgets, DeviceProfile, PatchLadder};
    use crate::compile_axes;
    use crate::fixture::{Build, act, patch};
    use poem_ir::{BinaryOp, Def, Dim, Dtype, Elemwise, Guard, Linear, Operation, Ty, UnaryOp};

    #[test]
    fn split_never_interleaves_capture_units_across_row_axes() {
        // Vision tower (Patches) followed by token embed (Tokens) meeting at a
        // downstream Tokens join: branch::split must keep every Patches node
        // ahead of every Tokens node so compile_axes never sees UnitsInterleave.
        let mut b = Build::new();
        let pix = b.value(Def::Input(poem_ir::RuntimeInput::Patches), patch(8));
        let w = b.value(
            Def::Weight(0),
            Ty::Tensor {
                shape: vec![Dim::Const(8), Dim::Const(8)],
                dtype: Dtype::Bf16,
            },
        );
        let p0_n = b.trace.nodes.len() as u32;
        let p0 = b.value(Def::Op(p0_n), patch(8));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Linear(Linear::Matmul {
                act: pix,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y: p0,
            }),
            guard: Guard::Always,
        });
        let p1_n = b.trace.nodes.len() as u32;
        let p1 = b.value(Def::Op(p1_n), patch(8));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Unary {
                x: p0,
                op: UnaryOp::Silu,
                y: p1,
            }),
            guard: Guard::Always,
        });

        let tok = b.input(8);
        let t0_n = b.trace.nodes.len() as u32;
        let t0 = b.value(Def::Op(t0_n), act(8));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Linear(Linear::Matmul {
                act: tok,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y: t0,
            }),
            guard: Guard::Always,
        });
        let t1_n = b.trace.nodes.len() as u32;
        let t1 = b.value(Def::Op(t1_n), act(8));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Unary {
                x: t0,
                op: UnaryOp::Silu,
                y: t1,
            }),
            guard: Guard::Always,
        });

        // Join reading both the Patches tail and the Tokens branch.
        let j_n = b.trace.nodes.len() as u32;
        let joined = b.value(Def::Op(j_n), act(8));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Binary {
                x: t1,
                y: p1,
                op: BinaryOp::Add,
                z: joined,
            }),
            guard: Guard::Always,
        });
        b.out(joined);

        let after = split(b.trace);
        let budgets = Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
            max_patches: 32,
            buckets: vec![8, 16, 32],
            max_images: 4,
        });
        compile_axes(&after, &budgets, &DeviceProfile::default())
            .expect("branch::split must not interleave Patches and Tokens capture units");
    }
}
