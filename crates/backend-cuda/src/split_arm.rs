//! A gated-delta mixer cuts its packed projection (`gather.split_cols`)
//! before the switch between its one-token step and its chunked walk, so
//! the split runs under no guard while the step's ops run under the arm's,
//! and `attention.ssm_gdn_step` (whose ops share one guard) never forms.
//! This rewrite gives the step's arm a split of its own under the arm's
//! guard and leaves the first one the other arm's guard, so a decode fire
//! runs the fused step and no split.

use poem_ir::{
    Def, Elemwise, Gather, Guard, Node, Operands, Operation, Ssm, Trace, ValueDecl, ValueId,
};

/// The rewrite over every such split.
#[must_use]
pub fn split_into_arms(mut trace: Trace) -> Trace {
    let mut at = 0;
    while at < trace.nodes.len() {
        if let Some(next) = split_one(&mut trace, at) {
            at = next;
        } else {
            at += 1;
        }
    }
    trace
}

/// Where `op` reads `from`, `to` instead; false for an op it does not know.
fn redirect(op: &mut Operation, from: ValueId, to: ValueId) -> bool {
    let swap = |v: &mut ValueId| {
        if *v == from {
            *v = to;
        }
    };
    match op {
        Operation::Ssm(Ssm::CausalConv1d { x, .. }) => swap(x),
        Operation::Ssm(Ssm::GatedDelta { qkv, z, .. }) => {
            swap(qkv);
            swap(z);
        }
        Operation::Elemwise(Elemwise::Cast { x, .. }) => swap(x),
        _ => return false,
    }
    true
}

/// Splits node `at` into its arms when it is an unguarded split whose rows
/// a guarded one-token conv reads; the index to resume from.
fn split_one(trace: &mut Trace, at: usize) -> Option<usize> {
    let (x, widths, left, right) = match &trace.nodes[at].op {
        Operation::Gather(Gather::SplitCols { x, widths, outs })
            if outs.len() == 2 && widths.len() == 2 =>
        {
            (*x, widths.clone(), outs[0], outs[1])
        }
        _ => return None,
    };
    if trace.nodes[at].guard != Guard::Always {
        return None;
    }
    let mut ins = Vec::new();
    let readers: Vec<usize> = (at + 1..trace.nodes.len())
        .filter(|&i| {
            ins.clear();
            trace.nodes[i].op.inputs(&mut ins);
            ins.contains(&left) || ins.contains(&right)
        })
        .collect();
    let arm = readers.iter().find_map(|&i| match &trace.nodes[i] {
        Node {
            op: Operation::Ssm(Ssm::CausalConv1d { x, .. }),
            guard,
            ..
        } if *x == left && *guard != Guard::Always => Some(guard.clone()),
        _ => None,
    })?;
    let (mine, rest): (Vec<usize>, Vec<usize>) =
        readers.iter().partition(|&&i| trace.nodes[i].guard == arm);
    let other = rest.first().map(|&i| trace.nodes[i].guard.clone());
    // The values a merge or an output reads stay the first split's.
    let merged = trace.values.iter().any(|decl| {
        matches!(&decl.def, Def::Merge(arms) if arms.iter().any(|(v, _)| *v == left || *v == right))
    }) || trace
        .outputs
        .iter()
        .any(|output| output.values().any(|v| v == left || v == right));
    if merged
        || rest
            .iter()
            .any(|&i| Some(&trace.nodes[i].guard) != other.as_ref())
    {
        return None;
    }
    let mut ops: Vec<Operation> = mine.iter().map(|&i| trace.nodes[i].op.clone()).collect();
    let (l2, r2) = (
        ValueId(trace.values.len() as u32),
        ValueId(trace.values.len() as u32 + 1),
    );
    for op in &mut ops {
        if !(redirect(op, left, l2) && redirect(op, right, r2)) {
            return None;
        }
    }
    for (&i, op) in mine.iter().zip(ops) {
        trace.nodes[i].op = op;
    }
    let born = at + 1;
    for decl in &mut trace.values {
        if let Def::Op(i) = &mut decl.def
            && *i as usize >= born
        {
            *i += 1;
        }
    }
    for v in [left, right] {
        let ty = trace.values[v.0 as usize].ty.clone();
        trace.values.push(ValueDecl {
            def: Def::Op(born as u32),
            ty,
        });
    }
    trace.nodes.insert(
        born,
        Node {
            op: Operation::Gather(Gather::SplitCols {
                x,
                widths,
                outs: vec![l2, r2],
            }),
            guard: arm,
        },
    );
    if let Some(other) = other {
        trace.nodes[at].guard = other;
    }
    Some(born + 1)
}
/// Whether the load gives a guarded arm its own copy of the unguarded
/// chain it shares with its twin (`clone_shared_into_arms`): on ROCm, whose
/// gated-delta step (`fused.gdn_step`) forms only over one guard. CUDA keeps
/// its traces and bodies until it serves the step too.
pub const ARM_CLONES: bool = cfg!(feature = "rocm");

/// Desugared regime splits leave a block's arm-guarded nodes (`G` and its
/// twin `Not(G)`) reading a chain of unguarded nodes they share: the
/// gated-delta mixer's packed split and its gates feed both the one-token
/// step's conv and recurrence and the chunked walk's. A pattern over the
/// step's ops then joins nodes of two guards and never forms (and
/// 7163c2eef's mixed-guard rule cannot take it either: the chain's outputs
/// escape to the twin). For each arm node `X` under `G`, every unguarded
/// node on a path from the split point (the first node whose value both
/// arms read) to `X`, all of whose readers are the arms' nodes or each
/// other, gets a copy under `G`; `G`'s readers read the copies, and the
/// originals take `Not(G)`. The copies and `G`'s nodes from the split point
/// on are laid contiguously ahead of `X`. A fire holds exactly one of `G`
/// and `Not(G)`, so it runs each cloned node exactly once.
#[must_use]
pub fn clone_shared_into_arms(mut trace: Trace) -> Trace {
    // From the last node back, so a block's latest arm node (its
    // recurrence, which reads the conv) takes the whole shared chain in one
    // rewrite. The originals a rewrite sends to the twin are not forks of
    // their own: their readers' copies would climb the chain past the split
    // (a block's input projections, whose norm fold they would undo).
    let mut demoted = std::collections::HashSet::new();
    let mut at = trace.nodes.len();
    while at > 0 {
        at -= 1;
        if let Some(split) = clone_one(&mut trace, at, &mut demoted) {
            at = split;
        }
    }
    trace
}

fn readers_of(trace: &Trace) -> Vec<Vec<usize>> {
    let mut readers = vec![Vec::new(); trace.values.len()];
    let mut ins = Vec::new();
    for (i, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            if let Some(r) = readers.get_mut(v.0 as usize)
                && !r.contains(&i)
            {
                r.push(i);
            }
        }
    }
    readers
}

fn outputs_of(op: &Operation) -> Vec<ValueId> {
    let mut outs = Vec::new();
    op.outputs(&mut outs);
    outs
}

/// A split point that is a rotation (Gemma 4's query on a layer that reads
/// another's KV: norm, rope, then the arms' attention) moves back to the
/// head of the elementwise chain only it reads, so each arm takes the norm
/// with its own rope and `fused.norm_rope` forms over the pair. The walk
/// takes the contiguous run just ahead of the rope and stops at any op that
/// is not elementwise (the query's projection stays shared) and at any value
/// a node past the rope or ahead of the run reads.
fn rope_norm_head(trace: &Trace, split: usize, readers: &[Vec<usize>]) -> usize {
    if !matches!(
        trace.nodes[split].op,
        Operation::Elemwise(Elemwise::Rope { .. })
    ) {
        return split;
    }
    let mut head = split;
    while head > 0 {
        let p = head - 1;
        let node = &trace.nodes[p];
        let private = node.guard == Guard::Always
            && matches!(node.op, Operation::Elemwise(_))
            && outputs_of(&node.op).iter().all(|o| {
                readers[o.0 as usize]
                    .iter()
                    .all(|&r| r >= head && r <= split)
            });
        if !private {
            break;
        }
        head = p;
    }
    head
}

/// The rewrite for arm node `x`, when it has one to make.
fn clone_one(
    trace: &mut Trace,
    x: usize,
    demoted: &mut std::collections::HashSet<ValueId>,
) -> Option<usize> {
    let arm = trace.nodes[x].guard.clone();
    if arm == Guard::Always {
        return None;
    }
    let twin = !arm.clone();
    if !trace.nodes.iter().any(|n| n.guard == twin) {
        return None;
    }
    let readers = readers_of(trace);
    // Values a merge or an output reads stay where they are.
    let mut held = vec![false; trace.values.len()];
    for decl in &trace.values {
        if let Def::Merge(arms) = &decl.def {
            for (v, _) in arms {
                held[v.0 as usize] = true;
            }
        }
    }
    for output in &trace.outputs {
        for v in output.values() {
            held[v.0 as usize] = true;
        }
    }
    let guard = |i: usize| &trace.nodes[i].guard;
    let in_arms = |i: usize| *guard(i) == arm || *guard(i) == twin;
    // `x`'s own arm: `x` and the arm nodes it reads through values arm
    // nodes make (a merge ends it, so another block's arm is not this one).
    let mut own = vec![false; trace.nodes.len()];
    own[x] = true;
    let mut stack = vec![x];
    let mut ins = Vec::new();
    while let Some(n) = stack.pop() {
        ins.clear();
        trace.nodes[n].op.inputs(&mut ins);
        for v in &ins {
            if let Def::Op(p) = trace.values[v.0 as usize].def {
                let p = p as usize;
                if p < x && !own[p] && *guard(p) == arm {
                    own[p] = true;
                    stack.push(p);
                }
            }
        }
    }
    // The split point: the first unguarded node a value of which a node of
    // `x`'s own arm and a twin node both read.
    let split = (0..x).find(|&n| {
        *guard(n) == Guard::Always
            && outputs_of(&trace.nodes[n].op).iter().any(|v| {
                let r = &readers[v.0 as usize];
                r.iter().any(|&i| own[i])
                    && r.iter().any(|&i| {
                        *guard(i) == twin
                            && !outputs_of(&trace.nodes[i].op)
                                .iter()
                                .any(|o| demoted.contains(o))
                    })
            })
    })?;
    let split = rope_norm_head(trace, split, &readers);
    // `x`'s unguarded ancestors from the split point on.
    let mut ancestors = vec![false; trace.nodes.len()];
    let mut stack = vec![x];
    let mut ins = Vec::new();
    while let Some(n) = stack.pop() {
        ins.clear();
        trace.nodes[n].op.inputs(&mut ins);
        for v in &ins {
            if let Def::Op(p) = trace.values[v.0 as usize].def {
                let p = p as usize;
                if p >= split && p < x && !ancestors[p] && *guard(p) == Guard::Always {
                    ancestors[p] = true;
                    stack.push(p);
                }
            }
        }
    }
    // Of those, the ones all of whose readers are arm nodes or each other
    // (a fixpoint from the latest back).
    let mut clone = vec![false; trace.nodes.len()];
    loop {
        let mut grew = false;
        for n in (split..x).rev() {
            if clone[n] || !ancestors[n] {
                continue;
            }
            let outs = outputs_of(&trace.nodes[n].op);
            // A reader past `x` outside the arms reads a merge of the copy
            // and the original (`apply`).
            let only_arms = !outs.is_empty()
                && outs.iter().all(|v| {
                    !held[v.0 as usize]
                        && readers[v.0 as usize]
                            .iter()
                            .all(|&i| in_arms(i) || clone[i] || i > x)
                });
            if only_arms {
                clone[n] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    // Only a chain the twin reads too is shared.
    let feeds_twin = (split..x).filter(|&n| clone[n]).any(|n| {
        outputs_of(&trace.nodes[n].op)
            .iter()
            .any(|v| readers[v.0 as usize].iter().any(|&i| *guard(i) == twin))
    });
    if !feeds_twin {
        return None;
    }
    // `G`'s nodes from the split point that move down to `x`: none may be
    // read before `x` but by another of them.
    // A merge of a moved value is read where its readers stand, so they
    // too must come after `x`; an output keeps its node where it is.
    let moved: Vec<usize> = (split..x).filter(|&n| *guard(n) == arm).collect();
    let merged_into = |v: ValueId| {
        trace
            .values
            .iter()
            .enumerate()
            .filter(move |(_, decl)| {
                matches!(&decl.def, Def::Merge(arms) if arms.iter().any(|(a, _)| *a == v))
            })
            .map(|(m, _)| m)
    };
    for &m in &moved {
        for v in outputs_of(&trace.nodes[m].op) {
            let early = |i: &usize| *i < x && *guard(*i) != arm;
            if trace.outputs.iter().any(|o| o.values().any(|w| w == v))
                || readers[v.0 as usize].iter().any(early)
                || merged_into(v).any(|mv| readers[mv].iter().any(|i| *i < x))
            {
                return None;
            }
        }
    }
    let cloned: Vec<usize> = (split..x).filter(|&n| clone[n]).collect();
    for &n in &cloned {
        demoted.extend(outputs_of(&trace.nodes[n].op));
    }
    apply(trace, x, &arm, &twin, &cloned, &moved);
    Some(split)
}

/// Lays the copies of `cloned` under `arm` and `moved` (and `x`) as one
/// block where `x` stood, `arm`'s readers reading the copies, the
/// originals under `twin`.
fn apply(
    trace: &mut Trace,
    x: usize,
    arm: &Guard,
    twin: &Guard,
    cloned: &[usize],
    moved: &[usize],
) {
    // A fresh value for each output of each cloned node.
    let mut fresh: std::collections::HashMap<ValueId, ValueId> = std::collections::HashMap::new();
    for &n in cloned {
        for v in outputs_of(&trace.nodes[n].op) {
            let id = ValueId(trace.values.len() as u32);
            let ty = trace.values[v.0 as usize].ty.clone();
            trace.values.push(ValueDecl {
                def: Def::Op(0),
                ty,
            });
            fresh.insert(v, id);
        }
    }
    // A reader past `x` under neither arm reads the merge of the copy (under
    // `arm`) and the original (under `twin`).
    let mut merged: std::collections::HashMap<ValueId, ValueId> = std::collections::HashMap::new();
    let mut ins = Vec::new();
    for i in x + 1..trace.nodes.len() {
        let g = &trace.nodes[i].guard;
        if g == arm || g == twin {
            continue;
        }
        ins.clear();
        trace.nodes[i].op.inputs(&mut ins);
        for v in &ins {
            if let Some(&copy) = fresh.get(v)
                && !merged.contains_key(v)
            {
                let id = ValueId(trace.values.len() as u32);
                let ty = trace.values[v.0 as usize].ty.clone();
                trace.values.push(ValueDecl {
                    def: Def::Merge(vec![(copy, arm.clone()), (*v, twin.clone())]),
                    ty,
                });
                merged.insert(*v, id);
            }
        }
    }
    for i in x + 1..trace.nodes.len() {
        let g = &trace.nodes[i].guard;
        if g == arm || g == twin {
            continue;
        }
        trace.nodes[i].op = poem_compiler::remap_op(&trace.nodes[i].op, &|v| {
            merged.get(&v).copied().unwrap_or(v)
        });
    }
    // Every other cloned value lands in a merge of its copy and its original
    // too, read or not, as a desugared twin's output does: the arena gives a
    // merge's arms one slot, live wherever either arm is made, so the
    // original keeps its slot in a carve over the arm's classes alone (the
    // one-token rung's), which a fire of the twin's classes may still take.
    // A merge nothing reads holds no matched value (`fuse::search::Uses`).
    let mut unmerged: Vec<(ValueId, ValueId)> = fresh
        .iter()
        .filter(|(orig, _)| !merged.contains_key(orig))
        .map(|(orig, copy)| (*orig, *copy))
        .collect();
    unmerged.sort_by_key(|(orig, _)| orig.0);
    for (orig, copy) in unmerged {
        let ty = trace.values[orig.0 as usize].ty.clone();
        trace.values.push(ValueDecl {
            def: Def::Merge(vec![(copy, arm.clone()), (orig, twin.clone())]),
            ty,
        });
    }
    let to_copy = |v: ValueId| fresh.get(&v).copied().unwrap_or(v);
    let copies: Vec<(usize, Node)> = cloned
        .iter()
        .map(|&n| {
            (
                n,
                Node {
                    op: poem_compiler::remap_op(&trace.nodes[n].op, &to_copy),
                    guard: arm.clone(),
                },
            )
        })
        .collect();
    // `arm`'s readers (its nodes from the split point on, `x` among them)
    // read the copies; the originals go to the twin.
    let first = cloned
        .first()
        .copied()
        .unwrap_or(x)
        .min(moved.first().copied().unwrap_or(x));
    for i in first..trace.nodes.len() {
        if trace.nodes[i].guard == *arm {
            trace.nodes[i].op = poem_compiler::remap_op(&trace.nodes[i].op, &to_copy);
        }
    }
    for &n in cloned {
        trace.nodes[n].guard = twin.clone();
    }
    // The new order: every node but `moved` where it stood; at `x`, the
    // copies and `moved` in their original order, then `x`.
    let old = core::mem::take(&mut trace.nodes);
    let mut block: Vec<(usize, Node)> = copies;
    for &m in moved {
        block.push((m, old[m].clone()));
    }
    block.sort_by_key(|(i, _)| *i);
    let mut place = vec![0u32; old.len()];
    let mut copy_place: Vec<(usize, u32)> = Vec::new();
    let mut nodes = Vec::with_capacity(old.len() + cloned.len());
    for (i, node) in old.into_iter().enumerate() {
        if moved.contains(&i) {
            continue;
        }
        if i == x {
            let mut originals_seen = std::collections::HashSet::new();
            for (from, n) in core::mem::take(&mut block) {
                let at = nodes.len() as u32;
                if moved.contains(&from) && originals_seen.insert(from) {
                    place[from] = at;
                } else {
                    copy_place.push((from, at));
                }
                nodes.push(n);
            }
        }
        place[i] = nodes.len() as u32;
        nodes.push(node);
    }
    trace.nodes = nodes;
    // Each value's defining node where it now stands; a copy's where its
    // copy does.
    let copy_at: std::collections::HashMap<usize, u32> = copy_place.into_iter().collect();
    let fresh_of: std::collections::HashMap<ValueId, usize> = cloned
        .iter()
        .flat_map(|&n| {
            outputs_of(&trace.nodes[place[n] as usize].op)
                .into_iter()
                .map(move |v| (v, n))
        })
        .collect();
    for (id, decl) in trace.values.iter_mut().enumerate() {
        if let Def::Op(i) = &mut decl.def {
            *i = place[*i as usize];
        }
        let _ = id;
    }
    for (orig, copy) in &fresh {
        if let Some(&n) = fresh_of.get(orig)
            && let Some(&at) = copy_at.get(&n)
        {
            trace.values[copy.0 as usize].def = Def::Op(at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN35: &str = "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16";

    /// Qwen3.5's trace as the load hands it to the cover annotation:
    /// regime splits desugared into guarded twins.
    fn desugared() -> Trace {
        let mut trace = poem_compiler::catalog::deployment(QWEN35)
            .expect("Qwen3.5-0.8B is a catalog deployment")
            .try_trace(poem_ir::Platform::Cuda)
            .expect("Qwen3.5-0.8B traces");
        poem_compiler::regime::desugar_with_defaults(&mut trace, &[]).expect("desugars");
        trace
    }

    /// The nodes each class runs.
    fn runs_per_class(trace: &Trace) -> Vec<usize> {
        let classes = poem_ir::check::classes::resolve_classes(trace).expect("classes resolve");
        (0..classes.classes.len())
            .map(|c| {
                classes
                    .node_mask
                    .iter()
                    .filter(|mask| mask.contains(c))
                    .count()
            })
            .collect()
    }

    #[test]
    fn an_arm_takes_its_own_copy_of_the_chain_and_a_fire_runs_one() {
        let before = desugared();
        let after = clone_shared_into_arms(before.clone());
        assert!(
            poem_ir::check::check(&after).is_ok(),
            "the rewritten trace checks"
        );
        // Each class runs as many nodes as before: a fire holds one of the
        // arm and its twin, so it runs each cloned node exactly once.
        assert_eq!(
            runs_per_class(&before),
            runs_per_class(&after),
            "no class runs a node more or less than it did"
        );
        // Every gated-delta block's step arm got its copy: the step's conv
        // and recurrence (under the one-token fact) read no unguarded value
        // that the twin reads too.
        let step = after
            .facts
            .table
            .iter()
            .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken))
            .map(|bit| Guard::Fact(bit as u8))
            .expect("Qwen3.5 states the one-token fact");
        let twin = !step.clone();
        let readers = readers_of(&after);
        let mut steps = 0;
        let mut ins = Vec::new();
        for node in after.nodes.iter().filter(|n| n.guard == step) {
            if !matches!(node.op, Operation::Ssm(Ssm::GatedDelta { .. })) {
                continue;
            }
            steps += 1;
            ins.clear();
            node.op.inputs(&mut ins);
            for v in &ins {
                if let Def::Op(p) = after.values[v.0 as usize].def
                    && after.nodes[p as usize].guard == Guard::Always
                {
                    assert!(
                        !readers[v.0 as usize]
                            .iter()
                            .any(|&r| after.nodes[r].guard == twin),
                        "the step reads value {} that its twin reads too",
                        v.0
                    );
                }
            }
        }
        assert_eq!(
            steps, 18,
            "Qwen3.5-0.8B's 18 gated-delta blocks each keep a step"
        );
    }

    /// The rewrite lets ROCm's fused gated-delta step form over each block's
    /// one-token arm, and leaves the folds the chain had (the input norm in
    /// the packed projection) as they were.
    #[cfg(feature = "rocm")]
    #[test]
    fn qwen35_decode_arm_forms_the_fused_gated_delta_step() {
        let catalog = poem_compiler::kernels::builtin_catalog("rocm");
        let locked = std::collections::BTreeMap::new();
        let count = |trace: Trace, symbol: &str| {
            let covered = poem_compiler::fuse::select::annotate_specs_where(
                trace,
                &catalog,
                |spec| spec.stage == poem_ir::KernelStage::Pre,
                &locked,
            );
            assert!(
                poem_ir::cover::verify_laminar(&covered.covers, covered.nodes.len()).is_ok(),
                "the covers stay laminar"
            );
            covered
                .covers
                .iter()
                .filter(|c| {
                    c.candidates
                        .iter()
                        .any(|cand| cand.call.as_ref().is_some_and(|call| call.symbol == symbol))
                })
                .count()
        };
        let before = desugared();
        let after = clone_shared_into_arms(before.clone());
        assert_eq!(
            count(before.clone(), "fused.gdn_step"),
            0,
            "no step forms over shared guards"
        );
        assert_eq!(
            count(after.clone(), "fused.gdn_step"),
            18,
            "each block's step forms"
        );
        assert_eq!(
            count(before, "fused.residual_add_rmsnorm_matmul"),
            count(after, "fused.residual_add_rmsnorm_matmul"),
            "the norm folds into the projections as before"
        );
    }

    /// Qwen3.5's gated attention prologue turns by interleaved multimodal
    /// rope: the q_gate cover forms over each attention layer through the
    /// patterns' mrope alt, binding its sections.
    #[cfg(feature = "rocm")]
    #[test]
    fn qwen35_attention_forms_the_q_gate_cover_by_its_mrope_alt() {
        let catalog = poem_compiler::kernels::builtin_catalog("rocm");
        let locked = std::collections::BTreeMap::new();
        let covered = poem_compiler::fuse::select::annotate_specs_where(
            clone_shared_into_arms(desugared()),
            &catalog,
            |spec| spec.stage == poem_ir::KernelStage::Pre,
            &locked,
        );
        let calls: Vec<&poem_ir::BoundCall> = covered
            .covers
            .iter()
            .flat_map(|c| c.candidates.iter())
            .filter_map(|cand| cand.call.as_ref())
            .filter(|call| call.symbol == "fused.q_gate_norm_rope_append")
            .collect();
        let mrope: Vec<_> = calls.iter().filter(|call| call.alt == 1).collect();
        eprintln!("q_gate covers {} (mrope {})", calls.len(), mrope.len());
        assert!(
            mrope.len() >= 6,
            "Qwen3.5-0.8B's 6 attention layers each form it"
        );
        for call in mrope {
            let attrs = &call.attrs;
            assert_eq!(attrs[7], poem_ir::BoundAttr::Bool(true), "the mrope flag");
            assert_eq!(attrs[8], poem_ir::BoundAttr::U32(11), "section 1");
            assert_eq!(attrs[9], poem_ir::BoundAttr::U32(10), "section 2");
        }
    }

    #[test]
    fn rs_write_takes_only_a_plain_step() {
        assert!(crate::plugins::rs_takes_for_test(true, false, false));
        assert!(
            !crate::plugins::rs_takes_for_test(false, false, false),
            "not a step window"
        );
        assert!(
            !crate::plugins::rs_takes_for_test(true, true, false),
            "extended rows"
        );
        assert!(
            !crate::plugins::rs_takes_for_test(true, false, true),
            "buffered rows"
        );
    }
}
