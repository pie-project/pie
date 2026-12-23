//! Finding a rule's pattern in a trace over use-def edges, and replacing each
//! match with the fused op.

use std::collections::BTreeSet;

use poem::pattern::{Attr, Template};
use poem_ir::{Def, Dtype, Guard, Operands, Operation, Trace, ValueId};

use super::Match;
use crate::tree::{self, Tree};

const UNCLAIMED: u32 = u32::MAX;

/// A template compiled for search: each pattern op as a tree, what each
/// pattern value may bind, and the order the ops are matched in.
pub(super) struct Shape {
    pub(super) template: Template,
    trees: Vec<Tree>,
    kinds: Vec<Kind>,
    tags: Vec<OpTag>,
    pub(super) anchor_op: &'static str,
    pub(super) anchor_tag: OpTag,
    steps: Vec<Step>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum OpTag {
    None,
    Binary(poem_ir::BinaryOp),
    Unary(std::mem::Discriminant<poem_ir::UnaryOp>),
    Reduce(poem_ir::ReduceOp),
}

pub(super) fn op_tag(op: &Operation) -> OpTag {
    match op {
        Operation::Elemwise(poem_ir::Elemwise::Binary { op, .. }) => OpTag::Binary(*op),
        Operation::Elemwise(poem_ir::Elemwise::Unary { op, .. }) => {
            OpTag::Unary(std::mem::discriminant(op))
        }
        Operation::Elemwise(poem_ir::Elemwise::Reduce { op, .. }) => OpTag::Reduce(*op),
        _ => OpTag::None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Any,
    Weight,
    Cache,
    Computed,
}

/// How a pattern op finds its candidates once the ones before it are bound:
/// the op that defines a bound value is the one the trace says defines it,
/// and an op that reads a bound value is one of that value's readers.
#[derive(Clone, Copy)]
enum Step {
    Anchor(usize),
    Defines(usize, ValueId),
    Reads(usize, ValueId),
}

fn anchor_rank(op: &Operation) -> u8 {
    match op {
        Operation::Elemwise(poem_ir::Elemwise::Fill { .. }) => 6,
        Operation::Elemwise(poem_ir::Elemwise::Cast { .. }) => 5,
        Operation::Elemwise(poem_ir::Elemwise::Binary { .. }) => 4,
        Operation::Elemwise(poem_ir::Elemwise::Unary { .. }) => 2,
        Operation::Elemwise(poem_ir::Elemwise::Reduce { .. }) => 1,
        _ => 0,
    }
}

fn build_plan(
    trace: &Trace,
    kinds: &[Kind],
    fanout: &[usize],
    anchor: usize,
) -> (Vec<Step>, usize, usize) {
    let n = trace.nodes.len();
    let mut steps = Vec::with_capacity(n);
    steps.push(Step::Anchor(anchor));
    let mut placed = vec![false; n];
    placed[anchor] = true;
    let mut bound = BTreeSet::new();
    operands(&trace.nodes[anchor].op, &mut bound);
    let mut hole_reads = 0usize;
    let mut total_reads = 0usize;
    while steps.len() < n {
        let next = (0..n)
            .filter(|&p| !placed[p])
            .find_map(|p| {
                let mut outs = Vec::new();
                trace.nodes[p].op.outputs(&mut outs);
                outs.into_iter()
                    .find(|v| bound.contains(v))
                    .map(|v| Step::Defines(p, v))
            })
            .or_else(|| {
                // Prefer non-Fill ops reading a low-fanout Computed value first so
                // `Fill` constants resolve deterministically via `Step::Defines`
                // and we avoid fanning out over shared inputs or broadcast weights.
                (0..n)
                    .filter(|&p| !placed[p])
                    .filter_map(|p| {
                        let is_fill = matches!(
                            trace.nodes[p].op,
                            Operation::Elemwise(poem_ir::Elemwise::Fill { .. })
                        );
                        let mut ins = Vec::new();
                        trace.nodes[p].op.inputs(&mut ins);
                        ins.into_iter()
                            .filter(|v| bound.contains(v))
                            .min_by_key(|v| {
                                (kinds[v.0 as usize] != Kind::Computed, fanout[v.0 as usize])
                            })
                            .map(|v| {
                                let rank = (
                                    is_fill,
                                    kinds[v.0 as usize] != Kind::Computed,
                                    fanout[v.0 as usize],
                                );
                                (rank, Step::Reads(p, v))
                            })
                    })
                    .min_by_key(|(rank, _)| *rank)
                    .map(|(_, step)| step)
            })
            .expect("a pattern's ops are connected through the values they share");
        let p = match next {
            Step::Defines(p, _) => p,
            Step::Reads(p, v) => {
                total_reads += 1;
                if kinds[v.0 as usize] != Kind::Computed || fanout[v.0 as usize] > 2 {
                    hole_reads += 1;
                }
                p
            }
            Step::Anchor(_) => unreachable!("only the first op anchors"),
        };
        placed[p] = true;
        operands(&trace.nodes[p].op, &mut bound);
        steps.push(next);
    }
    (steps, hole_reads, total_reads)
}

impl Shape {
    pub(super) fn new(template: Template) -> Shape {
        let trace = &template.trace;
        assert!(!trace.nodes.is_empty(), "a pattern holds at least one op");
        let trees = trace.nodes.iter().map(|n| tree::of(&n.op)).collect();
        let kinds: Vec<Kind> = trace
            .values
            .iter()
            .map(|decl| match decl.def {
                Def::Op(UNCLAIMED) | Def::Input(poem_ir::RuntimeInput::AdapterRoutes) => Kind::Any,
                Def::Op(_) => Kind::Computed,
                Def::Weight(_) | Def::Bank(_) => Kind::Weight,
                Def::Cache(_) => Kind::Cache,
                Def::Input(_) | Def::Merge(_) => {
                    panic!("a pattern's holes are values, weights and caches")
                }
            })
            .collect();
        let mut fanout = vec![0usize; trace.values.len()];
        let mut ins = Vec::new();
        for node in &trace.nodes {
            ins.clear();
            node.op.inputs(&mut ins);
            for v in &ins {
                fanout[v.0 as usize] += 1;
            }
        }
        // Choose candidate anchors: all sinks (outputs unread inside the
        // template), plus the last occurrence of each op kind, plus node 0.
        let mut candidates = BTreeSet::new();
        candidates.insert(0usize);
        let mut last_by_op: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        let mut outs = Vec::new();
        for (i, node) in trace.nodes.iter().enumerate() {
            last_by_op.insert(node.op.name(), i);
            outs.clear();
            node.op.outputs(&mut outs);
            if outs.iter().any(|v| fanout[v.0 as usize] == 0) {
                candidates.insert(i);
            }
        }
        candidates.extend(last_by_op.into_values());

        let (anchor, steps) = candidates
            .into_iter()
            .map(|cand| {
                let (steps, hole_reads, total_reads) = build_plan(trace, &kinds, &fanout, cand);
                let rank = anchor_rank(&trace.nodes[cand].op);
                // Avoid high-fanout reads first, then avoid matching common ops
                // (`Cast`/`Fill`/`Binary`) when a rarer op reaches the pattern
                // with a short deterministic read tail.
                let score = (hole_reads, total_reads > 8, rank, total_reads);
                (score, cand, steps)
            })
            .min_by_key(|(score, _, _)| *score)
            .map(|(_, cand, steps)| (cand, steps))
            .expect("at least one anchor candidate");
        let anchor_op = trace.nodes[anchor].op.name();
        let tags: Vec<OpTag> = trace.nodes.iter().map(|n| op_tag(&n.op)).collect();
        let anchor_tag = tags[anchor];
        Shape {
            template,
            trees,
            kinds,
            tags,
            anchor_op,
            anchor_tag,
            steps,
        }
    }

    fn attr(&self, tree: &Tree) -> Option<usize> {
        let sentinel = match tree {
            Tree::F32(bits) => Attr::F32(*bits),
            Tree::Int(n) => Attr::U32(u32::try_from(*n).ok()?),
            _ => return None,
        };
        self.template
            .attrs
            .iter()
            .position(|(_, attr)| *attr == sentinel)
    }

    fn is_any_wildcard(tree: &Tree) -> bool {
        match tree {
            Tree::F32(bits) => *bits == Attr::ANY_F32,
            Tree::Int(n) => u32::try_from(*n).ok() == Some(Attr::ANY_U32),
            _ => false,
        }
    }
}

fn operands(op: &Operation, sink: &mut BTreeSet<ValueId>) {
    let mut ids = Vec::new();
    op.inputs(&mut ids);
    op.outputs(&mut ids);
    sink.extend(ids);
}

/// Who reads each value, and the outputs and merges that hold one.
pub(super) struct Uses {
    pub(super) readers: Vec<Vec<u32>>,
    pub(super) held: Vec<bool>,
    trees: Vec<Tree>,
}

impl Uses {
    pub(super) fn of(trace: &Trace) -> Uses {
        let mut readers = vec![Vec::new(); trace.values.len()];
        let mut held = vec![false; trace.values.len()];
        let mut ins = Vec::new();
        for (i, node) in trace.nodes.iter().enumerate() {
            ins.clear();
            node.op.inputs(&mut ins);
            if let Some(extra) = poem_ir::cover::implicit_runtime_input(trace, &node.op) {
                ins.push(extra);
            }
            for v in &ins {
                readers[v.0 as usize].push(i as u32);
            }
        }
        for output in &trace.outputs {
            for v in output.values() {
                held[v.0 as usize] = true;
            }
        }
        // A merge holds its arms only where something reads it (a node, an
        // output, or a merge that is read in turn): a regime split's
        // desugared twins land in a merge whether or not anything reads it,
        // and a dead one would hold a matched value as read outside the
        // match (a one-token conv's output, which the fused step keeps).
        let mut live: Vec<bool> = (0..trace.values.len())
            .map(|v| !readers[v].is_empty() || held[v])
            .collect();
        loop {
            let mut grew = false;
            for (v, decl) in trace.values.iter().enumerate() {
                if let Def::Merge(arms) = &decl.def
                    && live[v]
                {
                    for (arm, _) in arms {
                        let a = arm.0 as usize;
                        if !held[a] {
                            held[a] = true;
                            grew = true;
                        }
                        if !live[a] {
                            live[a] = true;
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        let trees = trace.nodes.iter().map(|n| tree::of(&n.op)).collect();
        Uses {
            readers,
            held,
            trees,
        }
    }

    pub(super) fn permute(&mut self, order: &[usize], new_pos: &[u32]) {
        for readers in &mut self.readers {
            for r in readers.iter_mut() {
                *r = new_pos[*r as usize];
            }
        }
        let old = std::mem::take(&mut self.trees);
        let mut slots: Vec<Option<Tree>> = old.into_iter().map(Some).collect();
        self.trees = order
            .iter()
            .map(|&idx| slots[idx].take().expect("bijective permutation"))
            .collect();
    }
}

#[derive(Clone)]
pub(super) struct Binding {
    pub(super) values: Vec<Option<ValueId>>,
    pub(super) attrs: Vec<Option<Tree>>,
    pub(super) nodes: Vec<Option<usize>>,
}

pub(super) fn matched_with(
    trace: &Trace,
    uses: &Uses,
    shape: &Shape,
    at: usize,
    mut admits: impl FnMut(&Match) -> bool,
) -> Option<Binding> {
    let op = &trace.nodes[at].op;
    if op.name() != shape.anchor_op || op_tag(op) != shape.anchor_tag {
        return None;
    }
    let p = &shape.template.trace;
    let start = Binding {
        values: vec![None; p.values.len()],
        attrs: vec![None; shape.template.attrs.len()],
        nodes: vec![None; p.nodes.len()],
    };
    let mut found = None;
    extend(trace, uses, shape, 0, at, start, &mut |binding| {
        let ok = escapes_nothing(uses, shape, binding)
            && binds_its_dtypes(trace, shape, binding)
            && meets_as_written(trace, shape, binding)
            && keeps_order(trace, binding)
            && mixed_guard_refusal(trace, uses, binding).is_none()
            && admits(&Match {
                trace,
                shape,
                binding,
            });
        if ok {
            found = Some(binding.clone());
        }
        ok
    });
    found
}

#[allow(clippy::too_many_arguments)]
fn try_candidate(
    trace: &Trace,
    uses: &Uses,
    shape: &Shape,
    step: usize,
    anchor: usize,
    p: usize,
    t: usize,
    mut binding: Binding,
    done: &mut dyn FnMut(&Binding) -> bool,
) -> bool {
    if binding.nodes.contains(&Some(t)) {
        return false;
    }
    let node = &trace.nodes[t];
    let pattern = &shape.template.trace.nodes[p];
    if node.op.name() != pattern.op.name() || op_tag(&node.op) != shape.tags[p] {
        return false;
    }
    if !joins_guard(trace, &binding, &node.guard) {
        return false;
    }
    binding.nodes[p] = Some(t);
    unify(trace, shape, &shape.trees[p], &uses.trees[t], &mut binding)
        && extend(trace, uses, shape, step + 1, anchor, binding, done)
}

fn extend(
    trace: &Trace,
    uses: &Uses,
    shape: &Shape,
    step: usize,
    anchor: usize,
    binding: Binding,
    done: &mut dyn FnMut(&Binding) -> bool,
) -> bool {
    let Some(&how) = shape.steps.get(step) else {
        return done(&binding);
    };
    match how {
        Step::Anchor(p) => {
            try_candidate(trace, uses, shape, step, anchor, p, anchor, binding, done)
        }
        Step::Defines(p, v) => {
            let bound = binding.values[v.0 as usize].expect("a step follows a bound value");
            match trace.values[bound.0 as usize].def {
                Def::Op(i) if (i as usize) < trace.nodes.len() => try_candidate(
                    trace, uses, shape, step, anchor, p, i as usize, binding, done,
                ),
                _ => false,
            }
        }
        Step::Reads(p, v) => {
            let bound = binding.values[v.0 as usize].expect("a step follows a bound value");
            let readers = &uses.readers[bound.0 as usize];
            if readers.is_empty() {
                return false;
            }
            let pattern_name = shape.template.trace.nodes[p].op.name();
            let pattern_tag = shape.tags[p];
            let mut last: Option<usize> = None;
            for &r in readers {
                let t = r as usize;
                let node = &trace.nodes[t];
                if node.op.name() != pattern_name || op_tag(&node.op) != pattern_tag {
                    continue;
                }
                if !joins_guard(trace, &binding, &node.guard) {
                    continue;
                }
                if binding.nodes.contains(&Some(t)) {
                    continue;
                }
                if let Some(prev) = last.replace(t)
                    && try_candidate(
                        trace,
                        uses,
                        shape,
                        step,
                        anchor,
                        p,
                        prev,
                        binding.clone(),
                        done,
                    )
                {
                    return true;
                }
            }
            if let Some(t) = last {
                return try_candidate(trace, uses, shape, step, anchor, p, t, binding, done);
            }
            false
        }
    }
}

fn unify(trace: &Trace, shape: &Shape, p: &Tree, t: &Tree, b: &mut Binding) -> bool {
    if Shape::is_any_wildcard(p) {
        return true;
    }
    if let Some(attr) = shape.attr(p) {
        return match &b.attrs[attr] {
            Some(seen) => seen == t,
            None => {
                b.attrs[attr] = Some(t.clone());
                true
            }
        };
    }
    match (p, t) {
        (Tree::Id(pv), Tree::Id(tv)) => {
            let (pv, tv) = (*pv as usize, ValueId(*tv));
            if let Some(seen) = b.values[pv] {
                return seen == tv;
            }
            let def = &trace.values[tv.0 as usize].def;
            let fits = match shape.kinds[pv] {
                Kind::Any => true,
                Kind::Weight => matches!(def, Def::Weight(_) | Def::Bank(_)),
                Kind::Cache => matches!(def, Def::Cache(_)),
                Kind::Computed => matches!(def, Def::Op(_)),
            };
            if fits {
                b.values[pv] = Some(tv);
            }
            fits
        }
        (Tree::Some(p), Tree::Some(t)) => unify(trace, shape, p, t, b),
        (Tree::Seq(ps), Tree::Seq(ts)) => {
            ps.len() == ts.len() && ps.iter().zip(ts).all(|(p, t)| unify(trace, shape, p, t, b))
        }
        (Tree::Struct(ps), Tree::Struct(ts)) => {
            ps.len() == ts.len()
                && ps.iter().zip(ts).all(|((pk, pv), (tk, tv))| {
                    pk == tk
                        && (shape.template.free.iter().any(|f| f.as_ref() == *pk)
                            || unify(trace, shape, pv, tv, b))
                })
        }
        (Tree::Variant(pn, p), Tree::Variant(tn, t)) => pn == tn && unify(trace, shape, p, t, b),
        (p, t) => p == t,
    }
}

/// Whether a node under `guard` may join `binding`'s nodes: together they hold
/// at most one guard but `Always` (a match may mix `Always` nodes with nodes
/// of one guard `G`, and the cover is then `G`'s; two guards never join).
fn joins_guard(trace: &Trace, binding: &Binding, guard: &Guard) -> bool {
    let mut held = (*guard != Guard::Always).then_some(guard);
    for &n in binding.nodes.iter().flatten() {
        let g = &trace.nodes[n].guard;
        if *g == Guard::Always {
            continue;
        }
        match held {
            Some(h) if h != g => return false,
            _ => held = Some(g),
        }
    }
    true
}

/// The guard a set of nodes runs under once fused: the one guard but `Always`
/// among them, or `Always` (the nodes join by [`joins_guard`]).
pub(crate) fn fused_guard(trace: &Trace, nodes: impl IntoIterator<Item = usize>) -> &Guard {
    nodes
        .into_iter()
        .map(|n| &trace.nodes[n].guard)
        .find(|g| **g != Guard::Always)
        .unwrap_or(&Guard::Always)
}

/// Why a match mixing `Always` nodes with nodes of a guard `G` is refused.
/// Fused, its `Always` nodes run only where `G` holds (the clustered span,
/// exactly the matched nodes, runs under `G` whole), so nothing outside the
/// match may read what they make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum MixedGuardRefusal {
    /// An `Always` node's output is read outside the match, or held.
    AlwaysOutputEscapes { node: usize, value: ValueId },
}

pub(super) fn mixed_guard_refusal(
    trace: &Trace,
    uses: &Uses,
    binding: &Binding,
) -> Option<MixedGuardRefusal> {
    let matched: BTreeSet<usize> = binding.nodes.iter().flatten().copied().collect();
    let guarded = matched
        .iter()
        .any(|&n| trace.nodes[n].guard != Guard::Always);
    let open = matched
        .iter()
        .any(|&n| trace.nodes[n].guard == Guard::Always);
    if !(guarded && open) {
        return None;
    }
    let mut outs = Vec::new();
    for &n in &matched {
        if trace.nodes[n].guard != Guard::Always {
            continue;
        }
        outs.clear();
        trace.nodes[n].op.outputs(&mut outs);
        for &value in &outs {
            let v = value.0 as usize;
            if uses.held[v]
                || uses.readers[v]
                    .iter()
                    .any(|r| !matched.contains(&(*r as usize)))
            {
                return Some(MixedGuardRefusal::AlwaysOutputEscapes { node: n, value });
            }
        }
    }
    None
}

fn tensor_dtype(ty: &poem_ir::Ty) -> Option<poem_ir::Dtype> {
    match ty {
        poem_ir::Ty::Tensor { dtype, .. } => Some(*dtype),
        poem_ir::Ty::Struct(_) => None,
    }
}

/// Whether the match binds the dtypes its template states. A template's
/// holes state theirs, and a kernel takes others where it has a variant for
/// them, so a stated float dtype renames as the holes bind it: the holes
/// stated at one float dtype bind one float dtype together (`x` and `y` at
/// F32, or both at bf16), and each value the match writes (each export, the
/// plane its kernel writes) stated at it binds that one too. A hole of an
/// integer dtype (a page, a pick) binds exactly it, and a written value at
/// a dtype no hole states binds exactly it.
fn binds_its_dtypes(trace: &Trace, shape: &Shape, b: &Binding) -> bool {
    let p = &shape.template.trace;
    let bound = |pv: usize| {
        let tv = b.values[pv]?;
        Some((
            tensor_dtype(&p.values[pv].ty)?,
            tensor_dtype(&trace.values[tv.0 as usize].ty)?,
        ))
    };
    let float = |d: Dtype| matches!(d, Dtype::F32 | Dtype::F16 | Dtype::Bf16);
    let mut renamed: Vec<(Dtype, Dtype)> = Vec::new();
    for pv in (0..p.values.len()).filter(|&pv| shape.kinds[pv] == Kind::Any) {
        let Some((stated, have)) = bound(pv) else {
            continue;
        };
        if !float(stated) || !float(have) {
            if have != stated {
                return false;
            }
            continue;
        }
        match renamed.iter().find(|(from, _)| *from == stated) {
            Some(&(_, to)) if to != have => return false,
            Some(_) => {}
            None => renamed.push((stated, have)),
        }
    }
    shape.template.exports.iter().all(|export| {
        let Some((stated, have)) = bound(export.0 as usize) else {
            return true;
        };
        let to = (renamed.iter())
            .find(|(from, _)| *from == stated)
            .map_or(stated, |&(_, to)| to);
        have == to
    })
}

/// Whether each matched element-wise op's operands meet as its template's
/// do: where the template's meet at one last extent (`x[.., W]` with
/// `lo[W]`), the trace's meet at one too; where the template broadcasts
/// (`W` with `[1]`), whatever the op admits. Where the template's are both
/// rows, the trace's are both rows, or neither is: a kernel written for two
/// rows reads one vector every row shares past its end. A template's one column meets
/// any (a reduction over a placeholder head is one column wide in the
/// template). Local to one op, so a template's one placeholder width
/// compares nothing across ops.
fn meets_as_written(trace: &Trace, shape: &Shape, b: &Binding) -> bool {
    use poem_ir::ops::elemwise::Elemwise;
    let operands = |t: &Trace, n: usize| match &t.nodes[n].op {
        Operation::Elemwise(Elemwise::Binary { x, y, .. }) => vec![*x, *y],
        Operation::Elemwise(Elemwise::Select { cond, a, b, .. }) => vec![*cond, *a, *b],
        _ => Vec::new(),
    };
    let last = |t: &Trace, v: ValueId| match &t.values[v.0 as usize].ty {
        poem_ir::Ty::Tensor { shape, .. } => shape.last().cloned(),
        poem_ir::Ty::Struct(_) => None,
    };
    let rowed = |t: &Trace, v: ValueId| match &t.values[v.0 as usize].ty {
        poem_ir::Ty::Tensor { shape, .. } => {
            (shape.first()).is_some_and(|dim| !matches!(dim, poem_ir::Dim::Const(_)))
        }
        poem_ir::Ty::Struct(_) => false,
    };
    let p = &shape.template.trace;
    b.nodes.iter().enumerate().all(|(pn, tn)| {
        let Some(tn) = *tn else { return true };
        let (stated, bound) = (operands(p, pn), operands(trace, tn));
        stated.len() != bound.len()
            || (0..stated.len()).all(|i| {
                (i + 1..stated.len()).all(|j| {
                    let s = (last(p, stated[i]), last(p, stated[j]));
                    s.0.is_none()
                        || s.0 != s.1
                        || s.0 == Some(poem_ir::Dim::Const(1))
                        || (last(trace, bound[i]) == last(trace, bound[j])
                            && (!(rowed(p, stated[i]) && rowed(p, stated[j]))
                                || rowed(trace, bound[i]) == rowed(trace, bound[j])))
                })
            })
    })
}

fn escapes_nothing(uses: &Uses, shape: &Shape, b: &Binding) -> bool {
    let held = &uses.held;
    let matched: Vec<usize> = b.nodes.iter().flatten().copied().collect();
    shape.kinds.iter().enumerate().all(|(pv, kind)| {
        if *kind != Kind::Computed || shape.template.exports.contains(&ValueId(pv as u32)) {
            return true;
        }
        let Some(tv) = b.values[pv] else {
            return true;
        };
        !held[tv.0 as usize]
            && uses.readers[tv.0 as usize]
                .iter()
                .all(|r| matched.contains(&(*r as usize)))
    })
}

/// The fused op lands where the last matched op was, so every op between the
/// first and the last must not depend on, or be depended on by, the ones that
/// move past it.
pub(super) fn keeps_order(trace: &Trace, b: &Binding) -> bool {
    let matched: BTreeSet<usize> = b.nodes.iter().flatten().copied().collect();
    keeps_order_nodes(trace, &matched)
}

pub(super) fn keeps_order_nodes(trace: &Trace, matched: &BTreeSet<usize>) -> bool {
    let (Some(&first), Some(&last)) = (matched.first(), matched.last()) else {
        return false;
    };
    let mut read = BTreeSet::new();
    let mut written = BTreeSet::new();
    let mut caches = BTreeSet::new();
    let mut ids = Vec::new();
    for &m in matched {
        ids.clear();
        trace.nodes[m].op.inputs(&mut ids);
        for v in &ids {
            read.insert(*v);
            if matches!(trace.values[v.0 as usize].def, Def::Cache(_)) {
                caches.insert(*v);
            }
        }
        ids.clear();
        trace.nodes[m].op.outputs(&mut ids);
        written.extend(ids.iter().copied());
    }
    let mut aliases = Vec::new();
    (first + 1..last).filter(|i| !matched.contains(i)).all(|i| {
        let op = &trace.nodes[i].op;
        ids.clear();
        op.inputs(&mut ids);
        aliases.clear();
        op.aliases(&mut aliases);
        ids.iter()
            .all(|v| !written.contains(v) && !caches.contains(v))
            && aliases.iter().all(|(_, into)| !read.contains(into))
    })
}
