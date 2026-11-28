//! Finding a rule's pattern in a trace over use-def edges, and replacing each
//! match with the fused op.

use std::collections::BTreeSet;

use poem::pattern::{Attr, Template};
use poem_ir::{Def, Operands, Operation, Trace, ValueId};

use super::{Match, Rule};
use crate::tree::{self, Tree};

const UNCLAIMED: u32 = u32::MAX;

/// A template compiled for search: each pattern op as a tree, what each
/// pattern value may bind, and the order the ops are matched in.
pub(super) struct Shape {
    pub(super) template: Template,
    trees: Vec<Tree>,
    kinds: Vec<Kind>,
    steps: Vec<Step>,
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
    Anchor,
    Defines(usize, ValueId),
    Reads(usize, ValueId),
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
                Def::Op(UNCLAIMED) => Kind::Any,
                Def::Op(_) => Kind::Computed,
                Def::Weight(_) => Kind::Weight,
                Def::Cache(_) => Kind::Cache,
                Def::Input(_) | Def::Merge(_) => {
                    panic!("a pattern's holes are values, weights and caches")
                }
            })
            .collect();
        let mut steps = vec![Step::Anchor];
        let mut placed = vec![false; trace.nodes.len()];
        placed[0] = true;
        let mut bound = BTreeSet::new();
        operands(&trace.nodes[0].op, &mut bound);
        while steps.len() < trace.nodes.len() {
            let next = (0..trace.nodes.len())
                .filter(|&p| !placed[p])
                .find_map(|p| {
                    let mut outs = Vec::new();
                    trace.nodes[p].op.outputs(&mut outs);
                    outs.into_iter()
                        .find(|v| bound.contains(v))
                        .map(|v| Step::Defines(p, v))
                })
                .or_else(|| {
                    // Prefer non-Fill ops reading a Computed value first so
                    // `Fill` constants are resolved deterministically via
                    // `Step::Defines` from the op that consumes them, and we
                    // avoid fanning out over shared external inputs (like
                    // `positions` or `x`) when an internal edge is available.
                    (0..trace.nodes.len())
                        .filter(|&p| !placed[p])
                        .filter_map(|p| {
                            let is_fill =
                                matches!(trace.nodes[p].op, Operation::Elemwise(poem_ir::Elemwise::Fill { .. }));
                            let mut ins = Vec::new();
                            trace.nodes[p].op.inputs(&mut ins);
                            ins.into_iter()
                                .filter(|v| bound.contains(v))
                                .min_by_key(|v| kinds[v.0 as usize] != Kind::Computed)
                                .map(|v| {
                                    let rank = (is_fill, kinds[v.0 as usize] != Kind::Computed);
                                    (rank, Step::Reads(p, v))
                                })
                        })
                        .min_by_key(|(rank, _)| *rank)
                        .map(|(_, step)| step)
                })
                .expect("a pattern's ops are connected through the values they share");
            let (Step::Defines(p, _) | Step::Reads(p, _)) = next else {
                unreachable!("only the first op anchors")
            };
            placed[p] = true;
            operands(&trace.nodes[p].op, &mut bound);
            steps.push(next);
        }
        Shape {
            template,
            trees,
            kinds,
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
            for v in &ins {
                readers[v.0 as usize].push(i as u32);
            }
        }
        for decl in &trace.values {
            if let Def::Merge(arms) = &decl.def {
                for (arm, _) in arms {
                    held[arm.0 as usize] = true;
                }
            }
        }
        for output in &trace.outputs {
            for v in output.values() {
                held[v.0 as usize] = true;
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

pub(super) fn matched(trace: &Trace, uses: &Uses, rule: &Rule, shape: &Shape, at: usize) -> Option<Binding> {
    let p = &shape.template.trace;
    if trace.nodes[at].op.name() != p.nodes[0].op.name() {
        return None;
    }
    let start = Binding {
        values: vec![None; p.values.len()],
        attrs: vec![None; shape.template.attrs.len()],
        nodes: vec![None; p.nodes.len()],
    };
    let mut found = None;
    extend(trace, uses, shape, 0, at, start, &mut |binding| {
        let ok = escapes_nothing(uses, shape, binding)
            && keeps_order(trace, binding)
            && (rule.when)(&Match {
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
    let (p, candidates): (usize, Vec<usize>) = match how {
        Step::Anchor => (0, vec![anchor]),
        Step::Defines(p, v) => {
            let bound = binding.values[v.0 as usize].expect("a step follows a bound value");
            match trace.values[bound.0 as usize].def {
                Def::Op(i) if (i as usize) < trace.nodes.len() => (p, vec![i as usize]),
                _ => (p, Vec::new()),
            }
        }
        Step::Reads(p, v) => {
            let bound = binding.values[v.0 as usize].expect("a step follows a bound value");
            let readers = uses.readers[bound.0 as usize]
                .iter()
                .map(|&i| i as usize)
                .collect();
            (p, readers)
        }
    };
    let pattern = &shape.template.trace.nodes[p];
    for t in candidates {
        if binding.nodes.contains(&Some(t)) {
            continue;
        }
        let node = &trace.nodes[t];
        if node.op.name() != pattern.op.name() {
            continue;
        }
        if let Some(first) = binding.nodes.iter().flatten().next()
            && trace.nodes[*first].guard != node.guard
        {
            continue;
        }
        let mut next = binding.clone();
        next.nodes[p] = Some(t);
        if unify(
            trace,
            shape,
            &shape.trees[p],
            &uses.trees[t],
            &mut next,
        ) && extend(trace, uses, shape, step + 1, anchor, next, done)
        {
            return true;
        }
    }
    false
}

fn unify(trace: &Trace, shape: &Shape, p: &Tree, t: &Tree, b: &mut Binding) -> bool {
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
                Kind::Weight => matches!(def, Def::Weight(_)),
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
                    pk == tk && (shape.template.free.contains(pk) || unify(trace, shape, pv, tv, b))
                })
        }
        (Tree::Variant(pn, p), Tree::Variant(tn, t)) => pn == tn && unify(trace, shape, p, t, b),
        (p, t) => p == t,
    }
}

/// A value the pattern computes but does not export is gone once fused, so
/// nothing outside the match may read it.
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
