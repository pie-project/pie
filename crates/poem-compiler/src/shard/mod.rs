//! Tensor parallelism: a model is written at its whole size, its weights and
//! caches state how ranks split them, and this pass turns that one trace into
//! the trace each of `world` ranks runs, inserting the collectives a split
//! value needs where an op wants it whole.
//!
//! Every value is replicated, split across the ranks along its last axis, or
//! a partial sum each rank holds a term of: any sum, or one whose terms do
//! not overlap, each routed row held by the rank holding its expert and zero
//! on the others (a select over a bank the ranks cut by its experts). A
//! block of heads fewer than the
//! ranks is cut once per head, each head then held by a group of ranks in a
//! row (the kv heads of grouped-query attention, whose query heads the ranks
//! split one more level). An op's rule (`rules.rs`) says which of these it
//! takes and what it yields; a partial or split value that reaches an op
//! wanting it whole is all-reduced or all-gathered right after the op that
//! made it.

pub mod infer;
mod rules;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use poem_ir::{
    CacheRow, Collective, Def, Dim, Node, Operands, Operation, Split, Trace, Ty, ValueDecl, ValueId,
};

#[derive(Debug, thiserror::Error)]
#[error("`{trace}` does not split {world} ways: {why}")]
pub struct Unshardable {
    pub trace: String,
    pub world: u32,
    pub why: String,
}

/// How the ranks hold a value.
#[derive(Clone, Debug, PartialEq)]
enum Dist {
    Whole,
    /// Split along the last axis; each block is split on its own, so a rank
    /// holds one share of every block.
    Split(Vec<Block>),
    /// Each rank holds one term of a sum.
    Partial,
    /// A partial sum whose terms do not overlap: each row is one of
    /// `routes`' picks, held by the rank holding its expert and zero on the
    /// others. Reduced as a partial sum is; an op that maps zero to zero
    /// keeps it so.
    Disjoint {
        routes: ValueId,
    },
}

/// A block of a split value's last axis: its whole width, and how many ways
/// the ranks cut it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Block {
    width: u64,
    parts: u64,
}

impl Dist {
    /// Split as one block `width` wide, cut once per rank.
    fn even(width: u64, world: u32) -> Dist {
        Dist::Split(vec![Block {
            width,
            parts: u64::from(world),
        }])
    }

    /// Whether every block is cut once per rank.
    fn is_even(&self, world: u32) -> bool {
        match self {
            Dist::Split(blocks) => blocks.iter().all(|b| b.parts == u64::from(world)),
            _ => true,
        }
    }

    /// Whether each rank holds a term of a sum, its terms disjoint or not.
    fn sums(&self) -> bool {
        matches!(self, Dist::Partial | Dist::Disjoint { .. })
    }

    /// Held as a sum reads it: a disjoint sum is the partial sum it is.
    fn summed(self) -> Dist {
        match self {
            Dist::Disjoint { .. } => Dist::Partial,
            other => other,
        }
    }
}

/// The trace each of `world` ranks runs on the default TP communicator.
pub fn shard(trace: Trace, world: u32) -> Result<Trace, Unshardable> {
    shard_with_comm(trace, world, poem_ir::CommId::DEFAULT_TP)
}

/// The trace each of `world` ranks runs, stamping `comm` on all inserted TP collectives.
pub fn shard_with_comm(
    trace: Trace,
    world: u32,
    comm: poem_ir::CommId,
) -> Result<Trace, Unshardable> {
    if world == 1 {
        return Ok(trace);
    }
    let name = trace.name.clone();
    let unshardable = |why| Unshardable {
        trace: name.clone(),
        world,
        why,
    };
    let mut pass = Pass::new(trace, world, comm);
    pass.propagate().map_err(unshardable)?;
    pass.finish().map_err(unshardable)
}

/// How a value is held across the ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Held {
    Whole,
    /// Split along the last axis in blocks of (width, parts): each block cut
    /// `parts` ways on its own.
    Split(Vec<(u64, u64)>),
    /// Each rank holds one term of a sum.
    Partial,
}

/// What [`shard`] decides of a trace without rewriting it: how the ranks
/// hold each of its values, and the collectives a split or partial value
/// needs, each after the node that makes the value.
#[derive(Clone, Debug, PartialEq)]
pub struct Distribution {
    pub world: u32,
    /// By value id of the input trace.
    pub held: Vec<Held>,
    /// (the node it follows, the collective), in node order.
    pub collectives: Vec<(u32, Collective)>,
}

/// The distribution of `trace` across `world` ranks: [`shard`]'s inference,
/// for a backend that places the split values itself instead of running one
/// trace a rank.
pub fn distribution(trace: Trace, world: u32) -> Result<Distribution, Unshardable> {
    let name = trace.name.clone();
    let values = trace.values.len();
    let mut pass = Pass::new(trace, world, poem_ir::CommId::DEFAULT_TP);
    pass.propagate().map_err(|why| Unshardable {
        trace: name,
        world,
        why,
    })?;
    let held = pass.dists[..values]
        .iter()
        .map(|d| match d {
            None | Some(Dist::Whole) => Held::Whole,
            Some(Dist::Partial | Dist::Disjoint { .. }) => Held::Partial,
            Some(Dist::Split(blocks)) => {
                Held::Split(blocks.iter().map(|b| (b.width, b.parts)).collect())
            }
        })
        .collect();
    let collectives = pass
        .after
        .iter()
        .enumerate()
        .flat_map(|(at, nodes)| {
            nodes.iter().filter_map(move |node| match &node.op {
                Operation::Collective(c) => Some((at as u32, c.clone())),
                _ => None,
            })
        })
        .collect();
    Ok(Distribution {
        world,
        held,
        collectives,
    })
}

struct Pass {
    world: u32,
    comm: poem_ir::CommId,
    trace: Trace,
    dists: Vec<Option<Dist>>,
    /// Each node of the input trace, rewritten for one rank, the ops a
    /// rule lands before it, and the collectives that follow it.
    nodes: Vec<Option<Node>>,
    before: Vec<Vec<Node>>,
    after: Vec<Vec<Node>>,
    /// The ops the rule being applied lands before its node.
    pending: Vec<Operation>,
    whole: BTreeMap<ValueId, ValueId>,
    readers: Vec<u32>,
}

impl Pass {
    fn new(trace: Trace, world: u32, comm: poem_ir::CommId) -> Pass {
        let n = trace.nodes.len();
        let mut readers = vec![0u32; trace.values.len()];
        let mut buf = Vec::new();
        for node in &trace.nodes {
            buf.clear();
            node.op.inputs(&mut buf);
            for v in &buf {
                readers[v.0 as usize] = readers[v.0 as usize].saturating_add(1);
            }
        }
        for decl in &trace.values {
            if let Def::Merge(arms) = &decl.def {
                for (arm, _) in arms {
                    readers[arm.0 as usize] = readers[arm.0 as usize].saturating_add(1);
                }
            }
        }
        for out in &trace.outputs {
            for v in out.values() {
                readers[v.0 as usize] = readers[v.0 as usize].saturating_add(1);
            }
        }
        Pass {
            world,
            comm,
            dists: vec![None; trace.values.len()],
            nodes: vec![None; n],
            before: vec![Vec::new(); n],
            after: vec![Vec::new(); n],
            pending: Vec::new(),
            whole: BTreeMap::new(),
            readers,
            trace,
        }
    }

    /// Each value's distribution, and the ops and collectives the rules land
    /// around each node; the trace itself is not yet rewritten ([`Pass::finish`]).
    fn propagate(&mut self) -> Result<(), String> {
        for at in 0..self.trace.nodes.len() {
            let node = self.trace.nodes[at].clone();
            if matches!(
                &node.op,
                Operation::Collective(c) if c.is_tp_reduce()
            ) {
                return Err("the trace already states a tensor-parallel collective".into());
            }
            let mut op_ins = Vec::new();
            node.op.inputs(&mut op_ins);
            for v in op_ins {
                self.reconcile_merge(v)?;
            }
            let (op, outs) = rules::apply(self, &node.op)?;
            let mut ids = Vec::new();
            op.outputs(&mut ids);
            for (id, dist) in ids.into_iter().zip(outs) {
                self.dists[id.0 as usize] = Some(dist);
            }
            for op in std::mem::take(&mut self.pending) {
                self.before[at].push(Node {
                    op,
                    guard: node.guard.clone(),
                });
            }
            self.nodes[at] = Some(Node { op, ..node });
        }
        // A plan's head counts follow the attention that reads it, held only
        // now.
        for at in 0..self.nodes.len() {
            let Some(node) = &self.nodes[at] else {
                continue;
            };
            if let Some(op) = rules::scale_plan(self, &node.op)?
                && let Some(node) = &mut self.nodes[at]
            {
                node.op = op;
            }
        }
        // Every rank holds every output whole.
        for o in 0..self.trace.outputs.len() {
            let ids: Vec<ValueId> = self.trace.outputs[o].values().collect();
            let mut whole = Vec::with_capacity(ids.len());
            for id in ids {
                self.reconcile_merge(id)?;
                whole.push(if self.dist(id)? == Dist::Whole {
                    id
                } else {
                    self.whole(id)?
                });
            }
            for (v, id) in self.trace.outputs[o].values_mut().zip(whole) {
                *v = id;
            }
        }
        for v in 0..self.trace.values.len() {
            if matches!(self.trace.values[v].def, Def::Merge(_)) {
                self.reconcile_merge(ValueId(v as u32))?;
                self.dists[v] = Some(self.dist(ValueId(v as u32))?);
            }
        }
        Ok(())
    }

    /// If `v` is a `Def::Merge` whose arms do not share one distribution,
    /// reduce/gather every non-`Whole` arm via [`Self::whole`] so all arms
    /// are `Dist::Whole` (reusing any collective already emitted for an arm).
    fn reconcile_merge(&mut self, v: ValueId) -> Result<(), String> {
        let arms = match &self.trace.values[v.0 as usize].def {
            Def::Merge(arms) => arms.clone(),
            _ => return Ok(()),
        };
        for &(arm, _) in &arms {
            self.reconcile_merge(arm)?;
        }
        let mut first: Option<Dist> = None;
        let mut mixed = false;
        for &(arm, _) in &arms {
            let d = self.dist(arm)?;
            match &first {
                Some(f) if *f != d => {
                    mixed = true;
                    break;
                }
                _ => first = Some(d),
            }
        }
        if !mixed {
            return Ok(());
        }
        let mut updated = Vec::with_capacity(arms.len());
        for (arm, guard) in arms {
            let whole = self.whole(arm)?;
            updated.push((whole, guard));
        }
        self.trace.values[v.0 as usize].def = Def::Merge(updated);
        self.dists[v.0 as usize] = Some(Dist::Whole);
        Ok(())
    }

    fn dist(&self, v: ValueId) -> Result<Dist, String> {
        match &self.trace.values[v.0 as usize].def {
            Def::Input(_) | Def::Weight(_) | Def::Bank(_) | Def::Cache(_) => Ok(Dist::Whole),
            Def::Op(_) => self.dists[v.0 as usize]
                .clone()
                .ok_or_else(|| format!("value {} is read before it is made", v.0)),
            Def::Merge(arms) => {
                let mut seen: Option<Dist> = None;
                for (arm, _) in arms {
                    let d = self.dist(*arm)?;
                    match &seen {
                        Some(s) if *s != d => {
                            return Err(format!("the arms of merge {} are held two ways", v.0));
                        }
                        _ => seen = Some(d),
                    }
                }
                Ok(seen.unwrap_or(Dist::Whole))
            }
        }
    }

    /// How the ranks split weight or bank `v`: the axis and its blocks.
    fn weight_cut(&self, v: ValueId) -> Result<Option<(u32, Vec<Block>)>, String> {
        let (name, shard) = match self.trace.values[v.0 as usize].def {
            Def::Weight(p) => {
                let param = &self.trace.params[p as usize];
                (&param.name, &param.shard)
            }
            Def::Bank(b) => {
                let bank = &self.trace.banks[b as usize];
                (&bank.name, &bank.shard)
            }
            _ => return Ok(None),
        };
        match shard {
            Split::Cut {
                axis,
                segments,
                heads,
            } => {
                let blocks = segments
                    .iter()
                    .enumerate()
                    .map(|(i, width)| {
                        Ok(Block {
                            width: *width,
                            parts: Split::parts(heads.get(i).copied(), u64::from(self.world))
                                .map_err(|why| format!("`{name}`: {why}"))?,
                        })
                    })
                    .collect::<Result<_, String>>()?;
                Ok(Some((*axis, blocks)))
            }
            Split::Replicated => Ok(None),
            Split::Inferred => Err(format!(
                "`{name}` leaves its cut to inference, which has not run"
            )),
        }
    }

    /// The ways the ranks cut the kv cache `v`'s heads, if they split it.
    fn cache_parts(&self, v: ValueId) -> Result<Option<u64>, String> {
        let Def::Cache(c) = self.trace.values[v.0 as usize].def else {
            return Ok(None);
        };
        match &self.trace.caches[c as usize] {
            CacheRow::Kv {
                name,
                planes,
                head_dim,
                shard: Split::Cut { .. },
                ..
            } => kv_parts(planes, *head_dim, u64::from(self.world))
                .map(Some)
                .map_err(|why| format!("`{name}`: {why}")),
            _ => Ok(None),
        }
    }

    /// Whether the attention reading `plan` reads a cache the ranks split.
    fn planned_kv_split(&self, plan: ValueId) -> bool {
        let mut ins = Vec::new();
        self.trace.nodes.iter().any(|node| {
            ins.clear();
            node.op.inputs(&mut ins);
            ins.contains(&plan) && ins.iter().any(|v| self.cache_split(*v) == Some(true))
        })
    }

    /// Whether an op reading `plan` reads a share the ranks split: an
    /// attention holding a rank's share of its heads.
    fn planned_heads_split(&self, plan: ValueId) -> bool {
        let mut ins = Vec::new();
        self.trace.nodes.iter().any(|node| {
            ins.clear();
            node.op.inputs(&mut ins);
            ins.contains(&plan)
                && ins
                    .iter()
                    .any(|v| matches!(self.dists[v.0 as usize], Some(Dist::Split(_))))
        })
    }

    /// Whether a grouped matmul reading `routes` groups a row the ranks split.
    fn grouped_row_split(&self, routes: ValueId) -> bool {
        self.trace.nodes.iter().any(|node| match &node.op {
            Operation::Linear(poem_ir::Linear::MatmulGrouped { x, routes: r, .. }) => {
                *r == routes && matches!(self.dist(*x), Ok(Dist::Split(_)))
            }
            _ => false,
        })
    }

    /// The op that makes `v`, for an error to name.
    fn maker(&self, v: ValueId) -> &'static str {
        match self.trace.values[v.0 as usize].def {
            Def::Op(i) => self
                .trace
                .nodes
                .get(i as usize)
                .map_or("?", |node| node.op.name()),
            _ => "no op",
        }
    }

    fn is_weight(&self, v: ValueId) -> bool {
        matches!(
            self.trace.values[v.0 as usize].def,
            Def::Weight(_) | Def::Bank(_)
        )
    }

    fn cache_split(&self, v: ValueId) -> Option<bool> {
        let Def::Cache(c) = self.trace.values[v.0 as usize].def else {
            return None;
        };
        Some(matches!(
            &self.trace.caches[c as usize],
            CacheRow::Kv {
                shard: Split::Cut { .. },
                ..
            } | CacheRow::State {
                shard: Split::Cut { .. },
                ..
            }
        ))
    }

    fn width(&self, v: ValueId) -> Option<u64> {
        match &self.trace.values[v.0 as usize].ty {
            Ty::Tensor { shape, .. } => match shape.last() {
                Some(Dim::Const(w)) => Some(*w),
                _ => None,
            },
            Ty::Struct(_) => None,
        }
    }

    /// A new value of type `ty`, which the ranks hold as `dist`, made by an
    /// op a rule lands.
    fn value(&mut self, ty: Ty, dist: Dist) -> ValueId {
        let id = ValueId(self.trace.values.len() as u32);
        self.trace.values.push(ValueDecl {
            def: Def::Op(u32::MAX),
            ty,
        });
        self.dists.push(Some(dist));
        id
    }

    /// Whether `v` was already made whole by an earlier collective (`self.whole`).
    fn already_whole(&self, v: ValueId) -> bool {
        self.whole.contains_key(&v)
    }

    #[allow(dead_code)]
    fn is_folded_whole(&self, v: ValueId) -> bool {
        self.whole.contains_key(&v)
            && matches!(self.dists.get(v.0 as usize), Some(Some(Dist::Partial)))
    }

    /// `v` made whole on every rank: itself, or the output of the
    /// collective that follows the op that made it.
    fn whole(&mut self, v: ValueId) -> Result<ValueId, String> {
        let dist = self.dist(v)?;
        if dist == Dist::Whole {
            return Ok(v);
        }
        if let Some(seen) = self.whole.get(&v) {
            return Ok(*seen);
        }
        let (at, guard, is_direct_op) = match &self.trace.values[v.0 as usize].def {
            Def::Op(at) => (*at, self.trace.nodes[*at as usize].guard.clone(), true),
            Def::Merge(arms) => {
                // Place the collective right after the last producing op of any
                // merge arm, under the disjunction of the arms' guards (which
                // collapses to `Guard::Always` for complementary `adp / ~adp`
                // merges, yielding a single unguarded AllReduce).
                fn last_op(trace: &Trace, id: ValueId) -> Option<u32> {
                    match &trace.values.get(id.0 as usize)?.def {
                        Def::Op(n) => Some(*n),
                        Def::Merge(arms) => {
                            arms.iter().filter_map(|(a, _)| last_op(trace, *a)).max()
                        }
                        _ => None,
                    }
                }
                let Some(at) = arms
                    .iter()
                    .filter_map(|(a, _)| last_op(&self.trace, *a))
                    .max()
                else {
                    return Err(format!(
                        "value {} is a {dist:?} merge and no op makes any arm",
                        v.0
                    ));
                };
                let joined = arms
                    .iter()
                    .map(|(_, g)| g.clone())
                    .reduce(poem_ir::Guard::or)
                    .unwrap_or(poem_ir::Guard::Always);
                let guard = if joined.equivalent(&poem_ir::Guard::Always) {
                    poem_ir::Guard::Always
                } else {
                    joined
                };
                (at, guard, false)
            }
            _ => {
                return Err(format!("value {} is held {dist:?} and no op makes it", v.0));
            }
        };
        // When reducing a single-use widening cast of a narrower partial sum
        // (e.g. `Cast(o: Bf16 -> F32)` inside `residual_add`), reduce the
        // narrower source *before* the cast so NVLink moves half the bytes and
        // `residual_add_rmsnorm` stays contiguous for fusion.
        if is_direct_op
            && dist.sums()
            && self.readers.get(v.0 as usize).copied() == Some(1)
            && let Some(Node {
                op: Operation::Elemwise(poem_ir::Elemwise::Cast { x: raw, y }),
                ..
            }) = self.nodes.get(at as usize).and_then(|n| n.as_ref())
            && *y == v
        {
            let raw = *raw;
            let bits = |id: ValueId| match &self.trace.values[id.0 as usize].ty {
                Ty::Tensor { dtype, .. } => Some(dtype.bits()),
                Ty::Struct(_) => None,
            };
            if self.dist(raw).is_ok_and(|d| d.sums())
                && matches!((bits(raw), bits(v)), (Some(a), Some(b)) if a < b)
            {
                let raw_whole = self.whole(raw)?;
                if let Some(Node {
                    op: Operation::Elemwise(poem_ir::Elemwise::Cast { x, .. }),
                    ..
                }) = self.nodes[at as usize].as_mut()
                {
                    *x = raw_whole;
                }
                self.dists[v.0 as usize] = Some(Dist::Whole);
                self.whole.insert(v, v);
                return Ok(v);
            }
        }
        let out = ValueId(self.trace.values.len() as u32);
        self.trace.values.push(ValueDecl {
            def: Def::Op(u32::MAX),
            ty: self.trace.values[v.0 as usize].ty.clone(),
        });
        self.dists.push(Some(Dist::Whole));
        let op = match dist {
            Dist::Partial | Dist::Disjoint { .. } => Collective::AllReduce {
                buf: v,
                buf_out: out,
                comm: self.comm,
            },
            Dist::Split(blocks) if blocks.len() == 1 && dist.is_even(self.world) => {
                Collective::AllGather {
                    x: v,
                    y: out,
                    comm: self.comm,
                }
            }
            Dist::Split(blocks) => {
                return Err(format!(
                    "value {} is split in blocks {blocks:?}, which no gather puts back in order",
                    v.0
                ));
            }
            Dist::Whole => unreachable!(),
        };
        self.after[at as usize].push(Node {
            op: Operation::Collective(op),
            guard,
        });
        self.whole.insert(v, out);
        Ok(out)
    }

    /// The trace one rank runs: the rewritten nodes with the ops and
    /// collectives [`Pass::propagate`] landed, the cut params at a rank's share.
    fn finish(mut self) -> Result<Trace, String> {
        let before = self.trace.nodes.len();
        let mut nodes = Vec::with_capacity(before);
        let mut landed = vec![0u32; before];
        // The ops the pass lands, beside the input trace's own.
        let mut added = Vec::new();
        for (at, node) in self.nodes.into_iter().enumerate() {
            for op in std::mem::take(&mut self.before[at]) {
                added.push(nodes.len());
                nodes.push(op);
            }
            landed[at] = nodes.len() as u32;
            nodes.push(node.expect("every node was rewritten"));
            for op in std::mem::take(&mut self.after[at]) {
                added.push(nodes.len());
                nodes.push(op);
            }
        }
        for decl in &mut self.trace.values {
            if let Def::Op(i) = &mut decl.def
                && (*i as usize) < before
            {
                *i = landed[*i as usize];
            }
        }
        let mut outs = Vec::new();
        for at in added {
            outs.clear();
            nodes[at].op.outputs(&mut outs);
            for v in &outs {
                self.trace.values[v.0 as usize].def = Def::Op(at as u32);
            }
        }
        self.trace.nodes = nodes;

        let world = u64::from(self.world);
        // Each param's cut extent, whole and one rank's share.
        let mut shares = vec![None; self.trace.params.len()];
        for (at, param) in self.trace.params.iter_mut().enumerate() {
            if let Split::Cut {
                axis,
                segments,
                heads,
            } = &mut param.shard
            {
                let whole: u64 = segments.iter().sum();
                for (i, segment) in segments.iter_mut().enumerate() {
                    let parts = Split::parts(heads.get(i).copied(), world)
                        .map_err(|why| format!("`{}`: {why}", param.name))?;
                    *segment = split(*segment, parts, &param.name)?;
                }
                let local: u64 = segments.iter().sum();
                param.shape[*axis as usize] = local;
                shares[at] = Some((*axis as usize, whole, local));
            }
        }
        let mut bank_shares = vec![None; self.trace.banks.len()];
        for (at, bank) in self.trace.banks.iter_mut().enumerate() {
            if let Split::Cut {
                axis,
                segments,
                heads,
            } = &mut bank.shard
            {
                let whole: u64 = segments.iter().sum();
                for (i, segment) in segments.iter_mut().enumerate() {
                    let parts = Split::parts(heads.get(i).copied(), world)
                        .map_err(|why| format!("`{}`: {why}", bank.name))?;
                    *segment = split(*segment, parts, &bank.name)?;
                }
                let local: u64 = segments.iter().sum();
                bank.shape[*axis as usize] = local;
                bank_shares[at] = Some((*axis as usize, whole, local));
            }
        }
        for (v, decl) in self.trace.values.iter_mut().enumerate() {
            let Ty::Tensor { shape, .. } = &mut decl.ty else {
                continue;
            };
            match (&decl.def, self.dists.get(v)) {
                (_, Some(Some(Dist::Split(blocks)))) => {
                    let local = blocks
                        .iter()
                        .map(|b| split(b.width, b.parts, &format!("value {v}")))
                        .sum::<Result<u64, String>>()?;
                    if let Some(Dim::Const(extent)) = shape.last_mut() {
                        *extent = local;
                    }
                }
                // A weight's value may be wider or narrower than the plane
                // its param stores; it keeps the share its param keeps.
                (Def::Weight(p), _) => {
                    if let Some((axis, whole, local)) = shares[*p as usize]
                        && let Some(Dim::Const(extent)) = shape.get_mut(axis)
                    {
                        *extent = *extent * local / whole;
                    }
                }
                (Def::Bank(b), _) => {
                    if let Some((axis, whole, local)) = bank_shares[*b as usize]
                        && let Some(Dim::Const(extent)) = shape.get_mut(axis)
                    {
                        *extent = *extent * local / whole;
                    }
                }
                _ => {}
            }
        }
        for row in &mut self.trace.caches {
            match row {
                CacheRow::Kv {
                    name,
                    planes,
                    head_dim,
                    shard: Split::Cut { segments, .. },
                    ..
                } => {
                    let parts = kv_parts(planes, *head_dim, world)
                        .map_err(|why| format!("`{name}`: {why}"))?;
                    for plane in planes.iter_mut() {
                        *plane = split(*plane, parts, name)?;
                    }
                    segments.clone_from(planes);
                }
                CacheRow::State {
                    name,
                    slab,
                    shard: Split::Cut { axis, segments, .. },
                    ..
                } => {
                    let extent = &mut slab[*axis as usize];
                    *extent = split(*extent, world, name)?;
                    *segments = vec![*extent];
                }
                _ => {}
            }
        }
        Ok(self.trace)
    }
}

/// The ways `world` ranks cut a kv cache whose planes hold heads
/// `head_dim` wide: once per rank, or once per head when the ranks outnumber
/// them.
fn kv_parts(planes: &[u64], head_dim: u32, world: u64) -> Result<u64, String> {
    let head_dim = u64::from(head_dim);
    let heads = planes
        .iter()
        .map(|plane| (head_dim > 0 && plane.is_multiple_of(head_dim)).then(|| plane / head_dim))
        .min()
        .flatten();
    Split::parts(heads, world)
}

fn split(whole: u64, world: u64, name: &str) -> Result<u64, String> {
    if whole.is_multiple_of(world) {
        Ok(whole / world)
    } else {
        Err(format!("`{name}`: {whole} does not split {world} ways"))
    }
}
