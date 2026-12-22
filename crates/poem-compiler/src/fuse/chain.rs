//! Vertical fusion into generated kernels: the elementwise and row ops a
//! trace runs back to back, formed into chains and each lowered to a
//! region (poem-loop's [`Region`], a function of one row) that kernels-*
//! `synth` builds one kernel for. The compiler hands over the region alone:
//! whether a chain is one the row core schedules is poem-loop's question
//! ([`poem_loop::schedule`]), and each backend prints its own kernel.
//!
//! **Forming** is conservative, as the fuse rules are: a chain is a run of
//! ops, each one this module lowers, each reading a value an earlier op of
//! the run computes, all under one guard and over rows of one width (a run
//! may cross a layer's end, as a layer's last residual add and the next
//! layer's input norm do); at most [`MAX_CHAIN`] ops, and at least two (a
//! lone op keeps its hand kernel). The run's ops need not be consecutive:
//! the ops between them run before it, and none reads what the run computes
//! or writes what it reads, so the region lands where the run's last op was,
//! in its layer, as a fuse rule's match does. Of the run from an op, the
//! longest part the backend serves (`Serves`) is the chain. Nothing else is searched,
//! so no unplanned combination forms.
//!
//! **Lowering** turns each op into the primitive math it states, in f32. A value
//! the run reads but does not compute is a parameter; a value it computes
//! that anything past the run may read (another op, an output, a merge, or
//! nothing at all, as the trace's last values) is a result, stored in its
//! own dtype. A value only the run reads never leaves the registers, but it
//! is rounded to its dtype where it is defined, as the ops it replaces
//! store it ([`Region::rounds`]): a trace value's dtype is a rounding point
//! the trace states, so fusing never changes what a chain lands. What one
//! op computes inside itself (a norm's sum of squares) stays f32.
//!
//! **Folding** ([`fold`]) replaces each chain's ops with one
//! `fused.region` op reading its parameters and landing its results, the
//! values only the chain read gone from the trace. No result lands over a
//! parameter, so the arena gives each its own plane: a row skeleton's threads
//! read their row whole before any writes it.
//!
//! Chains are formed and folded only under `compiler.synth_regions` (off by
//! default).

use std::collections::BTreeMap;

use poem_ir::{
    BinaryOp, Def, Dim, Dtype, Elemwise, Gather, Operands, Operation, ReduceAxis, ReduceOp,
    RopeForm, Trace, Turn, Ty, UnaryOp, ValueId,
};
use poem_loop::build::{self, Ops};
use poem_loop::{Binary, Elem, Op, Reduce, Region, Shape, Unary};

/// The most ops one chain holds.
pub const MAX_CHAIN: usize = 128;

/// `gelu`'s tanh form: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`.
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC: f32 = 0.044_715;

/// A chain of ops lowered to one region.
#[derive(Debug, Clone, PartialEq)]
pub struct Chain {
    /// The trace's ops the region replaces, in order; the ops between them
    /// run before the region, where its last op was.
    pub nodes: Vec<u32>,
    /// `ins[k]` is the region's parameter `k`.
    pub ins: Vec<In>,
    /// `outs[k]` is the region's result `k`.
    pub outs: Vec<Out>,
    pub region: Region,
}

/// A value a chain reads and how it is stored: the kernels' `In`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct In {
    pub value: ValueId,
    pub dtype: Dtype,
    /// One row every row reads (a norm's weight), not one a row.
    pub shared: bool,
    /// One element every row reads (a layer's scale, a weight of one
    /// element): a scalar parameter.
    pub one: bool,
    /// One element a row, its own (a position): a scalar parameter.
    pub each: bool,
    /// The ids its rows are picked by (a request lane's modulation, read by
    /// each of the lane's rows): another parameter, one element a row.
    pub by: Option<ValueId>,
    /// The first of its columns read (one half of a packed modulation).
    pub from: u32,
}

/// A value a chain writes, a row a row in its own dtype: the kernels' `Out`,
/// on its own plane, never over an input's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Out {
    pub value: ValueId,
    pub dtype: Dtype,
}

/// Whether a backend's row kernels serve a region, its parameters read and
/// its results written as the chain stores them (a region states no
/// storage). A chain it does not serve is never folded, so an engine never
/// meets a region it cannot launch.
pub type Serves<'a> = &'a dyn Fn(&Region, &[In], &[Out]) -> bool;

/// How far past a chain's first op its run is looked for.
pub(super) const REACH: u32 = 64;

/// Every chain of `trace` the row core schedules and `serves` takes, by its
/// first op; ops outside them run as they are.
#[must_use]
pub fn chains(trace: &Trace, serves: Serves<'_>) -> Vec<Chain> {
    let escapes = Escapes::of(trace);
    let mut search = Search {
        escapes: &escapes,
        serves,
        ties: Ties::of(trace),
        missed: std::collections::HashSet::new(),
        fits: std::collections::HashMap::new(),
    };
    let mut out = Vec::new();
    let count = u32::try_from(trace.nodes.len()).unwrap_or(u32::MAX);
    let mut taken = vec![false; trace.nodes.len()];
    // Never walk into nodes already claimed by an earlier Cover (e.g. a
    // `SynthAnchored` epilogue or multi-op pack rule), so chains terminate
    // cleanly at cover boundaries instead of being dropped by `touches_cover`.
    for c in &trace.covers {
        for j in c.span.start..c.span.end {
            if let Some(slot) = taken.get_mut(j as usize) {
                *slot = true;
            }
        }
    }
    // The last run no part of which is held: `held` is a function of the
    // part alone, so no part of a run within it is held either (a run one
    // op on from a run of width-one rows none serves, ninety ops long,
    // would try each of its parts again).
    let mut missed: Vec<u32> = Vec::new();
    let mut at = 0u32;
    while at < count {
        if taken[at as usize] {
            at += 1;
            continue;
        }
        let Some(row) = row_of(trace, at) else {
            at += 1;
            continue;
        };
        // The run from `at`: each op that joins it, up to the first op that
        // reads what it computes and does not join it.
        let mut run = vec![at];
        let first_guard = &trace.nodes[at as usize].guard;
        let window_lo = at.saturating_sub(REACH);
        let pull_producers = |seed: u32, run: &mut Vec<u32>| {
            let mut stack = vec![seed];
            let mut ins = Vec::new();
            while let Some(cur) = stack.pop() {
                ins.clear();
                trace.nodes[cur as usize].op.inputs(&mut ins);
                for &v in &ins {
                    if let Def::Op(src) = trace.values[v.0 as usize].def
                        && src >= window_lo
                        && src < seed
                        && !taken[src as usize]
                        && !run.contains(&src)
                        && run.len() + 1 < MAX_CHAIN
                        && trace.nodes[src as usize].guard == *first_guard
                        && (row_of(trace, src) == Some(row) || joins_narrow(trace, src, row))
                    {
                        run.push(src);
                        stack.push(src);
                    }
                }
            }
        };
        pull_producers(at, &mut run);
        run.sort_unstable();
        let mut next = at + 1;
        while next < count && next <= at + REACH && run.len() < MAX_CHAIN {
            if !taken[next as usize] && joins(trace, &run, next, row) {
                pull_producers(next, &mut run);
                run.push(next);
                run.sort_unstable();
            } else if reads_from(trace, &run, next) {
                break;
            }
            next += 1;
        }
        let within_missed = missed
            .iter()
            .position(|&n| n == run[0])
            .is_some_and(|from| missed[from..].starts_with(&run));
        let chain = if within_missed {
            None
        } else {
            let chain = held(trace, &run, &mut search);
            if chain.is_none() {
                missed.clone_from(&run);
            }
            chain
        };
        if let Some(chain) = chain {
            for &n in &chain.nodes {
                taken[n as usize] = true;
            }
            out.push(chain);
            // If `held` took a later sub-slice of `run` (leaving `at` untaken),
            // retry from `at` so the prefix is not skipped.
            if taken[at as usize] {
                at += 1;
            }
        } else {
            at += 1;
        }
    }
    // A run's chain may be a later part of it, and the next run's lie
    // before it: in trace order.
    out.sort_by_key(|chain| chain.nodes[0]);
    out
}

/// Whether a lone op has no dedicated hand kernel and should lower directly
/// onto the universal loop floor (1-op `Region`).
fn needs_loop_floor(trace: &Trace, node: u32) -> bool {
    match &trace.nodes[node as usize].op {
        Operation::Elemwise(Elemwise::Unary { op, .. }) => !matches!(
            op,
            UnaryOp::Silu | UnaryOp::Gelu { .. } | UnaryOp::Tanh | UnaryOp::Sqrt
        ),
        Operation::Elemwise(
            Elemwise::Select { .. }
            | Elemwise::Fill { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. },
        ) => true,
        Operation::Elemwise(Elemwise::Cast { x, y }) => dtype_of(trace, *x) != dtype_of(trace, *y),
        Operation::Elemwise(Elemwise::Binary { x, y, op, .. }) => {
            !matches!(
                op,
                BinaryOp::Add | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod
            ) || trace.values[x.0 as usize].ty != trace.values[y.0 as usize].ty
        }
        _ => false,
    }
}

/// The longest part of `run` (the latest of the longest, so a chain that
/// ends in a norm keeps it, as the rules' matches do) that is a chain the
/// backend serves: its ops lower, the ops between them keep their order,
/// the row core schedules its region and `serves` takes it.
fn held(trace: &Trace, run: &[u32], search: &mut Search<'_, '_>) -> Option<Chain> {
    let min_len = if run.iter().any(|&n| needs_loop_floor(trace, n)) {
        1
    } else {
        2
    };
    for len in (min_len..=run.len()).rev() {
        for from in (0..=run.len() - len).rev() {
            let part = &run[from..from + len];
            if part.len() == 1 && !needs_loop_floor(trace, part[0]) {
                continue;
            }
            if let Some(chain) = search.part(trace, part) {
                return Some(chain);
            }
        }
    }
    None
}

/// What one fold has learnt of the parts it tried: a part's chain is a
/// function of the part alone, and a region's fit of the region and its
/// planes alone, so neither is asked twice (runs from neighbouring ops
/// share most of their parts, and a program's layers repeat their regions).
struct Search<'a, 's> {
    escapes: &'a Escapes,
    serves: Serves<'s>,
    ties: Ties,
    /// The parts no chain is held of.
    missed: std::collections::HashSet<Vec<u32>>,
    /// Whether the row core schedules a region and `serves` takes it, by
    /// the region and its planes' forms.
    fits: std::collections::HashMap<String, bool>,
}

impl Search<'_, '_> {
    /// The chain `part` is, if it keeps its order, lowers, fits and lands
    /// apart.
    fn part(&mut self, trace: &Trace, part: &[u32]) -> Option<Chain> {
        if self.missed.contains(part) {
            return None;
        }
        let chain = keeps_order(trace, part)
            .then(|| lower(trace, part, self.escapes))
            .flatten()
            .filter(|chain| self.fits(chain) && lands_apart(&self.ties, chain));
        if chain.is_none() {
            self.missed.insert(part.to_vec());
        }
        chain
    }

    fn fits(&mut self, chain: &Chain) -> bool {
        let by = |v: Option<ValueId>| v.and_then(|v| chain.ins.iter().position(|i| i.value == v));
        let ins: Vec<_> = chain
            .ins
            .iter()
            .map(|i| {
                (
                    i.dtype,
                    i.shared,
                    i.one,
                    i.each,
                    by(i.by),
                    i.by.is_some(),
                    i.from,
                )
            })
            .collect();
        let outs: Vec<Dtype> = chain.outs.iter().map(|o| o.dtype).collect();
        let key = format!("{:?}|{ins:?}|{outs:?}", chain.region);
        if let Some(&fits) = self.fits.get(&key) {
            return fits;
        }
        let fits = poem_loop::schedule(&chain.region).is_ok()
            && (self.serves)(&chain.region, &chain.ins, &chain.outs);
        self.fits.insert(key, fits);
        fits
    }
}

/// Whether each value `chain` writes lands on a plane apart from every one
/// it reads, once it is one op: no result is a merge's arm (or tied in
/// place by an op past the chain) beside a value it reads, the plane the
/// merge's arms all land on. The ties the chain's own ops make in place
/// are its op's to break, each result a plane of its own.
fn lands_apart(ties: &Ties, chain: &Chain) -> bool {
    ties.apart(&chain.nodes, &chain.ins, &chain.outs)
}

/// [`lands_apart`] of the values `ins` and `outs` an op replacing `nodes`
/// reads and writes.
pub(super) fn lands_apart_of(trace: &Trace, nodes: &[u32], ins: &[In], outs: &[Out]) -> bool {
    Ties::of(trace).apart(nodes, ins, outs)
}

/// The planes a trace's values share: each merge with its arms, and each
/// value an op writes in place with the one it overwrites. Built once a
/// trace, for every chain asked of it.
struct Ties {
    /// Each value's merge root: the merges and their arms, tied.
    merged: Vec<u32>,
    /// Each op's in-place writes, `(op, written, overwritten)`.
    in_place: Vec<(u32, ValueId, ValueId)>,
}

impl Ties {
    fn of(trace: &Trace) -> Ties {
        let mut merged: Vec<u32> =
            (0..u32::try_from(trace.values.len()).unwrap_or(u32::MAX)).collect();
        for (at, decl) in (0u32..).zip(&trace.values) {
            if let Def::Merge(arms) = &decl.def {
                for (arm, _) in arms {
                    let (a, b) = (find(&mut merged, at), find(&mut merged, arm.0));
                    merged[a as usize] = b;
                }
            }
        }
        for v in 0..merged.len() {
            let root = find(&mut merged, v as u32);
            merged[v] = root;
        }
        let mut in_place = Vec::new();
        let mut pairs = Vec::new();
        for (at, node) in (0u32..).zip(&trace.nodes) {
            pairs.clear();
            node.op.aliases(&mut pairs);
            in_place.extend(pairs.iter().map(|&(out, over)| (at, out, over)));
        }
        Ties { merged, in_place }
    }

    /// Whether no value of `outs` shares a plane with one of `ins` once the
    /// ops `nodes` are one op (their own in-place writes broken).
    fn apart(&self, nodes: &[u32], ins: &[In], outs: &[Out]) -> bool {
        // The in-place ties of the ops past `nodes`, over the merge roots.
        let mut tied: BTreeMap<u32, u32> = BTreeMap::new();
        fn root(tied: &BTreeMap<u32, u32>, mut v: u32) -> u32 {
            while let Some(&up) = tied.get(&v) {
                v = up;
            }
            v
        }
        for &(at, out, over) in &self.in_place {
            if nodes.contains(&at) {
                continue;
            }
            let a = root(&tied, self.merged[out.0 as usize]);
            let b = root(&tied, self.merged[over.0 as usize]);
            if a != b {
                tied.insert(a, b);
            }
        }
        let plane = |v: ValueId| root(&tied, self.merged[v.0 as usize]);
        outs.iter().all(|out| {
            ins.iter()
                .all(|input| plane(out.value) != plane(input.value))
        })
    }
}

fn find(tied: &mut [u32], mut v: u32) -> u32 {
    while tied[v as usize] != v {
        tied[v as usize] = tied[tied[v as usize] as usize];
        v = tied[v as usize];
    }
    v
}

/// Whether `node` reads a value an op of `run` computes.
pub(super) fn reads_from(trace: &Trace, run: &[u32], node: u32) -> bool {
    let mut ins = Vec::new();
    trace.nodes[node as usize].op.inputs(&mut ins);
    ins.iter().any(|&v| {
        through_merges(
            trace,
            v,
            &mut |v| matches!(trace.values[v.0 as usize].def, Def::Op(by) if run.contains(&by)),
        )
    })
}

/// Whether `v`, or an arm of the merge `v` is (an arm's arms, on), is one
/// `of` names: a merge's reader reads every arm of it.
fn through_merges(trace: &Trace, v: ValueId, of: &mut impl FnMut(ValueId) -> bool) -> bool {
    if of(v) {
        return true;
    }
    match &trace.values[v.0 as usize].def {
        Def::Merge(arms) => arms.iter().any(|&(arm, _)| through_merges(trace, arm, of)),
        _ => false,
    }
}

/// Whether the ops between the first and the last of `run` keep their
/// order once the run lands where its last op was: none reads what the run
/// computes or a cache it reads, and none writes in place what it reads.
pub(super) fn keeps_order(trace: &Trace, run: &[u32]) -> bool {
    let (Some(&first), Some(&last)) = (run.first(), run.last()) else {
        return false;
    };
    let mut read = Vec::new();
    let mut written = Vec::new();
    for &n in run {
        let op = &trace.nodes[n as usize].op;
        op.inputs(&mut read);
        op.outputs(&mut written);
    }
    let caches: Vec<ValueId> = read
        .iter()
        .copied()
        .filter(|v| matches!(trace.values[v.0 as usize].def, Def::Cache(_)))
        .collect();
    let (mut ids, mut aliases) = (Vec::new(), Vec::new());
    (first + 1..last).filter(|n| !run.contains(n)).all(|n| {
        let op = &trace.nodes[n as usize].op;
        ids.clear();
        op.inputs(&mut ids);
        aliases.clear();
        op.aliases(&mut aliases);
        ids.iter().all(|&v| {
            !through_merges(trace, v, &mut |v| written.contains(&v)) && !caches.contains(&v)
        }) && aliases.iter().all(|(_, into)| !read.contains(into))
    })
}

/// The rows a lowerable op runs over: their leading dim and width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rows {
    pub(super) dim: Dim,
    pub(super) width: u64,
}

/// The rows `node` runs over, if this module lowers it: every value it
/// reads or writes is a row of one width (or a weight that wide).
pub(super) fn row_of(trace: &Trace, node: u32) -> Option<Rows> {
    row_of_with(trace, node, false)
}

/// [`row_of`], `explicit`: also over the ops only a named run lowers ([`lower_run`]).
fn row_of_with(trace: &Trace, node: u32, explicit: bool) -> Option<Rows> {
    let op = &trace.nodes[node as usize].op;
    if !lowers(op) && !(explicit && lowers_explicitly(op)) {
        return None;
    }
    // The rows are its outputs'; an input may be rows of another axis (a
    // readout's rows read beside the tokens'), row k read for row k, as
    // the op's own kernel reads it.
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    op.inputs(&mut ins);
    op.outputs(&mut outs);
    // what the op reads of a row by id or from a column on is a row's part
    // of another plane, its width that plane's
    let parted = reads_with(op, 0, explicit)
        .into_iter()
        .filter(|read| read.by.is_some() || read.from > 0 || read.half || read.elem)
        .map(|read| read.value)
        .collect::<Vec<_>>();
    ins.retain(|v| !parted.contains(v));
    // (a fill of one column: its `like` gives its rows alone, not its width)
    if matches!(op, Operation::Elemwise(Elemwise::Fill { width: 1, .. })) {
        ins.clear();
    }
    let mut rows: Option<Rows> = None;
    let mut width: Option<u64> = None;
    let is_reduce = matches!(op, Operation::Elemwise(Elemwise::Reduce { .. }));
    for (v, output) in ins
        .into_iter()
        .map(|v| (v, false))
        .chain(outs.into_iter().map(|v| (v, true)))
    {
        if is_reduce && output {
            continue;
        }
        let (dim, w) = match form(trace, v)? {
            Form::Rows { dim, width } => (Some(dim), width),
            // a head's weight or 1D broadcast intermediate, every head reading
            // it, is narrower than the row; only inputs may be Shared/One/Table
            // because a SynthRegion's outputs are always `Out::Rows`.
            Form::Shared { .. } | Form::One | Form::Table { .. } if !output => continue,
            Form::Shared { .. } | Form::One | Form::Table { .. } => return None,
            Form::Each => continue,
        };
        if width.is_some_and(|held| held != w) {
            return None;
        }
        width = Some(w);
        if let Some(dim) = dim
            && (output || rows.is_none())
        {
            match rows {
                Some(held) if output && held.dim != dim => return None,
                _ => rows = Some(Rows { dim, width: w }),
            }
        }
    }
    // (an op of one value a row alone, a score head's: rows one wide)
    if rows.is_none() && width.is_none() {
        let mut outs = Vec::new();
        op.outputs(&mut outs);
        let each = |v: &ValueId| match &trace.values[v.0 as usize].ty {
            Ty::Tensor { shape, .. } => match shape.as_slice() {
                [dim] | [dim, Dim::Const(1)] if !matches!(dim, Dim::Const(_)) => Some(*dim),
                _ => None,
            },
            Ty::Struct(_) => None,
        };
        // (not the positions' own scalars, a position's temperature: its readers' each-row
        // scalars, read where they are)
        if !is_reduce
            && !outs.is_empty()
            && outs
                .iter()
                .all(|v| matches!(form(trace, *v), Some(Form::Each)))
            && ins_of(op)
                .iter()
                .all(|v| matches!(form(trace, *v), Some(Form::Each | Form::One)))
            && !ins_of(op).iter().any(|v| of_runtime(trace, *v, 64))
            && let Some(dim) = each(&outs[0])
        {
            return Some(Rows { dim, width: 1 });
        }
    }
    // A weight is the row's width, or one head's of it.
    let held = rows?;
    for v in ins_of(op) {
        if let Some(Form::Shared { width }) = form(trace, v)
            && (width == 0 || held.width % width != 0)
        {
            return None;
        }
    }
    Some(held)
}

fn ins_of(op: &Operation) -> Vec<ValueId> {
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    ins
}

/// One value an op reads, and how: as its own rows, or by id (`by`, one
/// element a row) and from a column on; `half`, a part of a wider row;
/// `elem`, its row's element `from` alone (one of a row's positions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Read {
    pub(super) value: ValueId,
    pub(super) by: Option<ValueId>,
    pub(super) from: u32,
    pub(super) half: bool,
    pub(super) elem: bool,
}

impl Read {
    const fn plain(value: ValueId) -> Self {
        Read {
            value,
            by: None,
            from: 0,
            half: false,
            elem: false,
        }
    }
}

/// What `op` reads, over rows of `width`: each input as its own rows, but a
/// modulation's vectors (scale, then shift, of a row twice as wide) and a
/// residual's gate, each its row's or picked by the row's lane.
pub(super) fn reads_of(op: &Operation, _width: u32) -> Vec<Read> {
    let parted = |value: ValueId, by: Option<ValueId>, from: u32| Read {
        value,
        by,
        from,
        half: true,
        elem: false,
    };
    match op {
        Operation::Gather(Gather::Embed { ids, table, .. }) => {
            vec![parted(*table, Some(*ids), 0), Read::plain(*ids)]
        }
        Operation::Gather(Gather::Slice { x, offset, .. }) => {
            vec![parted(*x, None, *offset)]
        }
        // a rotation over position axes: each axis's position, one element a row
        Operation::Elemwise(Elemwise::RopeAxes {
            x, positions, dims, ..
        }) => {
            let mut reads = vec![Read::plain(*x)];
            for (axis, _) in (0u32..).zip(dims).filter(|(_, d)| **d > 0) {
                reads.push(Read {
                    value: *positions,
                    by: None,
                    from: axis,
                    half: false,
                    elem: true,
                });
            }
            reads
        }
        // interleaved multimodal M-RoPE: three per-row `(t, h, w)` position axes
        Operation::Elemwise(Elemwise::Rope {
            q,
            k,
            positions,
            turn:
                Turn::Mrope {
                    form: poem_ir::MropeForm::Interleaved,
                    ..
                },
            ..
        }) => {
            let mut reads = vec![Read::plain(*q)];
            if let Some(k) = k {
                reads.push(Read::plain(*k));
            }
            for axis in 0..3u32 {
                reads.push(Read {
                    value: *positions,
                    by: None,
                    from: axis,
                    half: false,
                    elem: true,
                });
            }
            reads
        }
        Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. }) => Vec::new(),
        _ => ins_of(op).into_iter().map(Read::plain).collect(),
    }
}

/// [`reads_of`], and, for a named run, a gated MLP's packed `[gate | up]` row read as its
/// two halves.
fn reads_with(op: &Operation, width: u32, explicit: bool) -> Vec<Read> {
    match op {
        Operation::Gather(Gather::SplitCols { x, widths, outs })
            if explicit && outs.len() == 2 && widths.len() == 2 =>
        {
            [0, widths[0]]
                .map(|from| Read {
                    value: *x,
                    by: None,
                    from,
                    half: true,
                    elem: false,
                })
                .to_vec()
        }
        _ => reads_of(op, width),
    }
}

/// Whether `node` is a scalar-shaped (`[rows, 1]`) or head-shaped op that
/// operates purely on values computed inside a wider row chain (e.g. the
/// `ss -> ms -> rsqrt` scalar spine of a pure-math norm).
pub(super) fn joins_narrow(trace: &Trace, node: u32, row: Rows) -> bool {
    let op = &trace.nodes[node as usize].op;
    if !lowers(op) {
        return false;
    }
    let each_same_dim = |v: ValueId| -> bool {
        matches!(
            &trace.values[v.0 as usize].ty,
            Ty::Tensor { shape, .. } if shape.first() == Some(&row.dim)
        )
    };
    let mut outs = Vec::new();
    op.outputs(&mut outs);
    if outs.is_empty() {
        return false;
    }
    let outs_ok = outs.iter().all(|&v| match form(trace, v) {
        Some(Form::Each) => each_same_dim(v),
        Some(Form::Rows { dim, width }) => {
            dim == row.dim && width > 0 && row.width.is_multiple_of(width)
        }
        _ => false,
    });
    if !outs_ok {
        return false;
    }
    // Never pull a row-reduction over a DIFFERENT width into a wider chain
    // (a width-128 `Reduce(Row)` output is `Form::Each`, which must never
    // execute inside a width-4096 region!).
    if let Operation::Elemwise(Elemwise::Reduce {
        x,
        axis: ReduceAxis::Row,
        ..
    }) = op
    {
        return matches!(
            form(trace, *x),
            Some(Form::Rows { dim, width }) if dim == row.dim && width == row.width
        );
    }
    if matches!(
        op,
        Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
    ) {
        return true;
    }
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    ins.iter().all(|&v| match form(trace, v) {
        Some(Form::Each) => each_same_dim(v),
        Some(Form::One) => true,
        Some(Form::Shared { width }) => width > 0 && row.width.is_multiple_of(width),
        Some(Form::Rows { dim, width }) => {
            dim == row.dim && width > 0 && row.width.is_multiple_of(width)
        }
        _ => false,
    })
}

/// Whether `node` is a pure generator (`Fill` / `Iota`) whose `like` input is
/// already referenced or computed by `run`, so it can ride inside the chain
/// as an inline `Op::Const` / `Op::Column` with zero extra memory traffic.
/// Whether `v` is made from the tokens' positions (a resident each-row scalar the column roots
/// take, no row a root holds), through ops of one value a row, within `depth` ops.
fn of_runtime(trace: &Trace, v: ValueId, depth: u32) -> bool {
    match trace.values.get(v.0 as usize).map(|d| &d.def) {
        Some(Def::Input(poem_ir::RuntimeInput::Positions)) => true,
        Some(Def::Input(_)) => false,
        // (a pattern's hole is an op past its trace's nodes: no positions it can see)
        Some(Def::Op(n)) if depth > 0 => {
            let Some(node) = trace.nodes.get(*n as usize) else {
                return false;
            };
            let mut ins = Vec::new();
            node.op.inputs(&mut ins);
            ins.iter().any(|&i| {
                matches!(form(trace, i), Some(Form::Each)) && of_runtime(trace, i, depth - 1)
            })
        }
        _ => false,
    }
}

fn joins_generator(trace: &Trace, run: &[u32], node: u32) -> bool {
    let like = match &trace.nodes[node as usize].op {
        // (a fill of one column: a constant each row, whatever it is shaped like)
        Operation::Elemwise(Elemwise::Fill { width: 1, y, .. })
            if matches!(form(trace, *y), Some(Form::Each)) =>
        {
            return true;
        }
        Operation::Elemwise(Elemwise::Fill { like, .. } | Elemwise::Iota { like, .. }) => *like,
        _ => return false,
    };
    let mut ids = Vec::new();
    for &n in run {
        ids.clear();
        trace.nodes[n as usize].op.inputs(&mut ids);
        trace.nodes[n as usize].op.outputs(&mut ids);
        if ids.contains(&like) {
            return true;
        }
    }
    false
}

/// Whether `node` extends the run `run` over `row`: it lowers over the same
/// rows, under the run's guard, and reads what the run computes. Its layer
/// may be the next one's: a layer's last residual add and the next layer's
/// input norm are one chain, as they are one fused op by a rule.
fn joins(trace: &Trace, run: &[u32], node: u32, row: Rows) -> bool {
    if row_of(trace, node) != Some(row) && !joins_narrow(trace, node, row) {
        return false;
    }
    let first = &trace.nodes[run[0] as usize];
    let next = &trace.nodes[node as usize];
    next.guard == first.guard && (reads_from(trace, run, node) || joins_generator(trace, run, node))
}

/// How a value a chain touches is laid out.
pub(super) enum Form {
    /// One row of `width` a row of `dim`.
    Rows { dim: Dim, width: u64 },
    /// One row of `width` every row reads: a weight (the row's width, or
    /// one head's, every head reading it).
    Shared { width: u64 },
    /// One element every row reads: a weight of one element.
    One,
    /// One element a row, its own: a position.
    Each,
    /// A weight's rows of `width`, each read where an id picks it (an
    /// embedding's table).
    Table { width: u64 },
}

pub(super) fn axes_of(trace: &Trace, v: ValueId) -> Option<u32> {
    let decl = &trace.values[v.0 as usize];
    let Ty::Tensor { shape, dtype } = &decl.ty else {
        return None;
    };
    if matches!(decl.def, Def::Weight(_)) || !matches!(dtype, Dtype::I32 | Dtype::Bf16 | Dtype::F32)
    {
        return None;
    }
    match shape.as_slice() {
        [dim, Dim::Const(n)] if !matches!(dim, Dim::Const(_)) && *n > 0 => u32::try_from(*n).ok(),
        _ => None,
    }
}

pub(super) fn form(trace: &Trace, v: ValueId) -> Option<Form> {
    let decl = &trace.values[v.0 as usize];
    let Ty::Tensor { shape, dtype } = &decl.ty else {
        return None;
    };
    let stored = match decl.def {
        Def::Weight(i) => trace.params[i as usize].dtype,
        _ => *dtype,
    };
    let rowed = |dim: &Dim| !matches!(dim, Dim::Const(_));
    let each = match shape.as_slice() {
        [dim] | [dim, Dim::Const(1)] => rowed(dim) && !matches!(decl.def, Def::Weight(_)),
        _ => false,
    };
    if each && matches!(stored, Dtype::Bf16 | Dtype::F32 | Dtype::I32) {
        return Some(Form::Each);
    }
    if !matches!(stored, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
        return None;
    }
    match (shape.as_slice(), &decl.def) {
        ([Dim::Const(1)], _) => Some(Form::One),
        ([Dim::Const(width)], _) => Some(Form::Shared { width: *width }),
        (_, Def::Weight(_)) => decl
            .ty
            .table_shape()
            .map(|(_, width)| Form::Table { width }),
        // (a `[1, D]` value an op computes, a weight row cast to f32, has no
        // form: an op reading it has no row, and a run breaks there,
        // stranding a row sum before it, Kimi-K3's blend norms')
        _ => decl
            .ty
            .row_shape()
            .map(|(dim, width)| Form::Rows { dim, width }),
    }
}

pub(super) fn dtype_of(trace: &Trace, v: ValueId) -> Dtype {
    let decl = &trace.values[v.0 as usize];
    match (&decl.def, &decl.ty) {
        (Def::Weight(i), _) => trace.params[*i as usize].dtype,
        (_, Ty::Tensor { dtype, .. }) => *dtype,
        (_, Ty::Struct(_)) => unreachable!("a chain's values are tensors"),
    }
}

/// Whether this module lowers `op` (its rows aside).
fn lowers(op: &Operation) -> bool {
    match op {
        Operation::Elemwise(e) => match e {
            Elemwise::Binary { .. } => true,
            // a rotation of q alone at the frequencies it states (`Last`'s
            // ramped by YaRN where given)
            Elemwise::Rope {
                k: None,
                freqs: None,
                turn,
                ..
            } => matches!(turn, Turn::Partial { .. } | Turn::Last { .. }),
            Elemwise::Unary { .. }
            | Elemwise::Select { .. }
            | Elemwise::Fill { .. }
            | Elemwise::Cast { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. } => true,
            Elemwise::Reduce { axis, .. } => matches!(axis, ReduceAxis::Row | ReduceAxis::Head(_)),
            _ => false,
        },
        // an embedding's rows, read by token id (a dense table, no weights
        // or scales on its rows), and one layer's row of a stacked plane
        Operation::Gather(Gather::Embed {
            weights: None,
            scales: None,
            concat: false,
            ..
        })
        | Operation::Gather(Gather::Slice { .. }) => true,
        _ => false,
    }
}

/// Whether this module lowers `op` when a run names it though no chain forms over it:
/// axial rotations, a packed `[gate | up]` activation, a VAE latent's standardisation.
fn lowers_explicitly(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Elemwise(Elemwise::RopeAxes {
            form: RopeForm::Interleaved | RopeForm::Split | RopeForm::Neox | RopeForm::SplitLadder,
            ..
        }) | Operation::Elemwise(Elemwise::Rope {
            turn: Turn::Full { .. } | Turn::Partial { .. } | Turn::Last { .. } | Turn::Yarn { .. },
            ..
        })
    ) || matches!(op, Operation::Gather(Gather::SplitCols { outs, .. }) if outs.len() == 2)
}

/// The rotation `turn` states of `head_dim`-wide heads of a row of `width`
/// at `theta`, as poem-loop's builder turns it; `None` for a turn it does not.
pub(super) fn rotation(width: u32, head_dim: u32, theta: f32, turn: &Turn) -> Option<build::Turn> {
    if head_dim == 0 || !width.is_multiple_of(head_dim) {
        return None;
    }
    let mut mscale = None;
    let (pairs, inverse, ramp) = match *turn {
        // every pair at YaRN's stretched frequencies (`theta^(-2d /
        // head_dim)` ramped), cos and sin times the attention factor, as the
        // hand YaRN turn lands it
        Turn::Yarn {
            yarn,
            attention_factor,
            interleaved,
        } if head_dim.is_multiple_of(2) && yarn.original_max_position > 0 => {
            let (low, high) = ramp_bounds(
                i32::try_from(head_dim).ok()?,
                theta,
                yarn.beta_fast,
                yarn.beta_slow,
                i32::try_from(yarn.original_max_position).ok()?,
            );
            mscale = Some(attention_factor);
            (
                build::Pairs::Tail {
                    rotary: head_dim,
                    interleaved,
                },
                false,
                Some(build::Ramp {
                    factor: yarn.factor,
                    low,
                    high,
                }),
            )
        }
        // every pair: the halves `i`, `i + head_dim / 2` at `theta^(-i /
        // (head_dim / 2))`, or `2i`, `2i + 1` at `theta^(-2i / head_dim)`
        Turn::Full { interleaved } if head_dim.is_multiple_of(2) => (
            if interleaved {
                build::Pairs::Tail {
                    rotary: head_dim,
                    interleaved: true,
                }
            } else {
                build::Pairs::Halves {
                    rotary: head_dim,
                    span: head_dim / 2,
                }
            },
            false,
            None,
        ),
        Turn::Partial { rotary_dim, span } => {
            if rotary_dim % 2 != 0 || span < rotary_dim / 2 || span + rotary_dim / 2 > head_dim {
                return None;
            }
            (
                build::Pairs::Halves {
                    rotary: rotary_dim,
                    span,
                },
                false,
                None,
            )
        }
        Turn::Last {
            rotary_dim,
            interleaved,
            inverse,
            yarn,
        } => {
            if rotary_dim % 2 != 0 || rotary_dim == 0 || rotary_dim > head_dim {
                return None;
            }
            // The kernels ramp only a stretched rotation.
            let ramp = match yarn {
                Some(y) if y.factor > 1.0 => {
                    if y.original_max_position == 0 {
                        return None;
                    }
                    let (low, high) = ramp_bounds(
                        i32::try_from(rotary_dim).ok()?,
                        theta,
                        y.beta_fast,
                        y.beta_slow,
                        i32::try_from(y.original_max_position).ok()?,
                    );
                    Some(build::Ramp {
                        factor: y.factor,
                        low,
                        high,
                    })
                }
                _ => None,
            };
            (
                build::Pairs::Tail {
                    rotary: rotary_dim,
                    interleaved,
                },
                inverse,
                ramp,
            )
        }
        Turn::Mrope {
            form: poem_ir::MropeForm::Interleaved,
            rotary_dim,
            ..
        } if rotary_dim > 0 && rotary_dim.is_multiple_of(2) && rotary_dim <= head_dim => (
            build::Pairs::Halves {
                rotary: rotary_dim,
                span: rotary_dim / 2,
            },
            false,
            None,
        ),
        _ => return None,
    };
    Some(build::Turn {
        head_dim,
        pairs,
        theta,
        inverse,
        ramp,
        mscale,
    })
}

/// The dims YaRN's ramp runs between, as kernels-cuda's `ramp_bounds`
/// works them out (the same f32 arithmetic, so the same bounds).
#[allow(clippy::cast_precision_loss)]
fn ramp_bounds(
    head_dim: i32,
    theta: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_max_position: i32,
) -> (f32, f32) {
    const TWO_PI: f32 = core::f32::consts::TAU;
    let ln_theta = theta.ln();
    let corr_dim = |rot: f32| -> f32 {
        head_dim as f32 * (original_max_position as f32 / (rot * TWO_PI)).ln() / (2.0 * ln_theta)
    };
    let mut low_dim = corr_dim(beta_fast).floor();
    let mut high_dim = corr_dim(beta_slow).ceil();
    if low_dim < 0.0 {
        low_dim = 0.0;
    }
    let max_pair = (head_dim / 2) as f32 - 1.0;
    if high_dim > max_pair {
        high_dim = max_pair;
    }
    if high_dim < low_dim {
        high_dim = low_dim;
    }
    (low_dim, high_dim)
}

/// Who may read each value past a chain: another op, an output or a merge.
pub struct Escapes {
    readers: Vec<Vec<u32>>,
    held: Vec<bool>,
}

impl Escapes {
    #[must_use]
    pub fn of(trace: &Trace) -> Escapes {
        let mut readers = vec![Vec::new(); trace.values.len()];
        let mut held = vec![false; trace.values.len()];
        let mut ins = Vec::new();
        for (at, node) in (0u32..).zip(&trace.nodes) {
            ins.clear();
            node.op.inputs(&mut ins);
            if let Some(extra) = poem_ir::cover::implicit_runtime_input(trace, &node.op) {
                ins.push(extra);
            }
            for v in &ins {
                readers[v.0 as usize].push(at);
            }
        }
        for output in &trace.outputs {
            for v in output.values() {
                held[v.0 as usize] = true;
            }
        }
        // Match `search::Uses::of`: a `Def::Merge` holds its arms only where
        // something reads the merge (a node, a trace output, or another live
        // merge), so dead desugared merges do not shatter elementwise chains.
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
        Escapes { readers, held }
    }

    /// Whether `v`, computed inside `run`, may be read past it. A value
    /// nothing reads is the trace's to keep, so it leaves too.
    pub(super) fn leaves(&self, v: ValueId, run: &[u32]) -> bool {
        let readers = &self.readers[v.0 as usize];
        self.held[v.0 as usize] || readers.is_empty() || readers.iter().any(|r| !run.contains(r))
    }
}

/// The region `run` lowers to, or `None` where an op of it does not lower.
/// A spatial target's root phase lowers its ops this way; the run need not be one a chain
/// forms.
#[must_use]
pub fn lower_run(trace: &Trace, run: &[u32]) -> Option<Chain> {
    lower_with(trace, run, &Escapes::of(trace), true)
}

/// [`lower_run`]'s regions for `run`: where q and k turn together at different widths (GQA),
/// a region a side at the same positions; otherwise the run's one region. `None` where it
/// does not lower.
#[must_use]
pub fn lower_run_parts(trace: &Trace, run: &[u32]) -> Option<Vec<Chain>> {
    lower_run_parts_in(trace, run, &Escapes::of(trace), &mut None)
}

/// [`lower_run_parts`] with `trace`'s [`Escapes`] and a scratch copy of it (made at its first
/// GQA pair, kept for the next: each side lowers over it with its one rotation in place) held by
/// a caller that lowers many runs of one trace.
#[must_use]
pub fn lower_run_parts_in(
    trace: &Trace,
    run: &[u32],
    escapes: &Escapes,
    scratch: &mut Option<Trace>,
) -> Option<Vec<Chain>> {
    let width = |v: ValueId| match form(trace, v) {
        Some(Form::Rows { width, .. }) => Some(width),
        _ => None,
    };
    let pair = run.iter().position(|&n| {
        matches!(&trace.nodes[n as usize].op,
            Operation::Elemwise(Elemwise::Rope { q, k: Some(k), .. }) if width(*q) != width(*k))
    });
    let Some(at) = pair else {
        return lower_with(trace, run, escapes, true).map(|c| vec![c]);
    };
    let node = run[at];
    let Operation::Elemwise(Elemwise::Rope {
        q,
        k: Some(k),
        positions,
        head_dim,
        theta,
        turn,
        freqs,
        q_out,
        k_out: Some(k_out),
    }) = trace.nodes[node as usize].op.clone()
    else {
        return None;
    };
    // each side's nodes: what makes its rotated input (transitively), then what reads its output;
    // a node of neither side does not lower here
    let lineage = |root: ValueId, out: ValueId| -> Vec<u32> {
        let mut want = vec![root];
        let mut mine = Vec::new();
        for &n in run[..at].iter().rev() {
            let outs = outs_of(&trace.nodes[n as usize].op);
            if outs.iter().any(|o| want.contains(o)) {
                want.extend(ins_of(&trace.nodes[n as usize].op));
                mine.push(n);
            }
        }
        mine.reverse();
        mine.push(node);
        let mut have = vec![out];
        for &n in &run[at + 1..] {
            let op = &trace.nodes[n as usize].op;
            if ins_of(op).iter().any(|i| have.contains(i)) {
                have.extend(outs_of(op));
                mine.push(n);
            }
        }
        mine
    };
    let (qs, ks) = (lineage(q, q_out), lineage(k, k_out));
    if run
        .iter()
        .any(|n| *n != node && qs.contains(n) && ks.contains(n))
    {
        return None;
    }
    // (what is of neither side, a v's own norm beside them: a region of its own)
    let rest: Vec<u32> = run
        .iter()
        .copied()
        .filter(|n| *n != node && !qs.contains(n) && !ks.contains(n))
        .collect();
    let mut half = |x: ValueId, out: ValueId, nodes: &[u32]| -> Option<Chain> {
        let t = scratch.get_or_insert_with(|| trace.clone());
        let own = Operation::Elemwise(Elemwise::Rope {
            q: x,
            k: None,
            positions,
            head_dim,
            theta,
            turn,
            freqs: freqs.clone(),
            q_out: out,
            k_out: None,
        });
        let was = std::mem::replace(&mut t.nodes[node as usize].op, own);
        let c = lower_with(t, nodes, escapes, true);
        t.nodes[node as usize].op = was;
        c
    };
    let mut out = Vec::new();
    if !rest.is_empty() {
        out.push(lower_with(trace, &rest, escapes, true)?);
    }
    out.push(half(q, q_out, &qs)?);
    out.push(half(k, k_out, &ks)?);
    Some(out)
}

fn outs_of(op: &Operation) -> Vec<ValueId> {
    let mut outs = Vec::new();
    op.outputs(&mut outs);
    outs
}

fn lower(trace: &Trace, run: &[u32], escapes: &Escapes) -> Option<Chain> {
    lower_with(trace, run, escapes, false)
}

fn lower_with(trace: &Trace, run: &[u32], escapes: &Escapes, explicit: bool) -> Option<Chain> {
    // An embedding's table holds its whole vocabulary, so an id past it
    // picks row 0 in the skeleton as in the gather (a table cut by its rows
    // gathers each rank's share).
    for &node in run {
        if let Operation::Gather(Gather::Embed { table, vocab, .. }) =
            &trace.nodes[node as usize].op
            && !matches!(&trace.values[table.0 as usize].ty,
                Ty::Tensor { shape, .. } if matches!(shape.as_slice(), [Dim::Const(rows), _] if *rows == u64::from(*vocab)))
        {
            return None;
        }
    }
    // q and k turned together are rows of one width ([`lower_run_parts`] cuts them apart)
    for &node in run {
        if let Operation::Elemwise(Elemwise::Rope { q, k: Some(k), .. }) =
            &trace.nodes[node as usize].op
            && !matches!((form(trace, *q), form(trace, *k)),
                (Some(Form::Rows { width: a, .. }), Some(Form::Rows { width: b, .. })) if a == b)
        {
            return None;
        }
    }
    let row = run.iter().find_map(|&n| row_of_with(trace, n, explicit))?;
    let row_width = u32::try_from(row.width).ok()?;
    // The region's row: a head, where every op is a head's alone (each
    // row cut into its heads, each the kernel's row), else the row.
    let width = part(trace, run, row_width).unwrap_or(row_width);

    // Parameters: what the run reads and does not compute, in first-read
    // order.
    let mut computed: Vec<ValueId> = Vec::new();
    let mut ins: Vec<In> = Vec::new();
    // What an op of the run reads as a part of a wider row (a modulation's
    // half, a lane's gate), read off the same pass.
    let mut parted: Vec<ValueId> = Vec::new();
    let mut ids = Vec::new();
    for &node in run {
        let op = &trace.nodes[node as usize].op;
        for read in reads_with(op, width, explicit) {
            let v = read.value;
            if (read.half || read.elem) && !parted.contains(&v) {
                parted.push(v);
            }
            let held = ins
                .iter()
                .any(|held| held.value == v && held.by == read.by && held.from == read.from);
            if computed.contains(&v) || held {
                continue;
            }
            let form = form(trace, v)?;
            if read.half {
                // a row's part of a plane of rows (its own, or a lane's, or
                // a table's row an id picks)
                let (Form::Rows { width: whole, .. } | Form::Table { width: whole }) = form else {
                    return None;
                };
                if matches!(form, Form::Table { .. }) && read.by.is_none() {
                    return None;
                }
                if u64::from(read.from) + u64::from(width) > whole {
                    return None;
                }
            } else if !read.elem
                && let Form::Rows { width: w, .. } = form
                && w != row.width
            {
                // A plain `Shape::Row` input must match the region's row width;
                // cross-width per-head broadcasts (e.g. `128 -> 16384` in
                // `gate_sigmoid_mul_heads`) cannot be read as a full-width row.
                return None;
            }
            // (a table read whole: one row every row reads, AttnRes's
            // projection, or a `[G, D]` gain, its rows one after another)
            let whole =
                matches!(form, Form::Table { .. }) && read.by.is_none() && !read.half && !read.elem;
            if whole && !whole_table(trace, v).is_some_and(|n| u64::from(width) % n == 0) {
                return None;
            }
            ins.push(In {
                value: v,
                dtype: dtype_of(trace, v),
                shared: matches!(form, Form::Shared { .. }) || whole,
                one: matches!(form, Form::One),
                each: (matches!(form, Form::Each) && !read.half) || read.elem,
                by: read.by,
                from: read.from,
            });
        }
        ids.clear();
        op.outputs(&mut ids);
        computed.extend_from_slice(&ids);
    }

    // Every gathered input's index (`input.by`) must be an external `each`
    // parameter of this chain so `RegionRead.by` can bind its plane; an index
    // computed inside the chain has no external plane to gather from.
    for input in &ins {
        if let Some(by) = input.by
            && !ins.iter().any(|held| held.value == by && held.each)
        {
            return None;
        }
    }

    let mut b = Builder::new(u32::try_from(ins.len()).ok()?, width);
    for (k, input) in (0u32..).zip(&ins) {
        if input.by.is_some() || input.from > 0 || parted.contains(&input.value) {
            b.parts.insert((input.value, input.from), k);
        } else {
            b.of.insert(input.value, k);
        }
    }
    for &node in run {
        b.node(trace, &trace.nodes[node as usize].op)?;
    }

    let outs: Vec<Out> = computed
        .iter()
        .filter(|&&v| escapes.leaves(v, run))
        .map(|&v| Out {
            value: v,
            dtype: dtype_of(trace, v),
        })
        .collect();
    // Every escaping output must be a full-width row plane (a scalar or
    // head-narrow result cannot be written through a full-width `Out::Rows`).
    // (rows one wide: a value a row is that row whole)
    let ones = row.width == 1;
    if outs.iter().any(|out| {
        !matches!(
            form(trace, out.value),
            Some(Form::Rows { width: w, .. }) if w == row.width
        ) && !(ones && matches!(form(trace, out.value), Some(Form::Each)))
    }) {
        return None;
    }
    let results = outs
        .iter()
        .map(|out| b.of.get(&out.value).copied())
        .collect::<Option<Vec<u32>>>()?;
    // Every value an op of the run defines is rounded to its dtype where it
    // is defined, as the unfused ops store it, so the region lands what
    // they land; only what one op computes inside itself stays f32.
    let mut rounds: Vec<(u32, Dtype)> = Vec::new();
    for &v in &computed {
        let narrow = dtype_of(trace, v);
        if !matches!(narrow, Dtype::Bf16 | Dtype::F16) {
            continue;
        }
        let id = b.get(v)?;
        if id >= b.b.params && !rounds.iter().any(|(held, _)| *held == id) {
            rounds.push((id, narrow));
        }
    }
    // A parameter is a row of the chain's width (a head's weight repeated
    // across the row's heads by its plane), or a scalar.
    let params = ins
        .iter()
        .map(|input| {
            Some(match form(trace, input.value)? {
                Form::One => Shape::Scalar,
                Form::Each if ones && input.by.is_none() && input.from == 0 => Shape::Row,
                Form::Each if input.by.is_none() && input.from == 0 => Shape::Scalar,
                // a row's element: one of its positions
                Form::Rows { .. } if input.each => Shape::Scalar,
                _ => Shape::Row,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let region = Region {
        width,
        params,
        ops: b.b.ops,
        results,
        rounds,
    };
    region.types().ok()?;
    Some(Chain {
        nodes: run.to_vec(),
        ins,
        outs,
        region,
    })
}

/// The heads `run` cuts each row into, `head_dim` wide: every op of it
/// computes each head alone (a head's norm, a rotation of heads) or each
/// element (an add, an activation), all of one head width narrower than the
/// row, and every weight it reads one head wide. A whole row's op (a row's
/// norm, a weight as wide as the row) keeps the row whole.
fn part(trace: &Trace, run: &[u32], width: u32) -> Option<u32> {
    let mut part: Option<u32> = None;
    for &node in run {
        let op = &trace.nodes[node as usize].op;
        let head = match op {
            // q and k turned together: two rows, each cut at its own heads, so the region's
            // row stays whole
            Operation::Elemwise(Elemwise::Rope { k: Some(_), .. }) => return None,
            Operation::Elemwise(Elemwise::Reduce {
                axis: ReduceAxis::Head(head),
                ..
            })
            | Operation::Elemwise(Elemwise::Rope { head_dim: head, .. }) => Some(*head),
            Operation::Elemwise(
                Elemwise::Cast { .. }
                | Elemwise::Binary { .. }
                | Elemwise::Unary { .. }
                | Elemwise::Select { .. }
                | Elemwise::Fill { .. },
            ) => None,
            _ => return None,
        };
        match (part, head) {
            (_, None) => {}
            (None, Some(head)) => part = Some(head),
            (Some(held), Some(head)) if held == head => {}
            _ => return None,
        }
        for v in ins_of(op) {
            let read = match form(trace, v) {
                Some(Form::Shared { width }) => Some(width),
                // a table every row reads whole, its rows one row
                Some(Form::Table { .. }) => Some(whole_table(trace, v)?),
                _ => None,
            };
            if read.is_some_and(|width| Some(width) != part.map(u64::from)) {
                return None;
            }
        }
    }
    part.filter(|&head| head > 0 && head < width && width.is_multiple_of(head))
}

/// The elements of the table `v`, its rows one after another: the row a
/// `[G, D]` weight is to a row `G * D` wide (`[rows, W] * [G, D]`).
fn whole_table(trace: &Trace, v: ValueId) -> Option<u64> {
    let (rows, width) = trace.values[v.0 as usize].ty.table_shape()?;
    rows.checked_mul(width).filter(|&n| n > 0)
}

/// A region's ops for a run, one trace op at a time.
pub(super) struct Builder {
    pub(super) b: Ops,
    width: u32,
    /// The region's value each trace value is.
    pub(super) of: BTreeMap<ValueId, u32>,
    /// The parameter each part of a wider row is (a value and its first
    /// column).
    pub(super) parts: BTreeMap<(ValueId, u32), u32>,
}

impl Builder {
    /// A region's ops over rows `width` wide, of `params` parameters.
    pub(super) fn new(params: u32, width: u32) -> Builder {
        Builder {
            b: Ops::new(params),
            width,
            of: BTreeMap::new(),
            parts: BTreeMap::new(),
        }
    }

    fn push(&mut self, op: Op) -> u32 {
        self.b.push(op)
    }

    fn konst(&mut self, x: f32) -> u32 {
        self.b.f32(x)
    }

    pub(super) fn get(&self, v: ValueId) -> Option<u32> {
        self.of.get(&v).copied()
    }

    /// The part of `v`'s row from column `from`, a row of the region's.
    pub(super) fn part(&self, v: ValueId, from: u32) -> Option<u32> {
        self.parts.get(&(v, from)).copied()
    }

    fn set(&mut self, v: ValueId, id: u32) {
        self.of.insert(v, id);
    }

    /// `1 / (1 + e^-t)`.
    fn sigmoid(&mut self, t: u32) -> u32 {
        let one = self.konst(1.0);
        let neg = self.push(Op::Unary(Unary::Neg, t));
        let exp = self.push(Op::Unary(Unary::Exp, neg));
        let den = self.push(Op::Binary(Binary::Add, one, exp));
        self.push(Op::Unary(Unary::Recip, den))
    }

    /// `tanh(t)`, as the hand kernels' `tanhf`.
    fn tanh(&mut self, t: u32) -> u32 {
        self.push(Op::Unary(Unary::Tanh, t))
    }

    /// `0.5 t (1 + tanh(√(2/π) (t + 0.044715 t³)))`.
    fn gelu_tanh(&mut self, t: u32) -> u32 {
        let (half, one) = (self.konst(0.5), self.konst(1.0));
        let (c, cubic) = (self.konst(GELU_SQRT_2_OVER_PI), self.konst(GELU_CUBIC));
        let t2 = self.push(Op::Binary(Binary::Mul, t, t));
        let t3 = self.push(Op::Binary(Binary::Mul, t2, t));
        let k3 = self.push(Op::Binary(Binary::Mul, cubic, t3));
        let inner = self.push(Op::Binary(Binary::Add, t, k3));
        let arg = self.push(Op::Binary(Binary::Mul, c, inner));
        let th = self.tanh(arg);
        let up = self.push(Op::Binary(Binary::Add, one, th));
        let ht = self.push(Op::Binary(Binary::Mul, half, t));
        self.push(Op::Binary(Binary::Mul, ht, up))
    }

    pub(super) fn node(&mut self, trace: &Trace, op: &Operation) -> Option<()> {
        match op {
            Operation::Elemwise(e) => self.elemwise(trace, e),
            // the row an id picks of the table, a parameter read so
            Operation::Gather(Gather::Embed { table, y, .. }) => {
                let row = self.part(*table, 0)?;
                self.set(*y, row);
                Some(())
            }
            Operation::Gather(Gather::Slice { x, offset, y, .. }) => {
                let row = self.part(*x, *offset)?;
                self.set(*y, row);
                Some(())
            }
            Operation::Gather(Gather::SplitCols { x, widths, outs })
                if outs.len() == 2 && widths.len() == 2 && widths[0] == self.width =>
            {
                let l = self.part(*x, 0)?;
                let r = self.part(*x, self.width)?;
                self.set(outs[0], l);
                self.set(outs[1], r);
                Some(())
            }
            _ => None,
        }
    }

    fn elemwise(&mut self, trace: &Trace, e: &Elemwise) -> Option<()> {
        match e {
            Elemwise::Binary { x, y, op, z } => {
                let (x, y) = (self.get(*x)?, self.get(*y)?);
                let id = match op {
                    BinaryOp::Add => self.push(Op::Binary(Binary::Add, x, y)),
                    BinaryOp::Sub => self.push(Op::Binary(Binary::Sub, x, y)),
                    BinaryOp::Mul => self.push(Op::Binary(Binary::Mul, x, y)),
                    BinaryOp::Div => self.push(Op::Binary(Binary::Div, x, y)),
                    // Floored modulo (Python's `%`): `x - floor(x / y) * y`.
                    BinaryOp::Mod => {
                        let q = self.push(Op::Binary(Binary::Div, x, y));
                        let fl = self.push(Op::Unary(Unary::Floor, q));
                        let prod = self.push(Op::Binary(Binary::Mul, fl, y));
                        self.push(Op::Binary(Binary::Sub, x, prod))
                    }
                    BinaryOp::Max => self.push(Op::Binary(Binary::Max, x, y)),
                    BinaryOp::Min => self.push(Op::Binary(Binary::Min, x, y)),
                    BinaryOp::Pow => self.push(Op::Binary(Binary::Pow, x, y)),
                    BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le => {
                        let cmp = match op {
                            BinaryOp::Gt => Binary::Gt,
                            BinaryOp::Ge => Binary::Ge,
                            BinaryOp::Eq => Binary::Eq,
                            BinaryOp::Ne => Binary::Ne,
                            BinaryOp::Lt => Binary::Lt,
                            BinaryOp::Le => Binary::Le,
                            _ => unreachable!(),
                        };
                        let b = self.push(Op::Binary(cmp, x, y));
                        self.push(Op::Cast(b, Elem::F32))
                    }
                };
                self.set(*z, id);
            }
            Elemwise::Unary { x, op, y } => {
                let t = self.get(*x)?;
                let out = match op {
                    UnaryOp::Exp => self.push(Op::Unary(Unary::Exp, t)),
                    UnaryOp::Log => self.push(Op::Unary(Unary::Log, t)),
                    UnaryOp::Recip => self.push(Op::Unary(Unary::Recip, t)),
                    UnaryOp::Sin => self.push(Op::Unary(Unary::Sin, t)),
                    UnaryOp::Cos => self.push(Op::Unary(Unary::Cos, t)),
                    UnaryOp::Atan => self.push(Op::Unary(Unary::Atan, t)),
                    UnaryOp::Sqrt => self.push(Op::Unary(Unary::Sqrt, t)),
                    UnaryOp::Rsqrt => self.push(Op::Unary(Unary::Rsqrt, t)),
                    UnaryOp::Tanh => self.tanh(t),
                    UnaryOp::Erf => self.push(Op::Unary(Unary::Erf, t)),
                    UnaryOp::Floor => self.push(Op::Unary(Unary::Floor, t)),
                    UnaryOp::Neg => self.push(Op::Unary(Unary::Neg, t)),
                    UnaryOp::Abs => self.push(Op::Unary(Unary::Abs, t)),
                    UnaryOp::Sign => self.push(Op::Unary(Unary::Sign, t)),
                    UnaryOp::Sigmoid => self.sigmoid(t),
                    UnaryOp::Silu => {
                        let s = self.sigmoid(t);
                        self.push(Op::Binary(Binary::Mul, t, s))
                    }
                    UnaryOp::Gelu { tanh: true } => self.gelu_tanh(t),
                    UnaryOp::Gelu { tanh: false } => {
                        let inv_sqrt2 = self.konst(core::f32::consts::FRAC_1_SQRT_2);
                        let half = self.konst(0.5);
                        let one = self.konst(1.0);
                        let scaled = self.push(Op::Binary(Binary::Mul, t, inv_sqrt2));
                        let e = self.push(Op::Unary(Unary::Erf, scaled));
                        let plus = self.push(Op::Binary(Binary::Add, one, e));
                        let ht = self.push(Op::Binary(Binary::Mul, half, t));
                        self.push(Op::Binary(Binary::Mul, ht, plus))
                    }
                };
                self.set(*y, out);
            }
            Elemwise::Select { cond, a, b, y } => {
                let c = self.get(*cond)?;
                let c_bool = self.push(Op::Cast(c, Elem::Bool));
                let out = self.push(Op::Select(c_bool, self.get(*a)?, self.get(*b)?));
                self.set(*y, out);
            }
            Elemwise::Fill { value, y, .. } => {
                let c = self.konst(*value);
                self.set(*y, c);
            }
            Elemwise::Cast { x, y } => {
                let mut v = self.get(*x)?;
                // Ensure narrow-float casts have a defined op node so `rounds`
                // records the exact rounding point even when `x` is a param.
                if matches!(dtype_of(trace, *y), Dtype::Bf16 | Dtype::F16) && v < self.b.params {
                    let one = self.konst(1.0);
                    v = self.push(Op::Binary(Binary::Mul, v, one));
                }
                self.set(*y, v);
            }
            Elemwise::Reduce { x, op, axis, y } => {
                let r = match op {
                    ReduceOp::Sum => Reduce::Sum,
                    ReduceOp::Max => Reduce::Max,
                    ReduceOp::Min => Reduce::Min,
                };
                let xv = self.get(*x)?;
                let out = match axis {
                    ReduceAxis::Row => self.push(Op::Reduce(r, xv)),
                    ReduceAxis::Head(d) if *d == self.width => self.push(Op::Reduce(r, xv)),
                    ReduceAxis::Head(d) if *d > 0 && self.width.is_multiple_of(*d) => {
                        self.push(Op::ReduceHeads(r, xv, *d))
                    }
                    _ => return None,
                };
                self.set(*y, out);
            }
            Elemwise::Iota { width, y, .. } => {
                if *width != self.width {
                    return None;
                }
                let col = self.push(Op::Column);
                let out = self.push(Op::Cast(col, Elem::F32));
                self.set(*y, out);
            }
            Elemwise::Peer { x, at, y } => {
                let idx = self.push(Op::Cast(self.get(*at)?, Elem::U32));
                let out = self.push(Op::Peer(self.get(*x)?, idx));
                self.set(*y, out);
            }
            Elemwise::Rope {
                q,
                k: None,
                positions,
                head_dim,
                theta,
                turn,
                freqs: None,
                q_out,
                k_out: None,
            } => {
                let turn = rotation(self.width, *head_dim, *theta, turn)?;
                let out = self.b.rotate(self.get(*q)?, self.get(*positions)?, &turn);
                self.set(*q_out, out);
            }
            // a rotation at frequencies stated outright (rope scaling; named runs only), q
            // alone or q and k at the same positions
            Elemwise::Rope {
                q,
                k,
                positions,
                head_dim,
                theta,
                turn,
                freqs: Some(f),
                q_out,
                k_out,
            } if f.mscale.is_finite() && f.mscale > 0.0 => {
                let mut turn = rotation(self.width, *head_dim, *theta, turn)?;
                // (a scale its cos and sin carry: YaRN's or longrope's attention factor)
                if f.mscale != 1.0 {
                    turn.mscale = Some(turn.mscale.unwrap_or(1.0) * f.mscale);
                }
                let pos = self.get(*positions)?;
                let qo = self
                    .b
                    .rotate_with(self.get(*q)?, pos, &turn, Some(&f.inv_freq));
                self.set(*q_out, qo);
                if let (Some(k), Some(k_out)) = (k, k_out) {
                    let ko = self
                        .b
                        .rotate_with(self.get(*k)?, pos, &turn, Some(&f.inv_freq));
                    self.set(*k_out, ko);
                }
            }
            // q and k turned together (named runs only), each its own rotation, same positions
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                turn,
                freqs: None,
                q_out,
                k_out: Some(k_out),
            } => {
                let turn = rotation(self.width, *head_dim, *theta, turn)?;
                let pos = self.get(*positions)?;
                let qo = self.b.rotate(self.get(*q)?, pos, &turn);
                let ko = self.b.rotate(self.get(*k)?, pos, &turn);
                self.set(*q_out, qo);
                self.set(*k_out, ko);
            }
            // a rotation over position axes, pairs interleaved, each
            // axis's position a row's element (a scalar parameter)
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form: RopeForm::Interleaved,
                rotary_dim,
                head_dim,
                x_out,
            } => {
                if *rotary_dim != *head_dim
                    || dims.iter().sum::<u32>() != *head_dim
                    || *head_dim == 0
                    || !self.width.is_multiple_of(*head_dim)
                    || dims.iter().any(|d| d % 2 != 0)
                {
                    return None;
                }
                let mut axes = Vec::new();
                for (axis, (&dim, &theta)) in (0u32..).zip(dims.iter().zip(thetas)) {
                    if dim > 0 {
                        axes.push((dim, theta, self.part(*positions, axis)?));
                    }
                }
                let out = self.b.rotate_axes(self.get(*x)?, *head_dim, &axes);
                self.set(*x_out, out);
            }
            // a rotation over position axes in a head's halves: each axis its own (split) or
            // the axes' angles over the rotated half (NeoX), the rest of the head as it is
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form: form @ (RopeForm::Split | RopeForm::Neox),
                rotary_dim,
                head_dim,
                x_out,
            } => {
                let split = matches!(form, RopeForm::Split);
                if *rotary_dim > *head_dim
                    || dims.iter().sum::<u32>() != *rotary_dim
                    || *head_dim == 0
                    || !self.width.is_multiple_of(*head_dim)
                    || dims.iter().any(|d| d % 2 != 0)
                {
                    return None;
                }
                let mut axes = Vec::new();
                for (axis, (&dim, &theta)) in (0u32..).zip(dims.iter().zip(thetas)) {
                    if dim > 0 {
                        axes.push((dim, theta, self.part(*positions, axis)?));
                    }
                }
                let out =
                    self.b
                        .rotate_axes_halves(self.get(*x)?, *head_dim, &axes, split, *rotary_dim);
                self.set(*x_out, out);
            }
            // LTX-2's ladder: the row's pairs, head after head, handed to the axes in turn
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form: RopeForm::SplitLadder,
                rotary_dim,
                head_dim,
                x_out,
            } => {
                let n = dims.iter().take_while(|d| **d != 0).count();
                if *head_dim == 0 || !self.width.is_multiple_of(*head_dim) {
                    return None;
                }
                let row = (self.width / *head_dim) * *rotary_dim;
                let span: u32 = dims[..n].iter().sum();
                if n == 0
                    || *rotary_dim == 0
                    || *rotary_dim > *head_dim
                    || !rotary_dim.is_multiple_of(2)
                    || dims[..n].iter().any(|d| *d != dims[0] || d % 2 != 0)
                    || span > row
                    || !(row - span).is_multiple_of(2)
                {
                    return None;
                }
                let mut axes = Vec::new();
                for (axis, &theta) in (0u32..).zip(thetas.iter()).take(n) {
                    axes.push((theta, self.part(*positions, axis)?));
                }
                let out = self.b.rotate_ladder(
                    self.get(*x)?,
                    *head_dim,
                    *rotary_dim,
                    dims[0] / 2,
                    (row - span) / 2,
                    &axes,
                );
                self.set(*x_out, out);
            }
            _ => return None,
        }
        Some(())
    }
}
