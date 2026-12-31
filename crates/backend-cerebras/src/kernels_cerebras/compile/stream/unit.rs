//! A stream unit's steps: what one side of a stage (or the lane prologue) does to each row it
//! runs, read node by node off the trace.
//!
//! A unit holds its weights still and its rows flow through it: each row enters, meets the unit's
//! matvecs (CX roots to CY roots or back) and root regions (runs of elementwise nodes), stores its
//! q / k / v in its block's K / V column, reads its attention back, and leaves. Splits, packs and
//! unpacks are no step: a value they make is columns of another ([`Cols`]). The joint attention's
//! barrier cuts the steps in two ([`Unit::split`]); a value made before it and read after is held
//! a row at the root that has it ([`Unit::held`]).

use std::collections::{BTreeMap, BTreeSet};

use poem_compiler::fuse::chain::{self, Chain};
use poem_ir::{
    Def, Dim, Dtype, Elemwise, Gather, InputAxis, Linear, Operands, Operation, RuntimeInput, Trace,
    Ty, ValueId,
};

type R<T> = Result<T, String>;

/// The roots a row-side or column-side value is cut over: a unit's CX column (the row roots) or
/// its CY row (the column roots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum Side {
    Row,
    Col,
}

impl Side {
    #[must_use]
    pub fn flip(self) -> Side {
        match self {
            Side::Row => Side::Col,
            Side::Col => Side::Row,
        }
    }
}

/// `width` columns of `base` from column `from`: what a split, a pack or an unpack makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cols {
    pub base: ValueId,
    pub from: u32,
    pub width: u32,
}

/// One step of a unit, as each row runs it.
#[derive(Clone, Debug)]
pub enum Step {
    /// The row enters at `side`: from the unit before it on the row stream (the CX roots), or
    /// the host's (`host`).
    In {
        value: ValueId,
        side: Side,
        host: bool,
    },
    /// A root region: `chain`'s region at the roots of `side`.
    Region { side: Side, chain: Chain },
    /// A matvec from the roots of `from` to the other side's: `n` x `k` weights, `weight` read
    /// as `view` lays them.
    Matvec {
        node: u32,
        from: Side,
        input: Cols,
        weight: ValueId,
        view: View,
        output: ValueId,
        k: u32,
        n: u32,
        /// The input is f32: the tile multiplies its two 16-bit halves.
        x32: bool,
        /// The output is a 16-bit value: rounded where it lands.
        round: bool,
    },
    /// The row's q, k and v into its block's K / V column.
    Store { q: Cols, k: Cols, v: Cols },
    /// The row's attention output back from the K / V column.
    Attend { out: ValueId, round: bool },
    /// The row leaves from `side`: to the next unit, the host (`host`), or the lane bus (`lane`).
    Out {
        value: Cols,
        side: Side,
        host: bool,
        lane: bool,
    },
}

/// How a matvec's `n` x `k` weights lie in its weight value (`W[o, i]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    /// Row-major `[n, k]`.
    #[default]
    Plain,
    /// Output `o` the value's row `(o / block) stride + off + o % block`: a bank's experts'
    /// `block` rows each, `off` into each expert's `stride` (an expert's gate or up half).
    Rows { block: u32, stride: u32, off: u32 },
    /// Input `i` in block `i / block` of `[k / block, n, block]`: each block its expert's own
    /// `[n, block]` (a bank's down projections side by side).
    Blocks { block: u32 },
    /// Constant: one where `o / rep == i` (an expert's gate over its `rep` columns).
    Spread { rep: u32 },
    /// Constant: one where `i / rep == o` (a group's sum of its `rep` columns).
    Sum { rep: u32 },
    /// Constant: output `g ostride + r` the input's `g istride + r` for `r < len`, else zero (a
    /// head's dims padded, or unpadded, to another head width).
    Regroup {
        ostride: u32,
        istride: u32,
        len: u32,
    },
    /// Row-major `[n, k]` with its rows regrouped: output `g ostride + r` the weight's row
    /// `g istride + r` for `r < len`, else zero (a projection's heads padded).
    Padded {
        ostride: u32,
        istride: u32,
        len: u32,
    },
    /// Row-major `[n, (k / istride) wstride]` its columns regrouped: input `g istride + r` the
    /// weight's column `g wstride + r` for `r < len`, else zero (a projection of padded heads).
    Unpadded {
        istride: u32,
        wstride: u32,
        len: u32,
    },
    /// Constant: output `off + i - from` the input's `i` for `i` in `[from, from + len)`, else
    /// zero (a concatenation's part, its whole value's columns, placed at its columns).
    Place { off: u32, from: u32, len: u32 },
}

impl View {
    /// Whether the constant view's cell of input `i`, output `o` is one (`None`: no constant
    /// view).
    #[must_use]
    pub fn one(self, o: usize, i: usize) -> Option<bool> {
        match self {
            View::Spread { rep } => Some(o / rep as usize == i),
            View::Sum { rep } => Some(i / rep as usize == o),
            View::Place { off, from, len } => Some(
                i >= from as usize
                    && i < (from + len) as usize
                    && o + from as usize == off as usize + i,
            ),
            View::Regroup {
                ostride,
                istride,
                len,
            } => {
                let (g, r) = (o / ostride as usize, o % ostride as usize);
                Some(r < len as usize && i == g * istride as usize + r)
            }
            _ => None,
        }
    }
}

impl View {
    /// The element of the weight value `W[o, i]` is, of `k` inputs and `n` outputs; `None`
    /// for a constant view's.
    #[must_use]
    pub fn at(self, o: usize, i: usize, k: usize, n: usize) -> Option<usize> {
        match self {
            View::Plain => Some(o * k + i),
            View::Rows { block, stride, off } => {
                let (b, s, f) = (block as usize, stride as usize, off as usize);
                Some(((o / b) * s + f + o % b) * k + i)
            }
            View::Blocks { block } => {
                let b = block as usize;
                Some((i / b) * n * b + o * b + i % b)
            }
            View::Padded {
                ostride,
                istride,
                len,
            } => {
                let (g, r) = (o / ostride as usize, o % ostride as usize);
                (r < len as usize).then(|| (g * istride as usize + r) * k + i)
            }
            View::Unpadded {
                istride,
                wstride,
                len,
            } => {
                let (g, r) = (i / istride as usize, i % istride as usize);
                let wk = (k / istride as usize) * wstride as usize;
                (r < len as usize).then(|| o * wk + g * wstride as usize + r)
            }
            View::Spread { .. } | View::Sum { .. } | View::Regroup { .. } | View::Place { .. } => {
                None
            }
        }
    }
}

/// The joint attention a unit's rows take part in.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Joint {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    /// A row attends the rows stored before it alone (a prefill's mask).
    pub causal: bool,
    /// And of them, the last `window` alone (a sliding window's), where one is stated; not
    /// causal, the rows up to `window` before and after its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// A recurrence's state in place of the stored rows (a gated delta rule, its column's PEs
    /// holding each head's state), where one is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<State>,
    /// Each q head's sink logit (a weight of `q_heads`), joining its softmax's sum (gpt-oss's
    /// `attn.sink` folded into the attention), where one is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sink: Option<ValueId>,
    /// Each stored K / V head replicated over this many columns, a column its share of the
    /// head's q heads (`kv_heads` the replicas': a head root's q heads and tiles that many times
    /// fewer; the search's choice where a head root's tiles do not fit).
    #[serde(skip_serializing_if = "is_one")]
    pub kv_rep: u32,
    /// A learned relative bias (T5's): its table (`[q heads, 2 · max_len - 1]` f32, a key
    /// `d` rows past its query reading column `d + max_len - 1`) and `max_len`, where one is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<(ValueId, u32)>,
}

/// A gated delta rule's column (ops/sst.csl, ops/cy_sst.csl): each head's root also takes its
/// `b` and `a` (the beta and decay logits, a column a head), and holds the conv's taps (`conv`,
/// `taps` a channel) and the decay's `a_log` and `dt` (one a head).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct State {
    pub b: Cols,
    pub a: Cols,
    pub conv: ValueId,
    pub taps: u32,
    pub a_log: ValueId,
    pub dt: ValueId,
    /// The q / k channels' first column and the v channels' in the conv's input (its `[q | k |
    /// v]` layout).
    pub k_from: u32,
    pub v_from: u32,
    /// Value heads a key head (a head root `h`'s q / k the key head `h / ratio`'s).
    #[serde(skip_serializing_if = "is_one")]
    pub ratio: u32,
    /// The q channels' first column in the conv's input (0: `[q | k | v]`).
    #[serde(skip_serializing_if = "is_zero")]
    pub q_from: u32,
    /// A value head's width where it is not the key head's (Mamba-2's head beside its state).
    #[serde(skip_serializing_if = "is_zero")]
    pub v_dim: u32,
    /// Mamba-2's recurrence in place of the delta rule (ops/cy_sst.csl's MAMBA): `d` a head's
    /// skip, `bias` the conv's a channel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mamba: Option<Mamba>,
    /// Kimi's delta attention in place of Gated DeltaNet's (ops/cy_sst.csl's KDA): a decay a key
    /// channel (`a` its forget logits, `head_dim` a head; `dt` the same).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kda: Option<Kda>,
}

/// Kimi's delta attention's own parameters of a state column ([`State::kda`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Kda {
    pub head_dim: u32,
    /// The norms' eps (q's and k's l2 norms).
    pub eps: f32,
    /// The decay's floor (`g = floor sigmoid(..)`), 0 where unbounded.
    pub floor: f32,
}

impl State {
    /// The decay logits a head root takes: one (a head's), or a key's each under KDA.
    #[must_use]
    pub fn a_width(&self) -> u32 {
        self.kda.map_or(1, |k| k.head_dim)
    }
}

/// Mamba-2's own parameters of a state column ([`State::mamba`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Mamba {
    pub d: ValueId,
    pub bias: ValueId,
}

fn is_one(r: &u32) -> bool {
    *r == 1
}

fn is_zero(r: &u32) -> bool {
    *r == 0
}

impl Joint {
    /// The q head (group) a head root `h` reads: a recurrence's key head over several value
    /// heads, else its own.
    #[must_use]
    pub fn q_head(&self, h: u32) -> u32 {
        h / self.state.map_or(1, |s| s.ratio.max(1))
    }

    /// The k head a head root `h` stores: a recurrence's key head, else the K / V head it
    /// replicates.
    #[must_use]
    pub fn k_head(&self, h: u32) -> u32 {
        match self.state {
            Some(s) => h / s.ratio.max(1),
            None => h / self.kv_rep.max(1),
        }
    }

    /// The v head a head root `h` stores: a recurrence's own, else the K / V head it
    /// replicates.
    #[must_use]
    pub fn v_head(&self, h: u32) -> u32 {
        match self.state {
            Some(_) => h,
            None => h / self.kv_rep.max(1),
        }
    }

    /// A head root's v (and output) width: a recurrence's value head's, else its q heads'.
    #[must_use]
    pub fn v_dim(&self) -> u32 {
        match self.state {
            Some(s) if s.v_dim > 0 => s.v_dim,
            Some(_) => self.head_dim,
            None => self.head_dim,
        }
    }

    /// A head root's output width: its q heads' (attention) or its value head's (a
    /// recurrence).
    #[must_use]
    pub fn out_dim(&self) -> u32 {
        match self.state {
            Some(_) => self.v_dim(),
            None => self.q_heads / self.kv_heads.max(1) * self.head_dim,
        }
    }
}

impl Serialize for Cols {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.base.0, self.from, self.width).serialize(s)
    }
}

use serde::Serialize;

/// What a unit's rows give its block's K / V column: q, k and v each (a self-attention's), or a
/// cross-attention's side: keys and values alone (the memory's rows, attended, querying
/// nothing), or queries alone (the rows attending them, stored nothing to attend).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum KvRole {
    #[default]
    Both,
    Keys,
    Queries,
}

/// A unit: one side of a stage, or the lane prologue.
#[derive(Clone, Debug)]
pub struct Unit {
    pub name: String,
    /// The row classes it runs (indices into the program's classes); none: the lane prologue.
    pub classes: Vec<usize>,
    /// Its rows a step.
    pub rows: u32,
    pub steps: Vec<Step>,
    /// `steps[..split]` run for every row before the barrier, the rest after it (all, without
    /// one).
    pub split: usize,
    pub joint: Option<Joint>,
    /// What its rows give its block's K / V column.
    pub kv: KvRole,
    /// The values made before the barrier (or entering) that a step after it reads.
    pub held: Vec<ValueId>,
    /// Where each value it makes (or takes in) is.
    pub sides: BTreeMap<ValueId, Side>,
    /// (a class past its first, a value of its first's) -> that class's own value: what its
    /// rows read where the first class's read the value (a reference image's own latents).
    pub twins: BTreeMap<(usize, u32), u32>,
    /// The values it also leaves to the host to be read back (taps: no end of its rows).
    pub tapped: Vec<u32>,
}

/// The trace read for one class's word.
pub struct Reader<'t> {
    pub trace: &'t Trace,
    pub word: u64,
    /// The lane prologue's: its lane vectors are its rows.
    pub prologue: bool,
}

/// Where a value a unit reads comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// Made by a step of this unit.
    Unit,
    /// A host row input (or a host permutation's rows).
    Host,
    /// Made before this unit on the row stream.
    Prev,
    /// A lane vector.
    Lane,
    /// A weight, a host table, a geometry: what the host writes at the roots.
    Static,
}

/// A unit's lowering as a kernel's module ([`crate::kernels_cerebras::kernel::UnitKernel`]) sees it while it
/// lowers a node: the trace read for the unit's class, the unit's nodes, and the steps, sides and
/// attention made so far.
pub struct Lowering<'a, 't> {
    pub r: &'a Reader<'t>,
    /// The unit's nodes, in trace order.
    pub nodes: &'a [u32],
    /// The unit's name (refusals).
    pub name: &'a str,
    pub steps: &'a mut Vec<Step>,
    /// Where each value made (or taken in) is.
    pub sides: &'a mut BTreeMap<ValueId, Side>,
    /// The attention (or recurrence) its rows take part in.
    pub joint: &'a mut Option<Joint>,
    /// Nodes a pattern lowered past the one it was asked for: no step of their own.
    pub skip: &'a mut BTreeSet<u32>,
    /// A routed layer's group, by its first select (`stream::moe`).
    pub routed: &'a mut BTreeMap<u32, super::moe::Group>,
    /// The keys and values appended to each cache, stored when its query comes.
    pub appended: &'a mut Vec<(ValueId, Cols, Cols)>,
    /// What its rows give its block's K / V column.
    pub kv: &'a mut KvRole,
}

impl Lowering<'_, '_> {
    /// A refusal of node `at`: `what`, the unit's and node's names on it.
    #[must_use]
    pub fn refuse(&self, at: u32, what: String) -> String {
        format!("{}: node {at}: {what}", self.name)
    }
}

/// The side the base of `c` is on, if any root has it.
#[must_use]
pub fn side_of(sides: &BTreeMap<ValueId, Side>, c: Cols) -> Option<Side> {
    sides.get(&c.base).copied()
}

/// A value's copy on the other side of its unit, moved across by an identity matvec (a root
/// region over values of both sides runs where the row stream is; a column value the row
/// stream takes on leaves from the rows): its id is the value's with this bit set.
pub const MOVED: u32 = 1 << 30;

/// The copy of `v` moved across its unit ([`MOVED`]).
#[must_use]
pub fn moved(v: ValueId) -> ValueId {
    ValueId(v.0 | MOVED)
}

/// The value `v` is (itself, or what it is a moved copy of).
#[must_use]
pub fn unmoved(v: ValueId) -> ValueId {
    ValueId(v.0 & !MOVED)
}

/// A copy of a row value's columns laid out as a value of its own (a layer's slice of a
/// stacked row value, re-laid through the columns so the row roots hold it as its own width).
pub const RELAID: u32 = 1 << 28;

/// The value `v` names in the trace (a moved or re-laid copy's original).
fn traced(v: ValueId) -> ValueId {
    ValueId(v.0 & !(MOVED | RELAID))
}

impl Reader<'_> {
    pub fn def(&self, v: ValueId) -> Option<&Def> {
        self.trace.values.get(unmoved(v).0 as usize).map(|d| &d.def)
    }

    #[must_use]
    pub fn width(&self, v: ValueId) -> u32 {
        if let Some((w, _)) = super::moe::ty(self.trace, unmoved(v)) {
            return w;
        }
        match self.trace.values.get(traced(v).0 as usize).map(|d| &d.ty) {
            Some(Ty::Tensor { shape, .. }) => match shape.last() {
                Some(Dim::Const(n)) => *n as u32,
                _ => 0,
            },
            _ => 0,
        }
    }

    #[must_use]
    pub fn dtype(&self, v: ValueId) -> Option<Dtype> {
        if let Some((_, d)) = super::moe::ty(self.trace, unmoved(v)) {
            return Some(d);
        }
        match self.trace.values.get(traced(v).0 as usize).map(|d| &d.ty) {
            Some(Ty::Tensor { dtype, .. }) => Some(*dtype),
            _ => None,
        }
    }

    /// Whether `v` (or the base value it aliases, e.g. a per-lane vector
    /// broadcast to rows via `gather.rows`) is a row a request (a lane vector).
    #[must_use]
    pub fn lane(&self, v: ValueId) -> bool {
        if self.prologue {
            return false;
        }
        let is_lane = |id: ValueId| {
            matches!(
                self.trace.values.get(unmoved(id).0 as usize).map(|d| &d.ty),
                Some(Ty::Tensor { shape, .. })
                    if matches!(shape.first(), Some(Dim::Lanes | Dim::LanesPlus(_)))
            )
        };
        is_lane(v) || is_lane(self.cols(v).base)
    }

    /// The merge arm this class's word takes.
    #[must_use]
    pub fn resolve(&self, mut v: ValueId) -> ValueId {
        while let Some(Def::Merge(arms)) = self.def(v) {
            match arms.iter().find(|(_, g)| g.holds(self.word)) {
                Some((a, _)) => v = *a,
                None => break,
            }
        }
        v
    }

    /// The columns `v` is of the value it was split, packed or unpacked from.
    #[must_use]
    pub fn cols(&self, v: ValueId) -> Cols {
        // a moved copy is a value of its own, whole
        if v.0 & MOVED != 0 {
            return Cols {
                base: v,
                from: 0,
                width: self.width(v),
            };
        }
        let v = self.resolve(v);
        let width = self.width(v);
        let Some(Def::Op(n)) = self.def(v) else {
            return Cols {
                base: v,
                from: 0,
                width,
            };
        };
        let up = |x: ValueId, off: u32| {
            let c = self.cols(x);
            Cols {
                base: c.base,
                from: c.from + off,
                width,
            }
        };
        match &self.trace.nodes[*n as usize].op {
            // (a q | k | v whose q is cut into its heads' halves: each part its own matvec's,
            // the packed product never made)
            Operation::Gather(Gather::SplitCols { outs, .. })
                if outs.len() == 3 && heads_split(self.trace).contains(&outs[0]) =>
            {
                Cols {
                    base: v,
                    from: 0,
                    width,
                }
            }
            // (a cross projection's part: every layer's joined into one product over another
            // class's rows, each layer's unit making its own part, the whole never made)
            Operation::Gather(Gather::SplitCols { .. }) if cross_part(self.trace, v).is_some() => {
                Cols {
                    base: v,
                    from: 0,
                    width,
                }
            }
            // (a biased product's split: each part's bias chain its own region, the part its
            // result, the whole never made)
            Operation::Gather(Gather::SplitCols { .. })
                if split_lineage(self.trace, *n).is_some() =>
            {
                Cols {
                    base: v,
                    from: 0,
                    width,
                }
            }
            Operation::Gather(Gather::SplitCols { x, widths, outs }) => {
                let mut off = 0u32;
                for (&o, &w) in outs.iter().zip(widths) {
                    if o == v {
                        return up(*x, off);
                    }
                    off += w;
                }
                up(*x, 0)
            }
            Operation::Gather(
                Gather::PackRows { x, .. } | Gather::UnpackRows { x, .. } | Gather::Rows { x, .. },
            ) => up(*x, 0),
            // (a layer's columns of a stacked value: a per-layer embedding's projection)
            Operation::Gather(Gather::Slice { x, offset, .. }) => up(*x, *offset),
            // (a sink's output is its attention's, the sink folded into the Attend)
            Operation::Elemwise(Elemwise::Cast { .. })
                if *n >= 11
                    && poem_ir::decode_sink_prefix(&self.trace.nodes[*n as usize - 11..])
                        .is_some_and(|(_, sm)| sm.o_out == v) =>
            {
                let (_, sm) = poem_ir::decode_sink_prefix(&self.trace.nodes[*n as usize - 11..])
                    .expect("sink prefix matched");
                up(sm.o, 0)
            }
            _ => Cols {
                base: v,
                from: 0,
                width,
            },
        }
    }

    /// Where `v` (a base) comes from for a unit running `nodes`.
    #[must_use]
    pub fn src(&self, v: ValueId, nodes: &BTreeSet<u32>, host: &BTreeSet<u32>) -> Src {
        if self.lane(v) {
            return Src::Lane;
        }
        match self.def(v) {
            Some(Def::Op(n)) if nodes.contains(n) => Src::Unit,
            Some(Def::Op(n)) if host.contains(n) => Src::Host,
            Some(Def::Op(_)) => Src::Prev,
            Some(Def::Input(RuntimeInput::Guest {
                axis: InputAxis::Row,
                ..
            })) => Src::Host,
            _ => Src::Static,
        }
    }

    pub fn round(&self, v: ValueId) -> bool {
        matches!(self.dtype(v), Some(Dtype::Bf16 | Dtype::F16))
    }
}

/// The nodes a row op's run may hold: the elementwise ops the root regions lower.
fn rooted(op: &Operation) -> bool {
    matches!(op, Operation::Elemwise(_))
}

/// The nodes the classes of `words` run whose results they use: a node of no result, one
/// whose value the trace puts out or a merge takes, or one a live node reads.
fn live_for(trace: &Trace, words: &[u64], step: &[u64]) -> Vec<bool> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
        words.to_vec(),
        step.to_vec(),
    );
    if let Some(l) = LIVE.with(|c| c.borrow().get(&key).cloned()) {
        return l;
    }
    let l = live_for_of(trace, words, step);
    LIVE.with(|c| c.borrow_mut().insert(key, l.clone()));
    l
}

thread_local! {
    /// [`live_for`]'s answers: (trace, its nodes, its values, the classes' words, the step's).
    #[allow(clippy::type_complexity)]
    static LIVE: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, Vec<u64>, Vec<u64>), Vec<bool>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn live_for_of(trace: &Trace, words: &[u64], step: &[u64]) -> Vec<bool> {
    let mut kept = vec![false; trace.values.len()];
    for o in &trace.outputs {
        if let Some(k) = kept.get_mut(o.value.0 as usize) {
            *k = true;
        }
        if let Some(g) = o.grid
            && let Some(k) = kept.get_mut(g.0 as usize)
        {
            *k = true;
        }
    }
    for d in &trace.values {
        if let Def::Merge(arms) = &d.def {
            for (a, _) in arms {
                if let Some(k) = kept.get_mut(a.0 as usize) {
                    *k = true;
                }
            }
        }
    }
    // a node whose rows each its own row's (an elementwise op, a matvec, a column op): another
    // node mixes rows (attention, a row gather, a convolution), one class's rows reaching
    // another's
    let row_local = |n: usize| {
        let name = trace.nodes[n].op.name();
        name.starts_with("elemwise.") || name.starts_with("linear.") || name.contains("_cols")
    };
    // the nodes any of the step's classes' results use (`step`: every class's word, a node
    // under none of them run by no class): a row-mixing one among them reads every class's rows
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
        step.to_vec(),
    );
    let mixing = if let Some(m) = MIXING.with(|c| c.borrow().get(&key).cloned()) {
        m
    } else {
        let all: Vec<bool> = (trace.nodes.iter())
            .map(|nd| step.iter().any(|&w| nd.guard.holds(w)))
            .collect();
        let live = live_given(trace, &kept, all, |_| false);
        let m: std::rc::Rc<Vec<bool>> = std::rc::Rc::new(
            (0..trace.nodes.len())
                .map(|n| live[n] && !row_local(n))
                .collect(),
        );
        MIXING.with(|c| c.borrow_mut().insert(key, m.clone()));
        m
    };
    let run: Vec<bool> = trace
        .nodes
        .iter()
        .enumerate()
        .map(|(n, nd)| mixing[n] || words.iter().any(|&w| nd.guard.holds(w)))
        .collect();
    live_given(trace, &kept, run, |n| mixing[n])
}

/// The nodes of `run` whose results `kept` values or later live nodes use (`forced`: live
/// whatever reads them).
fn live_given(
    trace: &Trace,
    kept: &[bool],
    mut run: Vec<bool>,
    forced: impl Fn(usize) -> bool,
) -> Vec<bool> {
    // a value read by a live node
    let mut used = vec![false; trace.values.len()];
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for at in (0..trace.nodes.len()).rev() {
        if !run[at] {
            continue;
        }
        outs.clear();
        trace.nodes[at].op.outputs(&mut outs);
        run[at] = forced(at)
            || outs.is_empty()
            || outs.iter().any(|v| {
                kept.get(v.0 as usize).copied().unwrap_or(true)
                    || used.get(v.0 as usize).copied().unwrap_or(false)
            });
        if run[at] {
            ins.clear();
            trace.nodes[at].op.inputs(&mut ins);
            for v in &ins {
                if let Some(u) = used.get_mut(v.0 as usize) {
                    *u = true;
                }
            }
        }
    }
    run
}

/// Whether `v` reaches an attention's query (or a cache's key or value) through elementwise ops alone (a padded head's
/// select, its cast).
fn feeds_query(trace: &Trace, v: ValueId) -> bool {
    let mut work = vec![(v, 0u32)];
    let mut ins = Vec::new();
    while let Some((x, depth)) = work.pop() {
        for node in &trace.nodes {
            ins.clear();
            node.op.inputs(&mut ins);
            if !ins.contains(&x) {
                continue;
            }
            match &node.op {
                Operation::Attn(
                    poem_ir::Attn::Paged { q, .. } | poem_ir::Attn::Ragged { q, .. },
                ) if *q == x => {
                    return true;
                }
                Operation::Attn(poem_ir::Attn::KvAppend { k, v, .. })
                    if *k == x || *v == Some(x) =>
                {
                    return true;
                }
                Operation::Elemwise(_) if depth < 6 => {
                    let mut outs = Vec::new();
                    node.op.outputs(&mut outs);
                    work.extend(outs.into_iter().map(|o| (o, depth + 1)));
                }
                _ => {}
            }
        }
    }
    false
}

/// A binary of rows of two widths, the narrow one's each element over its group of the wide
/// one's columns (a per-head gate on an attention's output): its wide operand, its narrow one
/// and its width.
pub fn grouped(trace: &Trace, node: u32) -> Option<(ValueId, ValueId, u32)> {
    let Operation::Elemwise(Elemwise::Binary { x, y, op, z }) = &trace.nodes.get(node as usize)?.op
    else {
        return None;
    };
    if !matches!(
        op,
        poem_ir::BinaryOp::Add
            | poem_ir::BinaryOp::Sub
            | poem_ir::BinaryOp::Mul
            | poem_ir::BinaryOp::Div
    ) {
        return None;
    }
    let row = |v: ValueId| match trace.values.get(v.0 as usize) {
        Some(d) if !matches!(d.def, Def::Weight(_)) => match &d.ty {
            Ty::Tensor { shape, .. } if shape.len() == 2 && !matches!(shape[0], Dim::Const(_)) => {
                match shape[1] {
                    Dim::Const(n) => Some(n as u32),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    let (wx, wy, w) = (row(*x)?, row(*y)?, row(*z)?);
    let (wide, narrow, g) = if wx == w && wy < w {
        (*x, *y, wy)
    } else if wy == w && wx < w {
        (*y, *x, wx)
    } else {
        return None;
    };
    // (a narrow operand a reduce makes — a head's norm — its region broadcasts itself)
    let mut at = vec![narrow];
    let mut ins = Vec::new();
    for _ in 0..16 {
        let Some(v) = at.pop() else { break };
        let Some(Def::Op(m)) = trace.values.get(v.0 as usize).map(|d| &d.def) else {
            continue;
        };
        match &trace.nodes[*m as usize].op {
            Operation::Elemwise(Elemwise::Reduce { .. }) => return None,
            Operation::Elemwise(_) => {
                ins.clear();
                trace.nodes[*m as usize].op.inputs(&mut ins);
                at.extend(ins.iter().copied());
            }
            _ => {}
        }
    }
    (g > 1 && w.is_multiple_of(g)).then_some((wide, narrow, w))
}

/// The peer gathers among `nodes` that regroup heads ([`View::Regroup`]): each one's view, and
/// the nodes that make its index alone (no step: the view is the index). Its index is made of
/// iotas and fills (constants a row) and is the regroup's where a select after masks the
/// output, the select's condition made of them too.
#[allow(clippy::type_complexity)]
fn regroups(trace: &Trace, nodes: &[u32]) -> (BTreeMap<u32, (View, ValueId)>, BTreeSet<u32>) {
    use poem_compiler::fuse::chain;
    let (mut out, mut gone) = (BTreeMap::new(), BTreeSet::new());
    let width = |v: ValueId| match trace.values.get(v.0 as usize).map(|d| &d.ty) {
        Some(Ty::Tensor { shape, .. }) => match shape.last() {
            Some(Dim::Const(n)) => *n as u32,
            _ => 0,
        },
        _ => 0,
    };
    let made_by = |v: ValueId| match trace.values.get(v.0 as usize).map(|d| &d.def) {
        Some(Def::Op(n)) => Some(*n),
        _ => None,
    };
    let generator = |n: u32| {
        matches!(
            trace.nodes[n as usize].op,
            Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
        )
    };
    let readers = |v: ValueId| -> Vec<u32> {
        let mut ins = Vec::new();
        nodes
            .iter()
            .copied()
            .filter(|&n| {
                ins.clear();
                trace.nodes[n as usize].op.inputs(&mut ins);
                ins.contains(&v)
            })
            .collect()
    };
    for (pi, &p) in nodes.iter().enumerate() {
        let Operation::Elemwise(Elemwise::Peer { x, at, y }) = &trace.nodes[p as usize].op else {
            continue;
        };
        // the output (through casts) masked by a select of a fill: its condition
        let mut v = *y;
        let mut mask_nodes = Vec::new();
        let cond = loop {
            let rs = readers(v);
            let [m] = rs.as_slice() else { break None };
            mask_nodes.push(*m);
            match &trace.nodes[*m as usize].op {
                Operation::Elemwise(Elemwise::Cast { y: c, .. }) => v = *c,
                Operation::Elemwise(Elemwise::Select { cond, a, b, y: s })
                    if *a == v && made_by(*b).is_some_and(generator) =>
                {
                    mask_nodes.extend(made_by(*b));
                    break Some((*cond, *s));
                }
                _ => break None,
            }
        };
        let Some((cond, masked)) = cond else { continue };
        // the nodes making the index and the condition, of generators alone
        let mut want = vec![*at, cond];
        let mut lin = Vec::new();
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        for &n in nodes[..pi].iter().rev() {
            outs.clear();
            trace.nodes[n as usize].op.outputs(&mut outs);
            if !outs.iter().any(|o| want.contains(o)) {
                continue;
            }
            lin.push(n);
            if !generator(n) {
                ins.clear();
                trace.nodes[n as usize].op.inputs(&mut ins);
                want.extend(ins.iter().copied());
            }
        }
        lin.reverse();
        let made = |v: &ValueId| {
            lin.iter().any(|&m| {
                let mut o = Vec::new();
                trace.nodes[m as usize].op.outputs(&mut o);
                o.contains(v)
            })
        };
        let closed = lin.iter().filter(|&&n| !generator(n)).all(|&n| {
            let mut i = Vec::new();
            trace.nodes[n as usize].op.inputs(&mut i);
            i.iter().all(&made)
        });
        if !closed || !made(&cond) {
            continue;
        }
        let Some(c) = chain::lower_run(trace, &lin) else {
            continue;
        };
        let args: Vec<poem_loop::interp::Arg> = c
            .region
            .params
            .iter()
            .map(|p| match p {
                poem_loop::Shape::Scalar => poem_loop::interp::Arg::Scalar(0.0),
                _ => poem_loop::interp::Arg::Row(vec![0.0; c.region.width as usize]),
            })
            .collect();
        let Ok(rows) = poem_loop::interp::eval(&c.region, &args) else {
            continue;
        };
        let row = |v: ValueId| {
            c.outs
                .iter()
                .position(|o| o.value == v)
                .and_then(|k| rows.get(k))
        };
        let (Some(idx), Some(mask)) = (row(*at), row(cond)) else {
            continue;
        };
        let (k, n) = (width(*x) as usize, width(*y) as usize);
        if idx.len() != n || mask.len() != n {
            continue;
        }
        // the regroup the kept columns make: groups of `ostride` outputs, the first `len` kept
        let view = (1..=n).filter(|o| n % o == 0).find_map(|os| {
            let len = (0..os).take_while(|&r| mask[r] != 0.0).count();
            let is = if n / os > 1 { idx[os] as usize } else { len };
            let v = View::Regroup {
                ostride: os as u32,
                istride: is as u32,
                len: len as u32,
            };
            let fits = len > 0
                && (n / os) * is.max(len) <= k.max(is * (n / os))
                && (0..n).all(|o| {
                    let keep = o % os < len;
                    (mask[o] != 0.0) == keep
                        && (!keep
                            || (idx[o] >= 0.0
                                && (idx[o] as usize) < k
                                && v.one(o, idx[o] as usize) == Some(true)))
                });
            fits.then_some(v)
        });
        let Some(view) = view else { continue };
        out.insert(p, (view, masked));
        gone.extend(mask_nodes.iter().copied());
        // the index's nodes no other node reads
        let mut read: BTreeSet<ValueId> = BTreeSet::new();
        for &n in nodes
            .iter()
            .filter(|n| !lin.contains(n) && **n != p && !mask_nodes.contains(n))
        {
            ins.clear();
            trace.nodes[n as usize].op.inputs(&mut ins);
            read.extend(ins.iter().copied());
        }
        for &n in &lin {
            outs.clear();
            trace.nodes[n as usize].op.outputs(&mut outs);
            if !outs.iter().any(|o| read.contains(o)) {
                gone.insert(n);
            }
        }
    }
    (out, gone)
}

/// The head splits among `nodes` whose right parts no node reads and whose left parts plain
/// projections alone read: each left part's (the split's input, the projections' view of it), and
/// the splits (no step).
fn unpads(trace: &Trace, nodes: &[u32]) -> (BTreeMap<ValueId, (ValueId, View)>, BTreeSet<u32>) {
    let (mut out, mut splits) = (BTreeMap::new(), BTreeSet::new());
    let mut ins = Vec::new();
    let readers = |v: ValueId, ins: &mut Vec<ValueId>| -> Vec<u32> {
        (0..trace.nodes.len() as u32)
            .filter(|&n| {
                ins.clear();
                trace.nodes[n as usize].op.inputs(ins);
                ins.contains(&v)
            })
            .collect()
    };
    for &n in nodes {
        let Operation::Gather(Gather::SplitHeads {
            x,
            left_dim,
            right_dim,
            left,
            right,
            ..
        }) = &trace.nodes[n as usize].op
        else {
            continue;
        };
        if !readers(*right, &mut ins).is_empty() || trace.outputs.iter().any(|o| o.value == *right)
        {
            continue;
        }
        let rs = readers(*left, &mut ins);
        let plain = !rs.is_empty()
            && rs.iter().all(|&m| {
                matches!(&trace.nodes[m as usize].op, Operation::Linear(Linear::Matmul {
                    act, input_scales: None, scales: None, quant: None, ..
                }) if act == left)
            });
        if !plain {
            continue;
        }
        out.insert(
            *left,
            (
                *x,
                View::Unpadded {
                    istride: left_dim + right_dim,
                    wstride: *left_dim,
                    len: *left_dim,
                },
            ),
        );
        splits.insert(n);
    }
    (out, splits)
}

/// No step: the value it makes is columns of another (an adapter's correction is its product
/// unchanged: the wafer serves no adapter).
fn alias(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Gather(
            Gather::SplitCols { .. }
                | Gather::PackRows { .. }
                | Gather::UnpackRows { .. }
                | Gather::Rows { .. }
                | Gather::Slice { .. }
        )
    )
}

/// Whether `c`'s row values (each read whole) are of different widths: head regions over values
/// of several head counts (a q of 2 heads a kv head beside its k).
fn mixed(trace: &Trace, c: &Chain) -> bool {
    let width = |v: ValueId| match trace.values.get(v.0 as usize).map(|d| &d.ty) {
        Some(Ty::Tensor { shape, .. }) => match shape.last() {
            Some(Dim::Const(n)) => *n as u32,
            _ => 0,
        },
        _ => 0,
    };
    let ws: BTreeSet<u32> = (c.ins.iter().enumerate())
        .filter(|(k, i)| {
            c.region.params[*k] != poem_loop::Shape::Scalar
                && !i.shared
                && i.by.is_none()
                && i.from == 0
        })
        .map(|(_, i)| width(i.value))
        .collect();
    ws.len() > 1
}

/// The elementwise ops (in trace order) that make `x`, `w` columns wide, from a matmul's
/// product: casts and a bias (a checkpoint vector, or the host's cast of one) added, subtracted
/// or multiplied in. `None` where `x` is not so made, or no bias is in it.
pub fn bias_lineage(trace: &Trace, x: ValueId, w: u32) -> Option<Vec<u32>> {
    let def = |v: ValueId| trace.values.get(v.0 as usize).map(|d| &d.def);
    let width = |v: ValueId| match trace.values.get(v.0 as usize).map(|d| &d.ty) {
        Some(Ty::Tensor { shape, .. }) => match shape.last() {
            Some(Dim::Const(n)) => *n as u32,
            _ => 0,
        },
        _ => 0,
    };
    let vector = |v: ValueId| {
        matches!(trace.values.get(v.0 as usize),
            Some(d) if matches!(d.def, Def::Weight(_))
                && matches!(&d.ty, Ty::Tensor { shape, .. } if shape.len() == 1))
    };
    // a bias operand: the vector, or the node that casts it
    let bias = |v: ValueId| -> Option<Option<u32>> {
        if width(v) != w {
            return None;
        }
        if vector(v) {
            return Some(None);
        }
        match def(v) {
            Some(Def::Op(c)) => match &trace.nodes[*c as usize].op {
                Operation::Elemwise(Elemwise::Cast { x, .. }) if vector(*x) => Some(Some(*c)),
                _ => None,
            },
            _ => None,
        }
    };
    let mut v = x;
    let mut l = Vec::new();
    let mut biased = false;
    for _ in 0..8 {
        if width(v) != w {
            return None;
        }
        let Some(Def::Op(m)) = def(v) else {
            return None;
        };
        match &trace.nodes[*m as usize].op {
            Operation::Linear(Linear::Matmul { .. }) => {
                if !biased || l.is_empty() {
                    return None;
                }
                l.sort_unstable();
                return Some(l);
            }
            Operation::Elemwise(Elemwise::Cast { x: a, .. }) => {
                l.push(*m);
                v = *a;
            }
            Operation::Elemwise(Elemwise::Binary {
                x: a,
                y: b,
                op: poem_ir::BinaryOp::Add | poem_ir::BinaryOp::Sub | poem_ir::BinaryOp::Mul,
                ..
            }) => {
                let (row, cast) = match (bias(*a), bias(*b)) {
                    (None, Some(c)) => (*a, c),
                    (Some(c), None) => (*b, c),
                    _ => return None,
                };
                l.push(*m);
                l.extend(cast);
                biased = true;
                v = row;
            }
            _ => return None,
        }
    }
    None
}

/// The split a biased product's chain is cut by ([`bias_lineage`]): its node, its widths, its
/// parts and the chain's nodes.
#[allow(clippy::type_complexity)]
fn biased_split(trace: &Trace, nodes: &[u32]) -> Vec<(u32, Vec<u32>, Vec<ValueId>, Vec<u32>)> {
    let mut out = Vec::new();
    for &n in nodes {
        if let Operation::Gather(Gather::SplitCols { widths, outs, .. }) =
            &trace.nodes[n as usize].op
            && let Some(l) = split_lineage(trace, n)
        {
            out.push((n, widths.clone(), outs.clone(), l));
        }
    }
    out
}

/// The bias chain ([`bias_lineage`]) split node `n` cuts into a region a part; `None` where `n`
/// splits no biased product, or another node reads into the chain (a shared value, the
/// timestep's embedding each layer's modulation adds its table to: the run's regions make the
/// product whole, the parts its columns).
fn split_lineage(trace: &Trace, n: u32) -> Option<Vec<u32>> {
    // (memoized a trace: a unit's lowering clears it, [`lower_through`])
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
        n,
    );
    if let Some(l) = LINEAGE.with(|c| c.borrow().get(&key).cloned()) {
        return l;
    }
    let l = split_lineage_of(trace, n);
    LINEAGE.with(|c| c.borrow_mut().insert(key, l.clone()));
    l
}

type LineageCache = std::collections::HashMap<(usize, usize, usize, u32), Option<Vec<u32>>>;

thread_local! {
    /// [`split_lineage`]'s answers: (trace, its nodes, its values, the split) -> the chain.
    static LINEAGE: std::cell::RefCell<LineageCache> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn split_lineage_of(trace: &Trace, n: u32) -> Option<Vec<u32>> {
    let Operation::Gather(Gather::SplitCols { x, widths, outs }) = &trace.nodes[n as usize].op
    else {
        return None;
    };
    if outs.len() < 2 {
        return None;
    }
    let l = bias_lineage(trace, *x, widths.iter().sum())?;
    // (a lineage node's results, read by a node past the lineage and the split)
    let mut made = Vec::new();
    for &m in &l {
        trace.nodes[m as usize].op.outputs(&mut made);
    }
    let mut ins = Vec::new();
    let shared = trace.nodes.iter().enumerate().any(|(k, node)| {
        let k = k as u32;
        if k == n || l.contains(&k) {
            return false;
        }
        ins.clear();
        node.op.inputs(&mut ins);
        ins.iter().any(|v| made.contains(v))
    });
    (!shared).then_some(l)
}

/// Takes into `run` the host's casts of checkpoint vectors its nodes read (a norm's f32 gain of
/// its bf16 weight): a root region reads a vector whole, a host value it could not. The host
/// still makes the cast's value for whatever else reads it.
fn with_vector_casts(trace: &Trace, host: &BTreeSet<u32>, run: &mut Vec<u32>) {
    let mut ins = Vec::new();
    let mut add = Vec::new();
    for &n in run.iter() {
        ins.clear();
        trace.nodes[n as usize].op.inputs(&mut ins);
        for v in &ins {
            let Some(Def::Op(m)) = trace.values.get(v.0 as usize).map(|d| &d.def) else {
                continue;
            };
            let Operation::Elemwise(Elemwise::Cast { x, .. }) = &trace.nodes[*m as usize].op else {
                continue;
            };
            let vector = matches!(trace.values.get(x.0 as usize),
                Some(d) if matches!(d.def, Def::Weight(_))
                    && matches!(&d.ty, Ty::Tensor { shape, .. } if shape.len() == 1));
            if vector && host.contains(m) && !run.contains(m) && !add.contains(m) {
                add.push(*m);
            }
        }
    }
    if !add.is_empty() {
        run.extend(add);
        run.sort_unstable();
    }
}

thread_local! {
    /// Open [`Held`]s: while one is, the trace memos below outlive a unit's lowering.
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The values an even head split reads (`gather.split_heads` of equal halves), once a trace.
fn heads_split(trace: &Trace) -> std::rc::Rc<std::collections::HashSet<ValueId>> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
    );
    if let Some(h) = HEADS_SPLIT.with(|c| c.borrow().get(&key).cloned()) {
        return h;
    }
    let h: std::collections::HashSet<ValueId> = (trace.nodes.iter())
        .filter_map(|n| match &n.op {
            Operation::Gather(Gather::SplitHeads {
                x,
                left_dim,
                right_dim,
                ..
            }) if left_dim == right_dim => Some(*x),
            _ => None,
        })
        .collect();
    let h = std::rc::Rc::new(h);
    HEADS_SPLIT.with(|c| c.borrow_mut().insert(key, h.clone()));
    h
}

thread_local! {
    /// [`heads_split`]'s answers: (trace, its nodes, its values) -> the values.
    #[allow(clippy::type_complexity)]
    static HEADS_SPLIT: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), std::rc::Rc<std::collections::HashSet<ValueId>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

thread_local! {
    /// [`live_for`]'s row-mixing nodes: (trace, its nodes, its values, the step's words) ->
    /// whether each node mixes the step's rows.
    #[allow(clippy::type_complexity)]
    static MIXING: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, Vec<u64>), std::rc::Rc<Vec<bool>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// The memos of one trace's answers ([`concat_out`], [`run_parts`], the routed groups).
fn forget_trace_memos() {
    CONCAT_OUT.with(|c| c.borrow_mut().clear());
    PARTS.with(|c| c.borrow_mut().clear());
    HEADS_SPLIT.with(|c| c.borrow_mut().clear());
    MIXING.with(|c| c.borrow_mut().clear());
    LIVE.with(|c| c.borrow_mut().clear());
    LINEAGE.with(|c| c.borrow_mut().clear());
    READERS.with(|c| c.borrow_mut().clear());
    SCRATCH.with(|c| *c.borrow_mut() = None);
    super::moe::forget_groups();
}

/// A lowering of many units over one borrowed trace: the trace memos are kept from one unit to
/// the next (the trace cannot change while it is borrowed) and forgotten at both ends.
pub struct Held;

impl Default for Held {
    fn default() -> Held {
        Held::new()
    }
}

impl Held {
    #[must_use]
    pub fn new() -> Held {
        forget_trace_memos();
        HELD.with(|h| h.set(h.get() + 1));
        Held
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.with(|h| h.set(h.get() - 1));
        forget_trace_memos();
    }
}

type PartsCache = std::collections::HashMap<(usize, usize, usize, Vec<u32>), Option<Vec<Chain>>>;

thread_local! {
    /// [`run_parts`]'s answers: (trace, its nodes, its values, the run) -> its regions.
    static PARTS: std::cell::RefCell<PartsCache> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// [`chain::lower_run_parts`], once a run of a trace (its GQA halves each lower over a copy of
/// the trace).
fn run_parts(trace: &Trace, run: &[u32]) -> Option<Vec<Chain>> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
        run.to_vec(),
    );
    if let Some(c) = PARTS.with(|c| c.borrow().get(&key).cloned()) {
        return c;
    }
    let at = (key.0, key.1, key.2);
    let c = SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        if sc.as_ref().is_none_or(|(k, _, _)| *k != at) {
            *sc = Some((at, chain::Escapes::of(trace), None));
        }
        let (_, escapes, copy) = sc.as_mut().expect("just set");
        chain::lower_run_parts_in(trace, run, escapes, copy)
    });
    PARTS.with(|m| m.borrow_mut().insert(key, c.clone()));
    c
}

thread_local! {
    /// [`run_parts`]'s trace (as [`PARTS`] keys it), its escapes and its scratch copy.
    #[allow(clippy::type_complexity)]
    static SCRATCH: std::cell::RefCell<Option<((usize, usize, usize), chain::Escapes, Option<Trace>)>> =
        const { std::cell::RefCell::new(None) };
}

/// The region of `run`, split where a run does not lower as one (each part lowered alone).
fn regions(trace: &Trace, run: &[u32]) -> R<Vec<Chain>> {
    if run.is_empty() {
        return Ok(Vec::new());
    }
    // (a part over row values of different widths — a q of 2 heads a kv head beside its v —
    // places on no one set of roots: its nodes apart)
    if let Some(c) = run_parts(trace, run)
        && (run.len() == 1 || !c.iter().any(|c| mixed(trace, c)))
    {
        return Ok(c);
    }
    if run.len() == 1 {
        return Err(format!(
            "node {}: {} lowers to no root region",
            run[0],
            trace.nodes[run[0] as usize].op.name()
        ));
    }
    // (its independent parts apart first, a per-dim scale made from a weight beside a q's
    // heads: each a region of its own)
    let parts = components(trace, run);
    if parts.len() > 1 {
        let mut out = Vec::new();
        for p in &parts {
            out.extend(regions(trace, p)?);
        }
        return Ok(out);
    }
    let (a, b) = run.split_at(run.len() / 2);
    let (a, b) = (with_generators(trace, a, b), with_generators(trace, b, a));
    // (a half its generators make the whole again: no smaller part to try)
    if a.len() >= run.len() || b.len() >= run.len() {
        return Err(format!(
            "node {}: {} lowers to no root region",
            run[0],
            trace.nodes[run[0] as usize].op.name()
        ));
    }
    let mut out = regions(trace, &a)?;
    out.extend(regions(trace, &b)?);
    Ok(out)
}

/// The parts of `run` no value joins (a generator, a fill or iota, with what reads it: its
/// `like` only its shape's), each in trace order.
fn components(trace: &Trace, run: &[u32]) -> Vec<Vec<u32>> {
    let mut root: Vec<usize> = (0..run.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut maker: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut ins = Vec::new();
    for (i, &n) in run.iter().enumerate() {
        let op = &trace.nodes[n as usize].op;
        if !matches!(
            op,
            Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
        ) {
            ins.clear();
            op.inputs(&mut ins);
            for v in &ins {
                if let Some(&j) = maker.get(v) {
                    let (a, b) = (find(&mut root, i), find(&mut root, j));
                    root[a] = b;
                }
            }
        }
        ins.clear();
        op.outputs(&mut ins);
        for v in &ins {
            maker.insert(*v, i);
        }
    }
    let mut parts: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (i, &n) in run.iter().enumerate() {
        let r = find(&mut root, i);
        parts.entry(r).or_default().push(n);
    }
    let mut parts: Vec<Vec<u32>> = parts.into_values().collect();
    parts.sort_by_key(|p| p[0]);
    parts
}

/// `own`'s half of a bisected run, its generators (fills, iotas) where its own nodes read them or
/// `other`'s do not, and `other`'s that its nodes read.
fn with_generators(trace: &Trace, own: &[u32], other: &[u32]) -> Vec<u32> {
    let generator = |n: u32| {
        matches!(
            trace.nodes[n as usize].op,
            Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
        )
    };
    // whether a node of `part` (a generator's reading aside) reads one of `n`'s outputs
    let read_in = |part: &[u32], n: u32| {
        let (mut outs, mut ins) = (Vec::new(), Vec::new());
        trace.nodes[n as usize].op.outputs(&mut outs);
        part.iter().filter(|&&m| !generator(m)).any(|&m| {
            ins.clear();
            trace.nodes[m as usize].op.inputs(&mut ins);
            ins.iter().any(|v| outs.contains(v))
        })
    };
    let mut part: Vec<u32> = own
        .iter()
        .copied()
        .filter(|&n| !generator(n) || read_in(own, n) || !read_in(other, n))
        .collect();
    let taken: Vec<u32> = other
        .iter()
        .copied()
        .filter(|&g| generator(g) && read_in(&part, g))
        .collect();
    part.extend(taken);
    part.sort_unstable();
    part.dedup();
    part
}

/// The unit running `nodes` (in trace order) for the classes of `words` (the first's merges
/// taken; `rows` rows a step; `lane`: the lane prologue, its rows the host's). `host` are the
/// host's nodes, `ext` every node that runs outside the unit (what reads a value it leaves).
pub fn lower(
    trace: &Trace,
    words: &[u64],
    name: &str,
    nodes: &[u32],
    host: &BTreeSet<u32>,
    rows: u32,
    lane: bool,
) -> R<Unit> {
    lower_through(trace, words, words, name, nodes, host, rows, lane, &[])
}

/// [`lower`], the unit also taking `through` in on the row stream and sending them on, read
/// or not (values a later unit reads that the row stream carries past this one: an
/// encoder's earlier tapped layers).
#[allow(clippy::too_many_arguments)]
pub fn lower_through(
    trace: &Trace,
    words: &[u64],
    step: &[u64],
    name: &str,
    nodes: &[u32],
    host: &BTreeSet<u32>,
    rows: u32,
    lane: bool,
    through: &[ValueId],
) -> R<Unit> {
    let word = words[0];
    // the nodes these classes run whose results they use (a final layer's tail another class
    // alone goes on with: not theirs)
    if HELD.with(std::cell::Cell::get) == 0 {
        forget_trace_memos();
    }
    let live = live_for(trace, words, step);
    let readers = readers_of(trace);
    let r = Reader {
        trace,
        word,
        prologue: lane,
    };
    let own: BTreeSet<u32> = nodes.iter().copied().collect();
    let refuse = |at: u32, what: String| format!("{name}: node {at}: {what}");
    let mut steps: Vec<Step> = Vec::new();
    let mut sides: BTreeMap<ValueId, Side> = BTreeMap::new();
    let mut joint = None;
    let mut kv = KvRole::Both;

    // which side a base is on; an input entering where it is first read

    // the values a node reads that enter the unit
    let enter =
        |steps: &mut Vec<Step>, sides: &mut BTreeMap<ValueId, Side>, c: Cols, at: Side| -> R<()> {
            if sides.contains_key(&c.base) {
                return Ok(());
            }
            let host_in = match r.src(c.base, &own, host) {
                Src::Host => true,
                Src::Prev => false,
                // the lane prologue's inputs are the host's (the sinusoids of its scalars)
                _ if lane => true,
                _ => return Ok(()),
            };
            // the row stream runs on the CX roots: what it brings enters there (an op over it
            // and a column value moves the column value across)
            let at = if host_in { at } else { Side::Row };
            sides.insert(c.base, at);
            steps.push(Step::In {
                value: c.base,
                side: at,
                host: host_in,
            });
            Ok(())
        };

    for &v in through {
        if let std::collections::btree_map::Entry::Vacant(e) = sides.entry(v) {
            e.insert(Side::Row);
            steps.push(Step::In {
                value: v,
                side: Side::Row,
                host: false,
            });
        }
    }
    // the cross projections' parts its nodes read (an encoder-decoder's cross keys and values,
    // every layer's joined into one product): each its own matvec over its rows of the joined
    // weight, the memory's rows entering for it
    {
        let mut xs = Vec::new();
        for &at in nodes {
            xs.clear();
            trace.nodes[at as usize].op.inputs(&mut xs);
            for &x in &xs {
                let c = r.cols(x);
                if sides.contains_key(&c.base) {
                    continue;
                }
                // (the class the projection runs for: another's rows attend it, made nowhere)
                let Some(CrossPart {
                    node: m,
                    act,
                    w,
                    y,
                    off,
                    bias,
                }) = cross_part(trace, c.base).filter(|p| {
                    words
                        .iter()
                        .any(|&wd| trace.nodes[p.node as usize].guard.holds(wd))
                })
                else {
                    continue;
                };
                let a = r.cols(act);
                enter(&mut steps, &mut sides, a, Side::Row)?;
                let Some(&from) = sides.get(&a.base) else {
                    return Err(refuse(
                        at,
                        format!("a cross projection's input %{} enters no root", act.0),
                    ));
                };
                let n = r.width(c.base);
                // (a biased part: its slice of the product, then its slice of the bias chain)
                let out = if bias.is_empty() {
                    c.base
                } else {
                    ValueId(c.base.0 | RELAID)
                };
                sides.insert(out, from.flip());
                steps.push(Step::Matvec {
                    node: m,
                    from,
                    input: a,
                    weight: w,
                    view: View::Rows {
                        block: n,
                        stride: n,
                        off,
                    },
                    output: out,
                    k: r.width(act),
                    n,
                    x32: r.dtype(act) == Some(Dtype::F32),
                    round: r.round(y),
                });
                if !bias.is_empty() {
                    let mut p = chain::lower_run(trace, &bias)
                        .filter(|p| p.outs.len() == 1)
                        .ok_or_else(|| {
                            refuse(at, "a cross projection's bias lowers to no region".into())
                        })?;
                    p.region.width = n;
                    for k in 0..p.ins.len() {
                        if p.region.params[k] == poem_loop::Shape::Scalar || p.ins[k].one {
                            continue;
                        }
                        if p.ins[k].value == y {
                            p.ins[k].value = out;
                            p.ins[k].from = 0;
                        } else {
                            p.ins[k].from += off;
                        }
                    }
                    p.outs[0].value = c.base;
                    sides.insert(c.base, from.flip());
                    steps.push(Step::Region {
                        side: from.flip(),
                        chain: p,
                    });
                }
            }
        }
    }
    let mut pending: Vec<u32> = Vec::new();
    let mut appended: Vec<(ValueId, Cols, Cols)> = Vec::new();
    let mut ins = Vec::new();
    let mut i = 0;
    // the nodes a routed layer's lowering stands for, past its route
    let mut skip: BTreeSet<u32> = BTreeSet::new();
    // a routed layer's group, by its first select
    let mut routed: BTreeMap<u32, super::moe::Group> = BTreeMap::new();
    // the head regroups, and the nodes that make their index alone
    let (regrouped, index_only) = regroups(trace, nodes);
    skip.extend(index_only);
    // the unpadded heads' splits: their projections read the whole
    let (unpadded, unpad_splits) = unpads(trace, nodes);
    skip.extend(unpad_splits);
    // the concatenations read out alone: no step (their parts leave into their columns)
    let outcat: BTreeSet<ValueId> = concat_out(trace).values().map(|o| o.0).collect();
    while i <= nodes.len() {
        let next = nodes.get(i).copied();
        if next.is_some_and(|n| skip.contains(&n)) {
            i += 1;
            continue;
        }
        let rooted_next = next.is_some_and(|n| {
            rooted(&trace.nodes[n as usize].op)
                && !regrouped.contains_key(&n)
                && grouped(trace, n).is_none()
        });
        let alias_next = next.is_some_and(|n| {
            alias(&trace.nodes[n as usize].op)
                || matches!(&trace.nodes[n as usize].op,
                    Operation::Gather(Gather::ConcatCols { y, .. }) if outcat.contains(y))
        });
        if rooted_next {
            pending.push(next.unwrap_or(0));
            i += 1;
            continue;
        }
        // (a readout's row gather ends the run: what it picks is a value of its own, the run's
        // result, an embedding's norm after it another run's)
        let rows_cut = alias_next
            && !pending.is_empty()
            && next.is_some_and(|n| {
                matches!(&trace.nodes[n as usize].op, Operation::Gather(Gather::Rows { x, .. })
                if pending.iter().any(|&m| {
                    let mut o = Vec::new();
                    trace.nodes[m as usize].op.outputs(&mut o);
                    o.contains(x)
                }))
            });
        if alias_next && !rows_cut {
            i += 1;
            continue;
        }
        // flush the run of root ops before the next step
        if !pending.is_empty() {
            with_vector_casts(trace, host, &mut pending);
            let mut chains: Vec<Chain> = Vec::new();
            for (sn, widths, outs, l) in biased_split(trace, nodes) {
                if !l.iter().any(|n| pending.contains(n)) {
                    continue;
                }
                let c = chain::lower_run(trace, &l)
                    .filter(|c| c.outs.len() == 1)
                    .ok_or_else(|| {
                        refuse(sn, "a biased product's chain lowers to no region".into())
                    })?;
                let mut off = 0;
                for (&o, &w) in outs.iter().zip(&widths) {
                    let mut p = c.clone();
                    p.region.width = w;
                    for k in 0..p.ins.len() {
                        if p.region.params[k] != poem_loop::Shape::Scalar && !p.ins[k].one {
                            p.ins[k].from += off;
                        }
                    }
                    p.outs[0].value = o;
                    chains.push(p);
                    off += w;
                }
                pending.retain(|n| !l.contains(n));
            }
            if !pending.is_empty() {
                chains.extend(regions(trace, &pending)?);
            }
            for mut c in chains {
                // a layer's slice of a stacked row value (a per-layer embedding's projection):
                // the row roots hold the stacked value's columns, not the slice's as a value of
                // its own width; re-laid through the columns (two identity matvecs) first
                for k in 0..c.ins.len() {
                    let v = c.ins[k].value;
                    let sliced = matches!(r.def(v), Some(Def::Op(n))
                        if matches!(trace.nodes[*n as usize].op, Operation::Gather(Gather::Slice { .. })));
                    if !sliced || c.region.params[k] == poem_loop::Shape::Scalar {
                        continue;
                    }
                    let cc = r.cols(v);
                    if side_of(&sides, cc).is_none() {
                        enter(&mut steps, &mut sides, cc, Side::Row)?;
                    }
                    if side_of(&sides, cc) != Some(Side::Row) {
                        continue;
                    }
                    // the stacked value across whole (once), the slice back from its columns
                    let all = ValueId(cc.base.0 | RELAID);
                    if let std::collections::btree_map::Entry::Vacant(e) = sides.entry(all) {
                        e.insert(Side::Col);
                        let w = r.width(cc.base);
                        steps.push(Step::Matvec {
                            node: c.nodes[0],
                            from: Side::Row,
                            input: Cols {
                                base: cc.base,
                                from: 0,
                                width: w,
                            },
                            weight: ValueId(super::host::UNIT),
                            view: View::Plain,
                            output: all,
                            k: w,
                            n: w,
                            x32: r.dtype(cc.base) == Some(Dtype::F32),
                            round: r.round(cc.base),
                        });
                    }
                    let a = ValueId(v.0 | RELAID);
                    let part = Cols { base: all, ..cc };
                    move_across(&r, &mut steps, &mut sides, a, part, c.nodes[0]);
                    c.ins[k].value = moved(a);
                }
                // the side its row inputs are on (a lane prologue's sinusoid: the rows)
                let mut side = None;
                let mut on: Vec<(usize, Cols, Side)> = Vec::new();
                for (k, input) in c.ins.iter().enumerate() {
                    if c.region.params[k] == poem_loop::Shape::Scalar
                        || input.shared
                        || input.by.is_some()
                    {
                        continue;
                    }
                    let cc = r.cols(input.value);
                    let s = match side_of(&sides, cc) {
                        Some(s) => s,
                        None => {
                            enter(&mut steps, &mut sides, cc, side.unwrap_or(Side::Row))?;
                            match side_of(&sides, cc) {
                                Some(s) => s,
                                None => continue,
                            }
                        }
                    };
                    on.push((k, cc, s));
                    side = side.or(Some(s));
                }
                // over values of both sides: it runs on the rows, each column value moved
                // across first (an identity matvec)
                if on.iter().any(|x| x.2 != side.unwrap_or(Side::Row)) {
                    for &(k, cc, s) in &on {
                        if s == Side::Row {
                            continue;
                        }
                        // the columns it reads moved across: the value whole, or its part (a
                        // split's half: its own moved copy)
                        let key = if cc.from == 0 && cc.width == r.width(cc.base) {
                            cc.base
                        } else {
                            c.ins[k].value
                        };
                        move_across(&r, &mut steps, &mut sides, key, cc, c.nodes[0]);
                        c.ins[k].value = moved(key);
                    }
                    side = Some(Side::Row);
                }
                // (of no row value: a constant's, a per-dim scale from a weight, made where what
                // its readers take it with is)
                if on.is_empty() {
                    let outs: Vec<ValueId> = c.outs.iter().map(|o| o.value).collect();
                    let mut xs = Vec::new();
                    side = nodes.iter().find_map(|&n| {
                        xs.clear();
                        trace.nodes[n as usize].op.inputs(&mut xs);
                        if !xs.iter().any(|x| outs.contains(x)) {
                            return None;
                        }
                        xs.iter()
                            .filter(|x| !outs.contains(x))
                            .find_map(|x| side_of(&sides, r.cols(*x)))
                    });
                }
                let side = side.unwrap_or(Side::Row);
                for o in &c.outs {
                    sides.insert(o.value, side);
                }
                steps.push(Step::Region { side, chain: c });
            }
            pending.clear();
        }
        if rows_cut {
            i += 1;
            continue;
        }
        let Some(at) = next else { break };
        let node = &trace.nodes[at as usize];
        match &node.op {
            Operation::Linear(Linear::Matmul {
                act,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                y,
                ..
            }) => {
                // (an unpadded head split's left part: the whole, the weight's columns regrouped)
                let (act, base_view) = match unpadded.get(act) {
                    Some(&(whole, view)) => (whole, view),
                    None => (*act, View::Plain),
                };
                let act = &act;
                let x = r.cols(*act);
                if !sides.contains_key(&x.base) {
                    // a host row: on the side whose matvec lands the output where the row
                    // stream (or the next step) wants it
                    let leaves = !lane && reads_outside(&readers, &live, *y, &own);
                    let at_side = if leaves { Side::Col } else { Side::Row };
                    enter(&mut steps, &mut sides, x, at_side)?;
                }
                let from = side_of(&sides, x)
                    .ok_or_else(|| refuse(at, "linear.matmul reads a value no root has".into()))?;
                // a product its heads' halves are cut from (a query and its gate a head, maybe
                // after a q | k | v split): a matvec a part, each over its rows of the weight (a
                // strided split of the output is a view of the weight)
                let find = |pick: &dyn Fn(&Operation) -> bool| {
                    nodes
                        .iter()
                        .copied()
                        .find(|&n| pick(&trace.nodes[n as usize].op))
                };
                let qkv = find(&|op| {
                    matches!(
                        op,
                        Operation::Gather(Gather::SplitCols { x, widths, outs })
                            if x == y && outs.len() == 3 && widths.len() == 3 && widths[1] == widths[2]
                    )
                });
                let qsrc = match qkv {
                    Some(n) => match &trace.nodes[n as usize].op {
                        Operation::Gather(Gather::SplitCols { outs, .. }) => outs[0],
                        _ => unreachable!(),
                    },
                    None => *y,
                };
                let halves = find(&|op| {
                    matches!(
                        op,
                        Operation::Gather(Gather::SplitHeads { x, left_dim, right_dim, .. })
                            if *x == qsrc && left_dim == right_dim
                    )
                });
                if let Some(hn) = halves {
                    let Operation::Gather(Gather::SplitHeads {
                        left_dim: d,
                        left: q,
                        right: gate,
                        ..
                    }) = &trace.nodes[hn as usize].op
                    else {
                        unreachable!()
                    };
                    let mut parts = vec![
                        (
                            *q,
                            View::Rows {
                                block: *d,
                                stride: 2 * d,
                                off: 0,
                            },
                        ),
                        (
                            *gate,
                            View::Rows {
                                block: *d,
                                stride: 2 * d,
                                off: *d,
                            },
                        ),
                    ];
                    skip.insert(hn);
                    if let Some(n) = qkv {
                        let Operation::Gather(Gather::SplitCols { widths, outs, .. }) =
                            &trace.nodes[n as usize].op
                        else {
                            unreachable!()
                        };
                        let (q_width, kv_width) = (widths[0], widths[1]);
                        let (k, v) = (outs[1], outs[2]);
                        skip.insert(n);
                        for (out, off) in [(k, q_width), (v, q_width + kv_width)] {
                            parts.push((
                                out,
                                View::Rows {
                                    block: kv_width,
                                    stride: kv_width,
                                    off,
                                },
                            ));
                        }
                    }
                    for (out, view) in parts {
                        sides.insert(out, from.flip());
                        steps.push(Step::Matvec {
                            node: at,
                            from,
                            input: x,
                            weight: *w,
                            view,
                            output: out,
                            k: r.width(*act),
                            n: r.width(out),
                            x32: r.dtype(*act) == Some(Dtype::F32),
                            round: r.round(out),
                        });
                    }
                    i += 1;
                    continue;
                }
                sides.insert(*y, from.flip());
                steps.push(Step::Matvec {
                    node: at,
                    from,
                    input: x,
                    weight: *w,
                    view: base_view,
                    output: *y,
                    k: r.width(*act),
                    n: r.width(*y),
                    x32: r.dtype(*act) == Some(Dtype::F32),
                    round: r.round(*y),
                });
            }
            // a concatenation: each part placed at its columns by a constant matvec, the
            // placed parts summed (each zero where another is)
            Operation::Gather(Gather::ConcatCols { xs, y })
                if !outcat.contains(y) && (2..=8).contains(&xs.len()) =>
            {
                let n_out = r.width(*y);
                let mut partials = Vec::new();
                let (mut off, mut out_side) = (0u32, None::<Side>);
                for (pi, p) in xs.iter().enumerate() {
                    let mut pc = r.cols(*p);
                    if !sides.contains_key(&pc.base) {
                        enter(&mut steps, &mut sides, pc, Side::Row)?;
                    }
                    let mut from = side_of(&sides, pc).ok_or_else(|| {
                        refuse(at, format!("a concatenation's part %{} no root has", p.0))
                    })?;
                    // (every placed part on one side: a part on the other moved across first)
                    if let Some(os) = out_side
                        && from.flip() != os
                    {
                        if !sides.contains_key(&moved(*p)) {
                            move_across(&r, &mut steps, &mut sides, *p, pc, at);
                        }
                        pc = Cols {
                            base: moved(*p),
                            from: 0,
                            width: pc.width,
                        };
                        from = from.flip();
                    }
                    out_side = Some(from.flip());
                    let o = super::moe::synth_raw(at, pi as u32);
                    sides.insert(o, from.flip());
                    // (the part's whole value read, its columns picked: a part's columns need
                    // not lie where its value's chunks do)
                    let whole = Cols {
                        base: pc.base,
                        from: 0,
                        width: r.width(pc.base),
                    };
                    steps.push(Step::Matvec {
                        node: at,
                        from,
                        input: whole,
                        weight: ValueId(super::host::UNIT),
                        view: View::Place {
                            off,
                            from: pc.from,
                            len: pc.width,
                        },
                        output: o,
                        k: whole.width,
                        n: n_out,
                        x32: r.dtype(*p) == Some(Dtype::F32),
                        round: false,
                    });
                    partials.push(o);
                    off += pc.width;
                }
                let side = out_side.unwrap_or(Side::Row);
                let ins: Vec<chain::In> = partials
                    .iter()
                    .map(|&v| chain::In {
                        value: v,
                        dtype: Dtype::F32,
                        shared: false,
                        every: 0,
                        one: false,
                        each: false,
                        by: None,
                        from: 0,
                    })
                    .collect();
                let np = partials.len() as u32;
                let mut ops = Vec::new();
                let mut acc = 0u32;
                for k in 1..np {
                    ops.push(poem_loop::Op::Binary(poem_loop::Binary::Add, acc, k));
                    acc = np + k - 1;
                }
                sides.insert(*y, side);
                steps.push(Step::Region {
                    side,
                    chain: Chain {
                        nodes: vec![at],
                        ins,
                        outs: vec![chain::Out {
                            value: *y,
                            dtype: r.dtype(*y).unwrap_or(Dtype::F32),
                        }],
                        region: poem_loop::Region {
                            width: n_out,
                            params: vec![poem_loop::Shape::Row; np as usize],
                            ops,
                            results: vec![acc],
                            rounds: Vec::new(),
                        },
                    },
                });
            }
            // a head regroup: a constant matvec
            Operation::Elemwise(Elemwise::Peer { x, y, .. }) if regrouped.contains_key(&at) => {
                let (view, masked) = regrouped[&at];
                let View::Regroup {
                    ostride,
                    istride,
                    len,
                } = view
                else {
                    unreachable!()
                };
                // a projection's product: the projection again, its rows regrouped
                let product = match r.def(*x) {
                    Some(Def::Op(m)) => match &trace.nodes[*m as usize].op {
                        Operation::Linear(Linear::Matmul {
                            act,
                            w,
                            input_scales: None,
                            scales: None,
                            quant: None,
                            ..
                        }) => Some((*act, *w)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((act, w)) = product
                    && let Some(from) = side_of(&sides, r.cols(act))
                {
                    sides.insert(masked, from.flip());
                    steps.push(Step::Matvec {
                        node: at,
                        from,
                        input: r.cols(act),
                        weight: w,
                        view: View::Padded {
                            ostride,
                            istride,
                            len,
                        },
                        output: masked,
                        k: r.width(act),
                        n: r.width(*y),
                        x32: r.dtype(act) == Some(Dtype::F32),
                        round: r.round(*y),
                    });
                    i += 1;
                    continue;
                }
                let xc = r.cols(*x);
                if !sides.contains_key(&xc.base) {
                    enter(&mut steps, &mut sides, xc, Side::Row)?;
                }
                let mut from = side_of(&sides, xc)
                    .ok_or_else(|| refuse(at, "a head regroup reads a value no root has".into()))?;
                // (an attention's query regrouped where the column roots hold it lands on the
                // rows: moved across first, the regroup lands it on the columns the attention
                // reads it at)
                let mut xc = xc;
                if from == Side::Col && feeds_query(trace, masked) {
                    move_across(&r, &mut steps, &mut sides, *x, xc, at);
                    xc = Cols {
                        base: moved(*x),
                        from: 0,
                        width: xc.width,
                    };
                    from = Side::Row;
                }
                sides.insert(masked, from.flip());
                steps.push(Step::Matvec {
                    node: at,
                    from,
                    input: xc,
                    weight: ValueId(super::host::UNIT),
                    view,
                    output: masked,
                    k: r.width(*x),
                    n: r.width(*y),
                    x32: r.dtype(*x) == Some(Dtype::F32),
                    round: r.round(*y),
                });
            }
            // a grouped binary: its narrow operand spread over its groups (a constant view), then
            // the binary over rows of one width
            Operation::Elemwise(Elemwise::Binary { x, op: bop, z, .. })
                if grouped(trace, at).is_some() =>
            {
                let (wide, narrow, w) =
                    grouped(trace, at).ok_or_else(|| refuse(at, "no grouped binary".into()))?;
                // the wide operand where it is; the narrow one spread onto its side (moved across
                // first, where it is on the same)
                let mut wc = r.cols(wide);
                if !sides.contains_key(&wc.base) {
                    enter(&mut steps, &mut sides, wc, Side::Row)?;
                }
                let mut side = side_of(&sides, wc).ok_or_else(|| {
                    refuse(at, "a grouped binary's wide operand no root has".into())
                })?;
                // (on the rows: a column region beside the heads' columns has no root of its own)
                if side == Side::Col {
                    move_across(&r, &mut steps, &mut sides, wide, wc, at);
                    wc = Cols {
                        base: moved(wide),
                        from: 0,
                        width: wc.width,
                    };
                    side = Side::Row;
                }
                let wide_v = wc.base;
                let mut nc = r.cols(narrow);
                if !sides.contains_key(&nc.base) {
                    enter(&mut steps, &mut sides, nc, side.flip())?;
                }
                let mut from = side_of(&sides, nc).ok_or_else(|| {
                    refuse(at, "a grouped binary's narrow operand no root has".into())
                })?;
                let g = r.width(narrow);
                if from == side {
                    let m = moved(narrow);
                    sides.entry(m).or_insert_with(|| {
                        steps.push(Step::Matvec {
                            node: at,
                            from,
                            input: nc,
                            weight: ValueId(super::host::UNIT),
                            view: View::Plain,
                            output: m,
                            k: g,
                            n: g,
                            x32: r.dtype(narrow) == Some(Dtype::F32),
                            round: r.round(narrow),
                        });
                        from.flip()
                    });
                    nc = Cols {
                        base: m,
                        from: 0,
                        width: g,
                    };
                    from = from.flip();
                }
                let spread = super::moe::synth(at, super::moe::Kind::Broad);
                sides.insert(spread, side);
                steps.push(Step::Matvec {
                    node: at,
                    from,
                    input: nc,
                    weight: ValueId(super::host::UNIT),
                    view: View::Spread { rep: w / g },
                    output: spread,
                    k: g,
                    n: w,
                    x32: r.dtype(narrow) == Some(Dtype::F32),
                    round: false,
                });
                let lop = match bop {
                    poem_ir::BinaryOp::Add => poem_loop::Binary::Add,
                    poem_ir::BinaryOp::Sub => poem_loop::Binary::Sub,
                    poem_ir::BinaryOp::Mul => poem_loop::Binary::Mul,
                    _ => poem_loop::Binary::Div,
                };
                let inp = |v: ValueId, dtype: Dtype| poem_compiler::fuse::chain::In {
                    value: v,
                    dtype,
                    shared: false,
                    every: 0,
                    one: false,
                    each: false,
                    by: None,
                    from: 0,
                };
                let wi = inp(wide_v, r.dtype(wide).unwrap_or(Dtype::F32));
                let si = inp(spread, Dtype::F32);
                let ins = if *x == wide {
                    vec![wi, si]
                } else {
                    vec![si, wi]
                };
                let region = poem_loop::Region {
                    width: w,
                    params: vec![poem_loop::Shape::Row, poem_loop::Shape::Row],
                    ops: vec![poem_loop::Op::Binary(lop, 0, 1)],
                    results: vec![2],
                    rounds: Vec::new(),
                };
                // (a query's: made on the rows, then across to the columns the attention reads
                // it at, an identity matvec)
                let to_cols = side == Side::Row && feeds_query(trace, *z);
                let made = if to_cols {
                    super::moe::synth_raw(at, super::moe::GROUPED_ROWS)
                } else {
                    *z
                };
                sides.insert(made, side);
                steps.push(Step::Region {
                    side,
                    chain: Chain {
                        nodes: vec![at],
                        ins,
                        outs: vec![poem_compiler::fuse::chain::Out {
                            value: made,
                            dtype: if to_cols {
                                Dtype::F32
                            } else {
                                r.dtype(*z).unwrap_or(Dtype::F32)
                            },
                        }],
                        region,
                    },
                });
                if to_cols {
                    sides.insert(*z, Side::Col);
                    steps.push(Step::Matvec {
                        node: at,
                        from: Side::Row,
                        input: Cols {
                            base: made,
                            from: 0,
                            width: w,
                        },
                        weight: ValueId(super::host::UNIT),
                        view: View::Plain,
                        output: *z,
                        k: w,
                        n: w,
                        x32: true,
                        round: r.round(*z),
                    });
                }
            }
            // a hand-written kernel's ops: its module lowers them ([`crate::kernels_cerebras::kernel::UnitKernel`])
            op => {
                // (a select whose route this unit does not hold: the route's logits brought in,
                // the host's or a unit's before, for its router here)
                if let Operation::Linear(Linear::IndexedMatmul { routes, .. }) = op
                    && !routed.contains_key(&at)
                {
                    let logits = trace
                        .nodes
                        .iter()
                        .enumerate()
                        .find_map(|(p, n)| match &n.op {
                            Operation::Linear(Linear::MoeRoute {
                                routes: rr, logits, ..
                            }) if rr == routes && !nodes.contains(&(p as u32)) => Some(*logits),
                            _ => None,
                        });
                    if let Some(l) = logits {
                        enter(&mut steps, &mut sides, r.cols(l), Side::Row)?;
                    }
                }
                let mut cx = Lowering {
                    r: &r,
                    nodes,
                    name,
                    steps: &mut steps,
                    sides: &mut sides,
                    joint: &mut joint,
                    skip: &mut skip,
                    routed: &mut routed,
                    appended: &mut appended,
                    kv: &mut kv,
                };
                let lowered = match crate::kernels_cerebras::kernel::by_op(op.name())
                    .and_then(|k| k.unit())
                {
                    Some(k) => k.lower(&mut cx, at)?,
                    None => false,
                };
                if !lowered {
                    // (a select whose route this unit did not lower: where its route is)
                    let route = match op {
                        Operation::Linear(Linear::IndexedMatmul { routes, .. }) => trace
                            .nodes
                            .iter()
                            .position(|n| matches!(&n.op,
                                Operation::Linear(Linear::MoeRoute { routes: r, .. }) if r == routes))
                            .map(|p| {
                                format!(
                                    " (its route node {p}, {} this unit's{})",
                                    if nodes.contains(&(p as u32)) { "one of" } else { "not" },
                                    if skip.contains(&(p as u32)) { ", skipped" } else { "" }
                                )
                            }),
                        _ => None,
                    };
                    return Err(refuse(
                        at,
                        format!(
                            "{} has no stream unit step{}",
                            op.name(),
                            route.unwrap_or_default()
                        ),
                    ));
                }
            }
        }
        i += 1;
    }

    // what leaves: every value made here (or entering) read outside the unit; the bases of
    // values the reading reads out (an alias of one, its readout's row gather, read out too)
    let mut outs: Vec<Cols> = Vec::new();
    let mut out_bases: BTreeSet<ValueId> = BTreeSet::new();
    for at in nodes {
        ins.clear();
        trace.nodes[*at as usize].op.outputs(&mut ins);
        for &v in &ins {
            // (read by nothing but its readout's row gathers: it leaves for the host whole)
            let base = r.cols(v).base;
            if read_out(trace, v) && base != v && read_out_alone(trace, base) && unread(trace, v) {
                out_bases.insert(base);
            }
            if reads_outside(&readers, &live, v, &own) || read_out(trace, v) {
                let c = r.cols(v);
                if sides.contains_key(&c.base) && !outs.contains(&c) {
                    outs.push(c);
                }
            }
        }
    }
    // (the lane prologue's arms of a merge another class's rows pick: each its own whole, the
    // class its unit runs for reading it from the bus)
    if lane {
        for at in nodes {
            ins.clear();
            trace.nodes[*at as usize].op.outputs(&mut ins);
            for &v in &ins {
                let arm = trace.values.iter().enumerate().any(|(m, d)| {
                    matches!(&d.def, Def::Merge(arms) if arms.iter().any(|(a, _)| *a == v))
                        && trace.nodes.iter().enumerate().any(|(n, node)| {
                            live[n] && {
                                let mut i = Vec::new();
                                node.op.inputs(&mut i);
                                i.contains(&ValueId(m as u32))
                            }
                        })
                });
                if arm && sides.contains_key(&v) && !outs.iter().any(|o| o.base == v) {
                    outs.push(Cols {
                        base: v,
                        from: 0,
                        width: r.width(v),
                    });
                }
            }
        }
    }
    for &v in through {
        let c = Cols {
            base: v,
            from: 0,
            width: r.width(v),
        };
        if !outs.iter().any(|o| unmoved(o.base) == v) {
            outs.push(c);
        }
    }
    for c in outs {
        let side = sides[&c.base];
        // to the host: what a host op reads, or what the reading reads out itself
        let host_out = !lane
            && (read_out(trace, c.base)
                || out_bases.contains(&c.base)
                || trace.nodes.iter().enumerate().any(|(n, node)| {
                    host.contains(&(n as u32)) && {
                        let mut i = Vec::new();
                        node.op.inputs(&mut i);
                        i.iter().any(|x| r.cols(*x).base == c.base)
                    }
                }));
        // a column value the row stream takes on leaves from the rows, moved across first
        let (c, side) = if !lane && !host_out && side != Side::Row {
            if c.from != 0 || c.width != r.width(c.base) {
                return Err(format!(
                    "{name}: part of value %{} (columns {} + {}) leaves from the column roots: the row stream runs on the CX roots",
                    c.base.0, c.from, c.width
                ));
            }
            move_across(
                &r,
                &mut steps,
                &mut sides,
                c.base,
                Cols {
                    base: c.base,
                    from: 0,
                    width: c.width,
                },
                u32::MAX,
            );
            (
                Cols {
                    base: moved(c.base),
                    ..c
                },
                Side::Row,
            )
        } else if lane && side == Side::Row && c.from == 0 && c.width == r.width(c.base) {
            // (a lane value made on the rows: the lane bus takes the column roots' words, moved
            // across first)
            let m = moved(c.base);
            sides.entry(m).or_insert_with(|| {
                steps.push(Step::Matvec {
                    node: u32::MAX,
                    from: Side::Row,
                    input: c,
                    weight: ValueId(super::host::UNIT),
                    view: View::Plain,
                    output: m,
                    k: c.width,
                    n: c.width,
                    x32: r.dtype(c.base) == Some(Dtype::F32),
                    round: r.round(c.base),
                });
                Side::Col
            });
            (Cols { base: m, ..c }, Side::Col)
        } else {
            (c, side)
        };
        steps.push(Step::Out {
            value: c,
            side,
            host: host_out,
            lane,
        });
    }
    // several values on the row stream: in and out in one order (by value), each row's in at
    // its start and out at its end
    let streamed_in = |s: &Step| {
        matches!(
            s,
            Step::In {
                side: Side::Row,
                host: false,
                ..
            }
        )
    };
    let streamed_out = |s: &Step| {
        matches!(
            s,
            Step::Out {
                side: Side::Row,
                host: false,
                lane: false,
                ..
            }
        )
    };
    if steps.iter().filter(|s| streamed_in(s)).count() > 1 {
        let mut ins: Vec<Step> = Vec::new();
        steps.retain(|s| {
            if streamed_in(s) {
                ins.push(s.clone());
                false
            } else {
                true
            }
        });
        ins.sort_by_key(|s| match s {
            Step::In { value, .. } => unmoved(*value).0,
            _ => 0,
        });
        steps.splice(0..0, ins);
    }
    if steps.iter().filter(|s| streamed_out(s)).count() > 1 {
        let mut outs: Vec<Step> = Vec::new();
        steps.retain(|s| {
            if streamed_out(s) {
                outs.push(s.clone());
                false
            } else {
                true
            }
        });
        outs.sort_by_key(|s| match s {
            Step::Out { value, .. } => unmoved(value.base).0,
            _ => 0,
        });
        steps.extend(outs);
    }

    let several_out = steps.iter().filter(|s| streamed_out(s)).count() > 1;
    // the barrier: what reads the attention's output (or what does) runs after it
    let mut late: BTreeSet<ValueId> = BTreeSet::new();
    let mut is_late = vec![false; steps.len()];
    for (i, s) in steps.iter().enumerate() {
        let reads: Vec<ValueId> = step_reads(&r, s);
        // what a unit with a barrier sends on, it sends after it (each row's values together)
        let l = matches!(s, Step::Attend { .. })
            || reads.iter().any(|v| late.contains(v))
            || (joint.is_some() && streamed_out(s) && several_out);
        is_late[i] = l;
        if l {
            late.extend(step_makes(s));
        }
    }
    let mut early: Vec<Step> = Vec::new();
    let mut after: Vec<Step> = Vec::new();
    for (s, l) in steps.into_iter().zip(&is_late) {
        if *l { after.push(s) } else { early.push(s) }
    }
    let split = early.len();
    let made_early: BTreeSet<ValueId> = early.iter().flat_map(step_makes).collect();
    let mut held: Vec<ValueId> = Vec::new();
    for s in &after {
        for v in step_reads(&r, s) {
            if made_early.contains(&v) && !held.contains(&v) {
                held.push(v);
            }
        }
    }
    let mut steps = early;
    steps.extend(after);
    Ok(Unit {
        name: name.to_string(),
        classes: Vec::new(),
        rows,
        steps,
        split,
        joint,
        kv,
        held,
        sides,
        twins: BTreeMap::new(),
        tapped: Vec::new(),
    })
}

/// `v` (a column value) moved onto the rows by an identity matvec, where it is not yet: the
/// step before the one that reads it (made for node `node`).
fn move_across(
    r: &Reader,
    steps: &mut Vec<Step>,
    sides: &mut BTreeMap<ValueId, Side>,
    v: ValueId,
    input: Cols,
    node: u32,
) {
    let m = moved(v);
    if sides.contains_key(&m) {
        return;
    }
    let w = input.width;
    steps.push(Step::Matvec {
        node,
        from: Side::Col,
        input,
        weight: ValueId(super::host::UNIT),
        view: View::Plain,
        output: m,
        k: w,
        n: w,
        x32: r.dtype(v) == Some(Dtype::F32),
        round: r.round(v),
    });
    sides.insert(m, Side::Row);
}

/// Whether the trace reads `v` out (one of its outputs, or an arm of one).
fn read_out(trace: &Trace, v: ValueId) -> bool {
    read_out_whole(trace, v) || concat_out(trace).contains_key(&v)
}

/// Whether `v` is read by nothing but row gathers the reading reads out (a head's logits picked
/// to its readout rows), and by something.
fn read_out_alone(trace: &Trace, v: ValueId) -> bool {
    let mut ins = Vec::new();
    let mut read = false;
    let alone = trace.nodes.iter().all(|m| {
        ins.clear();
        m.op.inputs(&mut ins);
        if !ins.contains(&v) {
            return true;
        }
        read = true;
        matches!(&m.op, Operation::Gather(Gather::Rows { x, y, .. })
            if *x == v && read_out_whole(trace, *y))
    });
    read && alone
}

/// Whether no node reads `v` (an output alone).
fn unread(trace: &Trace, v: ValueId) -> bool {
    let mut ins = Vec::new();
    trace.nodes.iter().all(|m| {
        ins.clear();
        m.op.inputs(&mut ins);
        !ins.contains(&v)
    })
}

/// Whether the trace reads `v` out itself (one of its outputs, an arm of one).
fn read_out_whole(trace: &Trace, v: ValueId) -> bool {
    trace.outputs.iter().any(|o| {
        o.value == v
            || matches!(trace.values.get(o.value.0 as usize).map(|d| &d.def),
                Some(Def::Merge(arms)) if arms.iter().any(|(a, _)| *a == v))
    })
}

/// The concatenations the reading reads out alone (read by nothing but its readout's row
/// gathers, or an output itself): each part's (the concatenation, the part's column offset). No
/// step makes them: each part leaves for the host into its columns.
#[must_use]
pub fn concat_out(trace: &Trace) -> BTreeMap<ValueId, (ValueId, u32)> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
    );
    if let Some(c) = CONCAT_OUT.with(|c| c.borrow().get(&key).cloned()) {
        return c;
    }
    let c = concat_out_of(trace);
    CONCAT_OUT.with(|m| m.borrow_mut().insert(key, c.clone()));
    c
}

type ConcatOutCache =
    std::collections::HashMap<(usize, usize, usize), BTreeMap<ValueId, (ValueId, u32)>>;

thread_local! {
    /// [`concat_out`]'s answers: (trace, its nodes, its values) -> the parts.
    static CONCAT_OUT: std::cell::RefCell<ConcatOutCache> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn concat_out_of(trace: &Trace) -> BTreeMap<ValueId, (ValueId, u32)> {
    let mut out = BTreeMap::new();
    let mut ins = Vec::new();
    for n in &trace.nodes {
        let Operation::Gather(Gather::ConcatCols { xs, y }) = &n.op else {
            continue;
        };
        let mut read = false;
        let only_out = trace.nodes.iter().all(|m| {
            ins.clear();
            m.op.inputs(&mut ins);
            if !ins.contains(y) {
                return true;
            }
            read = true;
            matches!(&m.op, Operation::Gather(Gather::Rows { x, y: r, .. })
                if x == y && read_out_whole(trace, *r))
        });
        let distinct = xs.iter().enumerate().all(|(i, x)| !xs[..i].contains(x));
        if !(only_out && (read || read_out_whole(trace, *y)) && distinct) {
            continue;
        }
        let mut off = 0u32;
        for x in xs {
            out.insert(*x, (*y, off));
            off += match trace.values.get(x.0 as usize).map(|d| &d.ty) {
                Some(Ty::Tensor { shape, .. }) => match shape.last() {
                    Some(Dim::Const(c)) => *c as u32,
                    _ => 0,
                },
                _ => 0,
            };
        }
    }
    out
}

/// A cross projection's part ([`cross_part`]).
pub struct CrossPart {
    /// The joined product's node, its input and weight, and its output.
    pub node: u32,
    pub act: ValueId,
    pub w: ValueId,
    pub y: ValueId,
    /// The part's first row of the weight.
    pub off: u32,
    /// The bias chain between the product and its split (casts and a bias added in), in trace
    /// order: each part its own slice of it.
    pub bias: Vec<u32>,
}

/// `v` as a cross projection's part: a column split (or splits) of a plain product of a guest
/// input (maybe through a bias chain, [`bias_lineage`]) that several attentions' keys or values
/// are parts of (every layer's projections of an encoder-decoder's memory joined into one).
pub fn cross_part(trace: &Trace, v: ValueId) -> Option<CrossPart> {
    let def = |x: ValueId| trace.values.get(x.0 as usize).map(|d| &d.def);
    let width = |x: ValueId| match trace.values.get(x.0 as usize).map(|d| &d.ty) {
        Some(Ty::Tensor { shape, .. }) => match shape.last() {
            Some(Dim::Const(n)) => *n as u32,
            _ => 0,
        },
        _ => 0,
    };
    let mut at = v;
    let mut off = 0u32;
    let mut split = None;
    while let Some(Def::Op(n)) = def(at) {
        let Operation::Gather(Gather::SplitCols { x, widths, outs }) = &trace.nodes[*n as usize].op
        else {
            break;
        };
        let i = outs.iter().position(|o| *o == at)?;
        off += widths[..i].iter().sum::<u32>();
        at = *x;
        split = Some(*x);
    }
    let top = split?;
    // the product, maybe through its bias chain
    let bias = bias_lineage(trace, top, width(top)).unwrap_or_default();
    let y = if bias.is_empty() {
        top
    } else {
        let mut ins = Vec::new();
        let mut y = None;
        for &b in &bias {
            ins.clear();
            trace.nodes[b as usize].op.inputs(&mut ins);
            for &x in &ins {
                if let Some(Def::Op(m)) = def(x)
                    && matches!(trace.nodes[*m as usize].op, Operation::Linear(_))
                {
                    y = Some(x);
                }
            }
        }
        y?
    };
    let Some(Def::Op(n)) = def(y) else {
        return None;
    };
    let Operation::Linear(Linear::Matmul {
        act,
        w,
        input_scales: None,
        scales: None,
        quant: None,
        logits: false,
        ..
    }) = &trace.nodes[*n as usize].op
    else {
        return None;
    };
    if !matches!(def(*act), Some(Def::Input(_))) {
        return None;
    }
    // read by several attentions as their keys or values (through its splits and row packs)
    let mut reach = vec![top];
    let mut attns = BTreeSet::new();
    let mut ins = Vec::new();
    while let Some(x) = reach.pop() {
        for (k, node) in trace.nodes.iter().enumerate() {
            ins.clear();
            node.op.inputs(&mut ins);
            if !ins.contains(&x) {
                continue;
            }
            match &node.op {
                Operation::Gather(Gather::SplitCols { outs, .. }) => {
                    reach.extend(outs.iter().copied())
                }
                Operation::Gather(Gather::PackRows { y, .. }) => reach.push(*y),
                Operation::Attn(poem_ir::Attn::Ragged { k: kk, v: vv, .. })
                    if *kk == x || *vv == x =>
                {
                    attns.insert(k);
                }
                _ => return None,
            }
        }
    }
    (attns.len() > 1).then_some(CrossPart {
        node: *n,
        act: *act,
        w: *w,
        y,
        off,
        bias,
    })
}

/// Whether a node not in `own` reads `v` (or a value `v` is columns of: a split read outside).
/// [`reader_index`], once a trace.
fn readers_of(trace: &Trace) -> std::rc::Rc<Vec<Vec<u32>>> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
    );
    if let Some(r) = READERS.with(|c| c.borrow().get(&key).cloned()) {
        return r;
    }
    let r = std::rc::Rc::new(reader_index(trace));
    READERS.with(|c| c.borrow_mut().insert(key, r.clone()));
    r
}

thread_local! {
    /// [`readers_of`]'s answers: (trace, its nodes, its values) -> each value's readers.
    #[allow(clippy::type_complexity)]
    static READERS: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), std::rc::Rc<Vec<Vec<u32>>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Each value's readers: the nodes that take it in, or a merge of it.
fn reader_index(trace: &Trace) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); trace.values.len()];
    let mut ins = Vec::new();
    for (n, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for &i in &ins {
            if let Some(r) = out.get_mut(i.0 as usize) {
                r.push(n as u32);
            }
            // through a merge
            if let Some(Def::Merge(arms)) = trace.values.get(i.0 as usize).map(|d| &d.def) {
                for (a, _) in arms {
                    if let Some(r) = out.get_mut(a.0 as usize) {
                        r.push(n as u32);
                    }
                }
            }
        }
    }
    out
}

/// Whether a live node not of `own` reads `v` (`readers`: [`reader_index`]).
fn reads_outside(readers: &[Vec<u32>], live: &[bool], v: ValueId, own: &BTreeSet<u32>) -> bool {
    readers
        .get(v.0 as usize)
        .is_some_and(|rs| rs.iter().any(|&n| live[n as usize] && !own.contains(&n)))
}

/// The bases a step reads (row and column values only; lanes and statics are resident).
pub fn step_reads(r: &Reader, s: &Step) -> Vec<ValueId> {
    match s {
        Step::In { .. } => Vec::new(),
        Step::Region { chain, .. } => chain
            .ins
            .iter()
            .enumerate()
            .filter(|(k, i)| {
                chain.region.params[*k] != poem_loop::Shape::Scalar
                    && !i.shared
                    && i.by.is_none()
                    && !r.lane(i.value)
            })
            .map(|(_, i)| r.cols(i.value).base)
            .collect(),
        Step::Matvec { input, .. } => vec![input.base],
        Step::Store { q, k, v } => vec![q.base, k.base, v.base],
        Step::Attend { .. } => Vec::new(),
        Step::Out { value, .. } => vec![value.base],
    }
}

/// The bases a step makes.
pub fn step_makes(s: &Step) -> Vec<ValueId> {
    match s {
        Step::In { value, .. } => vec![*value],
        Step::Region { chain, .. } => chain.outs.iter().map(|o| o.value).collect(),
        Step::Matvec { output, .. } => vec![*output],
        Step::Attend { out, .. } => vec![*out],
        Step::Store { .. } | Step::Out { .. } => Vec::new(),
    }
}
