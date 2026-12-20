//! What each op takes and yields when ranks split its values. An op without a
//! rule here gets every value whole and stays as it is; it may not read a
//! weight or a cache the ranks split.

use poem_ir::{
    Attn, BinaryOp, Dim, Elemwise, Gather, Linear, Operands, Operation, RaggedMask, ReduceAxis,
    ReduceOp, Split, Trace, Ty, UnaryOp, ValueId,
};

use super::{Block, Dist, Pass};
use crate::tree::{self, Tree};

/// How an op meets the ranks.
#[derive(Clone, Copy)]
pub(super) enum Rule {
    /// Every value whole.
    Whole,
    /// Split by head or channel with the values it follows.
    Heads(Heads),
    /// `act · w`: a weight split along its `out` axis splits the output, one
    /// split along its `in` axis leaves each rank a partial sum. A routed
    /// bank's axis 0 is its experts, which `experts` picks each row's from:
    /// one split along it leaves each rank the rows of the experts it holds
    /// and zeros elsewhere, a disjoint sum ([`At::select_by_experts`]).
    Contract {
        act: &'static str,
        w: &'static str,
        out: u32,
        input: u32,
        experts: Option<&'static str>,
    },
    /// Linear in `follow` jointly, so partial sums stay one.
    Linear { follow: &'static [&'static str] },
    /// A row lookup in a table the ranks split by row: each rank holds the
    /// rows it has, zeros elsewhere.
    Lookup { table: &'static str },
    /// An attention plan: its head counts are each rank's share.
    Plan { scale: &'static [&'static str] },
    /// Group indices for a grouped matmul, which reads no value: they are
    /// a rank's share of the groups when the row it groups is split.
    Groups,
    /// A score capture: its query split by head with its cache as a head
    /// rule's, each rank adds its heads' share of the key row's average
    /// (over every query head of the model), so the row a rank holds is one
    /// term of a sum, as is the earlier layers' row it adds into.
    Scores,
    /// A row-axis sum reduction: when its input is split across ranks, each
    /// rank reduces its local slice and emits `Dist::Partial` (which downstream
    /// whole consumers reduce with `Collective::AllReduce`).
    ReduceSum,
    /// A replicated constant scalar (`Fill { width: 1, .. }`): depends only on
    /// `like`'s row count (never forces `like` to be gathered or reduced).
    Fill,
    /// Cross-PP `Collective::Recv` of a score-capture accumulator (`Dim::Capturing`):
    /// rank 0 seeds the received prior-stage total while non-zero TP ranks zero their
    /// capture buffer, so downstream `Rule::Scores` layers accumulate their partial
    /// head shares in-place and `AllReduce(Sum)` yields the exact total once.
    CaptureRecv,
    /// `Gather::Rows` reading a 1D per-request adapter bank (`Def::Bank`):
    /// outputs `Dist::Split` when the bank is cut along axis 0, else `Dist::Whole`.
    BankGather { bank: &'static str },
    /// Elementwise multiplication of an activation by a 1D adapter scale vector
    /// gathered from a `Def::Bank` (`IA3` / `DoRA` post-scale): splits with a
    /// split activation, stays `Dist::Partial` when multiplying a partial sum by
    /// a replicated scale, and stays `Dist::Whole` otherwise.
    AdapterScale {
        act: &'static str,
        scale: &'static str,
    },
}

/// An op whose `follow` inputs are split by head or channel, every output
/// with them, and whose `scale` counts are each rank's share. Other
/// activations are whole.
#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub(super) follow: &'static [&'static str],
    pub(super) scale: &'static [&'static str],
    pub(super) cache: Cache,
    /// The kv it appends to a cache or attends to without one, cut as its
    /// kv heads are.
    pub(super) kv: &'static [&'static str],
}

/// How the cache an op reads is held against the values it follows.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Cache {
    /// It reads none the ranks split.
    Whole,
    /// Split exactly when its values are.
    Split,
    /// Split when its values are, or kept whole on every rank while they
    /// split the query heads that share its kv heads.
    SplitOrWhole,
}

impl Cache {
    pub(super) fn allows(self, cut: bool, split: bool) -> bool {
        match self {
            Cache::Whole => !cut,
            Cache::Split => cut == split,
            Cache::SplitOrWhole => split || !cut,
        }
    }
}

impl Heads {
    pub(super) const fn of(
        follow: &'static [&'static str],
        scale: &'static [&'static str],
    ) -> Heads {
        Heads {
            follow,
            scale,
            cache: Cache::Whole,
            kv: &[],
        }
    }

    pub(super) const fn cache(self, cache: Cache) -> Heads {
        Heads { cache, ..self }
    }

    const fn kv(self, kv: &'static [&'static str]) -> Heads {
        Heads { kv, ..self }
    }
}

/// The head count of kv a group of ranks may share.
pub(super) const KV_HEADS: &str = "kv_heads";

/// A pair of head counts, q's and then kv's, which a group of ranks may
/// share as `KV_HEADS` it names.
const HEAD_PAIR: &str = "heads";

/// How op `name` splits by head or channel, if it does.
fn heads(name: &str) -> Option<Heads> {
    Some(match name {
        "elemwise.rope_axes" | "gather.rows" | "gather.pack_rows" | "gather.unpack_rows" => {
            Heads::of(&["x"], &[])
        }
        // q, and k where the rotation turns one.
        "elemwise.rope" => Heads::of(&["q", "k"], &[]),
        "gather.split_cols" => Heads::of(&["x"], &["widths"]),
        // Its heads are q's and kv's, each rank's share of each.
        "gather.split_qkv_padded" => Heads::of(&["packed"], &[HEAD_PAIR]),
        "gather.split_heads" => Heads::of(&["x"], &["heads"]),
        // Its pieces side by side, each rank's share of each.
        "gather.concat_cols" => Heads::of(&["xs"], &[]),
        "linear.matmul_grouped" => Heads::of(&["x", "routes"], &["groups"]),
        "linear.batched_matmul" => Heads::of(&["act"], &["heads"]),
        "attn.ragged" => Heads::of(&["q", "k", "v"], &[KV_HEADS]).kv(&["k", "v"]),
        // A window over a cache every head reads, each head with its sink.
        "attn.window_sink" => Heads::of(&["q"], &[]).cache(Cache::SplitOrWhole),
        "attn.pool_lse" => Heads::of(&["q"], &["heads"]),
        // k and v, or the one plane a shared pool reads as both.
        "attn.kv_append" => Heads::of(&["k", "v"], &[])
            .cache(Cache::Split)
            .kv(&["k", "v"]),
        "attn.mla_absorb_q" => Heads::of(&["q_nope"], &["heads"]),
        "attn.mla_absorb_out" => Heads::of(&["latent"], &["heads"]),
        "attn.mla_paged" => Heads::of(&["q", "q_pe"], &["heads"]),
        "ssm.causal_conv1d" => Heads::of(&["x"], &[]).cache(Cache::Split),
        // Each head's run of `x` against the one table every head reads.
        "linear.rel_bias" => Heads::of(&["x"], &["heads"]),
        "ssm.mamba2" => Heads::of(&["xbc", "dt", "z"], &["heads", "groups"]).cache(Cache::Split),
        "ssm.gated_delta" => {
            Heads::of(&["qkv", "z", "gates"], &["k_heads", "v_heads"]).cache(Cache::Split)
        }
        "ssm.kda" => Heads::of(&["mixed", "f", "b"], &["heads"]).cache(Cache::Split),
        _ => return None,
    })
}

/// If `v` is the output of `Gather::Rows` (optionally cast) reading a 1D
/// `Def::Bank` (`Adapter`), returns the underlying bank's `ValueId`.
pub(super) fn gathered_1d_bank(trace: &poem_ir::Trace, v: ValueId) -> Option<ValueId> {
    let decl = trace.values.get(v.0 as usize)?;
    let poem_ir::Def::Op(node_idx) = decl.def else {
        return None;
    };
    let node = trace.nodes.get(node_idx as usize)?;
    match &node.op {
        Operation::Gather(Gather::Rows { x, .. }) => is_1d_bank(trace, *x).then_some(*x),
        Operation::Elemwise(Elemwise::Cast { x, .. }) => gathered_1d_bank(trace, *x),
        _ => None,
    }
}

/// Whether `v` is a 1D `Def::Bank` (`[dim]`).
pub(super) fn is_1d_bank(trace: &poem_ir::Trace, v: ValueId) -> bool {
    let Some(decl) = trace.values.get(v.0 as usize) else {
        return false;
    };
    matches!(decl.def, poem_ir::Def::Bank(_))
        && matches!(&decl.ty, Ty::Tensor { shape, .. } if shape.len() == 1)
}

/// Whether `v` is a 2D `Def::Bank` (`[out_dim, in_dim]`).
pub(super) fn is_2d_bank(trace: &poem_ir::Trace, v: ValueId) -> bool {
    let Some(decl) = trace.values.get(v.0 as usize) else {
        return false;
    };
    matches!(decl.def, poem_ir::Def::Bank(_))
        && matches!(&decl.ty, Ty::Tensor { shape, .. } if shape.len() == 2)
}

/// [`rule`], with type-aware overrides for row-wide head norms, scalar
/// broadcast binary ops, 1D per-channel weight binary ops, per-lane row
/// broadcasts, and per-request `Def::Bank` adapter contractions/scales.
pub(super) fn rule_of(op: &Operation, trace: &poem_ir::Trace) -> Rule {
    if let Operation::Linear(Linear::IndexedMatmul { bank, .. }) = op
        && is_2d_bank(trace, *bank)
    {
        return Rule::Contract {
            act: "x",
            w: "bank",
            out: 0,
            input: 1,
            // Its routes pick each row's adapter, not an expert.
            experts: None,
        };
    }
    if let Operation::Gather(Gather::Rows { x, .. }) = op
        && is_1d_bank(trace, *x)
    {
        return Rule::BankGather { bank: "x" };
    }
    if let Operation::Elemwise(Elemwise::Binary {
        x,
        y,
        op: BinaryOp::Mul,
        ..
    }) = op
    {
        if gathered_1d_bank(trace, *y).is_some() {
            return Rule::AdapterScale {
                act: "x",
                scale: "y",
            };
        }
        if gathered_1d_bank(trace, *x).is_some() {
            return Rule::AdapterScale {
                act: "y",
                scale: "x",
            };
        }
    }
    let ty = |v: ValueId| trace.values.get(v.0 as usize).map(|d| &d.ty);
    let is_1d_weight = |v: ValueId| {
        matches!(
            trace.values.get(v.0 as usize),
            Some(d) if matches!(d.def, poem_ir::Def::Weight(_))
                && matches!(
                    &d.ty,
                    Ty::Tensor { shape, .. }
                        if matches!(shape.as_slice(), [Dim::Const(_)] | [Dim::Const(1), Dim::Const(_)])
                )
        )
    };
    let is_fill = |v: ValueId| match trace.values.get(v.0 as usize).map(|d| &d.def) {
        Some(poem_ir::Def::Op(idx)) => matches!(
            trace.nodes.get(*idx as usize).map(|n| &n.op),
            Some(Operation::Elemwise(Elemwise::Fill { .. }))
        ),
        _ => false,
    };
    let width = |v: ValueId| match ty(v) {
        Some(Ty::Tensor { shape, .. }) => match shape.last() {
            Some(Dim::Const(w)) => Some(*w),
            _ => None,
        },
        _ => None,
    };
    if let Operation::Collective(poem_ir::Collective::Recv { y, .. }) = op
        && matches!(
            ty(*y),
            Some(Ty::Tensor { shape, .. }) if shape.first() == Some(&Dim::Capturing)
        )
    {
        return Rule::CaptureRecv;
    }
    if let Operation::Gather(Gather::Rows { x, .. }) = op
        && matches!(
            ty(*x),
            Some(Ty::Tensor { shape, .. }) if matches!(shape.first(), Some(Dim::Lanes))
        )
    {
        return Rule::Whole;
    }
    if let Operation::Elemwise(Elemwise::Cast { x, y }) = op {
        let dtype = |v: ValueId| match ty(v) {
            Some(Ty::Tensor { dtype, .. }) => Some(*dtype),
            _ => None,
        };
        if dtype(*x) != dtype(*y) {
            let in_residual_add = matches!(
                trace.values.get(y.0 as usize).map(|d| &d.def),
                Some(poem_ir::Def::Op(at)) if {
                    let at = *at as usize;
                    [at, at.saturating_sub(1), at.saturating_sub(3)]
                        .into_iter()
                        .any(|start| {
                            trace
                                .nodes
                                .get(start..start + 4)
                                .is_some_and(|w| poem_ir::decode_residual_add(w).is_some())
                        })
                }
            );
            return if in_residual_add {
                Rule::Linear { follow: &["x"] }
            } else {
                Rule::Heads(Heads::of(&["x"], &[]))
            };
        }
    }
    if let Operation::Elemwise(Elemwise::Reduce {
        x,
        op: ReduceOp::Sum,
        axis: ReduceAxis::Head(d),
        ..
    }) = op
        && width(*x) == Some(u64::from(*d))
    {
        return Rule::ReduceSum;
    }
    if let Operation::Elemwise(Elemwise::Binary { x, y, op: bin, .. }) = op {
        let (wx, wy) = (width(*x), width(*y));
        // A 1D per-channel weight operand (bias, gain, dt_bias, a_log) follows
        // its activation's head/channel split and is cut beside it.
        if is_1d_weight(*y) && !is_1d_weight(*x) && wy.is_some_and(|w| w > 1) {
            return Rule::Heads(Heads::of(&["x"], &[]));
        }
        if is_1d_weight(*x) && !is_1d_weight(*y) && wx.is_some_and(|w| w > 1) {
            return Rule::Heads(Heads::of(&["y"], &[]));
        }
        // MoE routed rows `[TokensTimes(k), W]` scaled by route weights `[Tokens, k]`.
        if matches!(bin, BinaryOp::Mul)
            && matches!(
                (ty(*x), ty(*y)),
                (
                    Some(Ty::Tensor { shape: sx, .. }),
                    Some(Ty::Tensor { shape: sy, .. }),
                ) if matches!(sx.first(), Some(Dim::TokensTimes(_)))
                    && matches!(sy.first(), Some(Dim::Tokens))
            )
        {
            return Rule::Heads(Heads::of(&["x"], &[]));
        }
        match bin {
            BinaryOp::Mul => {
                // Scalar partial sum (e.g. local `Reduce(Sum, Row)` in split-row
                // M9 RMSNorm) multiplied by a scalar `Fill` (e.g. `1 / GLOBAL_width`)
                // reduces via `AllReduce` on `comm_tp` BEFORE scaling.
                if wx == Some(1) && wy == Some(1) && (is_fill(*x) || is_fill(*y)) {
                    return Rule::Whole;
                }
                if (wx == Some(1) && wy != Some(1)) || (is_fill(*x) && !is_fill(*y)) {
                    return Rule::Linear { follow: &["y"] };
                }
                if (wy == Some(1) && wx != Some(1)) || (is_fill(*y) && !is_fill(*x)) {
                    return Rule::Linear { follow: &["x"] };
                }
            }
            BinaryOp::Div => {
                if (wy == Some(1) && wx != Some(1)) || (is_fill(*y) && !is_fill(*x)) {
                    return Rule::Linear { follow: &["x"] };
                }
            }
            BinaryOp::Add | BinaryOp::Sub => {
                if wx == Some(1) && wy != Some(1) {
                    return Rule::Heads(Heads::of(&["y"], &[]));
                }
                if wy == Some(1) && wx != Some(1) {
                    return Rule::Heads(Heads::of(&["x"], &[]));
                }
            }
            _ => {}
        }
    }
    rule(op)
}

pub(super) fn rule(op: &Operation) -> Rule {
    // A product contracts with its weight's split, its activations quantized
    // or not: one that quantizes them does so on each rank's share.
    if let Operation::Linear(Linear::Matmul { .. }) = op {
        return Rule::Contract {
            act: "act",
            w: "w",
            out: 0,
            input: 1,
            experts: None,
        };
    }
    // A plain or concatenated lookup reads the rows each rank holds of a
    // row-split table; a weighted one reads its table whole.
    if let Operation::Gather(Gather::Embed { weights, .. }) = op {
        return if weights.is_none() {
            Rule::Lookup { table: "table" }
        } else {
            Rule::Whole
        };
    }
    // A sum is linear in both operands, so partial sums stay one; a product
    // splits with them by head or channel.
    if let Operation::Elemwise(Elemwise::Binary { op: binary, .. }) = op {
        return match binary {
            BinaryOp::Add | BinaryOp::Sub => Rule::Linear {
                follow: &["x", "y"],
            },
            BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Mod
            | BinaryOp::Max
            | BinaryOp::Min
            | BinaryOp::Pow
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le => Rule::Heads(Heads::of(&["x", "y"], &[])),
        };
    }
    if let Operation::Elemwise(Elemwise::Unary { op: unary, .. }) = op {
        return match unary {
            UnaryOp::Neg => Rule::Linear { follow: &["x"] },
            _ => Rule::Heads(Heads::of(&["x"], &[])),
        };
    }
    if let Operation::Elemwise(Elemwise::Select { .. }) = op {
        return Rule::Heads(Heads::of(&["cond", "a", "b"], &[]));
    }
    if let Operation::Elemwise(Elemwise::Cast { .. }) = op {
        return Rule::Linear { follow: &["x"] };
    }
    if let Operation::Elemwise(Elemwise::Fill { width: 1, .. }) = op {
        return Rule::Fill;
    }
    if let Operation::Elemwise(Elemwise::Reduce {
        op: reduce_op,
        axis,
        ..
    }) = op
    {
        return match (reduce_op, axis) {
            (ReduceOp::Sum, ReduceAxis::Row) => Rule::ReduceSum,
            (_, ReduceAxis::Head(_)) => Rule::Heads(Heads::of(&["x"], &[])),
            _ => Rule::Whole,
        };
    }
    // An expert product contracts with its bank's split, as a product does,
    // or holds the rows of the experts a rank holds of it.
    if let Operation::Linear(Linear::IndexedMatmul { .. }) = op {
        return Rule::Contract {
            act: "x",
            w: "bank",
            out: 1,
            input: 2,
            experts: Some("routes"),
        };
    }
    // A weighted sum of routed rows is linear in them, and in a shared row
    // it adds.
    if let Operation::Linear(Linear::WeightedSum { shared, .. }) = op {
        return match shared {
            None => Rule::Linear {
                follow: &["routed"],
            },
            Some(_) => Rule::Linear {
                follow: &["routed", "shared"],
            },
        };
    }
    // A paged attention splits with its query heads, its cache split with
    // them or kept whole; a relative bias, a head's run of positions after
    // another, splits with them.
    // A ragged attention under a bucketed relative bias reads its table a
    // row a head, which no share of the last axis cuts: it reads its
    // operands whole.
    if let Operation::Attn(Attn::Ragged {
        mask: RaggedMask::RelativeBias { .. },
        ..
    }) = op
    {
        return Rule::Whole;
    }
    if let Operation::Attn(Attn::Paged { .. }) = op {
        return Rule::Heads(Heads::of(&["q", "bias"], &[KV_HEADS]).cache(Cache::SplitOrWhole));
    }
    if let Operation::Attn(Attn::ScoreCapture { .. }) = op {
        return Rule::Scores;
    }
    // A page's sum reads its key row whole: the row is reduced once, for
    // `attn.scores` and the page sums alike, and each rank sums its pages.
    // (No `Linear` rule: that would leave the pages a second partial sum to
    // reduce.)
    let name = op.name();
    match name {
        "collective.dispatch" => Rule::Whole,
        "collective.combine" => Rule::Linear { follow: &["y"] },
        "attn.plan" => Rule::Plan {
            scale: &["q_heads", KV_HEADS],
        },
        "attn.mla_plan" => Rule::Plan { scale: &["heads"] },
        "linear.group_routes" => Rule::Groups,
        _ => heads(name).map_or(Rule::Whole, Rule::Heads),
    }
}

/// An attention plan `op` as one rank runs it, once every op is held: its
/// head counts a rank's share where the attention reading it holds a share
/// of the heads, as they are where the ranks split them; the model's own
/// where every rank holds the heads whole (a count of heads the ranks
/// cannot split, its attention copied to each). `None` for any other op, or
/// a plan left as it is.
pub(super) fn scale_plan(pass: &Pass, op: &Operation) -> Result<Option<Operation>, String> {
    let Rule::Plan { scale } = rule_of(op, &pass.trace) else {
        return Ok(None);
    };
    let mut outs = Vec::new();
    op.outputs(&mut outs);
    let split_kv = outs.iter().any(|plan| pass.planned_kv_split(*plan));
    if !outs.iter().any(|plan| pass.planned_heads_split(*plan)) {
        if split_kv {
            return Err(format!(
                "`{}` plans an attention whose cache the ranks split and whose heads they hold whole",
                op.name()
            ));
        }
        return Ok(None);
    }
    let mut at = At {
        tree: tree::of(op),
        name: op.name(),
        ins: Vec::new(),
    };
    at.scale(pass, scale, split_kv)?;
    Ok(Some(tree::op(at.tree)))
}

/// `op` as one rank runs it, and how the ranks hold each of its outputs.
pub(super) fn apply(pass: &mut Pass, op: &Operation) -> Result<(Operation, Vec<Dist>), String> {
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    let mut at = At {
        tree: tree::of(op),
        name: op.name(),
        ins,
    };
    let mut outs = Vec::new();
    op.outputs(&mut outs);
    let rule = rule_of(op, &pass.trace);
    if let Some(dists) = at.disjoint(pass, op, rule, outs.len())? {
        return Ok((tree::op(at.tree), dists));
    }
    let dists = match rule {
        Rule::Whole => {
            at.whole_except(pass, &[])?;
            at.check_state(pass, false, Cache::Whole)?;
            vec![Dist::Whole; outs.len()]
        }
        // Its head counts are its attention's, scaled once the attention
        // reading it is held ([`scale_plan`]).
        Rule::Plan { .. } => {
            at.whole_except(pass, &[])?;
            at.check_state(pass, false, Cache::Whole)?;
            vec![Dist::Whole; outs.len()]
        }
        Rule::Lookup { table } => {
            at.whole_except(pass, &[table])?;
            let cut = match at.one(table) {
                Some(t) => pass.weight_cut(t)?,
                None => None,
            };
            match cut {
                Some((0, _)) => vec![Dist::Partial; outs.len()],
                Some((axis, _)) => {
                    return Err(format!(
                        "`{}` reads a table split along axis {axis}",
                        at.name
                    ));
                }
                None => vec![Dist::Whole; outs.len()],
            }
        }
        Rule::Groups => {
            let grouped = outs.iter().any(|routes| pass.grouped_row_split(*routes));
            if grouped {
                at.scale(pass, &["groups"], false)?;
                outs.iter()
                    .map(|o| {
                        let width = pass.width(*o).ok_or_else(|| {
                            format!("`{}` yields groups of no fixed width", at.name)
                        })?;
                        Ok(Dist::even(width, pass.world))
                    })
                    .collect::<Result<_, String>>()?
            } else {
                vec![Dist::Whole; outs.len()]
            }
        }
        Rule::Linear { follow } => {
            at.whole_except(pass, follow)?;
            for v in at.all_of(follow) {
                if pass.already_whole(v) {
                    at.make_whole(pass, v)?;
                }
            }
            let followed = at.all_of(follow);
            let held: Vec<Dist> = followed
                .iter()
                .map(|v| pass.dist(*v).map(Dist::summed))
                .collect::<Result<_, _>>()?;
            if held.iter().all(|d| *d == held[0]) {
                vec![held[0].clone(); outs.len()]
            } else {
                for v in followed {
                    at.make_whole(pass, v)?;
                }
                vec![Dist::Whole; outs.len()]
            }
        }
        Rule::Contract {
            act, w, out, input, ..
        } => {
            at.whole_except(pass, &[act, w])?;
            let a = at.one(act).expect("a contraction reads an activation");
            let weight = at.one(w).expect("a contraction reads a weight");
            match pass.weight_cut(weight)? {
                None => {
                    if matches!(pass.dist(a)?, Dist::Partial)
                        && matches!(
                            op,
                            Operation::Linear(Linear::IndexedMatmul { bias: None, .. })
                        )
                        && is_2d_bank(&pass.trace, weight)
                    {
                        vec![Dist::Partial; outs.len()]
                    } else {
                        at.make_whole(pass, a)?;
                        vec![Dist::Whole; outs.len()]
                    }
                }
                Some((axis, blocks)) if axis == out => {
                    at.make_whole(pass, a)?;
                    vec![Dist::Split(blocks); outs.len()]
                }
                Some((axis, blocks)) if axis == input => match pass.dist(a)? {
                    held @ Dist::Split(_)
                        if !held.is_even(pass.world)
                            || blocks.iter().any(|b| b.parts != u64::from(pass.world)) =>
                    {
                        return Err(format!(
                            "`{}` contracts heads a group of ranks holds alike, whose \
                             partial sums would count each head once per rank",
                            at.name
                        ));
                    }
                    Dist::Split(_) => vec![Dist::Partial; outs.len()],
                    held => {
                        return Err(format!(
                            "`{}` contracts a weight split along its input with an \
                             activation held {held:?}, made by `{}`",
                            at.name,
                            pass.maker(a)
                        ));
                    }
                },
                Some((axis, _)) => {
                    return Err(format!(
                        "`{}` reads a weight split along axis {axis}",
                        at.name
                    ));
                }
            }
        }
        Rule::Scores => {
            let heads = Heads::of(&["q"], &[KV_HEADS]).cache(Cache::SplitOrWhole);
            at.whole_except(pass, &["q", "into"])?;
            let q = at.one("q").expect("a score capture reads its queries");
            if pass.dist(q)? == Dist::Partial {
                at.make_whole(pass, q)?;
            }
            let split = matches!(pass.dist(q)?, Dist::Split(_));
            at.check_state(pass, split, heads.cache)?;
            let into = at.one("into");
            if split {
                at.check_kv_parts(pass, heads.kv)?;
                let whole_kv = !at.reads_split_cache(pass);
                at.scale(pass, heads.scale, !whole_kv)?;
                if let Some(into) = into
                    && pass.dist(into)? != Dist::Partial
                {
                    return Err(format!(
                        "`{}` adds a share of its heads into a row the ranks hold whole",
                        at.name
                    ));
                }
                vec![Dist::Partial; outs.len()]
            } else {
                if let Some(into) = into {
                    at.make_whole(pass, into)?;
                }
                vec![Dist::Whole; outs.len()]
            }
        }
        Rule::Fill => vec![Dist::Whole; outs.len()],
        Rule::CaptureRecv => vec![Dist::Partial; outs.len()],
        Rule::BankGather { bank } => {
            at.whole_except(pass, &[bank])?;
            let bank_val = at.one(bank).expect("a bank gather reads its bank");
            match pass.weight_cut(bank_val)? {
                None => vec![Dist::Whole; outs.len()],
                Some((0, blocks)) => vec![Dist::Split(blocks); outs.len()],
                Some((axis, _)) => {
                    return Err(format!(
                        "`{}` reads a 1D adapter bank split along axis {axis}",
                        at.name
                    ));
                }
            }
        }
        Rule::AdapterScale { act, scale } => {
            at.whole_except(pass, &[act, scale])?;
            let a = at.one(act).expect("adapter scale reads an activation");
            let s = at.one(scale).expect("adapter scale reads a scale vector");
            match (pass.dist(a)?, pass.dist(s)?) {
                (Dist::Whole, Dist::Whole) => vec![Dist::Whole; outs.len()],
                (Dist::Partial, Dist::Whole) => vec![Dist::Partial; outs.len()],
                (Dist::Split(blocks), Dist::Split(_)) => vec![Dist::Split(blocks); outs.len()],
                _ => {
                    at.make_whole(pass, a)?;
                    at.make_whole(pass, s)?;
                    vec![Dist::Whole; outs.len()]
                }
            }
        }
        Rule::ReduceSum => {
            at.whole_except(pass, &["x"])?;
            let x = at.one("x").expect("a reduce reads x");
            let world = u64::from(pass.world);
            match pass.dist(x)? {
                Dist::Whole => vec![Dist::Whole; outs.len()],
                Dist::Partial | Dist::Disjoint { .. } => {
                    at.make_whole(pass, x)?;
                    vec![Dist::Whole; outs.len()]
                }
                Dist::Split(blocks) if blocks.iter().all(|b| b.parts == 1) => {
                    vec![Dist::Whole; outs.len()]
                }
                Dist::Split(blocks) if blocks.iter().all(|b| b.parts == world) => {
                    // Each rank sums its disjoint slice; the result is a partial
                    // sum across ranks that downstream whole readers AllReduce.
                    let Operation::Elemwise(Elemwise::Reduce { x, op: rop, y, .. }) = *op else {
                        unreachable!("Rule::ReduceSum only applies to Elemwise::Reduce");
                    };
                    return Ok((
                        Operation::Elemwise(Elemwise::Reduce {
                            x,
                            op: rop,
                            axis: ReduceAxis::Row,
                            y,
                        }),
                        vec![Dist::Partial; outs.len()],
                    ));
                }
                Dist::Split(blocks)
                    if !blocks.is_empty()
                        && blocks.iter().all(|b| b.parts == blocks[0].parts)
                        && blocks[0].parts > 1
                        && world.is_multiple_of(blocks[0].parts) =>
                {
                    // `world / parts` ranks hold identical slices: scale each rank's
                    // partial sum by `parts / world` so AllReduce sums to the exact
                    // global reduction without an AllGather.
                    let factor = (world / blocks[0].parts) as f32;
                    let Operation::Elemwise(Elemwise::Reduce { x, op: rop, y, .. }) = *op else {
                        unreachable!("Rule::ReduceSum only applies to Elemwise::Reduce");
                    };
                    let ty = pass.trace.values[y.0 as usize].ty.clone();
                    let raw = pass.value(ty.clone(), Dist::Partial);
                    pass.pending.push(Operation::Elemwise(Elemwise::Reduce {
                        x,
                        op: rop,
                        axis: ReduceAxis::Row,
                        y: raw,
                    }));
                    let fill_ty = match &ty {
                        Ty::Tensor { shape, .. } => Ty::Tensor {
                            shape: vec![shape[0], Dim::Const(1)],
                            dtype: poem_ir::Dtype::F32,
                        },
                        other => other.clone(),
                    };
                    let k = pass.value(fill_ty, Dist::Whole);
                    pass.pending.push(Operation::Elemwise(Elemwise::Fill {
                        like: raw,
                        width: 1,
                        value: 1.0 / factor,
                        y: k,
                    }));
                    if matches!(
                        ty,
                        Ty::Tensor {
                            dtype: poem_ir::Dtype::F32,
                            ..
                        }
                    ) {
                        return Ok((
                            Operation::Elemwise(Elemwise::Binary {
                                x: raw,
                                y: k,
                                op: BinaryOp::Mul,
                                z: y,
                            }),
                            vec![Dist::Partial; outs.len()],
                        ));
                    }
                    let mul_ty = match &ty {
                        Ty::Tensor { shape, .. } => Ty::Tensor {
                            shape: shape.clone(),
                            dtype: poem_ir::Dtype::F32,
                        },
                        other => other.clone(),
                    };
                    let scaled = pass.value(mul_ty, Dist::Partial);
                    pass.pending.push(Operation::Elemwise(Elemwise::Binary {
                        x: raw,
                        y: k,
                        op: BinaryOp::Mul,
                        z: scaled,
                    }));
                    return Ok((
                        Operation::Elemwise(Elemwise::Cast { x: scaled, y }),
                        vec![Dist::Partial; outs.len()],
                    ));
                }
                Dist::Split(_) => {
                    at.make_whole(pass, x)?;
                    vec![Dist::Whole; outs.len()]
                }
            }
        }
        Rule::Heads(heads) => {
            let follow = heads.follow;
            at.whole_except(pass, follow)?;
            for v in at.all_of(follow) {
                if pass.dist(v)? == Dist::Partial {
                    at.make_whole(pass, v)?;
                }
            }
            let followed = at.all_of(follow);
            let held: Vec<Dist> = followed
                .iter()
                .map(|v| pass.dist(*v))
                .collect::<Result<_, _>>()?;
            let split = held.iter().any(|d| matches!(d, Dist::Split(_)));
            // Allow broadcasting a Whole scalar (width == 1) alongside Split operands.
            let non_scalar_whole = followed
                .iter()
                .zip(&held)
                .any(|(v, d)| *d == Dist::Whole && pass.width(*v) != Some(1));
            if split && non_scalar_whole {
                return Err(format!("`{}` mixes split and whole values", at.name));
            }
            at.check_state(pass, split, heads.cache)?;
            if split {
                let whole_kv = heads.cache == Cache::SplitOrWhole && !at.reads_split_cache(pass);
                at.check_kv_parts(pass, heads.kv)?;
                let split_followed: Vec<ValueId> = followed
                    .iter()
                    .zip(&held)
                    .filter(|(_, d)| matches!(d, Dist::Split(_)))
                    .map(|(v, _)| *v)
                    .collect();
                let split_held: Vec<Dist> = held
                    .iter()
                    .filter(|d| matches!(d, Dist::Split(_)))
                    .cloned()
                    .collect();
                if at.name == "gather.split_cols" {
                    at.scale_split_cols(pass, &split_held)?;
                } else {
                    at.scale(pass, heads.scale, !whole_kv)?;
                }
                outs.iter()
                    .enumerate()
                    .map(|(i, o)| held_like(pass, *o, i, &outs, &split_followed, &split_held))
                    .collect::<Result<_, String>>()?
            } else {
                vec![Dist::Whole; outs.len()]
            }
        }
    };
    Ok((tree::op(at.tree), dists))
}

/// How an operand stands to the disjoint sums an op may keep.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Term {
    /// Held whole on every rank.
    Whole,
    /// A disjoint sum by these routes.
    Disjoint(ValueId),
    /// Held another way.
    Other,
}

/// The routes of the disjoint sum `op` makes of operands held as `term`
/// says, where it keeps one: an op that maps each row on its own and maps a
/// row zero to zero, given its other operands. A rank's zero rows stay
/// zero and the rows it holds are the select's own, so the ranks' rows
/// still sum to the op's. Unary ops that fix zero, casts, columns taken
/// apart or put side by side, keep it; a product keeps it beside a whole
/// factor, a quotient over a whole divisor, a sum, a pick or a clamp
/// between two disjoint sums by the same routes; a clamp against a
/// constant keeps it where the bound holds zero (`min` by one at least
/// zero, `max` by one at most). Two sums by other routes are not one:
/// `Σ a_r · b_r` is not `(Σ a_r)(Σ b_r)`.
pub(super) fn kept_disjoint(
    op: &Operation,
    trace: &Trace,
    term: impl Fn(ValueId) -> Term,
) -> Option<ValueId> {
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    let routes = ins.iter().find_map(|v| match term(*v) {
        Term::Disjoint(routes) => Some(routes),
        _ => None,
    })?;
    let disjoint = |v: ValueId| term(v) == Term::Disjoint(routes);
    let whole = |v: ValueId| term(v) == Term::Whole;
    let keeps = match op {
        Operation::Elemwise(Elemwise::Cast { .. }) => true,
        Operation::Elemwise(Elemwise::Unary { op, .. }) => fixes_zero(*op),
        Operation::Elemwise(Elemwise::Binary { x, y, op, .. }) => match op {
            BinaryOp::Mul => [*x, *y].into_iter().all(|v| disjoint(v) || whole(v)),
            BinaryOp::Div => disjoint(*x) && whole(*y),
            BinaryOp::Add | BinaryOp::Sub => disjoint(*x) && disjoint(*y),
            BinaryOp::Min | BinaryOp::Max => {
                let bound = match (disjoint(*x), disjoint(*y)) {
                    (true, true) => return Some(routes),
                    (true, false) => constant(trace, *y),
                    (false, true) => constant(trace, *x),
                    (false, false) => None,
                };
                bound.is_some_and(|c| match op {
                    BinaryOp::Min => c >= 0.0,
                    _ => c <= 0.0,
                })
            }
            BinaryOp::Mod
            | BinaryOp::Pow
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le => false,
        },
        Operation::Elemwise(Elemwise::Select { cond, a, b, .. }) => {
            whole(*cond) && disjoint(*a) && disjoint(*b)
        }
        Operation::Gather(Gather::SplitCols { .. } | Gather::ConcatCols { .. }) => {
            ins.iter().all(|v| disjoint(*v))
        }
        _ => false,
    };
    keeps.then_some(routes)
}

/// Whether `op` maps zero to zero.
fn fixes_zero(op: UnaryOp) -> bool {
    match op {
        UnaryOp::Neg
        | UnaryOp::Abs
        | UnaryOp::Sign
        | UnaryOp::Floor
        | UnaryOp::Sqrt
        | UnaryOp::Sin
        | UnaryOp::Atan
        | UnaryOp::Tanh
        | UnaryOp::Erf
        | UnaryOp::Silu
        | UnaryOp::Gelu { .. } => true,
        UnaryOp::Exp
        | UnaryOp::Log
        | UnaryOp::Recip
        | UnaryOp::Cos
        | UnaryOp::Rsqrt
        | UnaryOp::Sigmoid => false,
    }
}

/// The value of `v` where a fill makes it, the same in every element.
fn constant(trace: &Trace, v: ValueId) -> Option<f32> {
    let poem_ir::Def::Op(at) = trace.values.get(v.0 as usize)?.def else {
        return None;
    };
    match trace.nodes.get(at as usize)?.op {
        Operation::Elemwise(Elemwise::Fill { value, .. }) => Some(value),
        _ => None,
    }
}

/// An op being rewritten for one rank, and the values it reads.
struct At {
    tree: Tree,
    name: &'static str,
    ins: Vec<ValueId>,
}

impl At {
    fn all(&self, name: &str) -> Vec<ValueId> {
        tree::field(&self.tree, name)
            .map(tree::ids)
            .unwrap_or_default()
    }

    fn all_of(&self, names: &[&str]) -> Vec<ValueId> {
        names.iter().flat_map(|n| self.all(n)).collect()
    }

    fn one(&self, name: &str) -> Option<ValueId> {
        self.all(name).first().copied()
    }

    /// The disjoint sums `op` makes, if it makes any: a select over a bank
    /// the ranks cut by its experts ([`At::select_by_experts`]), or an op
    /// that keeps the disjoint sums it reads ([`kept_disjoint`]). An op that
    /// reads one and keeps it not reads it as the partial sum it is: a sum
    /// ([`Rule::Linear`]) adds it so, a fill reads only its rows, and any
    /// other op reads it whole.
    fn disjoint(
        &mut self,
        pass: &mut Pass,
        op: &Operation,
        rule: Rule,
        outs: usize,
    ) -> Result<Option<Vec<Dist>>, String> {
        if let Rule::Contract {
            act,
            w,
            experts: Some(experts),
            ..
        } = rule
            && let Some(bank) = self.one(w)
            && matches!(pass.weight_cut(bank)?, Some((0, _)))
        {
            return self
                .select_by_experts(pass, act, w, experts, outs)
                .map(Some);
        }
        let term = |v: ValueId| match pass.dist(v) {
            Ok(Dist::Whole) => Term::Whole,
            Ok(Dist::Disjoint { routes }) => Term::Disjoint(routes),
            _ => Term::Other,
        };
        if !self
            .ins
            .iter()
            .any(|v| matches!(term(*v), Term::Disjoint(_)))
        {
            return Ok(None);
        }
        if let Some(routes) = kept_disjoint(op, &pass.trace, term) {
            return Ok(Some(vec![Dist::Disjoint { routes }; outs]));
        }
        if !matches!(rule, Rule::Linear { .. } | Rule::Fill) {
            for v in self.ins.clone() {
                if matches!(pass.dist(v)?, Dist::Disjoint { .. }) {
                    self.make_whole(pass, v)?;
                }
            }
        }
        Ok(None)
    }

    /// A select over a bank the ranks cut along axis 0, its experts: each
    /// rank holds the whole experts of one even block of them, rank `r` the
    /// `r`-th, and makes the rows routed to those, zeros for the rest; the
    /// ranks' rows summed are the select's, a disjoint sum by its routes.
    /// Its `act` is read whole, or as the disjoint sum by the same routes it
    /// is: a row whose expert a rank holds is whole there, and a row whose
    /// expert it holds not it reads not.
    ///
    /// What a backend meets: in a rank's trace the bank is `[E / world, ..]`,
    /// its param and each of its planes cut `Split::Cut { axis: 0, .. }`;
    /// the select and the route feeding it are the one-rank trace's, its
    /// routes the global expert ids `0..E`; a route outside the rank's block
    /// yields a row of zeros.
    fn select_by_experts(
        &mut self,
        pass: &mut Pass,
        act: &str,
        w: &str,
        experts: &str,
        outs: usize,
    ) -> Result<Vec<Dist>, String> {
        self.whole_except(pass, &[act, w])?;
        let x = self.one(act).expect("a select reads its rows");
        let routes = self.one(experts).expect("a select reads its routes");
        match pass.dist(x)? {
            Dist::Whole => {}
            Dist::Disjoint { routes: by } if by == routes => {}
            _ => self.make_whole(pass, x)?,
        }
        Ok(vec![Dist::Disjoint { routes }; outs])
    }

    /// Every activation outside `keep` made whole.
    fn whole_except(&mut self, pass: &mut Pass, keep: &[&str]) -> Result<(), String> {
        let kept = self.all_of(keep);
        for v in self.ins.clone() {
            if !kept.contains(&v) && !pass.is_weight(v) && pass.cache_split(v).is_none() {
                self.make_whole(pass, v)?;
            }
        }
        Ok(())
    }

    fn make_whole(&mut self, pass: &mut Pass, v: ValueId) -> Result<(), String> {
        let whole = pass.whole(v)?;
        if whole != v {
            let swap = |id: ValueId| if id == v { whole } else { id };
            self.tree = tree::renumbered(std::mem::replace(&mut self.tree, Tree::Unit), &swap);
            for id in &mut self.ins {
                *id = swap(*id);
            }
        }
        Ok(())
    }

    /// An op on whole values reads no weight the ranks split, and a cache it
    /// reads is held as its `cache` allows for how its values are.
    fn check_state(&self, pass: &Pass, split: bool, cache: Cache) -> Result<(), String> {
        for v in &self.ins {
            if !split && pass.weight_cut(*v)?.is_some() {
                return Err(format!("`{}` reads a weight the ranks split", self.name));
            }
            if let Some(cut) = pass.cache_split(*v)
                && !cache.allows(cut, split)
            {
                return Err(format!(
                    "`{}` reads a cache {} while its values are {}",
                    self.name,
                    if cut {
                        "the ranks split"
                    } else {
                        "every rank holds whole"
                    },
                    if split { "split" } else { "whole" },
                ));
            }
        }
        Ok(())
    }

    fn reads_split_cache(&self, pass: &Pass) -> bool {
        self.ins.iter().any(|v| pass.cache_split(*v) == Some(true))
    }

    /// Each count in `names` made a rank's share; the kv head count only when
    /// `kv_split`, and then one head per group of ranks when there are fewer
    /// of them than ranks.
    fn scale(&mut self, pass: &Pass, names: &[&str], kv_split: bool) -> Result<(), String> {
        let world = i128::from(pass.world);
        let op = self.name;
        for (field, value) in tree::fields_mut(&mut self.tree) {
            if !names.contains(field) || *field == KV_HEADS && !kv_split {
                continue;
            }
            // A pair of counts: the query heads cut once per rank, the kv
            // heads as a kv head count is.
            if let Tree::Seq(pair) = value
                && let [Tree::Int(q), Tree::Int(kv)] = &mut pair[..]
            {
                let unsplit = format!("`{op}`.{field} of [{q}, {kv}] does not split {world} ways");
                let heads = u64::try_from(*kv).ok().filter(|h| *h > 0);
                let kv_parts = if kv_split {
                    Split::parts(heads, u64::from(pass.world))
                        .map(i128::from)
                        .map_err(|_| unsplit.clone())?
                } else {
                    1
                };
                if *q % world != 0 || *kv % kv_parts != 0 {
                    return Err(unsplit);
                }
                *q /= world;
                *kv /= kv_parts;
                continue;
            }
            let Tree::Int(n) = value else {
                return Err(format!("`{op}`.{field} is not a count"));
            };
            let unsplit = format!("`{op}`.{field} of {n} does not split {world} ways");
            let parts = if *field == KV_HEADS {
                let heads = u64::try_from(*n).ok().filter(|h| *h > 0);
                Split::parts(heads, u64::from(pass.world))
                    .map(i128::from)
                    .map_err(|_| unsplit.clone())?
            } else {
                world
            };
            if *n % parts != 0 || world % parts != 0 {
                return Err(unsplit);
            }
            *n /= parts;
        }
        Ok(())
    }

    /// Scales `gather.split_cols`'s `widths` according to how `x` is split across ranks.
    fn scale_split_cols(&mut self, pass: &Pass, held: &[Dist]) -> Result<(), String> {
        let world = i128::from(pass.world);
        let op = self.name;
        let Some((_, Tree::Seq(items))) = tree::fields_mut(&mut self.tree)
            .iter_mut()
            .find(|(f, _)| *f == "widths")
        else {
            return Err(format!("`{op}`.widths is missing"));
        };
        let widths: Vec<i128> = items
            .iter()
            .map(|t| match t {
                Tree::Int(n) => Ok(*n),
                _ => Err(format!("`{op}`.widths holds a non-integer")),
            })
            .collect::<Result<_, _>>()?;
        if let [Dist::Split(blocks)] = held {
            if blocks.len() == 1 {
                let parts = i128::from(blocks[0].parts.max(1));
                for (item, &w) in items.iter_mut().zip(&widths) {
                    if w % parts != 0 {
                        return Err(format!(
                            "`{op}`.widths element {w} does not split {parts} ways"
                        ));
                    }
                    *item = Tree::Int(w / parts);
                }
                return Ok(());
            }
            if let Some(groups) = partition_blocks(blocks, &widths) {
                for (item, group) in items.iter_mut().zip(groups) {
                    let share: u64 = group.iter().map(|b| b.width / b.parts.max(1)).sum();
                    *item = Tree::Int(i128::from(share));
                }
                return Ok(());
            }
        }
        for (item, &w) in items.iter_mut().zip(&widths) {
            if w % world != 0 {
                return Err(format!(
                    "`{op}`.widths element {w} does not split {world} ways"
                ));
            }
            *item = Tree::Int(w / world);
        }
        Ok(())
    }

    /// The `kv` an op appends to a cache, or attends to without one, is cut
    /// as the cache is, else as its kv head count is.
    fn check_kv_parts(&self, pass: &Pass, kv: &[&str]) -> Result<(), String> {
        let mut want = None;
        for v in &self.ins {
            if let Some(parts) = pass.cache_parts(*v)? {
                want = Some(parts);
            }
        }
        if kv.is_empty() {
            return Ok(());
        }
        let want = match (want, tree::field(&self.tree, KV_HEADS)) {
            (Some(parts), _) => parts,
            (None, Some(Tree::Int(n))) => {
                let n = u64::try_from(*n).map_err(|_| "a negative head count")?;
                Split::parts(Some(n), u64::from(pass.world))
                    .map_err(|why| format!("`{}`: {why}", self.name))?
            }
            (None, _) => return Ok(()),
        };
        for name in kv {
            for v in self.all(name) {
                if let Dist::Split(blocks) = pass.dist(v)?
                    && blocks.iter().any(|b| b.parts != want)
                {
                    return Err(format!(
                        "`{}` writes or reads kv `{name}` cut {:?} ways where its heads \
                         are cut {want} ways",
                        self.name,
                        blocks.iter().map(|b| b.parts).collect::<Vec<_>>(),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn partition_blocks<'a>(blocks: &'a [Block], widths: &[i128]) -> Option<Vec<&'a [Block]>> {
    let mut groups = Vec::with_capacity(widths.len());
    let mut start = 0;
    for &w in widths {
        let want = u64::try_from(w).ok()?;
        let mut acc = 0u64;
        let mut end = start;
        while end < blocks.len() && acc < want {
            acc += blocks[end].width;
            end += 1;
        }
        if acc != want || end == start {
            return None;
        }
        groups.push(&blocks[start..end]);
        start = end;
    }
    (start == blocks.len()).then_some(groups)
}

/// How the ranks hold output `out`, the `index`-th of `outs`, of an op
/// whose `followed` inputs they hold as `held`: as the input in its place
/// or the first one as wide, else as the block(s) of a lone packed input it
/// unpacks, else cut once per rank.
fn held_like(
    pass: &Pass,
    out: ValueId,
    index: usize,
    outs: &[ValueId],
    followed: &[ValueId],
    held: &[Dist],
) -> Result<Dist, String> {
    let count = outs.len();
    let Some(width) = pass.width(out) else {
        return Ok(Dist::Whole);
    };
    let same = |i: usize| pass.width(followed[i]) == Some(width);
    if index < followed.len() && same(index) {
        return Ok(held[index].clone());
    }
    if let Some(i) = (0..followed.len()).find(|i| same(*i)) {
        return Ok(held[i].clone());
    }
    // An output as wide as its inputs side by side holds their blocks in
    // their order.
    let widths: Option<u64> = followed.iter().map(|v| pass.width(*v)).sum();
    if followed.len() > 1
        && widths == Some(width)
        && let Some(blocks) = held
            .iter()
            .map(|d| match d {
                Dist::Split(blocks) => Some(blocks.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    {
        return Ok(Dist::Split(blocks.concat()));
    }
    if let [Dist::Split(blocks)] = held {
        if blocks.len() == count {
            // A lone packed input unpacked a block an output, the output cut as
            // its block is however wide the op lays it (padding each head).
            return Ok(Dist::Split(vec![Block {
                width,
                parts: blocks[index].parts,
            }]));
        }
        if let Some(out_widths) = outs
            .iter()
            .map(|o| pass.width(*o).map(i128::from))
            .collect::<Option<Vec<_>>>()
            && let Some(groups) = partition_blocks(blocks, &out_widths)
        {
            return Ok(Dist::Split(groups[index].to_vec()));
        }
    }
    if held.iter().all(|d| d.is_even(pass.world)) {
        return Ok(Dist::even(width, pass.world));
    }
    Err(format!(
        "an output of `{}` is {width} wide, which no input it follows is, and they \
         are held by groups of ranks alike",
        pass.maker(out),
    ))
}

#[cfg(test)]
mod tests {
    /// Every op name this file keys a rule on names an op: a rule under a
    /// name no op carries never applies, and its op falls to `Whole`.
    #[test]
    fn every_op_a_rule_names_is_an_op() {
        const GROUPS: [&str; 9] = [
            "attn",
            "linear",
            "elemwise",
            "gather",
            "collective",
            "sampling",
            "ssm",
            "fused",
            "conv",
        ];
        let quote = char::from(34);
        let named: Vec<&str> = include_str!("rules.rs")
            .split(quote)
            .skip(1)
            .step_by(2)
            .filter(|lit| {
                lit.split_once('.').is_some_and(|(group, op)| {
                    GROUPS.contains(&group)
                        && !op.is_empty()
                        && op
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                })
            })
            .collect();
        assert!(named.len() > 20, "the rules name {} ops", named.len());
        let stale: Vec<&&str> = named
            .iter()
            .filter(|name| !poem_ir::Operation::names_an_op(name))
            .collect();
        assert!(stale.is_empty(), "named by no op: {stale:?}");
    }
}
