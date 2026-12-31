//! Routed experts lowered onto the units' existing steps, with no expert kernel: the layer is the
//! gated sum of every expert, the unpicked ones gated by zero. The router's top `k` and weights
//! are a root region; the gate is expanded to each expert's columns by a matvec of constant ones;
//! gate, up and down are one matvec each over their bank; the gated activation is a root region.
//! The sum is exact (an unpicked expert adds zeros); its cost is a dense layer's of the experts'
//! width.

use poem_ir::{Dtype, Linear, Operation, RouteScore, Trace, ValueId};

use poem_compiler::fuse::chain::{Chain, In, Out};
use poem_loop::build::Ops;
use poem_loop::{Binary, Op, Reduce, Region, Shape, Unary};

type R<T> = Result<T, String>;

/// A value a routed layer's lowering makes that no trace node does: this bit, its route's node
/// above [`KINDS`], its kind below.
pub const SYNTH: u32 = 1 << 29;
const KINDS: u32 = 8;

/// What a synthetic value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The gate: an expert's weight, zero where unpicked (E, f32).
    Gate = 0,
    /// The gate, each expert's repeated over its intermediate columns (E x I, f32).
    Spread = 1,
    /// Every expert's gate projection (E x I, the bank's 16 bits).
    Gates = 2,
    /// Every expert's up projection (E x I).
    Ups = 3,
    /// The activation, gated (E x I).
    Acts = 4,
    /// The layer's input moved to the rows (H).
    Input = 5,
    /// The gate moved to the rows (E, f32).
    GateRows = 6,
    /// Not a route's: a grouped binary's narrow operand spread over its groups (the output's
    /// width, f32; [`super::unit::grouped`]).
    Broad = 7,
}

/// A grouped binary's result on the rows, before it moves to the columns (a query's).
pub const GROUPED_ROWS: u32 = 6;

/// The synthetic value `kind` (raw) at `node` (a concatenation's placed part `kind`).
#[must_use]
pub fn synth_raw(node: u32, kind: u32) -> ValueId {
    ValueId(SYNTH | (node * KINDS) | kind)
}

/// The synthetic value of `kind` of the route at `node`.
#[must_use]
pub fn synth(node: u32, kind: Kind) -> ValueId {
    ValueId(SYNTH | (node * KINDS) | kind as u32)
}

/// The experts' activation: gated (a gated unit's, over its gate, times its up) or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Silu,
    GeluTanh,
    /// relu(x)², over the up alone (no gate).
    Relu2,
    /// No activation: a lone head, the route's one pick selecting one bank's expert, its select
    /// the layer (csm's codebook heads). Its input tiled over the experts and gated, the bank
    /// the down projection's `[E, N, H]` (its `inter` the input's width).
    Head,
}

/// A routed layer's nodes and widths.
#[derive(Clone, Debug)]
pub struct Group {
    pub route: u32,
    /// Every node the lowering stands for (the route, the selects, the activation, the
    /// combine).
    pub nodes: Vec<u32>,
    pub logits: ValueId,
    pub bias: Option<ValueId>,
    /// A per-expert gain on the picked weights.
    pub scale: Option<ValueId>,
    pub experts: u32,
    pub top_k: u32,
    pub score: RouteScore,
    /// The layer's input (the selects' first `x`) and its width.
    pub x: ValueId,
    pub hidden: u32,
    /// The gate's and the up's bank, each expert's rows `stride` apart from `off` (a gate | up
    /// bank's halves: stride `2 I`), and the down bank `[E, H, I]`; no gate for a non-gated
    /// activation's experts.
    pub gate: Option<(ValueId, u32, u32)>,
    pub up: (ValueId, u32, u32),
    pub down: ValueId,
    pub inter: u32,
    pub act: Act,
    /// The combine's output.
    pub y: ValueId,
    pub dtype: Dtype,
}

fn width(trace: &Trace, v: ValueId) -> u32 {
    match trace.values.get(v.0 as usize).map(|d| &d.ty) {
        Some(poem_ir::Ty::Tensor { shape, .. }) => match shape.last() {
            Some(poem_ir::Dim::Const(n)) => *n as u32,
            _ => 0,
        },
        _ => 0,
    }
}

fn dtype(trace: &Trace, v: ValueId) -> Dtype {
    match trace.values.get(v.0 as usize).map(|d| &d.ty) {
        Some(poem_ir::Ty::Tensor { dtype, .. }) => *dtype,
        _ => Dtype::F32,
    }
}

/// The routed layer the route at `node` starts, read off the nodes after it in `nodes`;
/// refused by what it states that the lowering does not take.
pub fn group(trace: &Trace, node: u32, nodes: &[u32]) -> R<Group> {
    let refuse = |what: &str| format!("node {node}: linear.moe_route {what}");
    let Operation::Linear(Linear::MoeRoute {
        ids,
        table,
        logits,
        bias,
        scale,
        experts,
        top_k,
        score,
        groups,
        routes,
        weights,
    }) = &trace.nodes[node as usize].op
    else {
        return Err(refuse("is no route"));
    };
    if ids.is_some() || table.is_some() {
        return Err(refuse("by ids or a table"));
    }
    if groups.is_some() {
        return Err(refuse("limited to its best groups"));
    }
    match score {
        RouteScore::Softmax if bias.is_none() => {}
        RouteScore::Sigmoid { .. } => {}
        s => return Err(refuse(&format!("scored {s:?}"))),
    }
    let after = |pick: &dyn Fn(&Operation) -> bool| {
        nodes
            .iter()
            .copied()
            .find(|&n| n > node && pick(&trace.nodes[n as usize].op))
    };
    let plain = |op: &Operation, r: ValueId| {
        matches!(op, Operation::Linear(Linear::IndexedMatmul {
            routes, bias: None, input_scales: None, quantized: false, quant: None, ..
        }) if *routes == r)
    };
    let s1 = after(&|op| plain(op, *routes)).ok_or_else(|| refuse("selects no plain bank"))?;
    let select = |n: u32| match &trace.nodes[n as usize].op {
        Operation::Linear(Linear::IndexedMatmul { x, bank, y, .. }) => (*x, *bank, *y),
        _ => unreachable!(),
    };
    let (x, b1, y1) = select(s1);
    // a lone head: no other select of the route, no combine of this one
    let others = nodes
        .iter()
        .any(|&n| n > s1 && plain(&trace.nodes[n as usize].op, *routes));
    let combined = nodes.iter().any(|&n| {
        matches!(&trace.nodes[n as usize].op,
            Operation::Linear(Linear::WeightedSum { routed, .. }) if *routed == y1)
    });
    if !others && !combined {
        // (one pick of a softmax: its weight exactly one, so the gated sum is the select)
        if *top_k != 1 || !matches!(score, RouteScore::Softmax) || scale.is_some() {
            return Err(refuse(&format!(
                "selects one bank by {top_k} picks of {score:?}: one pick of a softmax alone"
            )));
        }
        let h = width(trace, x);
        return Ok(Group {
            route: node,
            nodes: vec![node, s1],
            logits: *logits,
            bias: *bias,
            scale: *scale,
            experts: *experts,
            top_k: *top_k,
            score: *score,
            x,
            hidden: h,
            gate: None,
            up: (b1, 0, 0),
            down: b1,
            inter: h,
            act: Act::Head,
            y: y1,
            dtype: dtype(trace, y1),
        });
    }
    // the experts' activation over their gate | up rows (one bank, its halves), or over a gate
    // and an up selected apart (a bank each), or a non-gated relu^2 over the up alone
    let relu2_seq = || -> Option<(Vec<u32>, ValueId)> {
        let c0 = after(
            &|op| matches!(op, Operation::Elemwise(poem_ir::Elemwise::Cast { x, .. }) if *x == y1),
        )?;
        let Operation::Elemwise(poem_ir::Elemwise::Cast { y: xf, .. }) =
            &trace.nodes[c0 as usize].op
        else {
            return None;
        };
        let fill = after(
            &|op| matches!(op, Operation::Elemwise(poem_ir::Elemwise::Fill { like, value, width: 1, .. }) if *like == *xf && *value == 0.0),
        )?;
        let Operation::Elemwise(poem_ir::Elemwise::Fill { y: zero, .. }) =
            &trace.nodes[fill as usize].op
        else {
            return None;
        };
        let max_n = after(
            &|op| matches!(op, Operation::Elemwise(poem_ir::Elemwise::Binary { x, y, op: poem_ir::BinaryOp::Max, .. }) if *x == *xf && *y == *zero),
        )?;
        let Operation::Elemwise(poem_ir::Elemwise::Binary { z: r, .. }) =
            &trace.nodes[max_n as usize].op
        else {
            return None;
        };
        let mul_n = after(
            &|op| matches!(op, Operation::Elemwise(poem_ir::Elemwise::Binary { x, y, op: poem_ir::BinaryOp::Mul, .. }) if *x == *r && *y == *r),
        )?;
        let Operation::Elemwise(poem_ir::Elemwise::Binary { z: sq, .. }) =
            &trace.nodes[mul_n as usize].op
        else {
            return None;
        };
        let c1 = after(
            &|op| matches!(op, Operation::Elemwise(poem_ir::Elemwise::Cast { x, .. }) if *x == *sq),
        )?;
        let Operation::Elemwise(poem_ir::Elemwise::Cast { y: a, .. }) =
            &trace.nodes[c1 as usize].op
        else {
            return None;
        };
        Some((vec![c0, fill, max_n, mul_n, c1], *a))
    };
    let (act_nodes, a, mut i, gate_half, mut up_half, s_up, act) =
        if let Some((rnodes, a)) = relu2_seq() {
            // (its width the down bank's [E, H, I] last, below)
            (rnodes, a, 0, None, (b1, 0, 0), None, Act::Relu2)
        } else {
            let (glu_at, glu_len, m) = (s1 as usize + 1..trace.nodes.len())
                .find_map(|at| {
                    let (len, m) = poem_ir::decode_glu_prefix(&trace.nodes[at..], &trace.values)?;
                    (m.weights.is_none()
                        && m.limit.is_none()
                        && (m.packed == Some(y1) || (m.gate == Some(y1) && m.up.is_some())))
                    .then_some((at, len, m))
                })
                .ok_or_else(|| refuse("activates its experts by no plain gated unit"))?;
            let i = m.intermediate;
            let a = m.y;
            let (gate_half, up_half, s_up) = if m.packed.is_some() {
                ((b1, 2 * i, 0), (b1, 2 * i, i), None)
            } else {
                let u = m.up.ok_or_else(|| refuse("activates no up"))?;
                let su = after(&|op| {
                    plain(op, *routes)
                        && matches!(op, Operation::Linear(Linear::IndexedMatmul { x: sx, y, .. })
                        if *y == u && *sx == x)
                })
                .ok_or_else(|| refuse("selects its up apart from its input"))?;
                let (_, b2, _) = select(su);
                ((b1, i, 0), (b2, i, 0), Some(su))
            };
            let act = match m.act {
                poem_ir::GluAct::Swiglu => Act::Silu,
                poem_ir::GluAct::GegluTanh => Act::GeluTanh,
                a => return Err(refuse(&format!("activates its experts by {a:?}"))),
            };
            let gnodes: Vec<u32> = (glu_at..glu_at + glu_len).map(|n| n as u32).collect();
            (gnodes, a, i, Some(gate_half), up_half, s_up, act)
        };
    let s2 = after(&|op| {
        plain(op, *routes)
            && matches!(op, Operation::Linear(Linear::IndexedMatmul { x, .. }) if *x == a)
    })
    .ok_or_else(|| refuse("projects its experts down by no plain bank"))?;
    let Operation::Linear(Linear::IndexedMatmul {
        bank: down, y: dn, ..
    }) = &trace.nodes[s2 as usize].op
    else {
        unreachable!()
    };
    if act == Act::Relu2 {
        i = width(trace, *down);
        up_half = (b1, i, 0);
    }
    let comb = after(&|op| {
        matches!(op, Operation::Linear(Linear::WeightedSum { routed, weights: Some(w),
            shared: None, .. }) if routed == dn && w == weights)
    })
    .ok_or_else(|| refuse("combines its experts other than by its weights alone"))?;
    let Operation::Linear(Linear::WeightedSum { y, .. }) = &trace.nodes[comb as usize].op else {
        unreachable!()
    };
    let mut nodes = vec![node, s1];
    nodes.extend(s_up);
    nodes.extend(act_nodes);
    nodes.extend([s2, comb]);
    Ok(Group {
        route: node,
        nodes,
        logits: *logits,
        bias: *bias,
        scale: *scale,
        experts: *experts,
        top_k: *top_k,
        score: *score,
        x,
        hidden: width(trace, x),
        gate: gate_half,
        up: up_half,
        down: *down,
        inter: i,
        act,
        y: *y,
        dtype: dtype(trace, *y),
    })
}

type GroupCache = std::collections::HashMap<(usize, usize, usize, u32), Option<Group>>;

thread_local! {
    /// [`whole_group`]'s answers: (trace, its nodes, its values, the route) -> its group.
    static GROUPS: std::cell::RefCell<GroupCache> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Forgets [`whole_group`]'s answers (a trace's lowering starts).
pub fn forget_groups() {
    GROUPS.with(|c| c.borrow_mut().clear());
}

/// The routed layer of the route at `node` over every node of `trace` ([`group`]), once a
/// route: [`ty`] asks it of each synthetic value's width.
fn whole_group(trace: &Trace, node: u32) -> Option<Group> {
    let key = (
        std::ptr::from_ref(trace) as usize,
        trace.nodes.len(),
        trace.values.len(),
        node,
    );
    if let Some(g) = GROUPS.with(|c| c.borrow().get(&key).cloned()) {
        return g;
    }
    let nodes: Vec<u32> = (0..trace.nodes.len() as u32).collect();
    let g = group(trace, node, &nodes).ok();
    GROUPS.with(|c| c.borrow_mut().insert(key, g.clone()));
    g
}

/// A synthetic value's width and dtype.
#[must_use]
pub fn ty(trace: &Trace, v: ValueId) -> Option<(u32, Dtype)> {
    if v.0 & SYNTH == 0 {
        return None;
    }
    let raw = v.0 & !SYNTH;
    let (node, kind) = (raw / KINDS, raw % KINDS);
    // (a concatenation's placed parts: its width, f32)
    if let Some(n) = trace.nodes.get(node as usize)
        && let Operation::Gather(poem_ir::Gather::ConcatCols { y, .. }) = &n.op
    {
        let poem_ir::Ty::Tensor { shape, .. } = &trace.values[y.0 as usize].ty else {
            return None;
        };
        let Some(poem_ir::Dim::Const(w)) = shape.last() else {
            return None;
        };
        return Some((*w as u32, Dtype::F32));
    }
    if kind == GROUPED_ROWS
        && let Some((_, _, w)) = super::unit::grouped(trace, node)
    {
        return Some((w, Dtype::F32));
    }
    if kind == Kind::Broad as u32 {
        let (_, _, w) = super::unit::grouped(trace, node)?;
        return Some((w, Dtype::F32));
    }
    // (a Mamba-2's own: super::mamba)
    if let Some(t) = super::mamba::ty(trace, node, kind) {
        return Some(t);
    }
    let g = whole_group(trace, node)?;
    let ei = g.experts * g.inter;
    let narrow = dtype(trace, g.up.0);
    Some(match kind {
        0 | 6 => (g.experts, Dtype::F32),
        1 => (ei, Dtype::F32),
        2..=4 => (
            ei,
            if narrow == Dtype::F16 {
                Dtype::F16
            } else {
                Dtype::Bf16
            },
        ),
        _ => (g.hidden, dtype(trace, g.x)),
    })
}

/// `value` as a region reads it: each row its own, or (`every` past 0) one row
/// of `every` elements every row reads.
fn input(value: ValueId, dtype: Dtype, every: u32) -> In {
    In {
        value,
        dtype,
        shared: every > 0,
        every,
        one: false,
        each: false,
        by: None,
        from: 0,
    }
}

/// The router's region: the logits (and the pick bias) in, the gate out.
pub fn router(trace: &Trace, g: &Group) -> R<Chain> {
    let mut b = Ops::new(1 + u32::from(g.bias.is_some()) + u32::from(g.scale.is_some()));
    let gain = 1 + u32::from(g.bias.is_some());
    let logits = 0;
    let sigmoid = |b: &mut Ops, t: u32| {
        let one = b.f32(1.0);
        let neg = b.push(Op::Unary(Unary::Neg, t));
        let e = b.push(Op::Unary(Unary::Exp, neg));
        let den = b.push(Op::Binary(Binary::Add, one, e));
        b.push(Op::Unary(Unary::Recip, den))
    };
    let s = match g.score {
        RouteScore::Sigmoid { .. } => sigmoid(&mut b, logits),
        _ => logits,
    };
    let key = match g.bias {
        Some(_) => b.push(Op::Binary(Binary::Add, s, 1)),
        None => s,
    };
    // the top k keys, one a round: the largest, the lowest expert holding it on a tie (as a
    // route picks), that one out of the next rounds
    let top = b.push(Op::Reduce(Reduce::Max, logits));
    let col = b.push(Op::Column);
    let col = b.push(Op::Cast(col, poem_loop::Elem::F32));
    let (lowest, past) = (b.f32(-3.0e38), b.f32(3.0e38));
    let (one, zero) = (b.f32(1.0), b.f32(0.0));
    let (mut left, mut mask) = (key, zero);
    for _ in 0..g.top_k {
        let m = b.push(Op::Reduce(Reduce::Max, left));
        let at = b.push(Op::Binary(Binary::Eq, left, m));
        let cand = b.push(Op::Select(at, col, past));
        let first = b.push(Op::Reduce(Reduce::Min, cand));
        let hit = b.push(Op::Binary(Binary::Eq, col, first));
        mask = b.push(Op::Select(hit, one, mask));
        left = b.push(Op::Select(hit, lowest, left));
    }
    let gate = match g.score {
        RouteScore::Sigmoid {
            renormalize,
            scaling,
        } => {
            let w = b.push(Op::Binary(Binary::Mul, mask, s));
            let w = if renormalize {
                let sum = b.push(Op::Reduce(Reduce::Sum, w));
                b.push(Op::Binary(Binary::Div, w, sum))
            } else {
                w
            };
            if scaling == 1.0 {
                w
            } else {
                let k = b.f32(scaling);
                b.push(Op::Binary(Binary::Mul, w, k))
            }
        }
        // the softmax over the picked logits (the largest the reference)
        _ => {
            let d = b.push(Op::Binary(Binary::Sub, logits, top));
            let e = b.push(Op::Unary(Unary::Exp, d));
            let w = b.push(Op::Binary(Binary::Mul, mask, e));
            let sum = b.push(Op::Reduce(Reduce::Sum, w));
            b.push(Op::Binary(Binary::Div, w, sum))
        }
    };
    // the per-expert gain on the picked weights
    let gate = match g.scale {
        Some(_) => b.push(Op::Binary(Binary::Mul, gate, gain)),
        None => gate,
    };
    let mut ins = vec![input(g.logits, dtype(trace, g.logits), 0)];
    let mut params = vec![Shape::Row];
    for w in [g.bias, g.scale].into_iter().flatten() {
        ins.push(input(w, dtype(trace, w), g.experts));
        params.push(Shape::Row);
    }
    let region = Region {
        width: g.experts,
        params,
        ops: b.ops,
        results: vec![gate],
        rounds: Vec::new(),
    };
    region
        .types()
        .map_err(|e| format!("node {}: the router's region: {e:?}", g.route))?;
    Ok(Chain {
        nodes: vec![g.route],
        ins,
        outs: vec![Out {
            value: synth(g.route, Kind::Gate),
            dtype: Dtype::F32,
        }],
        region,
    })
}

/// The experts' activation, gated: `act(gates) · ups · spread`, rounded as the activation's
/// output is, then as the down projection's input.
pub fn activation(g: &Group, narrow: Dtype) -> R<Chain> {
    // the parameters: the gates (a gated activation's), the ups, the spread gate
    let gated = g.gate.is_some();
    let mut b = Ops::new(if gated { 3 } else { 2 });
    let (gate, up, spread) = if gated { (0, 1, 2) } else { (0, 0, 1) };
    let a = match g.act {
        Act::Silu => {
            let one = b.f32(1.0);
            let neg = b.push(Op::Unary(Unary::Neg, gate));
            let e = b.push(Op::Unary(Unary::Exp, neg));
            let den = b.push(Op::Binary(Binary::Add, one, e));
            let s = b.push(Op::Unary(Unary::Recip, den));
            b.push(Op::Binary(Binary::Mul, gate, s))
        }
        Act::GeluTanh => {
            // 0.5 t (1 + tanh(√(2/π) (t + 0.044715 t³)))
            let t3 = b.push(Op::Binary(Binary::Mul, gate, gate));
            let t3 = b.push(Op::Binary(Binary::Mul, t3, gate));
            let c = b.f32(0.044_715);
            let inner = b.push(Op::Fma(t3, c, gate));
            let k = b.f32(0.797_884_6);
            let inner = b.push(Op::Binary(Binary::Mul, inner, k));
            let th = b.push(Op::Unary(Unary::Tanh, inner));
            let one = b.f32(1.0);
            let th = b.push(Op::Binary(Binary::Add, th, one));
            let half = b.f32(0.5);
            let h = b.push(Op::Binary(Binary::Mul, gate, half));
            b.push(Op::Binary(Binary::Mul, h, th))
        }
        // relu(t)² over the up alone
        Act::Relu2 => {
            let zero = b.f32(0.0);
            let r = b.push(Op::Binary(Binary::Max, up, zero));
            b.push(Op::Binary(Binary::Mul, r, r))
        }
        // a lone head's input, tiled over the experts (its ups), as it is
        Act::Head => up,
    };
    let act = if gated {
        b.push(Op::Binary(Binary::Mul, a, up))
    } else {
        a
    };
    let out = b.push(Op::Binary(Binary::Mul, act, spread));
    let region = Region {
        width: g.experts * g.inter,
        params: vec![Shape::Row; if gated { 3 } else { 2 }],
        ops: b.ops,
        results: vec![out],
        rounds: vec![(act, narrow), (out, narrow)],
    };
    region
        .types()
        .map_err(|e| format!("node {}: the experts' activation: {e:?}", g.route))?;
    let mut ins = Vec::new();
    if gated {
        ins.push(input(synth(g.route, Kind::Gates), narrow, 0));
    }
    ins.push(input(synth(g.route, Kind::Ups), narrow, 0));
    ins.push(input(synth(g.route, Kind::Spread), Dtype::F32, 0));
    Ok(Chain {
        nodes: vec![g.route],
        ins,
        outs: vec![Out {
            value: synth(g.route, Kind::Acts),
            dtype: narrow,
        }],
        region,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_loop::interp::{Arg, eval};

    fn group(score: RouteScore, bias: bool, scale: bool) -> Group {
        Group {
            route: 7,
            nodes: vec![7],
            logits: ValueId(0),
            bias: bias.then_some(ValueId(1)),
            scale: scale.then_some(ValueId(2)),
            experts: 8,
            top_k: 3,
            score,
            x: ValueId(0),
            hidden: 16,
            gate: Some((ValueId(3), 8, 0)),
            up: (ValueId(3), 8, 4),
            down: ValueId(4),
            inter: 4,
            act: Act::Silu,
            y: ValueId(5),
            dtype: Dtype::Bf16,
        }
    }

    /// The route the reference takes: the top k (the lower expert first on a tie) of the keys,
    /// their weights as the score states them, a gate an expert.
    fn reference(
        l: &[f32],
        bias: Option<&[f32]>,
        gain: Option<&[f32]>,
        score: RouteScore,
        k: usize,
    ) -> Vec<f32> {
        let s: Vec<f32> = match score {
            RouteScore::Sigmoid { .. } => l.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect(),
            _ => l.to_vec(),
        };
        let mut key: Vec<f32> = (0..l.len())
            .map(|i| s[i] + bias.map_or(0.0, |b| b[i]))
            .collect();
        let mut picks = Vec::new();
        for _ in 0..k {
            let (at, _) = key
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            picks.push(at);
            key[at] = f32::MIN;
        }
        let mut g = vec![0.0f32; l.len()];
        match score {
            RouteScore::Sigmoid {
                renormalize,
                scaling,
            } => {
                let sum: f32 = picks.iter().map(|&p| s[p]).sum();
                for &p in &picks {
                    g[p] = if renormalize { s[p] / sum } else { s[p] } * scaling;
                }
            }
            _ => {
                let m = picks.iter().map(|&p| l[p]).fold(f32::MIN, f32::max);
                let sum: f32 = picks.iter().map(|&p| (l[p] - m).exp()).sum();
                for &p in &picks {
                    g[p] = (l[p] - m).exp() / sum;
                }
            }
        }
        if let Some(w) = gain {
            for (x, w) in g.iter_mut().zip(w) {
                *x *= w;
            }
        }
        g
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= 1e-5 * (1.0 + y.abs()))
    }

    /// The router's region picks and weighs as the route does: a softmax over the picked logits
    /// (with a per-expert gain), a biased sigmoid renormalized and scaled; a tie at the cut
    /// picks the lower expert alone.
    #[test]
    fn the_routers_region_picks_and_weighs_as_the_route() {
        // (the trace states only the values' dtypes)
        let trace = poem_compiler::catalog::parse("qwen3(size=0p6b)-bf16-kv-bf16-l1")
            .expect("a catalog model")
            .trace(poem_ir::Platform::Cerebras);
        let l = vec![0.3, -1.2, 2.5, 0.3, 1.1, 0.3, -0.4, 0.9];
        let bias = vec![0.0, 0.5, -0.2, 0.0, 0.1, 0.0, 0.3, -0.1];
        let gain = vec![1.5, 0.5, 2.0, 1.0, 0.25, 1.0, 3.0, 1.0];
        let cases = [
            (RouteScore::Softmax, false, false),
            (RouteScore::Softmax, false, true),
            (
                RouteScore::Sigmoid {
                    renormalize: true,
                    scaling: 2.5,
                },
                true,
                false,
            ),
            (
                RouteScore::Sigmoid {
                    renormalize: false,
                    scaling: 1.0,
                },
                false,
                false,
            ),
        ];
        for (score, b, s) in cases {
            let g = group(score, b, s);
            let c = router(&trace, &g).unwrap_or_else(|e| panic!("{e}"));
            let mut args = vec![Arg::Row(l.clone())];
            if b {
                args.push(Arg::Row(bias.clone()));
            }
            if s {
                args.push(Arg::Row(gain.clone()));
            }
            let got = eval(&c.region, &args).unwrap_or_else(|e| panic!("{e}"));
            let want = reference(&l, b.then_some(&bias[..]), s.then_some(&gain[..]), score, 3);
            assert!(close(&got[0], &want), "{score:?}: {:?} vs {want:?}", got[0]);
        }
        // three logits tied at 0.3 past the top two: the lowest of them (expert 0) alone
        let g = group(RouteScore::Softmax, false, false);
        let c = router(&trace, &g).unwrap();
        let tied = vec![0.3, -1.2, 2.5, 0.3, 1.1, 0.3, -0.4, 0.3];
        let got = eval(&c.region, &[Arg::Row(tied)]).unwrap();
        let picked: Vec<usize> = (0..8).filter(|&i| got[0][i] != 0.0).collect();
        assert_eq!(picked, [0, 2, 4]);
    }
}
