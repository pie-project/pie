//! Canonical match-time [`BoundCall`] construction for all 61 fusion symbols.
//!
//! Populates `Realization::call` directly from each matched [`Match`] so
//! backends (`backend-cuda`, `backend-metal`, `backend-gpu`, `backend-xla`) and
//! drop-in kernels never re-parse `&trace.nodes[cover.span]` at dispatch time.
//!
//! Slot positions (`ins`, `outs`, `attrs`) are fixed per symbol across all
//! pattern alternatives (`alt`) and weight formats (`Def::Bank` unifies
//! multi-plane quantized weights onto a single `ValueId`).

use poem_ir::{
    ActQuant, Attn, BoundAttr, BoundCall, Elemwise, Gather, GluAct, IndexScore, Linear, Node,
    NormAxis, NormWeight, Operation, ReduceAxis, RouteScore, Ssm, Turn, ValueId, Yarn,
};

use super::Match;

fn opt_u32(v: Option<u32>) -> BoundAttr {
    v.map_or(BoundAttr::None, BoundAttr::U32)
}

fn opt_f32(v: Option<f32>) -> BoundAttr {
    v.map_or(BoundAttr::None, BoundAttr::F32)
}

fn quant_str(q: Option<ActQuant>) -> BoundAttr {
    match q {
        None => BoundAttr::None,
        Some(ActQuant::Nvfp4) => BoundAttr::Str("nvfp4".into()),
        Some(ActQuant::E4m3 { gran: 128 }) => BoundAttr::Str("e4m3_128".into()),
        Some(ActQuant::E4m3 { gran: 32 }) => BoundAttr::Str("e4m3_32".into()),
        Some(ActQuant::E4m3 { gran }) => BoundAttr::Str(format!("e4m3_{gran}")),
    }
}

fn glu_attrs(act: GluAct, limit: Option<f32>, inter: u32) -> [BoundAttr; 5] {
    let (name, param, up_cap) = match act {
        GluAct::Swiglu => ("swiglu", None, None),
        GluAct::SwigluAlpha { alpha } => ("swiglu_alpha", Some(alpha), None),
        GluAct::GegluTanh => ("geglu_tanh", None, None),
        GluAct::Situ { beta, up_cap } => ("situ", Some(beta), up_cap),
    };
    [
        BoundAttr::Str(name.into()),
        opt_f32(param),
        opt_f32(up_cap),
        opt_f32(limit),
        BoundAttr::U32(inter),
    ]
}

/// A tail turn's YaRN as the packs read it: its factor and the pairs its ramp
/// runs between ([`Yarn::ramp`]); none where it stretches nothing.
fn push_yarn(attrs: &mut Vec<BoundAttr>, yarn: Option<Yarn>, dim: u32, theta: f32) {
    let ramp = yarn
        .filter(|y| y.factor > 1.0)
        .map(|y| (y.factor, y.ramp(dim, theta)));
    attrs.push(opt_f32(ramp.map(|(factor, _)| factor)));
    attrs.push(opt_f32(ramp.map(|(_, (low, _))| low)));
    attrs.push(opt_f32(ramp.map(|(_, (_, high))| high)));
}

/// The first RMSNorm in `nodes`, its axis read with the weight's shape: a
/// per-head reduction under a weight wider than a head (a `[G, D]` gain, one
/// row a group) is `NormAxis::Group`, which a per-head launch would read as
/// the first group's row for every group.
fn find_rmsnorm(nodes: &[Node], values: &[poem_ir::ValueDecl]) -> Option<poem_ir::RmsnormMatch> {
    for i in 0..nodes.len() {
        if let Some((_, rm)) = poem_ir::decode_rmsnorm_prefix(&nodes[i..], values) {
            return Some(rm);
        }
    }
    None
}

/// Every RMSNorm in `nodes`, in order, each axis read as [`find_rmsnorm`]
/// reads it.
fn all_rmsnorms(nodes: &[Node], values: &[poem_ir::ValueDecl]) -> Vec<poem_ir::RmsnormMatch> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < nodes.len() {
        if let Some((len, rm)) = poem_ir::decode_rmsnorm_prefix(&nodes[i..], values) {
            out.push(rm);
            i += len;
        } else {
            i += 1;
        }
    }
    out
}

fn find_glu(nodes: &[Node], values: &[poem_ir::ValueDecl]) -> Option<poem_ir::GluMatch> {
    for i in 0..nodes.len() {
        if let Some((_, gm)) = poem_ir::decode_glu_prefix(&nodes[i..], values) {
            return Some(gm);
        }
    }
    poem_ir::decode_glu(nodes, values)
}

fn find_hc_rmsnorm_eps(nodes: &[Node]) -> f32 {
    // `hc_rmsnorm_f32` is a 9-node sequence where node[5] is `Fill { value: eps }`
    // right before `Binary(Add)` and `Unary(Rsqrt)`.
    for w in nodes.windows(3) {
        if let (
            Operation::Elemwise(Elemwise::Fill { value: eps, .. }),
            Operation::Elemwise(Elemwise::Binary {
                op: poem_ir::BinaryOp::Add,
                ..
            }),
            Operation::Elemwise(Elemwise::Unary {
                op: poem_ir::UnaryOp::Rsqrt,
                ..
            }),
        ) = (&w[0].op, &w[1].op, &w[2].op)
        {
            return *eps;
        }
    }
    1e-6
}

fn find_hc_collapse_eps(nodes: &[Node]) -> f32 {
    for w in nodes.windows(2) {
        if let (
            Operation::Elemwise(Elemwise::Unary {
                op: poem_ir::UnaryOp::Sigmoid,
                ..
            }),
            Operation::Elemwise(Elemwise::Fill { value: eps, .. }),
        ) = (&w[0].op, &w[1].op)
        {
            return *eps;
        }
    }
    1e-6
}

/// A hyper-connection gate's `(streams, gate_eps, alpha, sinkhorn, comb)`,
/// read off its nodes by what each reads, not by where it sits: the pre
/// gate `sigmoid(..) + gate_eps` and the post gate `sigmoid(..) * alpha`,
/// each constant the `Fill` its sum or product reads (a lib helper fills
/// its eps before the gates, the Rust builder after the first), and `m`
/// the width of the `iota(m)` the pre gate's logits gather their columns
/// by. Past the post gate, up to the next gate's sigmoid, the identity
/// combine's `Eq` marks the independent form; else its divisions count the
/// Sinkhorn rounds. `None` where the nodes are no gate: the span is
/// declined, never bound at a guess.
fn find_hc_gates_attrs(nodes: &[Node]) -> Option<(u32, f32, f32, u32, bool)> {
    let made = |v: ValueId| {
        nodes.iter().find(|n| {
            let mut outs = Vec::new();
            poem_ir::Operands::outputs(&n.op, &mut outs);
            outs.contains(&v)
        })
    };
    let fill = |v: ValueId| match made(v).map(|n| &n.op) {
        Some(Operation::Elemwise(Elemwise::Fill { value, .. })) => Some(*value),
        _ => None,
    };
    // The constant `op` folds into `of`'s value, and the node's place.
    let folded = |rest: &[Node], of: ValueId, op: poem_ir::BinaryOp| {
        rest.iter().enumerate().find_map(|(k, n)| match n.op {
            Operation::Elemwise(Elemwise::Binary { x, y, op: o, .. }) if o == op => {
                let other = if x == of {
                    y
                } else if y == of {
                    x
                } else {
                    return None;
                };
                fill(other).map(|c| (c, k))
            }
            _ => None,
        })
    };
    // The width of the `iota` the logits `x` gather their columns by: back
    // through the sums and products that make them to a `Peer` whose index
    // an `Iota` makes (not into what it gathers from, whose own iotas are
    // another op's).
    let gathered_by = |x: ValueId| {
        let mut todo = vec![x];
        let mut seen = Vec::new();
        while let Some(v) = todo.pop() {
            if seen.contains(&v) {
                continue;
            }
            seen.push(v);
            match made(v).map(|n| &n.op) {
                Some(Operation::Elemwise(Elemwise::Peer { at, .. })) => {
                    if let Some(Operation::Elemwise(Elemwise::Iota { width, .. })) =
                        made(*at).map(|n| &n.op)
                    {
                        return Some(*width);
                    }
                }
                Some(Operation::Elemwise(Elemwise::Binary { x, y, .. })) => {
                    todo.extend([*x, *y]);
                }
                _ => {}
            }
        }
        None
    };
    let sigmoids: Vec<(usize, ValueId, ValueId)> = (nodes.iter().enumerate())
        .filter_map(|(k, n)| match n.op {
            Operation::Elemwise(Elemwise::Unary {
                op: poem_ir::UnaryOp::Sigmoid,
                x,
                y,
                ..
            }) => Some((k, x, y)),
            _ => None,
        })
        .collect();
    for (g, &(at_pre, logits, pre)) in sigmoids.iter().enumerate() {
        let Some(&(at_post, _, post)) = sigmoids.get(g + 1) else {
            break;
        };
        let rest = &nodes[at_pre + 1..];
        let Some(m) = gathered_by(logits) else {
            continue;
        };
        let Some((gate_eps, _)) = folded(rest, pre, poem_ir::BinaryOp::Add) else {
            continue;
        };
        let after_post = &nodes[at_post + 1..];
        let Some((alpha, at)) = folded(after_post, post, poem_ir::BinaryOp::Mul) else {
            continue;
        };
        // (the gate's own tail: up to the next gate's sigmoid)
        let end = sigmoids.get(g + 2).map_or(nodes.len(), |&(k, _, _)| k);
        let tail = &nodes[(at_post + 1 + at + 1).min(end)..end];
        let binary = |op: poem_ir::BinaryOp| {
            tail.iter()
                .filter(|n| {
                    matches!(n.op, Operation::Elemwise(Elemwise::Binary { op: o, .. }) if o == op)
                })
                .count()
        };
        if binary(poem_ir::BinaryOp::Eq) > 0 {
            return Some((m, gate_eps, alpha, 0, false));
        }
        // `gates(comb=true)` emits 1 softmax div + 1 col_norm div +
        // 2 * (sinkhorn - 1) divs = 2 * sinkhorn total divs.
        let sinkhorn = (binary(poem_ir::BinaryOp::Div) / 2).max(1) as u32;
        return Some((m, gate_eps, alpha, sinkhorn, true));
    }
    None
}

/// A Single-Pass mHC pre-mix's attrs, `[mix_eps, streams, gate_eps, alpha,
/// sinkhorn, norm_eps, prev_gate_eps]`, read off its nodes: past the
/// projection, the streams' own gates and then the previous mixes' gates,
/// each opening on its `iota(streams)` pre index; the last norm is the
/// sublayer input's.
fn shifted_pre_attrs(nodes: &[Node], values: &[poem_ir::ValueDecl]) -> Option<Vec<BoundAttr>> {
    let project = nodes
        .iter()
        .position(|n| matches!(n.op, Operation::Linear(Linear::Matmul { .. })))?;
    let gates = &nodes[project + 1..];
    let (streams, gate_eps, alpha, _, comb) = find_hc_gates_attrs(gates)?;
    if !comb || streams == 0 {
        return None;
    }
    let pre_idx: Vec<usize> = gates
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            matches!(n.op, Operation::Elemwise(Elemwise::Iota { width, .. }) if width == streams)
        })
        .map(|(at, _)| at)
        .collect();
    let [own, prev] = pre_idx[..] else {
        return None;
    };
    let divs = gates[own..prev]
        .iter()
        .filter(|n| {
            matches!(
                n.op,
                Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Div,
                    ..
                })
            )
        })
        .count();
    // One softmax div and one column norm, then a row and a column norm a
    // further iteration (`find_hc_gates_attrs`).
    let sinkhorn = u32::try_from(divs / 2).ok().filter(|&s| s > 0)?;
    let (prev_streams, prev_gate_eps, _, _, _) = find_hc_gates_attrs(&gates[prev..])?;
    if prev_streams != streams {
        return None;
    }
    let rm = all_rmsnorms(gates, values).pop()?;
    if !matches!(rm.weight, NormWeight::Scale(_)) || !matches!(rm.axis, NormAxis::Row) {
        return None;
    }
    Some(vec![
        BoundAttr::F32(find_hc_rmsnorm_eps(nodes)),
        BoundAttr::U32(streams),
        BoundAttr::F32(gate_eps),
        BoundAttr::F32(alpha),
        BoundAttr::U32(sinkhorn),
        BoundAttr::F32(rm.eps),
        BoundAttr::F32(prev_gate_eps),
    ])
}

fn find_index_rope_attrs(nodes: &[Node]) -> (u32, u32, f32) {
    let fill_val = |vid: ValueId| -> Option<f32> {
        nodes.iter().find_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::Fill { value, y, .. }) if *y == vid => Some(*value),
            _ => None,
        })
    };
    let head_dim = nodes
        .iter()
        .find_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::Binary {
                y,
                op: poem_ir::BinaryOp::Mod,
                ..
            }) => fill_val(*y).map(|v| v as u32),
            _ => None,
        })
        .unwrap_or(0);
    let theta = nodes
        .iter()
        .find_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::Binary {
                x,
                op: poem_ir::BinaryOp::Pow,
                ..
            }) => fill_val(*x),
            _ => None,
        })
        .unwrap_or(10_000.0);
    let rope_dim = nodes
        .iter()
        .find_map(|n| match &n.op {
            Operation::Elemwise(Elemwise::Binary {
                y,
                op: poem_ir::BinaryOp::Lt,
                ..
            }) => fill_val(*y).map(|v| v as u32),
            _ => None,
        })
        .unwrap_or(0);
    (head_dim, rope_dim, theta)
}

fn matmul_opt_scales(op: &Operation) -> (Option<ValueId>, Option<ValueId>, Option<ActQuant>) {
    match op {
        Operation::Linear(Linear::Matmul {
            input_scales,
            scales,
            quant,
            ..
        }) => (*input_scales, *scales, *quant),
        _ => (None, None, None),
    }
}

fn select_info(op: &Operation) -> (Option<ValueId>, Option<ValueId>, bool, Option<ActQuant>) {
    match op {
        Operation::Linear(Linear::IndexedMatmul {
            bias,
            input_scales,
            quantized,
            quant,
            ..
        }) => (*bias, *input_scales, *quantized, *quant),
        _ => (None, None, false, None),
    }
}

fn rope_last_attrs(op: &Operation) -> Option<(u32, u32, f32, bool, bool, Option<Yarn>)> {
    match op {
        Operation::Elemwise(Elemwise::Rope {
            head_dim,
            theta,
            turn:
                Turn::Last {
                    rotary_dim,
                    interleaved,
                    inverse,
                    yarn,
                },
            ..
        }) => Some((
            *head_dim,
            *rotary_dim,
            *theta,
            *interleaved,
            *inverse,
            *yarn,
        )),
        _ => None,
    }
}

fn build(
    symbol: &str,
    alt: usize,
    ins: Vec<Option<ValueId>>,
    outs: Vec<Option<ValueId>>,
    attrs: Vec<BoundAttr>,
) -> BoundCall {
    BoundCall {
        symbol: symbol.to_string(),
        alt: alt as u8,
        ins: ins.into_boxed_slice(),
        outs: outs.into_boxed_slice(),
        attrs: attrs.into_boxed_slice(),
    }
}

/// Outcome of attempting to build a canonical [`BoundCall`] for a matched cover.
pub(super) enum BindOutcome {
    /// Successfully constructed the canonical [`BoundCall`].
    Bound(BoundCall),
    /// Known built-in symbol whose matched subgraph could not be bound cleanly;
    /// callers must decline the cover rather than panicking.
    Declined,
    /// Not a built-in symbol; callers fall back to declarative `PatternSpec` binding.
    Unknown,
}

/// Builds the canonical [`BoundCall`] for any of the 61 built-in fusion
/// symbols, returning [`BindOutcome::Unknown`] for external / drop-in `.star`
/// symbols and [`BindOutcome::Declined`] if a built-in pattern match fails to
/// decode cleanly.
pub(super) fn bind_call_builtin(sym: &str, form: &str, alt: usize, m: &Match) -> BindOutcome {
    let mut unknown = false;
    match try_bind_builtin(sym, form, alt, m, &mut unknown) {
        Some(call) => BindOutcome::Bound(call),
        None if unknown => BindOutcome::Unknown,
        None => BindOutcome::Declined,
    }
}

fn try_bind_builtin(
    sym: &str,
    form: &str,
    alt: usize,
    m: &Match,
    unknown: &mut bool,
) -> Option<BoundCall> {
    let nodes = m.span_nodes();
    let values = &m.trace.values;

    Some(match sym {
        // -----------------------------------------------------------------
        // 1. Norms & Residuals
        // -----------------------------------------------------------------
        "fused.rmsnorm" => {
            let rm = find_rmsnorm(&nodes, values)?;
            let (weight, plus_one) = match rm.weight {
                NormWeight::None => (None, false),
                NormWeight::Scale(w) => (Some(w), false),
                NormWeight::PlusOne(w) => (Some(w), true),
            };
            let (axis, group_dim) = match rm.axis {
                NormAxis::Row => ("row", None),
                NormAxis::Head(d) => ("per_head", Some(d)),
                NormAxis::Group(d) => ("grouped", Some(d)),
            };
            build(
                sym,
                alt,
                vec![Some(rm.x), weight],
                vec![Some(rm.y)],
                vec![
                    BoundAttr::Bool(plus_one),
                    BoundAttr::F32(rm.eps),
                    BoundAttr::Str(axis.into()),
                    opt_u32(group_dim),
                ],
            )
        }
        "fused.rmsnorm_gated" => {
            let rm = poem_ir::decode_rmsnorm_gated(&nodes)?;
            let act = match rm.act {
                poem_ir::GateActivation::Silu => "silu",
                poem_ir::GateActivation::Sigmoid => "sigmoid",
            };
            build(
                sym,
                alt,
                vec![Some(rm.x), Some(rm.gate), rm.weight],
                vec![Some(rm.y)],
                vec![
                    BoundAttr::F32(rm.eps),
                    BoundAttr::U32(rm.head_dim),
                    BoundAttr::Str(act.into()),
                ],
            )
        }
        "fused.layernorm" => {
            let lm = poem_ir::decode_layernorm(&nodes)?;
            build(
                sym,
                alt,
                vec![Some(lm.x), lm.weight, lm.bias],
                vec![Some(lm.y)],
                vec![BoundAttr::F32(lm.eps)],
            )
        }
        "fused.norm_gate" => {
            let ng = poem_ir::decode_norm_gate(&nodes)?;
            let (next_w, next_eps, next_plus_one, z) = match ng.next {
                Some(n) => (Some(n.weight), Some(n.eps), n.plus_one, Some(n.y)),
                None => (None, None, false, None),
            };
            build(
                sym,
                alt,
                vec![Some(ng.x), ng.scale, ng.res, ng.gate, next_w],
                vec![Some(ng.y), z],
                vec![
                    BoundAttr::F32(ng.eps),
                    BoundAttr::F32(ng.temperature),
                    opt_f32(next_eps),
                    BoundAttr::Bool(next_plus_one),
                ],
            )
        }
        "fused.residual_add" => {
            let gated = m.get("g").is_some();
            let by_lane = m.get("lane_of_row").is_some();
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    m.get("g"),
                    m.get("lane_of_row"),
                ],
                vec![Some(m.value("y_out"))],
                vec![BoundAttr::Bool(gated), BoundAttr::Bool(by_lane)],
            )
        }
        "fused.layer_scale_add" => build(
            sym,
            alt,
            vec![Some(m.value("x")), Some(m.value("ls")), Some(m.value("y"))],
            vec![Some(m.value("y_out"))],
            vec![],
        ),
        "fused.residual_add_rmsnorm" => {
            let rm = find_rmsnorm(nodes.get(4..)?, values)?;
            let plus_one = matches!(rm.weight, NormWeight::PlusOne(_));
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    Some(m.value("weight")),
                ],
                vec![Some(m.value("y_out")), Some(m.value("out"))],
                vec![BoundAttr::Bool(plus_one), BoundAttr::F32(rm.eps)],
            )
        }
        "fused.rmsnorm_residual_add" => {
            let rms = all_rmsnorms(&nodes, values);
            let first_eps = rms.first()?.eps;
            let (post_eps, post_plus_one) = if let Some(post) = rms.get(1) {
                (
                    Some(post.eps),
                    matches!(post.weight, NormWeight::PlusOne(_)),
                )
            } else {
                (None, false)
            };
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    Some(m.value("weight")),
                    m.get("s"),
                    m.get("post_weight"),
                ],
                vec![
                    Some(m.value("t")),
                    Some(m.value("y_out")),
                    m.get("scaled"),
                    m.get("out"),
                ],
                vec![
                    BoundAttr::F32(first_eps),
                    opt_f32(post_eps),
                    BoundAttr::Bool(post_plus_one),
                ],
            )
        }
        "fused.res_blend" => {
            let rb = poem_ir::decode_res_blend(&nodes)?;
            let mut ins = vec![Some(rb.prefix), Some(rb.weight), Some(rb.proj)];
            let block_count = rb.blocks.len() as u32;
            ins.extend(rb.blocks.into_iter().map(Some));
            build(
                sym,
                alt,
                ins,
                vec![Some(rb.y)],
                vec![BoundAttr::F32(rb.eps), BoundAttr::U32(block_count)],
            )
        }

        // -----------------------------------------------------------------
        // 2. Elementwise / Activations / Modulate / Hadamard / MoE Bias
        // -----------------------------------------------------------------
        "fused.glu" => {
            let gm = find_glu(&nodes, values)?;
            build(
                sym,
                alt,
                vec![gm.packed, gm.gate, gm.up, gm.weights],
                vec![Some(gm.y)],
                glu_attrs(gm.act, gm.limit, gm.intermediate).into(),
            )
        }
        "fused.relu2" => build(
            sym,
            alt,
            vec![Some(m.value("x"))],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.add_bias" => build(
            sym,
            alt,
            vec![Some(m.value("out")), Some(m.value("bias"))],
            vec![Some(m.value("y_out"))],
            vec![],
        ),
        "fused.mul_scalar" | "fused.silu_scaled" => build(
            sym,
            alt,
            vec![Some(m.value("x"))],
            vec![Some(m.value("y"))],
            vec![BoundAttr::F32(m.f32("s"))],
        ),
        "fused.mul_rounded" => build(
            sym,
            alt,
            vec![Some(m.value("a")), Some(m.value("b"))],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.scale_rounded" => build(
            sym,
            alt,
            vec![Some(m.value("x"))],
            vec![Some(m.value("y"))],
            vec![BoundAttr::F32(m.f32("s"))],
        ),
        "fused.add_scaled_rounded" => build(
            sym,
            alt,
            vec![Some(m.value("a")), Some(m.value("b"))],
            vec![Some(m.value("y"))],
            vec![BoundAttr::F32(m.f32("s"))],
        ),
        "fused.softcap" => build(
            sym,
            alt,
            vec![Some(m.value("x"))],
            vec![Some(m.value("y_out"))],
            vec![BoundAttr::F32(m.f32("cap"))],
        ),
        "fused.clamp" => {
            let fixed = m.get_f32("lo").is_some();
            if fixed {
                build(
                    sym,
                    alt,
                    vec![Some(m.value("x")), None, None],
                    vec![Some(m.value("y"))],
                    vec![BoundAttr::F32(m.f32("lo")), BoundAttr::F32(m.f32("hi"))],
                )
            } else {
                build(
                    sym,
                    alt,
                    vec![Some(m.value("x")), m.get("lo"), m.get("hi")],
                    vec![Some(m.value("y"))],
                    vec![BoundAttr::None, BoundAttr::None],
                )
            }
        }
        "fused.standardize" => build(
            sym,
            alt,
            vec![
                Some(m.value("x")),
                Some(m.value("bias")),
                Some(m.value("scale")),
            ],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.l2_clip" => build(
            sym,
            alt,
            vec![Some(m.value("x")), m.get("scale")],
            vec![Some(m.value("y"))],
            vec![
                BoundAttr::F32(m.f32("threshold")),
                BoundAttr::Str("per_head".into()),
                BoundAttr::U32(m.u32("d")),
            ],
        ),
        "fused.message_mix" => build(
            sym,
            alt,
            vec![
                Some(m.value("h")),
                Some(m.value("m")),
                Some(m.value("forget")),
                Some(m.value("gain")),
            ],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.snake" => build(
            sym,
            alt,
            vec![
                Some(m.value("x")),
                Some(m.value("alpha")),
                Some(m.value("beta")),
            ],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.ple_gate" => {
            let hidden = m
                .get_f32("h")
                .map(|h| h as u32)
                .unwrap_or_else(|| m.width("value").unwrap_or(1) as u32);
            let key_w = m.width("key").unwrap_or(u64::from(hidden)) as u32;
            let streams = key_w.checked_div(hidden).unwrap_or(1);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("key")),
                    Some(m.value("query")),
                    Some(m.value("value")),
                ],
                vec![Some(m.value("y"))],
                vec![BoundAttr::U32(streams), BoundAttr::U32(hidden)],
            )
        }
        "fused.gdn_gates" => build(
            sym,
            alt,
            vec![
                Some(m.value("ba")),
                Some(m.value("dt_bias")),
                Some(m.value("a_log")),
            ],
            vec![Some(m.value("gates"))],
            vec![],
        ),
        "fused.gate_sigmoid_mul" => {
            let per_head = alt == 1;
            let scale = if per_head {
                nodes
                    .iter()
                    .find_map(|n| match &n.op {
                        Operation::Elemwise(Elemwise::Fill { value, .. }) => Some(*value),
                        _ => None,
                    })
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            build(
                sym,
                alt,
                vec![Some(m.value("x")), Some(m.value("gate"))],
                vec![Some(m.value("y"))],
                vec![BoundAttr::Bool(per_head), BoundAttr::F32(scale)],
            )
        }
        "fused.modulate" => {
            let (form, by_lane) = match alt {
                0 => ("scale_shift", true),
                1 => ("scale_shift", false),
                2 => ("scale", true),
                3 => ("scale", false),
                4 => ("tanh_gate", true),
                _ => ("tanh_gate", false),
            };
            build(
                sym,
                alt,
                vec![Some(m.value("x")), Some(m.value("m")), m.get("lane_of_row")],
                vec![Some(m.value("y"))],
                vec![BoundAttr::Str(form.into()), BoundAttr::Bool(by_lane)],
            )
        }
        "fused.moe_sigmoid_gate_add" => build(
            sym,
            alt,
            vec![
                Some(m.value("routed")),
                Some(m.value("shared")),
                Some(m.value("gate")),
            ],
            vec![Some(m.value("y"))],
            vec![BoundAttr::Bool(alt == 0)],
        ),
        "fused.moe_bias_sum" => build(
            sym,
            alt,
            vec![
                Some(m.value("x")),
                Some(m.value("bias")),
                Some(m.value("routes")),
                Some(m.value("weights")),
            ],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.hadamard" => {
            let block = [64u32, 128, 256, 512, 1024][alt / 2];
            build(
                sym,
                alt,
                vec![Some(m.value("x")), m.get("signs")],
                vec![Some(m.value("y"))],
                vec![BoundAttr::U32(block)],
            )
        }

        // -----------------------------------------------------------------
        // 3. Hyper-Connections
        // -----------------------------------------------------------------
        "fused.hc_rmsnorm_f32" => build(
            sym,
            alt,
            vec![Some(m.value("streams"))],
            vec![Some(m.value("y"))],
            vec![BoundAttr::F32(
                m.get_f32("eps")
                    .unwrap_or_else(|| find_hc_rmsnorm_eps(&nodes)),
            )],
        ),
        "fused.hc_collapse" => {
            let hidden = nodes
                .iter()
                .find_map(|n| match &n.op {
                    Operation::Elemwise(Elemwise::Reduce {
                        axis: ReduceAxis::Stride(h),
                        ..
                    }) => Some(*h),
                    _ => None,
                })
                .unwrap_or(1);
            let streams_w = m.width("streams").unwrap_or(u64::from(hidden)) as u32;
            let streams = streams_w.checked_div(hidden).unwrap_or(4);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("mixes")),
                    Some(m.value("streams")),
                    Some(m.value("scale")),
                    Some(m.value("base")),
                ],
                vec![Some(m.value("y"))],
                vec![
                    BoundAttr::U32(streams),
                    BoundAttr::F32(
                        m.get_f32("hc_eps")
                            .unwrap_or_else(|| find_hc_collapse_eps(&nodes)),
                    ),
                ],
            )
        }
        "fused.hc_fold" => build(
            sym,
            alt,
            vec![
                Some(m.value("x")),
                Some(m.value("streams")),
                Some(m.value("post_mix")),
                Some(m.value("comb_mix")),
            ],
            vec![Some(m.value("y"))],
            vec![],
        ),
        "fused.hc_mix" => {
            let hidden = nodes
                .iter()
                .find_map(|n| match &n.op {
                    Operation::Elemwise(Elemwise::Reduce {
                        axis: ReduceAxis::Stride(h),
                        ..
                    }) => Some(*h),
                    _ => None,
                })
                .unwrap_or(1);
            let normed_w = m.width("normed").unwrap_or(u64::from(hidden)) as u32;
            let streams = normed_w.checked_div(hidden).unwrap_or(4);
            build(
                sym,
                alt,
                vec![Some(m.value("gates")), Some(m.value("normed"))],
                vec![Some(m.value("y"))],
                vec![BoundAttr::U32(streams), BoundAttr::U32(hidden)],
            )
        }
        "fused.hc_inject" => {
            let hidden = m
                .get_f32("h")
                .map(|h| h as u32)
                .unwrap_or_else(|| m.width("o").unwrap_or(1) as u32);
            let hyper_w = m.width("hyper").unwrap_or(u64::from(hidden)) as u32;
            let streams = hyper_w.checked_div(hidden).unwrap_or(4);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("o")),
                    Some(m.value("gates")),
                    Some(m.value("hyper")),
                ],
                vec![Some(m.value("y"))],
                vec![BoundAttr::U32(streams), BoundAttr::U32(hidden)],
            )
        }
        "fused.hc_gates" => {
            let (streams, gate_eps, alpha, sinkhorn, comb) = find_hc_gates_attrs(&nodes)?;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("mixes")),
                    Some(m.value("streams")),
                    Some(m.value("scale")),
                    Some(m.value("base")),
                ],
                vec![
                    Some(m.value("x")),
                    Some(m.value("post")),
                    Some(m.value("comb")),
                ],
                vec![
                    BoundAttr::Bool(!comb),
                    BoundAttr::U32(streams),
                    BoundAttr::F32(gate_eps),
                    BoundAttr::F32(alpha),
                    BoundAttr::U32(sinkhorn),
                ],
            )
        }
        "fused.hc_gates_norm" => {
            let (streams, gate_eps, alpha, sinkhorn, _) = find_hc_gates_attrs(&nodes)?;
            let rm = all_rmsnorms(&nodes, values).pop()?;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("mixes")),
                    Some(m.value("streams")),
                    Some(m.value("scale")),
                    Some(m.value("base")),
                    Some(m.value("weight")),
                ],
                vec![
                    Some(m.value("post")),
                    Some(m.value("comb")),
                    Some(m.value("y")),
                ],
                vec![
                    BoundAttr::U32(streams),
                    BoundAttr::F32(gate_eps),
                    BoundAttr::F32(alpha),
                    BoundAttr::U32(sinkhorn),
                    BoundAttr::F32(rm.eps),
                ],
            )
        }
        "fused.hc_prenorm_project" | "fused.hc_norm_project" => {
            let mix_w = m.width("mixes").unwrap_or(24) as u32;
            let streams = (1..=8u32)
                .find(|&s| mix_w == 2 * s + s * s || mix_w == 2 * s || mix_w == s)
                .unwrap_or(4);
            build(
                sym,
                alt,
                vec![Some(m.value("streams")), Some(m.value("weight"))],
                vec![Some(m.value("mixes"))],
                vec![
                    BoundAttr::F32(
                        m.get_f32("eps")
                            .unwrap_or_else(|| find_hc_rmsnorm_eps(&nodes)),
                    ),
                    BoundAttr::U32(streams),
                ],
            )
        }
        "fused.hc_pre" => {
            let (streams, gate_eps, alpha, sinkhorn, _) = find_hc_gates_attrs(&nodes)?;
            let rm = all_rmsnorms(&nodes, values).pop()?;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("streams")),
                    Some(m.value("plane")),
                    Some(m.value("scale")),
                    Some(m.value("base")),
                    Some(m.value("weight")),
                ],
                vec![
                    Some(m.value("post")),
                    Some(m.value("comb")),
                    Some(m.value("y")),
                ],
                vec![
                    BoundAttr::F32(
                        m.get_f32("mix_eps")
                            .unwrap_or_else(|| find_hc_rmsnorm_eps(&nodes)),
                    ),
                    BoundAttr::U32(streams),
                    BoundAttr::F32(gate_eps),
                    BoundAttr::F32(alpha),
                    BoundAttr::U32(sinkhorn),
                    BoundAttr::F32(rm.eps),
                ],
            )
        }
        "fused.hc_fold_pre" => {
            let (streams, gate_eps, alpha, sinkhorn, _) = find_hc_gates_attrs(&nodes)?;
            let rm = all_rmsnorms(&nodes, values).pop()?;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("residual")),
                    Some(m.value("post_in")),
                    Some(m.value("comb_in")),
                    Some(m.value("plane")),
                    Some(m.value("scale")),
                    Some(m.value("base")),
                    Some(m.value("weight")),
                ],
                vec![
                    Some(m.value("folded")),
                    Some(m.value("post")),
                    Some(m.value("comb")),
                    Some(m.value("y")),
                ],
                vec![
                    BoundAttr::F32(
                        m.get_f32("mix_eps")
                            .unwrap_or_else(|| find_hc_rmsnorm_eps(&nodes)),
                    ),
                    BoundAttr::U32(streams),
                    BoundAttr::F32(gate_eps),
                    BoundAttr::F32(alpha),
                    BoundAttr::U32(sinkhorn),
                    BoundAttr::F32(rm.eps),
                ],
            )
        }

        // -----------------------------------------------------------------
        // 4. GEMM Epilogues & Multi-GEMM
        "fused.hc_fold_pre_shifted" | "fused.hc_pre_shifted" => {
            let attrs = shifted_pre_attrs(&nodes, values)?;
            let folds = sym == "fused.hc_fold_pre_shifted";
            let mut ins = if folds {
                vec![
                    Some(m.value("x")),
                    Some(m.value("residual")),
                    Some(m.value("post_in")),
                    Some(m.value("comb_in")),
                ]
            } else {
                vec![Some(m.value("streams"))]
            };
            ins.extend([
                Some(m.value("plane")),
                Some(m.value("scale")),
                Some(m.value("base")),
                Some(m.value("prev")),
                Some(m.value("prev_scale")),
                Some(m.value("prev_base")),
                Some(m.value("weight")),
            ]);
            let mut outs = if folds {
                vec![Some(m.value("folded"))]
            } else {
                vec![]
            };
            outs.extend([
                Some(m.value("mixes")),
                Some(m.value("post")),
                Some(m.value("comb")),
                Some(m.value("y")),
            ]);
            build(sym, alt, ins, outs, attrs)
        }

        // -----------------------------------------------------------------
        "fused.lora_shrink_expand" => {
            let x = m.value("x");
            let bank_a = m.value("bank_a");
            let bank_b = m.value("bank_b");
            let y = m.value("y");
            let y_out = m.value("y_out");
            let Operation::Linear(Linear::IndexedMatmul {
                routes: routes_a, ..
            }) = *m.op("h")
            else {
                return None;
            };
            let Operation::Linear(Linear::IndexedMatmul {
                routes: routes_b, ..
            }) = *m.op("delta")
            else {
                return None;
            };
            if routes_a != routes_b {
                return None;
            }
            let routes = routes_a;
            let is_adapter_bank = |v: ValueId| {
                matches!(
                    values.get(v.0 as usize).map(|d| &d.def),
                    Some(poem_ir::Def::Bank(b))
                        if m.trace
                            .banks
                            .get(*b as usize)
                            .is_some_and(|decl| decl.kind == poem_ir::BankKind::Adapter)
                )
            };
            if !is_adapter_bank(bank_a) || !is_adapter_bank(bank_b) {
                return None;
            }
            let is_adapter_routes = |v: ValueId| match values.get(v.0 as usize).map(|d| &d.def) {
                Some(poem_ir::Def::Input(poem_ir::RuntimeInput::AdapterRoutes)) => true,
                Some(poem_ir::Def::Op(n)) => matches!(
                    m.trace.nodes.get(*n as usize).map(|node| &node.op),
                    Some(Operation::Gather(poem_ir::Gather::Rows { x, .. }))
                        if matches!(
                            values.get(x.0 as usize).map(|d| &d.def),
                            Some(poem_ir::Def::Input(poem_ir::RuntimeInput::AdapterRoutes))
                        )
                ),
                _ => false,
            };
            if !is_adapter_routes(routes) {
                return None;
            }
            let (ba_bias, ba_in_s, ba_q, ba_aq) = select_info(m.op("h"));
            let (bb_bias, bb_in_s, bb_q, bb_aq) = select_info(m.op("delta"));
            if ba_bias.is_some()
                || ba_in_s.is_some()
                || ba_q
                || ba_aq.is_some()
                || bb_bias.is_some()
                || bb_in_s.is_some()
                || bb_q
                || bb_aq.is_some()
            {
                return None;
            }
            let scaling = m.get_f32("scaling").unwrap_or(1.0);
            build(
                sym,
                alt,
                vec![Some(x), Some(bank_a), Some(bank_b), Some(routes), Some(y)],
                vec![Some(y_out)],
                vec![BoundAttr::F32(scaling)],
            )
        }
        "fused.matmul_bias" => {
            let (in_s, sc, quant) = matmul_opt_scales(m.op("y"));
            build(
                sym,
                alt,
                vec![
                    Some(m.value("act")),
                    Some(m.value("w")),
                    Some(m.value("bias")),
                    in_s,
                    sc,
                ],
                vec![Some(m.value("y_out"))],
                vec![quant_str(quant)],
            )
        }
        "fused.matmul_glu" => {
            let (in_s, sc, quant) = matmul_opt_scales(m.op("packed"));
            let gm = find_glu(nodes.get(1..)?, values)?;
            let mut attrs: Vec<BoundAttr> = glu_attrs(gm.act, gm.limit, gm.intermediate).into();
            attrs.push(quant_str(quant));
            build(
                sym,
                alt,
                vec![Some(m.value("act")), Some(m.value("w")), in_s, sc],
                vec![Some(m.value("y"))],
                attrs,
            )
        }
        "fused.matmul_softcap" => {
            let (in_s, sc, quant) = matmul_opt_scales(m.op("y"));
            build(
                sym,
                alt,
                vec![Some(m.value("act")), Some(m.value("w")), in_s, sc],
                vec![Some(m.value("y_out"))],
                vec![BoundAttr::F32(m.f32("cap")), quant_str(quant)],
            )
        }
        "fused.matmul_split_rows" => {
            let (in_s, sc, quant) = matmul_opt_scales(m.op("y"));
            let width = match m.op("left") {
                Operation::Gather(Gather::SplitCols { widths, outs, .. })
                    if outs.len() == 2 && widths.len() == 2 =>
                {
                    widths[0]
                }
                _ => return None,
            };
            build(
                sym,
                alt,
                vec![Some(m.value("act")), Some(m.value("w")), in_s, sc],
                vec![Some(m.value("left")), Some(m.value("right"))],
                vec![BoundAttr::U32(width), quant_str(quant)],
            )
        }
        "fused.matmul_moe_route" => {
            let Operation::Linear(Linear::MoeRoute {
                bias,
                scale,
                experts,
                top_k,
                score,
                groups: None,
                ..
            }) = m.op("routes")
            else {
                return None;
            };
            let (score_kind, renormalize, scaling) = match *score {
                RouteScore::Softmax => ("softmax", false, 1.0),
                RouteScore::Sigmoid {
                    renormalize,
                    scaling,
                } => ("sigmoid", renormalize, scaling),
                RouteScore::SqrtSoftplus {
                    renormalize,
                    scaling,
                } => ("sqrt_softplus", renormalize, scaling),
                _ => return None,
            };
            let logits_bf16 = values.get(m.value("logits").0 as usize).is_none_or(|d| {
                matches!(
                    d.ty,
                    poem_ir::Ty::Tensor {
                        dtype: poem_ir::Dtype::Bf16,
                        ..
                    }
                )
            });
            build(
                sym,
                alt,
                vec![Some(m.value("act")), Some(m.value("w")), *bias, *scale],
                vec![Some(m.value("routes")), Some(m.value("weights"))],
                vec![
                    BoundAttr::U32(*experts),
                    BoundAttr::U32(*top_k),
                    BoundAttr::Str(score_kind.into()),
                    BoundAttr::Bool(renormalize),
                    BoundAttr::F32(scaling),
                    BoundAttr::Bool(logits_bf16),
                ],
            )
        }
        "fused.matmul_swiglu_matmul" => {
            let (gu_in_s, gu_sc, gu_q) = matmul_opt_scales(m.op("packed"));
            let (dn_in_s, dn_sc, dn_q) = matmul_opt_scales(m.op("y"));
            let gm = find_glu(nodes.get(1..)?, values)?;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("act")),
                    Some(m.value("gate_up")),
                    Some(m.value("down")),
                    gu_in_s,
                    gu_sc,
                    dn_in_s,
                    dn_sc,
                ],
                vec![Some(m.value("y"))],
                vec![
                    BoundAttr::U32(gm.intermediate),
                    quant_str(gu_q),
                    quant_str(dn_q),
                ],
            )
        }
        "fused.residual_add_rmsnorm_matmul" => {
            let rm = find_rmsnorm(nodes.get(4..)?, values)?;
            let plus_one = matches!(rm.weight, NormWeight::PlusOne(_));
            let (in_s, sc, quant) = matmul_opt_scales(m.op("z"));
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    Some(m.value("weight")),
                    Some(m.value("w")),
                    in_s,
                    sc,
                ],
                vec![
                    Some(m.value("y_out")),
                    Some(m.value("out")),
                    Some(m.value("z")),
                ],
                vec![
                    BoundAttr::Bool(plus_one),
                    BoundAttr::F32(rm.eps),
                    quant_str(quant),
                ],
            )
        }
        "fused.residual_add_rmsnorm_matmul_swiglu_matmul" => {
            let rm = find_rmsnorm(nodes.get(4..)?, values)?;
            let plus_one = matches!(rm.weight, NormWeight::PlusOne(_));
            let gm = find_glu(&nodes, values)?;
            let (gu_in_s, gu_sc, gu_q) = matmul_opt_scales(m.op("packed"));
            let (dn_in_s, dn_sc, dn_q) = matmul_opt_scales(m.op("z"));
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    Some(m.value("weight")),
                    Some(m.value("gate_up")),
                    Some(m.value("down")),
                    gu_in_s,
                    gu_sc,
                    dn_in_s,
                    dn_sc,
                ],
                vec![
                    Some(m.value("y_out")),
                    Some(m.value("out")),
                    Some(m.value("z")),
                ],
                vec![
                    BoundAttr::Bool(plus_one),
                    BoundAttr::F32(rm.eps),
                    BoundAttr::U32(gm.intermediate),
                    quant_str(gu_q),
                    quant_str(dn_q),
                    BoundAttr::Str(
                        match gm.act {
                            poem_ir::GluAct::GegluTanh => "geglu_tanh",
                            _ => "swiglu",
                        }
                        .into(),
                    ),
                ],
            )
        }

        "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul" => {
            let rms = all_rmsnorms(&nodes, values);
            let (pre, post) = (rms.first()?, rms.get(1)?);
            let plus_one = matches!(post.weight, NormWeight::PlusOne(_));
            let gm = find_glu(&nodes, values)?;
            let (gu_in_s, gu_sc, gu_q) = matmul_opt_scales(m.op("packed"));
            let (dn_in_s, dn_sc, dn_q) = matmul_opt_scales(m.op("z"));
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("y")),
                    Some(m.value("pre_weight")),
                    Some(m.value("weight")),
                    Some(m.value("gate_up")),
                    Some(m.value("down")),
                    gu_in_s,
                    gu_sc,
                    dn_in_s,
                    dn_sc,
                ],
                vec![
                    Some(m.value("t")),
                    Some(m.value("y_out")),
                    Some(m.value("out")),
                    Some(m.value("z")),
                ],
                vec![
                    BoundAttr::F32(pre.eps),
                    BoundAttr::Bool(plus_one),
                    BoundAttr::F32(post.eps),
                    BoundAttr::U32(gm.intermediate),
                    quant_str(gu_q),
                    quant_str(dn_q),
                    BoundAttr::Str(
                        match gm.act {
                            poem_ir::GluAct::GegluTanh => "geglu_tanh",
                            _ => "swiglu",
                        }
                        .into(),
                    ),
                ],
            )
        }
        // -----------------------------------------------------------------
        // 5. MoE Compound
        // -----------------------------------------------------------------
        "fused.moe_select_glu" => {
            let (bias, in_scales, quantized, quant) = select_info(m.op("packed"));
            let is_relu2 = !nodes.iter().any(|n| {
                matches!(n.op, Operation::Gather(Gather::SplitCols { ref outs, .. }) if outs.len() == 2)
            });
            let mut attrs = vec![BoundAttr::Bool(quantized), quant_str(quant)];
            if is_relu2 {
                attrs.extend([
                    BoundAttr::Str("relu2".into()),
                    BoundAttr::None,
                    BoundAttr::None,
                    BoundAttr::None,
                    BoundAttr::None,
                ]);
            } else {
                let gm = find_glu(nodes.get(1..)?, values)?;
                attrs.extend(glu_attrs(gm.act, gm.limit, gm.intermediate));
            }
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("bank")),
                    Some(m.value("routes")),
                    bias,
                    in_scales,
                ],
                vec![Some(m.value("y"))],
                attrs,
            )
        }
        "fused.moe_experts" => {
            let (bias, bank_in_s, bank_q, bank_qt) = select_info(m.op("packed"));
            let (down_bias, down_in_s, down_q, down_qt) = select_info(m.op("routed"));
            let has_relu2 = !nodes.iter().any(|n| {
                matches!(n.op, Operation::Gather(Gather::SplitCols { ref outs, .. }) if outs.len() == 2)
            });
            let (glu_a, weights_first) = if has_relu2 {
                (
                    [
                        BoundAttr::Str("relu2".into()),
                        BoundAttr::None,
                        BoundAttr::None,
                        BoundAttr::None,
                        BoundAttr::None,
                    ],
                    false,
                )
            } else {
                let gm = find_glu(nodes.get(1..)?, values)?;
                (
                    glu_attrs(gm.act, gm.limit, gm.intermediate),
                    gm.weights.is_some(),
                )
            };
            let (norm_eps, norm_gate_scale) = if m.get("route_scale").is_some() {
                let mut found = (Some(1e-5f32), 1.0f32);
                for i in 0..nodes.len() {
                    if let Some((_, ng)) = poem_ir::decode_norm_gate_prefix(&nodes[i..]) {
                        found = (Some(ng.eps), ng.temperature);
                        break;
                    }
                }
                found
            } else {
                (None, 1.0)
            };
            let gated_shared = m.get("gate").is_some();
            let mut attrs = vec![
                BoundAttr::Bool(bank_q),
                quant_str(bank_qt),
                BoundAttr::Bool(down_q),
                quant_str(down_qt),
            ];
            attrs.extend(glu_a);
            attrs.extend([
                BoundAttr::Bool(weights_first),
                opt_f32(norm_eps),
                BoundAttr::F32(norm_gate_scale),
                BoundAttr::Bool(gated_shared),
            ]);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("routes")),
                    Some(m.value("weights")),
                    Some(m.value("bank")),
                    Some(m.value("down")),
                    bias,
                    down_bias,
                    bank_in_s,
                    down_in_s,
                    m.get("route_scale"),
                    m.get("shared"),
                    m.get("gate"),
                ],
                vec![Some(m.value("y"))],
                attrs,
            )
        }
        "fused.moe_mega" => {
            let (_, bank_in_s, bank_q, bank_qt) = select_info(m.op("packed"));
            let (_, down_in_s, _, _) = select_info(m.op("routed"));
            let gm = find_glu(nodes.get(1..)?, values)?;
            let weights_first = gm.weights.is_some();
            let gated_shared = m.get("gate").is_some();
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("routes")),
                    Some(m.value("weights")),
                    Some(m.value("bank")),
                    Some(m.value("down")),
                    bank_in_s,
                    down_in_s,
                    m.get("shared"),
                    m.get("gate"),
                ],
                vec![Some(m.value("y"))],
                vec![
                    BoundAttr::Bool(bank_q),
                    quant_str(bank_qt),
                    BoundAttr::Str("swiglu".into()),
                    opt_f32(gm.limit),
                    BoundAttr::U32(gm.intermediate),
                    BoundAttr::Bool(weights_first),
                    BoundAttr::Bool(gated_shared),
                ],
            )
        }

        // -----------------------------------------------------------------
        // 6. Attention / MLA / RoPE / Pool / Index / Sink
        // -----------------------------------------------------------------
        "fused.sink" | "fused.sink_rows" => {
            let heads = m.width("lse").unwrap_or(1) as u32;
            let o_w = m.width("o").unwrap_or(u64::from(heads)) as u32;
            build(
                sym,
                alt,
                vec![
                    Some(m.value("o")),
                    Some(m.value("lse")),
                    Some(m.value("sink")),
                ],
                vec![Some(m.value("y"))],
                vec![BoundAttr::U32(o_w.checked_div(heads).unwrap_or(0))],
            )
        }
        "fused.merge_lse" => {
            let heads = m.width("lse1").unwrap_or(1) as u32;
            let o_w = m.width("o1").unwrap_or(u64::from(heads)) as u32;
            let head_dim = o_w.checked_div(heads).unwrap_or(0);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("o1")),
                    Some(m.value("lse1")),
                    Some(m.value("o2")),
                    Some(m.value("lse2")),
                ],
                vec![Some(m.value("o")), Some(m.value("lse"))],
                vec![BoundAttr::U32(heads), BoundAttr::U32(head_dim)],
            )
        }
        "fused.index_rope" => {
            let (head_dim, rope_dim, theta) = find_index_rope_attrs(&nodes);
            let q_w = m.width("q").unwrap_or(u64::from(head_dim)) as u32;
            let heads = q_w.checked_div(head_dim).unwrap_or(0);
            build(
                sym,
                alt,
                vec![Some(m.value("q")), Some(m.value("positions"))],
                vec![Some(m.value("q_out"))],
                vec![
                    BoundAttr::U32(heads),
                    BoundAttr::U32(head_dim),
                    BoundAttr::U32(rope_dim),
                    BoundAttr::F32(theta),
                ],
            )
        }
        "fused.index_layernorm_rope" => {
            let (l_len, lm) = poem_ir::decode_layernorm_prefix(&nodes)?;
            let (_head_dim, rope_dim, theta) = find_index_rope_attrs(nodes.get(l_len..)?);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("k")),
                    Some(m.value("positions")),
                    Some(m.value("weight")),
                    Some(m.value("bias")),
                ],
                vec![Some(m.value("k_out"))],
                vec![
                    BoundAttr::F32(lm.eps),
                    BoundAttr::U32(rope_dim),
                    BoundAttr::F32(theta),
                ],
            )
        }
        "fused.mla_latents" => {
            let kv_lora_rank = match &nodes.first()?.op {
                Operation::Gather(Gather::SplitCols { widths, outs, .. })
                    if outs.len() == 2 && widths.len() == 2 =>
                {
                    widths[0]
                }
                _ => return None,
            };
            let rm = find_rmsnorm(nodes.get(1..)?, values)?;
            build(
                sym,
                alt,
                vec![Some(m.value("kv_a")), Some(m.value("weight"))],
                vec![Some(m.value("kv_c")), Some(m.value("k_pe"))],
                vec![BoundAttr::U32(kv_lora_rank), BoundAttr::F32(rm.eps)],
            )
        }
        "fused.mla_latents_rope" => {
            let kv_lora_rank = match &nodes.first()?.op {
                Operation::Gather(Gather::SplitCols { widths, outs, .. })
                    if outs.len() == 2 && widths.len() == 2 =>
                {
                    widths[0]
                }
                _ => return None,
            };
            let rm = find_rmsnorm(nodes.get(1..)?, values)?;
            let span = match m.op("k_pe") {
                Operation::Elemwise(Elemwise::Rope {
                    turn: Turn::Partial { span, .. },
                    ..
                }) => *span,
                _ => m.u32("rope_dim") / 2,
            };
            build(
                sym,
                alt,
                vec![
                    Some(m.value("kv_a")),
                    Some(m.value("positions")),
                    Some(m.value("weight")),
                ],
                vec![Some(m.value("kv_c")), Some(m.value("k_pe"))],
                vec![
                    BoundAttr::U32(kv_lora_rank),
                    BoundAttr::F32(rm.eps),
                    BoundAttr::U32(m.u32("rope_dim")),
                    BoundAttr::U32(span),
                    BoundAttr::F32(m.f32("theta")),
                ],
            )
        }
        "fused.mla_prefill_expanded" => {
            let window = match m.op("scored") {
                Operation::Attn(Attn::MlaPaged { window, .. }) => *window,
                _ => None,
            };
            build(
                sym,
                alt,
                vec![
                    m.get("q_b"),
                    m.get("nope_rows"),
                    m.get("rope_rows"),
                    Some(m.value("kv_b")),
                    Some(m.value("plan")),
                    Some(m.value("pages")),
                ],
                vec![Some(m.value("o"))],
                vec![
                    BoundAttr::U32(m.u32("heads")),
                    BoundAttr::U32(m.u32("rank")),
                    BoundAttr::U32(m.u32("nope")),
                    BoundAttr::U32(m.u32("v")),
                    opt_u32(m.get_u32("rope")),
                    BoundAttr::F32(m.f32("sm_scale")),
                    opt_u32(window),
                ],
            )
        }
        "fused.lse_sink" => {
            let window = match m.op("o") {
                Operation::Attn(Attn::Paged { window, .. }) => *window,
                _ => None,
            };
            build(
                sym,
                alt,
                vec![
                    Some(m.value("q")),
                    Some(m.value("plan")),
                    Some(m.value("cache")),
                    Some(m.value("sink")),
                    m.get("mask"),
                ],
                vec![Some(m.value("o_out"))],
                vec![
                    BoundAttr::U32(m.u32("d")),
                    BoundAttr::U32(m.u32("kv_heads")),
                    BoundAttr::F32(m.f32("sm_scale")),
                    opt_u32(window),
                ],
            )
        }
        "fused.qkv_fused_qknorm_rope_vnorm_write" => {
            let rms = all_rmsnorms(&nodes, values);
            let eps = rms.first().map(|r| r.eps);
            let is_padded = m.get_u32("q_heads").is_some();
            let v_scale = m.get_f32("v_scale");
            let form = if is_padded {
                "padded"
            } else if v_scale.is_some() {
                "scaled_v"
            } else if m.get("q_norm").is_some() {
                if rms.len() >= 3 {
                    "weighted_v"
                } else {
                    "weighted"
                }
            } else {
                "bare"
            };
            let head_dim = m
                .get_u32("d")
                .or_else(|| {
                    rms.first().and_then(|r| match r.axis {
                        NormAxis::Head(d) => Some(d),
                        _ => None,
                    })
                })
                .unwrap_or(0);
            let q_width = m
                .get_u32("q_width")
                .unwrap_or_else(|| m.get_u32("q_heads").unwrap_or(0) * head_dim);
            let kv_width = m
                .get_u32("kv_width")
                .unwrap_or_else(|| m.get_u32("kv_heads").unwrap_or(0) * head_dim);
            let (rope_kind, rotary, span, theta) = if let Some(rot) = m.get_u32("rotary") {
                ("partial", Some(rot), m.get_u32("span"), m.get_f32("theta"))
            } else if let Some(th) = m.get_f32("theta") {
                ("full", Some(head_dim), Some(head_dim / 2), Some(th))
            } else {
                ("none", None, None, None)
            };
            build(
                sym,
                alt,
                vec![
                    Some(m.value("packed")),
                    m.get("positions"),
                    Some(m.value("cache")),
                    Some(m.value("write_page")),
                    Some(m.value("write_offset")),
                    m.get("q_norm"),
                    m.get("k_norm"),
                ],
                vec![Some(m.value("q"))],
                vec![
                    BoundAttr::Str(form.into()),
                    BoundAttr::U32(head_dim),
                    BoundAttr::U32(q_width),
                    BoundAttr::U32(kv_width),
                    opt_u32(m.get_u32("q_heads")),
                    opt_u32(m.get_u32("kv_heads")),
                    opt_u32(m.get_u32("qk")),
                    opt_u32(m.get_u32("vw")),
                    opt_f32(eps),
                    opt_f32(v_scale),
                    BoundAttr::Str(rope_kind.into()),
                    opt_u32(rotary),
                    opt_u32(span),
                    opt_f32(theta),
                ],
            )
        }
        "fused.q_gate_norm_rope_append" => {
            let written = form == "written";
            let rms = all_rmsnorms(&nodes, values);
            let q_eps = rms.first().map_or(1e-6, |r| r.eps);
            let k_eps = rms.get(1).map_or(q_eps, |r| r.eps);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("qg")),
                    Some(m.value("k")),
                    Some(m.value("v")),
                    Some(m.value("q_norm")),
                    Some(m.value("k_norm")),
                    Some(m.value("positions")),
                    Some(m.value("cache")),
                    Some(m.value("write_page")),
                    Some(m.value("write_offset")),
                ],
                vec![
                    written.then(|| m.value("q")),
                    Some(m.value("gate")),
                    Some(m.value("q_out")),
                ],
                {
                    // Alt 1 turns by interleaved multimodal rope: pair `i`
                    // of the first `rotary` turns by axis `i % 3` within its
                    // section, partner `rotary / 2` away (`rope_mrope`).
                    let mrope = alt == 1;
                    let rotary = m.u32("rotary");
                    let (span, s1, s2) = if mrope {
                        (rotary / 2, m.u32("s1"), m.u32("s2"))
                    } else {
                        (m.u32("span"), 0, 0)
                    };
                    vec![
                        BoundAttr::Bool(written),
                        BoundAttr::U32(m.u32("d")),
                        BoundAttr::F32(q_eps),
                        BoundAttr::F32(k_eps),
                        BoundAttr::U32(rotary),
                        BoundAttr::U32(span),
                        BoundAttr::F32(m.f32("theta")),
                        BoundAttr::Bool(mrope),
                        BoundAttr::U32(s1),
                        BoundAttr::U32(s2),
                    ]
                },
            )
        }
        "fused.norm_rope" => {
            let rm = find_rmsnorm(&nodes, values)?;
            let rotated = if form == "first" { "first" } else { "last" };
            let mut attrs = if form == "first" {
                vec![
                    BoundAttr::Str(rotated.into()),
                    BoundAttr::U32(m.u32("head_dim")),
                    BoundAttr::U32(m.u32("rotary_dim")),
                    BoundAttr::U32(m.u32("span")),
                    BoundAttr::F32(m.f32("theta")),
                    BoundAttr::F32(rm.eps),
                    BoundAttr::Bool(false),
                    BoundAttr::Bool(false),
                ]
            } else {
                let (hd, rot, theta, interleaved, inverse, yarn) = rope_last_attrs(m.op("q_out"))?;
                let mut v = vec![
                    BoundAttr::Str(rotated.into()),
                    BoundAttr::U32(hd),
                    BoundAttr::U32(rot),
                    BoundAttr::None,
                    BoundAttr::F32(theta),
                    BoundAttr::F32(rm.eps),
                    BoundAttr::Bool(interleaved),
                    BoundAttr::Bool(inverse),
                ];
                push_yarn(&mut v, yarn, rot, theta);
                return Some(build(
                    sym,
                    alt,
                    vec![
                        Some(m.value("x")),
                        Some(m.value("positions")),
                        m.get("weight"),
                    ],
                    vec![Some(m.value("q_out"))],
                    v,
                ));
            };
            push_yarn(&mut attrs, None, 0, 0.0);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("positions")),
                    m.get("weight"),
                ],
                vec![Some(m.value("q_out"))],
                attrs,
            )
        }
        "fused.norm_rope_pair" => {
            let rms = all_rmsnorms(&nodes, values);
            let q_eps = rms.first().map_or(1e-6, |r| r.eps);
            let kv_eps = rms.get(1).map_or(q_eps, |r| r.eps);
            let (hd, rot, theta, interleaved, inverse, yarn) = rope_last_attrs(m.op("q_out"))?;
            let mut attrs = vec![
                BoundAttr::U32(hd),
                BoundAttr::U32(rot),
                BoundAttr::F32(theta),
                BoundAttr::F32(q_eps),
                BoundAttr::F32(kv_eps),
                BoundAttr::Bool(interleaved),
                BoundAttr::Bool(inverse),
            ];
            push_yarn(&mut attrs, yarn, rot, theta);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("q")),
                    Some(m.value("kv")),
                    Some(m.value("weight")),
                    Some(m.value("positions")),
                    Some(m.value("cache")),
                    Some(m.value("write_page")),
                    Some(m.value("write_offset")),
                ],
                vec![Some(m.value("q_out"))],
                attrs,
            )
        }
        "fused.norm_rope_last_append" => {
            let rm = find_rmsnorm(&nodes, values)?;
            let (hd, rot, theta, interleaved, inverse, yarn) = rope_last_attrs(m.op("y"))?;
            let mut attrs = vec![
                BoundAttr::U32(hd),
                BoundAttr::U32(rot),
                BoundAttr::F32(theta),
                BoundAttr::F32(rm.eps),
                BoundAttr::Bool(interleaved),
                BoundAttr::Bool(inverse),
            ];
            push_yarn(&mut attrs, yarn, rot, theta);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("x")),
                    Some(m.value("weight")),
                    Some(m.value("positions")),
                    Some(m.value("cache")),
                    Some(m.value("write_page")),
                    Some(m.value("write_offset")),
                ],
                vec![],
                attrs,
            )
        }
        "fused.index_topk_rope" => {
            let (hd, rot, theta, interleaved, inverse, yarn) = rope_last_attrs(m.op("q_rot"))?;
            let score_kind = match m.op("selection") {
                Operation::Attn(Attn::IndexTopk { score, .. }) => match score {
                    IndexScore::Pooled => "pooled",
                    IndexScore::BlockMax => "block_max",
                    IndexScore::PooledTokens => "pooled_tokens",
                },
                _ => "pooled",
            };
            let mut attrs = vec![
                BoundAttr::U32(m.u32("heads")),
                BoundAttr::U32(hd),
                BoundAttr::U32(rot),
                BoundAttr::F32(theta),
                BoundAttr::U32(m.u32("top_k")),
                BoundAttr::U32(m.u32("ratio")),
                BoundAttr::Bool(interleaved),
                BoundAttr::Bool(inverse),
                BoundAttr::Str(score_kind.into()),
            ];
            push_yarn(&mut attrs, yarn, rot, theta);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("q")),
                    Some(m.value("positions")),
                    Some(m.value("keys")),
                    m.get("weights"),
                ],
                vec![Some(m.value("selection"))],
                attrs,
            )
        }
        "fused.pool_compress" => {
            let rm = find_rmsnorm(&nodes, values)?;
            let (hd, rot, theta, interleaved, inverse, yarn) = rope_last_attrs(m.op("rotated"))?;
            let mut attrs = vec![
                BoundAttr::U32(hd),
                BoundAttr::U32(m.u32("ratio")),
                BoundAttr::U32(rot),
                BoundAttr::F32(theta),
                BoundAttr::F32(rm.eps),
                BoundAttr::Bool(interleaved),
                BoundAttr::Bool(inverse),
            ];
            push_yarn(&mut attrs, yarn, rot, theta);
            build(
                sym,
                alt,
                vec![
                    Some(m.value("bpos")),
                    Some(m.value("breq")),
                    Some(m.value("brope")),
                    Some(m.value("pages")),
                    Some(m.value("weight")),
                    Some(m.value("pool")),
                    Some(m.value("write_page")),
                    Some(m.value("write_offset")),
                    m.get("ape"),
                    m.get("s_kv"),
                    m.get("s_score"),
                    m.get("s_page"),
                    m.get("s_off"),
                ],
                vec![],
                attrs,
            )
        }
        "fused.pool_attention" | "fused.pool_attention_floored" => {
            let window = match m.op("o") {
                Operation::Attn(Attn::Paged { window, .. }) => *window,
                _ => None,
            };
            let rotated = m.get("o_rot").is_some();
            let out = m.get("o_rot").unwrap_or_else(|| m.value("o_out"));
            let (rotary, theta, interleaved, inverse, yarn) = if rotated {
                let (_, r, th, il, inv, y) = rope_last_attrs(m.op("o_rot"))?;
                (Some(r), Some(th), il, inv, y)
            } else {
                (None, None, false, false, None)
            };
            let mut attrs = vec![
                BoundAttr::U32(m.u32("d")),
                BoundAttr::U32(m.u32("heads")),
                BoundAttr::U32(m.u32("kv_heads")),
                BoundAttr::U32(m.u32("ratio")),
                BoundAttr::F32(m.f32("sm_scale")),
                opt_u32(window),
                opt_u32(m.get_u32("top_k")),
                BoundAttr::Bool(rotated),
                opt_u32(rotary),
                opt_f32(theta),
                BoundAttr::Bool(interleaved),
                BoundAttr::Bool(inverse),
            ];
            push_yarn(
                &mut attrs,
                yarn,
                rotary.unwrap_or_default(),
                theta.unwrap_or_default(),
            );
            build(
                sym,
                alt,
                vec![
                    Some(m.value("q")),
                    Some(m.value("plan")),
                    Some(m.value("cache")),
                    Some(m.value("positions")),
                    Some(m.value("requests")),
                    Some(m.value("entries")),
                    Some(m.value("sink")),
                    m.get("selection"),
                    m.get("floor"),
                ],
                vec![Some(out)],
                attrs,
            )
        }

        // -----------------------------------------------------------------
        // 7. SSM
        // -----------------------------------------------------------------
        "fused.gdn_step" => {
            let qkv_width = match m.op("qkv") {
                Operation::Gather(Gather::SplitCols { widths, outs, .. })
                    if outs.len() == 2 && widths.len() == 2 =>
                {
                    widths[0]
                }
                _ => return None,
            };
            let (conv_width, dilation) = match m.op("conv") {
                Operation::Ssm(Ssm::CausalConv1d {
                    conv_width,
                    dilation,
                    epilogue: poem_ir::ConvOut::Silu,
                    ..
                }) => (*conv_width, *dilation),
                Operation::Ssm(Ssm::CausalConv1d { .. }) => return None,
                _ => (m.u32("conv_width"), m.u32("dilation")),
            };
            build(
                sym,
                alt,
                vec![
                    Some(m.value("qkvz")),
                    Some(m.value("conv_weight")),
                    Some(m.value("conv_state")),
                    Some(m.value("ba")),
                    Some(m.value("dt_bias")),
                    Some(m.value("a_log")),
                    Some(m.value("state")),
                ],
                vec![Some(m.value("qkv")), Some(m.value("z")), Some(m.value("y"))],
                vec![
                    BoundAttr::U32(qkv_width),
                    BoundAttr::U32(conv_width),
                    BoundAttr::U32(dilation),
                    BoundAttr::U32(m.u32("k_heads")),
                    BoundAttr::U32(m.u32("v_heads")),
                    BoundAttr::U32(m.u32("k_dim")),
                    BoundAttr::U32(m.u32("v_dim")),
                ],
            )
        }

        _ => {
            *unknown = true;
            return None;
        }
    })
}
