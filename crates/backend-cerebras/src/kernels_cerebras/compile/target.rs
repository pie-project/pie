//! The wafer's decode target: the model's [`Shape`] read off its trace ([`shape`]), the role
//! kernels its layers take ([`super::kernels::KernelSet`]), and its plan ([`plan`]): the search's
//! fastest partition that builds. [`plan_shape`] does the same for a shape stated outright.

use poem_ir::{
    Attn, Def, Elemwise, Gather, GluAct, Guard, Linear, NormAxis, NormWeight, Operation, RopeFreqs,
    RouteScore, Ssm, Trace, Turn, ValueId,
};

use super::compose::BiasOn;
use super::plan::{
    Act, AttnSpec, GdnSpec, HeadSpec, LayerKind, MlpSpec, MoeSpec, NormSpec, Plan, PleSpec, Preset,
    RopeSpec, Shape, SigmoidRoute, YarnSpec,
};

type R<T> = Result<T, String>;

/// What one decoder layer's nodes state.
#[derive(Default)]
struct Layer {
    /// The KV cache the layer appends to (it owns its KV).
    owns: Option<ValueId>,
    /// The cache its attention reads, and the window it reads over.
    reads: Option<(ValueId, Option<u32>)>,
    /// q heads, KV heads and head dim of its attention.
    heads: Option<(u32, u32, u32)>,
    gdn: Option<GdnSpec>,
    glu: Option<(u32, GluAct)>,
    /// The MLPs the layer runs, (routed, width, activation): its routed experts', a shared
    /// expert's or a dense MLP's; and the node the last one's match ends before.
    mlps: Vec<(bool, u32, GluAct)>,
    glu_end: usize,
    sigmoid: Option<SigmoidRoute>,
    /// The picked experts weighed by their softmax over every expert ([`whole_softmax`]).
    whole_softmax: bool,
    moe: Option<(u32, u32)>,
    row_norms: u32,
    head_norm: bool,
    plus_one: bool,
    gate: bool,
    sink: bool,
    /// Biases: q / k / v, the output projection, the router, the experts' legs.
    bias: bool,
    o_bias: bool,
    router_bias: bool,
    expert_bias: bool,
    /// The experts' banks quantized.
    quantized: bool,
    rope: Option<RopeSpec>,
}

/// Whether a node guarded by `g` runs on the wafer: every request it serves is one token at a
/// time (the token loop).
fn runs(trace: &Trace, g: &Guard) -> bool {
    poem_compiler::spatial::layer::single_token(trace, g)
}

/// The node that makes `v`, if an op does.
fn maker(trace: &Trace, v: ValueId) -> Option<&Operation> {
    match trace.values.get(v.0 as usize).map(|d| &d.def) {
        Some(Def::Op(n)) => trace.nodes.get(*n as usize).map(|n| &n.op),
        _ => None,
    }
}

/// Whether `v` is a projection's output, through casts and a column split: `Some(true)` the
/// routed experts', `Some(false)` a dense one's.
fn projected(trace: &Trace, mut v: ValueId) -> Option<bool> {
    for _ in 0..4 {
        match maker(trace, v) {
            Some(Operation::Linear(Linear::IndexedMatmul { .. })) => return Some(true),
            Some(Operation::Linear(_)) => return Some(false),
            Some(Operation::Elemwise(Elemwise::Cast { x, .. }))
            | Some(Operation::Gather(Gather::SplitCols { x, .. })) => v = *x,
            _ => return None,
        }
    }
    None
}

/// Whether `w` is each picked expert's share of the softmax over every expert, not over the
/// picked alone: `exp(logits[routes] - max) / sum(exp(logits - max))`, `logits` the f32 ones the
/// route picks by (or by their cast).
fn whole_softmax(trace: &Trace, w: ValueId) -> bool {
    let binary = |v: ValueId, want: poem_ir::BinaryOp| match maker(trace, v) {
        Some(Operation::Elemwise(Elemwise::Binary { x, y, op, .. })) if *op == want => {
            Some((*x, *y))
        }
        _ => None,
    };
    let exp = |v: ValueId| match maker(trace, v) {
        Some(Operation::Elemwise(Elemwise::Unary {
            x,
            op: poem_ir::UnaryOp::Exp,
            ..
        })) => Some(*x),
        _ => None,
    };
    let reduce = |v: ValueId, want: poem_ir::ReduceOp| match maker(trace, v) {
        Some(Operation::Elemwise(Elemwise::Reduce {
            x,
            op,
            axis: poem_ir::ReduceAxis::Row,
            ..
        })) if *op == want => Some(*x),
        _ => None,
    };
    let uncast = |v: ValueId| match maker(trace, v) {
        Some(Operation::Elemwise(Elemwise::Cast { x, .. })) => *x,
        _ => v,
    };
    let read = || -> Option<()> {
        let (picked, total) = binary(w, poem_ir::BinaryOp::Div)?;
        let (at, top) = binary(exp(picked)?, poem_ir::BinaryOp::Sub)?;
        let logits = reduce(top, poem_ir::ReduceOp::Max)?;
        let (all, top2) = binary(
            exp(reduce(total, poem_ir::ReduceOp::Sum)?)?,
            poem_ir::BinaryOp::Sub,
        )?;
        let Some(Operation::Elemwise(Elemwise::Peer { x, at: routes, .. })) = maker(trace, at)
        else {
            return None;
        };
        let Some(Operation::Linear(Linear::MoeRoute {
            logits: picked_by,
            routes: r,
            ..
        })) = maker(trace, uncast(*routes))
        else {
            return None;
        };
        (*r == uncast(*routes)
            && *x == logits
            && all == logits
            && top2 == top
            && uncast(*picked_by) == logits)
            .then_some(())
    };
    read().is_some()
}

/// The MoE model's experts (`routes`: the first routed layer's experts and top k): every routed
/// layer's experts of one width and activation, a shared expert beside them run as `shared` more
/// experts every token takes (its width a multiple of theirs, its output added), and dense layers
/// only before the routed ones, each run as experts a token takes (its width padded to theirs,
/// at most the experts a token takes).
fn moe_spec(trace: &Trace, layers: &[Layer], routes: (u32, u32)) -> R<MoeSpec> {
    let (experts, top_k) = routes;
    let routed = |y: &Layer| y.mlps.iter().filter(|m| m.0).cloned().collect::<Vec<_>>();
    let first = layers
        .iter()
        .position(|y| y.moe.is_some())
        .ok_or("wafer: no routed layer")?;
    let (_, ie, act) = routed(&layers[first])
        .first()
        .cloned()
        .ok_or("wafer: routed experts with no GLU")?;
    let mut shared = None;
    for (l, y) in layers.iter().enumerate() {
        let dense: Vec<_> = y.mlps.iter().filter(|m| !m.0).cloned().collect();
        if dense.iter().any(|m| m.2 != act) {
            return Err(format!(
                "wafer: layer {l}'s dense MLP's activation is not its experts'"
            ));
        }
        if l < first {
            if dense.len() != 1 || y.moe.is_some() {
                return Err(format!("wafer: layer {l} runs {} dense MLPs", dense.len()));
            }
            continue;
        }
        let r = routed(y);
        if y.moe != Some(routes)
            || r.len() != 1
            || r[0].1 != ie
            || r[0].2 != act
            || y.sigmoid != layers[first].sigmoid
            || y.whole_softmax != layers[first].whole_softmax
        {
            return Err(format!(
                "wafer: layer {l}'s MLP is not layer {first}'s routed experts (dense layers \
                 run only before the routed ones)"
            ));
        }
        let width: u32 = dense.iter().map(|m| m.1).sum();
        if !width.is_multiple_of(ie) {
            return Err(format!(
                "wafer: layer {l}'s shared expert is {width} wide, not a multiple of the experts' {ie}"
            ));
        }
        if *shared.get_or_insert(width / ie) != width / ie {
            return Err(format!(
                "wafer: layer {l}'s shared expert is not the others'"
            ));
        }
    }
    let shared = shared.unwrap_or(0);
    let picks = top_k + shared;
    for (l, y) in layers[..first].iter().enumerate() {
        let w = y.mlps[0].1;
        if w.div_ceil(ie) > picks {
            return Err(format!(
                "wafer: layer {l}'s dense MLP of {w} is more than the {picks} experts of {ie} a \
                 token takes"
            ));
        }
    }
    let m = MoeSpec {
        experts,
        top_k,
        expert_intermediate: ie,
        router_bias: layers.iter().any(|y| y.router_bias),
        expert_bias: layers.iter().any(|y| y.expert_bias),
        quantized: layers.iter().any(|y| y.quantized),
        shared,
        dense_first: first as u32,
        sigmoid: layers[first].sigmoid,
        whole_softmax: layers[first].whole_softmax,
    };
    if m.whole_softmax && m.sigmoid.is_some() {
        return Err("wafer: a sigmoid router weighed by a softmax over every expert".into());
    }
    if (shared > 0 || first > 0) && (m.quantized || m.expert_bias) {
        return Err(
            "wafer: a shared expert or dense layers beside quantized or biased experts".into(),
        );
    }
    // a shared expert's params are its gate | up and down alone (no gate of its own)
    if shared > 0
        && let Some(p) = trace.params.iter().find(|p| {
            p.name.contains("mlp.shared")
                && !p.name.ends_with("mlp.shared.gate_up")
                && !p.name.ends_with("mlp.shared.down")
        })
    {
        return Err(format!("wafer: a shared expert with {}", p.name));
    }
    Ok(m)
}

pub(crate) fn act(a: &GluAct) -> R<Act> {
    match a {
        GluAct::Swiglu => Ok(Act::Silu),
        GluAct::GegluTanh => Ok(Act::GeluTanh),
        GluAct::SwigluAlpha { .. } => Ok(Act::SwigluOai),
        a => Err(format!("wafer: no kernel runs the MLP activation {a:?}")),
    }
}

/// A rotation as the CY's RoPE tables take it: the trace's frequencies kept only where they are
/// not `theta`'s own (a scaled rotation), a proportional rotation's span, YaRN's stretch, and a
/// scale on cos / sin (LongRoPE's).
fn rope(theta: f32, head_dim: u32, turn: &Turn, freqs: Option<&RopeFreqs>) -> R<RopeSpec> {
    let (rotary_dims, span, yarn) = match turn {
        Turn::Partial { rotary_dim, span } => (
            *rotary_dim,
            (*span != rotary_dim / 2).then_some(*span),
            None,
        ),
        Turn::Yarn { yarn, .. } => (
            head_dim,
            None,
            Some(YarnSpec {
                factor: yarn.factor,
                beta_fast: yarn.beta_fast,
                beta_slow: yarn.beta_slow,
                original: yarn.original_max_position,
            }),
        ),
        _ => (head_dim, None, None),
    };
    let mscale = freqs.map(|f| f.mscale).filter(|&m| m != 1.0);
    if mscale.is_some() && yarn.is_some() {
        return Err("wafer: a YaRN rotation with its own cos / sin scale".into());
    }
    let freqs = match freqs {
        None => None,
        Some(f) => {
            let own = (0..rotary_dims / 2)
                .map(|i| 1.0 / f64::from(theta).powf(f64::from(2 * i) / f64::from(rotary_dims)));
            let same = f.inv_freq.len() == (rotary_dims / 2) as usize
                && f.inv_freq
                    .iter()
                    .zip(own)
                    .all(|(&a, b)| (f64::from(a) - b).abs() <= 1e-6 * b);
            (!same).then(|| f.inv_freq.clone())
        }
    };
    Ok(RopeSpec {
        theta,
        rotary_dims,
        freqs,
        span,
        yarn,
        global: None,
        mscale,
    })
}

/// The model's [`Shape`], read off its trace: the layers (GDN, attention over the whole sequence
/// or a window, or over another layer's KV) and their dims, the MLP and its experts, the per-layer
/// inputs, the head, RoPE and the norms. A node that runs on the wafer and has no phase of the
/// layer program ([`poem_compiler::spatial::layer::lower`]) is refused by name, not dropped.
pub fn shape(trace: &Trace) -> R<Shape> {
    let analysis =
        poem_compiler::analysis::analyze(trace).map_err(|e| format!("{}: {e}", trace.name))?;
    let (mut vocab, mut table, mut hidden) = (0, None, 0);
    let (mut tied, mut softcap, mut eps, mut ple) = (false, None, None, None);
    let mut layers: Vec<Layer> = Vec::new();
    // Every node that runs has a phase, or the trace is refused by its name.
    poem_compiler::spatial::layer::lower(trace, &analysis, &|g| runs(trace, g))?;
    let active: Vec<bool> = trace.nodes.iter().map(|n| runs(trace, &n.guard)).collect();
    let (_, partitioned) = poem_compiler::spatial::partition::partition_trunk(trace, &active);
    for (at, node) in trace.nodes.iter().enumerate() {
        let Some(l) = partitioned[at].map(|b| b.ordinal) else {
            match &node.op {
                // The token embedding: the last plain (unweighted) gather before the first layer.
                // A multimodal trace's encoders run before it and gather their own tables
                // (position embeddings, weighted by their grid taps).
                Operation::Gather(Gather::Embed {
                    table: t,
                    vocab: v,
                    weights: None,
                    ..
                }) if layers.is_empty() => {
                    (vocab, table) = (*v, Some(*t));
                    if let Some(Def::Weight(p)) = trace.values.get(t.0 as usize).map(|d| &d.def) {
                        hidden =
                            trace.params[*p as usize].shape.get(1).copied().unwrap_or(0) as u32;
                    }
                }
                Operation::Linear(Linear::Matmul {
                    w, logits: true, ..
                }) => {
                    tied = Some(*w) == table;
                }
                Operation::Elemwise(Elemwise::Unary {
                    op: poem_ir::UnaryOp::Tanh,
                    y: t,
                    ..
                }) => {
                    if let (
                        Some(poem_ir::Node {
                            op:
                                Operation::Elemwise(Elemwise::Fill {
                                    like,
                                    width: 1,
                                    value: cap,
                                    y: k,
                                }),
                            ..
                        }),
                        Some(poem_ir::Node {
                            op:
                                Operation::Elemwise(Elemwise::Binary {
                                    x,
                                    y,
                                    op: poem_ir::BinaryOp::Mul,
                                    ..
                                }),
                            ..
                        }),
                    ) = (trace.nodes.get(at + 1), trace.nodes.get(at + 2))
                        && *like == *t
                        && *x == *t
                        && *y == *k
                        && *cap > 1.0
                    {
                        softcap = Some(*cap);
                    }
                }
                Operation::Gather(Gather::Slice { width, .. }) => ple = Some(*width),
                _ => {}
            }
            continue;
        };
        let l = l as usize;
        if layers.len() <= l {
            layers.resize_with(l + 1, Layer::default);
        }
        let y = &mut layers[l];
        let refuse = |what: String| format!("{}: layer {l}: {what}", trace.name);
        if at >= y.glu_end
            && let Some((n, m)) = poem_ir::decode_glu_prefix(&trace.nodes[at..], &trace.values)
        {
            y.glu.get_or_insert((m.intermediate, m.act));
            y.glu_end = at + n.max(1);
            // (an MLP's up leg is a projection's; Gemma's per-layer input gate's is the input)
            if let Some(routed) = m.packed.or(m.up).and_then(|v| projected(trace, v)) {
                y.mlps.push((routed, m.intermediate, m.act));
            }
        }
        match &node.op {
            Operation::Elemwise(Elemwise::Binary {
                y: bias,
                op: poem_ir::BinaryOp::Add,
                ..
            }) if matches!(
                trace.values.get(bias.0 as usize).map(|d| &d.def),
                Some(Def::Weight(_))
            ) =>
            {
                let name = match trace.values.get(bias.0 as usize).map(|d| &d.def) {
                    Some(Def::Weight(p)) => trace.params[*p as usize].name.as_str(),
                    _ => "",
                };
                match crate::kernels_cerebras::compile::compose::bias_on(name) {
                    Some(BiasOn::Qkv) => y.bias = true,
                    Some(BiasOn::O) => y.o_bias = true,
                    Some(BiasOn::Router) => y.router_bias = true,
                    None if matches!(name.rsplit('.').next(), Some("dt_bias" | "a_log")) => {}
                    None => {
                        return Err(refuse(format!(
                            "elemwise.binary bias of {name}: no kernel adds that bias"
                        )));
                    }
                }
            }
            Operation::Linear(Linear::IndexedMatmul {
                bias, quantized, ..
            }) => {
                y.expert_bias |= bias.is_some();
                // (an affine bank is landed bf16: only MXFP4 experts stay quantized)
                y.quantized |= *quantized
                    && trace
                        .params
                        .iter()
                        .any(|p| p.dtype == poem_ir::Dtype::Mxfp4);
            }
            Operation::Gather(poem_ir::Gather::Embed {
                ids,
                weights: Some(_),
                ..
            }) if matches!(
                trace.values.get(ids.0 as usize).map(|d| &d.def),
                Some(Def::Op(n))
                    if matches!(
                        trace.nodes.get(*n as usize).map(|n| &n.op),
                        Some(Operation::Linear(Linear::MoeRoute { .. }))
                    )
            ) =>
            {
                y.expert_bias = true;
            }
            Operation::Linear(Linear::WeightedSum {
                weights: Some(w),
                shared: None,
                ..
            }) if !matches!(
                maker(trace, *w),
                Some(Operation::Linear(Linear::MoeRoute { .. }))
            ) =>
            {
                if !whole_softmax(trace, *w) {
                    return Err(refuse(
                        "linear.weighted_sum by weights no router states: the router kernel \
                         weighs by a softmax over the top k or over every expert"
                            .into(),
                    ));
                }
                y.whole_softmax = true;
            }
            Operation::Linear(Linear::WeightedSum {
                shared: Some(_), ..
            }) => {
                return Err(refuse(
                    "linear.moe_combine with a shared expert: no kernel adds one".into(),
                ));
            }
            Operation::Linear(Linear::MoeRoute {
                ids,
                table,
                bias,
                scale,
                hint,
                score,
                ..
            }) if ids.is_none()
                && table.is_none()
                && scale.is_none()
                && hint.is_none()
                && matches!(score, RouteScore::Sigmoid { .. })
                && bias.is_none_or(|b| {
                    matches!(
                        trace.values.get(b.0 as usize).map(|d| &d.def),
                        Some(Def::Weight(p)) if trace.params[*p as usize].name.ends_with("mlp.bias")
                    )
                }) =>
            {
                if let RouteScore::Sigmoid {
                    renormalize,
                    scaling,
                } = score
                {
                    y.sigmoid = Some(SigmoidRoute {
                        renormalize: *renormalize,
                        scaling: *scaling,
                        pick_bias: bias.is_some(),
                    });
                }
                if let Operation::Linear(Linear::MoeRoute { experts, top_k, .. }) = &node.op {
                    y.moe = Some((*experts, *top_k));
                }
            }
            Operation::Linear(Linear::MoeRoute {
                ids,
                table,
                bias,
                scale,
                hint,
                score,
                ..
            }) if !matches!(score, RouteScore::Softmax)
                || ids.is_some()
                || table.is_some()
                || bias.is_some()
                || scale.is_some()
                || hint.is_some() =>
            {
                return Err(refuse(format!(
                    "linear.moe_route scored {score:?} (a pick bias, gain, hint or table: {}): \
                     the router kernel runs a softmax over the top k only",
                    bias.is_some() || scale.is_some() || hint.is_some() || table.is_some()
                )));
            }
            Operation::Ssm(Ssm::GatedDelta { householder, .. }) if *householder > 1 => {
                return Err(refuse(format!(
                    "ssm.gated_delta of {householder} updates a row: the scan kernel steps one"
                )));
            }
            Operation::Attn(Attn::KvAppend { cache, .. }) => y.owns = Some(*cache),
            Operation::Attn(Attn::Paged {
                plan,
                cache,
                window,
                ..
            }) => {
                y.reads = Some((*cache, *window));
                if let Some(Operation::Attn(Attn::Plan {
                    q_heads,
                    kv_heads,
                    head_dim,
                    ..
                })) = maker(trace, *plan)
                {
                    y.heads = Some((*q_heads, *kv_heads, *head_dim));
                }
            }
            Operation::Elemwise(Elemwise::Fill { .. })
                if poem_ir::decode_sink_prefix(&trace.nodes[at..]).is_some() =>
            {
                y.sink = true;
            }
            Operation::Ssm(Ssm::GatedDelta {
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                ..
            }) => {
                y.gdn = Some(GdnSpec {
                    key_heads: *k_heads,
                    value_heads: *v_heads,
                    key_dim: *k_dim,
                    value_dim: *v_dim,
                });
            }
            Operation::Linear(Linear::MoeRoute { experts, top_k, .. }) => {
                y.moe = Some((*experts, *top_k));
            }
            Operation::Elemwise(Elemwise::Cast { .. }) => {
                if let Some((_, m)) =
                    poem_ir::decode_rmsnorm_prefix(&trace.nodes[at..], &trace.values)
                {
                    eps.get_or_insert(m.eps);
                    match m.axis {
                        NormAxis::Row => {
                            y.row_norms += 1;
                            y.plus_one |= matches!(m.weight, NormWeight::PlusOne(_));
                        }
                        NormAxis::Head(_) => y.head_norm = true,
                        NormAxis::Group(_) => {}
                    }
                }
            }
            Operation::Elemwise(Elemwise::Binary {
                x,
                y: rhs,
                op: poem_ir::BinaryOp::Mul,
                ..
            }) => {
                let unwrap_cast = |v: ValueId| match maker(trace, v) {
                    Some(Operation::Elemwise(Elemwise::Cast { x, .. })) => *x,
                    _ => v,
                };
                let is_attn = |v: ValueId| {
                    let u = unwrap_cast(v);
                    if matches!(maker(trace, u), Some(Operation::Attn(Attn::Paged { .. }))) {
                        return true;
                    }
                    matches!(
                        trace.values.get(u.0 as usize).map(|d| &d.def),
                        Some(Def::Op(n)) if *n >= 11
                            && poem_ir::decode_sink_prefix(&trace.nodes[*n as usize - 11..])
                                .is_some_and(|(_, sm)| sm.o_out == u)
                    )
                };
                let is_sig = |v: ValueId| {
                    matches!(
                        maker(trace, unwrap_cast(v)),
                        Some(Operation::Elemwise(Elemwise::Unary {
                            op: poem_ir::UnaryOp::Sigmoid,
                            ..
                        }))
                    )
                };
                if (is_attn(*x) && is_sig(*rhs)) || (is_attn(*rhs) && is_sig(*x)) {
                    y.gate = true;
                }
            }
            Operation::Elemwise(Elemwise::Rope {
                theta,
                turn,
                head_dim,
                freqs,
                ..
            }) if y.rope.is_none() => {
                y.rope = Some(rope(*theta, *head_dim, turn, freqs.as_ref())?);
            }
            Operation::Gather(Gather::Slice { width, .. }) => ple = Some(*width),
            _ => {}
        }
    }
    if vocab == 0 || hidden == 0 || layers.is_empty() {
        return Err(format!("{}: no embedding or no layers", trace.name));
    }
    let owner = |c: ValueId| layers.iter().position(|y| y.owns == Some(c));
    let mut kinds = Vec::with_capacity(layers.len());
    for (l, y) in layers.iter().enumerate() {
        kinds.push(match (y.gdn, y.reads) {
            (Some(_), _) => LayerKind::Gdn,
            (None, Some((cache, window))) if y.owns == Some(cache) => match window {
                Some(window) => LayerKind::Sliding { window },
                None => LayerKind::Global,
            },
            (None, Some((cache, window))) => LayerKind::SharedKv {
                from: owner(cache)
                    .ok_or_else(|| format!("layer {l} reads a cache no layer writes"))?
                    as u32,
                sliding: window.is_some(),
            },
            (None, None) => return Err(format!("layer {l}: no mixer the wafer runs")),
        });
    }
    let attention = |sliding: bool| {
        layers.iter().zip(&kinds).find_map(|(y, k)| {
            let s = matches!(k, LayerKind::Sliding { .. });
            (matches!(k, LayerKind::Sliding { .. } | LayerKind::Global) && s == sliding)
                .then_some(y.heads)
                .flatten()
        })
    };
    let (q_heads, kv_heads, head_dim) = attention(true)
        .or(attention(false))
        .ok_or("wafer: no attention layer")?;
    let global_head_dim = attention(true)
        .and(attention(false))
        .map(|(_, _, hd)| hd)
        .filter(|&hd| hd != head_dim);
    let global_kv_heads = attention(true)
        .and(attention(false))
        .map(|(_, kv, _)| kv)
        .filter(|&kv| kv != kv_heads);
    let (moe, intermediate, glu) = match layers.iter().find_map(|y| y.moe) {
        None => {
            // a dense model: one MLP a layer
            if let Some(l) = layers.iter().position(|y| y.mlps.len() > 1) {
                return Err(format!(
                    "wafer: layer {l} runs {} MLPs (a parallel dense MLP): the kernels run one",
                    layers[l].mlps.len()
                ));
            }
            let (intermediate, glu) = layers[0].glu.ok_or("wafer: layer 0 has no MLP")?;
            (None, intermediate, glu)
        }
        Some(routes) => {
            let m = moe_spec(trace, &layers, routes)?;
            let act = layers
                .iter()
                .find_map(|y| y.mlps.iter().find(|m| m.0).map(|m| m.2))
                .ok_or("wafer: routed experts with no GLU")?;
            (Some(m), m.expert_intermediate, act)
        }
    };
    let mut rope = layers
        .iter()
        .find_map(|y| y.rope.clone())
        .unwrap_or(RopeSpec {
            theta: 0.0,
            rotary_dims: head_dim,
            freqs: None,
            span: None,
            yarn: None,
            global: None,
            mscale: None,
        });
    rope.global = layers
        .iter()
        .zip(&kinds)
        .find_map(|(y, k)| {
            matches!(k, LayerKind::Global)
                .then(|| y.rope.clone())
                .flatten()
        })
        .filter(|g| *g != rope)
        .map(Box::new);
    Ok(Shape {
        hidden,
        vocab,
        attn: AttnSpec {
            q_heads,
            kv_heads,
            head_dim,
            global_head_dim,
            global_kv_heads,
            output_gate: layers.iter().any(|y| y.gate),
            qk_norm: layers.iter().any(|y| y.head_norm),
            sinks: layers.iter().any(|y| y.sink),
            bias: layers.iter().any(|y| y.bias),
            o_bias: layers.iter().any(|y| y.o_bias),
        },
        mlp: MlpSpec {
            intermediate,
            act: act(&glu)?,
            layer_widths: layers
                .iter()
                .map(|y| y.glu.as_ref().map_or(intermediate, |g| g.0))
                .collect(),
        },
        moe,
        gdn: layers.iter().find_map(|y| y.gdn),
        ple: ple.map(|width| PleSpec { width }),
        head: HeadSpec {
            tied,
            final_softcap: softcap,
        },
        rope,
        norm: NormSpec {
            eps: eps.unwrap_or(1e-6),
            unit_offset: layers.iter().any(|y| y.plus_one),
            sandwich: layers.iter().any(|y| y.row_norms >= 4),
        },
        layers: kinds,
    })
}

/// The plan chosen, with the preset (overrides set) it came from.
#[derive(Clone, Debug)]
pub struct Planned {
    pub plan: Plan,
    pub preset: Preset,
}

/// The plan of `trace`: its shape, then the search's, with the overrides and positions `ask`
/// states.
pub fn plan(trace: &Trace, ask: &Ask) -> R<Planned> {
    plan_shape(shape(trace)?, ask)
}

/// The plan of a shape stated outright, chosen as [`plan`] chooses: the search's fastest
/// partition ([`crate::kernels_cerebras::compile::search`]).
pub fn plan_shape(shape: Shape, ask: &Ask) -> R<Planned> {
    Preset::default().set(&ask.set)?;
    let asked = crate::kernels_cerebras::compile::search::Asked {
        positions: ask.positions,
        set: ask.set.clone(),
    };
    crate::kernels_cerebras::compile::search::search(&shape, &asked, 1)
        .map(|mut f| f.remove(0).planned)
}

/// What a plan is asked for beyond the model: overrides of its keys (`K=V,...`) and the positions
/// it must serve.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    pub set: String,
    pub positions: Option<u32>,
}

/// The shipping models' deployments.
#[cfg(test)]
pub(crate) const SHIPPING: [&str; 9] = [
    "qwen35(size=d0p8b)-bf16-kv-bf16",
    "qwen35(size=d4b)-bf16-kv-bf16",
    "qwen35(size=d9b)-bf16-kv-bf16",
    "qwen3(size=8b)-bf16-kv-bf16",
    "llama3(size=8b)-bf16-kv-bf16",
    "gemma4(size=e2b)-bf16-kv-bf16",
    "gemma4(size=e4b)-bf16-kv-bf16",
    "gemma4(size=12b)-bf16-kv-bf16",
    "gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
];

/// The search's plan of catalog deployment `name`, searched once a test run.
#[cfg(test)]
pub(crate) fn searched(name: &str) -> Planned {
    use std::sync::{Arc, Mutex, OnceLock};
    type Cells = Mutex<std::collections::BTreeMap<String, Arc<OnceLock<Planned>>>>;
    static CELLS: OnceLock<Cells> = OnceLock::new();
    let cell = CELLS
        .get_or_init(Cells::default)
        .lock()
        .unwrap()
        .entry(name.to_string())
        .or_default()
        .clone();
    cell.get_or_init(|| {
        let t = poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Cerebras);
        plan(&t, &Ask::default()).unwrap_or_else(|e| panic!("{name}: {e}"))
    })
    .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_cerebras::compile::kernels::KernelSet;
    use crate::kernels_cerebras::compile::program::Program;

    fn trace(name: &str) -> Trace {
        poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Cerebras)
    }

    /// Every shipping model plans from its trace, on its kernel set, its head holding the
    /// vocabulary.
    #[test]
    fn shipping_models_plan_from_their_traces() {
        for (name, set) in [
            ("qwen35(size=d9b)-bf16-kv-bf16", KernelSet::Own),
            ("qwen35(size=d4b)-bf16-kv-bf16", KernelSet::Own),
            ("qwen35(size=d0p8b)-bf16-kv-bf16", KernelSet::Own),
            ("qwen3(size=8b)-bf16-kv-bf16", KernelSet::Own),
            ("gemma4(size=e2b)-bf16-kv-bf16", KernelSet::Shared),
            ("gemma4(size=e4b)-bf16-kv-bf16", KernelSet::Shared),
            ("gemma4(size=12b)-bf16-kv-bf16", KernelSet::Windows),
            (
                "gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
                KernelSet::Experts,
            ),
            ("llama3(size=8b)-bf16-kv-bf16", KernelSet::Own),
        ] {
            let p = searched(name).plan;
            assert_eq!(KernelSet::of_shape(&p.shape), set, "{name}");
            let h = &p.partition.head;
            assert!(
                u64::from(h.rows.max(h.cols)) * u64::from(h.vocab_rows) >= u64::from(p.shape.vocab),
                "{name}"
            );
            // (E4B's KV of a unit count its layer kinds divide holds 3584)
            let positions = if name.starts_with("gemma4(size=e4b)") {
                3584
            } else {
                4096
            };
            assert_eq!(p.contract.positions, positions, "{name}");
            // every unit runs unit 0's kernels: its layers of unit 0's kinds
            let k = p.partition.layers_per_unit as usize;
            let kinds = |u: usize| -> Vec<(bool, bool, u32)> {
                (u * k..(u + 1) * k)
                    .map(|l| {
                        let kind = &p.shape.layers[l];
                        (
                            matches!(
                                kind,
                                LayerKind::Global | LayerKind::SharedKv { sliding: false, .. }
                            ),
                            matches!(kind, LayerKind::SharedKv { .. }),
                            p.shape.mlp.width(l as u32),
                        )
                    })
                    .collect()
            };
            for u in 1..p.partition.units as usize {
                let (a, b) = (kinds(0), kinds(u));
                assert!(
                    a.iter().zip(&b).all(|(x, y)| x.0 == y.0)
                        && b.iter().all(|y| y.1 == b[0].1 && y.2 == b[0].2),
                    "{name}: unit {u}'s layers {b:?}, unit 0's {a:?}"
                );
            }
        }
    }

    /// The positions asked for bound the plan: the RoPE tables' levels follow them, and more than
    /// any partition holds find none.
    #[test]
    fn positions_bound_the_plan() {
        let p = searched("qwen35(size=d0p8b)-bf16-kv-bf16").plan;
        assert_eq!((p.contract.positions, p.contract.rope_levels), (4096, 4));
        let ask = Ask {
            positions: Some(1 << 20),
            ..Ask::default()
        };
        let e = plan(&trace("qwen35(size=d0p8b)-bf16-kv-bf16"), &ask).unwrap_err();
        assert!(e.contains("the search found no partition"), "{e}");
    }

    /// A GDN layer's state row k lives on weight row k: Qwen3.5-0.8B's search keeps a key head's
    /// 128 rows, and 64 rows (the chip's wrong tokens, 1603 / 1606) find no partition.
    #[test]
    fn a_gdn_unit_holds_every_key_row() {
        let p = searched("qwen35(size=d0p8b)-bf16-kv-bf16").plan;
        assert!(p.partition.rows >= p.shape.gdn.unwrap().key_dim);
        let ask = Ask {
            set: "PY=64".into(),
            ..Ask::default()
        };
        let e = plan(&trace("qwen35(size=d0p8b)-bf16-kv-bf16"), &ask).unwrap_err();
        assert!(e.contains("the search found no partition"), "{e}");
    }

    /// The shared kernels' weight image links to more code where its KV rows are not a power of
    /// two and its sliding ring masks the window: Gemma 4 E2B's 96 rows (1280 B of room by the
    /// tiles alone, 128 B as linked) find no partition, and its search keeps 128 rows.
    #[test]
    fn a_shared_weight_image_counts_its_code_paths() {
        let p = searched("gemma4(size=e2b)-bf16-kv-bf16").plan;
        assert!(
            p.partition.kv_rows.is_power_of_two(),
            "{}",
            p.partition.kv_rows
        );
        let ask = Ask {
            set: "PY=96,NEG=43".into(),
            ..Ask::default()
        };
        let e = plan(&trace("gemma4(size=e2b)-bf16-kv-bf16"), &ask).unwrap_err();
        assert!(e.contains("the search found no partition"), "{e}");
    }

    /// A head whose vocabulary groups hold fewer ids than the vocabulary is refused.
    #[test]
    fn a_head_short_of_the_vocabulary_is_refused() {
        let mut p = searched("qwen35(size=d0p8b)-bf16-kv-bf16").plan;
        p.validate().unwrap();
        p.partition.head.rows = p.shape.vocab / p.partition.head.vocab_rows;
        let e = p.validate().unwrap_err();
        assert!(e.contains("holds less than the"), "{e}");
    }

    /// A partition is refused where it cannot link or serve: wider than the wafer, a head's dims
    /// not even over its columns; the search, moving the keys, finds none for an MLP no column
    /// count of the snake divides.
    #[test]
    fn fit_refuses_what_cannot_serve() {
        let t = trace("llama3(size=8b)-bf16-kv-bf16");
        let s = shape(&t).unwrap();
        let at = searched("llama3(size=8b)-bf16-kv-bf16").preset;
        let refused = |set: &str| {
            crate::kernels_cerebras::compile::floorplan::plan(&s, &at.clone().set(set).unwrap())
                .and_then(|p| Program::build(p).map(|_| ()))
                .unwrap_err()
        };
        let e = refused("PX=320");
        assert!(e.contains("dims over 40 columns"), "{e}");
        let e = refused("PX=288");
        assert!(e.contains("dims over 36 columns"), "{e}");
        let e = refused("PX=512");
        assert!(e.contains("over the wafer"), "{e}");
        let mut odd = s.clone();
        odd.mlp.intermediate += 64;
        let e = plan_shape(odd, &Ask::default()).unwrap_err();
        assert!(e.contains("the search found no partition"), "{e}");
    }
}
