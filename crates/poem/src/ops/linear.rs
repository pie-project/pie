use super::*;
use poem_ir::{GluAct, RouteScore};

/// `act . w^T`; a weight whose precision quantizes its activations has
/// them quantized first.
pub fn matmul(act: &Value, w: &Weight) -> Value {
    assert!(
        w.act.is_some() || w.dtype.fp8_blocks().is_none(),
        "`{}` is stored block-fp8, which a W8A8 product reads; declare it at fp8b128a8, fp8b32a8g32 or mxfp8a8g32",
        w.name,
    );
    let act = &turned(act, w);
    let r = act.rec();
    let y = r.fresh(tensor(act.rows(), w.dim(0), act.dtype()));
    match w.act {
        None => r.push(
            Linear::Matmul {
                act: act.id(),
                w: r.weight(w),
                y: y.id(),
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
            },
            &[act],
        ),
        Some(quant) => r.push(
            Linear::Matmul {
                act: act.id(),
                w: r.weight(w),
                quant: Some(quant),
                input_scales: input_scales(r, w, quant),
                scales: matches!(
                    w.dtype,
                    Dtype::Fp8b128
                        | Dtype::Fp8b32
                        | Dtype::Mxfp8
                        | Dtype::E4m3tile128
                        | Dtype::E4m3g128
                )
                .then(|| r.weight_plane(w, poem_ir::SCALES)),
                y: y.id(),
                logits: false,
            },
            &[act],
        ),
    }
    y
}

/// `act` as `w` reads it: turned by `w`'s `H·S` on a copy every product
/// stored against the same turn shares, `act` itself kept for its others.
fn turned(act: &Value, w: &Weight) -> Value {
    let Some(t) = &w.turn else {
        return act.clone();
    };
    let key = format!(
        "turn {:?} {:?} {} {}",
        act.id(),
        act.cond(),
        t.signs.name,
        t.block
    );
    act.rec().shared(key, || {
        super::elemwise::hadamard_signed(&super::elemwise::copy(act), t.block, &t.signs)
    })
}

/// The static global a format quantizes `w`'s activations under, the
/// weight's own `.input_scales` plane.
fn input_scales(r: &Recorder, w: &Weight, quant: ActQuant) -> Option<ValueId> {
    quant
        .global()
        .then(|| r.weight_plane(w, poem_ir::INPUT_SCALES))
}

/// `w` is read by `op`, which multiplies activations as they are.
fn unquantized(w: &Weight, op: &str) {
    assert!(
        w.act.is_none() && w.dtype.fp8_blocks().is_none(),
        "`{}` quantizes its activations, and {op} reads them at their own dtype; \
         declare it at its stored dtype",
        w.name,
    );
}

/// `act . w^T` landing f32: a router that scores at f32 (a release's
/// `moe_router_dtype`), its logits never rounded to the activation's dtype.
pub fn matmul_f32(act: &Value, w: &Weight) -> Value {
    unquantized(w, "an f32 projection");
    let r = act.rec();
    let y = r.fresh(tensor(act.rows(), w.dim(0), Dtype::F32));
    r.push(
        Linear::Matmul {
            act: act.id(),
            w: r.weight(w),
            y: y.id(),
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
        },
        &[act],
    );
    y
}

pub fn lm_head(act: &Value, w: &Weight) -> Value {
    unquantized(w, "a head");
    let act = &turned(act, w);
    let r = act.rec();
    let y = r.fresh(tensor(act.rows(), w.dim(0), act.dtype()));
    r.push(
        Linear::Matmul {
            act: act.id(),
            w: r.weight(w),
            y: y.id(),
            input_scales: None,
            scales: None,
            quant: None,
            logits: true,
        },
        &[act],
    );
    y
}

/// A gated linear unit, `gating(gate) · up`: over `x`'s `[gate | up]` rows
/// (`intermediate` columns of each), or `x` the gate and `up` its own plane;
/// clamped at `limit` where stated, each row times its route's weight
/// before it rounds where `weights` is given.
pub fn glu(
    x: &Value,
    gating: GluAct,
    intermediate: Option<u32>,
    up: Option<&Value>,
    weights: Option<&Value>,
    limit: Option<f32>,
) -> Value {
    use crate::ops::{elemwise, gather};
    let (gate, up_val) = match up {
        None => {
            let intermediate =
                intermediate.expect("a packed gated unit states its intermediate width");
            gather::split_rows(x, intermediate)
        }
        Some(u) => {
            let width = u32::try_from(x.width()).expect("a gate plane is narrower than 2^32");
            assert!(
                intermediate.is_none_or(|i| i == width),
                "a gate plane {width} wide is its own intermediate width"
            );
            (x.clone(), u.clone())
        }
    };
    let mut gf = elemwise::cast(&gate, Dtype::F32);
    let mut uf = elemwise::cast(&up_val, Dtype::F32);
    if let Some(lim) = limit {
        let hi = elemwise::fill(&gf, lim);
        gf = elemwise::min(&gf, &hi);
        let lo = elemwise::fill(&uf, -lim);
        let uf1 = elemwise::max(&uf, &lo);
        uf = elemwise::min(&uf1, &hi);
    }
    let gated = match gating {
        GluAct::Swiglu => elemwise::unary(&gf, poem_ir::UnaryOp::Silu),
        GluAct::GegluTanh => elemwise::unary(&gf, poem_ir::UnaryOp::Gelu { tanh: true }),
        GluAct::SwigluAlpha { alpha } => {
            let a = elemwise::fill(&gf, alpha);
            let ga = elemwise::mul(&gf, &a);
            let s = elemwise::sigmoid(&ga);
            elemwise::mul(&gf, &s)
        }
        GluAct::Situ { beta, .. } => {
            let b = elemwise::fill(&gf, beta);
            let ib = elemwise::fill(&gf, 1.0 / beta);
            let gb = elemwise::mul(&gf, &ib);
            let t = elemwise::tanh(&gb);
            let bt = elemwise::mul(&b, &t);
            let s = elemwise::sigmoid(&gf);
            elemwise::mul(&bt, &s)
        }
    };
    let up_eff = match gating {
        GluAct::SwigluAlpha { .. } => {
            let one = elemwise::fill(&uf, 1.0);
            elemwise::add(&uf, &one)
        }
        GluAct::Situ {
            up_cap: Some(cap), ..
        } => {
            let c = elemwise::fill(&uf, cap);
            let ic = elemwise::fill(&uf, 1.0 / cap);
            let uc = elemwise::mul(&uf, &ic);
            let ut = elemwise::tanh(&uc);
            elemwise::mul(&c, &ut)
        }
        _ => uf,
    };
    let mut prod = elemwise::mul(&gated, &up_eff);
    if let Some(w) = weights {
        prod = elemwise::mul(&prod, w);
    }
    elemwise::cast(&prod, x.dtype())
}

pub fn gelu_tanh(x: &Value) -> Value {
    crate::ops::elemwise::gelu(x, true)
}

pub fn relu2(x: &Value) -> Value {
    use crate::ops::elemwise;
    let xf = elemwise::cast(x, Dtype::F32);
    let zero = elemwise::fill(&xf, 0.0);
    let r = elemwise::max(&xf, &zero);
    let sq = elemwise::mul(&r, &r);
    elemwise::cast(&sq, x.dtype())
}

/// A token's `top_k` of `experts`, scored of `logits` as `routing` says:
/// `bias` added before the pick where given, `scale` the per-expert gain or
/// post-scale, `hint` an earlier pick to keep. A hashed route reads its
/// experts from `table` at the token's `ids`. Its routes and their weights,
/// `top_k` wide, or `top_k + sink` for a route with sink slots.
#[allow(clippy::too_many_arguments)]
pub fn moe_route(
    logits: &Value,
    experts: u32,
    top_k: u32,
    routing: RouteScore,
    bias: Option<&Weight>,
    scale: Option<&Weight>,
    hint: Option<&Value>,
    ids: Option<&Value>,
    table: Option<&Weight>,
) -> (Value, Value) {
    let hashed = matches!(routing, RouteScore::Hash { .. });
    assert!(
        hashed == ids.is_some() && hashed == table.is_some(),
        "a hashed route, and only it, reads a token's ids from a table"
    );
    let fan = match routing {
        RouteScore::SigmoidSink { sink, .. } => top_k + sink,
        _ => top_k,
    };
    let r = logits.rec();
    let routes = r.fresh(tensor(Dim::Tokens, fan, Dtype::I32));
    let weights = r.fresh(tensor(Dim::Tokens, fan, Dtype::F32));
    let mut ins: Vec<&Value> = ids.into_iter().collect();
    ins.push(logits);
    ins.extend(hint);
    r.push(
        Linear::MoeRoute {
            ids: ids.map(Value::id),
            table: table.map(|t| r.weight(t)),
            logits: logits.id(),
            bias: bias.map(|b| r.weight(b)),
            scale: scale.map(|s| r.weight(s)),
            hint: hint.map(Value::id),
            experts,
            top_k,
            score: routing,
            routes: routes.id(),
            weights: weights.id(),
        },
        &ins,
    );
    (routes, weights)
}

pub fn rel_bias(x: &Value, w: &Weight, heads: u32, d_rel: u32, extent: u32) -> Value {
    unquantized(w, "a relative bias");
    let r = x.rec();
    let y = r.fresh(tensor(
        x.rows(),
        u64::from(heads) * u64::from(extent),
        Dtype::F32,
    ));
    r.push(
        Linear::RelBias {
            x: x.id(),
            w: r.weight(w),
            heads,
            d_rel,
            extent,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn group_routes(x: &Value, groups: u32) -> Value {
    let r = x.rec();
    let routes = r.fresh(tensor(Dim::Tokens, groups, Dtype::I32));
    r.push(
        Linear::GroupRoutes {
            groups,
            routes: routes.id(),
        },
        &[x],
    );
    routes
}

pub fn matmul_grouped(x: &Value, w: &Weight, routes: &Value, groups: u32) -> Value {
    unquantized(w, "a grouped matmul");
    let r = x.rec();
    assert!(
        groups > 0
            && w.dim(0).is_multiple_of(u64::from(groups))
            && x.width().is_multiple_of(u64::from(groups)),
        "`{}` lands {} rows over a {}-wide row, which {groups} groups do not divide",
        w.name,
        w.dim(0),
        x.width(),
    );
    assert_eq!(
        w.dim(1),
        x.width() / u64::from(groups),
        "`{}` contracts over {} and a group's slice of the row is {}",
        w.name,
        w.dim(1),
        x.width() / u64::from(groups),
    );
    let y = r.fresh(tensor(Dim::Tokens, w.dim(0), x.dtype()));
    r.push(
        Linear::MatmulGrouped {
            x: x.id(),
            w: r.weight(w),
            routes: routes.id(),
            groups,
            y: y.id(),
        },
        &[x, routes],
    );
    y
}
/// A routed bank's select, as the bank is stored: a bf16, f16 or f32 bank's
/// plain, any other through its codes and factors; `bias` (a row per expert)
/// added to each routed row where given.
pub fn moe_matmul_select(
    x: &Value,
    bank: &Weight,
    routes: &Value,
    top_k: u32,
    bias: Option<&Weight>,
) -> Value {
    if let Some(bias) = bias {
        return select::biased(x, bank, bias, routes, top_k);
    }
    if bank.act.is_none() && matches!(bank.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
        select::plain(x, bank, routes, top_k)
    } else {
        select::quantized(x, bank, routes, top_k)
    }
}

pub fn moe_weighted_sum(routed: &Value, weights: &Value) -> Value {
    let r = routed.rec();
    let y = r.fresh(tensor(Dim::Tokens, routed.width(), routed.dtype()));
    r.push(
        Linear::MoeCombine {
            routed: routed.id(),
            weights: Some(weights.id()),
            y: y.id(),
            shared: None,
        },
        &[routed, weights],
    );
    y
}

/// Each token's weighted routed rows summed, plus its `shared` row, rounded
/// once.
pub fn moe_sum_add(routed: &Value, shared: &Value) -> Value {
    let r = routed.rec();
    let y = r.fresh(tensor(Dim::Tokens, routed.width(), routed.dtype()));
    r.push(
        Linear::MoeCombine {
            routed: routed.id(),
            shared: Some(shared.id()),
            y: y.id(),
            weights: None,
        },
        &[routed, shared],
    );
    y
}

pub fn moe_bias_sum(x: &Value, bias: &Weight, routes: &Value, weights: &Value) -> Value {
    use crate::ops::{elemwise, gather};
    let b = gather::embed_weighted(
        routes,
        weights,
        bias,
        u32::try_from(bias.dim(0)).expect("expert count fits u32"),
    );
    let xf = elemwise::cast(x, Dtype::F32);
    let bf = elemwise::cast(&b, Dtype::F32);
    let sum = elemwise::add(&xf, &bf);
    elemwise::cast(&sum, x.dtype())
}

pub fn moe_sigmoid_gate_add(routed: &Value, shared: &Value, gate: &Value) -> Value {
    use crate::ops::elemwise;
    let rf = elemwise::cast(routed, Dtype::F32);
    let sf = elemwise::cast(shared, Dtype::F32);
    let gf = elemwise::cast(gate, Dtype::F32);
    let sig = elemwise::sigmoid(&gf);
    let gs = elemwise::mul(&sig, &sf);
    let sum = elemwise::add(&rf, &gs);
    elemwise::cast(&sum, routed.dtype())
}

pub fn lora_correct(
    x: &Value,
    bank_a: &Weight,
    bank_b: &Weight,
    routes: &Value,
    y: &Value,
) -> Value {
    let r = x.rec();
    let y_out = r.fresh(y.ty().clone());
    r.push(
        Linear::LoraCorrect {
            x: x.id(),
            bank_a: r.weight(bank_a),
            bank_b: r.weight(bank_b),
            routes: routes.id(),
            y: y.id(),
            y_out: y_out.id(),
        },
        &[x, routes, y],
    );
    y_out.everywhere()
}

/// A select's two lowerings, for a pattern that names the one it matches.
pub mod select {
    use super::*;

    pub fn plain(x: &Value, bank: &Weight, routes: &Value, top_k: u32) -> Value {
        unquantized(bank, "a dense bank's select");
        let r = x.rec();
        let y = r.fresh(tensor(Dim::TokensTimes(top_k), bank.dim(1), x.dtype()));
        r.push(
            Linear::MoeSelect {
                x: x.id(),
                bank: r.weight(bank),
                routes: routes.id(),
                y: y.id(),
                bias: None,
                input_scales: None,
                quantized: false,
                quant: None,
            },
            &[x, routes],
        );
        y
    }

    /// A quantized bank's select; a bank whose precision quantizes its
    /// activations has each route's quantized first.
    pub fn quantized(x: &Value, bank: &Weight, routes: &Value, top_k: u32) -> Value {
        let r = x.rec();
        let y = r.fresh(tensor(Dim::TokensTimes(top_k), bank.dim(1), x.dtype()));
        match bank.act {
            None => r.push(
                Linear::MoeSelect {
                    x: x.id(),
                    bank: r.weight(bank),
                    routes: routes.id(),
                    y: y.id(),
                    bias: None,
                    input_scales: None,
                    quantized: true,
                    quant: None,
                },
                &[x, routes],
            ),
            Some(quant) => r.push(
                Linear::MoeSelect {
                    x: x.id(),
                    bank: r.weight(bank),
                    routes: routes.id(),
                    quant: Some(quant),
                    input_scales: input_scales(r, bank, quant),
                    y: y.id(),
                    bias: None,
                    quantized: true,
                },
                &[x, routes],
            ),
        }
        y
    }

    pub fn biased(x: &Value, bank: &Weight, bias: &Weight, routes: &Value, top_k: u32) -> Value {
        unquantized(bank, "a biased select");
        let r = x.rec();
        let y = r.fresh(tensor(Dim::TokensTimes(top_k), bank.dim(1), x.dtype()));
        r.push(
            Linear::MoeSelect {
                x: x.id(),
                bank: r.weight(bank),
                bias: Some(r.weight(bias)),
                routes: routes.id(),
                y: y.id(),
                input_scales: None,
                quantized: false,
                quant: None,
            },
            &[x, routes],
        );
        y
    }
}

/// Strict 2-form Einstein contraction (`ops.einsum(spec, a, b)`):
///
/// 1. Dense projection (`B = ∅`): `a[M, K]`, `b[N, K]`, spec `"mk,nk->mn"` ->
///    lowers strictly to [`Linear::Matmul`].
/// 2. Batched head projection (`B != ∅`): `a[M, B, K]`, `b[B, N, K]` (`"mbk,bnk->mbn"`,
///    `w_transposed = true`) or `b[B, K, N]` (`"mbk,bkn->mbn"`, `w_transposed = false`) ->
///    lowers strictly to [`Linear::BatchedMatmul`] (sharded via `Rule::Heads`).
///
/// Any other contraction pattern panics/rejects immediately at trace time.
#[must_use]
pub fn einsum(spec: &str, a: &Value, b: &Weight) -> Value {
    try_einsum(spec, a, b).unwrap_or_else(|why| panic!("`linear.einsum` rejected `{spec}`: {why}"))
}

/// Fallible core of [`einsum`] for direct trace-time rejection testing.
pub fn try_einsum(spec: &str, a: &Value, b: &Weight) -> Result<Value, String> {
    let clean: String = spec.chars().filter(|c| !c.is_whitespace()).collect();
    let Some((lhs, rhs)) = clean.split_once("->") else {
        return Err("missing `->` in einsum spec".into());
    };
    let parts: Vec<&str> = lhs.split(',').collect();
    if parts.len() != 2 {
        return Err(format!("expected exactly 2 operands, got {}", parts.len()));
    }
    let (sa, sb) = (parts[0].as_bytes(), parts[1].as_bytes());
    let sr = rhs.as_bytes();
    let check_axes = |axes: &[u8], label: &str| -> Result<(), String> {
        if axes.is_empty() {
            return Err(format!("{label} has no indices"));
        }
        for (i, &c) in axes.iter().enumerate() {
            if !c.is_ascii_lowercase() {
                return Err(format!("{label} index `{}` must be lowercase ASCII", c as char));
            }
            if axes[..i].contains(&c) {
                return Err(format!("{label} repeats index `{}` (traces/diagonals unsupported)", c as char));
            }
        }
        Ok(())
    };
    check_axes(sa, "lhs operand 0")?;
    check_axes(sb, "lhs operand 1")?;
    check_axes(sr, "rhs output")?;

    let a_static = a.static_dims();
    if sa.len() != 1 + a_static.len() {
        return Err(format!(
            "operand 0 rank {} (`{}`) does not match value shape {:?}",
            sa.len(),
            parts[0],
            a.shape()
        ));
    }
    if sb.len() != b.shape.len() {
        return Err(format!(
            "operand 1 rank {} (`{}`) does not match weight `{}` shape {:?}",
            sb.len(),
            parts[1],
            b.name,
            b.shape
        ));
    }

    // Leading axis of `a` is the symbolic row axis `M`: must appear first in `sr` and not in `sb`.
    let m_ax = sa[0];
    if sb.contains(&m_ax) || sr[0] != m_ax {
        return Err(format!(
            "row axis `{}` must lead operand 0 and output, and must not appear in weight operand 1",
            m_ax as char
        ));
    }

    // Form 1: Dense Matmul (`B = ∅`): `"mk,nk->mn"` (`a: [M, K]`, `b: [N, K]`).
    if sa.len() == 2 && sb.len() == 2 && sr.len() == 2 {
        let k_ax = sa[1];
        let n_ax = sr[1];
        if sb == [n_ax, k_ax] && k_ax != n_ax {
            if a_static[0] != b.shape[1] {
                return Err(format!(
                    "contraction axis `{}` mismatch: operand 0 has {}, weight has {}",
                    k_ax as char, a_static[0], b.shape[1]
                ));
            }
            return Ok(matmul(a, b));
        }
        return Err(format!(
            "rank-2 contraction `{spec}` must match canonical weight-transposed form `mk,nk->mn`"
        ));
    }

    // Form 2: Batched Matmul (`B != ∅`): `"mbk,bnk->mbn"` or `"mbk,bkn->mbn"`.
    if sa.len() == 3 && sb.len() == 3 && sr.len() == 3 {
        let b_ax = sa[1];
        let k_ax = sa[2];
        let n_ax = sr[2];
        if sr[1] != b_ax || sb[0] != b_ax || k_ax == n_ax || b_ax == k_ax || b_ax == n_ax {
            return Err(format!(
                "rank-3 contraction `{spec}` must match `mbk,bnk->mbn` or `mbk,bkn->mbn`"
            ));
        }
        let w_transposed = if sb == [b_ax, n_ax, k_ax] {
            true
        } else if sb == [b_ax, k_ax, n_ax] {
            false
        } else {
            return Err(format!(
                "rank-3 weight axes `{}` must be `{}{}{}` or `{}{}{}`",
                parts[1], b_ax as char, n_ax as char, k_ax as char, b_ax as char, k_ax as char, n_ax as char
            ));
        };
        let heads = a_static[0];
        let k = a_static[1];
        let (b_heads, b_k, b_n) = if w_transposed {
            (b.shape[0], b.shape[2], b.shape[1])
        } else {
            (b.shape[0], b.shape[1], b.shape[2])
        };
        if heads != b_heads {
            return Err(format!(
                "batch axis `{}` mismatch: operand 0 has {heads}, weight has {b_heads}",
                b_ax as char
            ));
        }
        if k != b_k {
            return Err(format!(
                "contraction axis `{}` mismatch: operand 0 has {k}, weight has {b_k}",
                k_ax as char
            ));
        }
        unquantized(b, "a batched matmul");
        let heads_u32 = u32::try_from(heads).map_err(|_| "heads overflow u32".to_string())?;
        let k_u32 = u32::try_from(k).map_err(|_| "k overflows u32".to_string())?;
        let n_u32 = u32::try_from(b_n).map_err(|_| "n overflows u32".to_string())?;
        let r = a.rec();
        let y = r.fresh(poem_ir::Ty::Tensor {
            shape: vec![a.rows(), Dim::Const(heads), Dim::Const(b_n)],
            dtype: a.dtype(),
        });
        r.push(
            Linear::BatchedMatmul {
                act: a.id(),
                w: r.weight(b),
                heads: heads_u32,
                k: k_u32,
                n: n_u32,
                w_transposed,
                y: y.id(),
            },
            &[a],
        );
        return Ok(y);
    }

    Err(format!(
        "unsupported contraction pattern `{spec}`: only 2-form dense (`mk,nk->mn`) or batched (`mbk,bnk->mbn` / `mbk,bkn->mbn`) are accepted"
    ))
}
