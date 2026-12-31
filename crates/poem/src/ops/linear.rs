#[cfg(any(test, feature = "test-support"))]
pub use super::compat::linear::glu;
use super::*;
use poem_ir::{RouteGroups, RouteScore};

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
    r.computes_in(w, act.dtype());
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

/// `act` as `w` reads it: turned by `w`'s `H·S` (or `S·H`) into a value every
/// product stored against the same turn shares, `act` itself kept for its
/// others (the turn reads it and lands apart).
fn turned(act: &Value, w: &Weight) -> Value {
    let Some(t) = &w.turn else {
        return act.clone();
    };
    let key = format!(
        "turn {:?} {:?} {} {} {}",
        act.id(),
        act.cond(),
        t.signs.name,
        t.block,
        if t.after { "after" } else { "before" },
    );
    act.rec().shared(key, || {
        if t.after {
            super::elemwise::hadamard_signed_after(act, t.block, &t.signs)
        } else {
            super::elemwise::hadamard_signed(act, t.block, &t.signs)
        }
    })
}

/// The static global a format quantizes `w`'s activations under, the
/// weight's own `.input_scales` plane.
fn input_scales(r: &Recorder, w: &Weight, quant: ActQuant) -> Option<ValueId> {
    quant
        .global()
        .then(|| r.weight_plane(w, poem_ir::INPUT_SCALES))
}

/// `w` is read by `op`, which multiplies activations as they are: it
/// computes in a float.
fn unquantized(w: &Weight, op: &str) {
    assert!(
        w.act.is_none() && w.dtype.fp8_blocks().is_none(),
        "`{}` quantizes its activations, and {op} reads them at their own dtype; \
         state no such `dtype` there",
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
    r.computes_in(w, act.dtype());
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

/// The rows a route is of: a text's, read out or not, are its tokens; a
/// tower's or a clip's, its own.
fn routed(rows: Dim) -> Dim {
    match rows {
        Dim::Patches | Dim::Voxels | Dim::VoxelsScaled(..) => rows,
        _ => Dim::Tokens,
    }
}

/// The rows of `top_k` picks of each of `rows`: a token's lie together; a row
/// of a tower's or a clip's takes its picks one at a time.
fn picked(rows: Dim, top_k: u32) -> Dim {
    match routed(rows) {
        Dim::Tokens => Dim::TokensTimes(top_k),
        rows => {
            assert!(
                top_k == 1,
                "{rows:?} rows select one expert a row, not {top_k}: select each pick by itself"
            );
            rows
        }
    }
}

/// A token's `top_k` of `experts`, scored of `logits` as `routing` says:
/// `bias` added before the pick where given, `scale` the per-expert gain or
/// post-scale, `groups` the pick drawn from
/// the best `kept` of `count` groups of experts. A hashed route reads its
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
    ids: Option<&Value>,
    table: Option<&Weight>,
    groups: Option<(u32, u32)>,
) -> (Value, Value) {
    let groups = groups.map(|(count, kept)| RouteGroups { count, kept });
    let hashed = matches!(routing, RouteScore::Hash { .. });
    if let Some(g) = groups {
        assert!(
            g.count > 0 && experts.is_multiple_of(g.count) && experts / g.count >= 2,
            "{experts} experts split in {} groups of at least two",
            g.count
        );
        assert!(
            (1..=g.count).contains(&g.kept) && g.kept * (experts / g.count) >= top_k,
            "the {} groups kept of {} hold the top {top_k}",
            g.kept,
            g.count
        );
        assert!(
            matches!(
                routing,
                RouteScore::Sigmoid { .. } | RouteScore::SqrtSoftplus { .. }
            ),
            "only a sigmoid or sqrt-softplus pick is limited to groups"
        );
    }
    assert!(
        hashed == ids.is_some() && hashed == table.is_some(),
        "a hashed route, and only it, reads a token's ids from a table"
    );
    let fan = match routing {
        RouteScore::SigmoidSink { sink, .. } => top_k + sink,
        _ => top_k,
    };
    let r = logits.rec();
    let rows = routed(logits.rows());
    let routes = r.fresh(tensor(rows, fan, Dtype::I32));
    let weights = r.fresh(tensor(rows, fan, Dtype::F32));
    let mut ins: Vec<&Value> = ids.into_iter().collect();
    ins.push(logits);
    r.push(
        Linear::MoeRoute {
            ids: ids.map(Value::id),
            table: table.map(|t| r.weight(t)),
            logits: logits.id(),
            bias: bias.map(|b| r.weight(b)),
            scale: scale.map(|s| r.weight(s)),
            experts,
            top_k,
            score: routing,
            groups,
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
    let routes = r.fresh(tensor(x.rows(), groups, Dtype::I32));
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
    let y = r.fresh(tensor(x.rows(), w.dim(0), x.dtype()));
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
pub fn indexed_matmul(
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

pub fn weighted_sum(routed: &Value, weights: &Value) -> Value {
    let r = routed.rec();
    let y = r.fresh(tensor(Dim::Tokens, routed.width(), routed.dtype()));
    r.push(
        Linear::WeightedSum {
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
pub fn sum_add(routed: &Value, shared: &Value) -> Value {
    let r = routed.rec();
    let y = r.fresh(tensor(Dim::Tokens, routed.width(), routed.dtype()));
    r.push(
        Linear::WeightedSum {
            routed: routed.id(),
            shared: Some(shared.id()),
            y: y.id(),
            weights: None,
        },
        &[routed, shared],
    );
    y
}

/// `act . bank^T` over a per-request adapter weight bank (`Def::Bank`),
/// indexed by the trace's implicit `RuntimeInput::AdapterRoutes` refined to
/// `act`'s guard.
pub fn adapter_matmul(act: &Value, bank: &AdapterWeight) -> Value {
    if bank.shape.len() == 3 {
        let (pages, top_k) = pages_of(bank);
        return adapter_select(act, bank, &pages, top_k);
    }
    assert_eq!(
        bank.shape.len(),
        2,
        "`{}` is {:?}; `ops.linear.matmul` reads a 2D `[out_dim, in_dim]` adapter bank",
        bank.name,
        bank.shape,
    );
    assert_eq!(
        bank.shape[1],
        act.width(),
        "`{}` contracts over {} and the input is {}-wide",
        bank.name,
        bank.shape[1],
        act.width(),
    );
    let r = act.rec();
    let routes = r.adapter_routes_for(act);
    let y = r.fresh(tensor(act.rows(), bank.shape[0], act.dtype()));
    r.push(
        Linear::IndexedMatmul {
            x: act.id(),
            bank: r.adapter_bank(bank),
            routes: routes.id(),
            y: y.id(),
            bias: None,
            input_scales: None,
            quantized: false,
            quant: None,
        },
        &[act, &routes],
    );
    y
}

thread_local! {
    /// While a routed bank's rows are corrected: each row's page of its
    /// adapter's banks, one an expert, and a token's picks.
    static PAGES: std::cell::RefCell<Option<(Value, u32)>> =
        const { std::cell::RefCell::new(None) };
}

/// `correct` over adapters' banks of a page an expert, each routed row
/// reading the page of the expert `routes` picks it for.
pub fn by_expert<R>(routes: &Value, experts: u64, top_k: u32, correct: impl FnOnce() -> R) -> R {
    use super::elemwise::{add, cast, mul_scalar};
    let routes = routes.on(crate::fact::has(crate::fact::Adapter));
    // An adapter's experts lie one after another, so a row's page is its
    // adapter's first and its expert past it: whole numbers f32 holds exactly.
    let first = mul_scalar(
        experts as f32,
        &cast(&routes.rec().adapter_routes_for(&routes), Dtype::F32),
    );
    let pages = cast(&add(&cast(&routes, Dtype::F32), &first), Dtype::I32);
    let was = PAGES.with(|p| p.replace(Some((pages, top_k))));
    let corrected = correct();
    PAGES.with(|p| p.replace(was));
    corrected
}

/// The page each routed row reads of an adapter's banks, and a token's picks.
pub(super) fn pages_of(bank: &AdapterWeight) -> (Value, u32) {
    let pages = PAGES.with(|p| p.borrow().clone());
    pages.unwrap_or_else(|| panic!("`{}` is a page an expert, read of no routed row", bank.name))
}

/// The rows a routed bank makes of `rows`, `top_k` picks a token.
pub(super) fn routed_rows(rows: Dim, top_k: u32) -> Dim {
    picked(rows, top_k)
}

/// Each routed row of `x` times its page of the adapters' `bank`,
/// `[pages of one adapter, out, in]`.
fn adapter_select(x: &Value, bank: &AdapterWeight, pages: &Value, top_k: u32) -> Value {
    assert_eq!(
        bank.shape[2],
        x.width(),
        "`{}` contracts over {} and the input is {}-wide",
        bank.name,
        bank.shape[2],
        x.width(),
    );
    let r = x.rec();
    let y = r.fresh(tensor(picked(x.rows(), top_k), bank.shape[1], x.dtype()));
    r.push(
        Linear::IndexedMatmul {
            x: x.id(),
            bank: r.adapter_bank(bank),
            routes: pages.id(),
            y: y.id(),
            bias: None,
            input_scales: None,
            quantized: false,
            quant: None,
        },
        &[x, pages],
    );
    y
}

/// A select's two lowerings, for a pattern that names the one it matches.
pub mod select {
    use super::*;

    pub fn plain(x: &Value, bank: &Weight, routes: &Value, top_k: u32) -> Value {
        unquantized(bank, "a dense bank's select");
        let r = x.rec();
        let y = r.fresh(tensor(picked(x.rows(), top_k), bank.dim(1), x.dtype()));
        r.push(
            Linear::IndexedMatmul {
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
        let y = r.fresh(tensor(picked(x.rows(), top_k), bank.dim(1), x.dtype()));
        match bank.act {
            None => r.push(
                Linear::IndexedMatmul {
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
                Linear::IndexedMatmul {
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
        let y = r.fresh(tensor(picked(x.rows(), top_k), bank.dim(1), x.dtype()));
        r.push(
            Linear::IndexedMatmul {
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

/// Strict 3-form Einstein contraction (`ops.einsum(spec, a, b)`):
///
/// 1. Dense projection (`B = ∅`): `a[M, K]`, `b[N, K]`, spec `"mk,nk->mn"` ->
///    lowers strictly to [`Linear::Matmul`].
/// 2. Batched head projection (`B != ∅`): `a[M, B, K]`, `b[B, N, K]` (`"mbk,bnk->mbn"`,
///    `w_transposed = true`) or `b[B, K, N]` (`"mbk,bkn->mbn"`, `w_transposed = false`) ->
///    lowers strictly to [`Linear::BatchedMatmul`] (sharded via `Rule::Heads`).
/// 3. Head mix (`H` contracted, `D` kept): `a[M, H, D]`, `b[N, H]` (`"mhd,nh->mnd"`)
///    or `b[H, N]` (`"mhd,hn->mnd"`) -> lowers strictly to [`Linear::MixHeads`],
///    accumulated in f32, held whole by every rank.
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
                return Err(format!(
                    "{label} index `{}` must be lowercase ASCII",
                    c as char
                ));
            }
            if axes[..i].contains(&c) {
                return Err(format!(
                    "{label} repeats index `{}` (traces/diagonals unsupported)",
                    c as char
                ));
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
                parts[1],
                b_ax as char,
                n_ax as char,
                k_ax as char,
                b_ax as char,
                k_ax as char,
                n_ax as char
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

    // Form 3: Head mix: `"mhd,nh->mnd"` or `"mhd,hn->mnd"` (`a: [M, H, D]`).
    if sa.len() == 3 && sb.len() == 2 && sr.len() == 3 {
        let (h_ax, d_ax) = (sa[1], sa[2]);
        let n_ax = sr[1];
        let w_transposed = if sb == [n_ax, h_ax] {
            true
        } else if sb == [h_ax, n_ax] {
            false
        } else {
            return Err(format!(
                "head mix `{spec}` must match `mhd,nh->mnd` or `mhd,hn->mnd`"
            ));
        };
        if sr[2] != d_ax || n_ax == h_ax || n_ax == d_ax || h_ax == d_ax {
            return Err(format!(
                "head mix `{spec}` must match `mhd,nh->mnd` or `mhd,hn->mnd`"
            ));
        }
        let (heads, d) = (a_static[0], a_static[1]);
        let (b_n, b_heads) = if w_transposed {
            (b.shape[0], b.shape[1])
        } else {
            (b.shape[1], b.shape[0])
        };
        if heads != b_heads {
            return Err(format!(
                "head axis `{}` mismatch: operand 0 has {heads}, weight has {b_heads}",
                h_ax as char
            ));
        }
        unquantized(b, "a head mix");
        let heads_u32 = u32::try_from(heads).map_err(|_| "heads overflow u32".to_string())?;
        let n_u32 = u32::try_from(b_n).map_err(|_| "n overflows u32".to_string())?;
        let d_u32 = u32::try_from(d).map_err(|_| "d overflows u32".to_string())?;
        let r = a.rec();
        let y = r.fresh(poem_ir::Ty::Tensor {
            shape: vec![a.rows(), Dim::Const(b_n), Dim::Const(d)],
            dtype: a.dtype(),
        });
        r.push(
            Linear::MixHeads {
                act: a.id(),
                w: r.weight(b),
                heads: heads_u32,
                n: n_u32,
                d: d_u32,
                w_transposed,
                y: y.id(),
            },
            &[a],
        );
        return Ok(y);
    }

    Err(format!(
        "unsupported contraction pattern `{spec}`: only dense (`mk,nk->mn`), batched (`mbk,bnk->mbn` / `mbk,bkn->mbn`) or head-mix (`mhd,nh->mnd` / `mhd,hn->mnd`) forms are accepted"
    ))
}
