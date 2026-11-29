use super::*;
use poem_ir::{NormAxis, Turn};

pub use poem_ir::ops::elemwise::Yarn;

pub use crate::rope::RopeScaling;

use crate::Recorder;

fn rmsnorm_inner(
    x: &Value,
    weight: Option<(&Weight, bool)>,
    axis: NormAxis,
    eps: f32,
) -> Value {
    let xf = cast(x, Dtype::F32);
    let sq = mul(&xf, &xf);
    let (reduce_axis, denom) = match axis {
        NormAxis::Row => (poem_ir::ReduceAxis::Row, x.width() as f32),
        NormAxis::Head(d) | NormAxis::Group(d) => (poem_ir::ReduceAxis::Head(d), d as f32),
    };
    let ss = reduce(&sq, poem_ir::ReduceOp::Sum, reduce_axis);
    let inv_w = fill(
        &ss,
        if x.rec().is_pattern() {
            f32::from_bits(crate::pattern::Attr::ANY_F32)
        } else {
            1.0 / denom
        },
    );
    let ms = mul(&ss, &inv_w);
    let eps_v = fill(&ms, eps);
    let r = rsqrt(&add(&ms, &eps_v));
    let mut out = mul(&xf, &r);
    if let Some((w, plus_one)) = weight {
        let wv = weight_val(x, w);
        let scaled = mul(&out, &wv);
        out = if plus_one {
            add(&out, &scaled)
        } else {
            scaled
        };
    }
    cast(&out, x.dtype())
}

pub fn rmsnorm(x: &Value, weight: &Weight, eps: f32) -> Value {
    rmsnorm_inner(x, Some((weight, false)), NormAxis::Row, eps)
}

pub fn rmsnorm_per_head(x: &Value, weight: &Weight, head_dim: u32, eps: f32) -> Value {
    rmsnorm_inner(x, Some((weight, false)), NormAxis::Head(head_dim), eps)
}

pub fn rmsnorm_plus_one(x: &Value, weight: &Weight, eps: f32) -> Value {
    rmsnorm_inner(x, Some((weight, true)), NormAxis::Row, eps)
}

pub fn rmsnorm_per_head_plus_one(x: &Value, weight: &Weight, head_dim: u32, eps: f32) -> Value {
    rmsnorm_inner(x, Some((weight, true)), NormAxis::Head(head_dim), eps)
}

pub fn rmsnorm_no_scale(x: &Value, head_dim: u32, eps: f32) -> Value {
    rmsnorm_inner(x, None, NormAxis::Head(head_dim), eps)
}

fn layernorm_inner(
    x: &Value,
    weight: Option<&Weight>,
    bias: Option<&Weight>,
    eps: f32,
) -> Value {
    let xf = cast(x, Dtype::F32);
    let inv_w = fill(
        &xf,
        if x.rec().is_pattern() {
            f32::from_bits(crate::pattern::Attr::ANY_F32)
        } else {
            1.0 / (x.width() as f32)
        },
    );
    let sum = reduce(&xf, poem_ir::ReduceOp::Sum, poem_ir::ReduceAxis::Row);
    let mean = mul(&sum, &inv_w);
    let d = sub(&xf, &mean);
    let sq = mul(&d, &d);
    let var_sum = reduce(&sq, poem_ir::ReduceOp::Sum, poem_ir::ReduceAxis::Row);
    let var = mul(&var_sum, &inv_w);
    let eps_v = fill(&var, eps);
    let r = rsqrt(&add(&var, &eps_v));
    let mut out = mul(&d, &r);
    if let Some(weight) = weight {
        let wf = cast(&weight_val(x, weight), Dtype::F32);
        out = mul(&out, &wf);
    }
    if let Some(bias) = bias {
        let bf = cast(&weight_val(x, bias), Dtype::F32);
        out = add(&out, &bf);
    }
    cast(&out, x.dtype())
}

pub fn layernorm_no_scale(x: &Value, eps: f32) -> Value {
    layernorm_inner(x, None, None, eps)
}

pub fn layernorm(x: &Value, weight: &Weight, bias: &Weight, eps: f32) -> Value {
    layernorm_inner(x, Some(weight), Some(bias), eps)
}

pub fn clamp_learned(x: &Value, lo: &Weight, hi: &Weight) -> Value {
    let xf = cast(x, Dtype::F32);
    let lo_v = weight_val(x, lo);
    let hi_v = weight_val(x, hi);
    cast(&min(&max(&xf, &lo_v), &hi_v), x.dtype())
}

pub fn clamp(x: &Value, lo: f32, hi: f32) -> Value {
    let xf = cast(x, Dtype::F32);
    let lo_v = fill(x, lo);
    let hi_v = fill(x, hi);
    cast(&min(&max(&xf, &lo_v), &hi_v), x.dtype())
}

pub fn rmsnorm_gated(
    x: &Value,
    gate: &Value,
    weight: Option<&Weight>,
    head_dim: u32,
    eps: f32,
    act: GateActivation,
) -> Value {
    let d = if head_dim == 0 {
        x.width() as u32
    } else {
        head_dim
    };
    let xf = cast(x, Dtype::F32);
    let sq = mul(&xf, &xf);
    let ss = reduce(&sq, poem_ir::ReduceOp::Sum, poem_ir::ReduceAxis::Head(d));
    let inv_d = fill(
        &ss,
        if x.rec().is_pattern() {
            f32::from_bits(crate::pattern::Attr::ANY_F32)
        } else {
            1.0 / (d as f32)
        },
    );
    let ms = mul(&ss, &inv_d);
    let eps_v = fill(&ms, eps);
    let r = rsqrt(&add(&ms, &eps_v));
    let mut n = mul(&xf, &r);
    if let Some(w) = weight {
        let wv = weight_val(x, w);
        let wf = if wv.dtype() == Dtype::F32 {
            wv
        } else {
            cast(&wv, Dtype::F32)
        };
        n = mul(&n, &wf);
    }
    let gf = cast(gate, Dtype::F32);
    let g = match act {
        GateActivation::Silu => unary(&gf, poem_ir::UnaryOp::Silu),
        GateActivation::Sigmoid => sigmoid(&gf),
    };
    cast(&mul(&n, &g), gate.dtype())
}

pub fn rmsnorm_gated_by(x: &Value, gate: &Value, weight: &Weight, heads: u32, eps: f32) -> Value {
    let head_dim = (x.width() as u32) / heads;
    rmsnorm_gated(x, gate, Some(weight), head_dim, eps, GateActivation::Sigmoid)
}

pub fn rmsnorm_grouped_plus_one(x: &Value, weight: &Weight, group: u32, eps: f32) -> Value {
    rmsnorm_inner(x, Some((weight, true)), NormAxis::Group(group), eps)
}

pub fn residual_add(x: &Value, y: &Value) -> Value {
    let xf = cast(x, Dtype::F32);
    let yf = cast(y, Dtype::F32);
    let sum = add(&yf, &xf);
    cast(&sum, y.dtype())
}

pub fn copy(x: &Value) -> Value {
    cast(x, x.dtype())
}

pub fn add_bias(bias: &Weight, out: &Value) -> Value {
    let xf = cast(out, Dtype::F32);
    let b = weight_val(&xf, bias);
    let sum = add(&xf, &b);
    cast(&sum, out.dtype())
}

pub fn snake(x: &Value, alpha: &Weight, beta: &Weight) -> Value {
    let xf = cast(x, Dtype::F32);
    let zero_a = fill(x, 0.0);
    let a = exp(&add(&zero_a, &weight_val(x, alpha)));
    let zero_b = fill(x, 0.0);
    let b = exp(&add(&zero_b, &weight_val(x, beta)));
    let eps = fill(x, 1e-9);
    let s = sin(&mul(&xf, &a));
    let s2 = mul(&s, &s);
    let denom = add(&b, &eps);
    cast(&add(&xf, &div(&s2, &denom)), x.dtype())
}

pub fn standardize(x: &Value, bias: &Weight, scale: &Weight) -> Value {
    let xf = cast(x, Dtype::F32);
    let bv = weight_val(x, bias);
    let sv = weight_val(x, scale);
    cast(&mul(&sub(&xf, &bv), &sv), x.dtype())
}

pub fn mul_scalar(s: f32, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            scale: Some(s),
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            act: poem_ir::ActFn::Identity,
        },
        &[x],
    );
    x_out
}

pub fn silu_scaled(s: f32, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            scale: Some(s),
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            act: poem_ir::ActFn::Silu,
        },
        &[x],
    );
    x_out
}

pub fn scale(s: &Weight, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            s: Some(r.weight(s)),
            x: x.id(),
            x_out: x_out.id(),
            scale: None,
            act: poem_ir::ActFn::Identity,
        },
        &[x],
    );
    x_out
}

pub fn res_blend(
    prefix: &Value,
    blocks: &[Value],
    norm: &Weight,
    eps: f32,
    proj: &Weight,
) -> Value {
    let wf = cast(&weight_val(prefix, norm), Dtype::F32);
    let pf = cast(&weight_val(prefix, proj), Dtype::F32);
    let width = prefix.width() as f32;
    let mut candidates: Vec<Value> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks {
        candidates.push(cast(b, Dtype::F32));
    }
    candidates.push(cast(prefix, Dtype::F32));
    let inv_w = fill(&candidates[0], 1.0 / width);
    let eps_v = fill(&candidates[0], eps);
    let mut logits: Vec<Value> = Vec::with_capacity(candidates.len());
    for xf in &candidates {
        let sq = mul(xf, xf);
        let ss = reduce(&sq, poem_ir::ReduceOp::Sum, poem_ir::ReduceAxis::Row);
        let ms = mul(&ss, &inv_w);
        let r = rsqrt(&add(&ms, &eps_v));
        let dot = reduce(
            &mul(&mul(xf, &wf), &pf),
            poem_ir::ReduceOp::Sum,
            poem_ir::ReduceAxis::Row,
        );
        logits.push(mul(&dot, &r));
    }
    let most = logits[1..]
        .iter()
        .fold(logits[0].clone(), |m, l| max(&m, l));
    let exps: Vec<Value> = logits.iter().map(|l| exp(&sub(l, &most))).collect();
    let sum = exps[1..].iter().fold(exps[0].clone(), |a, e| add(&a, e));
    let mut blend: Option<Value> = None;
    for (xf, e) in candidates.iter().zip(&exps) {
        let share = div(e, &sum);
        let term = mul(&share, xf);
        blend = Some(match blend {
            None => term,
            Some(acc) => add(&acc, &term),
        });
    }
    cast(&blend.expect("at least prefix"), prefix.dtype())
}

/// `q`'s heads, and `k`'s where given, turned by their `positions` as
/// `turn` says. `scaling`, if any, turns each pair at its own frequency (a
/// checkpoint's `rope_scaling`), for a turn that reads `theta`'s own: a whole
/// or partial turn, or an interleaved M-RoPE's.
pub fn rope(
    q: &Value,
    positions: &Value,
    head_dim: u32,
    theta: f32,
    turn: Turn,
    k: Option<&Value>,
    scaling: Option<RopeScaling>,
) -> (Value, Option<Value>) {
    let (pairs, span) = match turn {
        Turn::Full { .. } => (head_dim / 2, head_dim / 2),
        Turn::Partial { rotary_dim, span } => (rotary_dim / 2, span),
        Turn::Mrope {
            form, rotary_dim, ..
        } => {
            assert!(
                scaling.is_none() || form == MropeForm::Interleaved,
                "a {form:?} M-RoPE turns a still's grid, which no rope scaling stretches"
            );
            (rotary_dim / 2, rotary_dim / 2)
        }
        Turn::Last { .. } | Turn::Yarn { .. } => {
            assert!(
                scaling.is_none(),
                "a {turn:?} turn states its own frequencies; no rope scaling stretches them"
            );
            (0, 0)
        }
    };
    let freqs = scaling.map(|s| {
        s.freqs(theta, pairs, span)
            .unwrap_or_else(|why| panic!("{why}"))
    });
    let r = q.rec();
    let q_out = r.fresh(q.ty().clone());
    let k_out = k.map(|k| r.fresh(k.ty().clone()));
    let mut ins = vec![q];
    ins.extend(k);
    ins.push(positions);
    r.push(
        Elemwise::Rope {
            q: q.id(),
            k: k.map(Value::id),
            positions: positions.id(),
            head_dim,
            theta,
            turn,
            freqs,
            q_out: q_out.id(),
            k_out: k_out.as_ref().map(Value::id),
        },
        &ins,
    );
    (q_out, k_out)
}

pub fn gate_sigmoid_mul(x: &Value, gate: &Value) -> Value {
    let xf = cast(x, Dtype::F32);
    let gf = cast(gate, Dtype::F32);
    let g = sigmoid(&gf);
    cast(&mul(&xf, &g), x.dtype())
}

pub fn gate_sigmoid_mul_heads(x: &Value, gate: &Value, head_dim: u32, scale: f32) -> Value {
    assert!(head_dim > 0, "a head is at least one channel wide");
    assert!(
        x.width().is_multiple_of(u64::from(head_dim)),
        "x is {} wide, not a whole number of {head_dim}-wide heads",
        x.width()
    );
    assert_eq!(
        gate.width(),
        x.width() / u64::from(head_dim),
        "one gate logit per head"
    );
    assert_eq!(gate.rows(), x.rows(), "the gate is per row");
    assert_eq!(
        gate.dtype(),
        x.dtype(),
        "the gate rides the rectangle's dtype"
    );
    let xf = cast(x, Dtype::F32);
    let gf = cast(gate, Dtype::F32);
    let s = sigmoid(&gf);
    let sc = fill(&s, scale);
    let g = mul(&s, &sc);
    cast(&mul(&xf, &g), x.dtype())
}

pub fn hc_expand(x: &Value, streams: u32) -> Value {
    let xs = vec![x; streams as usize];
    crate::ops::gather::concat_cols(&xs)
}

pub fn hc_rmsnorm_f32(streams: &Value, eps: f32) -> Value {
    let xf = cast(streams, Dtype::F32);
    let sq = mul(&xf, &xf);
    let ss = reduce_sum(&sq, poem_ir::ReduceAxis::Row);
    let inv_w = fill(
        &ss,
        if streams.rec().is_pattern() {
            f32::from_bits(crate::pattern::Attr::ANY_F32)
        } else {
            1.0 / streams.width() as f32
        },
    );
    let ms = mul(&ss, &inv_w);
    let eps_v = fill(&ss, eps);
    let shifted = add(&ms, &eps_v);
    let r = rsqrt(&shifted);
    mul(&xf, &r)
}

pub fn hc_project(normed: &Value, dynamic: &Weight, stream_count: u32) -> Value {
    let count = u64::from(stream_count);
    let mix_hc = 2 * count + count * count;
    assert!(
        dynamic.dim(0) == mix_hc || dynamic.dim(0) == 2 * count || dynamic.dim(0) == count,
        "`{}` lands {} rows; a {stream_count}-stream mix row is {mix_hc} wide ({} without \
         its combine), and a trunk collapse row is {count}",
        dynamic.name,
        dynamic.dim(0),
        2 * count,
    );
    crate::ops::linear::matmul_f32(normed, dynamic)
}

pub fn hc_gates(
    normed: &Value,
    streams: &Value,
    scale: &Weight,
    base: &Weight,
    stream_count: u32,
    gate_eps: f32,
    alpha: f32,
    sinkhorn: u32,
) -> (Value, Value, Value) {
    gates(
        normed,
        streams,
        scale,
        base,
        stream_count,
        gate_eps,
        alpha,
        sinkhorn,
        true,
    )
}

/// `hc_gates` in the independent form: the mix row is the pre and post logits
/// alone, the post gate carries `gate_eps` as the pre gate does, and the
/// combine landed is the identity, so a fold adds each stream to itself.
#[allow(clippy::too_many_arguments)]
pub fn hc_gates_independent(
    mixes: &Value,
    streams: &Value,
    scale: &Weight,
    base: &Weight,
    stream_count: u32,
    gate_eps: f32,
    alpha: f32,
) -> (Value, Value, Value) {
    gates(
        mixes,
        streams,
        scale,
        base,
        stream_count,
        gate_eps,
        alpha,
        0,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn gates(
    normed: &Value,
    streams: &Value,
    scale: &Weight,
    base: &Weight,
    stream_count: u32,
    gate_eps: f32,
    alpha: f32,
    sinkhorn: u32,
    comb: bool,
) -> (Value, Value, Value) {
    let m = stream_count;
    let h = u32::try_from(streams.width() / u64::from(m)).expect("hidden width fits u32");
    let zero_s = fill(normed, 0.0);
    let scale_row = add(&zero_s, &weight_val(normed, scale));
    let zero_b = fill(normed, 0.0);
    let base_row = add(&zero_b, &weight_val(normed, base));
    let idx0 = fill(normed, 0.0);
    let s0 = peer(&scale_row, &idx0);
    let idx1 = fill(normed, 1.0);
    let s1 = peer(&scale_row, &idx1);
    let pre_idx = iota(normed, m);
    let m_f = fill(normed, m as f32);
    let post_idx = add(&pre_idx, &m_f);
    let pre_m = peer(normed, &pre_idx);
    let pre_scaled = mul(&pre_m, &s0);
    let pre_b = peer(&base_row, &pre_idx);
    let pre_logits = add(&pre_scaled, &pre_b);
    let pre_sig = sigmoid(&pre_logits);
    let eps_v = fill(normed, gate_eps);
    let pre = add(&pre_sig, &eps_v);
    let post_m = peer(normed, &post_idx);
    let post_scaled_m = mul(&post_m, &s1);
    let post_b = peer(&base_row, &post_idx);
    let post_logits = add(&post_scaled_m, &post_b);
    let post_sig = sigmoid(&post_logits);
    let alpha_v = fill(normed, alpha);
    let post_scaled = mul(&post_sig, &alpha_v);
    let mm_idx = iota(normed, m * m);
    let col_j = mod_(&mm_idx, &m_f);
    let (post_mix, comb_mix) = if !comb {
        let post_mix = add(&post_scaled, &eps_v);
        let row_i = floor(&div(&mm_idx, &m_f));
        let comb_mix = eq(&row_i, &col_j);
        (post_mix, comb_mix)
    } else {
        let idx2 = fill(normed, 2.0);
        let s2 = peer(&scale_row, &idx2);
        let two_m = fill(normed, (2 * m) as f32);
        let comb_idx = add(&mm_idx, &two_m);
        let comb_m = peer(normed, &comb_idx);
        let comb_scaled = mul(&comb_m, &s2);
        let comb_b = peer(&base_row, &comb_idx);
        let comb_logits = add(&comb_scaled, &comb_b);
        let rmax = reduce_max_head(&comb_logits, m);
        let ce = exp(&sub(&comb_logits, &rmax));
        let rsum = reduce_sum_head(&ce, m);
        let mut c = add(&div(&ce, &rsum), &eps_v);
        let col_norm = |cur: &Value| {
            let cs = reduce_sum_stride(cur, m);
            let cs_eps = add(&cs, &eps_v);
            let cs_rep = peer(&cs_eps, &col_j);
            div(cur, &cs_rep)
        };
        let row_norm = |cur: &Value| {
            let rs = reduce_sum_head(cur, m);
            let rs_eps = add(&rs, &eps_v);
            div(cur, &rs_eps)
        };
        c = col_norm(&c);
        for _ in 1..sinkhorn.max(1) {
            c = row_norm(&c);
            c = col_norm(&c);
        }
        (post_scaled, c)
    };
    let sf = cast(streams, Dtype::F32);
    let weighted = mul(&sf, &pre);
    let summed = reduce_sum(&weighted, poem_ir::ReduceAxis::Stride(h));
    let x = cast(&summed, streams.dtype());
    (x, post_mix, comb_mix)
}

pub fn hc_collapse(
    mixes: &Value,
    streams: &Value,
    scale: &Weight,
    base: &Weight,
    stream_count: u32,
    hc_eps: f32,
) -> Value {
    let h = (streams.width() / u64::from(stream_count)) as u32;
    let s_w = weight_val(mixes, scale);
    let b_w = weight_val(mixes, base);
    let logits = add(&mul(mixes, &s_w), &b_w);
    let sig = sigmoid(&logits);
    let eps_v = fill(&logits, hc_eps);
    let g = add(&sig, &eps_v);
    let sf = cast(streams, Dtype::F32);
    let weighted = mul(&sf, &g);
    let summed = reduce_sum(&weighted, poem_ir::ReduceAxis::Stride(h));
    cast(&summed, streams.dtype())
}

pub fn hc_fold(x: &Value, streams: &Value, post_mix: &Value, comb_mix: &Value) -> Value {
    let h = u32::try_from(x.width()).expect("hidden width fits u32");
    let total = u32::try_from(streams.width()).expect("streams width fits u32");
    let m = total / h;
    let xf = cast(x, Dtype::F32);
    let sf = cast(streams, Dtype::F32);
    let cols = iota(streams, total);
    let h_v = fill(streams, h as f32);
    let j = floor(&div(&cols, &h_v));
    let k = mod_(&cols, &h_v);
    let mut acc = mul(&peer(post_mix, &j), &peer(&xf, &k));
    for i in 0..m {
        let c_off = fill(streams, (i * m) as f32);
        let c_idx = add(&c_off, &j);
        let s_off = fill(streams, (i * h) as f32);
        let s_idx = add(&s_off, &k);
        let term = mul(&peer(comb_mix, &c_idx), &peer(&sf, &s_idx));
        acc = add(&acc, &term);
    }
    cast(&acc, streams.dtype())
}

pub fn hc_mix(gates: &Value, normed: &Value, streams: u32) -> Value {
    let h = (normed.width() / u64::from(streams)) as u32;
    let gf = cast(gates, Dtype::F32);
    let g = sigmoid(&gf);
    let nf = cast(normed, Dtype::F32);
    let w = mul(&nf, &g);
    let s = reduce_sum(&w, poem_ir::ReduceAxis::Stride(h));
    let inv_m = fill(&s, 1.0 / streams as f32);
    cast(&mul(&s, &inv_m), normed.dtype())
}

pub fn hc_inject(o: &Value, gates: &Value, streams: u32, hyper: &Value) -> Value {
    let h = o.width() as u32;
    let total = h * streams;
    let cols = iota(hyper, total);
    let h_fill = fill(hyper, h as f32);
    let o_idx = mod_(&cols, &h_fill);
    let o_rep = peer(o, &o_idx);
    let inv_m = fill(gates, 1.0 / streams as f32);
    let two = fill(gates, 2.0);
    let g = mul(&sigmoid(&mul(&cast(gates, Dtype::F32), &inv_m)), &two);
    let add_term = mul(&cast(&o_rep, Dtype::F32), &g);
    cast(&add(&cast(hyper, Dtype::F32), &add_term), hyper.dtype())
}

pub fn ple_gate(key: &Value, query: &Value, value: &Value, streams: u32) -> Value {
    let h = value.width() as u32;
    let total = h * streams;
    let kf = cast(key, Dtype::F32);
    let qf = cast(query, Dtype::F32);
    let prod = mul(&kf, &qf);
    let dot = reduce_sum(&prod, poem_ir::ReduceAxis::Head(h));
    let inv_sqrt_h = fill(&dot, 1.0 / (h as f32).sqrt());
    let d = mul(&dot, &inv_sqrt_h);
    let eps = fill(&dot, 1e-6);
    let mag = unary(&max(&abs(&d), &eps), poem_ir::UnaryOp::Sqrt);
    let g = sigmoid(&mul(&sign(&d), &mag));
    let cols = iota(key, total);
    let h_fill = fill(key, h as f32);
    let v_idx = mod_(&cols, &h_fill);
    let v_rep = peer(value, &v_idx);
    cast(&mul(&cast(&v_rep, Dtype::F32), &g), value.dtype())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModulateForm {
    ScaleShift,
    Scale,
    TanhGate,
}

impl ModulateForm {
    #[must_use]
    pub fn slices(self) -> u64 {
        match self {
            ModulateForm::ScaleShift => 2,
            ModulateForm::Scale | ModulateForm::TanhGate => 1,
        }
    }
}

pub fn modulate(x: &Value, m: &Value, lane_of_row: Option<&Value>, form: ModulateForm) -> Value {
    assert_eq!(
        m.width(),
        form.slices() * x.width(),
        "a {form:?} modulation of a {}-wide row wants a {}-wide vector, not {}",
        x.width(),
        form.slices() * x.width(),
        m.width()
    );
    match lane_of_row {
        Some(lanes) => {
            assert_eq!(m.rows(), Dim::Lanes, "a lane-broadcast vector is per lane");
            assert_eq!(
                lanes.rows(),
                x.rows(),
                "the lane map is over the rows it maps"
            );
        }
        None => assert_eq!(
            m.rows(),
            x.rows(),
            "a per-row vector shares the rows it modulates"
        ),
    }
    let m_rows = match lane_of_row {
        Some(lanes) => crate::ops::gather::gather_rows(m, lanes),
        None => m.clone(),
    };
    let xf = cast(x, Dtype::F32);
    let out = match form {
        ModulateForm::ScaleShift => {
            let w = u32::try_from(x.width()).expect("modulation width fits u32");
            let (sc, sh) = crate::ops::gather::split_rows(&m_rows, w);
            let scf = cast(&sc, Dtype::F32);
            let shf = cast(&sh, Dtype::F32);
            let one = fill(&xf, 1.0);
            let grown = add(&scf, &one);
            let prod = mul(&xf, &grown);
            add(&prod, &shf)
        }
        ModulateForm::Scale => {
            let scf = cast(&m_rows, Dtype::F32);
            let one = fill(&xf, 1.0);
            let grown = add(&scf, &one);
            mul(&xf, &grown)
        }
        ModulateForm::TanhGate => {
            let mf = cast(&m_rows, Dtype::F32);
            let t = tanh(&mf);
            mul(&xf, &t)
        }
    };
    cast(&out, x.dtype())
}

pub fn gated_residual_add(
    r_in: &Value,
    g: &Value,
    y: &Value,
    lane_of_row: Option<&Value>,
) -> Value {
    assert_eq!(
        r_in.ty(),
        y.ty(),
        "the stream and what joins it share a type"
    );
    assert_eq!(g.width(), r_in.width(), "one gate per column");
    match lane_of_row {
        Some(lanes) => {
            assert_eq!(g.rows(), Dim::Lanes, "a lane-broadcast gate is per lane");
            assert_eq!(
                lanes.rows(),
                r_in.rows(),
                "the lane map is over the rows it maps"
            );
        }
        None => assert_eq!(
            g.rows(),
            r_in.rows(),
            "a per-row gate shares the rows it gates"
        ),
    }
    let g_rows = match lane_of_row {
        Some(lanes) => crate::ops::gather::gather_rows(g, lanes),
        None => g.clone(),
    };
    let rf = cast(r_in, Dtype::F32);
    let gf = cast(&g_rows, Dtype::F32);
    let yf = cast(y, Dtype::F32);
    let scaled = mul(&gf, &yf);
    let sum = add(&rf, &scaled);
    cast(&sum, r_in.dtype())
}

pub fn sinusoid(t: &Value, dim: u32, max_period: f32, flip_sin_cos: bool, scale: f32) -> Value {
    let r = t.rec();
    assert_eq!(t.width(), 1, "a timestep is one scalar per row");
    assert_eq!(t.dtype(), Dtype::F32, "timesteps are fp32");
    assert!(
        dim > 0 && dim.is_multiple_of(2),
        "a sinusoid of {dim} has no equal halves"
    );
    let y = r.fresh(tensor(t.rows(), dim, Dtype::F32));
    r.push(
        Elemwise::Sinusoid {
            t: t.id(),
            dim,
            max_period,
            flip_sin_cos,
            scale,
            y: y.id(),
        },
        &[t],
    );
    y
}

pub fn relative_bucket_bias(
    r: &Recorder,
    embedding: &Weight,
    max_len: u32,
    num_buckets: u32,
    max_distance: f32,
    bidirectional: bool,
) -> Value {
    assert!(
        embedding.shape.len() == 2 && embedding.shape[0] == u64::from(num_buckets),
        "`{}` is {:?}; a bucket embedding is `[num_buckets = {num_buckets}, heads]`",
        embedding.name,
        embedding.shape
    );
    assert!(
        matches!(embedding.dtype, Dtype::Bf16 | Dtype::F32),
        "`{}` is {:?}; the table reads a bf16 or f32 embedding",
        embedding.name,
        embedding.dtype
    );
    let directional = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    let max_exact = directional / 2;
    assert!(max_exact > 0, "{num_buckets} buckets leave no exact band");
    assert!(
        max_distance > max_exact as f32,
        "max_distance {max_distance} is at or below max_exact {max_exact}"
    );
    assert!(max_len > 0, "a table over no positions has no width");
    let heads = embedding.shape[1];
    let y = r.fresh(Ty::Tensor {
        shape: vec![Dim::Const(heads), Dim::Const(2 * u64::from(max_len) - 1)],
        dtype: Dtype::F32,
    });
    r.push(
        Elemwise::RelativeBucketBias {
            embedding: r.weight(embedding),
            max_len,
            num_buckets,
            max_distance,
            bidirectional,
            y: y.id(),
        },
        &[],
    );
    y
}

pub fn silu(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Silu,
        },
        &[x],
    );
    x_out
}

pub fn gelu(x: &Value, tanh: bool) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Gelu { tanh },
        },
        &[x],
    );
    x_out
}

pub fn tanh(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Tanh,
        },
        &[x],
    );
    x_out
}

pub fn sqrt(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Sqrt,
        },
        &[x],
    );
    x_out
}

/// A blockwise Hadamard (butterfly FWHT) over the last dim. `block` is the
/// power-of-two transform size; each contiguous `block`-vector is turned by the
/// normalized Sylvester Hadamard matrix. When `signs` is `Some`, its ±1 entries
/// multiply the activation on load, before the butterfly — the Randomized
/// Hadamard `H·S`; the sign vector repeats block-wise if it is wider than one
/// block.
pub fn hadamard(x: &Value, block: u32, signs: Option<&Value>) -> Value {
    assert!(
        block.is_power_of_two() && (64..=1024).contains(&block),
        "a Hadamard block of {block} is not a power of two in [64, 1024]"
    );
    let w = u32::try_from(x.width()).expect("row width fits u32");
    assert!(
        w.is_multiple_of(block),
        "row width {w} is not a multiple of Hadamard block {block}"
    );
    let mut cur = cast(x, Dtype::F32);
    if let Some(s) = signs {
        assert_eq!(
            s.dtype(),
            x.dtype(),
            "the sign diagonal is {:?} and the activation is {:?}",
            s.dtype(),
            x.dtype()
        );
        let sw = u32::try_from(s.width()).expect("sign width fits u32");
        assert!(
            sw.is_multiple_of(block) && w.is_multiple_of(sw),
            "sign width {sw} must be a multiple of block {block} dividing row width {w}"
        );
        cur = mul(&cur, s);
    }
    let cols = iota(x, w);
    let stages = block.trailing_zeros();
    for stage in 0..stages {
        let half = 1u32 << stage;
        let stride = half << 1;
        let half_f = fill(x, half as f32);
        let stride_f = fill(x, stride as f32);
        let in_stride = mod_(&cols, &stride_f);
        let upper = ge(&in_stride, &half_f);
        let mate = select(&upper, &sub(&cols, &half_f), &add(&cols, &half_f));
        let pv = peer(&cur, &mate);
        cur = select(&upper, &sub(&pv, &cur), &add(&cur, &pv));
    }
    let inv = fill(x, 1.0 / (block as f32).sqrt());
    cast(&mul(&cur, &inv), x.dtype())
}

/// A pure blockwise Hadamard, with no sign diagonal.
pub fn hadamard_plain(x: &Value, block: u32) -> Value {
    hadamard(x, block, None)
}

/// The Randomized Hadamard `H·(S·x)` with the ±1 sign diagonal `S` supplied as a
/// parameter bank (a registered/checkpoint [`Weight`]) rather than a live value.
pub fn hadamard_signed(x: &Value, block: u32, signs: &Weight) -> Value {
    let sv = weight_val(x, signs);
    hadamard(x, block, Some(&sv))
}

/// Muse Spark's post-norm and residual gate (`elemwise.norm_gate`):
/// `x` times `scale` (rounded), RMS-normed unscaled, and with `res` and its
/// `gate` the residual's gated sum; else the norm alone.
/// With `next` (`weight, eps, plus_one`), also the norm the next sublayer
/// reads over the output, landed in the same pass.
pub fn norm_gate(
    x: &Value,
    scale: Option<&Weight>,
    res: Option<(&Value, &Weight)>,
    eps: f32,
    temperature: f32,
    next: Option<(&Weight, f32, bool)>,
) -> (Value, Option<Value>) {
    let u = match scale {
        Some(s) => {
            let xf = cast(x, Dtype::F32);
            let sf = cast(&weight_val(x, s), Dtype::F32);
            cast(&mul(&xf, &sf), x.dtype())
        }
        None => x.clone(),
    };
    let uf = cast(&u, Dtype::F32);
    let sq = mul(&uf, &uf);
    let ss = reduce(&sq, poem_ir::ReduceOp::Sum, poem_ir::ReduceAxis::Row);
    let inv_w = fill(&ss, 1.0 / (x.width() as f32));
    let ms = mul(&ss, &inv_w);
    let eps_v = fill(&ms, eps);
    let r = rsqrt(&add(&ms, &eps_v));
    let n = cast(&mul(&uf, &r), x.dtype());
    let y = match res {
        None => n,
        Some((stream, gate)) => {
            assert_eq!(
                stream.ty(),
                x.ty(),
                "the residual and the normed row share a type"
            );
            let nf = cast(&n, Dtype::F32);
            let rf = cast(stream, Dtype::F32);
            let g = weight_val(x, gate);
            let t_v = fill(&nf, temperature);
            let w = div(&g, &t_v);
            let beta = sigmoid(&w);
            let sig_neg = sigmoid(&neg(&w));
            let one = fill(&beta, 1.0);
            let a2_raw = mul(&sig_neg, &add(&one, &beta));
            let floor = fill(&a2_raw, 1e-3);
            let a2 = max(&a2_raw, &floor);
            let alpha = mul(&a2, &rsqrt(&a2));
            cast(&add(&mul(&alpha, &rf), &mul(&beta, &nf)), x.dtype())
        }
    };
    let z = next.map(|(w, next_eps, plus_one)| {
        if plus_one {
            rmsnorm_plus_one(&y, w, next_eps)
        } else {
            rmsnorm(&y, w, next_eps)
        }
    });
    (y, z)
}

fn broadcast_ty(x: &Value, y: &Value, op: poem_ir::BinaryOp) -> Ty {
    if let Some(mut ty) = voxel_meet(x, y) {
        if op.is_cmp()
            && let Ty::Tensor { dtype, .. } = &mut ty
        {
            *dtype = Dtype::F32;
        }
        return ty;
    }
    let (
        Ty::Tensor {
            shape: sx,
            dtype: dx,
        },
        Ty::Tensor {
            shape: sy,
            dtype: dy,
        },
    ) = (x.ty(), y.ty())
    else {
        panic!("a {op:?}'s operands must be tensors");
    };
    let dtype = if op.is_cmp() || *dx == Dtype::F32 || *dy == Dtype::F32 {
        Dtype::F32
    } else {
        assert_eq!(dx, dy, "a {op:?}'s non-f32 operands share a dtype");
        *dx
    };
    let shape = match (sx.as_slice(), sy.as_slice()) {
        // Exact match
        (a, b) if a == b => a.to_vec(),
        // [rows, W] with [rows, G] (G == 1 or W % G == 0)
        ([rx, Dim::Const(wx)], [ry, Dim::Const(wy)]) if rx == ry => {
            if *wx == *wy || *wy == 1 || (*wy > 0 && wx % wy == 0) {
                vec![*rx, Dim::Const(*wx)]
            } else if *wx == 1 || (*wx > 0 && wy % wx == 0) {
                vec![*rx, Dim::Const(*wy)]
            } else {
                panic!("cannot broadcast widths {wx} and {wy} for {op:?}");
            }
        }
        // MoE routed rows `[TokensTimes(k), W]` scaled by route weights `[Tokens, k]`.
        ([Dim::TokensTimes(k), Dim::Const(wx)], [Dim::Tokens, Dim::Const(k2)])
            if *k2 == u64::from(*k) =>
        {
            vec![Dim::TokensTimes(*k), Dim::Const(*wx)]
        }
        // MTP readout-rowed / token-rowed residual add: keeps the first operand's rows (y).
        ([rx @ (Dim::Tokens | Dim::Readouts), Dim::Const(wx)], [Dim::Tokens | Dim::Readouts, Dim::Const(wy)])
            if wx == wy =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [rows] (also [Readouts, W] with [Tokens] positions)
        ([rx, Dim::Const(wx)], [ry]) | ([ry], [rx, Dim::Const(wx)])
            if rx == ry || matches!((rx, ry), (Dim::Readouts, Dim::Tokens)) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [W] or [1] weight row (also [rows, 1] with [W] -> [rows, W])
        ([rx, Dim::Const(1)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(1)]) => {
            vec![*rx, Dim::Const(*wy)]
        }
        ([rx, Dim::Const(wx)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || (*wy > 0 && wx % wy == 0) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [1, W] or [1, 1] or [G, D] (G * D == W) weight row
        ([rx, Dim::Const(wx)], [Dim::Const(1), Dim::Const(wy)])
        | ([Dim::Const(1), Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || (*wy > 0 && wx % wy == 0) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        ([rx, Dim::Const(wx)], [Dim::Const(g), Dim::Const(d)])
        | ([Dim::Const(g), Dim::Const(d)], [rx, Dim::Const(wx)])
            if g.checked_mul(*d) == Some(*wx) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows] with [1] weight scalar
        ([rx], [Dim::Const(1)]) | ([Dim::Const(1)], [rx]) => vec![*rx],
        _ => panic!(
            "cannot broadcast shapes {:?} and {:?} for {op:?}",
            x.ty(),
            y.ty()
        ),
    };
    Ty::Tensor { shape, dtype }
}

fn binary(x: &Value, y: &Value, op: poem_ir::BinaryOp) -> Value {
    let r = x.rec();
    let z = r.fresh(broadcast_ty(x, y, op));
    r.push(
        Elemwise::Binary {
            x: x.id(),
            y: y.id(),
            z: z.id(),
            op,
        },
        &[x, y],
    );
    z
}

/// Two voxel operands over one grid hold the same rows, so the tighter of
/// their two row bounds holds for both.
fn voxel_meet(x: &Value, y: &Value) -> Option<Ty> {
    let (Ty::Tensor { shape: a, dtype }, Ty::Tensor { shape: b, .. }) = (x.ty(), y.ty()) else {
        return None;
    };
    let ((an, ad), (bn, bd)) = (a.first()?.voxel_scale()?, b.first()?.voxel_scale()?);
    if a[1..] != b[1..] || x.dtype() != y.dtype() {
        return None;
    }
    let rows = if u64::from(an) * u64::from(bd) <= u64::from(bn) * u64::from(ad) {
        a[0]
    } else {
        b[0]
    };
    let mut shape = a.clone();
    shape[0] = rows;
    Some(Ty::Tensor {
        shape,
        dtype: *dtype,
    })
}

pub fn mul(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Mul)
}

pub fn add(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Add)
}

pub fn div(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Div)
}

/// `x - y·floor(x / y)`, element by element: floored, as Python's `%`.
pub fn mod_(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Mod)
}

pub fn sub(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Sub)
}

pub fn max(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Max)
}

pub fn min(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Min)
}

pub fn pow(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Pow)
}

pub fn gt(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Gt)
}

pub fn ge(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Ge)
}

pub fn eq(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Eq)
}

pub fn ne(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Ne)
}

pub fn lt(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Lt)
}

pub fn le(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Le)
}

/// Lift a declared weight into a broadcastable [`Value`] (no IR node emitted).
pub fn weight_val(like: &Value, w: &Weight) -> Value {
    like.rec().weight_value(w)
}

/// Out-of-place elementwise unary operation.
pub fn unary(x: &Value, op: poem_ir::UnaryOp) -> Value {
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Unary {
            x: x.id(),
            op,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn exp(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Exp)
}

pub fn log(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Log)
}

pub fn recip(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Recip)
}

pub fn sin(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sin)
}

pub fn cos(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Cos)
}

pub fn rsqrt(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Rsqrt)
}

pub fn erf(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Erf)
}

pub fn floor(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Floor)
}

pub fn neg(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Neg)
}

pub fn abs(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Abs)
}

pub fn sign(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sign)
}

pub fn sigmoid(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sigmoid)
}

/// `cond != 0 ? when_true : when_false`, element by element (supports broadcasting).
pub fn select(cond: &Value, when_true: &Value, when_false: &Value) -> Value {
    let r = when_true.rec();
    let ab_ty = broadcast_ty(when_true, when_false, poem_ir::BinaryOp::Add);
    let out_ty = match (&ab_ty, cond.ty()) {
        (
            Ty::Tensor {
                shape: sab,
                dtype,
            },
            Ty::Tensor { shape: sc, .. },
        ) => {
            let shape = match (sab.as_slice(), sc.as_slice()) {
                ([ra, Dim::Const(wa)], [rc, Dim::Const(wc)])
                    if ra == rc && *wa == 1 && *wc > 1 =>
                {
                    vec![*ra, Dim::Const(*wc)]
                }
                _ => sab.clone(),
            };
            Ty::Tensor {
                shape,
                dtype: *dtype,
            }
        }
        _ => ab_ty,
    };
    let y = r.fresh(out_ty);
    r.push(
        Elemwise::Select {
            cond: cond.id(),
            a: when_true.id(),
            b: when_false.id(),
            y: y.id(),
        },
        &[cond, when_true, when_false],
    );
    y
}

/// Constant scalar `value` as `[rows(like), 1]` f32 (broadcasts across any width).
pub fn fill(like: &Value, value: f32) -> Value {
    fill_width(like, 1, value)
}

/// Constant scalar `value` as `[rows(like), width]` f32.
pub fn fill_width(like: &Value, width: u32, value: f32) -> Value {
    let r = like.rec();
    let y = r.fresh(tensor(like.rows(), u64::from(width), Dtype::F32));
    r.push(
        Elemwise::Fill {
            like: like.id(),
            width,
            value,
            y: y.id(),
        },
        &[like],
    );
    y
}

/// Convert `x` to `dtype` (a real copy when `dtype == x.dtype()`).
pub fn cast(x: &Value, dtype: Dtype) -> Value {
    let r = x.rec();
    let ty = match x.ty() {
        Ty::Tensor { shape, .. } => Ty::Tensor {
            shape: shape.clone(),
            dtype,
        },
        other => panic!("cast expects a tensor, got {other:?}"),
    };
    let y = r.fresh(ty);
    r.push(
        Elemwise::Cast {
            x: x.id(),
            y: y.id(),
        },
        &[x],
    );
    y
}

/// Reduce `x` along `axis` in f32.
pub fn reduce(x: &Value, op: poem_ir::ReduceOp, axis: poem_ir::ReduceAxis) -> Value {
    let r = x.rec();
    let out_width = match axis {
        poem_ir::ReduceAxis::Row => 1,
        poem_ir::ReduceAxis::Head(d) => {
            if r.is_pattern() && !x.width().is_multiple_of(u64::from(d.max(1))) {
                1
            } else {
                assert!(
                    d > 0 && x.width().is_multiple_of(u64::from(d)),
                    "reduce Head({d}) does not divide width {}",
                    x.width()
                );
                x.width() / u64::from(d)
            }
        }
        poem_ir::ReduceAxis::Stride(s) => {
            if r.is_pattern() && !x.width().is_multiple_of(u64::from(s.max(1))) {
                1
            } else {
                assert!(
                    s > 0 && x.width().is_multiple_of(u64::from(s)),
                    "reduce Stride({s}) does not divide width {}",
                    x.width()
                );
                u64::from(s)
            }
        }
    };
    let y = r.fresh(tensor(x.rows(), out_width, Dtype::F32));
    r.push(
        Elemwise::Reduce {
            x: x.id(),
            op,
            axis,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn reduce_sum(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Sum, axis)
}

pub fn reduce_max(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Max, axis)
}

pub fn reduce_min(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Min, axis)
}

pub fn reduce_sum_row(x: &Value) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_max_row(x: &Value) -> Value {
    reduce_max(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_min_row(x: &Value) -> Value {
    reduce_min(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_sum_head(x: &Value, head_dim: u32) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Head(head_dim))
}

pub fn reduce_max_head(x: &Value, head_dim: u32) -> Value {
    reduce_max(x, poem_ir::ReduceAxis::Head(head_dim))
}

pub fn reduce_sum_stride(x: &Value, stride: u32) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Stride(stride))
}

/// Column index `0..width` as f32 (`[rows(like), width]`).
pub fn iota(like: &Value, width: u32) -> Value {
    let r = like.rec();
    let y = r.fresh(tensor(like.rows(), u64::from(width), Dtype::F32));
    r.push(
        Elemwise::Iota {
            like: like.id(),
            width,
            y: y.id(),
        },
        &[like],
    );
    y
}

/// In-row gather: `y[r, c] = x[r, u32(at[r, c])]`.
pub fn peer(x: &Value, at: &Value) -> Value {
    let r = x.rec();
    assert_eq!(x.rows(), at.rows(), "peer rows match");
    let y = r.fresh(tensor(x.rows(), at.width(), x.dtype()));
    r.push(
        Elemwise::Peer {
            x: x.id(),
            at: at.id(),
            y: y.id(),
        },
        &[x, at],
    );
    y
}

/// Floor atom: unpack `bits`-wide packed lanes (`1`, `2`, `4`, or `8`) from
/// each `U8`/`U32` word of `x` into `F32` lanes (sign-extended when `signed`).
pub fn bit_unpack(x: &Value, bits: u32, signed: bool) -> Value {
    assert!(
        matches!(bits, 1 | 2 | 4 | 8),
        "`elemwise.bit_unpack` supports 1, 2, 4, or 8 bits, got {bits}"
    );
    let word_bits: u64 = match x.dtype() {
        Dtype::U8 => 8,
        Dtype::U32 => 32,
        other => panic!("`elemwise.bit_unpack` expects U8 or U32 packed words, got {other:?}"),
    };
    let lanes = word_bits / u64::from(bits);
    let r = x.rec();
    let y = r.fresh(tensor(x.rows(), x.width() * lanes, Dtype::F32));
    r.push(
        Elemwise::BitUnpack {
            x: x.id(),
            bits: bits as u8,
            signed,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn rope_axes(
    x: &Value,
    positions: &Value,
    dims: [u32; 4],
    thetas: [f32; 4],
    form: RopeForm,
    rotary_dim: u32,
    head_dim: u32,
) -> Value {
    let r = x.rec();
    let axes = dims.iter().take_while(|d| **d > 0).count();
    assert!(axes > 0, "a rope turns at least one axis");
    assert!(
        dims[axes..].iter().all(|d| *d == 0),
        "the axes of {dims:?} are stated first, the zeros last"
    );
    assert_eq!(
        positions.width(),
        axes as u64,
        "{axes} axes of dims want {axes} position columns, not {}",
        positions.width()
    );
    assert_eq!(
        positions.rows(),
        x.rows(),
        "positions are over the rows they turn"
    );
    assert_eq!(positions.dtype(), Dtype::F32, "axis positions are fp32");
    assert!(
        rotary_dim <= head_dim
            && rotary_dim.is_multiple_of(2)
            && dims.iter().all(|d| d.is_multiple_of(2)),
        "rotary_dim {rotary_dim} within head_dim {head_dim}, every axis an even count"
    );
    assert!(
        x.width().is_multiple_of(u64::from(head_dim)),
        "x is {} wide, not a whole number of {head_dim}-wide heads",
        x.width()
    );
    if form == RopeForm::SplitLadder {
        assert_eq!(
            rotary_dim, head_dim,
            "the ladder pairs (i, i + head_dim/2), so it turns the whole head"
        );
        let span: u64 = dims.iter().map(|d| u64::from(*d)).sum();
        assert!(
            span <= x.width() && (x.width() - span).is_multiple_of(2),
            "the ladder's {span} channels leave no whole pad in a {}-wide row",
            x.width()
        );
        assert!(
            dims[..axes].iter().all(|d| *d == dims[0]),
            "one ladder hands its axes out round-robin, so {dims:?} must be flat"
        );
    } else {
        assert_eq!(
            dims.iter().sum::<u32>(),
            rotary_dim,
            "the axes of {dims:?} do not sum to rotary_dim {rotary_dim}"
        );
    }
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::RopeAxes {
            x: x.id(),
            positions: positions.id(),
            dims,
            thetas,
            form,
            rotary_dim,
            head_dim,
            x_out: x_out.id(),
        },
        &[x, positions],
    );
    x_out
}
