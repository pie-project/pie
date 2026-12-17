//! Rust-side composite op helpers retained solely for Rust unit/integration
//! tests and internal weight-turn desugaring (`ops::linear::turned`).
//!
//! These are intentionally NOT declared in `ops/{attn,elemwise,linear,ssm}.rs`
//! and are therefore NOT bound into Starlark (`ops.*`). All `.poem` models and
//! `kernels/<backend>/**/*.poem` fusion patterns express these composites purely
//! in Starlark via `load("//lib/...", ...)`.

pub(crate) mod elemwise {
    use crate::declare::Weight;
    use crate::ops::elemwise::{
        add, cast, cos, div, exp, fill, floor, ge, iota, log, mod_, mul, peer, reduce,
        reduce_max_head, reduce_sum, reduce_sum_head, reduce_sum_stride, rsqrt, select, sigmoid,
        sin, sub, tanh, weight_val,
    };
    use crate::record::Value;
    use poem_ir::{Dim, Dtype, NormAxis};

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
            out = if plus_one { add(&out, &scaled) } else { scaled };
        }
        cast(&out, x.dtype())
    }

    pub fn rmsnorm(x: &Value, weight: &Weight, eps: f32) -> Value {
        rmsnorm_inner(x, Some((weight, false)), NormAxis::Row, eps)
    }

    pub fn rmsnorm_per_head(x: &Value, weight: &Weight, head_dim: u32, eps: f32) -> Value {
        rmsnorm_inner(x, Some((weight, false)), NormAxis::Head(head_dim), eps)
    }

    pub fn rmsnorm_per_head_plus_one(x: &Value, weight: &Weight, head_dim: u32, eps: f32) -> Value {
        rmsnorm_inner(x, Some((weight, true)), NormAxis::Head(head_dim), eps)
    }

    pub fn rmsnorm_no_scale(x: &Value, head_dim: u32, eps: f32) -> Value {
        rmsnorm_inner(x, None, NormAxis::Head(head_dim), eps)
    }

    pub fn layernorm_no_scale(x: &Value, eps: f32) -> Value {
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
        cast(&mul(&d, &r), x.dtype())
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

    #[allow(clippy::too_many_arguments)]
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
        let idx2 = fill(normed, 2.0);
        let s2 = peer(&scale_row, &idx2);
        let two_m = fill(normed, (2 * m) as f32);
        let comb_idx = add(&mm_idx, &two_m);
        let comb_m = peer(normed, &comb_idx);
        let comb_scaled = mul(&comb_m, &s2);
        let comb_b = peer(&base_row, &comb_idx);
        let comb_logits = add(&comb_scaled, &comb_b);
        let rmax = reduce_max_head(&comb_logits, m);
        let ce = crate::ops::elemwise::exp(&sub(&comb_logits, &rmax));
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
        let sf = cast(streams, Dtype::F32);
        let weighted = mul(&sf, &pre);
        let summed = reduce_sum(&weighted, poem_ir::ReduceAxis::Stride(h));
        let x = cast(&summed, streams.dtype());
        (x, post_scaled, c)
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

    pub fn modulate(
        x: &Value,
        m: &Value,
        lane_of_row: Option<&Value>,
        form: ModulateForm,
    ) -> Value {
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
        // Spelled op for op as `models/lib/elemwise.poem`'s `hadamard`, the
        // trace the backends' `fused.hadamard` cover is written against: each
        // scalar a fill of its own beside the value it meets. A spelling that
        // shares them lowers to the ~13 elementwise launches a butterfly stage
        // is, every turn, instead of the one FWHT kernel.
        let cols = iota(x, w);
        let stages = block.trailing_zeros();
        for stage in 0..stages {
            let half = (1u32 << stage) as f32;
            let in_stride = mod_(&cols, &fill(&cols, 2.0 * half));
            let upper = ge(&in_stride, &fill(&in_stride, half));
            let below = sub(&cols, &fill(&cols, half));
            let above = add(&cols, &fill(&cols, half));
            let pv = peer(&cur, &select(&upper, &below, &above));
            cur = select(&upper, &sub(&pv, &cur), &add(&cur, &pv));
        }
        let inv = fill(&cur, 1.0 / (block as f32).sqrt());
        cast(&mul(&cur, &inv), x.dtype())
    }

    pub fn hadamard_plain(x: &Value, block: u32) -> Value {
        hadamard(x, block, None)
    }

    pub fn hadamard_signed(x: &Value, block: u32, signs: &Weight) -> Value {
        let sv = weight_val(x, signs);
        hadamard(x, block, Some(&sv))
    }

    /// `S·H·x`: the plain blockwise Hadamard (the one FWHT kernel every
    /// backend covers), then the sign diagonal, which is as wide as the row.
    pub fn hadamard_signed_after(x: &Value, block: u32, signs: &Weight) -> Value {
        let turned = hadamard(x, block, None);
        let sv = weight_val(&turned, signs);
        assert_eq!(
            sv.dtype(),
            turned.dtype(),
            "the sign diagonal is {:?} and the activation is {:?}",
            sv.dtype(),
            turned.dtype()
        );
        assert_eq!(
            sv.width(),
            turned.width(),
            "signs after a Hadamard multiply the whole row, one a column"
        );
        mul(&turned, &sv)
    }

    pub fn sinusoid(t: &Value, dim: u32, max_period: f32, flip_sin_cos: bool, scale: f32) -> Value {
        assert_eq!(t.width(), 1, "a timestep is one scalar per row");
        assert_eq!(t.dtype(), Dtype::F32, "timesteps are fp32");
        assert!(
            dim > 0 && dim.is_multiple_of(2),
            "a sinusoid of {dim} has no equal halves"
        );
        let half = dim / 2;
        let cols = iota(t, dim);
        let half_f1 = fill(&cols, half as f32);
        let idx = mod_(&cols, &half_f1);
        let half_f2 = fill(&cols, half as f32);
        let upper = ge(&cols, &half_f2);
        let mp = fill(t, max_period);
        let log_p = log(&mp);
        let neg_inv_half = fill(&log_p, -1.0 / (half as f32));
        let neg_log_period = mul(&log_p, &neg_inv_half);
        let exp_arg = mul(&idx, &neg_log_period);
        let freq = exp(&exp_arg);
        let prod = mul(&freq, t);
        let scale_v = fill(&prod, scale);
        let angle = mul(&prod, &scale_v);
        let s = sin(&angle);
        let c = cos(&angle);
        if flip_sin_cos {
            select(&upper, &s, &c)
        } else {
            select(&upper, &c, &s)
        }
    }
}

pub(crate) mod linear {
    use crate::record::Value;
    use poem_ir::{Dtype, GluAct};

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
}

pub(crate) mod attn {
    use crate::declare::Weight;
    use crate::fact::Predicate;
    use crate::forward::Input;
    use crate::ops::attn::{capture_scores, paged, plan};
    use crate::record::Value;
    use poem_ir::Dtype;

    pub fn sink(o: &Value, lse: &Value, sink_w: &Weight, head_dim: u32) -> Value {
        let _ = head_dim;
        let big = crate::ops::elemwise::fill(lse, 3.0e38);
        let abs_lse = crate::ops::elemwise::abs(lse);
        let finite = crate::ops::elemwise::lt(&abs_lse, &big);
        let ln2 = crate::ops::elemwise::fill(lse, std::f32::consts::LN_2);
        let lse_nat = crate::ops::elemwise::mul(lse, &ln2);
        let sw = crate::ops::elemwise::weight_val(lse, sink_w);
        let diff = crate::ops::elemwise::sub(&lse_nat, &sw);
        let sig = crate::ops::elemwise::sigmoid(&diff);
        let one = crate::ops::elemwise::fill(lse, 1.0);
        let r = crate::ops::elemwise::select(&finite, &sig, &one);
        let of = crate::ops::elemwise::cast(o, Dtype::F32);
        let scaled = crate::ops::elemwise::mul(&of, &r);
        crate::ops::elemwise::cast(&scaled, o.dtype())
    }

    pub fn merge_lse(
        o1: &Value,
        lse1: &Value,
        o2: &Value,
        lse2: &Value,
        heads: u32,
        head_dim: u32,
    ) -> (Value, Value) {
        let _ = (heads, head_dim);
        let a = crate::ops::elemwise::cast(o1, Dtype::F32);
        let b = crate::ops::elemwise::cast(o2, Dtype::F32);
        let big = crate::ops::elemwise::fill(lse1, 3.0e38);
        let f1 = crate::ops::elemwise::lt(&crate::ops::elemwise::abs(lse1), &big);
        let f2 = crate::ops::elemwise::lt(&crate::ops::elemwise::abs(lse2), &big);
        let mx = crate::ops::elemwise::max(lse1, lse2);
        let ln2 = crate::ops::elemwise::fill(lse1, std::f32::consts::LN_2);
        let w1 = crate::ops::elemwise::exp(&crate::ops::elemwise::mul(
            &crate::ops::elemwise::sub(lse1, &mx),
            &ln2,
        ));
        let w2 = crate::ops::elemwise::exp(&crate::ops::elemwise::mul(
            &crate::ops::elemwise::sub(lse2, &mx),
            &ln2,
        ));
        let total = crate::ops::elemwise::add(&w1, &w2);
        let inv = crate::ops::elemwise::recip(&total);
        let nw1 = crate::ops::elemwise::mul(&w1, &inv);
        let nw2 = crate::ops::elemwise::mul(&w2, &inv);
        let merged = crate::ops::elemwise::add(
            &crate::ops::elemwise::mul(&a, &nw1),
            &crate::ops::elemwise::mul(&b, &nw2),
        );
        let ov1 = crate::ops::elemwise::select(&f1, &merged, &b);
        let o =
            crate::ops::elemwise::cast(&crate::ops::elemwise::select(&f2, &ov1, &a), o1.dtype());
        let log2e = crate::ops::elemwise::fill(lse1, std::f32::consts::LOG2_E);
        let lm = crate::ops::elemwise::add(
            &mx,
            &crate::ops::elemwise::mul(&crate::ops::elemwise::log(&total), &log2e),
        );
        let lv1 = crate::ops::elemwise::select(&f1, &lm, lse2);
        let lse = crate::ops::elemwise::select(&f2, &lv1, lse1);
        (o, lse)
    }

    pub fn logit_softcap(x: &Value, cap: f32) -> Value {
        let scaled = crate::ops::elemwise::mul_scalar(1.0 / cap, x);
        let t = crate::ops::elemwise::tanh(&scaled);
        crate::ops::elemwise::mul_scalar(cap, &t)
    }

    fn possible(x: &Value, rows: poem_ir::Guard) -> bool {
        use poem_ir::Guard;
        !Guard::and(x.cond(), rows).implies(&!Guard::Always)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        q: &Value,
        inputs: &Input,
        kv: &str,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        sm_scale: f32,
        window: Option<u32>,
        sinks: Option<&Weight>,
        causal: Option<&Predicate>,
        mask: bool,
        selection: Option<&Value>,
        ratio: Option<u32>,
        per_head: bool,
        scores: bool,
    ) -> Value {
        let selected = selection.map(|selection| {
            assert!(
                sinks.is_none(),
                "`attn.attend` attends a selection without sinks; no kernel folds both"
            );
            let ratio = ratio.expect("`attn.attend` with a `selection` names its `ratio`");
            (selection, ratio)
        });
        use crate::fact;
        use crate::record::{FirstMatch, Refine};

        let wide = causal.map(|causal| !causal.clone());
        let pages = inputs.kv(kv);
        let rec = inputs.recorder();
        let plan_for = |lanes: &Input| plan(lanes, q_heads, kv_heads, head_dim, window);
        let lanes = |kind: Option<fact::Predicate>| {
            let mut first = FirstMatch::default();
            let mut picked = None;
            if let Some(case) = &wide {
                let rows = first.case(rec.guard_of(case));
                if kind.as_ref() == Some(case) {
                    picked = Some(rows);
                }
            }
            inputs.refined(picked.unwrap_or_else(|| first.rest()))
        };
        let sunk = |(o, lse): (Value, Value)| match sinks {
            Some(sinks) => sink(&o, &lse, sinks, head_dim),
            None => o,
        };

        let domain = q.cond();
        let rows_of = |rows: poem_ir::Guard| {
            let rows = poem_ir::Guard::and(domain.clone(), rows);
            possible(q, rows.clone()).then(|| q.refined(rows))
        };
        let picks = |rows: &poem_ir::Guard| {
            selected.map(|(selection, ratio)| {
                let over = poem_ir::Guard::and(selection.cond(), rows.clone());
                (selection.refined(over), ratio)
            })
        };
        let mut first = FirstMatch::default();
        let mut arms = Vec::new();
        if let Some(wide) = &wide
            && let Some(q) = rows_of(first.case(rec.guard_of(wide)))
        {
            let p = plan_for(&lanes(Some(wide.clone())));
            let (o, lse) = paged(
                &q,
                &p,
                pages,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                sinks.is_some(),
                None,
                false,
                None,
                None,
                None,
                false,
                None,
                None,
                None,
            );
            arms.push(match lse {
                Some(lse) => sunk((o, lse)),
                None => o,
            });
        }
        let masks = mask.then(|| inputs.whole_mask());
        let rest = first.rest();
        if let Some(q) = rows_of(rest.clone()) {
            let p = plan_for(&lanes(None));
            let picked = picks(&rest);
            let (sel, ratio) = picked.map_or((None, None), |(sel, ratio)| (Some(sel), Some(ratio)));
            let lse = sinks.is_some() && sel.is_none();
            let (o, lse) = paged(
                &q,
                &p,
                pages,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                lse,
                masks.as_ref(),
                true,
                None,
                sel.as_ref(),
                ratio,
                per_head && sel.is_some(),
                None,
                None,
                None,
            );
            arms.push(match lse {
                Some(lse) => sunk((o, lse)),
                None => o,
            });
        }
        let o = if arms.len() == 1 {
            arms.remove(0)
        } else {
            Value::merge(arms)
        };
        if scores {
            capture_scores(q, inputs, kv, q_heads, kv_heads, head_dim, sm_scale, 32);
        }
        o
    }
}

pub(crate) mod ssm {
    use crate::declare::Weight;
    use crate::record::Value;
    use poem_ir::Dtype;

    pub fn gdn_gates(ba: &Value, dt_bias: &Weight, a_log: &Weight) -> Value {
        use crate::ops::{elemwise, gather};
        let vh = u32::try_from(ba.width() / 2).expect("value head count fits u32");
        let (b, a) = gather::split_rows(ba, vh);
        let bf = elemwise::cast(&b, Dtype::F32);
        let af = elemwise::cast(&a, Dtype::F32);
        let db = elemwise::weight_val(&af, dt_bias);
        let al = elemwise::weight_val(&af, a_log);
        let z = elemwise::add(&af, &db);
        let ez = elemwise::exp(&z);
        let one = elemwise::fill(&z, 1.0);
        let ez1 = elemwise::add(&ez, &one);
        let sp_raw = elemwise::log(&ez1);
        let twenty = elemwise::fill(&z, 20.0);
        let over = elemwise::gt(&z, &twenty);
        let sp = elemwise::select(&over, &z, &sp_raw);
        let zero = elemwise::fill(&af, 0.0);
        let zero_af = elemwise::mul(&af, &zero);
        let al_row = elemwise::add(&zero_af, &al);
        let exp_al = elemwise::exp(&al_row);
        let g_pos = elemwise::mul(&exp_al, &sp);
        let g = elemwise::neg(&g_pos);
        let beta = elemwise::sigmoid(&bf);
        gather::concat_cols(&[&g, &beta])
    }
}
