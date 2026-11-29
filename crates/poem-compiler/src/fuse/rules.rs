//! The fusion rules' constructors, and [`all`]: every rule in every form, in
//! the order rules run. A rule that forms a longer chain runs before one that
//! forms a piece of it. A backend builds the rules it implements from these.

use poem::declare::Precision;
use poem::ops::{attn, elemwise, gather, linear, ssm};
use poem::pattern::{Pattern, Template, template};
use poem_ir::{
    ActQuant, Dim, Dtype, Linear, Operation, RouteScore, StructKind, Ty,
};

/// Whether a rule's pattern permits internal intermediates to be read past the match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intermediates {
    Written,
    Unwritten,
}
use poem_ir::Turn;

use super::{Match, Rule};
use poem_ir::GluAct;

/// A placeholder width for pattern holes; the matcher compares op fields, not
/// the types of the values they hold.
const W: u64 = 64;

/// An NVFP4 bank against NVFP4 activations (W4A4).
const W4A4: Precision = Precision {
    dtype: Dtype::Nvfp4,
    act: Some(ActQuant::Nvfp4),
};

/// An MXFP4 bank against e4m3 activations in 1x128 blocks (W4A8).
const W4A8: Precision = Precision {
    dtype: Dtype::Mxfp4,
    act: Some(ActQuant::E4m3 { gran: 128 }),
};

/// Every rule, in every form, that forms one of the fused ops `labels`
/// names. Panics on a label no rule forms.
#[must_use]
pub fn forming(labels: &[&str]) -> Vec<Rule> {
    let rules: Vec<Rule> = all()
        .into_iter()
        .filter(|rule| labels.contains(&rule.kernel()))
        .collect();
    for label in labels {
        assert!(
            rules.iter().any(|rule| rule.kernel() == *label),
            "`{label}` is a fused op no rule forms"
        );
    }
    rules
}

/// Every rule in every form it takes, in the order rules run.
#[must_use]
pub fn all() -> Vec<Rule> {
    vec![
        qkv_fused_qknorm_rope_vnorm_write(),
        qkv_fused_padded(),
        rmsnorm_residual_add(),
        // Before the MLP alone takes its products.
        residual_add_rmsnorm_matmul_swiglu_matmul(),
        matmul_swiglu_matmul(),
        matmul_glu(&[GluAct::GegluTanh, GluAct::Swiglu]),
        glu(),
        moe_mega(),
        moe_experts(),
        moe_select_glu(),
        matmul_softcap(),
        softcap(),
        mla_latents_rope(),
        mla_latents(),
        hc_mix(),
        hc_inject(),
        clamp(),
        standardize(),
        snake(),
        ple_gate(),
        matmul_bias(),
        add_bias(),
        gdn_gates(),
        matmul_moe_route(),
        matmul_split_rows(),
        // After every product's own rules (a product they fold keeps them),
        // before the residual norm alone takes the norm.
        residual_add_rmsnorm_matmul(),
        residual_add_rmsnorm(),
        residual_add(),
        norm_rope(Rotated::First),
        hc_norm_project(),
        gdn_step(),
        q_gate_norm_rope_append(Intermediates::Written),
        pool_compress(),
        norm_rope_pair(),
        index_topk_rope(),
        norm_rope_last_append(),
        norm_rope_last_append_rows(),
        norm_rope(Rotated::Last),
        q_gate_norm_rope_append(Intermediates::Unwritten),
        pool_attention(),
        hc_fold_pre(),
        hc_pre(),
        mla_prefill_expanded(),
        hc_prenorm_project(),
        hc_gates_norm(),
        hc_gates(),
        hc_rmsnorm_f32(),
        hc_collapse(),
        hc_fold(),
        merge_lse(),
        index_layernorm_rope(),
        layernorm(),
        rmsnorm_gated(),
        norm_gate(),
        index_rope(),
        gate_sigmoid_mul(),
        hadamard(),
        relu2(),
        moe_sigmoid_gate_add(),
        modulate(),
        moe_bias_sum(),
        res_blend_rmsnorm(),
        res_blend(),
        rmsnorm(),
        lse_sink(),
    ]
}

/// A sublayer's hyper-connection fold and the next sublayer's whole pre-mix
/// over the streams it folds ([`hc_pre`]'s chain): the folded streams read
/// on, the pre-mix's intermediates read only inside it. The first sublayer's
/// expanded streams (no fold), the last fold's (collapsed, not gated), an
/// Engram layer's (written into before they are normed) and Single-Pass
/// mHC's (whose normed row is the previous sublayer's mixes' pre-mix) match
/// none of it.
#[must_use]
pub fn hc_fold_pre() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        p.free("axis");
        let streams = elemwise::hc_fold(
            &p.rows("x", W),
            &p.rows("residual", 4 * W),
            &p.rows("post_in", 4),
            &p.rows("comb_in", 16),
        );
        p.export("folded", &streams);
        let normed = elemwise::hc_rmsnorm_f32(&streams, p.f32("mix_eps"));
        p.name("normed", &normed);
        let mixes = elemwise::hc_project(&normed, &p.weight("plane", [24, 4 * W]), 4);
        p.name("mixes", &mixes);
        let (x, post, comb) = elemwise::hc_gates(
            &mixes,
            &streams,
            &p.weight("scale", [3]),
            &p.weight("base", [24]),
            4,
            1e-6,
            2.0,
            20,
        );
        p.name("pre", &x);
        p.export("post", &post);
        p.export("comb", &comb);
        let y = elemwise::rmsnorm(&x, &p.weight("weight", [W]), 1e-5);
        p.export("y", &y);
    });
    Rule::new("fused.hc_fold_pre", [pattern])
}

/// A sublayer's whole hyper-connection pre-mix: the stream norm read only by
/// the mix projection, the mixes read only by the combined gates, and their
/// pre-mixed row read only by an RMS norm.
#[must_use]
pub fn hc_pre() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        p.free("axis");
        let streams = p.rows("streams", 4 * W);
        let normed = elemwise::hc_rmsnorm_f32(&streams, p.f32("mix_eps"));
        p.name("normed", &normed);
        let mixes = elemwise::hc_project(&normed, &p.weight("plane", [24, 4 * W]), 4);
        p.name("mixes", &mixes);
        let (x, post, comb) = elemwise::hc_gates(
            &mixes,
            &streams,
            &p.weight("scale", [3]),
            &p.weight("base", [24]),
            4,
            1e-6,
            2.0,
            20,
        );
        p.name("x", &x);
        p.export("post", &post);
        p.export("comb", &comb);
        let y = elemwise::rmsnorm(&x, &p.weight("weight", [W]), 1e-5);
        p.export("y", &y);
    });
    Rule::new("fused.hc_pre", [pattern])
}

/// The combined hyper-connection gates whose pre-mixed row only an RMS norm
/// reads.
#[must_use]
pub fn hc_gates_norm() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        p.free("axis");
        let mixes = p.value(
            "mixes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(24)],
                dtype: Dtype::F32,
            },
        );
        let streams = p.rows("streams", 4 * W);
        let (x, post, comb) = elemwise::hc_gates(
            &mixes,
            &streams,
            &p.weight("scale", [3]),
            &p.weight("base", [24]),
            4,
            1e-6,
            2.0,
            20,
        );
        p.name("x", &x);
        p.export("post", &post);
        p.export("comb", &comb);
        let y = elemwise::rmsnorm(&x, &p.weight("weight", [W]), 1e-5);
        p.export("y", &y);
    });
    Rule::new("fused.hc_gates_norm", [pattern])
}

/// Standalone hyper-connection gates (combined Sinkhorn or independent).
#[must_use]
pub fn hc_gates() -> Rule {
    let combined = template(|p| {
        p.free("value");
        p.free("width");
        p.free("axis");
        let mixes = p.value(
            "mixes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(24)],
                dtype: Dtype::F32,
            },
        );
        let streams = p.rows("streams", 4 * W);
        let (x, post, comb) = elemwise::hc_gates(
            &mixes,
            &streams,
            &p.weight("scale", [3]),
            &p.weight("base", [24]),
            4,
            1e-6,
            2.0,
            20,
        );
        p.export("x", &x);
        p.export("post", &post);
        p.export("comb", &comb);
    });
    let independent = template(|p| {
        p.free("value");
        p.free("width");
        p.free("axis");
        let mixes = p.value(
            "mixes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(8)],
                dtype: Dtype::F32,
            },
        );
        let streams = p.rows("streams", 4 * W);
        let (x, post, comb) = elemwise::hc_gates_independent(
            &mixes,
            &streams,
            &p.weight("scale", [2]),
            &p.weight("base", [8]),
            4,
            1e-6,
            2.0,
        );
        p.export("x", &x);
        p.export("post", &post);
        p.export("comb", &comb);
    });
    Rule::new("fused.hc_gates", [combined, independent])
}

/// AttnRes's blend whose row only an RMS norm reads (Kimi-K3's sublayer
/// inputs), over however many closed blocks.
const RES_BLEND_BLOCKS: [&str; 12] = [
    "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "b10", "b11",
];

#[must_use]
pub fn res_blend_rmsnorm() -> Rule {
    let alts = (0..=RES_BLEND_BLOCKS.len()).map(|k| {
        template(move |p| {
            p.free("value");
            let prefix = p.rows("prefix", W);
            let blocks: Vec<poem::Value> = RES_BLEND_BLOCKS[..k]
                .iter()
                .map(|name| p.rows(name, W))
                .collect();
            let h = elemwise::res_blend(
                &prefix,
                &blocks,
                &p.weight("norm", [W]),
                1e-5,
                &p.weight("proj", [W]),
            );
            p.name("h", &h);
            let y = elemwise::rmsnorm(&h, &p.weight("weight", [W]), 1e-5);
            p.export("y", &y);
        })
    });
    Rule::new("fused.res_blend_rmsnorm", alts)
}

#[must_use]
pub fn res_blend() -> Rule {
    let alts = (0..=RES_BLEND_BLOCKS.len()).map(|k| {
        template(move |p| {
            p.free("value");
            let prefix = p.rows("prefix", W);
            let blocks: Vec<poem::Value> = RES_BLEND_BLOCKS[..k]
                .iter()
                .map(|name| p.rows(name, W))
                .collect();
            let y = elemwise::res_blend(
                &prefix,
                &blocks,
                &p.weight("norm", [W]),
                1e-5,
                &p.weight("proj", [W]),
            );
            p.export("y", &y);
        })
    });
    Rule::new("fused.res_blend", alts)
}

#[must_use]
pub fn layernorm() -> Rule {
    let weighted = template(|p| {
        p.free("value");
        let y = elemwise::layernorm(
            &p.rows("x", W),
            &p.weight("weight", [W]),
            &p.weight("bias", [W]),
            1e-5,
        );
        p.export("y", &y);
    });
    let bare = template(|p| {
        p.free("value");
        let y = elemwise::layernorm_no_scale(&p.rows("x", W), 1e-5);
        p.export("y", &y);
    });
    Rule::new("fused.layernorm", [weighted, bare])
}

#[must_use]
pub fn rmsnorm_gated() -> Rule {
    let forms = [
        (true, poem_ir::GateActivation::Silu),
        (true, poem_ir::GateActivation::Sigmoid),
        (false, poem_ir::GateActivation::Silu),
        (false, poem_ir::GateActivation::Sigmoid),
    ];
    let alts = forms.into_iter().map(|(weighted, act)| {
        template(move |p| {
            p.free("value");
            p.free("axis");
            let x = p.rows("x", W);
            let gate = p.rows("gate", W);
            let w = weighted.then(|| p.weight_at("weight", [W], Precision::of(Dtype::F32)));
            let y = elemwise::rmsnorm_gated(&x, &gate, w.as_ref(), W as u32, 1e-5, act);
            p.export("y", &y);
        })
    });
    Rule::new("fused.rmsnorm_gated", alts)
}

#[must_use]
pub fn rmsnorm() -> Rule {
    let plus_one = template(|p| {
        p.free("value");
        p.free("axis");
        let y = elemwise::rmsnorm_plus_one(&p.rows("x", W), &p.weight("weight", [W]), 1e-5);
        p.export("y", &y);
    });
    let scaled = template(|p| {
        p.free("value");
        p.free("axis");
        let y = elemwise::rmsnorm(&p.rows("x", W), &p.weight("weight", [W]), 1e-5);
        p.export("y", &y);
    });
    let bare = template(|p| {
        p.free("value");
        p.free("axis");
        let y = elemwise::rmsnorm_no_scale(&p.rows("x", W), W as u32, 1e-5);
        p.export("y", &y);
    });
    Rule::new("fused.rmsnorm", [plus_one, scaled, bare]).when(|m| {
        !m.ops().any(|op| {
            matches!(
                op,
                Operation::Elemwise(poem_ir::Elemwise::Reduce {
                    axis: poem_ir::ReduceAxis::Stride(_),
                    ..
                })
            )
        })
    })
}

#[must_use]
pub fn norm_gate() -> Rule {
    let forms = [
        (true, true, Some(false)),
        (true, true, Some(true)),
        (false, true, Some(false)),
        (false, true, Some(true)),
        (true, true, None),
        (false, true, None),
        (true, false, None),
    ];
    let alts = forms.into_iter().map(|(scaled, gated, next)| {
        template(move |p| {
            p.free("value");
            let x = p.rows("x", W);
            let scale = scaled.then(|| p.weight("scale", [W]));
            let res_v = gated.then(|| p.rows("res", W));
            let gate_w = gated.then(|| p.weight_at("gate", [W], Precision::of(Dtype::F32)));
            let next_w = next.map(|_| p.weight("next_weight", [W]));
            let res = res_v.as_ref().zip(gate_w.as_ref());
            let next_arg = next
                .zip(next_w.as_ref())
                .map(|(plus_one, w)| (w, 1e-5, plus_one));
            let (y, z) = elemwise::norm_gate(&x, scale.as_ref(), res, 1e-5, 1.0, next_arg);
            p.export("y", &y);
            if let Some(z) = z {
                p.export("z", &z);
            }
        })
    });
    Rule::new("fused.norm_gate", alts)
}

/// A hyper-connection stream norm read only by the mix projection over it.
#[must_use]
pub fn hc_prenorm_project() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        let streams = p.rows("streams", W);
        let normed = elemwise::hc_rmsnorm_f32(&streams, p.f32("eps"));
        p.name("normed", &normed);
        let mixes = elemwise::hc_project(&normed, &p.weight("weight", [24, W]), 4);
        p.export("mixes", &mixes);
    });
    Rule::new("fused.hc_prenorm_project", [pattern])
}

#[must_use]
pub fn hc_rmsnorm_f32() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        let streams = p.rows("streams", W);
        let y = elemwise::hc_rmsnorm_f32(&streams, p.f32("eps"));
        p.export("y", &y);
    });
    Rule::new("fused.hc_rmsnorm_f32", [pattern])
}

#[must_use]
pub fn hc_collapse() -> Rule {
    let pattern = template(|p| {
        p.free("axis");
        p.free("value");
        let mixes = p.value(
            "mixes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(4)],
                dtype: Dtype::F32,
            },
        );
        let streams = p.rows("streams", 4 * W);
        let y = elemwise::hc_collapse(
            &mixes,
            &streams,
            &p.weight("scale", [1]),
            &p.weight("base", [4]),
            4,
            p.f32("hc_eps"),
        );
        p.export("y", &y);
    });
    Rule::new("fused.hc_collapse", [pattern])
}

#[must_use]
pub fn gate_sigmoid_mul() -> Rule {
    let plain = template(|p| {
        let x = p.rows("x", W);
        let gate = p.rows("gate", W);
        let y = elemwise::gate_sigmoid_mul(&x, &gate);
        p.export("y", &y);
    });
    let heads = template(|p| {
        p.free("value");
        let x = p.rows("x", 4 * W);
        let gate = p.rows("gate", W);
        let y = elemwise::gate_sigmoid_mul_heads(&x, &gate, 4, 1.0);
        p.export("y", &y);
    });
    Rule::new("fused.gate_sigmoid_mul", [plain, heads])
}

#[must_use]
pub fn relu2() -> Rule {
    let pattern = template(|p| {
        let x = p.rows("x", W);
        let y = linear::relu2(&x);
        p.export("y", &y);
    });
    Rule::new("fused.relu2", [pattern])
}

#[must_use]
pub fn moe_sigmoid_gate_add() -> Rule {
    let scalar = template(|p| {
        let routed = p.rows("routed", W);
        let shared = p.rows("shared", W);
        let gate = p.rows("gate", 1);
        let y = linear::moe_sigmoid_gate_add(&routed, &shared, &gate);
        p.export("y", &y);
    });
    let wide = template(|p| {
        let routed = p.rows("routed", W);
        let shared = p.rows("shared", W);
        let gate = p.rows("gate", W);
        let y = linear::moe_sigmoid_gate_add(&routed, &shared, &gate);
        p.export("y", &y);
    });
    Rule::new("fused.moe_sigmoid_gate_add", [scalar, wide])
}

#[must_use]
pub fn modulate() -> Rule {
    use poem::ModulateForm;
    let mut alts = Vec::new();
    for form in [
        ModulateForm::ScaleShift,
        ModulateForm::Scale,
        ModulateForm::TanhGate,
    ] {
        for by_lane in [true, false] {
            alts.push(template(move |p| {
                p.free("width");
                let x = p.rows("x", W);
                let m_width = form.slices() * W;
                let m = if by_lane {
                    p.value(
                        "m",
                        Ty::Tensor {
                            shape: vec![Dim::Lanes, Dim::Const(m_width)],
                            dtype: Dtype::F32,
                        },
                    )
                } else {
                    p.rows("m", m_width)
                };
                let lanes = by_lane.then(|| p.indices("lane_of_row"));
                let y = elemwise::modulate(&x, &m, lanes.as_ref(), form);
                p.export("y", &y);
            }));
        }
    }
    Rule::new("fused.modulate", alts)
}

#[must_use]
pub fn moe_bias_sum() -> Rule {
    let pattern = template(|p| {
        p.free("vocab");
        let x = p.rows("x", W);
        let bias = p.weight("bias", [W, W]);
        let routes = p.value(
            "routes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(W)],
                dtype: Dtype::I32,
            },
        );
        let weights = p.value(
            "weights",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(W)],
                dtype: Dtype::F32,
            },
        );
        let y = linear::moe_bias_sum(&x, &bias, &routes, &weights);
        p.export("y", &y);
    });
    Rule::new("fused.moe_bias_sum", [pattern])
}

/// Standalone ungated (`y += x`) or gated (`r_out = r_in + g * y`, per-row
/// or per-lane) residual add.
#[must_use]
pub fn residual_add() -> Rule {
    let plain = template(|p| {
        let x = p.rows("x", W);
        let y = p.rows("y", W);
        let y_out = elemwise::residual_add(&x, &y);
        p.export("y_out", &y_out);
    });
    let gated_row = template(|p| {
        let r_in = p.rows("y", W);
        let g = p.rows("g", W);
        let x = p.rows("x", W);
        let r_out = elemwise::gated_residual_add(&r_in, &g, &x, None);
        p.export("y_out", &r_out);
    });
    let gated_lane = template(|p| {
        let r_in = p.rows("y", W);
        let g = p.value(
            "g",
            Ty::Tensor {
                shape: vec![Dim::Lanes, Dim::Const(W)],
                dtype: Dtype::F32,
            },
        );
        let x = p.rows("x", W);
        let lanes = p.indices("lane_of_row");
        let r_out = elemwise::gated_residual_add(&r_in, &g, &x, Some(&lanes));
        p.export("y_out", &r_out);
    });
    Rule::new("fused.residual_add", [gated_lane, gated_row, plain])
}

/// Standalone pure-math GLU (all 4 activations, packed or separate `(gate, up)`,
/// optional `limit` clamp, optional MoE route `weights`).
#[must_use]
pub fn glu() -> Rule {
    let acts = [
        GluAct::Swiglu,
        GluAct::SwigluAlpha { alpha: 1.702 },
        GluAct::GegluTanh,
        GluAct::Situ {
            beta: 2.0,
            up_cap: Some(10.0),
        },
        GluAct::Situ {
            beta: 2.0,
            up_cap: None,
        },
    ];
    let mut alts = Vec::new();
    for weighted in [true, false] {
        for packed in [true, false] {
            for limit in [Some(7.0f32), None] {
                for &act in &acts {
                    // Only Swiglu / SwigluAlpha use `limit`; only Swiglu uses `weights`
                    // (plus cover all packed+weighted combinations cleanly).
                    if limit.is_some()
                        && !matches!(act, GluAct::Swiglu | GluAct::SwigluAlpha { .. })
                    {
                        continue;
                    }
                    if weighted && !packed {
                        continue;
                    }
                    alts.push(template(move |p| {
                        p.free("width");
                        p.free("value");
                        let (x, up, inter) = if packed {
                            let rows = if weighted {
                                p.value(
                                    "packed",
                                    Ty::Tensor {
                                        shape: vec![Dim::TokensTimes(2), Dim::Const(2 * W)],
                                        dtype: Dtype::Bf16,
                                    },
                                )
                            } else {
                                p.rows("packed", 2 * W)
                            };
                            (rows, None, Some(W as u32))
                        } else {
                            let g = p.rows("gate", W);
                            let u = p.rows("up", W);
                            (g, Some(u), None)
                        };
                        let w = weighted.then(|| {
                            p.value(
                                "weights",
                                Ty::Tensor {
                                    shape: vec![Dim::Tokens, Dim::Const(2)],
                                    dtype: Dtype::F32,
                                },
                            )
                        });
                        let y = linear::glu(&x, act, inter, up.as_ref(), w.as_ref(), limit);
                        p.export("y", &y);
                    }));
                }
            }
        }
    }
    Rule::new("fused.glu", alts)
}

#[must_use]
pub fn hadamard() -> Rule {
    let mut patterns = Vec::new();
    for block in [64u32, 128, 256, 512, 1024] {
        patterns.push(template(move |p| {
            p.free("width");
            p.free("value");
            let x = p.rows("x", u64::from(block));
            let y = elemwise::hadamard_plain(&x, block);
            p.export("y", &y);
        }));
        patterns.push(template(move |p| {
            p.free("width");
            p.free("value");
            let x = p.rows("x", u64::from(block));
            let s = p.weight("signs", [1, u64::from(block)]);
            let y = elemwise::hadamard_signed(&x, block, &s);
            p.export("y", &y);
        }));
    }
    Rule::new("fused.hadamard", patterns)
}

#[must_use]
pub fn hc_fold() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        let y = elemwise::hc_fold(
            &p.rows("x", W),
            &p.rows("streams", 4 * W),
            &p.rows("post_mix", 4),
            &p.rows("comb_mix", 16),
        );
        p.export("y", &y);
    });
    Rule::new("fused.hc_fold", [pattern])
}

#[must_use]
pub fn merge_lse() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        let o1 = p.rows("o1", 4 * W);
        let lse1 = p.value(
            "lse1",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(4)],
                dtype: Dtype::F32,
            },
        );
        let o2 = p.rows("o2", 4 * W);
        let lse2 = p.value(
            "lse2",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(4)],
                dtype: Dtype::F32,
            },
        );
        let (o, lse) = attn::merge_lse(&o1, &lse1, &o2, &lse2, 4, W as u32);
        p.export("o", &o);
        p.export("lse", &lse);
    });
    Rule::new("fused.merge_lse", [pattern])
}

#[must_use]
pub fn index_layernorm_rope() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        let k = p.rows("k", W);
        let positions = p.indices("positions");
        let y = attn::index_layernorm_rope(
            &k,
            &positions,
            &p.weight("weight", [W]),
            1e-5,
            &p.weight("bias", [W]),
            32,
            10_000.0,
        );
        p.export("k_out", &y);
    });
    Rule::new("fused.index_layernorm_rope", [pattern])
}

#[must_use]
pub fn index_rope() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        p.free("width");
        let q = p.rows("q", 4 * W);
        let positions = p.indices("positions");
        let y = attn::index_rope(&q, &positions, 4, W as u32, 32, 10_000.0);
        p.export("q_out", &y);
    });
    Rule::new("fused.index_rope", [pattern])
}

/// DeepSeek-V4's attention: windowed and compressed-pool (all entries or the
/// indexed ones) log-sum-exp attention over one q, their merge and the sinks;
/// the window floored at each row's replay floor where it states one.
#[must_use]
pub fn pool_attention() -> Rule {
    let chain = |selected: bool, rotated: bool, floored: bool| {
        template(move |p| {
            let q = p.rows("q", W);
            let plan = p.value("plan", Ty::Struct(StructKind::AttnPrefillPlan));
            let cache = p.cache("cache");
            let d = p.u32("d");
            let sm_scale = p.f32("sm_scale");
            p.free("window");
            p.free("value");
            let floor = floored.then(|| p.indices("floor"));
            let (o, lse) = both(attn::prefill(
                &q,
                &plan,
                cache,
                None,
                d,
                p.u32("kv_heads"),
                sm_scale,
                true,
                None,
                true,
                floor.as_ref(),
                None,
                None,
                false,
                None,
                None,
                None,
            ));
            p.name("o", &o);
            p.name("lse", &lse);
            let positions = p.indices("positions");
            let requests = p.indices("requests");
            let entries = p.cache("entries");
            let (ratio, heads) = (p.u32("ratio"), p.u32("heads"));
            let (po, plse) = if selected {
                let selection = p.rows("selection", W);
                attn::pool_lse(
                    &q,
                    &positions,
                    &requests,
                    entries,
                    ratio,
                    heads,
                    d,
                    sm_scale,
                    Some(&selection),
                    Some(p.u32("top_k")),
                )
            } else {
                attn::pool_lse(
                    &q, &positions, &requests, entries, ratio, heads, d, sm_scale, None, None,
                )
            };
            p.name("po", &po);
            p.name("plse", &plse);
            let (mo, mlse) = attn::merge_lse(&o, &lse, &po, &plse, heads, d);
            p.name("mo", &mo);
            p.name("mlse", &mlse);
            let out = attn::sink(&mo, &mlse, &p.weight("sink", [W]), d);
            if rotated {
                // The sinked rows' tail turned back at the rows' positions
                // (DeepSeek-V4's inverse rotation), the turned rows read on.
                p.free("interleaved");
                p.free("inverse");
                p.free("yarn");
                p.name("o_out", &out);
                let turned = elemwise::rope(
                    &out,
                    &positions,
                    d,
                    p.f32("theta"),
                    Turn::Last {
                        rotary_dim: p.u32("rotary_dim"),
                        interleaved: false,
                        inverse: false,
                        yarn: None,
                    },
                    None,
                    None,
                )
                .0;
                p.export("o_rot", &turned);
            } else {
                p.export("o_out", &out);
            }
        })
    };
    Rule::new(
        "fused.pool_attention",
        [
            chain(true, true, false),
            chain(false, true, false),
            chain(true, false, false),
            chain(false, false, false),
            chain(true, true, true),
            chain(false, true, true),
            chain(true, false, true),
            chain(false, false, true),
        ])
}

/// A latent attention's prefill: query absorb, scoring over every cached
/// latent row and output absorb through one `kv_b`, opening on the cut of
/// `q_b`'s rows where the query reaches it unturned, else on the two halves.
#[must_use]
pub fn mla_prefill_expanded() -> Rule {
    let chain = |split: bool| {
        template(move |p| {
            let (heads, rank) = (p.u32("heads"), p.u32("rank"));
            let (nope, v) = (p.u32("nope"), p.u32("v"));
            let (q_nope, q_pe) = if split {
                let q_b = p.rows("q_b", W);
                let (q_nope, q_pe) = attn::mla_split_q_b(&q_b, heads, nope, p.u32("rope"));
                p.name("q_nope", &q_nope);
                p.name("q_pe", &q_pe);
                (q_nope, q_pe)
            } else {
                (p.rows("nope_rows", W), p.rows("rope_rows", W))
            };
            let kv_b = p.weight("kv_b", [W, W]);
            let q = attn::mla_absorb_q(&q_nope, &kv_b, heads, rank, nope, v);
            p.name("q", &q);
            let plan = p.value("plan", Ty::Struct(StructKind::MlaPlan));
            let pages = p.cache("pages");
            p.free("window");
            let scored = attn::mla_prefill(
                &q,
                &plan,
                &q_pe,
                pages,
                heads,
                rank,
                p.f32("sm_scale"),
                None,
                false,
                None,
            )
            .0;
            p.name("scored", &scored);
            let o = attn::mla_absorb_out(&scored, &kv_b, heads, rank, nope, v);
            p.export("o", &o);
        })
    };
    Rule::new(
        "fused.mla_prefill_expanded",
        [chain(true), chain(false)])
}

/// A log-sum-exp attention and the sinks over its output.
#[must_use]
pub fn lse_sink() -> Rule {
    // The attention reads the fire's per-lane masks or none
    // (`attn.attend` with its mask open, or not).
    let pair = |decode: bool, masked: bool| {
        template(move |p| {
            let q = p.rows("q", W);
            let cache = p.cache("cache");
            let d = p.u32("d");
            p.free("window");
            let mask = masked.then(|| {
                p.value(
                    "mask",
                    Ty::Tensor {
                        shape: vec![poem_ir::Dim::Tokens],
                        dtype: poem_ir::Dtype::U8,
                    },
                )
            });
            let (o, lse) = if decode {
                let plan = p.value("plan", Ty::Struct(StructKind::AttnDecodePlan));
                both(attn::decode(
                    &q,
                    &plan,
                    cache,
                    None,
                    d,
                    p.f32("sm_scale"),
                    true,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    mask.as_ref(),
                ))
            } else {
                let plan = p.value("plan", Ty::Struct(StructKind::AttnPrefillPlan));
                both(attn::prefill(
                    &q,
                    &plan,
                    cache,
                    None,
                    d,
                    p.u32("kv_heads"),
                    p.f32("sm_scale"),
                    true,
                    mask.as_ref(),
                    true,
                    None,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                ))
            };
            p.name("o", &o);
            p.name("lse", &lse);
            let out = attn::sink(&o, &lse, &p.weight("sink", [W]), d);
            p.export("o_out", &out);
        })
    };
    Rule::new(
        "fused.lse_sink",
        [
            pair(true, false),
            pair(false, false),
            pair(true, true),
            pair(false, true),
        ])
}

#[derive(Clone, Copy)]
enum Norm {
    Plain,
    PlusOne,
}

impl Norm {
    const BOTH: [Norm; 2] = [Norm::Plain, Norm::PlusOne];

    fn apply(
        self,
        p: &Pattern,
        x: &poem::Value,
        weight: &'static str,
    ) -> poem::Value {
        p.free("value");
        let w = p.weight(weight, [W]);
        match self {
            Norm::Plain => elemwise::rmsnorm(x, &w, 1e-5),
            Norm::PlusOne => elemwise::rmsnorm_plus_one(x, &w, 1e-5),
        }
    }
}

/// An attention prologue on the packed qkv row: split it, norm q and k per
/// head, rotate them, and write k and v to the cache. Gemma 4's norms carry
/// weights and v's a scaleless norm, rotated in part on a global layer;
/// Qwen 3's carry weights with v as it is, rotated whole; Muse Spark's are
/// scaleless with v as it is, its global layers unturned.
#[must_use]
pub fn qkv_fused_qknorm_rope_vnorm_write() -> Rule {
    Rule::new(
        "fused.qkv_fused_qknorm_rope_vnorm_write",
        qkv_patterns())
    .when(qkv_admits)
}

/// [`qkv_fused_qknorm_rope_vnorm_write`]'s padded forms alone (MiMo's, its
/// v scaled, its heads zero-padded in the cache past their widths): where a
/// backend's anchored regions land the rest of the qkv writes, k and v
/// paged into the cache by the epilogue, a cache whose heads carry padding
/// past a piece's widths is one no window of the product addresses.
#[must_use]
pub fn qkv_fused_padded() -> Rule {
    let patterns: Vec<Template> = qkv_patterns().into_iter().skip(4).take(2).collect();
    Rule::new(
        "fused.qkv_fused_qknorm_rope_vnorm_write",
        patterns)
    .when(qkv_admits)
    .form("padded")
}

/// How a qkv write norms q, k and v.
#[derive(Clone, Copy)]
enum QkvNorms {
    /// q and k by their weights per head, v scaleless (Gemma's).
    WeightedV,
    /// q and k by their weights per head, v as it is (Qwen's).
    Weighted,
    /// q and k scaleless per head, v as it is (Muse Spark's).
    Bare,
}

/// The qkv write's forms: Gemma's, Qwen's and Muse Spark's norms (the
/// rotation: 0 none, 1 full, 2 partial), MiMo's (no norms, v scaled, a
/// partial rotation; 3, or 4 with its heads padded).
fn qkv_patterns() -> Vec<Template> {
    let pattern = |norms: QkvNorms, rope: u8| {
        template(move |p| {
            let packed = p.rows("packed", 3 * W);
            let positions = p.indices("positions");
            let (q, k, v) = if rope == 4 {
                let d = p.u32("d");
                let heads = [p.u32("q_heads"), p.u32("kv_heads")];
                gather::split_qkv_padded(&packed, heads, [p.u32("qk"), p.u32("vw")], d)
            } else {
                gather::split_qkv(&packed, p.u32("q_width"), p.u32("kv_width"))
            };
            if rope >= 3 {
                let d = p.u32("d");
                let v = elemwise::mul_scalar(p.f32("v_scale"), &v);
                let (rotary, theta) = (p.u32("rotary"), p.f32("theta"));
                let (q, k) = both(elemwise::rope(
                    &q,
                    &positions,
                    d,
                    theta,
                    Turn::Partial {
                        rotary_dim: rotary,
                        span: p.u32("span"),
                    },
                    Some(&k),
                    None,
                ));
                let cache = p.cache("cache");
                let (write_page, write_offset) =
                    (p.rows("write_page", 1), p.rows("write_offset", 1));
                attn::kv_append(&k, Some(&v), cache, &write_page, &write_offset);
                p.export("q", &q);
                return;
            }
            p.free("value");
            p.free("axis");
            let (q, k, v) = match norms {
                QkvNorms::WeightedV | QkvNorms::Weighted => (
                    elemwise::rmsnorm_per_head(&q, &p.weight("q_norm", [1]), 1, 1e-5),
                    elemwise::rmsnorm_per_head(&k, &p.weight("k_norm", [1]), 1, 1e-5),
                    match norms {
                        QkvNorms::WeightedV => elemwise::rmsnorm_no_scale(&v, 1, 1e-5),
                        _ => v,
                    },
                ),
                QkvNorms::Bare => (
                    elemwise::rmsnorm_no_scale(&q, 1, 1e-5),
                    elemwise::rmsnorm_no_scale(&k, 1, 1e-5),
                    v,
                ),
            };
            let (q, k) = match rope {
                0 => (q, k),
                1 => both(elemwise::rope(
                    &q,
                    &positions,
                    p.u32("d"),
                    p.f32("theta"),
                    Turn::Full { interleaved: false },
                    Some(&k),
                    None,
                )),
                _ => {
                    let (rotary, span, theta) = (p.u32("rotary"), p.u32("span"), p.f32("theta"));
                    both(elemwise::rope(
                        &q,
                        &positions,
                        p.u32("d"),
                        theta,
                        Turn::Partial {
                            rotary_dim: rotary,
                            span,
                        },
                        Some(&k),
                        None,
                    ))
                }
            };
            let cache = p.cache("cache");
            let (write_page, write_offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
            attn::kv_append(&k, Some(&v), cache, &write_page, &write_offset);
            p.export("q", &q);
        })
    };
    // MiMo's two are the fifth and sixth (`qkv_fused_padded`).
    vec![
        pattern(QkvNorms::WeightedV, 2),
        pattern(QkvNorms::WeightedV, 1),
        pattern(QkvNorms::Bare, 1),
        pattern(QkvNorms::Bare, 0),
        pattern(QkvNorms::Bare, 3),
        pattern(QkvNorms::Bare, 4),
        pattern(QkvNorms::Weighted, 2),
        pattern(QkvNorms::Weighted, 1),
    ]
}


fn qkv_admits(m: &Match) -> bool {
    let mut head_dims = m.ops().filter_map(|op| match op {
        Operation::Elemwise(poem_ir::Elemwise::Reduce {
            axis: poem_ir::ReduceAxis::Head(hd),
            ..
        }) => Some(*hd),
        _ => None,
    });
    let Some(d) = m.get_u32("d").or_else(|| head_dims.next()) else {
        return false;
    };
    if m.ops().any(|op| match op {
        Operation::Elemwise(poem_ir::Elemwise::Reduce { axis, .. }) => {
            *axis != poem_ir::ReduceAxis::Head(d)
        }
        _ => false,
    }) {
        return false;
    }
    // Every RMSNorm in the match must share one eps.
    let nodes = m.span_nodes();
    let mut norm_eps: Option<f32> = None;
    let mut i = 0usize;
    while i < nodes.len() {
        if let Some((len, rm)) = poem_ir::decode_rmsnorm_ops_prefix(&nodes[i..]) {
            if let Some(prev) = norm_eps
                && rm.eps != prev
            {
                return false;
            }
            norm_eps = Some(rm.eps);
            i += len;
        } else {
            i += 1;
        }
    }
    let rotary = m.get_u32("rotary").unwrap_or(d);
    let scaled_v = m.get_f32("v_scale").is_some();
    m.dtype("packed") == Some(Dtype::Bf16)
        && rotary <= d
        && rotary.is_multiple_of(2)
        && m.get_u32("span").is_none_or(|span| {
            span == d / 2 || (scaled_v && 2 * span <= d && span > 0)
        })
        && m.get_u32("kv_width").is_none_or(|w| w % d == 0)
}

/// A row norm whose output joins the residual stream, optionally scaled and
/// normed again on the way out.
#[must_use]
pub fn rmsnorm_residual_add() -> Rule {
    let chain = |scaled: bool, post: Option<Norm>| {
        template(move |p| {
            p.free("value");
            let x = p.rows("x", W);
            let y = p.rows("y", W);
            let t = elemwise::rmsnorm(&x, &p.weight("weight", [W]), 1e-5);
            p.export("t", &t);
            let y_out = elemwise::residual_add(&t, &y);
            p.export("y_out", &y_out);
            let mut row = y_out;
            if scaled {
                row = elemwise::scale(&p.weight("s", [W]), &row);
                p.export("scaled", &row);
            }
            if let Some(post) = post {
                let out = post.apply(p, &row, "post_weight");
                p.export("out", &out);
            }
        })
    };
    let alternatives = [true, false]
        .into_iter()
        .flat_map(|scaled| Norm::BOTH.map(|post| chain(scaled, Some(post))))
        .chain([chain(true, None), chain(false, None)]);
    Rule::new("fused.rmsnorm_residual_add", alternatives)
    .when(|m| m.width("t").is_some_and(|width| width <= 256 * 32))
}

/// A residual add whose sum is normed.
#[must_use]
pub fn residual_add_rmsnorm() -> Rule {
    let pair = |norm: Norm| {
        template(move |p| {
            let y_out = elemwise::residual_add(&p.rows("x", W), &p.rows("y", W));
            p.export("y_out", &y_out);
            let out = norm.apply(p, &y_out, "weight");
            p.export("out", &out);
        })
    };
    Rule::new("fused.residual_add_rmsnorm", Norm::BOTH.map(pair))
}

/// A residual add whose sum is normed and a product of the normed rows: a
/// backend may norm them where it stages them for the product, landing them
/// too for their other readers (an adapter's correction reads them beside
/// the projection).
#[must_use]
pub fn residual_add_rmsnorm_matmul() -> Rule {
    let chain = |norm: Norm| {
        template(move |p| {
            let y_out = elemwise::residual_add(&p.rows("x", W), &p.rows("y", W));
            p.export("y_out", &y_out);
            let out = norm.apply(p, &y_out, "weight");
            p.export("out", &out);
            let z = linear::matmul(&out, &p.weight("w", [W, W]));
            p.export("z", &z);
        })
    };
    Rule::new(
        "fused.residual_add_rmsnorm_matmul",
        Norm::BOTH.map(chain))
}

/// [`residual_add_rmsnorm_matmul`]'s norm feeding a dense MLP whole
/// ([`matmul_swiglu_matmul`]'s chain over the normed rows): a backend may
/// norm them where it stages them for the gate-up product.
#[must_use]
pub fn residual_add_rmsnorm_matmul_swiglu_matmul() -> Rule {
    let chain = |norm: Norm| {
        template(move |p| {
            p.free("width");
            let y_out = elemwise::residual_add(&p.rows("x", W), &p.rows("y", W));
            p.export("y_out", &y_out);
            let out = norm.apply(p, &y_out, "weight");
            p.export("out", &out);
            let packed = linear::matmul(&out, &p.weight("gate_up", [2 * W, W]));
            p.name("packed", &packed);
            let h = linear::glu(&packed, GluAct::Swiglu, Some(W as u32), None, None, None);
            p.name("h", &h);
            let z = linear::matmul(&h, &p.weight("down", [W, W]));
            p.export("z", &z);
        })
    };
    Rule::new(
        "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
        Norm::BOTH.map(chain))
}

/// A dense MLP whole: the packed gate-up projection, swiglu, and the down
/// projection. Both intermediates stay inside the match, so a chain that
/// reads one of them elsewhere (Bonsai rotates `h` before `down`) stays as
/// its three primitives.
#[must_use]
pub fn matmul_swiglu_matmul() -> Rule {
    let pattern = template(|p| {
        p.free("width");
        let packed = linear::matmul(&p.rows("act", W), &p.weight("gate_up", [2 * W, W]));
        p.name("packed", &packed);
        let h = linear::glu(&packed, GluAct::Swiglu, Some(W as u32), None, None, None);
        p.name("h", &h);
        let y = linear::matmul(&h, &p.weight("down", [W, W]));
        p.export("y", &y);
    });
    Rule::new("fused.matmul_swiglu_matmul", [pattern])
}

/// A routed MLP the mega-MoE lands in one launch: a gate-up select over a
/// packed bank (gate rows then up rows per expert), its SwiGLU, the down
/// select on the same routes and the fold, nothing between. Its forms are
/// the ones the kernel takes: DeepSeek-V4's W4A8 banks, the route weights
/// scaling the clamped GLU's rows and the routes summed with the shared row
/// added; and dense banks under the weighted sum (clamped or not), or the
/// weights first under a clamp, the shared row added. A weighted sum under
/// Qwen's gated shared expert takes that gate-add along, as `moe_experts`
/// does, so a fire the kernel declines runs as the whole `MoeExperts` the
/// chain would have formed.
#[must_use]
pub fn moe_mega() -> Rule {
    let mut alternatives = Vec::new();
    // (W4A8 banks, the weights first, a clamp, a gated shared expert)
    let forms = [
        (true, true, true, false),
        (false, false, false, true),
        (false, false, false, false),
        (false, false, true, true),
        (false, false, true, false),
        (false, true, true, false),
    ];
    for (w4a8, first, clamped, gated) in forms {
        alternatives.push(template(move |p| {
            p.free("width");
            p.free("value");
            let x = p.rows("x", W);
            let routes = p.value(
                "routes",
                Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(W)],
                    dtype: Dtype::I32,
                },
            );
            let weights = p.value(
                "weights",
                Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(W)],
                    dtype: Dtype::F32,
                },
            );
            let top_k = W as u32;
            p.free("top_k");
            let select_of = |x: &poem::Value, bank: &'static str| {
                if w4a8 {
                    linear::select::quantized(
                        x,
                        &p.weight_at(bank, [W, W, W], W4A8),
                        &routes,
                        top_k,
                    )
                } else {
                    linear::select::plain(x, &p.weight(bank, [W, W, W]), &routes, top_k)
                }
            };
            let packed = select_of(&x, "bank");
            p.name("packed", &packed);
            let hidden = linear::glu(
                &packed,
                GluAct::Swiglu,
                Some((W / 2) as u32),
                None,
                first.then_some(&weights),
                clamped.then_some(7.0),
            );
            p.name("hidden", &hidden);
            let routed = select_of(&hidden, "down");
            p.name("routed", &routed);
            if first {
                p.export("y", &linear::moe_sum_add(&routed, &p.rows("shared", W)));
                return;
            }
            let summed = linear::moe_weighted_sum(&routed, &weights);
            if gated {
                p.name("summed", &summed);
                let y =
                    linear::moe_sigmoid_gate_add(&summed, &p.rows("shared", W), &p.rows("gate", W));
                p.export("y", &y);
            } else {
                p.export("y", &summed);
            }
        }));
    }
    Rule::new("fused.moe_mega", alternatives)
}

/// A routed MLP: a gate-up select and its GLU (each `moe_select_glu` form,
/// or SiTU; or an up select and its relu2), the down select of the GLU on the
/// same routes (each row normed under a scale where `normed`, Muse Spark's),
/// and the weighted sum.
#[must_use]
pub fn moe_experts() -> Rule {
    let mut alternatives = Vec::new();
    // Each leg's select: over a dense bank, a biased one, a quantized one,
    // or (both legs) a bank quantizing its activations: NVFP4 (W4A4) or
    // MXFP4 against e4m3 (W4A8).
    let legs = (0..3)
        .flat_map(|s| (0..3).map(move |d| (s, d)))
        .chain([(3, 3), (4, 4)]);
    for (select, down) in legs {
        for glu in 0..7 {
            for (gated, normed) in [(true, false), (false, false), (false, true)] {
                alternatives.push(template(move |p| {
                    p.free("width");
                    p.free("value");
                    let x = p.rows("x", W);
                    let routes = p.value(
                        "routes",
                        Ty::Tensor {
                            shape: vec![Dim::Tokens, Dim::Const(W)],
                            dtype: Dtype::I32,
                        },
                    );
                    let top_k = W as u32;
                    p.free("top_k");
                    let select_of = |x: &poem::Value,
                                     bank: &'static str,
                                     bias: &'static str,
                                     kind: u32| match kind {
                        0 => linear::select::plain(x, &p.weight(bank, [W, W, W]), &routes, top_k),
                        1 => linear::select::biased(
                            x,
                            &p.weight(bank, [W, W, W]),
                            &p.weight(bias, [W, W]),
                            &routes,
                            top_k,
                        ),
                        2 => {
                            linear::select::quantized(x, &p.weight(bank, [W, W, W]), &routes, top_k)
                        }
                        3 => linear::select::quantized(
                            x,
                            &p.weight_at(bank, [W, W, W], W4A4),
                            &routes,
                            top_k,
                        ),
                        _ => linear::select::quantized(
                            x,
                            &p.weight_at(bank, [W, W, W], W4A8),
                            &routes,
                            top_k,
                        ),
                    };
                    let packed = select_of(&x, "bank", "bias", select);
                    p.name("packed", &packed);
                    let hidden = match glu {
                        0 => linear::glu(
                            &packed,
                            GluAct::Swiglu,
                            Some((W / 2) as u32),
                            None,
                            None,
                            None,
                        ),
                        1 => linear::glu(
                            &packed,
                            GluAct::Swiglu,
                            Some((W / 2) as u32),
                            None,
                            None,
                            Some(7.0),
                        ),
                        3 => linear::glu(
                            &packed,
                            GluAct::GegluTanh,
                            Some((W / 2) as u32),
                            None,
                            None,
                            None,
                        ),
                        4 => linear::glu(
                            &packed,
                            GluAct::Situ {
                                beta: 2.0,
                                up_cap: None,
                            },
                            Some((W / 2) as u32),
                            None,
                            None,
                            None,
                        ),
                        6 => linear::glu(
                            &packed,
                            GluAct::Situ {
                                beta: 2.0,
                                up_cap: Some(10.0),
                            },
                            Some((W / 2) as u32),
                            None,
                            None,
                            None,
                        ),
                        // Nemotron-H's ungated experts: the select's rows
                        // are the up rows alone.
                        5 => linear::relu2(&packed),
                        _ => linear::glu(
                            &packed,
                            GluAct::SwigluAlpha { alpha: 1.702 },
                            Some((W / 2) as u32),
                            None,
                            None,
                            Some(7.0),
                        ),
                    };
                    p.name("hidden", &hidden);
                    let mut routed = select_of(&hidden, "down", "down_bias", down);
                    p.name("routed", &routed);
                    if normed {
                        let scale = p.weight("route_scale", [W]);
                        (routed, _) =
                            elemwise::norm_gate(&routed, Some(&scale), None, 1e-5, 1.0, None);
                        p.name("normed", &routed);
                    }
                    let weights = p.value(
                        "weights",
                        Ty::Tensor {
                            shape: vec![Dim::Tokens, Dim::Const(W)],
                            dtype: Dtype::F32,
                        },
                    );
                    let summed = linear::moe_weighted_sum(&routed, &weights);
                    if gated {
                        // Qwen's gated shared expert, added to the sum.
                        p.name("summed", &summed);
                        let y = linear::moe_sigmoid_gate_add(
                            &summed,
                            &p.rows("shared", W),
                            &p.rows("gate", W),
                        );
                        p.export("y", &y);
                    } else {
                        p.export("y", &summed);
                    }
                }));
            }
        }
    }
    // DeepSeek's W4A8 MLP: its route weights scale the clamped GLU's rows
    // before the down leg quantizes them, and the routes are summed plainly
    // with the shared expert's row added.
    alternatives.push(template(|p| {
        p.free("width");
        p.free("value");
        let x = p.rows("x", W);
        let routes = p.value(
            "routes",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(W)],
                dtype: Dtype::I32,
            },
        );
        let top_k = W as u32;
        p.free("top_k");
        let packed =
            linear::select::quantized(&x, &p.weight_at("bank", [W, W, W], W4A8), &routes, top_k);
        p.name("packed", &packed);
        let weights = p.value(
            "weights",
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(W)],
                dtype: Dtype::F32,
            },
        );
        let hidden = linear::glu(
            &packed,
            GluAct::Swiglu,
            Some((W / 2) as u32),
            None,
            Some(&weights),
            Some(7.0),
        );
        p.name("hidden", &hidden);
        let routed = linear::select::quantized(
            &hidden,
            &p.weight_at("down", [W, W, W], W4A8),
            &routes,
            top_k,
        );
        p.name("routed", &routed);
        let y = linear::moe_sum_add(&routed, &p.rows("shared", W));
        p.export("y", &y);
    }));
    Rule::new("fused.moe_experts", alternatives)
}

/// A routed gate-up select (over a dense, biased or quantized bank) and its
/// GLU (SwiGLU, its clamp or clamp-alpha form, or GeGLU) over the packed
/// gate|up rows, which stay inside the match.
#[must_use]
pub fn moe_select_glu() -> Rule {
    let mut alternatives = Vec::new();
    for select in 0..3 {
        for glu in 0..5 {
            alternatives.push(template(|p| {
                p.free("width");
                p.free("value");
                let x = p.rows("x", W);
                let bank = p.weight("bank", [W, W, W]);
                let routes = p.value(
                    "routes",
                    Ty::Tensor {
                        shape: vec![Dim::Tokens, Dim::Const(W)],
                        dtype: Dtype::I32,
                    },
                );
                let top_k = W as u32;
                p.free("top_k");
                let packed = match select {
                    0 => linear::select::plain(&x, &bank, &routes, top_k),
                    1 => {
                        linear::select::biased(&x, &bank, &p.weight("bias", [W, W]), &routes, top_k)
                    }
                    _ => linear::select::quantized(&x, &bank, &routes, top_k),
                };
                p.name("packed", &packed);
                let y = match glu {
                    4 => linear::relu2(&packed),
                    0 => linear::glu(
                        &packed,
                        GluAct::Swiglu,
                        Some((W / 2) as u32),
                        None,
                        None,
                        None,
                    ),
                    1 => linear::glu(
                        &packed,
                        GluAct::Swiglu,
                        Some((W / 2) as u32),
                        None,
                        None,
                        Some(7.0),
                    ),
                    3 => linear::glu(
                        &packed,
                        GluAct::GegluTanh,
                        Some((W / 2) as u32),
                        None,
                        None,
                        None,
                    ),
                    _ => linear::glu(
                        &packed,
                        GluAct::SwigluAlpha { alpha: 1.702 },
                        Some((W / 2) as u32),
                        None,
                        None,
                        Some(7.0),
                    ),
                };
                p.export("y", &y);
            }));
        }
    }
    Rule::new("fused.moe_select_glu", alternatives)
}

/// The packed gate-up projection and its GLU under each of `acts`, where
/// the MLP's down projection stays apart (a backend that holds
/// `matmul_swiglu_matmul` forms that first).
#[must_use]
pub fn matmul_glu(acts: &[GluAct]) -> Rule {
    let alternatives: Vec<Template> = acts
        .iter()
        .map(|&act| {
            template(move |p| {
                p.free("width");
                p.free("value");
                let packed = linear::matmul(&p.rows("act", W), &p.weight("w", [2 * W, W]));
                p.name("packed", &packed);
                let y = linear::glu(&packed, act, Some(W as u32), None, None, None);
                p.export("y", &y);
            })
        })
        .collect();
    Rule::new("fused.matmul_glu", alternatives)
}

#[must_use]
pub fn matmul_softcap() -> Rule {
    let pattern = template(|p| {
        let y = linear::lm_head(&p.rows("act", W), &p.weight("w", [W, W]));
        p.name("y", &y);
        let scaled = elemwise::mul_scalar(p.f32("inv_cap"), &y);
        p.name("scaled", &scaled);
        let t = elemwise::tanh(&scaled);
        p.name("tanh", &t);
        let y_out = elemwise::mul_scalar(p.f32("cap"), &t);
        p.export("y_out", &y_out);
    });
    Rule::new("fused.matmul_softcap", [pattern])
}

#[must_use]
pub fn softcap() -> Rule {
    let pattern = template(|p| {
        let x = p.rows("x", W);
        let scaled = elemwise::mul_scalar(p.f32("inv_cap"), &x);
        p.name("scaled", &scaled);
        let t = elemwise::tanh(&scaled);
        p.name("tanh", &t);
        let y_out = elemwise::mul_scalar(p.f32("cap"), &t);
        p.export("y_out", &y_out);
    });
    Rule::new("fused.softcap", [pattern])
}

#[must_use]
pub fn mla_latents() -> Rule {
    let pattern = template(|p| {
        let (kv_c_raw, k_pe) = gather::split_rows(&p.rows("kv_a", 2 * W), W as u32);
        p.free("width");
        p.free("value");
        p.name("kv_c_raw", &kv_c_raw);
        let kv_c = elemwise::rmsnorm(&kv_c_raw, &p.weight("weight", [W]), 1e-5);
        p.export("kv_c", &kv_c);
        p.export("k_pe", &k_pe);
    });
    Rule::new("fused.mla_latents", [pattern])
}

#[must_use]
pub fn mla_latents_rope() -> Rule {
    let pattern = template(|p| {
        let (kv_c_raw, k_pe_raw) = gather::split_rows(&p.rows("kv_a", 2 * W), W as u32);
        p.free("width");
        p.free("value");
        p.name("kv_c_raw", &kv_c_raw);
        p.name("k_pe_raw", &k_pe_raw);
        let kv_c = elemwise::rmsnorm(&kv_c_raw, &p.weight("weight", [W]), 1e-5);
        let d = p.u32("rope_dim");
        p.free("span");
        let (k_pe, _) = elemwise::rope(
            &k_pe_raw,
            &p.indices("positions"),
            d,
            p.f32("theta"),
            Turn::Partial {
                rotary_dim: d,
                span: W as u32 / 2,
            },
            None,
            None,
        );
        p.export("kv_c", &kv_c);
        p.export("k_pe", &k_pe);
    });
    Rule::new("fused.mla_latents_rope", [pattern])
}

#[must_use]
pub fn hc_mix() -> Rule {
    let pattern = template(|p| {
        let gates = p.rows("gates", 4 * W);
        let normed = p.rows("normed", 4 * W);
        let gf = elemwise::cast(&gates, Dtype::F32);
        p.name("gf", &gf);
        let g = elemwise::sigmoid(&gf);
        p.name("g", &g);
        let nf = elemwise::cast(&normed, Dtype::F32);
        p.name("nf", &nf);
        let w = elemwise::mul(&nf, &g);
        p.name("w", &w);
        p.free("axis");
        let s = elemwise::reduce_sum(&w, poem_ir::ReduceAxis::Stride(W as u32));
        p.name("s", &s);
        let inv_m = elemwise::fill(&s, p.f32("inv_m"));
        p.name("inv_m", &inv_m);
        let scaled = elemwise::mul(&s, &inv_m);
        p.name("scaled", &scaled);
        let y = elemwise::cast(&scaled, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.hc_mix", [pattern])
}

#[must_use]
pub fn hc_inject() -> Rule {
    let pattern = template(|p| {
        let o = p.rows("o", W);
        let gates = p.rows("gates", 4);
        let hyper = p.rows("hyper", 4 * W);
        p.free("width");
        let cols = elemwise::iota(&hyper, 4 * W as u32);
        p.name("cols", &cols);
        let h_fill = elemwise::fill(&hyper, p.f32("h"));
        p.name("h_fill", &h_fill);
        let o_idx = elemwise::mod_(&cols, &h_fill);
        p.name("o_idx", &o_idx);
        let o_rep = elemwise::peer(&o, &o_idx);
        p.name("o_rep", &o_rep);
        let inv_m = elemwise::fill(&gates, p.f32("inv_m"));
        p.name("inv_m", &inv_m);
        let two = elemwise::fill(&gates, 2.0);
        p.name("two", &two);
        let gf = elemwise::cast(&gates, Dtype::F32);
        p.name("gf", &gf);
        let gs = elemwise::mul(&gf, &inv_m);
        p.name("gs", &gs);
        let sig = elemwise::sigmoid(&gs);
        p.name("sig", &sig);
        let g = elemwise::mul(&sig, &two);
        p.name("g", &g);
        let of = elemwise::cast(&o_rep, Dtype::F32);
        p.name("of", &of);
        let term = elemwise::mul(&of, &g);
        p.name("term", &term);
        let hf = elemwise::cast(&hyper, Dtype::F32);
        p.name("hf", &hf);
        let sum = elemwise::add(&hf, &term);
        p.name("sum", &sum);
        let y = elemwise::cast(&sum, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.hc_inject", [pattern])
}

#[must_use]
pub fn clamp() -> Rule {
    let fixed = template(|p| {
        let x = p.rows("x", W);
        let xf = elemwise::cast(&x, Dtype::F32);
        p.name("xf", &xf);
        let lo = elemwise::fill(&x, p.f32("lo"));
        p.name("lo", &lo);
        let hi = elemwise::fill(&x, p.f32("hi"));
        p.name("hi", &hi);
        let up = elemwise::max(&xf, &lo);
        p.name("up", &up);
        let clamped = elemwise::min(&up, &hi);
        p.name("clamped", &clamped);
        let y = elemwise::cast(&clamped, Dtype::Bf16);
        p.export("y", &y);
    });
    let learned = template(|p| {
        let x = p.rows("x", W);
        let xf = elemwise::cast(&x, Dtype::F32);
        p.name("xf", &xf);
        let lo = elemwise::weight_val(&x, &p.weight("lo", [W]));
        let hi = elemwise::weight_val(&x, &p.weight("hi", [W]));
        let up = elemwise::max(&xf, &lo);
        p.name("up", &up);
        let clamped = elemwise::min(&up, &hi);
        p.name("clamped", &clamped);
        let y = elemwise::cast(&clamped, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.clamp", [fixed, learned])
}

#[must_use]
pub fn standardize() -> Rule {
    let pattern = template(|p| {
        let x = p.rows("x", W);
        let xf = elemwise::cast(&x, Dtype::F32);
        p.name("xf", &xf);
        let bv = elemwise::weight_val(&x, &p.weight("bias", [W]));
        let sv = elemwise::weight_val(&x, &p.weight("scale", [W]));
        let d = elemwise::sub(&xf, &bv);
        p.name("d", &d);
        let scaled = elemwise::mul(&d, &sv);
        p.name("scaled", &scaled);
        let y = elemwise::cast(&scaled, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.standardize", [pattern])
}

#[must_use]
pub fn snake() -> Rule {
    let pattern = template(|p| {
        let x = p.rows("x", W);
        let xf = elemwise::cast(&x, Dtype::F32);
        p.name("xf", &xf);
        let z0 = elemwise::fill(&x, 0.0);
        p.name("z0", &z0);
        let alpha = elemwise::weight_val(&x, &p.weight("alpha", [W]));
        let a_row = elemwise::add(&z0, &alpha);
        p.name("a_row", &a_row);
        let a = elemwise::exp(&a_row);
        p.name("a", &a);
        let z1 = elemwise::fill(&x, 0.0);
        p.name("z1", &z1);
        let beta = elemwise::weight_val(&x, &p.weight("beta", [W]));
        let b_row = elemwise::add(&z1, &beta);
        p.name("b_row", &b_row);
        let b = elemwise::exp(&b_row);
        p.name("b", &b);
        let eps = elemwise::fill(&x, 1e-9);
        p.name("eps", &eps);
        let xa = elemwise::mul(&xf, &a);
        p.name("xa", &xa);
        let s = elemwise::sin(&xa);
        p.name("s", &s);
        let s2 = elemwise::mul(&s, &s);
        p.name("s2", &s2);
        let denom = elemwise::add(&b, &eps);
        p.name("denom", &denom);
        let ratio = elemwise::div(&s2, &denom);
        p.name("ratio", &ratio);
        let sum = elemwise::add(&xf, &ratio);
        p.name("sum", &sum);
        let y = elemwise::cast(&sum, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.snake", [pattern])
}

#[must_use]
pub fn ple_gate() -> Rule {
    let pattern = template(|p| {
        let key = p.rows("key", 4 * W);
        let query = p.rows("query", 4 * W);
        let value = p.rows("value", W);
        let kf = elemwise::cast(&key, Dtype::F32);
        p.name("kf", &kf);
        let qf = elemwise::cast(&query, Dtype::F32);
        p.name("qf", &qf);
        let prod = elemwise::mul(&kf, &qf);
        p.name("prod", &prod);
        p.free("axis");
        let dot = elemwise::reduce_sum(&prod, poem_ir::ReduceAxis::Head(W as u32));
        p.name("dot", &dot);
        let inv_sqrt_h = elemwise::fill(&dot, p.f32("inv_sqrt_h"));
        p.name("inv_sqrt_h", &inv_sqrt_h);
        let d = elemwise::mul(&dot, &inv_sqrt_h);
        p.name("d", &d);
        let eps = elemwise::fill(&dot, 1e-6);
        p.name("eps", &eps);
        let ad = elemwise::abs(&d);
        p.name("ad", &ad);
        let clamped = elemwise::max(&ad, &eps);
        p.name("clamped", &clamped);
        let mag = elemwise::unary(&clamped, poem_ir::UnaryOp::Sqrt);
        p.name("mag", &mag);
        let sd = elemwise::sign(&d);
        p.name("sd", &sd);
        let arg = elemwise::mul(&sd, &mag);
        p.name("arg", &arg);
        let g = elemwise::sigmoid(&arg);
        p.name("g", &g);
        p.free("width");
        let cols = elemwise::iota(&key, 4 * W as u32);
        p.name("cols", &cols);
        let h_fill = elemwise::fill(&key, p.f32("h"));
        p.name("h_fill", &h_fill);
        let v_idx = elemwise::mod_(&cols, &h_fill);
        p.name("v_idx", &v_idx);
        let v_rep = elemwise::peer(&value, &v_idx);
        p.name("v_rep", &v_rep);
        let vf = elemwise::cast(&v_rep, Dtype::F32);
        p.name("vf", &vf);
        let out = elemwise::mul(&vf, &g);
        p.name("out", &out);
        let y = elemwise::cast(&out, Dtype::Bf16);
        p.export("y", &y);
    });
    Rule::new("fused.ple_gate", [pattern])
}

#[must_use]
pub fn add_bias() -> Rule {
    let pattern = template(|p| {
        let y_out = elemwise::add_bias(&p.weight("bias", [W]), &p.rows("out", W));
        p.export("y_out", &y_out);
    });
    Rule::new("fused.add_bias", [pattern])
}

#[must_use]
pub fn gdn_gates() -> Rule {
    let pattern = template(|p| {
        p.free("width");
        let gates = ssm::gdn_gates(
            &p.rows("ba", 2 * W),
            &p.weight("dt_bias", [W]),
            &p.weight("a_log", [W]),
        );
        p.export("gates", &gates);
    });
    Rule::new("fused.gdn_gates", [pattern])
}

#[must_use]
pub fn matmul_bias() -> Rule {
    let pattern = template(|p| {
        let y = linear::matmul(&p.rows("act", W), &p.weight("w", [W, W]));
        p.name("y", &y);
        let y_out = elemwise::add_bias(&p.weight("bias", [W]), &y);
        p.export("y_out", &y_out);
    });
    Rule::new("fused.matmul_bias", [pattern])
}

/// A router's unquantized product read only by the top-k it feeds, a
/// softmax, sigmoid or sqrt-softplus pick (bf16 or f32 logits alike: the
/// product is one op either way). Its bias, gain and hint pass through; a
/// hashed route, which reads its experts off a table, stays apart.
#[must_use]
pub fn matmul_moe_route() -> Rule {
    let pattern = template(|p| {
        let logits = linear::matmul(&p.rows("act", W), &p.weight("w", [W, W]));
        p.name("logits", &logits);
        for field in ["experts", "top_k", "score", "bias", "scale", "hint"] {
            p.free(field);
        }
        let (routes, weights) = linear::moe_route(
            &logits,
            W as u32,
            8,
            RouteScore::Softmax,
            None,
            None,
            None,
            None,
            None,
        );
        p.export("routes", &routes);
        p.export("weights", &weights);
    });
    Rule::new("fused.matmul_moe_route", [pattern])
    .when(|m| {
        matches!(
            m.op("routes"),
            Operation::Linear(Linear::MoeRoute {
                score: RouteScore::Softmax
                    | RouteScore::Sigmoid { .. }
                    | RouteScore::SqrtSoftplus { .. },
                ..
            })
        )
    })
}

/// A projection cut into two row halves (Qwen3.5's packed qkv|z).
#[must_use]
pub fn matmul_split_rows() -> Rule {
    let pattern = template(|p| {
        // The product's row as wide as `ssm_gdn_step`'s `qkvz`: the split
        // width is a pattern sentinel past any small width, and the rest of
        // the row is what remains of it.
        let y = linear::matmul(&p.rows("act", W), &p.weight("w", [1 << 40, W]));
        p.name("y", &y);
        // Any cut matches: the pattern cuts at a width its rows hold, and
        // the replacement reads the trace's own.
        let (left, right) = gather::split_rows(&y, W as u32 / 2);
        p.free("width");
        p.export("left", &left);
        p.export("right", &right);
    });
    Rule::new("fused.matmul_split_rows", [pattern])
}

/// The part of each head a [`norm_rope`] turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotated {
    /// Its first dims (`Turn::Partial`), the norm scaled per head: Qwen's q.
    First,
    /// Its last dims (`Turn::Last`), the norm scaled over a row one head
    /// wide or scale-free per head: DeepSeek-V4's q, kv plane, compressed
    /// latent and index keys.
    Last,
}

/// A head's RMS norm and the rotation of the part of each head `rotated`
/// names, the rotated heads the norm's plane.
#[must_use]
pub fn norm_rope(rotated: Rotated) -> Rule {
    match rotated {
        Rotated::First => {
            let pattern = template(|p| {
                p.free("value");
                p.free("axis");
                let positions = p.indices("positions");
                let d = p.u32("head_dim");
                let y = elemwise::rmsnorm_per_head(
                    &p.rows("x", W),
                    &p.weight("weight", [W]),
                    W as u32,
                    1e-5,
                );
                p.name("y", &y);
                let (rotary_dim, theta, span) =
                    (p.u32("rotary_dim"), p.f32("theta"), p.u32("span"));
                let q_out = elemwise::rope(
                    &y,
                    &positions,
                    d,
                    theta,
                    Turn::Partial { rotary_dim, span },
                    None,
                    None,
                )
                .0;
                p.export("q_out", &q_out);
            });
            Rule::new("fused.norm_rope", [pattern])
                .form("first")
                .when(|m| {
                    let d = m.u32("head_dim");
                    m.ops().any(|op| {
                        matches!(
                            op,
                            Operation::Elemwise(poem_ir::Elemwise::Reduce {
                                axis: poem_ir::ReduceAxis::Head(h),
                                ..
                            }) if *h == d
                        )
                    })
                })
        }
        Rotated::Last => {
            let rope = |p: &poem::pattern::Pattern, y: &poem::Value| {
                p.free("interleaved");
                p.free("inverse");
                p.free("yarn");
                let positions = p.indices("positions");
                elemwise::rope(
                    y,
                    &positions,
                    p.u32("head_dim"),
                    p.f32("theta"),
                    Turn::Last {
                        rotary_dim: p.u32("rotary_dim"),
                        interleaved: false,
                        inverse: false,
                        yarn: None,
                    },
                    None,
                    None,
                )
                .0
            };
            let scale_free = template(move |p| {
                p.free("value");
                p.free("axis");
                let y = elemwise::rmsnorm_no_scale(&p.rows("x", W), W as u32, 1e-5);
                p.name("y", &y);
                let q_out = rope(p, &y);
                p.export("q_out", &q_out);
            });
            let scaled = template(move |p| {
                p.free("value");
                let y = elemwise::rmsnorm(&p.rows("x", W), &p.weight("weight", [W]), 1e-5);
                p.name("y", &y);
                let q_out = rope(p, &y);
                p.export("q_out", &q_out);
            });
            Rule::new("fused.norm_rope", [scale_free, scaled])
                .form("last")
                // The norm's heads are the rotation's: a scale-free norm per
                // head of the rotation's width, a scaled one over a row one
                // head wide.
                .when(|m| {
                    let d = m.u32("head_dim");
                    let axis = m.ops().find_map(|op| match op {
                        Operation::Elemwise(poem_ir::Elemwise::Reduce { axis, .. }) => Some(*axis),
                        _ => None,
                    });
                    match axis {
                        Some(poem_ir::ReduceAxis::Head(norm_dim)) => norm_dim == d,
                        Some(poem_ir::ReduceAxis::Row) => m.width("x") == Some(u64::from(d)),
                        _ => false,
                    }
                })
        }
    }
}

/// An index's queries rotated and ranked, the rotated queries read by the
/// ranking alone (DeepSeek-V4's indexer).
#[must_use]
pub fn index_topk_rope() -> Rule {
    let chain = |weighted: bool| {
        template(move |p| {
            p.free("interleaved");
            p.free("inverse");
            p.free("yarn");
            p.free("score");
            let positions = p.indices("positions");
            let d = p.u32("head_dim");
            let q = elemwise::rope(
                &p.rows("q", W),
                &positions,
                d,
                p.f32("theta"),
                Turn::Last {
                    rotary_dim: p.u32("rotary_dim"),
                    interleaved: false,
                    inverse: false,
                    yarn: None,
                },
                None,
                None,
            )
            .0;
            p.name("q_rot", &q);
            let weights = weighted.then(|| p.rows("weights", W));
            let sel = attn::index_topk(
                &q,
                weights.as_ref(),
                p.cache("keys"),
                p.u32("heads"),
                d,
                p.u32("top_k"),
                p.u32("ratio"),
                poem_ir::IndexScore::Pooled,
            );
            p.export("selection", &sel);
        })
    };
    Rule::new("fused.index_topk_rope", [chain(true), chain(false)])
}

/// DeepSeek-V4's q (scale-free per-head norm, tail rotated) and kv plane
/// (scaled norm of a one-head row, rotated and cached) of one layer: same
/// positions and rotation, and nothing between them reads either.
#[must_use]
pub fn norm_rope_pair() -> Rule {
    let pattern = template(|p| {
        p.free("interleaved");
        p.free("inverse");
        p.free("yarn");
        p.free("value");
        p.free("axis");
        let positions = p.indices("positions");
        let (rotary, d, theta) = (p.u32("rotary_dim"), p.u32("head_dim"), p.f32("theta"));
        let qn = elemwise::rmsnorm_no_scale(&p.rows("q", W), W as u32, 1e-5);
        p.name("q_y", &qn);
        let q = elemwise::rope(
            &qn,
            &positions,
            d,
            theta,
            Turn::Last {
                rotary_dim: rotary,
                interleaved: false,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        p.export("q_out", &q);
        let kn = elemwise::rmsnorm(&p.rows("kv", W), &p.weight("weight", [W]), 1e-5);
        let k = elemwise::rope(
            &kn,
            &positions,
            d,
            theta,
            Turn::Last {
                rotary_dim: rotary,
                interleaved: false,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        p.name("kv_y", &k);
        let cache = p.cache("cache");
        let (write_page, write_offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
        attn::kv_append(&k, None, cache, &write_page, &write_offset);
    });
    Rule::new("fused.norm_rope_pair", [pattern])
    // One layer's: the plane's row is one head of q's width.
    .when(|m| {
        let d = m.u32("head_dim");
        m.width("kv") == Some(u64::from(d))
            && m.ops().any(|op| {
                matches!(
                    op,
                    Operation::Elemwise(poem_ir::Elemwise::Reduce {
                        axis: poem_ir::ReduceAxis::Head(h),
                        ..
                    }) if *h == d
                )
            })
    })
}

/// DeepSeek-V4's compressor at its boundaries: the gathered entries normed,
/// their tail rotated at the boundaries' rope positions, and written to the
/// pool, the entries and the normed rows read by nothing else.
#[must_use]
pub fn pool_compress() -> Rule {
    let chain = |biased: bool, stated: bool| {
        template(move |p| {
            p.free("interleaved");
            p.free("inverse");
            p.free("yarn");
            p.free("value");
            let (bpos, breq) = (p.indices("bpos"), p.indices("breq"));
            let pages = p.cache("pages");
            if stated {
                // The fire's compressor state written just before the gather.
                attn::pool_state_write(
                    &p.rows("s_kv", W),
                    &p.rows("s_score", W),
                    pages,
                    &p.rows("s_page", 1),
                    &p.rows("s_off", 1),
                    p.u32("head_dim"),
                    p.u32("ratio"),
                );
            }
            let ape = biased.then(|| p.weight("ape", [W, W]));
            let gathered = attn::pool_gather(
                &bpos,
                &breq,
                pages,
                ape.as_ref(),
                p.u32("head_dim"),
                p.u32("ratio"),
                poem_ir::Dtype::Bf16,
            );
            p.name("gathered", &gathered);
            let latent = elemwise::rmsnorm(&gathered, &p.weight("weight", [1]), 1e-5);
            p.name("latent", &latent);
            let brope = p.indices("brope");
            let rotated = elemwise::rope(
                &latent,
                &brope,
                p.u32("head_dim"),
                p.f32("theta"),
                Turn::Last {
                    rotary_dim: p.u32("rotary_dim"),
                    interleaved: false,
                    inverse: false,
                    yarn: None,
                },
                None,
                None,
            )
            .0;
            p.name("rotated", &rotated);
            let pool = p.cache("pool");
            let (write_page, write_offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
            attn::pool_kv_append(&rotated, &bpos, &breq, pool, &write_page, &write_offset);
        })
    };
    Rule::new(
        "fused.pool_compress",
        [
            chain(true, true),
            chain(false, true),
            chain(true, false),
            chain(false, false),
        ])
}

/// [`norm_rope_last_append`] where the cache holds DeepSeek's fp8 rows (u8
/// planes: e4m3 blocks under their scales and a bf16 rotated tail), a row
/// format no paged store of an epilogue lands; a bf16 cache's write is an
/// anchored region's.
#[must_use]
pub fn norm_rope_last_append_rows() -> Rule {
    norm_rope_last_append()
        .when(|m| {
            let cache = m.value("cache");
            match m.trace.values[cache.0 as usize].def {
                poem_ir::Def::Cache(row) => matches!(
                    m.trace.caches.get(row as usize),
                    Some(poem_ir::CacheRow::Kv {
                        dtype: Dtype::U8,
                        ..
                    })
                ),
                _ => false,
            }
        })
        .form("rows")
}

/// DeepSeek-V4's kv plane: a scaled norm of a row one head wide, its last
/// dims rotated, written to the cache and read by nothing else.
#[must_use]
pub fn norm_rope_last_append() -> Rule {
    let pattern = template(|p| {
        p.free("interleaved");
        p.free("inverse");
        p.free("yarn");
        p.free("value");
        let positions = p.indices("positions");
        let y = elemwise::rmsnorm(&p.rows("x", W), &p.weight("weight", [W]), 1e-5);
        let k = elemwise::rope(
            &y,
            &positions,
            p.u32("head_dim"),
            p.f32("theta"),
            Turn::Last {
                rotary_dim: p.u32("rotary_dim"),
                interleaved: false,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        p.name("y", &k);
        let cache = p.cache("cache");
        let (write_page, write_offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
        attn::kv_append(&k, None, cache, &write_page, &write_offset);
    });
    Rule::new("fused.norm_rope_last_append", [pattern])
    .when(|m| m.width("x") == Some(u64::from(m.u32("head_dim"))))
}

/// mHC's f32 stream norm read only by its mix projection.
#[must_use]
pub fn hc_norm_project() -> Rule {
    let pattern = template(|p| {
        p.free("value");
        let normed = elemwise::hc_rmsnorm_f32(&p.rows("streams", W), p.f32("eps"));
        let weight = p.weight("weight", [24, W]);
        p.export("mixes", &elemwise::hc_project(&normed, &weight, 4));
    });
    Rule::new("fused.hc_norm_project", [pattern])
}

/// A gated-delta layer's decode step: the split of its in-projection, the
/// conv update, the gate prep and the recurrence, all under one guard.
#[must_use]
pub fn gdn_step() -> Rule {
    let pattern = template(|p| {
        p.free("width");
        let qkvz = p.rows("qkvz", 1 << 40);
        let (qkv, z) = gather::split_rows(&qkvz, W as u32);
        p.export("qkv", &qkv);
        p.export("z", &z);
        let conv_state = p.cache("conv_state");
        let conv = ssm::causal_conv1d_dilated(
            &qkv,
            &p.weight("conv_weight", [W, W]),
            None,
            conv_state,
            p.u32("conv_width"),
            p.u32("dilation"),
        );
        p.name("conv", &conv);
        let gates = ssm::gdn_gates(
            &p.rows("ba", 2 * W),
            &p.weight("dt_bias", [W]),
            &p.weight("a_log", [W]),
        );
        p.name("gates", &gates);
        let y = ssm::gated_delta(
            &conv,
            &z,
            &gates,
            p.cache("state"),
            p.u32("k_heads"),
            p.u32("v_heads"),
            p.u32("k_dim"),
            p.u32("v_dim"),
        );
        p.export("y", &y);
    });
    Rule::new("fused.gdn_step", [pattern])
}

/// Qwen's gated attention prologue: the q/gate split, the two per-head
/// norms, the partial rotation and the kv append, all under one guard.
/// Qwen's gated attention prologue: q cut from its gate, q and k normed per
/// head (plus-one weights), turned, and k with its v written to the cache.
/// Under `Intermediates::Written` the cut q may be read past it and every
/// intermediate lands. Under `Unwritten` nothing reads them, and the gated
/// row is bf16.
#[must_use]
pub fn q_gate_norm_rope_append(intermediates: Intermediates) -> Rule {
    let written = intermediates == Intermediates::Written;
    let pattern = template(|p| {
        p.free("value");
        p.free("axis");
        let d = p.u32("d");
        let (q, gate) = gather::split_q_gate(&p.rows("qg", 2 * W), d);
        if written {
            p.export("q", &q);
        } else {
            p.name("q", &q);
        }
        p.export("gate", &gate);
        let qn = elemwise::rmsnorm_per_head_plus_one(&q, &p.weight("q_norm", [1]), 1, 1e-5);
        p.name("qn", &qn);
        let kn = elemwise::rmsnorm_per_head_plus_one(
            &p.rows("k", W),
            &p.weight("k_norm", [1]),
            1,
            1e-5,
        );
        p.name("kn", &kn);
        let (q_out, k_out) = both(elemwise::rope(
            &qn,
            &p.indices("positions"),
            d,
            p.f32("theta"),
            Turn::Partial {
                rotary_dim: p.u32("rotary"),
                span: p.u32("span"),
            },
            Some(&kn),
            None,
        ));
        p.export("q_out", &q_out);
        p.name("k_out", &k_out);
        let (write_page, write_offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
        attn::kv_append(
            &k_out,
            Some(&p.rows("v", W)),
            p.cache("cache"),
            &write_page,
            &write_offset,
        );
    });
    let heads_match = |m: &Match| {
        let d = m.u32("d");
        !m.ops().any(|op| match op {
            Operation::Elemwise(poem_ir::Elemwise::Reduce { axis, .. }) => {
                *axis != poem_ir::ReduceAxis::Head(d)
            }
            _ => false,
        })
    };
    if written {
        Rule::new("fused.q_gate_norm_rope_append", [pattern])
            .form("written")
            .when(heads_match)
    } else {
        Rule::new("fused.q_gate_norm_rope_append", [pattern])
            .form("unwritten")
            .when(|m| {
                let d = m.u32("d");
                m.dtype("qg") == Some(Dtype::Bf16)
                    && !m.ops().any(|op| match op {
                        Operation::Elemwise(poem_ir::Elemwise::Reduce { axis, .. }) => {
                            *axis != poem_ir::ReduceAxis::Head(d)
                        }
                        _ => false,
                    })
            })
    }
}

/// An op's two outputs, its second asked for: a rope's queries and the
/// keys it was given, an attention's output and log-sum-exp.
fn both((q, k): (poem::Value, Option<poem::Value>)) -> (poem::Value, poem::Value) {
    (q, k.expect("an output asked for lands"))
}
