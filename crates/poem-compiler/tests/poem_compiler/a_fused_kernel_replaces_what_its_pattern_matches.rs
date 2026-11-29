use poem::Value;
use poem::ops::{attn, elemwise, gather, linear, ssm};
use poem::pattern::{Pattern, template};
use poem_compiler::fuse::rules;
use poem_ir::{Binding, GluAct, Operands, Piepack, Trace, Turn};

struct Covered {
    trace: Trace,
    pack: Piepack,
}

impl Covered {
    fn first_cover_nodes(&self) -> &[poem_ir::Node] {
        let cover = self
            .trace
            .covers
            .iter()
            .find(|c| {
                !self.trace.covers.iter().any(|o| {
                    o.span != c.span && o.span.start <= c.span.start && c.span.end <= o.span.end
                })
            })
            .expect("a top-level cover");
        &self.trace.nodes[cover.span.start as usize..cover.span.end as usize]
    }
}

/// `trace` with every rule, in every form, that forms one of `kernels` annotated.
fn fuse(trace: Trace, kernels: &[&str]) -> Covered {
    let rules = rules::forming(kernels);
    let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
    let trace = poem_compiler::fuse::cover::annotate_rules(trace, rules.iter(), &pack);
    Covered { trace, pack }
}

fn fuse_rules(trace: Trace, rules: &[&poem_compiler::fuse::Rule]) -> Covered {
    let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter().copied());
    let trace = poem_compiler::fuse::cover::annotate_rules(trace, rules.iter().copied(), &pack);
    Covered { trace, pack }
}

fn trace(build: impl FnOnce(&Pattern)) -> Trace {
    template(build).trace
}

fn ops(covered: &Covered) -> Vec<String> {
    let trace = &covered.trace;
    let mut out = Vec::new();
    let mut at = 0u32;
    let len = trace.nodes.len() as u32;
    while at < len {
        if let Some(cover) = trace.covers.iter().find(|c| {
            c.span.start == at
                && !trace.covers.iter().any(|o| {
                    o.span != c.span && o.span.start <= c.span.start && c.span.end <= o.span.end
                })
        }) {
            let sym = cover
                .candidates
                .first()
                .and_then(|cand| match cand.binding {
                    Binding::Pack(id) => covered.pack.get(id).map(|b| b.symbol.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            out.push(sym);
            at = cover.span.end;
        } else {
            out.push(trace.nodes[at as usize].op.name().to_string());
            at += 1;
        }
    }
    out
}

fn raw_ops(trace: &Trace) -> Vec<String> {
    trace
        .nodes
        .iter()
        .map(|node| node.op.name().to_string())
        .collect()
}

fn biased(p: &Pattern) -> poem::Value {
    linear::matmul(&p.rows("act", 64), &p.weight("w", [64, 64]))
}

#[test]
fn a_matmul_and_its_bias_fold_into_one_epilogue() {
    let t = trace(|p| {
        elemwise::add_bias(&p.weight("bias", [64]), &biased(p));
    });
    assert_eq!(ops(&fuse(t, &["fused.matmul_bias"])), ["fused.matmul_bias"]);
}

#[test]
fn a_backend_forms_only_the_kernels_it_lists() {
    let t = trace(|p| {
        elemwise::add_bias(&p.weight("bias", [64]), &biased(p));
    });
    assert_eq!(
        ops(&fuse(t, &["fused.residual_add_rmsnorm"])),
        [
            "linear.matmul",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
        ]
    );
}

#[test]
fn a_value_read_past_the_match_keeps_the_pair_apart() {
    let t = trace(|p| {
        let y = biased(p);
        elemwise::add_bias(&p.weight("bias", [64]), &y);
        elemwise::silu(&y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        [
            "linear.matmul",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
            "elemwise.act",
        ]
    );
}

#[test]
fn an_op_between_the_pair_stays_ahead_of_the_fused_one() {
    let t = trace(|p| {
        let y = biased(p);
        elemwise::silu(&p.rows("other", 64));
        elemwise::add_bias(&p.weight("bias", [64]), &y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        ["elemwise.act", "fused.matmul_bias"]
    );
}

#[test]
fn an_op_that_overwrites_what_the_match_reads_keeps_it_in_place() {
    let t = trace(|p| {
        let act = p.rows("act", 64);
        let y = linear::matmul(&act, &p.weight("w", [64, 64]));
        elemwise::silu(&act);
        elemwise::add_bias(&p.weight("bias", [64]), &y);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_bias"])),
        [
            "linear.matmul",
            "elemwise.act",
            "elemwise.cast",
            "elemwise.binary",
            "elemwise.cast",
        ]
    );
}

fn dense_mlp(p: &Pattern) -> (poem::Value, poem::Value) {
    let packed = linear::matmul(&p.rows("x", 64), &p.weight("gate_up", [128, 64]));
    let h = linear::glu(&packed, GluAct::Swiglu, Some(64), None, None, None);
    let y = linear::matmul(&h, &p.weight("down", [64, 64]));
    (h, y)
}

#[test]
fn a_dense_mlp_folds_into_one_op() {
    let fused = fuse(
        trace(|p| drop(dense_mlp(p))),
        &["fused.matmul_swiglu_matmul"],
    );
    assert_eq!(ops(&fused), ["fused.matmul_swiglu_matmul"]);
    let slice = fused.first_cover_nodes();
    let Some((_, glu)) = poem_ir::decode_glu_prefix(&slice[1..], &fused.trace.values) else {
        panic!("the second op of the cover is the glu");
    };
    assert_eq!(glu.intermediate, 64);
}

#[test]
fn a_dense_mlp_whose_intermediate_is_read_elsewhere_stays_apart() {
    // Bonsai rotates the swiglu output before `down`: `h` has another
    // reader, so the chain is not one kernel's.
    let fused = fuse(
        trace(|p| {
            let (h, _) = dense_mlp(p);
            elemwise::silu(&h);
        }),
        &["fused.matmul_swiglu_matmul"],
    );
    assert_eq!(
        ops(&fused),
        [
            "linear.matmul",
            "gather.split_rows",
            "elemwise.cast",
            "elemwise.cast",
            "elemwise.unary",
            "elemwise.binary",
            "elemwise.cast",
            "linear.matmul",
            "elemwise.act"
        ]
    );
}

fn qkv_write(p: &Pattern, q_eps: f32, k_eps: f32) {
    qkv_write_scaled(p, q_eps, k_eps, None);
}

fn qkv_write_scaled(p: &Pattern, q_eps: f32, k_eps: f32, scaling: Option<poem::rope::RopeScaling>) {
    let positions = p.indices("positions");
    let (q, k, v) = gather::split_qkv(&p.rows("packed", 512), 256, 128);
    let v = elemwise::rmsnorm_no_scale(&v, 64, q_eps);
    let q = elemwise::rmsnorm_per_head(&q, &p.weight("q_norm", [64]), 64, q_eps);
    let k = elemwise::rmsnorm_per_head(&k, &p.weight("k_norm", [64]), 64, k_eps);
    let (q, k) = both(elemwise::rope(
        &q,
        &positions,
        64,
        10_000.0,
        Turn::Full { interleaved: false },
        Some(&k),
        scaling,
    ));
    attn::kv_append(
        &k,
        Some(&v),
        p.cache("kv"),
        &p.rows("write_page", 1),
        &p.rows("write_offset", 1),
    );
    elemwise::silu(&q);
}

#[test]
fn the_qkv_write_folds_when_its_norms_share_an_epsilon() {
    let fused = fuse(
        trace(|p| qkv_write(p, 1e-6, 1e-6)),
        &["fused.qkv_fused_qknorm_rope_vnorm_write"],
    );
    assert_eq!(
        ops(&fused),
        ["fused.qkv_fused_qknorm_rope_vnorm_write", "elemwise.act"]
    );
    let slice = fused.first_cover_nodes();
    assert!(matches!(
        slice[0].op,
        poem_ir::Operation::Gather(poem_ir::Gather::SplitQkv { kv_width: 128, .. })
    ));
}

/// A rotation a rope scaling restates turns at its own frequencies, which
/// the fused write does not carry: the chain stays apart rather than
/// dropping them.
#[test]
fn a_scaled_rotation_keeps_the_qkv_write_apart() {
    let scaling = poem::rope::RopeScaling::Linear { factor: 2.0 };
    let fused = fuse(
        trace(|p| qkv_write_scaled(p, 1e-6, 1e-6, Some(scaling))),
        &["fused.qkv_fused_qknorm_rope_vnorm_write"],
    );
    assert!(
        ops(&fused).iter().any(|s| s == "elemwise.rope"),
        "{:?}",
        ops(&fused)
    );
}

/// Qwen 3's attention prologue: q and k normed by their weights per head,
/// v as it is, rotated whole.
fn qwen_qkv_write(p: &Pattern) {
    let positions = p.indices("positions");
    let (q, k, v) = gather::split_qkv(&p.rows("packed", 512), 256, 128);
    let q = elemwise::rmsnorm_per_head(&q, &p.weight("q_norm", [64]), 64, 1e-6);
    let k = elemwise::rmsnorm_per_head(&k, &p.weight("k_norm", [64]), 64, 1e-6);
    let (q, k) = both(elemwise::rope(
        &q,
        &positions,
        64,
        1_000_000.0,
        Turn::Full { interleaved: false },
        Some(&k),
        None,
    ));
    let (page, offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
    attn::kv_append(&k, Some(&v), p.cache("kv"), &page, &offset);
    elemwise::silu(&q);
}

/// The padded rule (CUDA's) holds MiMo's forms alone: Qwen's and Gemma's
/// prologues stay apart under it.
#[test]
fn the_padded_qkv_rule_folds_neither_qwens_nor_gemmas_prologue() {
    let rule = poem_compiler::fuse::rules::qkv_fused_padded();
    for (what, apart) in [
        ("qwen", trace(qwen_qkv_write)),
        ("gemma", trace(|p| qkv_write(p, 1e-6, 1e-6))),
    ] {
        let fused = fuse_rules(apart.clone(), &[&rule]);
        assert_eq!(ops(&fused), raw_ops(&apart), "{what}: no op folds");
    }
}

/// Muse Spark's form folds too: scaleless q and k norms, v as it is, and a
/// global layer's rows unturned.
#[test]
fn the_scaleless_unturned_qkv_write_folds() {
    let fused = fuse(
        trace(|p| {
            let (q, k, v) = gather::split_qkv(&p.rows("packed", 512), 256, 128);
            let q = elemwise::rmsnorm_no_scale(&q, 64, 1e-5);
            let k = elemwise::rmsnorm_no_scale(&k, 64, 1e-5);
            let (page, offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
            attn::kv_append(&k, Some(&v), p.cache("kv"), &page, &offset);
            elemwise::silu(&q);
        }),
        &["fused.qkv_fused_qknorm_rope_vnorm_write"],
    );
    assert_eq!(
        ops(&fused),
        ["fused.qkv_fused_qknorm_rope_vnorm_write", "elemwise.act"]
    );
    let slice = fused.first_cover_nodes();
    assert!(
        !slice
            .iter()
            .any(|n| matches!(n.op, poem_ir::Operation::Elemwise(poem_ir::Elemwise::Rope { .. }))),
        "unturned qkv write has no rope"
    );
}

/// MiMo's form folds too: no norms, v scaled, the first 64 entries of a
/// head turned in pairs 32 apart; its heads laid 256 wide from the packed
/// row's own widths or already so.
#[test]
fn the_unnormed_partly_turned_qkv_write_folds() {
    for padded in [false, true] {
        let fused = fuse(
            trace(|p| {
                let packed = p.rows("packed", 1024);
                let (q, k, v) = if padded {
                    gather::split_qkv_padded(&packed, [2, 1], [192, 128], 256)
                } else {
                    gather::split_qkv(&packed, 512, 256)
                };
                let v = elemwise::mul_scalar(0.707, &v);
                let positions = p.indices("positions");
                let (q, k) = both(elemwise::rope(
                    &q,
                    &positions,
                    256,
                    1e4,
                    Turn::Partial {
                        rotary_dim: 64,
                        span: 64 / 2,
                    },
                    Some(&k),
                    None,
                ));
                let (page, offset) = (p.rows("write_page", 1), p.rows("write_offset", 1));
                attn::kv_append(&k, Some(&v), p.cache("kv"), &page, &offset);
                elemwise::silu(&q);
            }),
            &["fused.qkv_fused_qknorm_rope_vnorm_write"],
        );
        assert_eq!(
            ops(&fused),
            ["fused.qkv_fused_qknorm_rope_vnorm_write", "elemwise.act"]
        );
    }
}

#[test]
fn the_qkv_write_stays_apart_when_its_norms_do_not() {
    let apart = trace(|p| qkv_write(p, 1e-6, 1e-5));
    let fused = fuse(apart.clone(), &["fused.qkv_fused_qknorm_rope_vnorm_write"]);
    assert_eq!(ops(&fused), raw_ops(&apart), "no op folds");
}

/// DeepSeek-V4's windowed attention, its pool attention (selected or whole),
/// their merge and the sinks land as one op carrying the four; the lone
/// window and sinks of a pool-less layer stay `lse_sink`'s.
#[test]
fn deepseeks_window_pool_merge_and_sinks_land_as_one_op() {
    let layer = |selected: bool, pooled: bool| {
        trace(move |p| {
            let q = p.rows("q", 64 * 512);
            let cache = p.cache("kv");
            let plan = p.value(
                "plan",
                poem_ir::Ty::Struct(poem_ir::StructKind::AttnPrefillPlan),
            );
            let (o, lse) = both(attn::prefill(
                &q,
                &plan,
                cache,
                Some(128),
                512,
                1,
                0.04,
                true,
                None,
                true,
                None,
                None,
                None,
                false,
                None,
                None,
                None,
            ));
            let (o, lse) = if pooled {
                let positions = p.indices("positions");
                let requests = p.indices("requests");
                let entries = p.cache("entries");
                let (po, plse) = if selected {
                    let selection = p.rows("selection", 512);
                    attn::pool_lse(
                        &q,
                        &positions,
                        &requests,
                        entries,
                        4,
                        64,
                        512,
                        0.04,
                        Some(&selection),
                        Some(512),
                    )
                } else {
                    attn::pool_lse(
                        &q, &positions, &requests, entries, 128, 64, 512, 0.04, None, None,
                    )
                };
                attn::merge_lse(&o, &lse, &po, &plse, 64, 512)
            } else {
                (o, lse)
            };
            let out = attn::sink(&o, &lse, &p.weight("sinks", [64]), 512);
            elemwise::silu(&out);
        })
    };
    let kernels = ["fused.pool_attention", "fused.lse_sink"];
    for selected in [true, false] {
        let fused = fuse(layer(selected, true), &kernels);
        assert_eq!(ops(&fused), ["fused.pool_attention", "elemwise.act"]);
        let slice = fused.first_cover_nodes();
        assert_eq!(slice.len(), 34);
        assert_eq!(
            (
                slice[0].op.name(),
                slice[1].op.name(),
                slice[33].op.name(),
            ),
            ("attn.prefill", "attn.pool_lse", "attn.sink")
        );
        assert!(
            matches!(slice[1].op, poem_ir::Operation::Attn(poem_ir::Attn::PoolLse { selection, .. }) if selection.is_some() == selected),
            "the pool reads a selection exactly when the layer selects"
        );
    }
    assert_eq!(
        ops(&fuse(layer(false, false), &kernels)),
        ["fused.lse_sink", "elemwise.act"]
    );
}

/// gpt-oss's sinks fold onto the log-sum-exp attention before them, decode
/// and prefill alike, carrying the attention whole; a log-sum-exp read past
/// the sink keeps the pair apart.
#[test]
fn a_sink_folds_onto_the_attention_whose_log_sum_exp_it_reads() {
    let sinked = |decode: bool, scores: bool| {
        trace(move |p| {
            let q = p.rows("q", 512);
            let cache = p.cache("kv");
            let (o, lse) = if decode {
                let plan = p.value(
                    "plan",
                    poem_ir::Ty::Struct(poem_ir::StructKind::AttnDecodePlan),
                );
                both(attn::decode(
                    &q,
                    &plan,
                    cache,
                    Some(128),
                    64,
                    0.125,
                    true,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                ))
            } else {
                let plan = p.value(
                    "plan",
                    poem_ir::Ty::Struct(poem_ir::StructKind::AttnPrefillPlan),
                );
                both(attn::prefill(
                    &q, &plan, cache, None, 64, 8, 0.125, true, None, true, None, None, None,
                    false, None, None, None,
                ))
            };
            let out = attn::sink(&o, &lse, &p.weight("sinks", [8]), 64);
            elemwise::silu(&out);
            if scores {
                elemwise::silu(&lse);
            }
        })
    };
    for decode in [true, false] {
        let fused = fuse(sinked(decode, false), &["fused.lse_sink"]);
        assert_eq!(ops(&fused), ["fused.lse_sink", "elemwise.act"]);
        let slice = fused.first_cover_nodes();
        assert_eq!(
            slice[0].op.name(),
            if decode {
                "attn.decode"
            } else {
                "attn.prefill"
            }
        );
        assert!(matches!(
            slice[1].op,
            poem_ir::Operation::Attn(poem_ir::Attn::Sink { head_dim: 64, .. })
        ));
        let apart = sinked(decode, true);
        assert_eq!(
            ops(&fuse(apart.clone(), &["fused.lse_sink"])),
            raw_ops(&apart),
            "a log-sum-exp read elsewhere keeps the pair apart"
        );
    }
}

#[test]
fn a_projection_cut_into_two_halves_lands_as_one_fused_op() {
    let t = trace(|p| {
        let (left, right) = gather::split_rows(&biased(p), 40);
        elemwise::silu(&left);
        elemwise::silu(&right);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.matmul_split_rows"])),
        ["fused.matmul_split_rows", "elemwise.act", "elemwise.act"]
    );
}

#[test]
fn qwens_attention_prologue_lands_as_one_fused_op() {
    let t = trace(|p| {
        let d = 64;
        let (q, gate) = gather::split_q_gate(&p.rows("qg", 4 * 64), d);
        let q = elemwise::rmsnorm_per_head_plus_one(&q, &p.weight("q_norm", [64]), d, 1e-6);
        let k = elemwise::rmsnorm_per_head_plus_one(
            &p.rows("k", 64),
            &p.weight("k_norm", [64]),
            d,
            1e-6,
        );
        let positions = p.indices("positions");
        let (q, k) = both(elemwise::rope(
            &q,
            &positions,
            d,
            1e6,
            Turn::Partial {
                rotary_dim: 16,
                span: 16 / 2,
            },
            Some(&k),
            None,
        ));
        let cache = p.cache("cache");
        attn::kv_append(
            &k,
            Some(&p.rows("v", 64)),
            cache,
            &p.rows("wp", 1),
            &p.rows("wo", 1),
        );
        elemwise::silu(&q);
        elemwise::silu(&gate);
    });
    let rule = rules::q_gate_norm_rope_append(rules::Intermediates::Unwritten);
    assert_eq!(
        ops(&fuse_rules(t, &[&rule])),
        [
            "fused.q_gate_norm_rope_append",
            "elemwise.act",
            "elemwise.act"
        ]
    );
}

#[test]
fn deepseeks_norm_and_tail_rotation_land_as_one_op() {
    let yarn = Some(poem_ir::ops::elemwise::Yarn {
        factor: 16.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        original_max_position: 65536,
    });
    let kernels = ["fused.norm_rope"];
    // q: a scale-free norm a 512-wide head, its tail turned.
    let q = trace(|p| {
        let positions = p.indices("positions");
        let y = elemwise::rmsnorm_no_scale(&p.rows("q", 64 * 512), 512, 1e-6);
        let q = elemwise::rope(
            &y,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn,
            },
            None,
            None,
        )
        .0;
        elemwise::silu(&q);
    });
    let fused = fuse(q, &kernels);
    assert_eq!(ops(&fused), ["fused.norm_rope", "elemwise.act"]);
    let slice = fused.first_cover_nodes();
    assert!(matches!(
        poem_ir::decode_rmsnorm_ops_prefix(slice),
        Some((
            10,
            poem_ir::RmsnormMatch {
                weight: poem_ir::NormWeight::None,
                axis: poem_ir::NormAxis::Head(512),
                ..
            }
        ))
    ));
    assert!(matches!(
        slice[10].op,
        poem_ir::Operation::Elemwise(poem_ir::Elemwise::Rope {
            turn: Turn::Last {
                interleaved: true,
                yarn: got,
                ..
            },
            ..
        }) if got == yarn
    ));
    // The kv plane: a scaled norm of a row one head wide.
    let plane = trace(|p| {
        let positions = p.indices("positions");
        let y = elemwise::rmsnorm(&p.rows("kv", 512), &p.weight("norm", [512]), 1e-6);
        let k = elemwise::rope(
            &y,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: true,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        elemwise::silu(&k);
    });
    assert_eq!(
        ops(&fuse(plane, &kernels)),
        ["fused.norm_rope", "elemwise.act"]
    );
    // A row of several heads normed whole is not a head's norm.
    let wide = trace(|p| {
        let positions = p.indices("positions");
        let y = elemwise::rmsnorm(&p.rows("kv", 1024), &p.weight("norm", [1024]), 1e-6);
        let k = elemwise::rope(
            &y,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        elemwise::silu(&k);
    });
    let wide_ops = ops(&fuse(wide, &kernels));
    assert!(!wide_ops.iter().any(|o| o == "fused.norm_rope"));
    assert_eq!(&wide_ops[wide_ops.len() - 2..], ["elemwise.rope", "elemwise.act"]);
}

#[test]
fn deepseeks_kv_plane_norm_rotation_and_write_land_as_one_op() {
    let kv = trace(|p| {
        let positions = p.indices("positions");
        let y = elemwise::rmsnorm(&p.rows("kv", 512), &p.weight("norm", [512]), 1e-6);
        let k = elemwise::rope(
            &y,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        let cache = p.cache("kv_cache");
        attn::kv_append(
            &k,
            None,
            cache,
            &p.rows("write_page", 1),
            &p.rows("write_offset", 1),
        );
    });
    assert_eq!(
        ops(&fuse(
            kv,
            &["fused.norm_rope_last_append", "fused.norm_rope"]
        )),
        ["fused.norm_rope_last_append"]
    );
}

/// A hyper-connection sublayer's pre-mix: the stream norm, the mix
/// projection, the combined gates and the RMS norm over their row land as
/// one op where the backend forms it, as the norm and projection plus the
/// gates and norm where it forms only those, and a normed row read past the
/// projection keeps the norm apart.
#[test]
fn a_hyper_connection_pre_mix_lands_as_one_op() {
    let sublayer = |escape: bool| {
        trace(move |p| {
            let streams = p.rows("streams", 4 * 64);
            let normed = elemwise::hc_rmsnorm_f32(&streams, 1e-6);
            let mixes = elemwise::hc_project(&normed, &p.weight("plane", [24, 256]), 4);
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
            let y = elemwise::rmsnorm(&x, &p.weight("norm", [64]), 1e-6);
            elemwise::silu(&y);
            elemwise::hc_fold(&y, &streams, &post, &comb);
            if escape {
                elemwise::hc_project(&normed, &p.weight("other", [4, 256]), 4);
            }
        })
    };
    let all = [
        "fused.hc_pre",
        "fused.hc_prenorm_project",
        "fused.hc_gates_norm",
        "fused.hc_rmsnorm_f32",
        "fused.hc_fold",
    ];
    assert_eq!(
        ops(&fuse(sublayer(false), &all)),
        ["fused.hc_pre", "elemwise.act", "fused.hc_fold"]
    );
    assert_eq!(
        ops(&fuse(sublayer(false), &all[1..])),
        [
            "fused.hc_prenorm_project",
            "fused.hc_gates_norm",
            "elemwise.act",
            "fused.hc_fold"
        ]
    );
    let kept = ops(&fuse(sublayer(true), &all));
    assert!(
        kept.iter().any(|s| s == "fused.hc_rmsnorm_f32")
            && kept.iter().any(|s| s == "fused.hc_gates_norm"),
        "{kept:?}"
    );
}

#[test]
fn deepseeks_compressor_lands_as_one_op() {
    let chain = |read_latent: bool| {
        trace(move |p| {
            let (bpos, breq, brope) = (p.indices("bpos"), p.indices("breq"), p.indices("brope"));
            let pages = p.cache("pages");
            let ape = p.weight("ape", [4, 1024]);
            let g = attn::pool_gather(
                &bpos,
                &breq,
                pages,
                Some(&ape),
                512,
                4,
                poem_ir::Dtype::Bf16,
            );
            let latent = elemwise::rmsnorm(&g, &p.weight("norm", [512]), 1e-6);
            if read_latent {
                elemwise::silu(&latent);
            }
            let k = elemwise::rope(
                &latent,
                &brope,
                512,
                1e4,
                Turn::Last {
                    rotary_dim: 64,
                    interleaved: true,
                    inverse: false,
                    yarn: None,
                },
                None,
                None,
            )
            .0;
            let pool = p.cache("entries");
            attn::pool_kv_append(&k, &bpos, &breq, pool, &p.rows("wp", 1), &p.rows("wo", 1));
        })
    };
    let kernels = ["fused.pool_compress", "fused.norm_rope"];
    assert_eq!(ops(&fuse(chain(false), &kernels)), ["fused.pool_compress"]);
    // A latent read past the match keeps the compressor apart.
    assert!(
        !ops(&fuse(chain(true), &kernels))
            .iter()
            .any(|s| s == "fused.pool_compress")
    );
}

#[test]
fn deepseeks_q_and_kv_plane_land_as_one_op() {
    let layer = trace(|p| {
        let positions = p.indices("positions");
        let x = p.rows("x", 64);
        let q = linear::matmul(&x, &p.weight("q_up", [64 * 512, 64]));
        let q = elemwise::rmsnorm_no_scale(&q, 512, 1e-6);
        let q = elemwise::rope(
            &q,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        let plane = linear::matmul(&x, &p.weight("kv_down", [512, 64]));
        let plane = elemwise::rmsnorm(&plane, &p.weight("kv_norm", [512]), 1e-6);
        let plane = elemwise::rope(
            &plane,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        let cache = p.cache("kv");
        attn::kv_append(&plane, None, cache, &p.rows("wp", 1), &p.rows("wo", 1));
        elemwise::silu(&q);
    });
    let kernels = [
        "fused.norm_rope_pair",
        "fused.norm_rope_last_append",
        "fused.norm_rope",
    ];
    assert_eq!(
        ops(&fuse(layer, &kernels)),
        [
            "linear.matmul",
            "linear.matmul",
            "fused.norm_rope_pair",
            "elemwise.act"
        ]
    );
}

#[test]
fn deepseeks_attention_lands_its_output_turned_back() {
    let layer = trace(|p| {
        let q = p.rows("q", 64 * 512);
        let cache = p.cache("kv");
        let plan = p.value(
            "plan",
            poem_ir::Ty::Struct(poem_ir::StructKind::AttnPrefillPlan),
        );
        let (o, lse) = both(attn::prefill(
            &q,
            &plan,
            cache,
            Some(128),
            512,
            1,
            0.04,
            true,
            None,
            true,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
        ));
        let positions = p.indices("positions");
        let requests = p.indices("requests");
        let entries = p.cache("entries");
        let (po, plse) = attn::pool_lse(
            &q, &positions, &requests, entries, 128, 64, 512, 0.04, None, None,
        );
        let (o, lse) = attn::merge_lse(&o, &lse, &po, &plse, 64, 512);
        let out = attn::sink(&o, &lse, &p.weight("sinks", [64]), 512);
        let turned = elemwise::rope(
            &out,
            &positions,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: true,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        elemwise::silu(&turned);
    });
    let fused = fuse(layer, &["fused.pool_attention"]);
    assert_eq!(ops(&fused), ["fused.pool_attention", "elemwise.act"]);
    let slice = fused.first_cover_nodes();
    assert_eq!(slice.len(), 35);
    assert!(
        matches!(
            slice[34].op,
            poem_ir::Operation::Elemwise(poem_ir::Elemwise::Rope {
                k: None,
                turn: poem_ir::Turn::Last { inverse: true, .. },
                ..
            })
        ),
        "the attention cover holds the turn"
    );
}

#[test]
fn an_index_ranking_lands_its_queries_turn() {
    let t = trace(|p| {
        let positions = p.indices("positions");
        let q = elemwise::rope(
            &p.rows("q", 64 * 128),
            &positions,
            128,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        let w = p.rows("w", 64);
        let sel = attn::index_topk(
            &q,
            Some(&w),
            p.cache("keys"),
            64,
            128,
            512,
            4,
            poem_ir::IndexScore::Pooled,
        );
        elemwise::silu(&sel);
    });
    assert_eq!(
        ops(&fuse(t, &["fused.index_topk_rope"])),
        ["fused.index_topk_rope", "elemwise.act"]
    );
}

#[test]
fn deepseeks_compressor_lands_its_state_write_too() {
    let t = trace(|p| {
        let (bpos, breq, brope) = (p.indices("bpos"), p.indices("breq"), p.indices("brope"));
        let pages = p.cache("pages");
        attn::pool_state_write(
            &p.rows("kv", 1024),
            &p.rows("score", 1024),
            pages,
            &p.rows("swp", 1),
            &p.rows("swo", 1),
            512,
            4,
        );
        let ape = p.weight("ape", [4, 1024]);
        let g = attn::pool_gather(
            &bpos,
            &breq,
            pages,
            Some(&ape),
            512,
            4,
            poem_ir::Dtype::Bf16,
        );
        let latent = elemwise::rmsnorm(&g, &p.weight("norm", [512]), 1e-6);
        let k = elemwise::rope(
            &latent,
            &brope,
            512,
            1e4,
            Turn::Last {
                rotary_dim: 64,
                interleaved: true,
                inverse: false,
                yarn: None,
            },
            None,
            None,
        )
        .0;
        let pool = p.cache("entries");
        attn::pool_kv_append(&k, &bpos, &breq, pool, &p.rows("wp", 1), &p.rows("wo", 1));
    });
    let fused = fuse(t, &["fused.pool_compress"]);
    assert_eq!(ops(&fused), ["fused.pool_compress"]);
    let slice = fused.first_cover_nodes();
    assert!(
        matches!(
            slice[0].op,
            poem_ir::Operation::Attn(poem_ir::Attn::PoolStateWrite { .. })
        ),
        "the compressor cover holds its state write"
    );
}

#[test]
fn every_rule_states_its_pattern_with_widths_it_can_hold() {
    // The patterns are recorded on first use; a split past its row (the
    // matmul-split rule's sentinel width once overflowed in debug builds and
    // wrapped in release) refuses here.
    assert!(!rules::all().is_empty());
}

#[test]
fn a_matmul_and_the_split_of_its_row_fold_into_one_op() {
    let fused = fuse(
        trace(|p| {
            let y = linear::matmul(&p.rows("act", 64), &p.weight("w", [96, 64]));
            let (left, right) = gather::split_rows(&y, 32);
            elemwise::silu(&left);
            elemwise::silu(&right);
        }),
        &["fused.matmul_split_rows"],
    );
    assert_eq!(
        ops(&fused),
        ["fused.matmul_split_rows", "elemwise.act", "elemwise.act"]
    );
}

#[test]
#[should_panic(expected = "the split is past the row")]
fn a_split_past_its_row_is_refused() {
    trace(|p| drop(gather::split_rows(&p.rows("x", 64), 96)));
}

fn mhc_mixes(p: &Pattern) -> (poem::Value, poem::Value) {
    let normed = elemwise::hc_rmsnorm_f32(&p.rows("streams", 256), 1e-6);
    let mixes = elemwise::hc_project(&normed, &p.weight("dynamic", [24, 256]), 4);
    (normed, mixes)
}

#[test]
fn an_mhc_norm_read_only_by_its_projection_folds_into_it() {
    let fused = fuse(trace(|p| drop(mhc_mixes(p))), &["fused.hc_norm_project"]);
    assert_eq!(ops(&fused), ["fused.hc_norm_project"]);
    let slice = fused.first_cover_nodes();
    assert!(matches!(
        slice.last().unwrap().op,
        poem_ir::Operation::Linear(poem_ir::Linear::Matmul { logits: false, .. })
    ));
}

#[test]
fn an_mhc_norm_read_elsewhere_stays_written() {
    let fused = fuse(
        trace(|p| {
            let (normed, _) = mhc_mixes(p);
            elemwise::silu(&normed);
        }),
        &["fused.hc_norm_project"],
    );
    assert!(
        !ops(&fused).iter().any(|s| s == "fused.hc_norm_project"),
        "normed read elsewhere must not fuse: {:?}",
        ops(&fused)
    );
    assert_eq!(ops(&fused).last().map(String::as_str), Some("elemwise.act"));
}

/// One gated-delta decode step (one key head, two value heads of 128), the
/// conv's output handed to `read` as well when it is given.
fn gdn_step(p: &Pattern, read_conv: bool) -> poem::Value {
    let qkvz = p.rows("qkvz", 6 * 128);
    let (qkv, z) = gather::split_rows(&qkvz, 4 * 128);
    let conv = ssm::causal_conv1d(
        &qkv,
        &p.weight("conv", [4 * 128, 4]),
        None,
        p.cache("conv_state"),
        4,
    );
    let gates = ssm::gdn_gates(
        &p.rows("ba", 4),
        &p.weight("dt_bias", [2]),
        &p.weight("a_log", [2]),
    );
    let y = ssm::gated_delta(&conv, &z, &gates, p.cache("state"), 1, 2, 128, 128);
    if read_conv {
        elemwise::silu(&conv);
    }
    y
}

#[test]
fn a_gated_delta_step_folds_into_one_launch() {
    let fused = fuse(
        trace(|p| {
            elemwise::silu(&gdn_step(p, false));
        }),
        &["fused.gdn_step"],
    );
    assert_eq!(ops(&fused), ["fused.gdn_step", "elemwise.act"]);
    let slice = fused.first_cover_nodes();
    assert!(matches!(
        slice[1].op,
        poem_ir::Operation::Ssm(poem_ir::Ssm::CausalConv1d { conv_width: 4, .. })
    ));
    assert!(matches!(
        slice[21].op,
        poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta {
            k_heads: 1,
            v_heads: 2,
            ..
        })
    ));
}

#[test]
fn a_gated_delta_step_whose_conv_is_read_elsewhere_stays_apart() {
    let fused = fuse(
        trace(|p| drop(gdn_step(p, true))),
        &["fused.gdn_step", "fused.gdn_gates"],
    );
    assert_eq!(
        ops(&fused),
        [
            "gather.split_rows",
            "ssm.causal_conv1d",
            "fused.gdn_gates",
            "ssm.gated_delta",
            "elemwise.act"
        ]
    );
}

/// An op's two outputs, its second asked for: a rope's queries and the
/// keys it was given, an attention's output and log-sum-exp.
fn both((q, k): (Value, Option<Value>)) -> (Value, Value) {
    (q, k.expect("an output asked for lands"))
}

const NORM_PRODUCT: &[&str] = &[
    "fused.residual_add_rmsnorm_matmul",
    "fused.residual_add_rmsnorm",
    "fused.matmul_swiglu_matmul",
];

/// Normed rows another op reads too (an adapter's correction beside the
/// projection, a second product) fold with one product and land for the
/// rest.
#[test]
fn a_residual_norm_read_elsewhere_too_folds_into_its_first_product() {
    let fused = fuse(
        trace(|p| {
            let y_out = elemwise::residual_add(&p.rows("x", 64), &p.rows("y", 64));
            let normed = elemwise::rmsnorm(&y_out, &p.weight("norm", [64]), 1e-6);
            elemwise::silu(&linear::matmul(&normed, &p.weight("a", [256, 64])));
            elemwise::silu(&linear::matmul(&normed, &p.weight("b", [256, 64])));
        }),
        NORM_PRODUCT,
    );
    let ops = ops(&fused);
    assert_eq!(
        ops.iter()
            .filter(|op| op.as_str() == "fused.residual_add_rmsnorm_matmul")
            .count(),
        1,
        "{ops:?}"
    );
    assert_eq!(
        ops.iter().filter(|op| op.as_str() == "linear.matmul").count(),
        1,
        "{ops:?}"
    );
    assert!(
        !ops.iter().any(|op| op == "fused.residual_add_rmsnorm"),
        "{ops:?}"
    );
}

/// A residual norm feeding a dense MLP folds with the whole MLP where the
/// norm-and-MLP rule runs.
#[test]
fn a_residual_norm_before_a_dense_mlp_folds_with_it() {
    let rules = [
        "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
        "fused.residual_add_rmsnorm_matmul",
        "fused.residual_add_rmsnorm",
        "fused.matmul_swiglu_matmul",
    ];
    let fused = fuse(
        trace(|p| {
            let y_out = elemwise::residual_add(&p.rows("x", 64), &p.rows("y", 64));
            let normed = elemwise::rmsnorm(&y_out, &p.weight("norm", [64]), 1e-6);
            let packed = linear::matmul(&normed, &p.weight("gate_up", [128, 64]));
            let h = linear::glu(&packed, GluAct::Swiglu, Some(64), None, None, None);
            elemwise::silu(&linear::matmul(&h, &p.weight("down", [64, 64])));
            elemwise::silu(&y_out);
        }),
        &rules,
    );
    assert_eq!(
        ops(&fused),
        [
            "fused.residual_add_rmsnorm_matmul_swiglu_matmul",
            "elemwise.act",
            "elemwise.act"
        ]
    );
}
