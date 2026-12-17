//! Verifies that every composite helper in `models/lib/*.poem` anchors to its
//! expected `fused.*` cover in `kernels/<backend>/**/*.poem`, and that key catalog
//! deployments have compact covered node counts with zero uncovered composite
//! reductions/norms/gates.

use std::collections::BTreeMap;

use poem_compiler::catalog;
use poem_compiler::fuse::select::annotate_specs;
use poem_compiler::kernels;
use poem_ir::{Operands, Operation, Platform, Trace};

const LIBS: [(&str, &str); 6] = [
    (
        "//lib/norm.poem",
        include_str!("../../../../models/lib/norm.poem"),
    ),
    (
        "//lib/elemwise.poem",
        include_str!("../../../../models/lib/elemwise.poem"),
    ),
    (
        "//lib/mlp.poem",
        include_str!("../../../../models/lib/mlp.poem"),
    ),
    (
        "//lib/ssm.poem",
        include_str!("../../../../models/lib/ssm.poem"),
    ),
    (
        "//lib/attn.poem",
        include_str!("../../../../models/lib/attn.poem"),
    ),
    (
        "//lib/hyper.poem",
        include_str!("../../../../models/lib/hyper.poem"),
    ),
];

fn top_level_cover_symbols(trace: &Trace) -> Vec<(String, u32, u32)> {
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
                .and_then(|cand| cand.call.as_ref().map(|b| b.symbol.clone()))
                .unwrap_or_default();
            out.push((sym, cover.span.start, cover.span.end));
            at = cover.span.end.max(at + 1);
        } else {
            at += 1;
        }
    }
    out
}

fn effective_op_count(trace: &Trace) -> usize {
    let mut count = 0usize;
    let mut at = 0u32;
    let len = trace.nodes.len() as u32;
    while at < len {
        if let Some(cover) = trace.covers.iter().find(|c| {
            c.span.start == at
                && !trace.covers.iter().any(|o| {
                    o.span != c.span && o.span.start <= c.span.start && c.span.end <= o.span.end
                })
        }) {
            count += 1;
            at = cover.span.end.max(at + 1);
        } else {
            count += 1;
            at += 1;
        }
    }
    count
}

#[test]
fn every_models_lib_composite_helper_is_anchored_by_its_cover() {
    let snippet = r#"
load("//lib/norm.poem", "l2_clip", "rmsnorm", "rmsnorm_plus_one", "rmsnorm_per_head", "rmsnorm_per_head_plus_one", "rmsnorm_no_scale", "rmsnorm_grouped_plus_one", "rmsnorm_gated", "layernorm", "layernorm_no_scale", "standardize", "norm_gate")
load("//lib/elemwise.poem", "message_mix", "residual_add", "gated_residual_add", "add_bias", "clamp", "clamp_learned", "snake", "gate_sigmoid_mul", "gate_sigmoid_mul_heads", "ple_gate", "modulate", "hadamard_plain", "hadamard_signed")
load("//lib/mlp.poem", "glu", "gating", "relu2", "moe_bias_sum", "moe_sigmoid_gate_add")
load("//lib/ssm.poem", "gdn_gates")
load("//lib/attn.poem", "logit_softcap", "merge_lse", "mla_latents", "mla_latents_rope", "index_rope", "index_layernorm_rope")
load("//lib/hyper.poem", "hc_rmsnorm_f32", "hc_gates", "hc_collapse", "hc_fold", "hc_mix", "hc_inject")

def _case(name, expected_sym, build):
    pattern_def(
        symbol = name + "::" + expected_sym,
        patterns = [build],
        ins = [],
        outs = ["out"],
        attrs = [],
        priority = 1,
    )

_case("rmsnorm", "fused.rmsnorm", lambda p: p.export("out", rmsnorm(p.rows("x", 128), p.weight("w", [128]), 1e-6)))
_case("rmsnorm_plus_one", "fused.rmsnorm", lambda p: p.export("out", rmsnorm_plus_one(p.rows("x", 128), p.weight("w", [128]), 1e-6)))
_case("rmsnorm_per_head", "fused.rmsnorm", lambda p: p.export("out", rmsnorm_per_head(p.rows("x", 256), p.weight("w", [64]), 64, 1e-6)))
_case("rmsnorm_per_head_plus_one", "fused.rmsnorm", lambda p: p.export("out", rmsnorm_per_head_plus_one(p.rows("x", 256), p.weight("w", [64]), 64, 1e-6)))
_case("rmsnorm_no_scale", "fused.rmsnorm", lambda p: p.export("out", rmsnorm_no_scale(p.rows("x", 256), 64, 1e-6)))
_case("rmsnorm_grouped_plus_one", "fused.rmsnorm", lambda p: p.export("out", rmsnorm_grouped_plus_one(p.rows("x", 256), p.weight("w", [256]), 64, 1e-6)))
_case("rmsnorm_gated_silu", "fused.rmsnorm_gated", lambda p: p.export("out", rmsnorm_gated(p.tensor("x", ["tokens", 256], dtype.f32), p.rows("g", 256), p.weight("w", [64], dtype.f32), 64, 1e-6, "silu")))
_case("rmsnorm_gated_sigmoid", "fused.rmsnorm_gated", lambda p: p.export("out", rmsnorm_gated(p.tensor("x", ["tokens", 256], dtype.f32), p.rows("g", 256), p.weight("w", [64], dtype.f32), 64, 1e-6, "sigmoid")))
_case("layernorm", "fused.layernorm", lambda p: p.export("out", layernorm(p.rows("x", 128), p.weight("w", [128]), p.weight("b", [128]), 1e-5)))
_case("layernorm_no_scale", "fused.layernorm", lambda p: p.export("out", layernorm_no_scale(p.rows("x", 128), 1e-5)))
_case("standardize", "fused.standardize", lambda p: p.export("out", standardize(p.rows("x", 128), p.weight("b", [128]), p.weight("s", [128]))))
_case("norm_gate", "fused.norm_gate", lambda p: p.export("out", norm_gate(p.rows("x", 128), p.weight("s", [128]), p.rows("r", 128), p.weight("g", [128]), 1e-6, 1.0)))

_case("l2_clip_scaled", "fused.l2_clip", lambda p: p.export("out", l2_clip(p.rows("x", 256), 64, 22.6, scale = p.weight("s", [256]))))
_case("l2_clip", "fused.l2_clip", lambda p: p.export("out", l2_clip(p.rows("x", 256), 16, 8.0)))
_case("message_mix", "fused.message_mix", lambda p: p.export("out", message_mix(p.rows("h", 128), p.rows("m", 128), p.rows("f", 128), p.rows("g", 128))))
_case("residual_add", "fused.residual_add", lambda p: p.export("out", residual_add(p.rows("x", 128), p.rows("y", 128))))
_case("gated_residual_add", "fused.residual_add", lambda p: p.export("out", gated_residual_add(p.rows("x", 128), p.rows("g", 128), p.rows("y", 128), p.indices("lane"))))
_case("add_bias", "fused.add_bias", lambda p: p.export("out", add_bias(p.weight("b", [128]), p.rows("x", 128))))
_case("clamp", "fused.clamp", lambda p: p.export("out", clamp(p.rows("x", 128), -5.0, 5.0)))
_case("clamp_learned", "fused.clamp", lambda p: p.export("out", clamp_learned(p.rows("x", 128), p.weight("lo", [128]), p.weight("hi", [128]))))
_case("snake", "fused.snake", lambda p: p.export("out", snake(p.rows("x", 128), p.weight("a", [128], dtype.f32), p.weight("b", [128], dtype.f32))))
_case("gate_sigmoid_mul", "fused.gate_sigmoid_mul", lambda p: p.export("out", gate_sigmoid_mul(p.rows("x", 128), p.rows("g", 128))))
_case("gate_sigmoid_mul_heads", "fused.gate_sigmoid_mul", lambda p: p.export("out", gate_sigmoid_mul_heads(p.rows("x", 256), p.rows("g", 4), 64, 1.0)))
_case("ple_gate", "fused.ple_gate", lambda p: p.export("out", ple_gate(p.rows("k", 256), p.rows("q", 256), p.rows("v", 256), 4)))
_case("modulate_scale", "fused.modulate", lambda p: p.export("out", modulate(p.rows("x", 128), p.rows("m", 128), p.indices("lane"), "scale")))
_case("modulate_scale_shift", "fused.modulate", lambda p: p.export("out", modulate(p.rows("x", 128), p.rows("m", 256), p.indices("lane"), "scale_shift")))
_case("hadamard_plain", "fused.hadamard", lambda p: p.export("out", hadamard_plain(p.rows("x", 128), 64)))
_case("hadamard_signed", "fused.hadamard", lambda p: p.export("out", hadamard_signed(p.rows("x", 128), 64, p.weight("s", [128]))))

_case("glu_swiglu_packed", "fused.glu", lambda p: p.export("out", glu(p.rows("x", 256), gating.swiglu(), 128)))
_case("glu_swiglu_sep", "fused.glu", lambda p: p.export("out", glu(p.rows("g", 128), gating.swiglu(), up = p.rows("u", 128))))
_case("glu_geglu_tanh_packed", "fused.glu", lambda p: p.export("out", glu(p.rows("x", 256), gating.geglu_tanh(), 128)))
_case("glu_geglu_tanh_sep", "fused.glu", lambda p: p.export("out", glu(p.rows("g", 128), gating.geglu_tanh(), up = p.rows("u", 128))))
_case("glu_swiglu_alpha_limit", "fused.glu", lambda p: p.export("out", glu(p.rows("x", 256), gating.swiglu_alpha(1.702), 128, limit = 7.0)))
_case("glu_situ_cap", "fused.glu", lambda p: p.export("out", glu(p.rows("x", 256), gating.situ(2.0, up_cap = 10.0), 128)))
_case("relu2", "fused.relu2", lambda p: p.export("out", relu2(p.rows("x", 128))))
_case("moe_bias_sum", "fused.moe_bias_sum", lambda p: p.export("out", moe_bias_sum(p.rows("x", 128), p.weight("b", [8, 128]), p.tensor("r", ["tokens", 2], dtype.i32), p.tensor("w", ["tokens", 2], dtype.f32))))
_case("moe_sigmoid_gate_add", "fused.moe_sigmoid_gate_add", lambda p: p.export("out", moe_sigmoid_gate_add(p.rows("r", 128), p.rows("s", 128), p.rows("g", 1))))

_case("gdn_gates", "fused.gdn_gates", lambda p: p.export("out", gdn_gates(p.rows("ba", 32), p.weight("dt", [16]), p.weight("alog", [16], dtype.f32))))

_case("logit_softcap", "fused.softcap", lambda p: p.export("out", logit_softcap(p.rows("x", 128), 30.0)))
_case("merge_lse", "fused.merge_lse", lambda p: p.export("out", merge_lse(p.rows("o1", 256), p.tensor("l1", ["tokens", 4], dtype.f32), p.rows("o2", 256), p.tensor("l2", ["tokens", 4], dtype.f32), 4, 64)[0]))
_case("mla_latents", "fused.mla_latents", lambda p: p.export("out", mla_latents(p.rows("kv", 576), p.weight("w", [512]), 1e-6, 512)[0]))
_case("mla_latents_rope", "fused.mla_latents_rope", lambda p: p.export("out", mla_latents_rope(p.rows("kv", 576), p.indices("pos"), p.weight("w", [512]), 1e-6, 512, 64, 10000.0)[0]))
_case("index_rope", "fused.index_rope", lambda p: p.export("out", index_rope(p.rows("q", 256), p.indices("pos"), 4, 64, 64, 10000.0)))
_case("index_layernorm_rope", "fused.index_layernorm_rope", lambda p: p.export("out", index_layernorm_rope(p.rows("k", 64), p.indices("pos"), p.weight("w", [64]), 1e-5, p.weight("b", [64]), 64, 10000.0)))

_case("hc_rmsnorm_f32", "fused.hc_rmsnorm_f32", lambda p: p.export("out", hc_rmsnorm_f32(p.rows("s", 512), 1e-6)))
_case("hc_gates", "fused.hc_gates", lambda p: p.export("out", hc_gates(p.tensor("m", ["tokens", 24], dtype.f32), p.rows("s", 512), p.weight("sc", [3]), p.weight("ba", [24]), 4, 1e-6, 2.0, 20)[0]))
_case("hc_collapse", "fused.hc_collapse", lambda p: p.export("out", hc_collapse(p.tensor("m", ["tokens", 4], dtype.f32), p.rows("s", 512), p.weight("sc", [1]), p.weight("ba", [4]), 4, 1e-6)))
_case("hc_fold", "fused.hc_fold", lambda p: p.export("out", hc_fold(p.rows("x", 128), p.rows("s", 512), p.rows("pm", 4), p.rows("cm", 16))))
_case("hc_mix", "fused.hc_mix", lambda p: p.export("out", hc_mix(p.rows("g", 512), p.rows("n", 512), 4)))
_case("hc_inject", "fused.hc_inject", lambda p: p.export("out", hc_inject(p.rows("o", 128), p.rows("g", 4), 4, p.rows("h", 512))))
"#;

    let cases = poem::star::pattern::eval_pattern_source("lib_helper_cases.poem", snippet, &LIBS)
        .expect("trace all models/lib helpers");
    let catalog = kernels::all_catalog();

    let mut failures = Vec::new();
    for spec in &cases {
        let (helper_name, expected_sym) = spec
            .symbol
            .split_once("::")
            .expect("case symbol formatted as name::expected");
        let raw_trace = spec.alts[0].trace.clone();
        let raw_len = raw_trace.nodes.len() as u32;
        assert!(raw_len > 0, "helper `{helper_name}` emitted 0 nodes");
        let covered = annotate_specs(raw_trace, &catalog, &BTreeMap::new());
        let top = top_level_cover_symbols(&covered);
        let matched = top
            .iter()
            .any(|(sym, start, end)| sym == expected_sym && *start == 0 && *end == raw_len);
        if !matched {
            failures.push(format!(
                "`{helper_name}` expected single full cover `{expected_sym}` over 0..{raw_len}, got {top:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "uncovered models/lib helpers:\n{}",
        failures.join("\n")
    );
}

#[test]
fn catalog_deployments_have_zero_uncovered_composite_subgraphs() {
    use poem_compiler::fuse::{cover, select};
    use poem_ir::{KernelStage, MropeForm, Turn};

    let catalog = kernels::builtin_catalog("cuda");
    let run_full_cuda_pipeline = |raw: Trace| -> Trace {
        let locked = BTreeMap::new();
        let t =
            select::annotate_specs_where(raw, &catalog, |s| s.stage == KernelStage::Pre, &locked);
        let (t, _) = cover::annotate_anchors(t, &|_, _, _| true);
        let t = select::annotate_specs_where(
            t,
            &catalog,
            |s| s.stage == KernelStage::PostAnchor && s.unconditional,
            &locked,
        );
        let (t, _) = cover::annotate_chains(t, &|region, _, _| {
            region.width > 0 && region.width <= 8192 && region.width.is_multiple_of(8)
        });
        select::annotate_specs_where(
            t,
            &catalog,
            |s| s.stage == KernelStage::PostChain && s.unconditional,
            &locked,
        )
    };

    // Key catalog deployments: verify tight effective covered op count after
    // the full CUDA cover pipeline (Pre -> SynthAnchored -> PostAnchor ->
    // SynthRegion -> PostChain) matching `main`'s op census, plus zero
    // uncovered composite reductions.
    // Qwen3-0.6B: CUDA's `fused.qkv_fused_qknorm_rope_vnorm_write` is stage
    // `pre`, so it covers the 25 ops after the QKV product and the product
    // stays its own GEMM launch (28 plain `linear.matmul`, not composites),
    // where a `post_anchor` form let the anchored region take the product in.
    let targets: [(&str, usize); 6] = [
        ("qwen3(size=0p6b)-bf16-kv-bf16", 290),
        ("qwen35(size=d0p8b)-bf16-kv-bf16", 378),
        (
            "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16",
            550,
        ),
        ("qwen35(size=d9b)-bf16-kv-bf16", 400),
        ("gemma4(size=e2b)-bf16-kv-bf16", 500),
        (
            "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
            450,
        ),
    ];
    for (dep_id, max_effective_ops) in targets {
        let raw = poem_compiler::testing::deployment(dep_id).trace(Platform::Cuda);
        let covered = run_full_cuda_pipeline(raw);
        let owner = poem_ir::cover::cover_of_node(&covered.covers, covered.nodes.len());

        let mut uncovered_reduces = Vec::new();
        for (idx, node) in covered.nodes.iter().enumerate() {
            if owner[idx].is_none()
                && matches!(
                    node.op,
                    Operation::Elemwise(poem_ir::Elemwise::Reduce { .. })
                )
            {
                uncovered_reduces.push((idx, node.op.name()));
            }
        }
        assert!(
            uncovered_reduces.is_empty(),
            "`{dep_id}` has {} uncovered Reduce ops (missing norm/composite cover): {:?}",
            uncovered_reduces.len(),
            &uncovered_reduces[..uncovered_reduces.len().min(8)]
        );

        let eff = effective_op_count(&covered);
        if eff > max_effective_ops {
            let mut hist: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, node) in covered.nodes.iter().enumerate() {
                if owner[idx].is_none() {
                    *hist.entry(node.op.name()).or_insert(0) += 1;
                }
            }
            panic!(
                "`{dep_id}` effective covered op count {eff} exceeds ceiling {max_effective_ops} (raw={}), uncovered={hist:?}",
                covered.nodes.len()
            );
        }

        // Interleaved M-RoPE in Qwen3.5 decoder layers must anchor into
        // `SynthAnchored` alongside QK-norm + KV-append (zero uncovered
        // interleaved M-RoPE nodes left outside covers).
        if dep_id == "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16" {
            let uncovered_mrope: Vec<usize> = covered
                .nodes
                .iter()
                .enumerate()
                .filter(|(idx, node)| {
                    owner[*idx].is_none()
                        && matches!(
                            node.op,
                            Operation::Elemwise(poem_ir::Elemwise::Rope {
                                turn: Turn::Mrope {
                                    form: MropeForm::Interleaved,
                                    ..
                                },
                                ..
                            })
                        )
                })
                .map(|(idx, _)| idx)
                .collect();
            assert!(
                uncovered_mrope.is_empty(),
                "`{dep_id}` left {} interleaved M-RoPE nodes outside SynthAnchored covers: {uncovered_mrope:?}",
                uncovered_mrope.len()
            );
        }
    }

    // Additional diverse catalog architectures (dense, MoE, hybrid SSM, vision,
    // audio, video, KDA) verified for zero uncovered Reduce ops after the full
    // CUDA cover pipeline.
    let extra_families = [
        "dots3_note(experts=16,layers=6)-bf16-kv-bf16",
        "qwen3-asr-0.6b-bf16-kv-bf16",
        "qwen3-tts-0.6b-bf16-kv-bf16",
        "wan2(size=mini_nano)-bf16-kv-bf16",
        "kimik3-tiny-bf16-mxfp4-kv-bf16",
    ];
    let mut catalog_failures = Vec::new();
    for dep_id in extra_families {
        let Some(dep) = catalog::deployment(dep_id) else {
            continue;
        };
        let raw = dep.trace(Platform::Cuda);
        let covered = run_full_cuda_pipeline(raw);
        let owner = poem_ir::cover::cover_of_node(&covered.covers, covered.nodes.len());
        let uncovered_reduces = covered
            .nodes
            .iter()
            .enumerate()
            .filter(|(idx, node)| {
                owner[*idx].is_none()
                    && matches!(
                        node.op,
                        Operation::Elemwise(poem_ir::Elemwise::Reduce { .. })
                    )
            })
            .count();
        if uncovered_reduces > 0 {
            catalog_failures.push(format!(
                "`{}` ({}) has {} uncovered Reduce ops",
                dep.name, dep.model.id, uncovered_reduces
            ));
        }
    }
    assert!(
        catalog_failures.is_empty(),
        "catalog models with uncovered Reduce ops:\n{}",
        catalog_failures.join("\n")
    );
}
