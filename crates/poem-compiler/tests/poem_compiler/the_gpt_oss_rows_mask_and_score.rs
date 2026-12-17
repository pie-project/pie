use poem::{Attn, Operation, Platform};

const PLATFORMS: [Platform; 4] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Wgpu,
    Platform::Vulkan,
];

fn count(trace: &poem::Trace, wanted: impl Fn(&Operation) -> bool) -> usize {
    trace.nodes.iter().filter(|node| wanted(&node.op)).count()
}

// A gpt-oss attention layer folds its sink into every arm, so each arm
// writes the log-sum-exp the sink reads. A lane's mask is data its arm
// reads, never a kind of lane (`Attn::Decode`'s and `Attn::Prefill`'s
// `mask`): every layer has two sunk arms, decode and prefill, and both read
// the fire's masks, a lane stating none reading every key in the same body.
// The full-attention layers (the odd ones) capture their prefill scores for
// the eviction programs, each adding into the row the layer before filled,
// and the trace reads that row out once (`attn.scores`, `attn.scores.pages`).
/// Every size's targets, as its release and its quantizations store it.
const ROWS: [&str; 11] = [
    "gpt_oss(drafter=dflash,size=20b)-dflash-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
    "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
    "gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
    "gpt_oss(size=20b)-bf16-mxfp4-kv-e4m3@experts=mxfp4",
    "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
    "gpt_oss(experts=16,layers=5,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4",
    "gpt_oss(experts=64,size=120b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
    "gpt_oss(experts=64,size=120b)-u4g32-mxfp4-kv-bf16@table=u4g32,head=u4g32,proj=u4g32,router=u8g64,experts=mxfp4",
    "gpt_oss(size=120b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
    "gpt_oss(size=120b)-u4g32-mxfp4-kv-bf16@table=u4g32,head=u4g32,proj=u4g32,router=u8g64,experts=mxfp4",
    "gpt_oss(size=120b)-bf16-mxfp4-kv-e4m3@experts=mxfp4",
];

#[test]
fn every_gpt_oss_row_declares_a_masked_arm_and_exports_its_scores() {
    for row in ROWS.map(poem_compiler::testing::deployment) {
        for platform in PLATFORMS {
            let trace = row.trace(platform);
            let sinks = (0..trace.nodes.len())
                .filter(|&i| poem_ir::decode_sink_prefix(&trace.nodes[i..]).is_some())
                .count();
            let paged = count(&trace, |op| {
                matches!(
                    op,
                    Operation::Attn(Attn::Paged {
                        mask: Some(_),
                        selection: None,
                        bias: None,
                        lse: Some(_),
                        ..
                    })
                )
            });
            assert!(
                paged > 0 && sinks == paged,
                "{} on {platform:?}: {paged} paged arm(s) reading the masks with their \
                 log-sum-exp, against {sinks} sink(s)",
                row.name
            );
            let captures = count(&trace, |op| {
                matches!(op, Operation::Attn(Attn::ScoreCapture { .. }))
            });
            assert_eq!(
                captures,
                paged / 2,
                "{} on {platform:?}: {captures} score capture(s) for {paged} layer(s); \
                 every full-attention layer (the odd ones) adds its scores to the row",
                row.name
            );
            for name in ["attn.scores", "attn.scores.pages"] {
                let read = trace.outputs.iter().filter(|s| s.name == name).count();
                assert_eq!(
                    read, 1,
                    "{} on {platform:?}: the summed row is read out once as `{name}`",
                    row.name
                );
            }
        }
    }
}

#[test]
fn gpt_oss_20b_forms_48_of_48_fused_lse_sink_covers_after_regime_desugar() {
    let dep = poem_compiler::testing::deployment(
        "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
    );
    let mut raw = dep.trace(Platform::Cuda);
    let _ = poem_compiler::regime::desugar_with_defaults(&mut raw, &[]).expect("desugar");
    let catalog = poem_compiler::kernels::builtin_catalog("cuda");
    let locked = std::collections::BTreeMap::new();
    let t = poem_compiler::fuse::select::annotate_specs_where(
        raw,
        &catalog,
        |s| s.stage == poem_ir::KernelStage::Pre,
        &locked,
    );
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for c in &t.covers {
        for r in &c.candidates {
            if let Some(b) = &r.call {
                *counts.entry(b.symbol.clone()).or_default() += 1;
            }
        }
    }
    let lse_sink = *counts.get("fused.lse_sink").unwrap_or(&0);
    let moe_experts = *counts.get("fused.moe_experts").unwrap_or(&0);
    let moe_select_glu = *counts.get("fused.moe_select_glu").unwrap_or(&0);
    assert_eq!(
        lse_sink, 48,
        "every decode + prefill attention arm (24 layers x 2) must fuse into fused.lse_sink; counts={counts:?}"
    );
    assert_eq!(
        moe_experts, 24,
        "every MoE layer (24) must form fused.moe_experts; counts={counts:?}"
    );
    assert_eq!(
        moe_select_glu, 24,
        "every MoE layer (24) must form laminar child fused.moe_select_glu; counts={counts:?}"
    );
}
