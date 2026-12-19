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
/// A drafted row, a quantized one and one at an e4m3 cache.
const ROWS: [&str; 3] = [
    "gpt_oss(drafter=dflash,size=20b)-dflash-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
    "gpt_oss(experts=64,size=120b)-u4g32-mxfp4-kv-bf16@table=u4g32,head=u4g32,proj=u4g32,router=u8g64,experts=mxfp4",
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
