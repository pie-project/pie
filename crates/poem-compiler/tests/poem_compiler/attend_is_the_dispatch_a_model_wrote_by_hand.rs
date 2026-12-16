//! `attend` records what a model's hand-written dispatch did: the same plans
//! over the same lanes, the same kernels on the same rows. A model that calls
//! it traces to the same computation.

use poem_ir::{Platform, canon};

use crate::equivalence::family::edited_files;

/// The library's attention as it was written before `attend`: its plan made
/// by hand over every lane, its kernel and its score capture called by
/// name.
const ATTEND: &str = "        o = attend(q, inputs, s.kv, q_heads, kv_heads, head_dim, sm_scale, mask = True, scores = scores)\n";
const BY_HAND: &str = "        pages = inputs.kv(s.kv)
        plan = ops.attn.plan(inputs, q_heads, kv_heads, head_dim, None)
        o = ops.attn.paged(q, plan, pages, None, head_dim, kv_heads, sm_scale, mask = inputs.whole_mask(), causal = True)
        if scores:
            ops.attn.capture_scores(q, inputs, s.kv, q_heads, kv_heads, head_dim, sm_scale, 32)
";

#[test]
fn attend_is_the_dispatch_a_model_wrote_by_hand() {
    for (entry, target) in [
        ("llama31_8b.poem", "llama31_8b"),
        ("llama33_70b_mini_l4.poem", "llama33_70b_mini_l4"),
    ] {
        for kv in ["bf16", "e4m3"] {
            let name = format!("{target}-bf16-kv-{kv}");
            let d = poem_compiler::testing::deployment(&name);
            let stock = d
                .recorded(Platform::Cuda)
                .unwrap_or_else(|why| panic!("{name}: {}", why.0));
            let by_hand = edited_files(entry, &[("lib/nn.poem", ATTEND, BY_HAND)])
                .unwrap_or_else(|why| panic!("{why}"))
                .trace(
                    &d.name,
                    Platform::Cuda,
                    &d.program().expect("a program").knobs,
                )
                .unwrap_or_else(|why| panic!("{name}: {why:#}"));
            assert_eq!(canon::difference(&by_hand, &stock), None, "{name}");
        }
    }
}
