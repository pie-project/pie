//! The MoE micro served by one rank and by `N` simulated tensor-parallel
//! ranks that cut each routed bank by its experts: each rank holds an even
//! block of whole experts, makes the rows routed to them and zeros for the
//! rest, carries them through the gated unit unreduced, and sums its rows
//! with the others' once after the combine. Every rank's logits are the
//! ones one rank answers, at 2, 4 and 8 ranks, through a prefill and the
//! decode after it.

use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_compiler::shard::infer::Experts;

use crate::ranks::{answers, steps, widened};

#[test]
fn experts_cut_by_their_experts_answer_what_one_rank_answers() {
    let whole = crate::qwen35_micro::trace();
    let one = project_all_stages(&whole, &MeshPlan::new(1, 1, 1))
        .expect("one rank projects")
        .remove(0)
        .trace;
    let want = steps(&widened(one), None);
    for logits in &want {
        assert!(!logits.is_empty(), "one rank reads out its logits");
        assert!(logits.iter().all(|v| v.is_finite()), "one rank's logits");
    }
    for ranks in [2u32, 4, 8] {
        let mesh = MeshPlan::new(1, ranks, 1).with_experts_per_stage(vec![Experts::Cut]);
        let split = project_all_stages(&whole, &mesh)
            .unwrap_or_else(|why| panic!("the micro splits {ranks} ways: {why}"))
            .remove(0)
            .trace;
        assert!(
            poem_compiler::shard::infer::uncut_banks(&split).is_empty(),
            "{ranks} ranks: every routed bank is cut by its experts"
        );
        answers(&widened(split), ranks as usize, &want);
    }
}
