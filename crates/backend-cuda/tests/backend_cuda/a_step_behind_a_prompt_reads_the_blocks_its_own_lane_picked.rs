//! A MiniMax-M3 miniature whose attention reads the key blocks its indexer
//! picked (every one here, so no rounding turns a pick): a lane's step fired
//! beside another's prompt, whose rows lie ahead of it in the fire, answers
//! as the step fired alone.

use poem::Dtype;

use crate::common::miniature::{self, drift};

const ENTRY: &str = "minimax_m3(dense_inter=1024,dense_layers=1,experts=16,hidden=1024,\
                     index_block=4,index_top_k=40,inter=256,layers=4,q_heads=8,\
                     shared_inter=256,size=m3,top_k=16,vocab=2048).poem";

#[test]
fn a_step_behind_a_prompt_reads_the_blocks_its_own_lane_picked() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "minimax_m3.poem",
        ENTRY,
        &[],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let (mut shell, _scratch) = miniature::load(&trace, "minimax-m3-beside", 3);
    let a: Vec<u32> = (0..97).map(|t| (t * 7 + 3) % 1000).collect();
    let b: Vec<u32> = (0..30).map(|t| (t * 11 + 5) % 1000).collect();
    for slot in 0..3 {
        shell.open(slot).expect("the slot opens");
    }
    for slot in [0, 2] {
        miniature::fire(&mut shell, &trace, &[(slot, &a[..96])]);
    }
    let beside = miniature::fire(&mut shell, &trace, &[(0, &a[96..]), (1, &b)]);
    let alone = miniature::fire(&mut shell, &trace, &[(2, &a[96..])]);
    let d = drift(&beside[0], &alone[0]);
    assert!(
        d <= 0.05,
        "beside a prompt the step answers {d} away from alone"
    );
}
