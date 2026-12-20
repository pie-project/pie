//! A model whose attention reads relative positions (`attn.rel_pos`) is refused at load, by
//! the op's name: no lowering runs it, and no plain attention stands in for it.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::Budget;

struct RelPos;

impl ForwardHybrid for RelPos {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Voxel, 64, None);
        let o = poem::ops::attn::rel_pos(
            &x,
            &x,
            &x,
            &grid,
            &Weight::sym("rel_k", [64, 64], Dtype::Bf16),
            &Weight::sym("bias_u", [2, 32], Dtype::F32),
            &Weight::sym("bias_v", [2, 32], Dtype::F32),
            0.125,
            None,
            None,
            None,
        )
        .unwrap();
        poem::output("o", &o, Some(&grid));
    }
}

#[test]
fn a_relative_position_attention_is_refused_at_load() {
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let refused = Shell::load_dry(
        Boot {
            trace: trace_hybrid("rel-pos", &RelPos, Platform::Xla),
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget::new(4, 16),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 4,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        None,
        false,
    );
    let why = refused.expect_err("the load is refused").to_string();
    assert!(why.contains("attn.rel_pos"), "{why}");
}
