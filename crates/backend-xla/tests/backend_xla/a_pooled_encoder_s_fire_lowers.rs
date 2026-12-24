//! A fire of a program that pools each lane's rows to one (ESM-2's masked
//! share) lowers whole, its two groups seated in turn. Over a dry device:
//! the fire is traced through the packing's seat bounds, and none is run.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;

#[test]
fn a_pooled_encoder_s_fire_lowers() {
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let trace = poem_compiler::catalog::trace_of(
        "esm2(layers=1,size=t12_35m)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Xla,
    );
    let word = trace.facts.word(&Request::new(3, false));
    let mut shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget::new(4, 16),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 4,
            kv_budget: Some(1 << 26),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        None,
        false,
    )
    .expect("the dry shell loads");
    let tokens = [0, 32, 2];
    let lanes = [0, 1, 0].into_iter().zip(0..).map(|(group, slot)| Seated {
        group: Some(group),
        ..Seated::of(Lane {
            slot,
            word,
            tokens: &tokens,
        })
    });
    shell
        .fire_seated(&lanes.collect::<Vec<_>>())
        .expect("the fire lowers");
}
