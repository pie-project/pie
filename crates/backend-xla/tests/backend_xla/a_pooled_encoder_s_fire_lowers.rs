//! A fire of a program that pools each lane's rows to one (ESM-2's masked
//! share) lowers whole, its two groups seated in turn. Over a dry device:
//! the fire is traced through the packing's seat bounds, and none is run.

use backend_xla::{Lane, Seated};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;

#[test]
fn a_pooled_encoder_s_fire_lowers() {
    let trace = poem_compiler::catalog::trace_of(
        "esm2(layers=1,size=t12_35m)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Xla,
    );
    let word = trace.facts.word(&Request::new(3, false));
    let mut shell = crate::common::dry(trace, Budget::new(4, 16), None, |boot| {
        boot.context = 64;
        boot.kv_budget = Some(1 << 26);
    })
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
