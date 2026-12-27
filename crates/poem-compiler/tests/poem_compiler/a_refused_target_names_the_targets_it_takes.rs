//! A target a program refuses is refused with the targets it takes: Moonshine
//! tiny's encoder contracts over 288, no whole number of u4g64's 64-code
//! groups, so its u4g64 target names bf16 among those that pass, as the
//! import does.

use poem::Dtype;
use poem_compiler::catalog::{one_rank, target};

const ENTRY: &str = "moonshine(size=tiny)";

#[test]
fn a_refused_target_names_the_targets_it_takes() {
    let why = target(ENTRY, one_rank(Dtype::U4g64, Dtype::Bf16))
        .err()
        .unwrap_or_else(|| panic!("{ENTRY} is offered a u4g64 target"));
    assert!(
        why.0.contains("contracts over 288"),
        "the refusal names the weight of no whole groups: {}",
        why.0
    );
    let (_, taken) = why
        .0
        .split_once("; it takes ")
        .unwrap_or_else(|| panic!("the refusal names no target it takes: {}", why.0));
    assert!(
        taken.split(", ").any(|word| word == "bf16"),
        "bf16 is among the targets it takes: {}",
        why.0
    );
    for not in ["u4g64", "i64"] {
        assert!(
            !taken.split(", ").any(|word| word == not),
            "{not} is not among the targets it takes: {}",
            why.0
        );
    }
    target(ENTRY, one_rank(Dtype::Bf16, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{ENTRY} at bf16, which it names: {}", why.0));
}
