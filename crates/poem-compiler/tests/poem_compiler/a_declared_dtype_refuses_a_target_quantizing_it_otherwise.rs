//! A weight a program declares at a quantized dtype is held at it: Qwen 3.5
//! at `trunk_dtype=u4g64` declares its trunk's projections so. A target that would
//! quantize them otherwise (u4g32) is refused, naming the weight and both
//! dtypes; the declared dtype's own target, and a compute dtype's, are not.

use poem::Dtype;
use poem_compiler::catalog::{one_rank, target};

const ENTRY: &str = "qwen35(layers=4,size=d0p8b,trunk_dtype=u4g64)";

#[test]
fn a_declared_dtype_refuses_a_target_quantizing_it_otherwise() {
    let why = target(ENTRY, one_rank(Dtype::U4g32, Dtype::Bf16))
        .err()
        .unwrap_or_else(|| panic!("{ENTRY} is offered a u4g32 target"));
    assert!(
        why.0.contains("is declared at U4g64") && why.0.contains("at U4g32"),
        "the refusal names the weight and both dtypes: {}",
        why.0
    );
    for held in [Dtype::U4g64, Dtype::Bf16] {
        target(ENTRY, one_rank(held, Dtype::Bf16))
            .unwrap_or_else(|why| panic!("{ENTRY} at {held:?}: {}", why.0));
    }
}
