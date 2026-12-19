//! An output pooled from each lane's first row or mean is computed over all of the
//! lane's rows, which a piece of a cut pass would not hold: its declaration asks the
//! lane's last fire to hold every row, so the runtime never cuts the pass. A pool of
//! each lane's last row asks no more than its last row: a causal model's last piece
//! holds it, its context in the kv the earlier pieces wrote.

use poem::Platform;
use poem_compiler::{Budget, Budgets, DeviceProfile, compile_axes};

#[test]
fn a_pass_pooling_whole_lanes_is_never_cut() {
    for (name, output, tail) in [
        (
            "bert(layers=2,size=bge_small_en_v1p5)-bf16-kv-bf16",
            "embeddings",
            u32::MAX,
        ),
        (
            "nomic_embed(layers=2,size=text_v1p5)-bf16-kv-bf16",
            "embeddings",
            u32::MAX,
        ),
        (
            "qwen3_embed(layers=2,size=embedding_0p6b)-bf16-kv-bf16",
            "embeddings",
            0,
        ),
    ] {
        let row = poem_compiler::catalog::deployment(name)
            .unwrap_or_else(|| panic!("the catalog lists `{name}`"));
        let trace = row.trace(Platform::Cuda);
        let compiled = compile_axes(
            &trace,
            &Budgets::of(Budget::new(4, 256)),
            &DeviceProfile::default(),
        )
        .expect("the axes compile");
        let outputs = poem_exec::feeds::class_outputs(&trace, &compiled, 2048, 16)
            .expect("the outputs declare");
        let decl = outputs
            .iter()
            .find(|out| out.decl.name == output)
            .unwrap_or_else(|| panic!("`{name}` reads out `{output}`"));
        assert_eq!(
            decl.decl.tail, tail,
            "`{name}`'s `{output}`: {:?}",
            decl.decl
        );
    }
}
