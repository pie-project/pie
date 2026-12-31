//! A model guards on no more fact bits than the class sweep takes: past them no
//! engine loads it, whatever its budget.

use poem::Platform;
use poem::star::Knobs;
use poem_ir::Dtype;

#[test]
fn every_model_s_guards_are_few_enough_to_sweep() {
    let formats = [(Dtype::Bf16, Dtype::Bf16)];
    let refused = poem_compiler::testing::over_traced(&formats, Platform::Cuda, |row, trace| {
        let why = poem_compiler::swept_on(Platform::Cuda, trace.clone()).err()?;
        Some(format!("{}: {why}", row.name))
    });
    let refused: Vec<String> = refused.into_iter().flatten().collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// Nor those of a size with a part its family's default has not.
#[test]
fn the_size_that_holds_more_guards_on_few_enough() {
    let entry = "qwen3_tts(size=0p6b_base)";
    let trace = (crate::programs::program(entry))
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|why| panic!("{entry}: {why:#}"));
    poem_compiler::swept_on(Platform::Cuda, trace).unwrap_or_else(|why| panic!("{entry}: {why}"));
}
