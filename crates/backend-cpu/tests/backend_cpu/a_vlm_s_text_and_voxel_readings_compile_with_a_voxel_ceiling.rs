//! A model whose readings read tokens and voxels (SigLIP 2: its `text`
//! reading and its `vision` tower) compiles on the cpu engine: the engine
//! seats a voxel ladder it fits to the host's room where none is stated,
//! and each reading answers a lane class of its own.

use poem::{Dtype, Platform};
use poem_ir::{InputAxis, Request};

#[test]
fn a_vlm_s_text_and_voxel_readings_compile_with_a_voxel_ceiling() {
    let trace = poem_compiler::catalog::trace_of(
        "siglip2(layers=1)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let budgets = engine::load::Budgets::default();
    let axes = backend_cpu::compile_axes_of(&trace, &budgets, Default::default())
        .expect("the host's room is read");
    let ladder = axes
        .voxels
        .as_ref()
        .expect("the vision reading seats a voxel ladder");
    assert!(
        ladder.max_voxels > 0,
        "the voxel ceiling is fitted: {ladder:?}"
    );
    assert!(ladder.max_clips > 0, "a fire carries a clip: {ladder:?}");

    let (classes, inputs) = backend_cpu::compile_trace_metadata(&trace, &budgets)
        .unwrap_or_else(|why| panic!("SigLIP 2 compiles on the cpu engine: {why}"));
    let word = |reading: &str| {
        trace
            .facts
            .word(&Request::new(1, false).switched("reading", reading))
    };
    let (text, vision) = (word("text"), word("vision"));
    assert!(
        classes.of(text).is_some(),
        "the text reading answers a class"
    );
    assert!(
        classes.of(vision).is_some(),
        "the vision reading answers a class"
    );
    let pixels = inputs
        .iter()
        .find(|decl| decl.axis == InputAxis::Voxel)
        .expect("the tower reads its pixels as a voxel input");
    assert!(pixels.read_by(vision) && !pixels.read_by(text));

    // A ceiling stated is seated as stated.
    let mut stated = budgets.clone();
    stated.max_voxels = Some(4096);
    let axes = backend_cpu::compile_axes_of(&trace, &stated, Default::default())
        .expect("a stated ceiling");
    assert_eq!(axes.max_voxels(), 4096);
}
