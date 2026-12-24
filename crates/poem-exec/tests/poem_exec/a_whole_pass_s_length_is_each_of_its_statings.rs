//! A class's whole pass is as long as the longest of the passes stated over
//! it: where one states no length (it reads all a lane's rows), the class
//! states none, whatever another states beside it.

use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};

#[test]
fn a_whole_pass_s_length_is_each_of_its_statings() {
    let row = poem_compiler::catalog::deployment("bart-bf16-kv-bf16").expect("bart is cataloged");
    let mut trace = row.trace(poem_ir::Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 2048)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled =
        compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("bart compiles");
    let silent = trace
        .whole_tokens
        .iter()
        .position(|whole| whole.most.is_none())
        .expect("bart's encoder states its pass whole, of no length");
    let class = |trace: &poem_ir::Trace| {
        let classes = poem_exec::feeds::lane_classes(trace, &compiled, &[]);
        let over = &trace.whole_tokens[silent].over;
        let at = (classes.classes.iter())
            .position(|class| class.words.iter().any(|&word| over.holds(word)))
            .expect("a class runs the whole pass");
        classes.classes[at].whole
    };
    let alone = class(&trace).expect("the class states its pass whole");
    let stated = poem_ir::WholeTokens {
        most: Some(512),
        ..trace.whole_tokens[silent].clone()
    };
    trace.whole_tokens.push(stated);
    assert_eq!(
        class(&trace),
        Some(alone),
        "a pass stating 512 beside one of no length leaves it of no length"
    );
    trace.whole_tokens[silent].most = Some(256);
    assert_eq!(class(&trace).and_then(|whole| whole.positions), Some(512));
}
