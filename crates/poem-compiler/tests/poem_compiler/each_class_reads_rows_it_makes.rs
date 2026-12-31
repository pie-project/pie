//! No program the repository ships has a lane read rows that no op makes for
//! it: an engine that does not look reads whatever its memory held.

use poem::Platform;
use poem_compiler::testing::refused;

#[test]
fn each_class_reads_rows_it_makes() {
    let refused = refused(Platform::Cuda, false, |trace| {
        let faults = poem_ir::resolve_classes(trace).err()?;
        let said: Vec<String> = faults.iter().map(|fault| fault.say(trace)).collect();
        Some(said.join("\n    "))
    });
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
