//! No program the repository ships has a lane read rows that no op makes for
//! it: an engine that does not look reads whatever its memory held.

use poem::Platform;
use poem_compiler::testing::refused;

#[test]
fn each_class_reads_rows_it_makes() {
    unmade(false);
}

/// At each size a program has.
#[test]
#[ignore = "it traces every size of every program: before a release"]
fn each_class_of_every_size_reads_rows_it_makes() {
    unmade(true);
}

fn unmade(every_size: bool) {
    let refused = refused(Platform::Cuda, every_size, |trace| {
        let faults = poem_ir::resolve_classes(trace).err()?;
        let said: Vec<String> = faults.iter().map(|fault| fault.say(trace)).collect();
        Some(said.join("\n    "))
    });
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
