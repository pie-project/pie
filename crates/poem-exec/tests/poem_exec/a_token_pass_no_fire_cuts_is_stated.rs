//! A token pass whose rows attend each other with no kv cache between
//! fires (a bidirectional encoder: plbert, a text encoder) is cut into
//! pieces that each see only their own rows, which changes its answer: its
//! program states it whole (`arm.tokens(lanes = k)`), or reads out a pooled
//! row every row of the lane makes (`tail` of every row), and a class that
//! does neither is named here. A causal prefill over a kv cache, a codec's
//! quantizer that mixes no rows, and a voxel class read whole by its clip
//! state nothing.

use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Attn, Def, Operation, RuntimeInput};

/// Whether `op` attends the rows of its own pass: no kv cache between fires.
fn attends_its_pass(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Attn(
            Attn::Ragged { .. }
                | Attn::Dense { .. }
                | Attn::Voxel { .. }
                | Attn::Channel { .. }
                | Attn::RelPos { .. }
        )
    )
}

/// Each class of `name`'s program that attends its token pass whole and
/// states it nowhere, by name.
fn silent(name: &str) -> Vec<String> {
    let Some(row) = poem_compiler::catalog::deployment(name) else {
        return Vec::new();
    };
    let trace = row.trace(poem_ir::Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 2048)).with_voxels(VoxelLadder::new(65536, 4));
    let Ok(compiled) = compile_axes(&trace, &budgets, &DeviceProfile::default()) else {
        return Vec::new();
    };
    let tokens = poem_exec::feeds::classes_reading(&trace, &compiled, |def| {
        matches!(def, Def::Input(RuntimeInput::Tokens))
    });
    let attending = poem_exec::feeds::classes_running(&trace, &compiled, attends_its_pass);
    let outputs = poem_exec::feeds::class_outputs(&trace, &compiled, 2048, 16).unwrap_or_default();
    let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &outputs);
    (classes.classes.iter().enumerate())
        .filter(|(at, class)| {
            tokens.contains(*at)
                && attending.contains(*at)
                && !class.reads_kv
                && class.voxel_rows.is_none()
                && class.whole.is_none()
                && !class.outputs.iter().any(|out| out.tail == u32::MAX)
        })
        .map(|(at, _)| format!("{name} class {at}"))
        .collect()
}

#[test]
fn every_class_attending_its_token_pass_states_it_whole() {
    let names: Vec<String> = (poem_compiler::catalog::entries().iter())
        .map(|stem| format!("{stem}-bf16-kv-bf16"))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = std::sync::Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(name) =
                    names.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let named = silent(name);
                    found.lock().expect("the finds' lock").extend(named);
                }
            });
        }
    });
    let mut silent = found.into_inner().expect("the finds' lock");
    silent.sort();
    assert!(
        silent.is_empty(),
        "these classes attend their token pass with no kv cache and state no whole pass \
         (`arm.tokens(lanes = k)`): {silent:#?}"
    );
}
