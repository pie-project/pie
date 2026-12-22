//! A conditional region (`If`, a `Switch`'s arms) runs beside no region on
//! a side stream: every side region runs before it or after it (stream
//! order and the waits on each other's events, transitively). Over every
//! program at a bucket the side streams fork at.

use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, Lowering, VoxelLadder, compile_axes,
};
use poem_ir::{Dtype, Platform};

fn forking() -> DeviceProfile {
    DeviceProfile {
        dag_streams: true,
        dag_streams_until: 256,
        branches: true,
        ..DeviceProfile::default()
    }
}

/// Each region's regions run before it starts, as bits: the one before it
/// on its stream, and every region whose open or close event it waits on,
/// with theirs.
fn ordered(compiled: &CompiledModel) -> Vec<Vec<u64>> {
    let regions = &compiled.regions;
    let words = regions.len().div_ceil(64);
    let mut recorded: std::collections::HashMap<u32, (usize, bool)> = Default::default();
    for (at, region) in regions.iter().enumerate() {
        if let Some(event) = region.open {
            recorded.insert(event.0, (at, false));
        }
        if let Some(event) = region.close {
            recorded.insert(event.0, (at, true));
        }
    }
    let mut before: Vec<Vec<u64>> = Vec::with_capacity(regions.len());
    let mut last: std::collections::HashMap<u32, usize> = Default::default();
    for (at, region) in regions.iter().enumerate() {
        let mut set = vec![0u64; words];
        let add = |set: &mut Vec<u64>, from: usize, whole: bool, before: &[Vec<u64>]| {
            if whole {
                set[from / 64] |= 1 << (from % 64);
            }
            for (word, other) in set.iter_mut().zip(&before[from]) {
                *word |= *other;
            }
        };
        if let Some(&previous) = last.get(&region.stream) {
            add(&mut set, previous, true, &before);
        }
        for event in &region.wait {
            if let Some(&(from, closed)) = recorded.get(&event.0)
                && from < at
            {
                add(&mut set, from, closed, &before);
            }
        }
        before.push(set);
        last.insert(region.stream, at);
    }
    before
}

/// The conditional regions of `compiled` a side region may run beside.
fn beside(compiled: &CompiledModel) -> Vec<String> {
    let regions = &compiled.regions;
    let before = ordered(compiled);
    let runs_before = |a: usize, b: usize| before[b][a / 64] >> (a % 64) & 1 == 1;
    let mut found = Vec::new();
    for (c, region) in regions.iter().enumerate() {
        if region.lowering == Lowering::AlwaysLaunch || !region.launches() {
            continue;
        }
        for (s, side) in regions.iter().enumerate() {
            if side.stream != 0 && s != c && !runs_before(s, c) && !runs_before(c, s) {
                found.push(format!(
                    "conditional region {c} ({:?}) runs beside region {s} on stream {}",
                    region.lowering, side.stream
                ));
            }
        }
    }
    found
}

#[test]
fn a_conditional_opens_beside_no_running_lane() {
    let formats = [(Dtype::Bf16, Dtype::Bf16)];
    let checked = poem_compiler::testing::sweep_over(
        poem_compiler::testing::targets(&formats),
        Platform::Cuda,
        |row, trace| {
            let mut budgets = Budgets::of(Budget::new(4, 64));
            if let Some(ladder) = VoxelLadder::of(&trace, Some(4096), None, 4) {
                budgets = budgets.with_voxels(ladder);
            }
            let compiled = compile_axes(&trace, &budgets, &forking()).ok()?;
            let both = compiled.regions.iter().any(|region| region.stream != 0)
                && (compiled.regions.iter())
                    .any(|region| region.lowering != Lowering::AlwaysLaunch);
            Some((row.name.clone(), both, beside(&compiled)))
        },
    );
    let checked: Vec<_> = checked.into_iter().flatten().collect();
    // (programs that fork and branch both: the speech programs' talkers)
    assert!(
        checked.iter().filter(|(_, both, _)| *both).count() >= 5,
        "{:?}",
        checked
            .iter()
            .filter(|(_, both, _)| *both)
            .map(|(name, ..)| name)
            .collect::<Vec<_>>()
    );
    let wrong: Vec<String> = (checked.iter())
        .filter(|(.., found)| !found.is_empty())
        .map(|(name, _, found)| format!("{name}: {} ({} in all)", found[0], found.len()))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
