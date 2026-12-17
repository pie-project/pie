use poem_compiler::{
    CompiledModel, DeviceProfile, Lowering, Phase, Region, collectives_are_never_elided,
};

use crate::common::{PLATFORMS, bake_with, states};
use poem_ir::{RowAxis, Trace};

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A split, a part and each kind of drafter, each on a small program that
/// has it.
const ROWS: &[&str] = &[
    "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
    "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
];

fn forced() -> DeviceProfile {
    DeviceProfile {
        fat_region_us: 0.0,
        cond_fixed_us: 0.5,
        cond_per_arm_us: 0.0,
        ..DeviceProfile::default()
    }
}

fn cost(trace: &Trace, region: &Region, profile: &DeviceProfile) -> f32 {
    region
        .nodes
        .clone()
        .filter_map(|node| trace.nodes.get(node as usize))
        .map(|node| profile.family_us.of(&node.op))
        .sum()
}

#[allow(clippy::cast_precision_loss)]
fn launches(region: &Region) -> f32 {
    region.nodes.len() as f32
}

fn admits(trace: &Trace, compiled: &CompiledModel, at: usize, profile: &DeviceProfile) -> bool {
    let region = &compiled.regions[at];
    let windowed = region.phase == Phase::Capture
        && !region.collective
        && !region.mask.is_empty()
        && region.mask.len() < compiled.classes.classes.len();
    let arms = match region.lowering {
        Lowering::Switch { arms, .. } => arms,
        _ => 1,
    };
    let paid = profile.cond_fixed_us + profile.cond_per_arm_us * f32::from(arms);
    windowed
        && cost(trace, region, profile) >= profile.fat_region_us
        && launches(region) * profile.empty_launch_us > paid
}

/// Every catalog row, on every platform, under the default profile and one
/// that forces conditionals: it bakes against the ladders its own axes state,
/// its regions tile its nodes once, it plans a voxel axis iff it carries a
/// VAE, each conditional region is one the gates admit and every other one is
/// not, and no collective is elided.
#[test]
fn every_row_bakes_on_every_platform() {
    every_row_bakes_on_every_platform_over(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`every_row_bakes_on_every_platform`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_row_bakes_on_every_platform_every_row() {
    every_row_bakes_on_every_platform_over(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_row_bakes_on_every_platform_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let rows: Vec<_> = rows.collect();
    let mut wrong: Vec<String> = Vec::new();

    for platform in PLATFORMS {
        let swept = crate::common::sweep_each(&rows, platform, |row, trace| {
            let deployment = row.name.as_str();
            let mut wrong: Vec<String> = Vec::new();
            for profile in [DeviceProfile::default(), forced()] {
                let compiled = bake_with(&trace, &profile)
                    .unwrap_or_else(|why| panic!("{deployment} on {platform:?} bakes: {why}"));
                let tiled: usize = compiled.regions.iter().map(|r| r.nodes.len()).sum();
                if tiled != trace.nodes.len() {
                    wrong.push(format!(
                        "`{deployment}` as {platform:?}: the regions tile {tiled} of {} nodes",
                        trace.nodes.len()
                    ));
                }
                if compiled.voxels.is_some() != states(&trace, RowAxis::Voxels) {
                    wrong.push(format!(
                        "`{deployment}` as {platform:?}: a voxel plan iff a voxel axis"
                    ));
                }
                for at in 0..compiled.regions.len() {
                    let region = &compiled.regions[at];
                    let conditional = region.lowering != Lowering::AlwaysLaunch;
                    if conditional != admits(&trace, &compiled, at, &profile) {
                        wrong.push(format!(
                            "`{deployment}` as {platform:?} at fat={}: region {at} lowered \
                             {:?} and the gates say {}",
                            profile.fat_region_us,
                            region.lowering,
                            admits(&trace, &compiled, at, &profile),
                        ));
                    }
                    if conditional && (region.stream != 0 || region.open.is_some()) {
                        wrong.push(format!(
                            "`{deployment}` as {platform:?}: region {at} is a conditional body \
                             on stream {} — a body is single-stream (design §4)",
                            region.stream,
                        ));
                    }
                    if conditional && region.close.is_some() {
                        wrong.push(format!(
                            "`{deployment}` as {platform:?}: region {at} is a conditional body \
                             that closes a fork group",
                        ));
                    }
                }
                if !collectives_are_never_elided(&compiled) {
                    wrong.push(format!(
                        "`{deployment}` as {platform:?}: a collective region became a \
                         conditional body — decision #5",
                    ));
                }
            }
            wrong
        });
        wrong.extend(swept.into_iter().flatten());
    }

    assert!(wrong.is_empty(), "\n{}\n", wrong.join("\n"));
}
