//! Side streams are for fires of few rows (`compiler.dag_streams_until`
//! counts tokens): a voxel pass of few tokens carries a picture's rows, and
//! its chains laid side by side would hold those rows apart in an arena of
//! their own (sdxl's denoiser beside a 128-token fire: 7.8 GB against the
//! 340 MB it holds in order). Every region of the voxel axis runs on the
//! main stream, and the side streams' arena is no wider than the ordered
//! one; a load of tokens alone forks as it did.

use poem_compiler::{Budget, Budgets, DeviceProfile, RowAxis, VoxelLadder, compile_axes};
use poem_ir::Platform;

fn forking() -> DeviceProfile {
    DeviceProfile {
        dag_streams: true,
        dag_streams_until: 256,
        branches: true,
        ..DeviceProfile::default()
    }
}

#[test]
fn a_class_with_voxel_rows_runs_on_one_stream() {
    let trace = poem_compiler::testing::deployment("sdxl(size=base_1p0)-bf16-kv-bf16")
        .try_trace(Platform::Cuda)
        .expect("traces");
    let budgets = Budgets::of(Budget::new(4, 8192)).with_voxels(VoxelLadder::new(16384, 2));
    let compiled = compile_axes(&trace, &budgets, &forking()).expect("compiles");
    let voxel_regions: Vec<usize> = (0..compiled.regions.len())
        .filter(|&at| compiled.axis_of(at) == RowAxis::Voxels)
        .collect();
    assert!(!voxel_regions.is_empty());
    for &at in &voxel_regions {
        assert_eq!(
            compiled.regions[at].stream, 0,
            "voxel region {at} on a side stream"
        );
    }
    let forked = compiled
        .arena_forked
        .as_ref()
        .map_or(0, |forked| forked.bytes);
    assert!(
        forked <= compiled.arena.bytes,
        "the side streams' arena {forked} past the ordered one's {}",
        compiled.arena.bytes
    );

    let trace = poem_compiler::testing::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
        .try_trace(Platform::Cuda)
        .expect("traces");
    let compiled =
        compile_axes(&trace, &Budgets::of(Budget::new(64, 8192)), &forking()).expect("compiles");
    assert!(
        compiled.regions.iter().any(|region| region.stream != 0),
        "a load of tokens alone forks"
    );
}
