//! A load's naming fire lays the least clip its class's kernels are named
//! by; a UNet reads group bounds at grids of halved sides (each extent
//! divided by [1, 2, 2]), which refuse a clip they do not divide, so the
//! naming clip is a whole number of each.

use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{group_downs, naming_clip, token_patches};

#[test]
fn a_unets_naming_clip_is_whole_on_its_group_grids() {
    for name in ["sd15-bf16-kv-bf16", "sdxl-bf16-kv-bf16"] {
        let trace = poem_compiler::catalog::deployment(name)
            .unwrap_or_else(|| panic!("{name} is in the catalog"))
            .trace(poem_ir::Platform::Cuda);
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let table = &compiled.classes;
        let mut grids = 0;
        for class in 0..table.classes.len() {
            let downs = group_downs(&trace, table, class);
            grids += downs.len();
            for patch in [None, Some([1, 1, 1]), Some([1, 2, 2]), Some([1, 3, 3])] {
                let clip = naming_clip(&trace, table, class, patch);
                if let Some(patch) = patch {
                    assert!(
                        (0..3).all(|a| clip[a].is_multiple_of(patch[a])),
                        "{name} class {class}: its naming clip {clip:?} is no whole number of \
                         its token patch {patch:?}"
                    );
                }
                for down in &downs {
                    assert!(
                        (0..3).all(|a| clip[a].is_multiple_of(down[a].max(1))),
                        "{name} class {class}: its naming clip {clip:?} is no whole number of \
                         the grid {down:?} it reads group bounds at"
                    );
                }
            }
        }
        assert!(
            grids > 0,
            "{name} reads group bounds at no grid: the test holds nothing"
        );
    }
}

/// SAM 2's tower halves its stages' grids past the patch its positions are
/// read by: one patch is a quarter of a cell of the last, whose windows'
/// bounds then hold none. Its naming clip holds a window of every tiling.
#[test]
fn a_towers_naming_clip_holds_a_window_of_its_last_stage() {
    use poem_ir::{Conv, Dim, Dtype, Operation, Ty};
    let trace = poem_compiler::catalog::trace_of(
        "sam2",
        Dtype::Bf16,
        Dtype::Bf16,
        poem_ir::Platform::Vulkan,
    );
    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(1 << 20, 1));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("`sam2` compiles: {why}"));
    let table = &compiled.classes;
    let patches = token_patches(&trace, table);
    let mut tilings = 0;
    for (class, runs) in table.classes.iter().enumerate() {
        let clip = naming_clip(&trace, table, class, patches[class]);
        for node in &trace.nodes {
            let Operation::Conv(Conv::Windows { indptr, .. }) = &node.op else {
                continue;
            };
            if !runs.words.iter().any(|&word| node.guard.holds(word)) {
                continue;
            }
            let Ty::Tensor { shape, .. } = &trace.values[indptr.0 as usize].ty else {
                panic!("a tiling's bounds are a tensor");
            };
            let Dim::VoxelsScaled(num, den) = shape[0] else {
                panic!("a tiling's bounds are counted by its voxels");
            };
            let rows = poem_ir::value::scaled_span(num, den, 0, clip.iter().product()).1;
            assert!(rows >= 2, "class {class}'s {clip:?}: {rows} bound(s)");
            tilings += 1;
        }
    }
    assert!(
        tilings > 0,
        "no class tiles its rows: the test holds nothing"
    );
}
