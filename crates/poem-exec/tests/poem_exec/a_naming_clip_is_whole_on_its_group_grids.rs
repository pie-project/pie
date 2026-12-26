//! A load's naming fire lays the least clip its class's kernels are named
//! by; a UNet reads group bounds at grids of halved sides (each extent
//! divided by [1, 2, 2]), which refuse a clip they do not divide, so the
//! naming clip is a whole number of each.

use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{group_downs, naming_clip};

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
