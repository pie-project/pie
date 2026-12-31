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
                let clip = naming_clip(&trace, table, class, patch).expect("a clip");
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
        let clip = naming_clip(&trace, table, class, patches[class]).expect("a clip");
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

/// A stage that averages or strides a clip less than a cell of it leaves its
/// kernels no row to be named by, in time (an audio codec's samples) as in
/// space (an encoder's pixels): over every program, the naming clip of a class
/// that reads one holds a voxel of each grid the class makes of it.
#[test]
fn every_programs_naming_clip_holds_a_voxel_of_each_grid_it_makes() {
    use poem_compiler::catalog::{entries, trace_of};
    use poem_ir::{Conv, Def, Dtype, Operation, RuntimeInput};
    let short = |stem: &String| -> (usize, Vec<String>) {
        let trace = trace_of(stem, Dtype::Bf16, Dtype::Bf16, poem_ir::Platform::Vulkan);
        let table = poem_ir::resolve_classes(&trace).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let patches = token_patches(&trace, &table);
        let clips = poem_exec::feeds::clip_reads(&trace, &table);
        let (mut grids, mut short) = (0, Vec::new());
        for class in (0..table.classes.len()).filter(|&class| clips[class].is_some()) {
            let clip = naming_clip(&trace, &table, class, patches[class]).expect("a clip");
            // The box of each grid made of the clip, its maker's before its own.
            let mut boxes: std::collections::HashMap<u32, [u32; 3]> = (0u32..)
                .zip(&trace.values)
                .filter(|(_, value)| matches!(value.def, Def::Input(RuntimeInput::Grid)))
                .map(|(at, _)| (at, clip))
                .collect();
            for (node, mask) in trace.nodes.iter().zip(&table.node_mask) {
                let Operation::Conv(Conv::Grid { grid, rule, y }) = &node.op else {
                    continue;
                };
                let Some(&from) = boxes.get(&grid.0).filter(|_| mask.contains(class)) else {
                    continue;
                };
                grids += 1;
                match rule.out_extent(from).filter(|made| !made.contains(&0)) {
                    Some(made) => {
                        boxes.insert(y.0, made);
                    }
                    None => short.push(format!(
                        "{stem} class {class}: a {clip:?} clip is {from:?} before {rule:?}, and \
                         no voxel past it"
                    )),
                }
            }
        }
        (grids, short)
    };
    let found: Vec<(usize, Vec<String>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (entries().chunks(entries().len().div_ceil(16)))
            .map(|entries| {
                let of = || entries.iter().map(short).collect::<Vec<_>>();
                let stack = std::thread::Builder::new().stack_size(256 << 20);
                stack.spawn_scoped(scope, of).expect("a thread")
            })
            .collect();
        (workers.into_iter())
            .flat_map(|worker| worker.join().expect("a program's clips"))
            .collect()
    });
    let grids: usize = found.iter().map(|(grids, _)| grids).sum();
    assert!(grids > 0, "no program makes a grid: the test holds nothing");
    let short: Vec<&String> = found.iter().flat_map(|(_, short)| short).collect();
    assert!(short.is_empty(), "{short:#?}");
}

/// A picture's input that states its one grid is fired at no other, and its
/// class's windows are laid room for that one's padding alone.
#[test]
fn a_stated_grid_is_its_classs_naming_clip() {
    use poem_ir::{Def, Dtype, Operands, RuntimeInput};
    let trace = poem_compiler::catalog::trace_of(
        "sam2",
        Dtype::Bf16,
        Dtype::Bf16,
        poem_ir::Platform::Vulkan,
    );
    let table = poem_ir::resolve_classes(&trace).expect("`sam2`'s classes");
    let patches = token_patches(&trace, &table);
    let mut read = 0;
    for (node, mask) in trace.nodes.iter().zip(&table.node_mask) {
        let mut inputs = Vec::new();
        node.op.inputs(&mut inputs);
        for value in inputs {
            let Def::Input(RuntimeInput::Guest { id, .. }) = trace.values[value.0 as usize].def
            else {
                continue;
            };
            let Some([h, w]) = trace.inputs[id as usize].grid else {
                continue;
            };
            for class in mask.iter() {
                let clip = naming_clip(&trace, &table, class, patches[class]);
                assert_eq!(clip, Ok([1, h, w]), "class {class}");
                read += 1;
            }
        }
    }
    assert!(
        read > 0,
        "no class reads a stated grid: the test holds nothing"
    );
}
