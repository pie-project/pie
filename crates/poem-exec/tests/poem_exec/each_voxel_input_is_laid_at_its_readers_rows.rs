//! A store lays each voxel input at the rows of the classes reading it: a
//! class whose values grow far past its input carries few of its rows,
//! whatever rows another class's input takes of the same ceiling.

use crate::every_voxel_class_reads_what_its_program_states::{DECODE, asked, tile};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{
    ExactPast, Feeds, exact_past, reader_rows, serves_text, tiles_past, voxel_rows,
};

/// VGGT's picture is 518 x 518 pixels of 3, its heads' features 37 x 37
/// patches of 8,192: at the picture's rows the heads' input lies at the rows
/// of the head growing a patch least (the tracker's, to 8 x 8 cells; the
/// others' to its 14 x 14 pixels), never at the picture's.
#[test]
fn vggt_s_features_lie_at_the_patches_of_its_pixels() {
    let (weights, kv) = (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
    let trace = poem_compiler::catalog::trace_of("vggt", weights, kv, poem_ir::Platform::Vulkan);
    let pixels = 518 * 518;
    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(pixels, 1));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("`vggt` compiles: {why}"));
    let laid: Vec<(&str, u32, u64)> =
        (voxel_rows(&trace, &compiled, &Feeds::of(&trace, &compiled)).iter())
            .map(|at| {
                let name = trace.inputs[at.input.id as usize].name.as_str();
                (name, at.input.width, at.rows)
            })
            .filter(|(name, ..)| ["pixels", "pyramid"].contains(name))
            .collect();
    assert_eq!(
        laid,
        [
            ("pixels", 3, u64::from(pixels)),
            ("pyramid", 8192, u64::from(pixels) / 64),
        ]
    );
}

/// VGGT reads pictures of one size alone: a ceiling under its pixels serves
/// none of them, and says so with both counts; at them it serves.
#[test]
fn a_ceiling_under_an_exact_count_is_named_with_both() {
    let past = |ceiling: u32| {
        let (weights, kv) = (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
        let trace =
            poem_compiler::catalog::trace_of("vggt", weights, kv, poem_ir::Platform::Vulkan);
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(ceiling, 1));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`vggt` compiles: {why}"));
        exact_past(&trace, &compiled)
    };
    assert_eq!(
        past(126_537),
        [ExactPast {
            class: 0,
            input: "pixels".to_string(),
            needs: 518 * 518,
            holds: 126_537,
        }]
    );
    assert_eq!(past(518 * 518), []);
}

/// Z-Image asked to decode a large picture in tiles of 1,024 pixels a side: a
/// ceiling under one names it with both counts, one over it names none.
#[test]
fn a_ceiling_under_a_tile_is_named_with_both() {
    let past = |ceiling: u32| {
        let (weights, kv) = (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
        let trace =
            poem_compiler::catalog::trace_of("z_image", weights, kv, poem_ir::Platform::Vulkan);
        let trace = asked(trace, DECODE, tile(128 * 128));
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(ceiling, 1));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`z_image` compiles: {why}"));
        assert_eq!(exact_past(&trace, &compiled), []);
        tiles_past(&trace, &compiled)
    };
    let pixels = 1024 * 1024;
    let short = past(pixels / 2);
    let decode = |past: &ExactPast| {
        (past.input == "latents")
            && (past.needs, past.holds) == (u64::from(pixels) / 64, u64::from(pixels) / 128)
    };
    assert!(short.iter().any(decode), "{short:?}");
    assert_eq!(past(pixels), []);
}

/// A text side is served from its tokens alone: CLIP's and OWLv2's are, and
/// a ViT and VGGT have none.
#[test]
fn a_text_side_writes_an_output_of_its_tokens_alone() {
    for (name, text) in [
        ("clip", true),
        ("owl2", true),
        ("vit", false),
        ("vggt", false),
    ] {
        let (weights, kv) = (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
        let trace = poem_compiler::catalog::trace_of(name, weights, kv, poem_ir::Platform::Vulkan);
        let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(4096, 1));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`{name}` compiles: {why}"));
        assert_eq!(serves_text(&trace, &compiled), text, "{name}");
    }
}

#[test]
fn an_input_holds_its_widest_reader_s_rows() {
    let classes = [Some(64), Some(8), None];
    assert_eq!(reader_rows([1], &classes, 64), 8);
    assert_eq!(reader_rows([0, 1], &classes, 64), 64);
    assert_eq!(
        reader_rows([0], &classes, 32),
        32,
        "no more than the store's"
    );
    // a class stating none, or an input no class reads: the store's rows
    assert_eq!(reader_rows([1, 2], &classes, 64), 64);
    assert_eq!(reader_rows([], &classes, 64), 64);
}
