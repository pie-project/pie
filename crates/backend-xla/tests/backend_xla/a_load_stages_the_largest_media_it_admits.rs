//! The pass that sizes a load's staged inputs counted no picture and no clip:
//! Gemma 4 12B admitted pictures of 2,608 patches and had room for 1,793, and
//! two clips a program admits were refused past the slab. Over a dry device.

use backend_xla::dit::Clips;
use backend_xla::{Lane, Seated, Shell};
use poem::star::Deploy;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::{InputAxis, RowCount, Trace};

fn load(trace: Trace, tokens: u32, patches: Option<poem_compiler::PatchLadder>) -> Shell {
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 2);
    crate::common::dry(
        trace,
        poem_compiler::Budget::new(64, tokens),
        voxels,
        |boot| {
            boot.patches = patches;
            boot.context = 2048;
            boot.steps = Some(crate::common::rules());
        },
    )
    .unwrap()
}

#[test]
fn a_load_stages_the_largest_picture_it_admits() {
    // (a patch row's bytes)
    for (name, row) in [("gemma4(size=12b)", 6912u32), ("gemma3(size=4b)", 588)] {
        let deploy = Deploy {
            parts: vec!["vision".to_string()],
            ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
        };
        let target = poem_compiler::catalog::target(name, deploy).unwrap();
        let ladder = poem_compiler::PatchLadder::new(2608, 40);
        let shell = load(target.try_trace(Platform::Xla).unwrap(), 2608, Some(ladder));
        let staged = shell.staging_facts();
        let (_, most) = shell.patch_limits();
        assert_eq!(most, 2608, "{name}");
        // Whatever rung the picture's fire runs at.
        let smallest = staged.rungs[0].1;
        assert!(u64::from(smallest) * 512 >= u64::from(most * row), "{name}");
        // The widest text fire's inputs lie beside it.
        assert!(
            staged.rungs.iter().all(|r| r.1 <= staged.slab_rows),
            "{name}"
        );
        assert!(staged.slab_rows - staged.media_rows > 0, "{name}");
    }
}

const VOXELS: u32 = 16_384;

struct Wide;

impl ForwardHybrid for Wide {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let rows = Some(RowCount::Most(VOXELS));
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 256, rows);
        poem::output("y", &poem::ops::elemwise::silu(&x), Some(&grid));
    }
}

#[test]
fn a_fire_of_the_most_clips_a_load_admits_is_staged() {
    let trace = poem::trace_hybrid("wide clips", &Wide, Platform::Xla);
    let mut shell = load(trace, 64, None);
    let (clips, _) = shell.voxel_limits();
    assert_eq!(clips, 2);
    let payload = vec![0u8; VOXELS as usize * 512];
    let lanes = [0, 1].map(|slot| Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot,
            word: 0,
            tokens: &[0],
        })
    });
    let clips = [0, 1].map(|lane| Clips {
        lane,
        clips: &[[1, 128, 128]],
        payload: &payload,
        input: 0,
    });
    shell.fire_full_with(&lanes, &clips).unwrap();
}

/// A program that states its pictures' patch rows (Moondream2: 13 crops of 27 x 27) loads with a
/// ladder that seats them, whatever its tokens bound.
#[test]
fn a_load_seats_the_patches_a_program_states() {
    let deploy = Deploy {
        parts: vec!["vision".to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let trace = poem_compiler::catalog::target("moondream2", deploy)
        .unwrap()
        .try_trace(Platform::Xla)
        .unwrap();
    let stated = trace.stated_patches().expect("Moondream2 states its rows");
    let ladder = poem_compiler::PatchLadder::of(
        &trace,
        None,
        None,
        engine::load::Budgets::default().max_tokens,
    )
    .expect("a tower has a ladder");
    assert!(
        ladder.max_patches >= stated,
        "{} patches for the {stated} stated",
        ladder.max_patches
    );
}
