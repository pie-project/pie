//! A voxel output that keeps its clips' boxes states the fire's own grid, not
//! one an op derives, and every such reading was refused as it fired: a sound
//! encoder's rows, a vocoder's. Over a dry device.

use backend_xla::dit::Clips;
use backend_xla::{Lane, Seated};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::InputAxis;

struct Kept;

impl ForwardHybrid for Kept {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 4, None);
        poem::output("y", &poem::ops::elemwise::silu(&x), Some(&grid));
    }
}

#[test]
fn a_plane_is_read_back_on_the_clips_own_grid() {
    let trace = poem::trace_hybrid("a kept box", &Kept, Platform::Xla);
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
    let mut shell = crate::common::dry(trace, poem_compiler::Budget::new(8, 64), voxels, |boot| {
        boot.context = 64;
        boot.slots = 8;
    })
    .unwrap();
    let lane = Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: 0,
            tokens: &[0],
        })
    };
    let clips = Clips {
        lane: 0,
        clips: &[[1, 2, 3]],
        payload: &[0; 48],
        input: 0,
    };
    shell.fire_full_with(&[lane], &[clips]).unwrap();
}
