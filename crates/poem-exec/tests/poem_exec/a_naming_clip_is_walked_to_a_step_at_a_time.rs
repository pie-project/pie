//! A grid folded by a factor holds a voxel of the extents that factor divides
//! and none of the next: a load's naming clip is asked for every grid again
//! after each step it grows by, and a class no clip names is said.

use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Trace, Weight};
use poem_exec::feeds::naming_clip;
use poem_ir::{InputAxis, PadMode};

/// Pixels folded `fold` to one, then read by a conv mirroring `mirror` past
/// each edge.
struct Folded {
    fold: [u32; 3],
    mirror: Option<u32>,
}

impl ForwardHybrid for Folded {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 2, None);
        let (mut y, mut grid) = conv::pixel_unshuffle(&x, &inputs.grid(), self.fold);
        if let Some(pad) = self.mirror {
            let (side, width) = (2 * pad + 1, y.width() as u32);
            let taps = side * side;
            let weight = Weight::sym("w", [2, u64::from(width * taps)], Dtype::Bf16)
                .conv_taps_major(width, taps);
            let shape = ConvShape::conv3d([1, side, side], [1, 1, 1], [0, pad, pad])
                .space_pad(PadMode::Reflect);
            (y, grid) = conv::conv3d(&y, &grid, &weight, None, shape, None);
        }
        poem::output("y", &y, Some(&grid));
    }
}

fn traced(fold: [u32; 3], mirror: Option<u32>) -> (Trace, poem_ir::ClassTable) {
    let trace = poem::trace_hybrid("folded", &Folded { fold, mirror }, Platform::Vulkan);
    let table = poem_ir::resolve_classes(&trace).unwrap_or_else(|e| panic!("{e:?}"));
    (trace, table)
}

#[test]
fn a_folded_grid_is_named_by_a_clip_its_factor_divides() {
    for (fold, mirror, want) in [
        ([1, 3, 3], None, [1, 3, 3]),
        ([960, 1, 1], None, [960, 1, 1]),
        // More than two voxels, to bind a run from: a height of 3 folds to
        // no whole cell (MiniMax H3's decoder).
        ([1, 2, 1], None, [1, 4, 2]),
        // Two cells to mirror one past an edge: no side between is any.
        ([1, 2, 2], Some(1), [1, 4, 4]),
        ([1, 3, 3], Some(2), [1, 9, 9]),
    ] {
        let (trace, table) = traced(fold, mirror);
        let clip = naming_clip(&trace, &table, 0, None);
        assert_eq!(clip, Ok(want), "{fold:?}, mirrored {mirror:?}");
    }
}

#[test]
fn a_class_no_clip_names_is_said() {
    let (trace, table) = traced([5000, 1, 1], None);
    let last = naming_clip(&trace, &table, 0, None).expect_err("no clip within the steps");
    assert!(last[0] < 5000 && last[1..] == [1, 1], "{last:?}");
}
