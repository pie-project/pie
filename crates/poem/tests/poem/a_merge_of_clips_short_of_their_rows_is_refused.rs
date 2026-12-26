//! Two classes' voxel rows merge only where every clip fills the share of
//! rows it is carved at. A strided convolution may leave a clip short of it:
//! each class's rows are then cut at its scaled voxels rounded outward, the
//! last of one the first of the next, and a grid over both counts the rows
//! the clips have. Such a merge is refused at the trace, by the node and the
//! two classes; the same classes merged before it, or at a scale every clip
//! fills, trace, and so does one class of many clips.

use poem::ops::conv::ConvShape;
use poem::ops::{conv, elemwise};
use poem::{
    Dtype, ForwardHybrid, Input, InputAxis, Platform, StateRows, Value, Weight, fact, trace_hybrid,
};
use poem_ir::GridRule;

const STREAMS: [&str; 2] = ["front", "back"];
const C: u64 = 4;

#[derive(Clone, Copy, Debug)]
enum Down {
    /// A convolution of three taps at stride two: 9/16 of the voxels.
    Strided,
    /// Two by two voxels a row, which every clip it takes divides into.
    Unshuffled,
    /// A convolution that keeps a clip's box.
    Kept,
}

struct Halved {
    down: Down,
    /// The classes merge before they are brought down, not after.
    first: bool,
}

fn taps(stride: u32) -> ConvShape {
    ConvShape::conv2d([3, 3], [stride; 2], [1, 1]).depthwise()
}

impl Halved {
    fn down(&self, x: &Value, grid: &Value) -> Value {
        let w = Weight::sym("taps", [C, 9], Dtype::Bf16);
        match self.down {
            Down::Strided => conv::conv3d(x, grid, &w, None, taps(2), None).0,
            Down::Kept => conv::conv3d(x, grid, &w, None, taps(1), None).0,
            Down::Unshuffled => conv::pixel_unshuffle(x, grid, [1, 2, 2]).0,
        }
    }

    fn rule(&self) -> GridRule {
        match self.down {
            Down::Strided => taps(2).rule(),
            Down::Kept => taps(1).rule(),
            Down::Unshuffled => GridRule::Unshuffle { r: [1, 2, 2] },
        }
    }
}

impl ForwardHybrid for Halved {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::Bf16, InputAxis::Voxel, C as u32, None);
            match self.first {
                true => x,
                // (a step on the rows does not hide what made them)
                false => elemwise::mul_scalar(2.0, &self.down(&x, &own.grid())),
            }
        });
        let y = Value::merge(arms.to_vec());
        let y = match self.first {
            true => self.down(&y, &inputs.grid()),
            false => y,
        };
        let grid = conv::grid(&inputs.grid(), self.rule());
        poem::output("rows", &y, Some(&grid));
    }
}

/// Why `down`'s trace is refused, none where it traces.
fn refused(down: Down, first: bool) -> Option<String> {
    let traced = std::panic::catch_unwind(|| {
        trace_hybrid("halved", &Halved { down, first }, Platform::Vulkan)
    });
    let why = traced.err()?;
    Some(why.downcast_ref::<String>().cloned().unwrap_or_default())
}

#[test]
fn a_merge_of_clips_short_of_their_rows_is_refused() {
    let why = refused(Down::Strided, false).expect("a strided merge is refused");
    for told in [
        "voxels*9/16",
        "(conv.grid) may leave a clip fewer rows",
        "`stream` = `front`",
        "`stream` = `back`",
        "Merge them before that node, or give each an output of its own",
    ] {
        assert!(why.contains(told), "{why}: does not say {told}");
    }
    for (down, first) in [
        (Down::Strided, true),
        (Down::Unshuffled, false),
        (Down::Unshuffled, true),
        (Down::Kept, false),
        (Down::Kept, true),
    ] {
        assert_eq!(
            refused(down, first),
            None,
            "{down:?}, merged first: {first}"
        );
    }
}
