//! A conv reflecting its pads refuses a clip whose side, where that conv
//! reads it (here halved by a strided conv first), is no longer than its
//! pad: torch refuses it, and a backend refuses the request before its fire;
//! a load lays the least clip it mirrors.

use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{reflect_least, reflect_refusal};
use poem_ir::{InputAxis, PadMode};

struct Halved {
    down: Weight,
    mirror: Weight,
}

impl ForwardHybrid for Halved {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 2, None);
        let down = ConvShape::conv3d([1, 2, 2], [1, 2, 2], [0, 0, 0]);
        let (h, g) = conv::conv3d(&x, &g, &self.down, None, down, None);
        let mirror = ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 1, 1]).space_pad(PadMode::Reflect);
        let (y, to) = conv::conv3d(&h, &g, &self.mirror, None, mirror, None);
        poem::output("y", &y, Some(&to));
    }
}

#[test]
fn a_clip_too_small_to_mirror_is_refused_where_its_conv_reads_it() {
    let weight = |name: &str, c_in: u32, taps: u32| {
        Weight::sym(name, [2, u64::from(c_in * taps)], Dtype::Bf16).conv_taps_major(c_in, taps)
    };
    let model = Halved {
        down: weight("down", 2, 4),
        mirror: weight("mirror", 2, 9),
    };
    let trace = poem::trace_hybrid("halved", &model, Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 1024)).with_voxels(VoxelLadder::new(4096, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let refused = |clip| reflect_refusal(&trace, &compiled.classes, 0, clip);
    // 4x6 halves to 2x3: each side longer than its pad of 1.
    assert_eq!(refused([1, 4, 6]), None);
    // 2x6 halves to 1x3: a height of 1 has nothing to mirror.
    let why = refused([1, 2, 6]).expect("a clip it can't mirror");
    assert!(
        why.contains("1x2x6 clip, 1x1x3 where") && why.contains("height"),
        "{why}"
    );
    // The least clip of whole 1x2x2 patches it mirrors: 2x2 where it reads.
    assert_eq!(
        reflect_least(&trace, &compiled.classes, 0, [1, 2, 2]),
        [1, 4, 4]
    );
}
