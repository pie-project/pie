//! HunyuanVideo's causal 3D VAE as released: each 3x3x3 conv pads height
//! and width on both sides with its edge voxels (time causally, likewise);
//! the decoder doubles time on its second and third stages, not its first;
//! and its mid blocks' attention reads each frame's clip up to and through
//! that frame.

use poem::star::Knobs;
use poem_ir::{Attn, Conv, Def, Operation, PadMode, Platform, VoxelSegment};

#[test]
fn hunyuan_video_s_vae_pads_space_by_its_edge_and_doubles_time_late() {
    let entry = "hunyuan_video(size=13b)";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let of_vae = |w: poem_ir::ValueId| match trace.values[w.0 as usize].def {
        Def::Weight(i) => trace.params[i as usize].name.as_str().starts_with("vae."),
        _ => false,
    };
    let (mut convs, mut ups, mut segments) = (0, Vec::new(), Vec::new());
    for node in &trace.nodes {
        match &node.op {
            Operation::Conv(Conv::Conv3d {
                w,
                k: [3, 3, 3],
                pad,
                pad_back,
                pad_mode,
                ..
            }) if of_vae(*w) => {
                convs += 1;
                assert_eq!(
                    ([pad[1], pad[2], pad_back[1], pad_back[2]], *pad_mode),
                    ([1, 1, 1, 1], [PadMode::Replicate; 3]),
                    "a VAE conv pads height and width by its edge on both sides"
                );
            }
            Operation::Conv(Conv::Upsample { factor, .. }) => ups.push(*factor),
            Operation::Attn(Attn::Voxel { segment, .. }) => segments.push(*segment),
            _ => {}
        }
    }
    assert!(convs > 0, "the VAE's convs are traced");
    assert_eq!(
        ups,
        [[1, 2, 2], [2, 2, 2], [2, 2, 2]],
        "the decoder doubles time on its second and third stages"
    );
    assert_eq!(
        segments,
        [VoxelSegment::Causal; 2],
        "each mid block reads its frames causally"
    );
}
