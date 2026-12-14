//! VGGT: every older `vggt` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::vggt::{Vggt, vggt_checkpoint, vggt_checkpoint_with};

const SIZES: [(&str, &str, Vggt); 2] = [
    (
        "vggt-1b",
        "vggt_1b.poem",
        Vggt {
            layers: 24,
            cam_layers: 4,
            dim: 1024,
            head_dim: 64,
            patch: 14,
            grid_side: 37,
            dpt: [256, 512, 1024, 1024],
            dpt_feat: 256,
            dpt_mid1: 128,
            dpt_mid2: 32,
            track_feat: 128,
            track_dim: 384,
            track_layers: 6,
            track_in: 388,
            track_corr_in: 567,
            track_flow_out: 130,
            track_virtual: 64,
        },
    ),
    (
        "vggt-mini",
        "vggt_mini.poem",
        Vggt {
            layers: 2,
            cam_layers: 2,
            dim: 256,
            head_dim: 64,
            patch: 14,
            grid_side: 8,
            dpt: [64, 128, 256, 256],
            dpt_feat: 64,
            dpt_mid1: 32,
            dpt_mid2: 16,
            track_feat: 64,
            track_dim: 128,
            track_layers: 2,
            track_in: 132,
            track_corr_in: 192,
            track_flow_out: 66,
            track_virtual: 16,
        },
    ),
];

fn dims(id: &str) -> Vggt {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no VGGT `{id}`"))
        .2
}

#[test]
fn every_older_vggt_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("vggt", &entries, |id, dir, stored| {
        vggt_checkpoint(dir, &dims(id), stored)
    });
    // The release at bf16 and u4g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 3,
            by_target: 3,
            as_stored: 2,
        }
    );
}

#[test]
fn a_vggt_program_holds_the_family_s_negatives() {
    let c = dims("vggt-1b");
    negatives(&Negatives {
        entry: "vggt_1b.poem",
        other: "vggt_mini.poem",
        bf16: "vggt-1b-bf16-kv-bf16",
        quantized: "vggt-1b-u4g64-kv-bf16",
        fixture: &|dir, stored, edit| vggt_checkpoint_with(dir, &c, stored, edit),
        tensor: "aggregator.global_blocks.11.attn.qkv.weight",
        misshapen: &[3072, 512],
        // The older package refuses no dimensions.
        refused: None,
    });
}
