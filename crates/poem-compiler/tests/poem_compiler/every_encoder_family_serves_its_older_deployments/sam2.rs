//! SAM 2.1: every older `sam2` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::sam2::{Sam2, sam2_checkpoint, sam2_checkpoint_with};

const fn hiera(dims: [u64; 4], blocks: [u64; 4], background: u64) -> Sam2 {
    Sam2 {
        dims,
        blocks,
        window: 8,
        background,
        fpn: 256,
        dec: 256,
        dec_layers: 2,
        dec_mlp: 2048,
        mem: 256,
        mem_kv: 64,
        mem_layers: 4,
        mem_ffn: 2048,
        mem_enc: 256,
        mem_out: 64,
        fuser_layers: 2,
        fuser_inter: 1024,
    }
}

const SIZES: [(&str, &str, Sam2); 5] = [
    (
        "sam2.1-hiera-large",
        "sam2p1_hiera_large.poem",
        hiera([144, 288, 576, 1152], [2, 6, 36, 4], 7),
    ),
    (
        "sam2.1-hiera-base-plus",
        "sam2p1_hiera_base_plus.poem",
        hiera([112, 224, 448, 896], [2, 3, 16, 3], 14),
    ),
    (
        "sam2.1-hiera-small",
        "sam2p1_hiera_small.poem",
        hiera([96, 192, 384, 768], [1, 2, 11, 2], 7),
    ),
    (
        "sam2.1-hiera-tiny",
        "sam2p1_hiera_tiny.poem",
        hiera([96, 192, 384, 768], [1, 2, 7, 2], 7),
    ),
    (
        "sam2-mini",
        "sam2_mini.poem",
        Sam2 {
            dims: [64, 128, 192, 256],
            blocks: [1, 1, 2, 1],
            window: 8,
            background: 7,
            fpn: 128,
            dec: 128,
            dec_layers: 1,
            dec_mlp: 256,
            mem: 128,
            mem_kv: 64,
            mem_layers: 1,
            mem_ffn: 256,
            mem_enc: 128,
            mem_out: 64,
            fuser_layers: 1,
            fuser_inter: 256,
        },
    ),
];

fn dims(id: &str) -> Sam2 {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no SAM 2.1 `{id}`"))
        .2
}

#[test]
fn every_older_sam2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("sam2", &entries, |id, dir, stored| {
        sam2_checkpoint(dir, &dims(id), stored)
    });
    // Four released sizes at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 9,
            by_target: 9,
            as_stored: 5,
        }
    );
}

#[test]
fn a_sam2_program_holds_the_family_s_negatives() {
    let c = dims("sam2.1-hiera-tiny");
    negatives(&Negatives {
        entry: "sam2p1_hiera_tiny.poem",
        other: "sam2p1_hiera_small.poem",
        bf16: "sam2.1-hiera-tiny-bf16-kv-bf16",
        quantized: "sam2.1-hiera-tiny-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| sam2_checkpoint_with(dir, &c, stored, edit),
        tensor: "memory_attention.layers.2.cross_attn_image.k_proj.weight",
        misshapen: &[256, 128],
        // The older package refuses no dimensions.
        refused: None,
    });
}
