//! Depth Anything V2: every older `depth_anything2` deployment served by its
//! size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::depth_anything2::{
    DepthAnything2, depth_anything2_checkpoint, depth_anything2_checkpoint_with,
};

const SIZES: [(&str, &str, DepthAnything2); 4] = [
    (
        "depth-anything-v2-large",
        "depth_anything_v2_large.poem",
        depth(24, 1024, 4096, 37, [256, 512, 1024, 1024], 256),
    ),
    (
        "depth-anything-v2-base",
        "depth_anything_v2_base.poem",
        depth(12, 768, 3072, 37, [96, 192, 384, 768], 128),
    ),
    (
        "depth-anything-v2-small",
        "depth_anything_v2_small.poem",
        depth(12, 384, 1536, 37, [48, 96, 192, 384], 64),
    ),
    (
        "depth-anything2-mini",
        "depth_anything2_mini.poem",
        depth(4, 256, 512, 8, [64, 64, 128, 128], 64),
    ),
];

const fn depth(
    layers: u64,
    hidden: u64,
    inter: u64,
    grid_side: u64,
    neck: [u64; 4],
    fusion: u64,
) -> DepthAnything2 {
    DepthAnything2 {
        layers,
        hidden,
        inter,
        grid_side,
        neck,
        fusion,
        head: 32,
    }
}

fn dims(id: &str) -> DepthAnything2 {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no Depth Anything V2 `{id}`"))
        .2
}

#[test]
fn every_older_depth_anything2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("depth_anything2", &entries, |id, dir, stored| {
        depth_anything2_checkpoint(dir, &dims(id), stored)
    });
    // Three released sizes at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 7,
            by_target: 7,
            as_stored: 4,
        }
    );
}

#[test]
fn a_depth_anything2_program_holds_the_family_s_negatives() {
    let c = dims("depth-anything-v2-small");
    negatives(&Negatives {
        entry: "depth_anything_v2_small.poem",
        other: "depth_anything_v2_base.poem",
        bf16: "depth-anything-v2-small-bf16-kv-bf16",
        quantized: "depth-anything-v2-small-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| depth_anything2_checkpoint_with(dir, &c, stored, edit),
        tensor: "backbone.encoder.layer.5.mlp.fc1.weight",
        misshapen: &[1536, 192],
        refused: Some(("head_dim = 64", "head_dim = 48", "heads * head_dim")),
    });
}
