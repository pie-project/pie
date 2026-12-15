//! CLIP: every older `clip` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::vision_encoders::clip::{
    Clip, Tower, clip_checkpoint, clip_checkpoint_with,
};
use crate::equivalence::{Scratch, gate};

const fn tower(layers: u64, hidden: u64, inter: u64) -> Tower {
    Tower {
        layers,
        hidden,
        inter,
    }
}

const SIZES: [(&str, &str, Clip); 4] = [
    (
        "clip-vit-large-patch14",
        "clip_vit_large_patch14.poem",
        clip(
            49408,
            tower(12, 768, 3072),
            tower(24, 1024, 4096),
            14,
            16,
            768,
        ),
    ),
    (
        "clip-vit-large-patch14-336",
        "clip_vit_large_patch14_336.poem",
        clip(
            49408,
            tower(12, 768, 3072),
            tower(24, 1024, 4096),
            14,
            24,
            768,
        ),
    ),
    (
        "clip-vit-base-patch32",
        "clip_vit_base_patch32.poem",
        clip(
            49408,
            tower(12, 512, 2048),
            tower(12, 768, 3072),
            32,
            7,
            512,
        ),
    ),
    (
        "clip-mini",
        "clip_mini.poem",
        clip(4096, tower(2, 256, 512), tower(2, 256, 512), 16, 8, 256),
    ),
];

const fn clip(
    vocab: u64,
    text: Tower,
    vision: Tower,
    patch: u64,
    grid_side: u64,
    proj_dim: u64,
) -> Clip {
    Clip {
        vocab,
        text,
        vision,
        patch,
        grid_side,
        max_pos: 77,
        proj_dim,
        layrnorm: true,
    }
}

fn dims(id: &str) -> Clip {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no CLIP `{id}`"))
        .2
}

#[test]
fn every_older_clip_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("clip", &entries, |id, dir, stored| {
        clip_checkpoint(dir, &dims(id), stored)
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
fn a_first_norm_spelled_otherwise_is_read_as_the_older_reads_it() {
    let dir = Scratch::new("clip-layernorm");
    let c = Clip {
        layrnorm: false,
        ..dims("clip-vit-base-patch32")
    };
    let src = clip_checkpoint(dir.path(), &c, Stored::F32);
    let alike = gate(
        "clip-vit-base-patch32-bf16-kv-bf16",
        "clip_vit_base_patch32.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_clip_program_holds_the_family_s_negatives() {
    let c = dims("clip-vit-large-patch14");
    negatives(&Negatives {
        entry: "clip_vit_large_patch14.poem",
        other: "clip_vit_large_patch14_336.poem",
        bf16: "clip-vit-large-patch14-bf16-kv-bf16",
        quantized: "clip-vit-large-patch14-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| clip_checkpoint_with(dir, &c, stored, edit),
        tensor: "text_model.encoder.layers.4.mlp.fc1.weight",
        misshapen: &[3072, 384],
        refused: Some(("t_head_dim = 64", "t_head_dim = 32", "t_heads * t_head_dim")),
    });
}
