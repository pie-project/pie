//! DINOv2: every older `dino2` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::vision_encoders::dino2::{Dino2, dino2_checkpoint, dino2_checkpoint_with};
use crate::equivalence::{Scratch, gate};

const SIZES: [(&str, &str, Dino2); 7] = [
    (
        "dinov2-with-registers-large",
        "dinov2_with_registers_large.poem",
        dino(24, 1024, 4096, 37, 4, false),
    ),
    (
        "dinov2-with-registers-base",
        "dinov2_with_registers_base.poem",
        dino(12, 768, 3072, 37, 4, false),
    ),
    (
        "dinov2-with-registers-small",
        "dinov2_with_registers_small.poem",
        dino(12, 384, 1536, 37, 4, false),
    ),
    (
        "dinov2-with-registers-giant",
        "dinov2_with_registers_giant.poem",
        dino(40, 1536, 4096, 37, 4, true),
    ),
    (
        "dinov2-large",
        "dinov2_large.poem",
        dino(24, 1024, 4096, 37, 0, false),
    ),
    (
        "dinov2-base",
        "dinov2_base.poem",
        dino(12, 768, 3072, 37, 0, false),
    ),
    (
        "dino2-mini",
        "dino2_mini.poem",
        dino(2, 256, 512, 8, 4, false),
    ),
];

const fn dino(
    layers: u64,
    hidden: u64,
    inter: u64,
    grid_side: u64,
    registers: u64,
    swiglu: bool,
) -> Dino2 {
    Dino2 {
        layers,
        hidden,
        inter,
        patch: 14,
        grid_side,
        registers,
        swiglu,
        prefixed: false,
    }
}

fn dims(id: &str) -> Dino2 {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no DINOv2 `{id}`"))
        .2
}

#[test]
fn every_older_dino2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("dino2", &entries, |id, dir, stored| {
        dino2_checkpoint(dir, &dims(id), stored)
    });
    // Six released sizes at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 13,
            by_target: 13,
            as_stored: 7,
        }
    );
}

#[test]
fn an_encoder_under_its_model_s_prefix_is_read_as_the_older_reads_it() {
    let dir = Scratch::new("dino2-prefixed");
    let c = Dino2 {
        prefixed: true,
        ..dims("dinov2-with-registers-giant")
    };
    let src = dino2_checkpoint(dir.path(), &c, Stored::F32);
    let alike = gate(
        "dinov2-with-registers-giant-bf16-kv-bf16",
        "dinov2_with_registers_giant.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_checkpoint_of_another_kind_of_size_is_read_by_no_format() {
    // Registers where the size has none.
    let dir = Scratch::new("dino2-registers");
    let src = dino2_checkpoint(dir.path(), &dims("dinov2-with-registers-base"), Stored::F32);
    let why = gate(
        "dinov2-base-bf16-kv-bf16",
        "dinov2_base.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("does not import"), "{why}");
}

#[test]
fn a_dino2_program_holds_the_family_s_negatives() {
    let c = dims("dinov2-with-registers-small");
    negatives(&Negatives {
        entry: "dinov2_with_registers_small.poem",
        other: "dinov2_with_registers_base.poem",
        bf16: "dinov2-with-registers-small-bf16-kv-bf16",
        quantized: "dinov2-with-registers-small-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| dino2_checkpoint_with(dir, &c, stored, edit),
        tensor: "encoder.layer.5.mlp.fc1.weight",
        misshapen: &[1536, 192],
        refused: Some(("head_dim = 64", "head_dim = 48", "heads * head_dim")),
    });
}
