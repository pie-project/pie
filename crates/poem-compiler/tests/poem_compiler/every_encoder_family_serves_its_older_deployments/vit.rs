//! ViT: every older `vit` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::vision_encoders::vit::{Vit, vit_checkpoint, vit_checkpoint_with};
use crate::equivalence::{Scratch, gate};

const SIZES: [(&str, &str, Vit); 4] = [
    (
        "vit-base-patch16-224",
        "vit_base_patch16_224.poem",
        vit(12, 768, 3072, 16, 14),
    ),
    (
        "vit-large-patch16-224",
        "vit_large_patch16_224.poem",
        vit(24, 1024, 4096, 16, 14),
    ),
    (
        "vit-huge-patch14-224",
        "vit_huge_patch14_224.poem",
        vit(32, 1280, 5120, 14, 16),
    ),
    ("vit-mini", "vit_mini.poem", vit(2, 256, 512, 16, 8)),
];

const fn vit(layers: u64, hidden: u64, inter: u64, patch: u64, grid_side: u64) -> Vit {
    Vit {
        layers,
        hidden,
        inter,
        patch,
        grid_side,
        classes: 1000,
        prefixed: true,
    }
}

fn dims(id: &str) -> Vit {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no ViT `{id}`"))
        .2
}

#[test]
fn every_older_vit_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("vit", &entries, |id, dir, stored| {
        vit_checkpoint(dir, &dims(id), stored)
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
fn a_bare_encoder_beside_its_classifier_is_read_as_the_older_reads_it() {
    let dir = Scratch::new("vit-bare");
    let c = Vit {
        prefixed: false,
        ..dims("vit-base-patch16-224")
    };
    let src = vit_checkpoint(dir.path(), &c, Stored::F32);
    let alike = gate(
        "vit-base-patch16-224-bf16-kv-bf16",
        "vit_base_patch16_224.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_vit_program_holds_the_family_s_negatives() {
    let c = dims("vit-base-patch16-224");
    negatives(&Negatives {
        entry: "vit_base_patch16_224.poem",
        other: "vit_large_patch16_224.poem",
        bf16: "vit-base-patch16-224-bf16-kv-bf16",
        quantized: "vit-base-patch16-224-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| vit_checkpoint_with(dir, &c, stored, edit),
        tensor: "vit.encoder.layer.3.intermediate.dense.weight",
        misshapen: &[3072, 384],
        refused: Some(("head_dim = 64", "head_dim = 72", "heads * head_dim")),
    });
}
