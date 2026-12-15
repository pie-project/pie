//! DINOv3: every older `dino3` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::vision_encoders::dino3::{
    Dino3, Swiglu, dino3_checkpoint, dino3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const SIZES: [(&str, &str, Dino3); 5] = [
    (
        "dinov3-vit-large-patch16",
        "dinov3_vit_large_patch16.poem",
        dino(24, 1024, 4096, None),
    ),
    (
        "dinov3-vit-base-patch16",
        "dinov3_vit_base_patch16.poem",
        dino(12, 768, 3072, None),
    ),
    (
        "dinov3-vit-small-patch16",
        "dinov3_vit_small_patch16.poem",
        dino(12, 384, 1536, None),
    ),
    (
        "dinov3-vit-giant-patch16",
        "dinov3_vit_giant_patch16.poem",
        dino(40, 4096, 8192, Some(Swiglu::Apart)),
    ),
    ("dino3-mini", "dino3_mini.poem", dino(2, 256, 512, None)),
];

const fn dino(layers: u64, hidden: u64, inter: u64, swiglu: Option<Swiglu>) -> Dino3 {
    Dino3 {
        layers,
        hidden,
        inter,
        registers: 4,
        swiglu,
    }
}

fn dims(id: &str) -> Dino3 {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no DINOv3 `{id}`"))
        .2
}

#[test]
fn every_older_dino3_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("dino3", &entries, |id, dir, stored| {
        dino3_checkpoint(dir, &dims(id), stored)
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
fn every_spelling_of_the_swiglu_is_read_as_the_older_reads_it() {
    for (spelling, swiglu) in [("w12", Swiglu::W12), ("packed fc1", Swiglu::Packed)] {
        let dir = Scratch::new("dino3-swiglu");
        let c = Dino3 {
            swiglu: Some(swiglu),
            ..dims("dinov3-vit-giant-patch16")
        };
        let src = dino3_checkpoint(dir.path(), &c, Stored::Bf16);
        let alike = gate(
            "dinov3-vit-giant-patch16-u8g64-kv-bf16",
            "dinov3_vit_giant_patch16.poem",
            Some(&src),
            None,
        )
        .unwrap_or_else(|e| panic!("{spelling}: {e}"));
        assert!(alike.contract, "{spelling}");
    }
}

#[test]
fn a_swiglu_checkpoint_is_refused_by_a_gelu_size() {
    let dir = Scratch::new("dino3-swiglu-gelu");
    let c = Dino3 {
        swiglu: Some(Swiglu::Apart),
        ..dims("dinov3-vit-large-patch16")
    };
    let src = dino3_checkpoint(dir.path(), &c, Stored::Bf16);
    let why = gate(
        "dinov3-vit-large-patch16-bf16-kv-bf16",
        "dinov3_vit_large_patch16.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("does not import"),
        "a SwiGLU checkpoint served as a GELU size: {why}"
    );
}

#[test]
fn a_swiglu_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("dino3-legs");
    let c = dims("dinov3-vit-giant-patch16");
    let src = dino3_checkpoint_with(dir.path(), &c, Stored::Bf16, |t| {
        for held in t.iter_mut().filter(|t| t.0 == "blocks.3.mlp.fc1_x.weight") {
            held.2 = "F32";
        }
    });
    let why = gate_as_stored(
        "dinov3-vit-giant-patch16-bf16-kv-bf16",
        "dinov3_vit_giant_patch16.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("holds one dtype"), "{why}");
}

#[test]
fn a_dino3_program_holds_the_family_s_negatives() {
    let c = dims("dinov3-vit-small-patch16");
    negatives(&Negatives {
        entry: "dinov3_vit_small_patch16.poem",
        other: "dinov3_vit_base_patch16.poem",
        bf16: "dinov3-vit-small-patch16-bf16-kv-bf16",
        quantized: "dinov3-vit-small-patch16-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| dino3_checkpoint_with(dir, &c, stored, edit),
        tensor: "blocks.5.attn.qkv.weight",
        misshapen: &[1152, 192],
        refused: Some(("head_dim = 64", "head_dim = 48", "heads * head_dim")),
    });
}
