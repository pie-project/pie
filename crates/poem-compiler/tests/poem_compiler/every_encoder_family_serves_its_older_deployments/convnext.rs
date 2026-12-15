//! ConvNeXt: every older `convnext` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::vision_encoders::convnext::{
    Convnext, ConvnextLayout, convnext_checkpoint, convnext_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_by_target};

const SIZES: [(&str, &str, Convnext); 5] = [
    (
        "convnext-tiny",
        "convnext_tiny.poem",
        net([3, 3, 9, 3], [96, 192, 384, 768]),
    ),
    (
        "convnext-small",
        "convnext_small.poem",
        net([3, 3, 27, 3], [96, 192, 384, 768]),
    ),
    (
        "convnext-base",
        "convnext_base.poem",
        net([3, 3, 27, 3], [128, 256, 512, 1024]),
    ),
    (
        "convnext-large",
        "convnext_large.poem",
        net([3, 3, 27, 3], [192, 384, 768, 1536]),
    ),
    (
        "convnext-mini",
        "convnext_mini.poem",
        net([1, 1, 2, 1], [64, 128, 128, 256]),
    ),
];

const fn net(depths: [u64; 4], dims: [u64; 4]) -> Convnext {
    Convnext {
        depths,
        dims,
        classes: 1000,
    }
}

fn dims(id: &str) -> Convnext {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no ConvNeXt `{id}`"))
        .2
}

#[test]
fn every_older_convnext_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("convnext", &entries, |id, dir, stored| {
        convnext_checkpoint(dir, &dims(id), ConvnextLayout::Timm, stored)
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
fn a_transformers_checkpoint_is_read_as_the_older_reads_it() {
    for prefixed in [true, false] {
        let dir = Scratch::new("convnext-hf");
        let src = convnext_checkpoint(
            dir.path(),
            &dims("convnext-tiny"),
            ConvnextLayout::Hf(prefixed),
            Stored::F32,
        );
        for deployment in ["convnext-tiny-bf16-kv-bf16", "convnext-tiny-u8g64-kv-bf16"] {
            let alike = gate(deployment, "convnext_tiny.poem", Some(&src), None)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract);
            gate_by_target(deployment, "convnext_tiny.poem", Some(&src), None)
                .unwrap_or_else(|e| panic!("{e}"));
        }
    }
}

#[test]
fn a_checkpoint_of_another_depth_is_read_by_no_format() {
    let dir = Scratch::new("convnext-depth");
    let src = convnext_checkpoint(
        dir.path(),
        &dims("convnext-small"),
        ConvnextLayout::Timm,
        Stored::F32,
    );
    let why = gate(
        "convnext-tiny-bf16-kv-bf16",
        "convnext_tiny.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("does not import"), "{why}");
}

#[test]
fn a_convnext_program_holds_the_family_s_negatives() {
    let c = dims("convnext-base");
    negatives(&Negatives {
        entry: "convnext_base.poem",
        other: "convnext_large.poem",
        bf16: "convnext-base-bf16-kv-bf16",
        quantized: "convnext-base-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| {
            convnext_checkpoint_with(dir, &c, ConvnextLayout::Timm, stored, edit)
        },
        tensor: "stages.2.blocks.7.mlp.fc1.weight",
        misshapen: &[2048, 256],
        // The older package refuses no dimensions.
        refused: None,
    });
}
