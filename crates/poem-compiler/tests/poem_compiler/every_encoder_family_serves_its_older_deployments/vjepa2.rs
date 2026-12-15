//! V-JEPA 2: every older `vjepa2` deployment served by its size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::clip::Tower;
use crate::equivalence::vision_encoders::vjepa2::{
    Vjepa2, vjepa2_checkpoint, vjepa2_checkpoint_with,
};

const fn tower(layers: u64, hidden: u64, inter: u64) -> Tower {
    Tower {
        layers,
        hidden,
        inter,
    }
}

const SIZES: [(&str, &str, Vjepa2); 3] = [
    (
        "vjepa2-vitl-fpc64-256",
        "vjepa2_vitl_fpc64_256.poem",
        Vjepa2 {
            encoder: tower(24, 1024, 4096),
            predictor: tower(12, 384, 1536),
            mask_tokens: 10,
        },
    ),
    (
        "vjepa2-vitg-fpc64-256",
        "vjepa2_vitg_fpc64_256.poem",
        Vjepa2 {
            encoder: tower(40, 1408, 6144),
            predictor: tower(12, 384, 1536),
            mask_tokens: 10,
        },
    ),
    (
        "vjepa2-mini",
        "vjepa2_mini.poem",
        Vjepa2 {
            encoder: tower(2, 256, 512),
            predictor: tower(2, 128, 256),
            mask_tokens: 10,
        },
    ),
];

fn dims(id: &str) -> Vjepa2 {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no V-JEPA 2 `{id}`"))
        .2
}

#[test]
fn every_older_vjepa2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("vjepa2", &entries, |id, dir, stored| {
        vjepa2_checkpoint(dir, &dims(id), stored)
    });
    // Two released sizes at bf16 and u4g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 5,
            by_target: 5,
            as_stored: 3,
        }
    );
}

#[test]
fn a_vjepa2_program_holds_the_family_s_negatives() {
    let c = dims("vjepa2-vitl-fpc64-256");
    negatives(&Negatives {
        entry: "vjepa2_vitl_fpc64_256.poem",
        other: "vjepa2_vitg_fpc64_256.poem",
        bf16: "vjepa2-vitl-fpc64-256-bf16-kv-bf16",
        quantized: "vjepa2-vitl-fpc64-256-u4g64-kv-bf16",
        fixture: &|dir, stored, edit| vjepa2_checkpoint_with(dir, &c, stored, edit),
        tensor: "predictor.layer.3.mlp.fc1.weight",
        misshapen: &[1536, 192],
        // The older package refuses no dimensions.
        refused: None,
    });
}
