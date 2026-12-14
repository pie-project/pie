//! Chronos-Bolt: every older `chronos` deployment served by its size's
//! program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::chronos::{
    Chronos, chronos_checkpoint, chronos_checkpoint_with,
};

const SIZES: [(&str, &str, Chronos); 5] = [
    (
        "chronos-bolt-base",
        "chronos_bolt_base.poem",
        bolt(12, 768, 3072, 12),
    ),
    (
        "chronos-bolt-small",
        "chronos_bolt_small.poem",
        bolt(6, 512, 2048, 8),
    ),
    (
        "chronos-bolt-mini",
        "chronos_bolt_mini.poem",
        bolt(4, 384, 1536, 6),
    ),
    (
        "chronos-bolt-tiny",
        "chronos_bolt_tiny.poem",
        bolt(4, 256, 1024, 4),
    ),
    ("chronos-mini", "chronos_mini.poem", bolt(2, 256, 512, 4)),
];

const fn bolt(layers: u64, d_model: u64, d_ff: u64, heads: u64) -> Chronos {
    Chronos {
        layers,
        d_model,
        d_ff,
        heads,
    }
}

fn dims(id: &str) -> Chronos {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no Chronos-Bolt `{id}`"))
        .2
}

#[test]
fn every_older_chronos_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("chronos", &entries, |id, dir, stored| {
        chronos_checkpoint(dir, &dims(id), stored)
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
fn a_chronos_program_holds_the_family_s_negatives() {
    let c = dims("chronos-bolt-small");
    negatives(&Negatives {
        entry: "chronos_bolt_small.poem",
        other: "chronos_bolt_base.poem",
        bf16: "chronos-bolt-small-bf16-kv-bf16",
        quantized: "chronos-bolt-small-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| chronos_checkpoint_with(dir, &c, stored, edit),
        tensor: "decoder.block.3.layer.1.EncDecAttention.k.weight",
        misshapen: &[512, 256],
        // The older package refuses no dimensions.
        refused: None,
    });
}
