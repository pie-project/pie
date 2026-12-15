//! The Phi-2 and Phi-4 families' closure: every older deployment of the
//! `phi2` and `phi4` packages is served by the program of its size
//! (`lib/phi2.poem`, `lib/phi4.poem`), gated weight by weight (`gate`),
//! imported to its one dtype as its target (`gate_by_target`) and, where a
//! release stores it so (bf16), served as stored, each over a fixture
//! checkpoint of the size's widths.

use std::collections::BTreeMap;

use crate::equivalence::closure::{Gated, gate_family};
use crate::equivalence::phi::{Phi, phi2_checkpoint, phi4_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const PHI2: Phi = Phi {
    vocab: 51200,
    hidden: 2560,
    layers: 32,
    q_heads: 32,
    kv_heads: 32,
    head_dim: 80,
    inter: 10240,
    tied: false,
};

const PHI4_MINI_SIM: Phi = Phi {
    vocab: 32768,
    hidden: 1024,
    layers: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 128,
    inter: 2048,
    tied: true,
};

/// Each moved size's model id, the entry serving it, and its dimensions.
const MOVED: [(&str, &str, Phi); 5] = [
    ("phi2", "phi2_2p7b.poem", PHI2),
    (
        "phi2-mini",
        "phi2_mini.poem",
        Phi {
            vocab: 4096,
            hidden: 256,
            layers: 2,
            q_heads: 4,
            kv_heads: 4,
            head_dim: 64,
            inter: 1024,
            tied: false,
        },
    ),
    (
        "phi4-14b",
        "phi4_14b.poem",
        Phi {
            vocab: 100_352,
            hidden: 5120,
            layers: 40,
            q_heads: 40,
            kv_heads: 10,
            head_dim: 128,
            inter: 17920,
            tied: false,
        },
    ),
    (
        "phi4-mini-3.8b",
        "phi4_mini_3p8b.poem",
        Phi {
            vocab: 200_064,
            hidden: 3072,
            layers: 32,
            q_heads: 24,
            kv_heads: 8,
            head_dim: 128,
            inter: 8192,
            tied: true,
        },
    ),
    ("phi4-mini-sim", "phi4_mini_sim.poem", PHI4_MINI_SIM),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Hf;

fn released(dtype: poem::Dtype) -> Option<Hf> {
    (dtype == poem::Dtype::Bf16).then_some(Hf)
}

fn closure(package: &str) -> Gated {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Phi> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    let phi2 = package == "phi2";
    gate_family(&[package], &entries, None, Hf, released, |dir, id, Hf| {
        if phi2 {
            phi2_checkpoint(dir, &sizes[id], |_| {})
        } else {
            phi4_checkpoint(dir, &sizes[id], |_| {})
        }
    })
}

#[test]
fn every_older_phi_2_deployment_is_served_by_its_size_s_program() {
    assert_eq!(
        closure("phi2"),
        Gated {
            weighed: 3,
            targeted: 3,
            stored: 2,
        }
    );
}

#[test]
fn every_older_phi_4_deployment_is_served_by_its_size_s_program() {
    assert_eq!(
        closure("phi4"),
        Gated {
            weighed: 8,
            targeted: 8,
            stored: 5,
        }
    );
}

#[test]
fn a_rotation_the_deployment_does_not_turn_is_caught() {
    // Phi-4-mini's LongRoPE against the simulation's unstretched rotation:
    // other widths too, but the program is caught either way.
    let why = gate(
        "phi4-mini-sim-bf16-kv-bf16",
        "phi4_mini_3p8b.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("phi4_mini_3p8b.poem"), "{why}");
}

#[test]
fn a_fused_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("phi4-sim-extent");
    let src = phi4_checkpoint(dir.path(), &PHI4_MINI_SIM, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "model.layers.1.self_attn.qkv_proj.weight" {
                t.1 = vec![1024, 1024];
            }
        }
    });
    let why = gate(
        "phi4-mini-sim-bf16-kv-bf16",
        "phi4_mini_sim.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.1.attn."), "{why}");
}

#[test]
fn a_checkpoint_missing_a_bias_is_refused() {
    let dir = Scratch::new("phi2-missing");
    let src = phi2_checkpoint(dir.path(), &PHI2, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.7.mlp.fc1.bias");
    });
    let why = gate("phi2-bf16-kv-bf16", "phi2_2p7b.poem", Some(&src), None).unwrap_err();
    assert!(why.contains("model.layers.7.mlp.fc1.bias"), "{why}");
}

#[test]
fn a_bf16_checkpoint_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("phi2-stored");
    let src = phi2_checkpoint(dir.path(), &PHI2, |_| {});
    let why = gate_as_stored("phi2-u4g64-kv-bf16", "phi2_2p7b.poem", &src, None).unwrap_err();
    assert!(why.contains("phi2_2p7b.poem"), "{why}");
}
