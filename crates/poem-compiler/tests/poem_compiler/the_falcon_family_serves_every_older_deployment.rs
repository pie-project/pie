//! The Falcon family's closure: every older deployment of the `falcon`
//! package is served by the program of its size (`lib/falcon.poem`), gated
//! weight by weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`) and, where a release stores it so (bf16), served as
//! stored, each over a fixture checkpoint of the size's widths.

use std::collections::BTreeMap;

use crate::equivalence::closure::{Gated, gate_family};
use crate::equivalence::falcon::{Falcon, falcon_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const D40B: Falcon = Falcon {
    vocab: 65024,
    hidden: 8192,
    layers: 60,
    q_heads: 128,
    kv_heads: 8,
    head_dim: 64,
    inter: 32768,
    single_ln: false,
    tied: true,
};

/// Each moved size's model id, the entry serving it, and its dimensions.
const MOVED: [(&str, &str, Falcon); 4] = [
    (
        "falcon-7b",
        "falcon_7b.poem",
        Falcon {
            hidden: 4544,
            layers: 32,
            q_heads: 71,
            kv_heads: 1,
            inter: 18176,
            single_ln: true,
            ..D40B
        },
    ),
    ("falcon-40b", "falcon_40b.poem", D40B),
    (
        "falcon-11b",
        "falcon_11b.poem",
        Falcon {
            hidden: 4096,
            q_heads: 32,
            head_dim: 128,
            inter: 16384,
            single_ln: true,
            tied: false,
            ..D40B
        },
    ),
    (
        "falcon1-mini",
        "falcon1_mini.poem",
        Falcon {
            vocab: 4096,
            hidden: 256,
            layers: 2,
            q_heads: 4,
            kv_heads: 1,
            inter: 1024,
            single_ln: true,
            ..D40B
        },
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Hf;

#[test]
fn every_older_falcon_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Falcon> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    let gated = gate_family(
        &["falcon"],
        &entries,
        None,
        Hf,
        |dtype| (dtype == poem::Dtype::Bf16).then_some(Hf),
        |dir, id, Hf| falcon_checkpoint(dir, &sizes[id], |_| {}),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 7,
            targeted: 7,
            stored: 4,
        }
    );
}

#[test]
fn a_grouped_qkv_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("falcon-40b-extent");
    let src = falcon_checkpoint(dir.path(), &D40B, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "transformer.h.5.self_attention.query_key_value.weight" {
                t.1 = vec![8192, 8192];
            }
        }
    });
    let why = gate(
        "falcon-40b-bf16-kv-bf16",
        "falcon_40b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.5.attn.qkv"), "{why}");
}

#[test]
fn norms_the_deployment_does_not_hold_are_caught() {
    // The 11B holds one norm a block, the 40B two: a 40B program over the
    // 11B's deployment parts at once.
    let why = gate("falcon-11b-bf16-kv-bf16", "falcon_40b.poem", None, None).unwrap_err();
    assert!(why.contains("falcon_40b.poem"), "{why}");
}

#[test]
fn a_bf16_checkpoint_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("falcon-40b-stored");
    let src = falcon_checkpoint(dir.path(), &D40B, |_| {});
    let why =
        gate_as_stored("falcon-40b-u4g64-kv-bf16", "falcon_40b.poem", &src, None).unwrap_err();
    assert!(why.contains("falcon_40b.poem"), "{why}");
}
