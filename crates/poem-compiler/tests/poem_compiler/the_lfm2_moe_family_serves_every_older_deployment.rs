//! The LFM2 MoE family's closure: every older deployment of the `lfm2_moe`
//! package is served by the program of its size, read from a checkpoint of
//! the size's widths and depth as its release stores it (Transformers' bf16,
//! or mlx_lm's 4-bit export), gated weight by weight (`gate`), imported to
//! its one dtype as its target (`gate_by_target`) and served as stored
//! (`gate_as_stored`).

use poem::star::{Program, Source};
use poem_ir::ActQuant;

use crate::equivalence::altered::altered_gate;
use crate::equivalence::lfm2_moe::{
    Lfm2Moe, Lfm2MoeLayout, lfm2_moe_checkpoint, lfm2_moe_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

fn a2b(layers: u64) -> Lfm2Moe {
    Lfm2Moe {
        layers,
        vocab: 128_000,
        hidden: 2048,
        q_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        attn_layers: (0..40).filter(|l| l % 4 == 2).collect(),
        conv_width: 3,
        dense_layers: 2,
        dense_inter: 11776,
        experts: 64,
        moe_inter: 1536,
    }
}

fn a1b() -> Lfm2Moe {
    Lfm2Moe {
        layers: 24,
        vocab: 65536,
        hidden: 2048,
        q_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        attn_layers: vec![2, 6, 10, 14, 18, 21],
        conv_width: 3,
        dense_layers: 2,
        dense_inter: 7168,
        experts: 32,
        moe_inter: 1792,
    }
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry).unwrap()
}

const MINI: &str = "lfm2_moe_24b_a2b_mini.poem";

#[test]
fn every_older_lfm2_moe_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in crate::equivalence::retired::older_of("lfm2_moe") {
        let (entry, dims) = match d.model.id.as_str() {
            "lfm25-24b-a2b" => ("lfm2_moe_24b_a2b.poem", a2b(40)),
            // A miniature reads a deeper release's first layers.
            "lfm25-24b-a2b-mini" => (MINI, a2b(8)),
            "lfm2-8b-a1b" => ("lfm2_moe_8b_a1b.poem", a1b()),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let layout = match d.deploy.weights[0].dtype {
            poem::Dtype::Bf16 => Lfm2MoeLayout::Hf,
            poem::Dtype::U4g64 => Lfm2MoeLayout::MlxU4,
            other => panic!("`{}`: no release stores {other:?}", d.name),
        };
        let dir = Scratch::new("lfm2-moe");
        let src = lfm2_moe_checkpoint(dir.path(), &dims, layout);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        let dir = Scratch::new("lfm2-moe-target");
        let bf16 = lfm2_moe_checkpoint(dir.path(), &dims, Lfm2MoeLayout::Hf);
        let alike =
            gate_by_target(&d.name, entry, Some(&bf16), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        targeted += 1;
        let alike = gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        stored += 1;
    }
    assert_eq!((weighed, targeted, stored), (4, 4, 4));
}

#[test]
fn lfm2_moe_declares_its_groups() {
    let program = program(MINI);
    let groups = program.groups();
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["layers.0.conv.in_proj"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "proj");
    assert_eq!(groups["layers.2.mlp.gate"], "experts");
    assert_eq!(groups["layers.2.mlp.router"], "router");
    assert!(!groups.contains_key("layers.0.conv.w"), "{groups:?}");
    assert!(program.parts().next().is_none());
}

#[test]
fn an_lfm2_moe_entry_stating_a_wrong_width_is_caught() {
    for (from, to) in [
        ("moe_inter = 1536", "moe_inter = 1024"),
        ("top_k = 4", "top_k = 2"),
    ] {
        let why = altered_gate("lfm25-24b-a2b-mini-bf16-kv-bf16", MINI, |text| {
            assert_eq!(
                text.matches(from).count(),
                1,
                "the entry states `{from}` once"
            );
            text.replace(from, to)
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{to}: {why}");
    }
}

/// No LFM2 MoE deployment quantizes its activations, and none of its dtypes
/// (bf16, u4g64) forms an acted pair with e4m3 activations: a group's `act`
/// pairs with no member and reads its activations as they are.
#[test]
fn lfm2_moe_activations_pair_with_none_of_its_dtypes() {
    for deployment in [
        "lfm25-24b-a2b-mini-bf16-kv-bf16",
        "lfm25-24b-a2b-u4g64-kv-bf16",
    ] {
        let entry = if deployment.contains("mini") {
            MINI
        } else {
            "lfm2_moe_24b_a2b.poem"
        };
        let alike = gate_with(deployment, entry, None, None, |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert("experts".to_string(), ActQuant::E4m3 { gran: 128 });
        })
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.lanes >= 1, "{deployment}: {alike:?}");
    }
}

#[test]
fn an_lfm2_moe_checkpoint_missing_an_expert_is_refused() {
    let dir = Scratch::new("lfm2-moe-missing");
    let src = lfm2_moe_checkpoint_with(dir.path(), &a2b(8), Lfm2MoeLayout::Hf, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.3.feed_forward.experts.17.w3.weight");
    });
    let why = gate("lfm25-24b-a2b-mini-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains("experts.17.w3"), "{why}");
}

#[test]
fn an_lfm2_moe_quantized_plane_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.3.feed_forward.switch_mlp.up_proj.scales",
            vec![64, 1536, 16],
        ),
        // A projection's codes a row short of their scales (half as wide
        // would be 2-bit codes, a legible import).
        ("model.layers.2.self_attn.q_proj.weight", vec![2047, 256]),
    ] {
        let dir = Scratch::new("lfm2-moe-misshapen");
        let src = lfm2_moe_checkpoint_with(dir.path(), &a2b(40), Lfm2MoeLayout::MlxU4, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "lfm25-24b-a2b-u4g64-kv-bf16",
            "lfm2_moe_24b_a2b.poem",
            Some(&src),
            None,
        )
        .expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_lfm2_moe_release_served_as_its_4_bit_deployment_is_caught() {
    let dir = Scratch::new("lfm2-moe-stored-otherwise");
    let src = lfm2_moe_checkpoint(dir.path(), &a2b(40), Lfm2MoeLayout::Hf);
    let why = gate_as_stored(
        "lfm25-24b-a2b-u4g64-kv-bf16",
        "lfm2_moe_24b_a2b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("lfm2_moe_24b_a2b.poem"), "{why}");
}
