//! Two releases as their makers publish them, beside the spelling each
//! importer read first. Meta's DINOv3 (transformers' `DINOv3ViTModel`) holds
//! `layer.{l}.*`, its queries, keys and values apart: they land as the one
//! projection timm's file holds. LeRobot's `pi0` holds every tensor of
//! `pi0_base` under `model.`: each lands the same. Checked byte for byte.

use crate::release_values::{Held, Scratch, bytes, imported_of_parts, plane, seed, write_sparse};

const DIM: u64 = 384;

/// The first block of DINOv3 small, and what lies about it.
fn dino3() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: &str, shape: &[u64]| t.push((name.into(), shape.to_vec(), "BF16"));
    put("embeddings.cls_token", &[1, 1, DIM]);
    put("embeddings.mask_token", &[1, 1, DIM]);
    put("embeddings.register_tokens", &[1, 4, DIM]);
    put("embeddings.patch_embeddings.weight", &[DIM, 3, 16, 16]);
    put("embeddings.patch_embeddings.bias", &[DIM]);
    for leg in ["q", "k", "v", "o"] {
        put(&format!("layer.0.attention.{leg}_proj.weight"), &[DIM, DIM]);
        if leg != "k" {
            put(&format!("layer.0.attention.{leg}_proj.bias"), &[DIM]);
        }
    }
    put("layer.0.mlp.up_proj.weight", &[4 * DIM, DIM]);
    put("layer.0.mlp.up_proj.bias", &[4 * DIM]);
    put("layer.0.mlp.down_proj.weight", &[DIM, 4 * DIM]);
    put("layer.0.mlp.down_proj.bias", &[DIM]);
    for n in 1..=2 {
        put(&format!("layer.0.layer_scale{n}.lambda1"), &[DIM]);
        put(&format!("layer.0.norm{n}.weight"), &[DIM]);
        put(&format!("layer.0.norm{n}.bias"), &[DIM]);
    }
    put("norm.weight", &[DIM]);
    put("norm.bias", &[DIM]);
    t
}

#[test]
fn dino3_lands_its_makers_projections_as_one() {
    let dir = Scratch::new("dino3-published");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &dino3());
    let legs = ["q", "k", "v"].map(|leg| format!("layer.0.attention.{leg}_proj.weight"));
    let up = "layer.0.mlp.up_proj.weight";
    for (n, name) in legs.iter().map(String::as_str).chain([up]).enumerate() {
        seed(&file, name, |i| ((i + 37 * n) % 251) as u8);
    }
    let sink = imported_of_parts(
        crate::programs::program("dino3(size=small,layers=1).poem"),
        poem::Dtype::Bf16,
        &[],
        &dir.0,
        &["encoder.blocks.0.qkv", "encoder.blocks.0.mlp.fc1.w"],
    );
    let joined = legs.map(|leg| bytes(&file, &leg)).concat();
    assert!(
        plane(&sink, "encoder.blocks.0.qkv") == joined.as_slice(),
        "the queries, keys and values land as one projection, in that order"
    );
    assert!(plane(&sink, "encoder.blocks.0.mlp.fc1.w") == bytes(&file, up).as_slice());
}

/// The first layer of Pi0 without its picture tower, each name under `p`.
fn pi0(p: &str) -> Vec<Held> {
    let (vlm, expert) = (2048u64, 1024u64);
    let mut t: Vec<Held> = Vec::new();
    let mut put =
        |name: String, shape: &[u64]| t.push((p.to_string() + &name, shape.to_vec(), "BF16"));
    for (stem, rows, cols) in [
        ("state_proj", expert, 32),
        ("action_in_proj", expert, 32),
        ("action_time_mlp_in", expert, 2 * expert),
        ("action_time_mlp_out", expert, expert),
        ("action_out_proj", 32, expert),
    ] {
        put(format!("{stem}.weight"), &[rows, cols]);
        put(format!("{stem}.bias"), &[rows]);
    }
    let q = "paligemma_with_expert";
    put(format!("{q}.paligemma.lm_head.weight"), &[257_152, vlm]);
    for (tower, dim, inner) in [
        ("paligemma.model.language_model", vlm, 16_384u64),
        ("gemma_expert.model", expert, 4096),
    ] {
        put(format!("{q}.{tower}.norm.weight"), &[dim]);
        let mut n =
            |leaf: &str, shape: &[u64]| put(format!("{q}.{tower}.layers.0.{leaf}.weight"), shape);
        n("input_layernorm", &[dim]);
        n("post_attention_layernorm", &[dim]);
        n("self_attn.q_proj", &[2048, dim]);
        n("self_attn.k_proj", &[256, dim]);
        n("self_attn.v_proj", &[256, dim]);
        n("self_attn.o_proj", &[dim, 2048]);
        n("mlp.gate_proj", &[inner, dim]);
        n("mlp.up_proj", &[inner, dim]);
        n("mlp.down_proj", &[dim, inner]);
    }
    t
}

#[test]
fn pi0_lands_alike_bare_and_under_its_policys_prefix() {
    for p in ["", "model."] {
        let dir = Scratch::new("pi0-published");
        let file = dir.0.join("model.safetensors");
        write_sparse(&file, &pi0(p));
        let landed = [
            ("action_in_proj.weight", "action_in_proj.w"),
            (
                "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.o_proj.weight",
                "layers.0.exp_o",
            ),
        ];
        for (n, (name, _)) in landed.iter().enumerate() {
            seed(&file, &format!("{p}{name}"), |i| ((i + 37 * n) % 251) as u8);
        }
        let sink = imported_of_parts(
            crate::programs::program("pi0(layers=1).poem"),
            poem::Dtype::Bf16,
            &[],
            &dir.0,
            &landed.map(|(_, at)| at),
        );
        for (name, at) in landed {
            assert!(
                plane(&sink, at) == bytes(&file, &format!("{p}{name}")).as_slice(),
                "`{p}{name}` lands as `{at}`, as stored"
            );
        }
    }
}
