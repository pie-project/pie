//! The Gemma families: each read whole from a release of its smallest size,
//! named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// A Gemma layer's four norms under `n`, each `width` wide.
fn norms(t: &mut Tensors, n: &str, width: usize) {
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        t.put(format!("{n}{norm}.weight"), &[width]);
    }
}

/// A gated MLP under `n`: `inter` wide over `width`.
fn mlp(t: &mut Tensors, n: &str, width: usize, inter: usize) {
    t.linear(format!("{n}mlp.gate_proj"), inter, width);
    t.linear(format!("{n}mlp.up_proj"), inter, width);
    t.linear(format!("{n}mlp.down_proj"), width, inter);
}

/// An attention under `n`: `q` and `kv` heads of `hd` over `width`, its q
/// and k normed where `normed`.
fn attn(t: &mut Tensors, n: &str, width: usize, q: usize, kv: usize, hd: usize, normed: bool) {
    if normed {
        t.put(format!("{n}self_attn.q_norm.weight"), &[hd]);
        t.put(format!("{n}self_attn.k_norm.weight"), &[hd]);
    }
    t.linear(format!("{n}self_attn.q_proj"), q * hd, width);
    t.linear(format!("{n}self_attn.k_proj"), kv * hd, width);
    t.linear(format!("{n}self_attn.v_proj"), kv * hd, width);
    t.linear(format!("{n}self_attn.o_proj"), width, q * hd);
}

#[test]
fn gemma2_reads_a_release_whole() {
    // Gemma 2 2B cut to two layers.
    let (vocab, h, layers, q, kv, hd, inter) = (256_000, 2304, 2, 8, 4, 256, 9216);
    let mut t = Tensors::new("model.");
    t.put("embed_tokens.weight", &[vocab, h]);
    t.put("norm.weight", &[h]);
    for l in 0..layers {
        let n = format!("layers.{l}.");
        norms(&mut t, &n, h);
        attn(&mut t, &n, h, q, kv, hd, false);
        mlp(&mut t, &n, h, inter);
    }
    reads_whole("gemma2.poem", &["layers=2", "size=2b"], &t.release());
}

#[test]
fn gemma3_reads_a_release_whole() {
    // Gemma 3 4B's trunk cut to two layers, beside its whole SigLIP tower.
    let (vocab, h, layers, q, kv, hd, inter) = (262_208, 2560, 2, 8, 4, 256, 10240);
    let (depth, th, ti, side) = (27, 1152, 4304, 896 / 14);
    let mut t = Tensors::new("language_model.model.");
    t.put("embed_tokens.weight", &[vocab, h]);
    t.put("norm.weight", &[h]);
    for l in 0..layers {
        let n = format!("layers.{l}.");
        norms(&mut t, &n, h);
        attn(&mut t, &n, h, q, kv, hd, true);
        mlp(&mut t, &n, h, inter);
    }
    t.under("vision_tower.vision_model.");
    // 14-pixel patches, as SigLIP's convolution stores them.
    t.put("embeddings.patch_embedding.weight", &[th, 3, 14, 14]);
    t.put("embeddings.patch_embedding.bias", &[th]);
    t.put("embeddings.position_embedding.weight", &[side * side, th]);
    t.norm("post_layernorm", th);
    for l in 0..depth {
        let n = format!("encoder.layers.{l}.");
        t.norm(format!("{n}layer_norm1"), th);
        for leg in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.biased(format!("{n}self_attn.{leg}"), th, th);
        }
        t.norm(format!("{n}layer_norm2"), th);
        t.biased(format!("{n}mlp.fc1"), ti, th);
        t.biased(format!("{n}mlp.fc2"), th, ti);
    }
    t.under("multi_modal_projector.");
    t.put("mm_soft_emb_norm.weight", &[th]);
    // Stored input-major: the program reads it turned.
    t.put("mm_input_projection_weight", &[th, h]);
    reads_whole("gemma3.poem", &["layers=2", "size=4b"], &t.release());
}

const HEAD_DIM: usize = 256;
const GLOBAL_HEAD_DIM: usize = 512;

#[test]
fn gemma4_reads_a_release_whole() {
    // E2B's first two layers: per-layer embeddings, no shared tail, no tower.
    let (vocab, h, layers, q, kv, global_kv, inter, full_every, ple) =
        (262_144, 1536, 2, 8, 1, 1, 6144, 5, 256);
    let mut t = Tensors::new("model.language_model.");
    t.put("embed_tokens.weight", &[vocab, h]);
    t.put("norm.weight", &[h]);
    for l in 0..layers {
        let n = format!("layers.{l}.");
        let global = l % full_every == full_every - 1;
        let (hd, kv) = if global {
            (GLOBAL_HEAD_DIM, global_kv)
        } else {
            (HEAD_DIM, kv)
        };
        norms(&mut t, &n, h);
        attn(&mut t, &n, h, q, kv, hd, true);
        mlp(&mut t, &n, h, inter);
        t.put(format!("{n}layer_scalar"), &[1]);
        t.linear(format!("{n}per_layer_input_gate"), ple, h);
        t.linear(format!("{n}per_layer_projection"), h, ple);
        t.put(format!("{n}post_per_layer_input_norm.weight"), &[h]);
    }
    t.linear("per_layer_model_projection", layers * ple, h);
    t.put("per_layer_projection_norm.weight", &[ple]);
    t.put("embed_tokens_per_layer.weight", &[vocab, layers * ple]);
    reads_whole(
        "gemma4.poem",
        &["size=e2b", "layers=2", "vision=false"],
        &t.release(),
    );
}

#[test]
fn gemma4_diffusion_reads_a_release_whole() {
    // Its one size's first six layers (the sixth global), four experts.
    let (vocab, h, layers, q, kv, global_kv, inter, full_every) =
        (262144, 2816, 6, 16, 8, 2, 2112, 6);
    let (experts, moe_inter) = (4, 704);
    let mut t = Tensors::new("model.decoder.");
    t.put("embed_tokens.weight", &[vocab, h]);
    t.put("norm.weight", &[h]);
    for l in 0..layers {
        let n = format!("layers.{l}.");
        let global = l % full_every == full_every - 1;
        let (hd, kv) = if global {
            (GLOBAL_HEAD_DIM, global_kv)
        } else {
            (HEAD_DIM, kv)
        };
        norms(&mut t, &n, h);
        for norm in [
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
        ] {
            t.put(format!("{n}{norm}.weight"), &[h]);
        }
        attn(&mut t, &n, h, q, kv, hd, true);
        mlp(&mut t, &n, h, inter);
        t.put(format!("{n}layer_scalar"), &[1]);
        t.put(format!("{n}router.scale"), &[h]);
        t.linear(format!("{n}router.proj"), experts, h);
        t.put(format!("{n}router.per_expert_scale"), &[experts]);
        t.put(
            format!("{n}experts.gate_up_proj"),
            &[experts, 2 * moe_inter, h],
        );
        t.put(format!("{n}experts.down_proj"), &[experts, h, moe_inter]);
    }
    t.put("self_conditioning.pre_norm.weight", &[h]);
    mlp_named(&mut t, "self_conditioning.", h, inter);
    reads_whole(
        "gemma4_diffusion.poem",
        &["size=26b_a4b", "layers=6", "experts=4"],
        &t.release(),
    );
}

/// A gated MLP's legs straight under `n` (no `mlp.`).
fn mlp_named(t: &mut Tensors, n: &str, width: usize, inter: usize) {
    t.linear(format!("{n}gate_proj"), inter, width);
    t.linear(format!("{n}up_proj"), inter, width);
    t.linear(format!("{n}down_proj"), width, inter);
}
