//! Florence-2 and Muse Glimmer 1.5: each read whole from a release of one of
//! its sizes, named as its published release names its tensors.

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// A tensor of a release: its name and shape.
type Held = (String, Vec<usize>);

/// `held`, each stored bf16, as a release.
fn written(held: Vec<Held>) -> Release {
    let mut t = Tensors::new("").at(Dtype::BF16);
    for (name, shape) in held {
        t.put(name, &shape);
    }
    t.release()
}

/// A weight `[shape]` and its bias `[shape[0]]` under `stem`.
fn biased(put: &mut dyn FnMut(String, Vec<usize>), stem: String, shape: Vec<usize>) {
    let rows = shape[0];
    put(format!("{stem}.weight"), shape);
    put(format!("{stem}.bias"), vec![rows]);
}

#[test]
fn florence2_reads_microsoft_s_release_whole() {
    let (vocab, d, ffn, layers, max_pos) = (51_289, 768, 3072, 2, 1024);
    let (dims, depths, pos_max) = ([128, 256, 512, 1024], [1, 1, 9, 1], 50);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let lm = "language_model.model.";
    put(format!("{lm}shared.weight"), vec![vocab, d]);
    put("language_model.final_logits_bias".into(), vec![1, vocab]);
    for side in ["encoder", "decoder"] {
        put(
            format!("{lm}{side}.embed_positions.weight"),
            vec![max_pos + 2, d],
        );
        biased(&mut put, format!("{lm}{side}.layernorm_embedding"), vec![d]);
        for l in 0..layers {
            let p = |leaf: &str| format!("{lm}{side}.layers.{l}.{leaf}");
            let attns: &[&str] = if side == "decoder" {
                &["self_attn", "encoder_attn"]
            } else {
                &["self_attn"]
            };
            for attn in attns {
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    biased(&mut put, p(&format!("{attn}.{proj}")), vec![d, d]);
                }
                biased(&mut put, p(&format!("{attn}_layer_norm")), vec![d]);
            }
            biased(&mut put, p("fc1"), vec![ffn, d]);
            biased(&mut put, p("fc2"), vec![d, ffn]);
            biased(&mut put, p("final_layer_norm"), vec![d]);
        }
    }
    for si in 0..4 {
        let out = dims[si];
        let conv = if si == 0 {
            vec![out, 3, 7, 7]
        } else {
            vec![out, dims[si - 1], 3, 3]
        };
        biased(&mut put, format!("vision_tower.convs.{si}.proj"), conv);
        let norm = if si == 0 { out } else { dims[si - 1] };
        biased(
            &mut put,
            format!("vision_tower.convs.{si}.norm"),
            vec![norm],
        );
        for bi in 0..depths[si] {
            for (block, attn) in [
                ("spatial_block", "window_attn"),
                ("channel_block", "channel_attn"),
            ] {
                let b = |leaf: &str| format!("vision_tower.blocks.{si}.{bi}.{block}.{leaf}");
                for conv in ["conv1", "conv2"] {
                    biased(&mut put, b(&format!("{conv}.fn.dw")), vec![out, 1, 3, 3]);
                }
                biased(&mut put, b(&format!("{attn}.norm")), vec![out]);
                biased(&mut put, b(&format!("{attn}.fn.qkv")), vec![3 * out, out]);
                biased(&mut put, b(&format!("{attn}.fn.proj")), vec![out, out]);
                biased(&mut put, b("ffn.norm"), vec![out]);
                biased(&mut put, b("ffn.fn.net.fc1"), vec![4 * out, out]);
                biased(&mut put, b("ffn.fn.net.fc2"), vec![out, 4 * out]);
            }
        }
    }
    let last = dims[3];
    for axis in ["column", "row"] {
        put(
            format!("image_pos_embed.{axis}_embeddings.weight"),
            vec![pos_max, last / 2],
        );
    }
    put(
        "visual_temporal_embed.pos_idx_to_embed".into(),
        vec![100, last],
    );
    put("image_projection".into(), vec![last, d]);
    biased(&mut put, "image_proj_norm".into(), vec![d]);
    reads_whole("florence2.poem", &["layers=2", "size=base"], &written(held));
}

#[test]
fn muse_glimmer_1p5_reads_meta_s_release_whole() {
    // Muse Glimmer 1.5 cut to two trunk layers, its tower whole: the trunk
    // under `model.language_model.`, the tower, its adapter and projection
    // beside it, the head apart.
    let (vocab, h, q, kv, hd, inter) = (202_048, 6656, 32, 2, 128, 19_968);
    let (th, ti, depth, table, adapter) = (1536, 8960, 50, 1024, 4096);
    let mut t = Tensors::new("");
    t.linear("lm_head", vocab, h);
    let lm = "model.language_model.";
    t.put(format!("{lm}embed_tokens.weight"), &[vocab, h]);
    t.put(format!("{lm}norm.weight"), &[h]);
    for l in 0..2 {
        let s = format!("{lm}layers.{l}.");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            t.put(format!("{s}{norm}.weight"), &[h]);
        }
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.gate_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    let v = "model.vision_tower.";
    t.linear(
        format!("{v}patch_embedder.patch_embedding"),
        th,
        2 * 3 * 14 * 14,
    );
    t.put(
        format!("{v}patch_embedder.position_embedding_table.weight"),
        &[table, th],
    );
    t.norm(format!("{v}ln_pre"), th);
    t.norm(format!("{v}ln_post"), th);
    for l in 0..depth {
        let s = format!("{v}layers.{l}.");
        t.norm(format!("{s}norm1"), th);
        t.norm(format!("{s}norm2"), th);
        for proj in ["q_proj", "k_proj", "v_proj", "proj"] {
            t.biased(format!("{s}attn.{proj}"), th, th);
        }
        t.biased(format!("{s}mlp.fc1"), ti, th);
        t.biased(format!("{s}mlp.fc2"), th, ti);
    }
    t.linear("model.vision_adapter.fc1", adapter, 4 * th);
    t.linear("model.vision_adapter.fc2", adapter, adapter);
    t.linear("model.vision_projection", h, adapter);
    reads_whole(
        "muse_glimmer.poem",
        &["layers=2", "size=1p5_30b"],
        &t.release(),
    );
}
