//! The text, protein and series encoders: each read whole from a release of
//! its miniature, named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// Transformers' `BertModel`, as `bert(size=mini)`'s release names it: two
/// layers at 256 wide, a 4096-id table.
#[test]
fn bert_reads_its_release_whole() {
    let (vocab, h, inter) = (4096, 256, 512);
    let mut t = Tensors::new("");
    t.put("embeddings.word_embeddings.weight", &[vocab, h]);
    t.put("embeddings.position_embeddings.weight", &[512, h]);
    t.put("embeddings.token_type_embeddings.weight", &[2, h]);
    t.norm("embeddings.LayerNorm", h);
    for l in 0..2 {
        let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
        for x in ["query", "key", "value"] {
            t.biased(n(&format!("attention.self.{x}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("attention.output.LayerNorm"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
        t.norm(n("output.LayerNorm"), h);
    }
    reads_whole("bert.poem", &["size=mini"], &t.release());
}

/// `ModernBertForMaskedLM`, as `modernbert(size=mini)`'s release names it:
/// four layers at 256 wide (the first without an attention norm), its
/// masked-LM head beside.
#[test]
fn modernbert_reads_its_release_whole() {
    let (vocab, h, inter) = (4096, 256, 512);
    let mut t = Tensors::new("model.");
    t.put("embeddings.tok_embeddings.weight", &[vocab, h]);
    t.put("embeddings.norm.weight", &[h]);
    for l in 0..4 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        if l > 0 {
            t.put(n("attn_norm.weight"), &[h]);
        }
        t.linear(n("attn.Wqkv"), 3 * h, h);
        t.linear(n("attn.Wo"), h, h);
        t.put(n("mlp_norm.weight"), &[h]);
        t.linear(n("mlp.Wi"), 2 * inter, h);
        t.linear(n("mlp.Wo"), h, inter);
    }
    t.put("final_norm.weight", &[h]);
    t.under("");
    t.linear("head.dense", h, h);
    t.put("head.norm.weight", &[h]);
    t.put("decoder.bias", &[vocab]);
    reads_whole("modernbert.poem", &["size=mini"], &t.release());
}

/// A Transformers (XLM-)RoBERTa encoder under `p`: one token type, learned
/// positions, post-LayerNorm layers.
fn roberta(t: &mut Tensors, vocab: usize, h: usize, layers: usize, inter: usize, pos: usize) {
    t.put("embeddings.word_embeddings.weight", &[vocab, h]);
    t.put("embeddings.position_embeddings.weight", &[pos, h]);
    t.put("embeddings.token_type_embeddings.weight", &[1, h]);
    t.norm("embeddings.LayerNorm", h);
    for l in 0..layers {
        let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
        for x in ["query", "key", "value"] {
            t.biased(n(&format!("attention.self.{x}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("attention.output.LayerNorm"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
        t.norm(n("output.LayerNorm"), h);
    }
}

/// A bare `XLMRobertaModel`, as `xlm_roberta(size=mini)`'s release names
/// it: two layers at 256 wide, 514 positions.
#[test]
fn xlm_roberta_reads_its_release_whole() {
    let mut t = Tensors::new("");
    roberta(&mut t, 4096, 256, 2, 512, 514);
    reads_whole("xlm_roberta.poem", &["size=mini"], &t.release());
}

/// `NomicBertModel`, as `nomic_embed(size=mini)`'s release names it: packed
/// bias-free q, k and v, SwiGLU, no positions table.
#[test]
fn nomic_embed_reads_its_release_whole() {
    let (vocab, h, inter) = (4096, 256, 512);
    let mut t = Tensors::new("");
    t.put("embeddings.word_embeddings.weight", &[vocab, h]);
    t.put("embeddings.token_type_embeddings.weight", &[2, h]);
    t.norm("emb_ln", h);
    for l in 0..2 {
        let n = |leaf: &str| format!("encoder.layers.{l}.{leaf}");
        t.linear(n("attn.Wqkv"), 3 * h, h);
        t.linear(n("attn.out_proj"), h, h);
        t.norm(n("norm1"), h);
        t.linear(n("mlp.fc11"), inter, h);
        t.linear(n("mlp.fc12"), inter, h);
        t.linear(n("mlp.fc2"), h, inter);
        t.norm(n("norm2"), h);
    }
    reads_whole("nomic_embed.poem", &["size=mini"], &t.release());
}

/// Qwen 3 Embedding's `Qwen3Model`, as `qwen3_embed(size=mini)`'s release
/// names it: two layers at 256 wide, four query heads over two kv heads of
/// 64, its head the table.
#[test]
fn qwen3_embed_reads_its_release_whole() {
    let (vocab, h, q, kv, hd, inter) = (4096, 256, 4, 2, 64, 512);
    let mut t = Tensors::new("");
    t.put("embed_tokens.weight", &[vocab, h]);
    for l in 0..2 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[h]);
        t.linear(n("self_attn.q_proj"), q * hd, h);
        t.linear(n("self_attn.k_proj"), kv * hd, h);
        t.linear(n("self_attn.v_proj"), kv * hd, h);
        t.linear(n("self_attn.o_proj"), h, q * hd);
        t.put(n("self_attn.q_norm.weight"), &[hd]);
        t.put(n("self_attn.k_norm.weight"), &[hd]);
        t.put(n("post_attention_layernorm.weight"), &[h]);
        t.linear(n("mlp.gate_proj"), inter, h);
        t.linear(n("mlp.up_proj"), inter, h);
        t.linear(n("mlp.down_proj"), h, inter);
    }
    t.put("norm.weight", &[h]);
    reads_whole("qwen3_embed.poem", &["size=mini"], &t.release());
}

/// `T5ForConditionalGeneration`, as `t5(size=mini)`'s release names it: two
/// layers each side at 256 wide, the first layer's relative bias shared,
/// its head the shared table.
#[test]
fn t5_reads_its_release_whole() {
    let (vocab, d, heads, ff) = (4096, 256, 4, 512);
    let inner = heads * 64;
    let mut t = Tensors::new("");
    t.put("shared.weight", &[vocab, d]);
    for side in ["encoder", "decoder"] {
        for l in 0..2 {
            let n = |sub: usize, leaf: &str| format!("{side}.block.{l}.layer.{sub}.{leaf}");
            t.put(n(0, "layer_norm.weight"), &[d]);
            for x in ["q", "k", "v"] {
                t.linear(n(0, &format!("SelfAttention.{x}")), inner, d);
            }
            t.linear(n(0, "SelfAttention.o"), d, inner);
            if l == 0 {
                t.put(
                    n(0, "SelfAttention.relative_attention_bias.weight"),
                    &[32, heads],
                );
            }
            let mut ffn = 1;
            if side == "decoder" {
                t.put(n(1, "layer_norm.weight"), &[d]);
                for x in ["q", "k", "v"] {
                    t.linear(n(1, &format!("EncDecAttention.{x}")), inner, d);
                }
                t.linear(n(1, "EncDecAttention.o"), d, inner);
                ffn = 2;
            }
            t.put(n(ffn, "layer_norm.weight"), &[d]);
            t.linear(n(ffn, "DenseReluDense.wi_0"), ff, d);
            t.linear(n(ffn, "DenseReluDense.wi_1"), ff, d);
            t.linear(n(ffn, "DenseReluDense.wo"), d, ff);
        }
        t.put(format!("{side}.final_layer_norm.weight"), &[d]);
    }
    reads_whole("t5.poem", &["size=mini"], &t.release());
}

/// A bare `BartModel`, as `bart(size=mini)`'s release names it: two layers
/// each side at 256 wide, 128 positions behind two offset rows.
#[test]
fn bart_reads_its_release_whole() {
    let (vocab, d, ffn) = (4096, 256, 512);
    let mut t = Tensors::new("");
    t.put("shared.weight", &[vocab, d]);
    for side in ["encoder", "decoder"] {
        t.put(format!("{side}.embed_positions.weight"), &[130, d]);
        t.norm(format!("{side}.layernorm_embedding"), d);
        for l in 0..2 {
            let n = |leaf: &str| format!("{side}.layers.{l}.{leaf}");
            let mut attns = vec!["self_attn"];
            if side == "decoder" {
                attns.push("encoder_attn");
            }
            for a in attns {
                for x in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    t.biased(n(&format!("{a}.{x}")), d, d);
                }
                t.norm(n(&format!("{a}_layer_norm")), d);
            }
            t.biased(n("fc1"), ffn, d);
            t.biased(n("fc2"), d, ffn);
            t.norm(n("final_layer_norm"), d);
        }
    }
    reads_whole("bart.poem", &["size=mini"], &t.release());
}

/// A CLIP or SigLIP tower's layers under `prefix`: `layers` of width `h`,
/// an MLP `inter` wide, every projection biased.
fn tower(t: &mut Tensors, prefix: &str, layers: usize, h: usize, inter: usize) {
    for l in 0..layers {
        let n = |leaf: &str| format!("{prefix}.encoder.layers.{l}.{leaf}");
        t.norm(n("layer_norm1"), h);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.biased(n(&format!("self_attn.{proj}")), h, h);
        }
        t.norm(n("layer_norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
    }
}

/// `CLIPModel`, as `clip(size=mini)`'s release names it: two layers a tower
/// at 256 wide, 16-pixel patches over an 8-patch side.
#[test]
fn clip_reads_its_release_whole() {
    let (vocab, h, inter, proj) = (4096, 256, 512, 256);
    let mut t = Tensors::new("");
    t.put("text_model.embeddings.token_embedding.weight", &[vocab, h]);
    t.put("text_model.embeddings.position_embedding.weight", &[77, h]);
    tower(&mut t, "text_model", 2, h, inter);
    t.norm("text_model.final_layer_norm", h);
    t.put("text_projection.weight", &[proj, h]);
    t.put("vision_model.embeddings.class_embedding", &[h]);
    t.put(
        "vision_model.embeddings.patch_embedding.weight",
        &[h, 3, 16, 16],
    );
    t.put(
        "vision_model.embeddings.position_embedding.weight",
        &[1 + 8 * 8, h],
    );
    t.norm("vision_model.pre_layrnorm", h);
    tower(&mut t, "vision_model", 2, h, inter);
    t.norm("vision_model.post_layernorm", h);
    t.put("visual_projection.weight", &[proj, h]);
    reads_whole("clip.poem", &["size=mini"], &t.release());
}

/// `SiglipModel`, as `siglip2(size=mini)`'s release names it: two layers a
/// tower at 256 wide, the vision tower's pooling head one `in_proj`.
#[test]
fn siglip2_reads_its_release_whole() {
    let (vocab, h, inter, proj) = (4096, 256, 512, 256);
    let mut t = Tensors::new("");
    t.put("text_model.embeddings.token_embedding.weight", &[vocab, h]);
    t.put("text_model.embeddings.position_embedding.weight", &[64, h]);
    tower(&mut t, "text_model", 2, h, inter);
    t.norm("text_model.final_layer_norm", h);
    t.biased("text_model.head", proj, h);
    t.put(
        "vision_model.embeddings.patch_embedding.weight",
        &[h, 3, 16, 16],
    );
    t.put("vision_model.embeddings.patch_embedding.bias", &[h]);
    t.put(
        "vision_model.embeddings.position_embedding.weight",
        &[8 * 8, h],
    );
    tower(&mut t, "vision_model", 2, h, inter);
    t.norm("vision_model.post_layernorm", h);
    t.put("vision_model.head.probe", &[1, 1, h]);
    t.put("vision_model.head.attention.in_proj_weight", &[3 * h, h]);
    t.put("vision_model.head.attention.in_proj_bias", &[3 * h]);
    t.biased("vision_model.head.attention.out_proj", h, h);
    t.norm("vision_model.head.layernorm", h);
    t.biased("vision_model.head.mlp.fc1", inter, h);
    t.biased("vision_model.head.mlp.fc2", h, inter);
    reads_whole("siglip2.poem", &["size=mini"], &t.release());
}

/// `EsmForMaskedLM`, as `esm2(size=mini)`'s release names what it reads:
/// two layers at 256 wide over 33 residue ids, its head beside.
#[test]
fn esm2_reads_its_release_whole() {
    let (vocab, h, inter) = (33, 256, 512);
    let mut t = Tensors::new("");
    t.put("esm.embeddings.word_embeddings.weight", &[vocab, h]);
    for l in 0..2 {
        let n = |leaf: &str| format!("esm.encoder.layer.{l}.{leaf}");
        t.norm(n("attention.LayerNorm"), h);
        for x in ["query", "key", "value"] {
            t.biased(n(&format!("attention.self.{x}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("LayerNorm"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
    }
    t.norm("esm.encoder.emb_layer_norm_after", h);
    t.biased("lm_head.dense", h, h);
    t.norm("lm_head.layer_norm", h);
    t.put("lm_head.bias", &[vocab]);
    reads_whole("esm2.poem", &["size=mini"], &t.release());
}

/// `ESMplusplusForMaskedLM`, as `esm_c(size=mini)`'s release names it: two
/// layers at 256 wide, packed q, k and v under their norms.
#[test]
fn esm_c_reads_its_release_whole() {
    let (vocab, h, inter) = (64, 256, 512);
    let mut t = Tensors::new("");
    t.put("embed.weight", &[vocab, h]);
    for l in 0..2 {
        let n = |leaf: &str| format!("transformer.blocks.{l}.{leaf}");
        t.norm(n("attn.layernorm_qkv.0"), h);
        t.linear(n("attn.layernorm_qkv.1"), 3 * h, h);
        t.put(n("attn.q_ln.weight"), &[h]);
        t.put(n("attn.k_ln.weight"), &[h]);
        t.linear(n("attn.out_proj"), h, h);
        t.norm(n("ffn.0"), h);
        t.linear(n("ffn.1"), 2 * inter, h);
        t.linear(n("ffn.3"), h, inter);
    }
    t.put("transformer.norm.weight", &[h]);
    t.biased("sequence_head.0", h, h);
    t.norm("sequence_head.2", h);
    t.biased("sequence_head.3", vocab, h);
    reads_whole("esm_c.poem", &["size=mini"], &t.release());
}

/// `ChronosBoltModelForForecasting`, as `chronos(size=mini)`'s release
/// names it: two layers each side at 256 wide, 16-step patches in and nine
/// quantiles of 64 steps out.
#[test]
fn chronos_reads_its_release_whole() {
    let (d, ff, heads) = (256, 512, 4);
    let mut t = Tensors::new("");
    t.put("shared.weight", &[2, d]);
    for (stem, input, out) in [
        ("input_patch_embedding", 32, d),
        ("output_patch_embedding", d, 9 * 64),
    ] {
        t.biased(format!("{stem}.hidden_layer"), ff, input);
        t.biased(format!("{stem}.output_layer"), out, ff);
        t.biased(format!("{stem}.residual_layer"), out, input);
    }
    for side in ["encoder", "decoder"] {
        t.put(
            format!("{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
            &[32, heads],
        );
        for l in 0..2 {
            let n = |leaf: &str| format!("{side}.block.{l}.layer.{leaf}");
            let mut attns = vec![(0, "SelfAttention")];
            if side == "decoder" {
                attns.push((1, "EncDecAttention"));
            }
            for (sub, a) in &attns {
                t.put(n(&format!("{sub}.layer_norm.weight")), &[d]);
                for p in ["q", "k", "v", "o"] {
                    t.linear(n(&format!("{sub}.{a}.{p}")), d, d);
                }
            }
            let ffn = attns.len();
            t.put(n(&format!("{ffn}.layer_norm.weight")), &[d]);
            t.linear(n(&format!("{ffn}.DenseReluDense.wi")), ff, d);
            t.linear(n(&format!("{ffn}.DenseReluDense.wo")), d, ff);
        }
        t.put(format!("{side}.final_layer_norm.weight"), &[d]);
    }
    reads_whole("chronos.poem", &["size=mini"], &t.release());
}

/// TimesFM 2.5, as `timesfm2(size=mini)`'s release names it: two layers at
/// 256 wide, packed q, k and v, a point head and a quantile head.
#[test]
fn timesfm2_reads_its_release_whole() {
    let (h, hd, patch_in) = (256, 64, 64);
    let mut t = Tensors::new("");
    t.biased("tokenizer.hidden_layer", h, patch_in);
    t.biased("tokenizer.output_layer", h, h);
    t.biased("tokenizer.residual_layer", h, patch_in);
    for l in 0..2 {
        let n = |leaf: &str| format!("stacked_xf.{l}.{leaf}");
        for norm in ["pre_attn_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln"] {
            t.put(n(&format!("{norm}.scale")), &[h]);
        }
        t.linear(n("attn.qkv_proj"), 3 * h, h);
        t.put(n("attn.query_ln.scale"), &[hd]);
        t.put(n("attn.key_ln.scale"), &[hd]);
        t.put(n("attn.per_dim_scale.per_dim_scale"), &[hd]);
        t.linear(n("attn.out"), h, h);
        t.linear(n("ff0"), h, h);
        t.linear(n("ff1"), h, h);
    }
    for (stem, out) in [
        ("output_projection_point", 32 * 10),
        ("output_projection_quantiles", 64 * 10),
    ] {
        t.linear(format!("{stem}.hidden_layer"), h, h);
        t.linear(format!("{stem}.output_layer"), out, h);
        t.linear(format!("{stem}.residual_layer"), out, h);
    }
    reads_whole("timesfm2.poem", &["size=mini"], &t.release());
}
