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
