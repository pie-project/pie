//! Fixture checkpoints of the encoder and encoder-decoder families (BERT,
//! ModernBERT, XLM-RoBERTa, the modern embedders, T5, BART, ESM-2, ESM-C):
//! each tensor its release's name and extent, its values zero, written as
//! [`super::sparse_safetensors`] writes them.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// The dtype a fixture stores its tensors at: `"F32"` as most encoder
/// releases ship, or `"BF16"`.
pub type Stored = &'static str;

/// The tensors of a fixture, collected in order: each its name, shape and
/// dtype.
struct Tensors(Vec<Held>, Stored);

impl Tensors {
    fn new(dtype: Stored) -> Tensors {
        Tensors(Vec::new(), dtype)
    }

    fn put(&mut self, name: impl Into<String>, shape: &[u64]) {
        self.0.push((name.into(), shape.to_vec(), self.1));
    }

    /// A linear's `.weight` `[out, in]` and, with `bias`, its `.bias`.
    fn linear(&mut self, stem: &str, out: u64, inp: u64, bias: bool) {
        self.put(format!("{stem}.weight"), &[out, inp]);
        if bias {
            self.put(format!("{stem}.bias"), &[out]);
        }
    }

    /// A LayerNorm's `.weight` and, with `bias`, its `.bias`.
    fn norm(&mut self, stem: &str, dim: u64, bias: bool) {
        self.put(format!("{stem}.weight"), &[dim]);
        if bias {
            self.put(format!("{stem}.bias"), &[dim]);
        }
    }

    fn written(self, dir: &Path, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
        let mut tensors = self.0;
        edit(&mut tensors);
        sparse_safetensors(&dir.join("model.safetensors"), tensors)
    }
}

/// A BERT or MPNet embedder's dimensions, as its spec and its entry state
/// them.
#[derive(Clone, Copy, Debug)]
pub struct Bert {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub inter: u64,
    pub max_pos: u64,
    /// MPNet's relative buckets, where it is one: its attention spelled
    /// `attention.attn.{q,k,v,o}` and no token types.
    pub rel_buckets: Option<u64>,
}

/// A Transformers BERT or MPNet checkpoint of dimensions `c`, stored at
/// `dtype`, bare or, with `prefixed`, under its model's prefix (`bert.`,
/// `mpnet.`), as a release spells it (its pooler beside, unread).
pub fn bert_checkpoint(dir: &Path, c: &Bert, dtype: Stored, prefixed: bool) -> ztensor::Source {
    bert_checkpoint_with(dir, c, dtype, prefixed, |_| {})
}

/// [`bert_checkpoint`], its tensors edited by `edit` before it is written.
pub fn bert_checkpoint_with(
    dir: &Path,
    c: &Bert,
    dtype: Stored,
    prefixed: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mpnet = c.rel_buckets.is_some();
    let p = match (prefixed, mpnet) {
        (false, _) => "",
        (true, false) => "bert.",
        (true, true) => "mpnet.",
    };
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    t.put(
        format!("{p}embeddings.word_embeddings.weight"),
        &[c.vocab, h],
    );
    t.put(
        format!("{p}embeddings.position_embeddings.weight"),
        &[c.max_pos, h],
    );
    if !mpnet {
        t.put(
            format!("{p}embeddings.token_type_embeddings.weight"),
            &[2, h],
        );
    }
    t.norm(&format!("{p}embeddings.LayerNorm"), h, true);
    if let Some(buckets) = c.rel_buckets {
        t.put(
            format!("{p}encoder.relative_attention_bias.weight"),
            &[buckets, c.heads],
        );
    }
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}encoder.layer.{l}.{leaf}");
        if mpnet {
            for x in ["q", "k", "v", "o"] {
                t.linear(&n(&format!("attention.attn.{x}")), h, h, true);
            }
            t.norm(&n("attention.LayerNorm"), h, true);
        } else {
            for x in ["query", "key", "value"] {
                t.linear(&n(&format!("attention.self.{x}")), h, h, true);
            }
            t.linear(&n("attention.output.dense"), h, h, true);
            t.norm(&n("attention.output.LayerNorm"), h, true);
        }
        t.linear(&n("intermediate.dense"), c.inter, h, true);
        t.linear(&n("output.dense"), h, c.inter, true);
        t.norm(&n("output.LayerNorm"), h, true);
    }
    t.linear(&format!("{p}pooler.dense"), h, h, true);
    t.written(dir, edit)
}

/// A ModernBERT encoder's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct ModernBert {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub inter: u64,
}

/// A ModernBERT checkpoint of dimensions `c` stored at `dtype`: with `mlm`,
/// `ModernBertForMaskedLM`'s (`model.`, its head beside, as the release
/// ships), else a bare `ModernBertModel`'s.
pub fn modernbert_checkpoint(
    dir: &Path,
    c: &ModernBert,
    dtype: Stored,
    mlm: bool,
) -> ztensor::Source {
    modernbert_checkpoint_with(dir, c, dtype, mlm, |_| {})
}

/// [`modernbert_checkpoint`], its tensors edited by `edit` before it is
/// written.
pub fn modernbert_checkpoint_with(
    dir: &Path,
    c: &ModernBert,
    dtype: Stored,
    mlm: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if mlm { "model." } else { "" };
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    t.put(
        format!("{p}embeddings.tok_embeddings.weight"),
        &[c.vocab, h],
    );
    t.norm(&format!("{p}embeddings.norm"), h, false);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        if l > 0 {
            t.norm(&n("attn_norm"), h, false);
        }
        t.linear(&n("attn.Wqkv"), 3 * h, h, false);
        t.linear(&n("attn.Wo"), h, h, false);
        t.norm(&n("mlp_norm"), h, false);
        t.linear(&n("mlp.Wi"), 2 * c.inter, h, false);
        t.linear(&n("mlp.Wo"), h, c.inter, false);
    }
    t.norm(&format!("{p}final_norm"), h, false);
    if mlm {
        t.linear("head.dense", h, h, false);
        t.norm("head.norm", h, false);
        t.put("decoder.bias", &[c.vocab]);
    }
    t.written(dir, edit)
}

/// An XLM-RoBERTa encoder's dimensions and the heads beside it.
#[derive(Clone, Copy, Debug)]
pub struct XlmRoberta {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub inter: u64,
    pub max_pos: u64,
    /// A reranker's classifier labels: its checkpoint
    /// `XLMRobertaForSequenceClassification`'s, under `roberta.`.
    pub labels: Option<u64>,
    /// Whether BGE-M3's ColBERT projection is merged in.
    pub colbert: bool,
    /// Whether BGE-M3's sparse projection is merged in.
    pub sparse: bool,
}

/// An XLM-RoBERTa checkpoint of dimensions `c` stored at `dtype`, as a
/// release spells it (one token type, its pooler beside where bare).
pub fn xlm_roberta_checkpoint(dir: &Path, c: &XlmRoberta, dtype: Stored) -> ztensor::Source {
    xlm_roberta_checkpoint_with(dir, c, dtype, |_| {})
}

/// [`xlm_roberta_checkpoint`], its tensors edited by `edit` before it is
/// written.
pub fn xlm_roberta_checkpoint_with(
    dir: &Path,
    c: &XlmRoberta,
    dtype: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if c.labels.is_some() { "roberta." } else { "" };
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    roberta_encoder(&mut t, p, c.vocab, h, c.layers, c.inter, c.max_pos);
    match c.labels {
        Some(labels) => {
            t.linear("classifier.dense", h, h, true);
            t.linear("classifier.out_proj", labels, h, true);
        }
        None => t.linear("pooler.dense", h, h, true),
    }
    if c.colbert {
        t.linear("colbert_linear", h, h, true);
    }
    if c.sparse {
        t.linear("sparse_linear", 1, h, true);
    }
    t.written(dir, edit)
}

/// A Transformers (XLM-)RoBERTa encoder's tensors under `p`: one token type,
/// learned positions, post-LayerNorm layers.
fn roberta_encoder(
    t: &mut Tensors,
    p: &str,
    vocab: u64,
    h: u64,
    layers: u64,
    inter: u64,
    max_pos: u64,
) {
    t.put(format!("{p}embeddings.word_embeddings.weight"), &[vocab, h]);
    t.put(
        format!("{p}embeddings.position_embeddings.weight"),
        &[max_pos, h],
    );
    t.put(
        format!("{p}embeddings.token_type_embeddings.weight"),
        &[1, h],
    );
    t.norm(&format!("{p}embeddings.LayerNorm"), h, true);
    for l in 0..layers {
        let n = |leaf: &str| format!("{p}encoder.layer.{l}.{leaf}");
        for x in ["query", "key", "value"] {
            t.linear(&n(&format!("attention.self.{x}")), h, h, true);
        }
        t.linear(&n("attention.output.dense"), h, h, true);
        t.norm(&n("attention.output.LayerNorm"), h, true);
        t.linear(&n("intermediate.dense"), inter, h, true);
        t.linear(&n("output.dense"), h, inter, true);
        t.norm(&n("output.LayerNorm"), h, true);
    }
}

/// Which release a modern embedder's checkpoint spells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Embedder {
    /// `NomicBertModel`: `emb_ln`, packed bias-free `Wqkv`, SwiGLU
    /// `fc11`/`fc12`/`fc2`, no positions table.
    Nomic,
    /// Alibaba's `GteModel` under `new.`: packed QKV with bias, packed
    /// `up_gate_proj`, one token type, no positions table.
    Gte,
    /// Arctic-Embed's `XLMRobertaModel`.
    XlmRoberta,
}

/// A modern embedder's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct ModernEmbedder {
    pub kind: Embedder,
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub inter: u64,
    pub max_pos: u64,
}

/// A modern embedder's checkpoint of dimensions `c` stored at `dtype`, as
/// its release spells it.
pub fn modern_embedder_checkpoint(
    dir: &Path,
    c: &ModernEmbedder,
    dtype: Stored,
) -> ztensor::Source {
    modern_embedder_checkpoint_with(dir, c, dtype, |_| {})
}

/// [`modern_embedder_checkpoint`], its tensors edited by `edit` before it
/// is written.
pub fn modern_embedder_checkpoint_with(
    dir: &Path,
    c: &ModernEmbedder,
    dtype: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    match c.kind {
        Embedder::Nomic => {
            t.put("embeddings.word_embeddings.weight", &[c.vocab, h]);
            t.put("embeddings.token_type_embeddings.weight", &[2, h]);
            t.norm("emb_ln", h, true);
            for l in 0..c.layers {
                let n = |leaf: &str| format!("encoder.layers.{l}.{leaf}");
                t.linear(&n("attn.Wqkv"), 3 * h, h, false);
                t.linear(&n("attn.out_proj"), h, h, false);
                t.norm(&n("norm1"), h, true);
                t.linear(&n("mlp.fc11"), c.inter, h, false);
                t.linear(&n("mlp.fc12"), c.inter, h, false);
                t.linear(&n("mlp.fc2"), h, c.inter, false);
                t.norm(&n("norm2"), h, true);
            }
        }
        Embedder::Gte => {
            t.put("new.embeddings.word_embeddings.weight", &[c.vocab, h]);
            t.put("new.embeddings.token_type_embeddings.weight", &[1, h]);
            t.norm("new.embeddings.LayerNorm", h, true);
            for l in 0..c.layers {
                let n = |leaf: &str| format!("new.encoder.layer.{l}.{leaf}");
                t.linear(&n("attention.qkv_proj"), 3 * h, h, true);
                t.linear(&n("attention.o_proj"), h, h, true);
                t.norm(&n("attn_ln"), h, true);
                t.linear(&n("mlp.up_gate_proj"), 2 * c.inter, h, false);
                t.linear(&n("mlp.down_proj"), h, c.inter, true);
                t.norm(&n("mlp_ln"), h, true);
            }
            t.linear("classifier", 1, h, true);
        }
        Embedder::XlmRoberta => {
            roberta_encoder(&mut t, "", c.vocab, h, c.layers, c.inter, c.max_pos);
            t.linear("pooler.dense", h, h, true);
        }
    }
    t.written(dir, edit)
}

/// A protein encoder's dimensions (ESM-2's, ESM-C's).
#[derive(Clone, Copy, Debug)]
pub struct Protein {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub inter: u64,
}

/// Transformers' `EsmForMaskedLM` of dimensions `c` stored at `dtype`, as
/// ESM-2's releases spell it (its learned positions and contact head beside,
/// unread).
pub fn esm2_checkpoint(dir: &Path, c: &Protein, dtype: Stored) -> ztensor::Source {
    esm2_checkpoint_with(dir, c, dtype, |_| {})
}

/// [`esm2_checkpoint`], its tensors edited by `edit` before it is written.
pub fn esm2_checkpoint_with(
    dir: &Path,
    c: &Protein,
    dtype: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    t.put("esm.embeddings.word_embeddings.weight", &[c.vocab, h]);
    t.put("esm.embeddings.position_embeddings.weight", &[1026, h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("esm.encoder.layer.{l}.{leaf}");
        t.norm(&n("attention.LayerNorm"), h, true);
        for x in ["query", "key", "value"] {
            t.linear(&n(&format!("attention.self.{x}")), h, h, true);
        }
        t.linear(&n("attention.output.dense"), h, h, true);
        t.norm(&n("LayerNorm"), h, true);
        t.linear(&n("intermediate.dense"), c.inter, h, true);
        t.linear(&n("output.dense"), h, c.inter, true);
    }
    t.norm("esm.encoder.emb_layer_norm_after", h, true);
    t.linear("esm.contact_head.regression", 1, c.layers * 20, true);
    t.linear("lm_head.dense", h, h, true);
    t.norm("lm_head.layer_norm", h, true);
    t.put("lm_head.bias", &[c.vocab]);
    t.written(dir, edit)
}

/// Synthyra's `ESMplusplusForMaskedLM` of dimensions `c` stored at `dtype`,
/// as ESM-C's releases spell it.
pub fn esm_c_checkpoint(dir: &Path, c: &Protein, dtype: Stored) -> ztensor::Source {
    esm_c_checkpoint_with(dir, c, dtype, |_| {})
}

/// [`esm_c_checkpoint`], its tensors edited by `edit` before it is written.
pub fn esm_c_checkpoint_with(
    dir: &Path,
    c: &Protein,
    dtype: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let mut t = Tensors::new(dtype);
    t.put("embed.weight", &[c.vocab, h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("transformer.blocks.{l}.{leaf}");
        t.norm(&n("attn.layernorm_qkv.0"), h, true);
        t.linear(&n("attn.layernorm_qkv.1"), 3 * h, h, false);
        t.norm(&n("attn.q_ln"), h, false);
        t.norm(&n("attn.k_ln"), h, false);
        t.linear(&n("attn.out_proj"), h, h, false);
        t.norm(&n("ffn.0"), h, true);
        t.linear(&n("ffn.1"), 2 * c.inter, h, false);
        t.linear(&n("ffn.3"), h, c.inter, false);
    }
    t.norm("transformer.norm", h, false);
    t.linear("sequence_head.0", h, h, true);
    t.norm("sequence_head.2", h, true);
    t.linear("sequence_head.3", c.vocab, h, true);
    t.written(dir, edit)
}

/// A T5 encoder-decoder's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct T5 {
    pub vocab: u64,
    pub d_model: u64,
    pub heads: u64,
    pub d_ff: u64,
    pub layers: u64,
    /// UMT5's: each layer its own relative bias, not layer 0's shared.
    pub per_layer_bias: bool,
    /// Whether its head is its own (`lm_head.weight`), not the shared table.
    pub untied: bool,
}

/// Transformers' `T5ForConditionalGeneration` of dimensions `c` stored at
/// `dtype`, as Flan-T5's and UMT5's releases spell it.
pub fn t5_checkpoint(dir: &Path, c: &T5, dtype: Stored) -> ztensor::Source {
    t5_checkpoint_with(dir, c, dtype, |_| {})
}

/// [`t5_checkpoint`], its tensors edited by `edit` before it is written.
pub fn t5_checkpoint_with(
    dir: &Path,
    c: &T5,
    dtype: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let (d, inner) = (c.d_model, c.heads * 64);
    let mut t = Tensors::new(dtype);
    t.put("shared.weight", &[c.vocab, d]);
    if c.untied {
        t.put("lm_head.weight", &[c.vocab, d]);
    }
    for side in ["encoder", "decoder"] {
        for l in 0..c.layers {
            let n = |sub: u64, leaf: &str| format!("{side}.block.{l}.layer.{sub}.{leaf}");
            t.norm(&n(0, "layer_norm"), d, false);
            for x in ["q", "k", "v"] {
                t.linear(&n(0, &format!("SelfAttention.{x}")), inner, d, false);
            }
            t.linear(&n(0, "SelfAttention.o"), d, inner, false);
            if l == 0 || c.per_layer_bias {
                t.put(
                    n(0, "SelfAttention.relative_attention_bias.weight"),
                    &[32, c.heads],
                );
            }
            let mut ffn = 1;
            if side == "decoder" {
                t.norm(&n(1, "layer_norm"), d, false);
                for x in ["q", "k", "v"] {
                    t.linear(&n(1, &format!("EncDecAttention.{x}")), inner, d, false);
                }
                t.linear(&n(1, "EncDecAttention.o"), d, inner, false);
                ffn = 2;
            }
            t.norm(&n(ffn, "layer_norm"), d, false);
            t.linear(&n(ffn, "DenseReluDense.wi_0"), c.d_ff, d, false);
            t.linear(&n(ffn, "DenseReluDense.wi_1"), c.d_ff, d, false);
            t.linear(&n(ffn, "DenseReluDense.wo"), d, c.d_ff, false);
        }
        t.norm(&format!("{side}.final_layer_norm"), d, false);
    }
    t.written(dir, edit)
}

/// A BART encoder-decoder's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Bart {
    pub vocab: u64,
    pub d_model: u64,
    pub ffn: u64,
    pub layers: u64,
    pub max_pos: u64,
}

/// A BART checkpoint of dimensions `c` stored at `dtype`: bare `BartModel`'s
/// names as the releases' safetensors spell them or, with `prefixed`,
/// `BartForConditionalGeneration`'s under `model.`.
pub fn bart_checkpoint(dir: &Path, c: &Bart, dtype: Stored, prefixed: bool) -> ztensor::Source {
    bart_checkpoint_with(dir, c, dtype, prefixed, |_| {})
}

/// [`bart_checkpoint`], its tensors edited by `edit` before it is written.
pub fn bart_checkpoint_with(
    dir: &Path,
    c: &Bart,
    dtype: Stored,
    prefixed: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if prefixed { "model." } else { "" };
    let d = c.d_model;
    let mut t = Tensors::new(dtype);
    t.put(format!("{p}shared.weight"), &[c.vocab, d]);
    for side in ["encoder", "decoder"] {
        let s = |leaf: &str| format!("{p}{side}.{leaf}");
        t.put(s("embed_positions.weight"), &[c.max_pos + 2, d]);
        t.norm(&s("layernorm_embedding"), d, true);
        for l in 0..c.layers {
            let n = |leaf: &str| s(&format!("layers.{l}.{leaf}"));
            let mut attns = vec!["self_attn"];
            if side == "decoder" {
                attns.push("encoder_attn");
            }
            for a in attns {
                for x in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    t.linear(&n(&format!("{a}.{x}")), d, d, true);
                }
                t.norm(&n(&format!("{a}_layer_norm")), d, true);
            }
            t.linear(&n("fc1"), c.ffn, d, true);
            t.linear(&n("fc2"), d, c.ffn, true);
            t.norm(&n("final_layer_norm"), d, true);
        }
    }
    t.written(dir, edit)
}
