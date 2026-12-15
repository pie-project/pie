//! Every encoder and encoder-decoder entry whose older package is gone
//! (BERT, XLM-RoBERTa, T5, BART, Nomic Embed, ModernBERT, ESM C), served as
//! pinned: each of those packages' deployments, traced and reading its
//! checkpoint as it did when the packages were retired.
//!
//! The digests in `pins/encoders.txt` were taken where every older
//! deployment was still compared with its program, over the same
//! checkpoints: imported to its one dtype from its release, and at bf16
//! also served as stored, from the release re-saved at bf16 and from the
//! release's own wider floats, which a load reads over.
//!
//! Regenerate the digests (and say in the commit why they moved):
//!
//!     PIE_PIN_UPDATE=1 cargo test -p pie-poem-compiler --test poem_compiler \
//!         every_encoder_entry_is_served_as_pinned

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use checkpoint::contract::ModelContract;
use poem::Dtype::{self, Bf16, U4g64, U8g64};
use poem_compiler::catalog::Deployment;
use poem_ir::Platform;

use crate::equivalence::encoders::{
    Bart, Bert, Embedder, ModernBert, ModernEmbedder, Protein, T5, XlmRoberta, bart_checkpoint,
    bert_checkpoint, esm_c_checkpoint, modern_embedder_checkpoint, modernbert_checkpoint,
    t5_checkpoint, xlm_roberta_checkpoint,
};
use crate::equivalence::{Scratch, imported, loads, served};

pub(crate) const MINILM_L6: Bert = Bert {
    vocab: 30522,
    hidden: 384,
    layers: 6,
    heads: 12,
    inter: 1536,
    max_pos: 512,
    rel_buckets: None,
};

pub(crate) const BGE_SMALL: Bert = Bert {
    layers: 12,
    ..MINILM_L6
};

pub(crate) const BGE_BASE: Bert = Bert {
    hidden: 768,
    inter: 3072,
    ..BGE_SMALL
};

pub(crate) const BGE_LARGE: Bert = Bert {
    hidden: 1024,
    layers: 24,
    heads: 16,
    inter: 4096,
    ..BGE_BASE
};

pub(crate) const MPNET_BASE: Bert = Bert {
    vocab: 30527,
    max_pos: 514,
    rel_buckets: Some(32),
    ..BGE_BASE
};

pub(crate) const BERT_MINI: Bert = Bert {
    vocab: 4096,
    hidden: 256,
    layers: 2,
    heads: 4,
    inter: 512,
    max_pos: 512,
    rel_buckets: None,
};

pub(crate) const BGE_M3: XlmRoberta = XlmRoberta {
    vocab: 250_002,
    hidden: 1024,
    layers: 24,
    inter: 4096,
    max_pos: 8194,
    labels: None,
    colbert: true,
    sparse: true,
};

pub(crate) const E5_LARGE: XlmRoberta = XlmRoberta {
    max_pos: 514,
    colbert: false,
    sparse: false,
    ..BGE_M3
};

pub(crate) const RERANKER: XlmRoberta = XlmRoberta {
    labels: Some(1),
    colbert: false,
    sparse: false,
    ..BGE_M3
};

pub(crate) const XLMR_MINI: XlmRoberta = XlmRoberta {
    vocab: 4096,
    hidden: 256,
    layers: 2,
    inter: 512,
    max_pos: 514,
    labels: None,
    colbert: false,
    sparse: false,
};

pub(crate) const FLAN_BASE: T5 = T5 {
    vocab: 32128,
    d_model: 768,
    heads: 12,
    d_ff: 2048,
    layers: 12,
    per_layer_bias: false,
    untied: true,
};

pub(crate) const FLAN_LARGE: T5 = T5 {
    d_model: 1024,
    heads: 16,
    d_ff: 2816,
    layers: 24,
    ..FLAN_BASE
};

pub(crate) const FLAN_XL: T5 = T5 {
    d_model: 2048,
    heads: 32,
    d_ff: 5120,
    ..FLAN_LARGE
};

pub(crate) const FLAN_XXL: T5 = T5 {
    d_model: 4096,
    heads: 64,
    d_ff: 10240,
    ..FLAN_LARGE
};

pub(crate) const UMT5_XXL: T5 = T5 {
    vocab: 256_384,
    per_layer_bias: true,
    ..FLAN_XXL
};

pub(crate) const T5_MINI: T5 = T5 {
    vocab: 4096,
    d_model: 256,
    heads: 4,
    d_ff: 512,
    layers: 2,
    per_layer_bias: false,
    untied: true,
};

pub(crate) const BART_BASE: Bart = Bart {
    vocab: 50265,
    d_model: 768,
    ffn: 3072,
    layers: 6,
    max_pos: 1024,
};

pub(crate) const BART_LARGE: Bart = Bart {
    d_model: 1024,
    ffn: 4096,
    layers: 12,
    ..BART_BASE
};

pub(crate) const BART_MINI: Bart = Bart {
    vocab: 4096,
    d_model: 256,
    ffn: 512,
    layers: 2,
    max_pos: 128,
};

pub(crate) const NOMIC: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Nomic,
    vocab: 30528,
    hidden: 768,
    layers: 12,
    inter: 3072,
    max_pos: 2048,
};

pub(crate) const ARCTIC: ModernEmbedder = ModernEmbedder {
    kind: Embedder::XlmRoberta,
    vocab: 250_002,
    hidden: 1024,
    layers: 24,
    inter: 4096,
    max_pos: 8194,
};

pub(crate) const GTE: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Gte,
    vocab: 250_048,
    hidden: 768,
    layers: 12,
    inter: 3072,
    max_pos: 8192,
};

pub(crate) const NOMIC_MINI: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Nomic,
    vocab: 4096,
    hidden: 256,
    layers: 2,
    inter: 512,
    max_pos: 2048,
};

pub(crate) const MODERN_BASE: ModernBert = ModernBert {
    vocab: 50368,
    hidden: 768,
    layers: 22,
    inter: 1152,
};

pub(crate) const MODERN_LARGE: ModernBert = ModernBert {
    vocab: 50368,
    hidden: 1024,
    layers: 28,
    inter: 2624,
};

pub(crate) const MODERN_MINI: ModernBert = ModernBert {
    vocab: 4096,
    hidden: 256,
    layers: 4,
    inter: 512,
};

pub(crate) const ESMC_600M: Protein = Protein {
    vocab: 64,
    hidden: 1152,
    layers: 36,
    inter: 3072,
};

pub(crate) const ESMC_300M: Protein = Protein {
    vocab: 64,
    hidden: 960,
    layers: 30,
    inter: 2560,
};

pub(crate) const ESMC_MINI: Protein = Protein {
    vocab: 64,
    hidden: 256,
    layers: 2,
    inter: 512,
};

/// The checkpoint a size's release holds: its family's tensors at its
/// dimensions.
#[derive(Clone, Copy)]
pub(crate) enum Release {
    Bert(Bert),
    XlmRoberta(XlmRoberta),
    T5(T5),
    Bart(Bart),
    ModernEmbedder(ModernEmbedder),
    ModernBert(ModernBert),
    EsmC(Protein),
}

impl Release {
    /// Written to `dir` at `dtype`, holding the heads `parts` names and no
    /// other.
    fn written(self, dir: &Path, dtype: &'static str, parts: &[&str]) -> ztensor::Source {
        match self {
            Self::Bert(c) => bert_checkpoint(dir, &c, dtype, false),
            Self::XlmRoberta(c) => {
                let c = XlmRoberta {
                    colbert: parts.contains(&"colbert"),
                    sparse: parts.contains(&"sparse"),
                    ..c
                };
                xlm_roberta_checkpoint(dir, &c, dtype)
            }
            Self::T5(c) => t5_checkpoint(dir, &c, dtype),
            Self::Bart(c) => bart_checkpoint(dir, &c, dtype, false),
            Self::ModernEmbedder(c) => modern_embedder_checkpoint(dir, &c, dtype),
            Self::ModernBert(c) => modernbert_checkpoint(dir, &c, dtype, parts.contains(&"mlm")),
            Self::EsmC(c) => esm_c_checkpoint(dir, &c, dtype),
        }
    }
}

/// A size its older package served, and the deployments of it.
struct Size {
    /// Its older model id.
    older: &'static str,
    entry: &'static str,
    release: Release,
    /// The dtype its release stores.
    stored: &'static str,
    /// The dtypes it was served at with no part.
    bare: &'static [Dtype],
    /// The parts it was also served with, at bf16.
    parts: &'static [&'static str],
}

const fn size(
    older: &'static str,
    entry: &'static str,
    release: Release,
    bare: &'static [Dtype],
) -> Size {
    Size {
        older,
        entry,
        release,
        stored: "F32",
        bare,
        parts: &[],
    }
}

const WIDE: &[Dtype] = &[Bf16];
const BYTE: &[Dtype] = &[Bf16, U8g64];
const NIBBLE: &[Dtype] = &[Bf16, U8g64, U4g64];

const SIZES: &[Size] = &[
    size(
        "all-minilm-l6-v2",
        "all_minilm_l6_v2.poem",
        Release::Bert(MINILM_L6),
        BYTE,
    ),
    size(
        "bge-small-en-v1.5",
        "bge_small_en_v1p5.poem",
        Release::Bert(BGE_SMALL),
        BYTE,
    ),
    size(
        "bge-base-en-v1.5",
        "bge_base_en_v1p5.poem",
        Release::Bert(BGE_BASE),
        BYTE,
    ),
    size(
        "bge-large-en-v1.5",
        "bge_large_en_v1p5.poem",
        Release::Bert(BGE_LARGE),
        BYTE,
    ),
    size(
        "all-mpnet-base-v2",
        "all_mpnet_base_v2.poem",
        Release::Bert(MPNET_BASE),
        BYTE,
    ),
    size(
        "bert-embed-mini",
        "bert_embed_mini.poem",
        Release::Bert(BERT_MINI),
        BYTE,
    ),
    Size {
        parts: &["colbert", "sparse"],
        ..size("bge-m3", "bge_m3.poem", Release::XlmRoberta(BGE_M3), BYTE)
    },
    size(
        "multilingual-e5-large",
        "multilingual_e5_large.poem",
        Release::XlmRoberta(E5_LARGE),
        BYTE,
    ),
    size(
        "bge-reranker-v2-m3",
        "bge_reranker_v2_m3.poem",
        Release::XlmRoberta(RERANKER),
        BYTE,
    ),
    size(
        "xlm-roberta-embed-mini",
        "xlm_roberta_embed_mini.poem",
        Release::XlmRoberta(XLMR_MINI),
        BYTE,
    ),
    size(
        "flan-t5-base",
        "flan_t5_base.poem",
        Release::T5(FLAN_BASE),
        NIBBLE,
    ),
    size(
        "flan-t5-large",
        "flan_t5_large.poem",
        Release::T5(FLAN_LARGE),
        NIBBLE,
    ),
    size(
        "flan-t5-xl",
        "flan_t5_xl.poem",
        Release::T5(FLAN_XL),
        NIBBLE,
    ),
    size(
        "flan-t5-xxl",
        "flan_t5_xxl.poem",
        Release::T5(FLAN_XXL),
        NIBBLE,
    ),
    size("umt5-xxl", "umt5_xxl.poem", Release::T5(UMT5_XXL), NIBBLE),
    size("t5-mini", "t5_mini.poem", Release::T5(T5_MINI), WIDE),
    size(
        "bart-base",
        "bart_base.poem",
        Release::Bart(BART_BASE),
        BYTE,
    ),
    size(
        "bart-large",
        "bart_large.poem",
        Release::Bart(BART_LARGE),
        BYTE,
    ),
    size(
        "bart-mini",
        "bart_mini.poem",
        Release::Bart(BART_MINI),
        WIDE,
    ),
    size(
        "nomic-embed-text-v1.5",
        "nomic_embed_text_v1p5.poem",
        Release::ModernEmbedder(NOMIC),
        BYTE,
    ),
    size(
        "snowflake-arctic-embed-l-v2.0",
        "snowflake_arctic_embed_l_v2p0.poem",
        Release::ModernEmbedder(ARCTIC),
        BYTE,
    ),
    Size {
        stored: "F16",
        ..size(
            "gte-multilingual-base",
            "gte_multilingual_base.poem",
            Release::ModernEmbedder(GTE),
            BYTE,
        )
    },
    size(
        "nomic-embed-mini",
        "nomic_embed_mini.poem",
        Release::ModernEmbedder(NOMIC_MINI),
        BYTE,
    ),
    Size {
        parts: &["mlm"],
        ..size(
            "modernbert-base",
            "modernbert_base.poem",
            Release::ModernBert(MODERN_BASE),
            BYTE,
        )
    },
    Size {
        parts: &["mlm"],
        ..size(
            "modernbert-large",
            "modernbert_large.poem",
            Release::ModernBert(MODERN_LARGE),
            BYTE,
        )
    },
    Size {
        parts: &["mlm"],
        ..size(
            "modernbert-mini",
            "modernbert_mini.poem",
            Release::ModernBert(MODERN_MINI),
            WIDE,
        )
    },
    size(
        "esmc-600m",
        "esmc_600m.poem",
        Release::EsmC(ESMC_600M),
        BYTE,
    ),
    size(
        "esmc-300m",
        "esmc_300m.poem",
        Release::EsmC(ESMC_300M),
        BYTE,
    ),
    size(
        "esm-c-mini",
        "esm_c_mini.poem",
        Release::EsmC(ESMC_MINI),
        WIDE,
    ),
];

fn pins_file() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/poem_compiler/pins/encoders.txt")
}

fn hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_string()
}

/// What `contract` reads, its tensors by name: an order it lists them in is
/// nothing a load reads.
fn read(contract: &ModelContract) -> String {
    let mut contract = contract.clone();
    contract.tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let contract = serde_json::to_value(contract).expect("a contract serializes");
    hex(contract.to_string().as_bytes())
}

/// `d`, its trace's and its contract's digests, serving `parts` and no
/// other.
fn digests(d: &Deployment, src: &ztensor::Source, parts: &[&str]) -> Result<String, String> {
    let mut live: Vec<&str> = d.deploy.parts.iter().map(String::as_str).collect();
    live.sort_unstable();
    if live != parts {
        return Err(format!("serves the parts {live:?}, not {parts:?}"));
    }
    let trace = d
        .recorded(Platform::Cuda)
        .map_err(|e| format!("does not trace: {}", e.0))?;
    Ok(format!(
        "{} {}",
        hex(poem_ir::canon::normal(&trace).as_bytes()),
        read(&loads(d, src)?)
    ))
}

#[test]
fn every_encoder_entry_is_served_as_pinned() {
    let mut text = String::new();
    let (mut failed, mut deployments) = (Vec::new(), 0);
    for s in SIZES {
        let with_parts = (!s.parts.is_empty()).then_some((Bf16, s.parts));
        let older = s.bare.iter().map(|&dtype| (dtype, &[][..]));
        for (dtype, parts) in older.chain(with_parts) {
            deployments += 1;
            let name: String = [s.older]
                .iter()
                .chain(parts)
                .map(|p| format!("{p}-"))
                .collect::<String>()
                + &format!("{dtype:?}").to_lowercase();
            let dir = Scratch::new("pinned-encoder");
            let src = s.release.written(dir.path(), s.stored, parts);
            let target = poem::Precision::of(dtype);
            let mut rows = vec![(
                "imported",
                imported(s.entry, target, parts, None)
                    .map_err(|e| format!("serves nothing: {}", e.0))
                    .and_then(|d| digests(&d, &src, parts)),
            )];
            if dtype == Bf16 {
                let bf16_dir = Scratch::new("pinned-encoder-bf16");
                let bf16 = s.release.written(bf16_dir.path(), "BF16", parts);
                for (how, src) in [("stored", &bf16), ("stored-wide", &src)] {
                    let is = served(s.entry, src)
                        .map_err(|e| format!("serves nothing: {}", e.0))
                        .and_then(|d| digests(&d, src, parts));
                    rows.push((how, is));
                }
            }
            for (how, is) in rows {
                match is {
                    Ok(is) => writeln!(text, "{name} {how} {is}").unwrap(),
                    Err(why) => failed.push(format!("`{name}` (`{}`) {how}: {why}", s.entry)),
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    assert_eq!(deployments, 63, "the older packages' deployments");
    if std::env::var_os("PIE_PIN_UPDATE").is_some_and(|v| v == "1") {
        std::fs::write(pins_file(), &text).unwrap();
        return;
    }
    let was = std::fs::read_to_string(pins_file()).expect("pins/encoders.txt");
    let moved: Vec<String> = was
        .lines()
        .zip(text.lines())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("pinned {a}\n    is {b}"))
        .collect();
    assert!(
        moved.is_empty() && was.lines().count() == text.lines().count(),
        "digests moved (PIE_PIN_UPDATE=1 to repin; say why in the commit):\n{}",
        moved.join("\n")
    );
}
