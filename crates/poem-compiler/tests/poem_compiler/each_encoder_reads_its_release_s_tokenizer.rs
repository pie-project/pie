//! Each encoder and encoder-decoder entry states the tokenizer its release
//! ships: read from the release's `tokenizer.json` (ESM-2's `vocab.txt`) as
//! the entry's spec states it (its kind's pipeline, its id count, each
//! special at its id), where a machine holds the release (the end-to-end
//! suite's sources).

use std::path::PathBuf;

/// Each entry and the release whose `tokenizer.json` it reads.
const RELEASES: &[(&str, &str)] = &[
    (
        "all_minilm_l6_v2.poem",
        "sentence-transformers--all-MiniLM-L6-v2",
    ),
    ("bge_small_en_v1p5.poem", "BAAI--bge-small-en-v1.5"),
    ("bge_base_en_v1p5.poem", "BAAI--bge-base-en-v1.5"),
    ("bge_large_en_v1p5.poem", "BAAI--bge-large-en-v1.5"),
    (
        "all_mpnet_base_v2.poem",
        "sentence-transformers--all-mpnet-base-v2",
    ),
    ("modernbert_base.poem", "answerdotai--ModernBERT-base"),
    ("modernbert_large.poem", "answerdotai--ModernBERT-large"),
    ("bge_m3.poem", "BAAI--bge-m3"),
    (
        "multilingual_e5_large.poem",
        "intfloat--multilingual-e5-large",
    ),
    ("bge_reranker_v2_m3.poem", "BAAI--bge-reranker-v2-m3"),
    (
        "nomic_embed_text_v1p5.poem",
        "nomic-ai--nomic-embed-text-v1.5",
    ),
    (
        "snowflake_arctic_embed_l_v2p0.poem",
        "Snowflake--snowflake-arctic-embed-l-v2.0",
    ),
    (
        "gte_multilingual_base.poem",
        "Alibaba-NLP--gte-multilingual-base",
    ),
    ("esmc_600m.poem", "Synthyra--ESMplusplus_large"),
    ("esmc_300m.poem", "Synthyra--ESMplusplus_small"),
    ("flan_t5_base.poem", "google--flan-t5-base"),
    ("flan_t5_large.poem", "google--flan-t5-large"),
    ("flan_t5_xl.poem", "google--flan-t5-xl"),
    ("flan_t5_xxl.poem", "google--flan-t5-xxl"),
    ("umt5_xxl.poem", "google--umt5-xxl"),
    ("bart_base.poem", "facebook--bart-base"),
    ("bart_large.poem", "facebook--bart-large"),
];

/// ESM-2's entries and their releases, each shipping `vocab.txt` alone.
const ESM2_RELEASES: &[(&str, &str)] = &[
    ("esm2_t33_650m.poem", "facebook--esm2_t33_650M_UR50D"),
    ("esm2_t30_150m.poem", "facebook--esm2_t30_150M_UR50D"),
    ("esm2_t12_35m.poem", "facebook--esm2_t12_35M_UR50D"),
    ("esm2_t36_3b.poem", "facebook--esm2_t36_3B_UR50D"),
];

fn sources() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".cache/pie-e2e/sources")
}

/// The tokenizer `entry` states, read from `file` of `release`.
fn read(entry: &str, release: &str, file: &str) -> tokenizer::Tokenizer {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let (spec, _) = &program.tokenizers()["tokenizer"];
    tokenizer::Tokenizer::from_spec_file(spec, &sources().join(release).join(file))
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn each_encoder_reads_its_release_s_tokenizer() {
    for (entry, release) in RELEASES {
        read(entry, release, "tokenizer.json");
    }
}

#[test]
#[ignore = "reads the releases' vocabulary lists from the end-to-end suite's sources"]
fn esm2_reads_its_vocabulary_list_as_its_release_s_tokenizer_does() {
    for (entry, release) in ESM2_RELEASES {
        let tok = read(entry, release, "vocab.txt");
        for (text, ids) in crate::each_tokenizer_source_spells_as_its_release_s_reference::ESM2_IDS
        {
            assert_eq!(tok.encode(text), *ids, "{entry}: {text:?}");
        }
    }
}

/// The tokens a release's `tokenizer.json` post-processor wraps in: one
/// text's opening and closing tokens (`TemplateProcessing`'s `single`, or
/// `RobertaProcessing`'s and `BertProcessing`'s `cls` and `sep`), none where
/// it wraps in none, and the tokens it puts between a pair's two texts.
struct Wrap {
    bos: Option<String>,
    eos: Option<String>,
    between: Vec<String>,
}

fn wrap(release: &str) -> Wrap {
    let file = std::fs::read(sources().join(release).join("tokenizer.json")).unwrap();
    let json: serde_json::Value = serde_json::from_slice(&file).unwrap();
    let post = &json["post_processor"];
    let token = |v: &serde_json::Value| v.as_str().map(str::to_string);
    let special = |piece: &serde_json::Value| token(&piece["SpecialToken"]["id"]);
    let sequence = |piece: &serde_json::Value| piece.get("Sequence").is_some();
    match post["type"].as_str() {
        Some("TemplateProcessing") => {
            let single = post["single"].as_array().unwrap();
            let at = single.iter().position(sequence).unwrap();
            let pair = post["pair"].as_array().unwrap();
            let a = pair.iter().position(sequence).unwrap();
            let b = pair.iter().rposition(sequence).unwrap();
            Wrap {
                bos: single[..at].first().and_then(special),
                eos: single[at + 1..].last().and_then(special),
                between: pair[a + 1..b].iter().filter_map(special).collect(),
            }
        }
        Some(kind @ ("RobertaProcessing" | "BertProcessing")) => {
            let sep = token(&post["sep"][0]).unwrap();
            let between = if kind == "RobertaProcessing" {
                vec![sep.clone(), sep.clone()]
            } else {
                vec![sep.clone()]
            };
            Wrap {
                bos: token(&post["cls"][0]),
                eos: Some(sep),
                between,
            }
        }
        _ => Wrap {
            bos: None,
            eos: None,
            between: vec![],
        },
    }
}

/// The roles `entry`'s tokenizer states for the wrap (`bos`, `eos`, `sep`),
/// each one token of the tokenizer `file` of `release` reads as.
fn roles(entry: &str, release: &str, file: &str) -> [Option<String>; 3] {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let (spec, _) = &program.tokenizers()["tokenizer"];
    tokenizer::contract::roles(&spec.roles, &read(entry, release, file))
        .unwrap_or_else(|e| panic!("{entry}: {e}"));
    ["bos", "eos", "sep"].map(|role| spec.roles.get(role).cloned())
}

/// The rerankers, which read a pair: each states as `sep` the token its
/// release puts between the texts after the first one's `eos`.
const RERANKERS: &[&str] = &["bge_reranker_v2_m3.poem"];

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn each_embedder_states_its_release_s_wrap_as_its_roles() {
    // The embedders and rerankers: every entry but the encoder-decoders
    // (T5's and BART's releases wrap otherwise, and no embedding is read
    // from them).
    for (entry, release) in RELEASES
        .iter()
        .filter(|(entry, _)| !entry.contains("t5") && !entry.contains("bart"))
    {
        let wrap = wrap(release);
        assert!(wrap.bos.is_some() && wrap.eos.is_some(), "{release}");
        let sep = if RERANKERS.contains(entry) {
            // The pair's `a eos sep b`: `between` is `eos` then `sep`.
            assert_eq!(wrap.between.len(), 2, "{release}: {:?}", wrap.between);
            assert_eq!(Some(&wrap.between[0]), wrap.eos.as_ref(), "{release}");
            Some(wrap.between[1].clone())
        } else {
            None
        };
        assert_eq!(
            roles(entry, release, "tokenizer.json"),
            [wrap.bos, wrap.eos, sep],
            "{entry}"
        );
    }
    // ESM-2 ships no tokenizer.json; Transformers' `EsmTokenizer` wraps a
    // sequence in `<cls>` and `<eos>` (`MK` as [0, 20, 15, 2]).
    for (entry, release) in ESM2_RELEASES {
        assert_eq!(
            roles(entry, release, "vocab.txt"),
            [Some("<cls>".to_string()), Some("<eos>".to_string()), None],
            "{entry}"
        );
    }
}
