use std::collections::BTreeMap;

use serde_json::{Value, json};
use tokenizer::loader::gguf::Tables;
use tokenizer::{Kind, Prepend, Source, Tokenizer, TokenizerSpec};

use crate::common::{MergeFormat, byte_level_json, gemma_json, unigram_json};

const SPLIT: &str = r"\p{N}{1,3}| ?\p{L}+|\s+";

fn byte_bpe(split: Option<&str>) -> Kind {
    Kind::ByteBpe {
        split: split.map(str::to_string),
        prefer_whole_token: false,
        nfc: false,
        collapse_whitespace: false,
        lowercase: false,
        end_of_word: None,
    }
}

fn spec(kind: Kind, vocab: u32, specials: &[(&str, u32)]) -> TokenizerSpec {
    TokenizerSpec {
        kind,
        vocab,
        specials: specials
            .iter()
            .map(|(token, id)| (token.to_string(), *id))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn read(spec: &TokenizerSpec, json: &Value) -> anyhow::Result<Tokenizer> {
    let bytes = serde_json::to_vec(json).unwrap();
    Tokenizer::from_spec(spec, Source::HfJson(&bytes))
}

/// The error a refused read reports, with its causes.
fn refusal<T>(result: anyhow::Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(why) => format!("{why:#}"),
    }
}

fn byte_level() -> Value {
    byte_level_json(Value::Null, &[SPLIT], false, MergeFormat::Tuple, false)
}

#[test]
fn a_tokenizer_json_reads_as_the_spec_states_it() {
    let tokenizer = read(
        &spec(byte_bpe(Some(SPLIT)), 261, &[("<|special|>", 260)]),
        &byte_level(),
    )
    .unwrap();
    assert_eq!(tokenizer.encode("1234"), vec![257, u32::from(b'4')]);
    // `None` takes the file's own split.
    read(&spec(byte_bpe(None), 261, &[]), &byte_level()).unwrap();
}

#[test]
fn a_tokenizer_json_that_disagrees_with_the_spec_is_refused() {
    let cases = [
        (spec(byte_bpe(Some(r"\p{N}")), 261, &[]), "split"),
        (
            spec(
                Kind::ByteBpe {
                    split: None,
                    prefer_whole_token: true,
                    nfc: false,
                    collapse_whitespace: false,
                    lowercase: false,
                    end_of_word: None,
                },
                261,
                &[],
            ),
            "prefer_whole_token",
        ),
        (spec(byte_bpe(None), 300, &[]), "300-token"),
        (spec(byte_bpe(None), 261, &[("<|special|>", 7)]), "id 7"),
        (
            spec(byte_bpe(None), 261, &[("<|absent|>", 7)]),
            "no such token",
        ),
        (
            spec(
                Kind::WordPiece {
                    prefix: "##".into(),
                    unk_id: 0,
                    lowercase: false,
                },
                261,
                &[],
            ),
            "wordpiece",
        ),
    ];
    for (spec, why) in cases {
        let err = refusal(read(&spec, &byte_level()));
        assert!(err.contains(why), "expected {why:?} in {err:?}");
    }
}

#[test]
fn a_sentencepiece_bpe_reads_as_the_spec_states_it() {
    let kind = |prepend| Kind::SentencePieceBpe {
        replacement: "\u{2581}".into(),
        prepend,
        unk_id: 0,
    };
    read(
        &spec(kind(Prepend::None), 263, &[("<special>", 262)]),
        &gemma_json(),
    )
    .unwrap();
    let err = refusal(read(&spec(kind(Prepend::Always), 263, &[]), &gemma_json()));
    assert!(err.contains("prepend"), "{err}");
}

#[test]
fn a_unigram_reads_as_the_spec_states_it() {
    let kind = |unk_id| Kind::Unigram {
        replacement: "\u{2581}".into(),
        prepend_always: true,
        unk_id,
    };
    read(&spec(kind(3), 12, &[("</s>", 1)]), &unigram_json()).unwrap();
    let err = refusal(read(&spec(kind(2), 12, &[]), &unigram_json()));
    assert!(err.contains("unk_id"), "{err}");
}

/// The byte-level fixture's vocabulary and merges as GGUF tables, plus one
/// control token.
fn gguf_tables() -> (Vec<String>, Vec<i64>, Vec<String>) {
    let vocab = byte_level()["model"]["vocab"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(token, id)| (id.as_u64().unwrap(), token.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut tokens: Vec<String> = vocab.into_values().collect();
    let mut types = vec![1i64; tokens.len()];
    tokens.push("<|end|>".into());
    types.push(3);
    let merges = byte_level()["model"]["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            format!(
                "{} {}",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            )
        })
        .collect();
    (tokens, types, merges)
}

#[test]
fn a_gguf_reads_with_the_specs_split() {
    let (tokens, token_types, merges) = gguf_tables();
    let vocab = tokens.len() as u32;
    let tables = Tables {
        model: "gpt2",
        pre: Some("anything"),
        tokens: &tokens,
        token_types: &token_types,
        merges: &merges,
    };
    let tokenizer = Tokenizer::from_spec(
        &spec(byte_bpe(Some(SPLIT)), vocab, &[("<|end|>", vocab - 1)]),
        Source::Gguf(tables),
    )
    .unwrap();
    assert_eq!(tokenizer.encode("1234"), vec![257, u32::from(b'4')]);
    assert_eq!(tokenizer.split_regex(), Some(SPLIT));

    let why = refusal(tokenizer::loader::gguf::from_tables(&tables));
    assert!(why.contains("from_spec"), "{why}");
    let why = refusal(Tokenizer::from_spec(
        &spec(byte_bpe(None), vocab, &[]),
        Source::Gguf(tables),
    ));
    assert!(why.contains("split regex"), "{why}");
}

#[test]
fn a_spec_is_plain_json() {
    let spec: TokenizerSpec = serde_json::from_value(json!({
        "kind": {"type": "byte_bpe", "split": SPLIT, "prefer_whole_token": true},
        "vocab": 261,
        "specials": {"<|special|>": 260}
    }))
    .unwrap();
    assert_eq!(
        spec.kind,
        Kind::ByteBpe {
            split: Some(SPLIT.into()),
            prefer_whole_token: true,
            nfc: false,
            collapse_whitespace: false,
            lowercase: false,
            end_of_word: None,
        }
    );
}
