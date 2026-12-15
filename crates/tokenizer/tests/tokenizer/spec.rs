use std::collections::BTreeMap;

use serde_json::{Value, json};
use tokenizer::loader::gguf::Tables;
use tokenizer::{Candidate, Kind, Prepend, Source, Specials, Tokenizer, TokenizerSpec};

use crate::common::{MergeFormat, TEXTS, byte_level_json, gemma_json, mapped, unigram_json};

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
        roles: BTreeMap::new(),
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

/// A byte-level vocabulary as both sources spell it: its merges (as byte
/// strings), its added tokens (content, special), and the unused padding a
/// GGUF appends past them.
struct Vocabulary {
    merges: Vec<(Vec<u8>, Vec<u8>)>,
    added: Vec<(&'static str, bool)>,
    padding: usize,
}

const ADDED_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl Vocabulary {
    fn new() -> Self {
        let mut merges = Vec::new();
        // Each word, merged left to right from its bytes.
        for word in [
            "he",
            "hello",
            " world",
            " the",
            "the",
            " quick",
            "12",
            "123",
            " fn",
            " main",
            "  ",
            "\n\n",
            "caf\u{e9}",
            "\u{4f60}\u{597d}",
            "\u{65e5}\u{672c}",
            " \u{43c}\u{438}\u{440}",
            "ing",
            " is",
        ] {
            let bytes = word.as_bytes();
            for end in 2..=bytes.len() {
                let pair = (bytes[..end - 1].to_vec(), bytes[end - 1..end].to_vec());
                if !merges.contains(&pair) {
                    merges.push(pair);
                }
            }
        }
        Self {
            merges,
            added: vec![
                ("<|im_start|>", true),
                ("<|im_end|>", true),
                ("<tool_call>", false),
            ],
            padding: 3,
        }
    }

    /// Every base token, by id: the 256 bytes, then each merge's product.
    fn base(&self) -> Vec<String> {
        (0u8..=255)
            .map(|byte| mapped(&[byte]))
            .chain(
                self.merges
                    .iter()
                    .map(|(left, right)| mapped(&[left.as_slice(), right].concat())),
            )
            .collect()
    }

    fn merge_strings(&self) -> Vec<String> {
        self.merges
            .iter()
            .map(|(left, right)| format!("{} {}", mapped(left), mapped(right)))
            .collect()
    }

    fn json(&self) -> Value {
        let base = self.base();
        let vocab: serde_json::Map<String, Value> = base
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), json!(id)))
            .collect();
        let added: Vec<Value> = self
            .added
            .iter()
            .enumerate()
            .map(|(i, (content, special))| {
                json!({
                    "id": base.len() + i, "content": content, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false, "special": special
                })
            })
            .collect();
        json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": ADDED_SPLIT}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab, "merges": self.merge_strings()
            }
        })
    }

    /// `tokenizer.ggml.tokens` and `tokenizer.ggml.token_type`.
    fn gguf(&self) -> (Vec<String>, Vec<i64>) {
        let mut tokens = self.base();
        let mut types = vec![1i64; tokens.len()];
        for (content, special) in &self.added {
            tokens.push(content.to_string());
            types.push(if *special { 3 } else { 4 });
        }
        for pad in 0..self.padding {
            tokens.push(format!("[PAD{}]", tokens.len() + pad));
            types.push(5);
        }
        (tokens, types)
    }

    fn spec(&self) -> TokenizerSpec {
        let vocab = (256 + self.merges.len() + self.added.len()) as u32;
        TokenizerSpec {
            kind: Kind::ByteBpe {
                split: Some(ADDED_SPLIT.into()),
                prefer_whole_token: false,
                nfc: true,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab,
            specials: BTreeMap::from([
                ("<|im_start|>".to_string(), vocab - 3),
                ("<|im_end|>".to_string(), vocab - 2),
            ]),
            roles: BTreeMap::new(),
        }
    }
}

#[test]
fn a_gguf_encodes_and_decodes_as_its_tokenizer_json_does() {
    let vocabulary = Vocabulary::new();
    let spec = vocabulary.spec();
    let from_json = read(&spec, &vocabulary.json()).unwrap();
    let (tokens, token_types) = vocabulary.gguf();
    let merges = vocabulary.merge_strings();
    let tables = Tables {
        model: "gpt2",
        // Names nothing this reads: the split is the spec's.
        pre: Some("a-pre-tokenizer-name"),
        tokens: &tokens,
        token_types: &token_types,
        merges: &merges,
    };
    let from_gguf = Tokenizer::from_spec(&spec, Source::Gguf(tables)).unwrap();
    assert_eq!(from_gguf.vocab_size(), from_json.vocab_size());
    assert_eq!(from_gguf.split_regex(), from_json.split_regex());

    let mut texts: Vec<String> = TEXTS.iter().map(|t| t.to_string()).collect();
    texts.extend(
        [
            "hello world, the quick 123 fn main",
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
            "<tool_call>{\"name\": \"f\"}</tool_call>",
            "cafe\u{301} \u{4f60}\u{597d} \u{65e5}\u{672c} \u{43c}\u{438}\u{440}",
            "    indented\n\n\n    code  \t",
            "<|im_end|><|im_end|>the<|im_start",
        ]
        .map(str::to_string),
    );
    for text in &texts {
        let ids = from_json.encode(text);
        assert_eq!(from_gguf.encode(text), ids, "{text:?}");
        for specials in [Specials::Keep, Specials::Skip] {
            assert_eq!(
                from_gguf.decode(&ids, specials),
                from_json.decode(&ids, specials),
                "{text:?} {specials:?}"
            );
        }
    }
    // The fixture exercises merges and added tokens, not only bytes.
    let ids = from_gguf.encode("<|im_start|>hello world<tool_call>");
    assert_eq!(ids.len(), 4, "{ids:?}");
}

/// LiquidAI/LFM2-8B-A1B's `tokenizer.json` writes its decoder so.
#[test]
fn a_byte_level_decoder_alone_in_a_sequence_is_that_decoder() {
    let vocabulary = Vocabulary::new();
    let spec = vocabulary.spec();
    let plain = vocabulary.json();
    let alone = read(&spec, &plain).unwrap();
    let mut wrapped = plain.clone();
    wrapped["decoder"] = json!({"type": "Sequence", "decoders": [plain["decoder"]]});
    let in_sequence = read(&spec, &wrapped).unwrap();
    for text in TEXTS {
        let ids = alone.encode(text);
        assert_eq!(in_sequence.encode(text), ids, "{text:?}");
        assert_eq!(
            in_sequence.decode(&ids, Specials::Keep),
            alone.decode(&ids, Specials::Keep),
            "{text:?}"
        );
    }

    wrapped["decoder"] =
        json!({"type": "Sequence", "decoders": [plain["decoder"], {"type": "Fuse"}]});
    assert!(read(&spec, &wrapped).is_err());
}

#[test]
fn a_gguf_of_another_tokenizer_model_is_refused() {
    let vocabulary = Vocabulary::new();
    let (tokens, token_types) = vocabulary.gguf();
    let merges = vocabulary.merge_strings();
    for model in ["llama", "t5", "bert", ""] {
        let why = refusal(Tokenizer::from_spec(
            &vocabulary.spec(),
            Source::Gguf(Tables {
                model,
                pre: None,
                tokens: &tokens,
                token_types: &token_types,
                merges: &merges,
            }),
        ));
        assert!(why.contains("byte-level BPE (`gpt2`)"), "{model}: {why}");
    }
    // Unused tokens are padding: one in the middle is refused.
    let mut holed = token_types.clone();
    holed[10] = 5;
    let why = refusal(Tokenizer::from_spec(
        &vocabulary.spec(),
        Source::Gguf(Tables {
            model: "gpt2",
            pre: None,
            tokens: &tokens,
            token_types: &holed,
            merges: &merges,
        }),
    ));
    assert!(why.contains("follows an unused token"), "{why}");
}

#[test]
fn added_tokens_past_the_specs_vocabulary_are_read_with_no_role() {
    // A repack that appends added tokens the model never names.
    let mut vocabulary = Vocabulary::new();
    let spec = vocabulary.spec();
    vocabulary.added.push(("<|audio_start|>", true));
    vocabulary.added.push(("<tts_pad>", false));
    let tokenizer = read(&spec, &vocabulary.json()).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(tokenizer.vocab_size(), spec.vocab as usize + 2);
    let hello = tokenizer.encode("hello");
    assert_eq!(hello.len(), 1);
    assert_eq!(
        tokenizer.encode("<|audio_start|>hello<tts_pad>"),
        vec![spec.vocab, hello[0], spec.vocab + 1]
    );
    assert_eq!(
        tokenizer.decode(&[spec.vocab, hello[0], spec.vocab + 1], Specials::Keep),
        "<|audio_start|>hello<tts_pad>"
    );
    // The same from GGUF tables.
    let (tokens, token_types) = vocabulary.gguf();
    let merges = vocabulary.merge_strings();
    let tables = Tables {
        model: "gpt2",
        pre: None,
        tokens: &tokens,
        token_types: &token_types,
        merges: &merges,
    };
    Tokenizer::from_spec(&spec, Source::Gguf(tables)).unwrap();
}

#[test]
fn a_base_token_past_the_specs_vocabulary_is_refused() {
    // A merge the model does not state adds a base token, which pushes the
    // added tokens past the spec's ids.
    let mut vocabulary = Vocabulary::new();
    let spec = vocabulary.spec();
    vocabulary.merges.push((b"hello".to_vec(), b"!".to_vec()));
    let why = refusal(read(&spec, &vocabulary.json()));
    assert!(why.contains("the tokenizer holds it at"), "{why}");
    // Where no added token follows the base, the id count alone refuses
    // it: the extra id is of the base vocabulary.
    let mut vocabulary = Vocabulary::new();
    vocabulary.added.clear();
    vocabulary.padding = 0;
    let mut spec = vocabulary.spec();
    spec.specials.clear();
    read(&spec, &vocabulary.json()).unwrap();
    vocabulary.merges.push((b"hello".to_vec(), b"!".to_vec()));
    let why = refusal(read(&spec, &vocabulary.json()));
    assert!(why.contains("only added tokens may follow"), "{why}");
    let (tokens, token_types) = vocabulary.gguf();
    let merges = vocabulary.merge_strings();
    let why = refusal(Tokenizer::from_spec(
        &spec,
        Source::Gguf(Tables {
            model: "gpt2",
            pre: None,
            tokens: &tokens,
            token_types: &token_types,
            merges: &merges,
        }),
    ));
    assert!(why.contains("only added tokens may follow"), "{why}");
    // Fewer ids than the spec states is refused as before.
    let mut short = Vocabulary::new();
    let spec = short.spec();
    short.added.pop();
    let why = refusal(read(&spec, &short.json()));
    assert!(why.contains("-token vocabulary"), "{why}");
}

#[test]
fn a_candidate_is_a_relative_path_or_the_gguf_metadata() {
    assert_eq!(
        Candidate::parse("gguf:tokenizer.ggml").unwrap(),
        Candidate::GgufMetadata
    );
    assert_eq!(
        Candidate::parse("tokenizer_2/tokenizer.json").unwrap(),
        Candidate::File("tokenizer_2/tokenizer.json")
    );
    for (text, why) in [
        ("gguf:tokenizer", "other than"),
        ("gguf:", "other than"),
        ("", "no file"),
        ("/etc/tokenizer.json", "inside"),
        ("../tokenizer.json", "inside"),
    ] {
        let err = refusal(Candidate::parse(text));
        assert!(err.contains(why), "{text:?}: {err}");
    }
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
