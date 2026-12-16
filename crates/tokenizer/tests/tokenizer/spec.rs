use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use tokenizer::loader::gguf::Tables;
use tokenizer::{
    Candidate, Kind, Mark, Prepend, Source, Specials, Split, Tokenizer, TokenizerSpec,
};

use crate::common::{MergeFormat, TEXTS, byte_level_json, gemma_json, mapped, unigram_json};

const SPLIT: &str = r"\p{N}{1,3}| ?\p{L}+|\s+";

fn byte_bpe(split: Option<&str>) -> Kind {
    Kind::ByteBpe {
        split: split.map(Into::into),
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
        text: BTreeSet::new(),
        offset: 0,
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

/// A file splitting in two steps reads where the spec states both, in its
/// order; a spec stating one of them, or both in the other order, is
/// refused.
#[test]
fn a_split_in_steps_is_checked_step_by_step() {
    const DIGITS: &str = r"\p{N}{1,3}";
    const WORDS: &str = r" ?\p{L}+|\s+|\p{N}+";
    let file = byte_level_json(
        Value::Null,
        &[DIGITS, WORDS],
        false,
        MergeFormat::Tuple,
        false,
    );
    let steps = |steps: &[&str]| Kind::ByteBpe {
        split: Some(Split::from(
            steps.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )),
        prefer_whole_token: false,
        nfc: false,
        collapse_whitespace: false,
        lowercase: false,
        end_of_word: None,
    };
    read(&spec(steps(&[DIGITS, WORDS]), 261, &[]), &file).unwrap();
    let why = refusal(read(&spec(byte_bpe(Some(DIGITS)), 261, &[]), &file));
    assert!(why.contains("1 steps and the tokenizer file in 2"), "{why}");
    let why = refusal(read(&spec(steps(&[WORDS, DIGITS]), 261, &[]), &file));
    assert!(why.contains("split step 0"), "{why}");
    // One regex stated as a list of one is that regex.
    assert_eq!(Split::from(vec![SPLIT.to_string()]), Split::from(SPLIT));
}

/// One regex serializes as the plain string it always did; steps as a list.
#[test]
fn a_split_serializes_as_a_string_or_a_list() {
    assert_eq!(
        serde_json::to_value(Split::from(SPLIT)).unwrap(),
        json!(SPLIT)
    );
    let steps = Split::from(vec!["a".to_string(), "b".to_string()]);
    assert_eq!(serde_json::to_value(&steps).unwrap(), json!(["a", "b"]));
    assert_eq!(
        serde_json::from_value::<Split>(json!(["a", "b"])).unwrap(),
        steps
    );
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
        split_cjk: false,
    };
    read(
        &spec(kind(Some(Prepend::None)), 263, &[("<special>", 262)]),
        &gemma_json(),
    )
    .unwrap();
    let err = refusal(read(
        &spec(kind(Some(Prepend::Always)), 263, &[]),
        &gemma_json(),
    ));
    assert!(err.contains("prepend"), "{err}");
}

/// A char BPE split at word and punctuation runs, as Chatterbox's is: its
/// spaces the token `[SPACE]`.
fn spaced_char_bpe() -> Value {
    let added = |id: u32, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    json!({
        "version": "1.0",
        "added_tokens": [added(0, "[STOP]"), added(1, "[UNK]"), added(2, "[SPACE]")],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "[UNK]",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": {"[STOP]": 0, "[UNK]": 1, "[SPACE]": 2, "h": 3, "i": 4, ".": 5, "hi": 6},
            "merges": ["h i"]
        }
    })
}

#[test]
fn a_char_bpe_spells_each_space_as_the_spec_states() {
    let kind = |space_as: Option<&str>| Kind::CharBpe {
        split: Some(r"\w+|[^\w\s]+".into()),
        unk_id: Some(1),
        space_as: space_as.map(str::to_string),
    };
    let spaced = read(
        &spec(kind(Some("[SPACE]")), 7, &[("[SPACE]", 2)]),
        &spaced_char_bpe(),
    )
    .unwrap();
    // As the release encodes `" "` replaced by `"[SPACE]"` first.
    assert_eq!(spaced.encode("hi  hi."), vec![6, 2, 2, 6, 5]);
    assert_eq!(spaced.encode("[STOP]hi hi"), vec![0, 6, 2, 6]);
    assert_eq!(spaced.decode(&[6, 2, 2, 6, 5], Specials::Skip), "hi  hi.");
    let mut stream = std::sync::Arc::new(spaced).decoder(Specials::Skip);
    assert_eq!(stream.feed(&[6, 2]) + &stream.feed(&[6, 5]), "hi hi.");
    // Kept through the canonical form.
    let rebuilt = read(&spec(kind(Some("[SPACE]")), 7, &[]), &spaced_char_bpe())
        .and_then(|t| Tokenizer::from_canonical(&t.to_canonical()?))
        .unwrap();
    assert_eq!(rebuilt.encode("hi hi"), vec![6, 2, 6]);
    // Without it, a space is a gap between words, and decodes as a join.
    let plain = read(&spec(kind(None), 7, &[]), &spaced_char_bpe()).unwrap();
    assert_eq!(plain.encode("hi  hi."), vec![6, 6, 5]);
    let err = refusal(read(&spec(kind(Some("[GAP]")), 7, &[]), &spaced_char_bpe()));
    assert!(err.contains("spells no such token"), "{err}");
}

/// Gemma's fixture, its pieces two CJK characters and the characters each
/// alone too.
fn cjk_sentencepiece() -> Value {
    let mut json = gemma_json();
    let vocab = json["model"]["vocab"].as_object_mut().unwrap();
    for (token, id) in [("你", 263), ("好", 264), ("你好", 265), ("▁你好", 266)] {
        vocab.insert(token.into(), json!(id));
    }
    let merges = json["model"]["merges"].as_array_mut().unwrap();
    merges.push(json!(["你", "好"]));
    merges.push(json!(["▁", "你好"]));
    json
}

#[test]
fn a_sentencepiece_bpe_splits_its_cjk_pieces_as_the_spec_states() {
    let kind = |split_cjk| Kind::SentencePieceBpe {
        replacement: "\u{2581}".into(),
        prepend: Some(Prepend::None),
        unk_id: 0,
        split_cjk,
    };
    let whole = read(&spec(kind(false), 267, &[]), &cjk_sentencepiece()).unwrap();
    assert_eq!(whole.encode("你好b"), vec![265, 3]);
    assert_eq!(whole.encode(" 你好"), vec![266]);
    // Each piece of CJK characters as its characters' pieces, the word
    // marker dropped, as VoxCPM's release encodes.
    let split = read(&spec(kind(true), 267, &[]), &cjk_sentencepiece()).unwrap();
    assert_eq!(split.encode("你好b"), vec![263, 264, 3]);
    assert_eq!(split.encode(" 你好"), vec![263, 264]);
    assert_eq!(split.encode("a b"), whole.encode("a b"));
    let rebuilt = Tokenizer::from_canonical(&split.to_canonical().unwrap()).unwrap();
    assert_eq!(rebuilt.encode("<special>你好"), vec![262, 263, 264]);
}

#[test]
fn a_spec_shifts_the_sources_ids_by_its_offset() {
    let shifted = |specials: &[(&str, u32)]| TokenizerSpec {
        offset: 2,
        ..spec(byte_bpe(Some(SPLIT)), 263, specials)
    };
    let below = [("<pad>", 0), ("<bos>", 1), ("<|special|>", 262)];
    let tokenizer = read(&shifted(&below), &byte_level()).unwrap();
    // The source's ids two higher, the specials it does not hold below them.
    assert_eq!(tokenizer.encode("1234"), vec![259, u32::from(b'4') + 2]);
    assert_eq!(tokenizer.encode("<bos>1"), vec![1, u32::from(b'1') + 2]);
    assert_eq!(tokenizer.decode(&[1, 259], Specials::Skip), "123");
    assert_eq!(tokenizer.token_to_id("<|special|>"), Some(262));
    let rebuilt = Tokenizer::from_canonical(&tokenizer.to_canonical().unwrap()).unwrap();
    assert_eq!(
        rebuilt.encode("<pad>1234"),
        vec![0, 259, u32::from(b'4') + 2]
    );
    let err = refusal(read(&shifted(&[("<pad>", 0)]), &byte_level()));
    assert!(err.contains("names no special at id 1"), "{err}");
}

#[test]
fn a_shifted_tokenizer_still_matches_its_normalized_tokens_after_the_normalizer() {
    let mut json = gemma_json();
    json["added_tokens"].as_array_mut().unwrap().push(
        json!({"id": 263, "content": "▁▁", "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": true, "special": false}),
    );
    let of = |offset, vocab, specials: &[(&str, u32)]| TokenizerSpec {
        offset,
        ..spec(
            Kind::SentencePieceBpe {
                replacement: "\u{2581}".into(),
                prepend: Some(Prepend::None),
                unk_id: 0,
                split_cjk: false,
            },
            vocab,
            specials,
        )
    };
    let plain = read(&of(0, 264, &[]), &json).unwrap();
    let shifted = read(&of(1, 265, &[("<filler>", 0)]), &json).unwrap();
    // A typed space beside a literal marker is the token only once the
    // normalizer has written the space as a marker.
    for text in ["a  b", "a ▁b", "a▁▁b"] {
        let ids = plain.encode(text);
        assert!(ids.contains(&263), "{text:?}: {ids:?}");
        let up: Vec<u32> = ids.iter().map(|id| id + 1).collect();
        assert_eq!(shifted.encode(text), up, "{text:?}");
    }
}

#[test]
fn an_unstated_prepend_is_the_file_s() {
    let marker = "\u{2581}";
    // Llama's decoder, which drops the marker in front.
    let prefixed = || {
        let mut json = gemma_json();
        json["decoder"]["decoders"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
        json
    };
    // `always` as a normalizer states it, and either as a Metaspace does.
    let mut normalized = prefixed();
    normalized["normalizer"] = json!({"type": "Sequence", "normalizers": [
        {"type": "Prepend", "prepend": marker},
        {"type": "Replace", "pattern": {"String": " "}, "content": marker},
    ]});
    normalized["pre_tokenizer"] = Value::Null;
    let metaspace = |scheme: &str| {
        let mut json = prefixed();
        json["normalizer"] = Value::Null;
        json["pre_tokenizer"] = json!({"type": "Metaspace", "replacement": marker,
            "prepend_scheme": scheme, "split": false});
        json
    };
    let kind = |prepend| Kind::SentencePieceBpe {
        replacement: marker.into(),
        prepend,
        unk_id: 0,
        split_cjk: false,
    };
    let files = [
        (gemma_json(), Prepend::None),
        (normalized, Prepend::Always),
        (metaspace("always"), Prepend::Always),
        (metaspace("first"), Prepend::First),
    ];
    // Text after a special token is where `always` and `first` part.
    let after_special = "a b<special>a b";
    let mut spelled = Vec::new();
    for (json, states) in &files {
        let pie = read(&spec(kind(None), 263, &[]), json).unwrap();
        let baked = Tokenizer::from_canonical(&pie.to_canonical().unwrap()).unwrap();
        let hf = tokenizers::Tokenizer::from_bytes(json.to_string()).unwrap();
        for text in ["a b", "ab a", "b<special>", after_special] {
            let ids = hf.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(pie.encode(text), ids, "{states:?}: {text:?}");
            assert_eq!(baked.encode(text), ids, "baked, {states:?}: {text:?}");
        }
        spelled.push(pie.encode(after_special));
        // Stated, it is held to the file's.
        for prepend in [Prepend::None, Prepend::Always, Prepend::First] {
            let stated = read(&spec(kind(Some(prepend)), 263, &[]), json);
            if prepend == *states {
                stated.unwrap();
            } else {
                let err = refusal(stated);
                assert!(err.contains("the spec states prepend"), "{err}");
            }
        }
    }
    assert_eq!(spelled[1], spelled[2]);
    assert_ne!(spelled[2], spelled[3], "`always` and `first` read alike");
    assert_ne!(spelled[0], spelled[3]);
}

#[test]
fn a_unigram_reads_as_the_spec_states_it() {
    let kind = |unk_id| Kind::Unigram {
        replacement: "\u{2581}".into(),
        prepend_always: true,
        unk_id,
        byte_fallback: false,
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
            text: BTreeSet::new(),
            offset: 0,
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

/// A vocabulary list in the manner of a protein model's `vocab.txt`: its
/// markers first, one residue a line, a mask last.
const LIST: &str = "<cls>\n<pad>\n<eos>\n<unk>\nL\nA\nG\nV\nX\n<mask>\n";

fn list_spec(split: Option<&str>) -> TokenizerSpec {
    spec(
        Kind::CharBpe {
            split: split.map(Into::into),
            unk_id: Some(3),
            space_as: None,
        },
        10,
        &[
            ("<cls>", 0),
            ("<pad>", 1),
            ("<eos>", 2),
            ("<unk>", 3),
            ("<mask>", 9),
        ],
    )
}

fn list(spec: &TokenizerSpec, text: &str) -> anyhow::Result<Tokenizer> {
    Tokenizer::from_spec(spec, Source::VocabList(text.as_bytes()))
}

#[test]
fn a_vocabulary_list_spells_each_line_at_its_number() {
    let tok = list(&list_spec(None), LIST).unwrap();
    assert_eq!(tok.vocab_size(), 10);
    // Residues one by one, a marker whole, one unlisted character unknown.
    assert_eq!(tok.encode("LAG<mask>VX"), [4, 5, 6, 9, 7, 8]);
    assert_eq!(tok.encode("LZA"), [4, 3, 5]);
    assert_eq!(tok.token_to_id("<eos>"), Some(2));
    // A CRLF list reads alike.
    let crlf = LIST.replace('\n', "\r\n");
    assert_eq!(
        list(&list_spec(None), &crlf).unwrap().encode("GAL"),
        [6, 5, 4]
    );
}

#[test]
fn a_vocabulary_list_split_on_whitespace_drops_the_gaps() {
    let tok = list(&list_spec(Some(r"[^\s]+")), LIST).unwrap();
    assert_eq!(tok.encode("LA GV"), [4, 5, 6, 7]);
    // Unsplit, the space is a character the list does not hold.
    let tok = list(&list_spec(None), LIST).unwrap();
    assert_eq!(tok.encode("LA GV"), [4, 5, 3, 6, 7]);
}

#[test]
fn a_vocabulary_list_shifted_by_its_offset_reads_its_specials_past_it() {
    // F5-TTS's: the list's ids one higher, 0 the filler below them.
    let shifted = |specials: &[(&str, u32)]| TokenizerSpec {
        offset: 1,
        ..spec(
            Kind::CharBpe {
                split: None,
                unk_id: Some(3),
                space_as: None,
            },
            11,
            specials,
        )
    };
    let tok = list(
        &shifted(&[("<filler>", 0), ("<eos>", 3), ("<mask>", 10)]),
        LIST,
    )
    .unwrap();
    assert_eq!(tok.vocab_size(), 11);
    assert_eq!(tok.encode("LZ<mask>"), [5, 4, 10]);
    assert_eq!(tok.token_to_id("<filler>"), Some(0));
    // A special is checked on the list's line, the shift below it.
    let err = refusal(list(&shifted(&[("<filler>", 0), ("<eos>", 2)]), LIST));
    assert!(err.contains("\"<eos>\" at id 1"), "{err}");
}

#[test]
fn a_vocabulary_list_read_otherwise_than_its_spec_is_refused() {
    // One line short of the count the spec states.
    let short = LIST.replace("X\n", "");
    let err = refusal(list(&list_spec(None), &short));
    assert!(
        err.contains("10-token vocabulary") && err.contains("holds 9"),
        "{err}"
    );
    // A special pinned off its line.
    let mut moved = list_spec(None);
    moved.specials.insert("<mask>".into(), 8);
    let err = refusal(list(&moved, LIST));
    assert!(err.contains("\"<mask>\" at id 8"), "{err}");
    // A token listed twice, and an empty line.
    let err = refusal(list(&list_spec(None), &LIST.replace("X\n", "L\n")));
    assert!(err.contains("listed again"), "{err}");
    let err = refusal(list(&list_spec(None), &LIST.replace("X\n", "\n")));
    assert!(err.contains("an empty token"), "{err}");
    // A kind that is not read character by character.
    let err = refusal(list(&spec(byte_bpe(Some(SPLIT)), 10, &[]), LIST));
    assert!(err.contains("character by character"), "{err}");
}

#[test]
fn a_vocabulary_list_file_is_read_by_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.txt");
    std::fs::write(&path, LIST).unwrap();
    let tok = Tokenizer::from_spec_file(&list_spec(None), &path).unwrap();
    assert_eq!(tok.encode("VAL"), [7, 5, 4]);
    // Without a spec it states no pipeline.
    let err = refusal(Tokenizer::from_file(&path));
    assert!(err.contains("vocabulary list"), "{err}");
    assert_eq!(
        Candidate::parse("vocab.txt").unwrap(),
        Candidate::File("vocab.txt")
    );
}

/// GPT-2's own split, which leaves no gap between its matches.
const GPT2_SPLIT: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// A `tokenizer.json` over GPT-2's split and the `vocab.json` + `merges.txt`
/// pair that spells the same vocabulary and merges.
fn pair_and_json() -> (Value, Vec<u8>, String) {
    let json = byte_level_json(
        Value::Null,
        &[GPT2_SPLIT],
        false,
        MergeFormat::String,
        false,
    );
    let vocab = serde_json::to_vec(&json["model"]["vocab"]).unwrap();
    let mut merges = "#version: 0.2\n".to_string();
    for merge in json["model"]["merges"].as_array().unwrap() {
        merges.push_str(merge.as_str().unwrap());
        merges.push('\n');
    }
    (json, vocab, merges)
}

fn pair(spec: &TokenizerSpec, vocab: &[u8], merges: &str) -> anyhow::Result<Tokenizer> {
    Tokenizer::from_spec(
        spec,
        Source::VocabMerges {
            vocab,
            merges: merges.as_bytes(),
            config: None,
        },
    )
}

#[test]
fn a_vocabulary_and_merges_pair_reads_as_its_tokenizer_json_does() {
    let (json, vocab, merges) = pair_and_json();
    let spec = spec(byte_bpe(Some(GPT2_SPLIT)), 261, &[("<|special|>", 260)]);
    let from_json = read(&spec, &json).unwrap();
    let from_pair = pair(&spec, &vocab, &merges).unwrap();
    for text in TEXTS.iter().copied().chain(["12345 <|special|>abc"]) {
        assert_eq!(from_pair.encode(text), from_json.encode(text), "{text:?}");
    }
    assert_eq!(from_pair.encode("1234"), vec![258]);
    assert_eq!(from_pair.encode("x<|special|>"), vec![u32::from(b'x'), 260]);
}

#[test]
fn a_vocabulary_and_merges_pair_keeps_only_what_its_split_matches() {
    // GPT-2's and CLIP's readers keep each match (`re.findall`): text the
    // split does not match is dropped, not spelled.
    let (_, vocab, merges) = pair_and_json();
    let tok = pair(&spec(byte_bpe(Some(r"\p{N}+")), 261, &[]), &vocab, &merges).unwrap();
    assert_eq!(tok.encode("12, 3"), vec![256, u32::from(b'3')]);
}

#[test]
fn a_vocabulary_and_merges_pair_read_otherwise_than_its_spec_is_refused() {
    let (_, vocab, merges) = pair_and_json();
    let err = refusal(pair(
        &spec(byte_bpe(Some(GPT2_SPLIT)), 262, &[]),
        &vocab,
        &merges,
    ));
    assert!(
        err.contains("262-token vocabulary") && err.contains("holds 261"),
        "{err}"
    );
    let err = refusal(pair(
        &spec(byte_bpe(Some(GPT2_SPLIT)), 261, &[("<|special|>", 259)]),
        &vocab,
        &merges,
    ));
    assert!(err.contains("\"<|special|>\" at id 259"), "{err}");
    let err = refusal(pair(&spec(byte_bpe(None), 261, &[]), &vocab, &merges));
    assert!(err.contains("split regex"), "{err}");
    let err = refusal(pair(&list_spec(None), &vocab, &merges));
    assert!(err.contains("byte-level BPE"), "{err}");
    let err = refusal(pair(
        &spec(byte_bpe(Some(GPT2_SPLIT)), 261, &[]),
        &vocab,
        &format!("{merges}lonely\n"),
    ));
    assert!(err.contains("no `left right` pair"), "{err}");
}

#[test]
fn a_vocabulary_and_merges_pair_is_one_candidate_of_two_files() {
    assert_eq!(
        Candidate::parse("vocab.json+merges.txt").unwrap(),
        Candidate::VocabMerges {
            vocab: "vocab.json",
            merges: "merges.txt"
        }
    );
    for text in [
        "vocab.json+",
        "+merges.txt",
        "a+b+c",
        "../vocab.json+merges.txt",
    ] {
        refusal(Candidate::parse(text));
    }
    let (_, vocab, merges) = pair_and_json();
    let dir = tempfile::tempdir().unwrap();
    let (v, m) = (dir.path().join("vocab.json"), dir.path().join("merges.txt"));
    std::fs::write(&v, vocab).unwrap();
    std::fs::write(&m, merges).unwrap();
    let tok =
        Tokenizer::from_spec_pair(&spec(byte_bpe(Some(GPT2_SPLIT)), 261, &[]), &v, &m).unwrap();
    assert_eq!(tok.encode("123"), vec![257]);
}

fn configured(
    spec: &TokenizerSpec,
    vocab: &[u8],
    merges: &str,
    config: &Value,
) -> anyhow::Result<Tokenizer> {
    let config = serde_json::to_vec(config).unwrap();
    Tokenizer::from_spec(
        spec,
        Source::VocabMerges {
            vocab,
            merges: merges.as_bytes(),
            config: Some(&config),
        },
    )
}

/// A `tokenizer_config.json` naming `<|special|>` (in the vocabulary) and
/// two tokens past it.
fn added_config() -> Value {
    json!({
        "added_tokens_decoder": {
            "260": {"content": "<|special|>", "special": true},
            "261": {"content": "<|a|>", "special": true},
            "262": {"content": "<b>", "special": false},
        }
    })
}

#[test]
fn a_vocabulary_and_merges_pair_takes_its_config_s_added_tokens() {
    let (_, vocab, merges) = pair_and_json();
    let spec = spec(
        byte_bpe(Some(GPT2_SPLIT)),
        263,
        &[("<|special|>", 260), ("<|a|>", 261)],
    );
    let tok = configured(&spec, &vocab, &merges, &added_config()).unwrap();
    assert_eq!(tok.vocab_size(), 263);
    assert_eq!(
        tok.encode("12<|a|>1234<b><|special|>"),
        vec![256, 261, 258, 262, 260]
    );
    assert_eq!(tok.token_to_id("<b>"), Some(262));
}

#[test]
fn a_config_that_disagrees_with_its_pair_or_spec_is_refused() {
    let (_, vocab, merges) = pair_and_json();
    let spec_of = |n, specials: &[(&str, u32)]| spec(byte_bpe(Some(GPT2_SPLIT)), n, specials);
    // The count is the vocabulary's and the config's past it together.
    let err = refusal(configured(
        &spec_of(262, &[]),
        &vocab,
        &merges,
        &added_config(),
    ));
    assert!(err.contains("holds 263"), "{err}");
    // An added token past the vocabulary leaves a gap.
    let mut gap = added_config();
    gap["added_tokens_decoder"]["264"] = gap["added_tokens_decoder"]["262"].take();
    gap["added_tokens_decoder"]
        .as_object_mut()
        .unwrap()
        .remove("262");
    let err = refusal(configured(&spec_of(263, &[]), &vocab, &merges, &gap));
    assert!(err.contains("gap"), "{err}");
    // An added token within the vocabulary names another token.
    let mut moved = added_config();
    moved["added_tokens_decoder"]["259"] = json!({"content": "<|x|>", "special": true});
    let err = refusal(configured(&spec_of(263, &[]), &vocab, &merges, &moved));
    assert!(err.contains("\"<|x|>\" at id 259"), "{err}");
    // A special pinned where the config adds another.
    let err = refusal(configured(
        &spec_of(263, &[("<|a|>", 262)]),
        &vocab,
        &merges,
        &added_config(),
    ));
    assert!(err.contains("config adds \"<b>\""), "{err}");
}

#[test]
fn a_pair_file_reads_the_config_beside_it() {
    let (_, vocab, merges) = pair_and_json();
    let dir = tempfile::tempdir().unwrap();
    let (v, m) = (dir.path().join("vocab.json"), dir.path().join("merges.txt"));
    std::fs::write(&v, vocab).unwrap();
    std::fs::write(&m, merges).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&added_config()).unwrap(),
    )
    .unwrap();
    let spec = spec(byte_bpe(Some(GPT2_SPLIT)), 263, &[("<|a|>", 261)]);
    let tok = Tokenizer::from_spec_pair(&spec, &v, &m).unwrap();
    assert_eq!(tok.encode("<|a|>1"), vec![261, u32::from(b'1')]);
}

/// A model config holding a character map under `"vocab"`: ids 1 to 5 of
/// eight, 0, 6 and 7 unnamed.
fn char_config() -> Value {
    json!({
        "n_token": 8,
        "vocab": {";": 1, "a": 2, " ": 3, "ə": 4, "ˈ": 5},
    })
}

fn char_map(spec: &TokenizerSpec, config: &Value, key: &str) -> anyhow::Result<Tokenizer> {
    let file = serde_json::to_vec(config).unwrap();
    Tokenizer::from_spec(spec, Source::CharMap { file: &file, key })
}

fn char_spec(unk_id: Option<u32>) -> TokenizerSpec {
    spec(
        Kind::CharBpe {
            split: None,
            unk_id,
            space_as: None,
        },
        8,
        &[],
    )
}

#[test]
fn a_character_map_spells_each_character_and_drops_the_rest() {
    let tok = char_map(&char_spec(None), &char_config(), "vocab").unwrap();
    assert_eq!(tok.vocab_size(), 8);
    // A space is a character like any other; `z` and `中` are not held.
    assert_eq!(tok.encode("aˈə z;中a"), vec![2, 5, 4, 3, 1, 2]);
    // With an unk stated, an unheld character spells as it.
    let tok = char_map(&char_spec(Some(7)), &char_config(), "vocab").unwrap();
    assert_eq!(tok.encode("az"), vec![2, 7]);
}

#[test]
fn a_character_map_read_otherwise_than_its_spec_is_refused() {
    let err = refusal(char_map(&char_spec(None), &char_config(), "vocabulary"));
    assert!(err.contains("no key \"vocabulary\""), "{err}");
    let err = refusal(char_map(&char_spec(None), &char_config(), "n_token"));
    assert!(err.contains("no JSON object"), "{err}");
    let mut past = char_config();
    past["vocab"]["b"] = json!(8);
    let err = refusal(char_map(&char_spec(None), &past, "vocab"));
    assert!(err.contains("past the spec's 8-token vocabulary"), "{err}");
    let mut twice = char_config();
    twice["vocab"]["b"] = json!(2);
    let err = refusal(char_map(&char_spec(None), &twice, "vocab"));
    assert!(err.contains("both map to id 2"), "{err}");
    let mut long = char_config();
    long["vocab"]["ab"] = json!(6);
    let err = refusal(char_map(&char_spec(None), &long, "vocab"));
    assert!(err.contains("no single character"), "{err}");
    let err = refusal(char_map(
        &spec(
            Kind::CharBpe {
                split: None,
                unk_id: None,
                space_as: None,
            },
            8,
            &[(";", 2)],
        ),
        &char_config(),
        "vocab",
    ));
    assert!(err.contains("\";\" at id 2"), "{err}");
    let err = refusal(char_map(
        &spec(byte_bpe(Some(SPLIT)), 8, &[]),
        &char_config(),
        "vocab",
    ));
    assert!(err.contains("character by character"), "{err}");
}

#[test]
fn a_character_map_is_one_candidate_of_a_file_and_a_key() {
    assert_eq!(
        Candidate::parse("config.json#vocab").unwrap(),
        Candidate::CharMap {
            file: "config.json",
            key: "vocab"
        }
    );
    for text in [
        "config.json#",
        "#vocab",
        "a.json#b#c",
        "../config.json#vocab",
    ] {
        refusal(Candidate::parse(text));
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    std::fs::write(&path, serde_json::to_vec(&char_config()).unwrap()).unwrap();
    let tok = Tokenizer::from_spec_char_map(&char_spec(None), &path, "vocab").unwrap();
    assert_eq!(tok.encode("a;"), vec![2, 1]);
}

#[test]
fn a_gguf_json_candidate_names_a_metadata_key() {
    assert_eq!(
        Candidate::parse("gguf-json:arch.tokenizer.json").unwrap(),
        Candidate::GgufJson("arch.tokenizer.json")
    );
    assert_eq!(tokenizer::GGUF_JSON, "gguf-json:");
    refusal(Candidate::parse("gguf-json:"));
}

#[test]
fn a_token_stated_as_text_is_matched_in_data_and_a_marker_is_not() {
    let added = |content: &str, id: u32, special: bool| {
        json!({
            "id": id, "content": content, "special": special, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
        })
    };
    let mut json = byte_level();
    let tokens = json["added_tokens"].as_array_mut().unwrap();
    tokens.push(added("<b>", 261, false));
    tokens.push(added("<think>", 262, false));
    let stated = |text: &[&str], roles: &[(&str, &str)]| TokenizerSpec {
        text: text.iter().map(|t| t.to_string()).collect(),
        roles: roles
            .iter()
            .map(|(role, token)| (role.to_string(), token.to_string()))
            .collect(),
        ..spec(byte_bpe(Some(SPLIT)), 263, &[("<|special|>", 260)])
    };
    let plain = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
    let data = |t: &Tokenizer, text: &str| t.encode_marked(&[(Mark::Data, text)]);

    let t = read(&stated(&["<b>"], &[]), &json).unwrap();
    assert_eq!(data(&t, "<b>"), [261]);
    assert_eq!(data(&t, "<think>"), plain("<think>"));
    assert_eq!(t.encode("<b><think>"), [261, 262]);
    // An artifact keeps it.
    let baked = Tokenizer::from_canonical(&t.to_canonical().unwrap()).unwrap();
    assert_eq!(data(&baked, "<b><think>"), data(&t, "<b><think>"));
    // What a release pads with may be a word a request says.
    let t = read(&stated(&["<|special|>"], &[("pad", "<|special|>")]), &json).unwrap();
    assert_eq!(data(&t, "<|special|>"), [260]);
    // Nothing stated, nothing matched.
    let t = read(&stated(&[], &[]), &json).unwrap();
    assert_eq!(data(&t, "<b>"), plain("<b>"));

    for (spec, says) in [
        (stated(&["<i>"], &[]), "holds no such added token"),
        (stated(&["12"], &[]), "holds no such added token"),
        (stated(&["<|special|>"], &[]), "flags it special"),
        (
            stated(&["<b>"], &[("eos", "<b>")]),
            "gives it the role \"eos\"",
        ),
        (
            stated(&["<b>"], &[("eos", "<b>"), ("pad", "<b>")]),
            "gives it the role \"eos\"",
        ),
    ] {
        let why = refusal(read(&spec, &json));
        assert!(why.contains(says), "{why}");
    }
}
