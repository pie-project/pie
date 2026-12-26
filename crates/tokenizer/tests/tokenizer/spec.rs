use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use tokenizer::{Candidate, Kind, Mark, Prepend, Source, Specials, Tokenizer, TokenizerSpec};

use crate::common::{MergeFormat, TEXTS, byte_level_json, gemma_json};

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
        shown: BTreeSet::new(),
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
fn a_source_stated_as_shifted_is_read_at_its_own_ids() {
    let below = [("<pad>", 0), ("<bos>", 1), ("<|special|>", 262)];
    let spec = TokenizerSpec {
        offset: 2,
        ..spec(byte_bpe(Some(SPLIT)), 263, &below)
    };
    let mut json = byte_level();
    for id in json["model"]["vocab"].as_object_mut().unwrap().values_mut() {
        *id = json!(id.as_u64().unwrap() + 2);
    }
    json["model"]["vocab"]["<pad>"] = json!(0);
    json["model"]["vocab"]["<bos>"] = json!(1);
    let added = json["added_tokens"].as_array_mut().unwrap();
    for token in added.iter_mut() {
        token["id"] = json!(token["id"].as_u64().unwrap() + 2);
    }
    for (content, id) in [("<pad>", 0), ("<bos>", 1)] {
        let mut token = added[0].clone();
        token["content"] = json!(content);
        token["id"] = json!(id);
        added.push(token);
    }
    let shifted = spec.at_the_models_ids().unwrap();
    assert_eq!(
        read(&shifted, &json).unwrap().encode("<bos>1234"),
        read(&spec, &byte_level()).unwrap().encode("<bos>1234")
    );
    // Stated wrongly, either way, it is refused by a special or the count.
    assert!(read(&shifted, &byte_level()).is_err());
    assert!(read(&spec, &json).is_err());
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
fn a_candidate_is_a_relative_path_or_the_gguf_metadata() {
    assert_eq!(
        Candidate::parse("gguf:tokenizer.ggml").unwrap(),
        Candidate::GgufMetadata
    );
    assert_eq!(
        Candidate::parse("tokenizer_2/tokenizer.json").unwrap(),
        Candidate::File("tokenizer_2/tokenizer.json")
    );
    assert_eq!(
        Candidate::parse("shifted:tokenizer.json").unwrap(),
        Candidate::Shifted("tokenizer.json")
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

/// A release may split as `resplit:`'s named split, which may hold `:` and
/// `+`: read so, it holds the spec's; a third split, or the named one through
/// a plain candidate, is refused.
#[test]
fn a_release_splitting_as_named_holds_the_spec_s_split() {
    let older = r"(?i:\p{N})+| ?\p{L}+|\s+";
    let text = format!("resplit:tokenizer.json:{older}");
    let resplit = Candidate::Resplit {
        file: "tokenizer.json",
        split: older,
    };
    assert_eq!(Candidate::parse(&text).unwrap(), resplit);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    let write = |split: &str| {
        let json = byte_level_json(Value::Null, &[split], false, MergeFormat::Tuple, false);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    };
    let ours = spec(byte_bpe(Some(SPLIT)), 261, &[("<|special|>", 260)]);
    write(older);
    // Split as `older` would, `1234` is one piece, read 258.
    let read = Tokenizer::from_spec_file_resplit(&ours, &path, older).unwrap();
    assert_eq!(read.encode("1234"), vec![257, u32::from(b'4')]);
    assert!(refusal(Tokenizer::from_spec_file(&ours, &path)).contains("split step"));
    write(GPT2_SPLIT);
    let third = refusal(Tokenizer::from_spec_file_resplit(&ours, &path, older));
    assert!(third.contains("split step"), "{third}");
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
