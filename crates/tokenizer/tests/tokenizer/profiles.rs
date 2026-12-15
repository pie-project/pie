use std::sync::Arc;
use tokenizer::Specials;

use crate::common::{MergeFormat, byte_level_json, gemma_json, llama2_json, unigram_json};
use serde_json::json;
use tokenizer::Tokenizer;
use tokenizers::Tokenizer as HfTokenizer;

fn assert_exact(json: &serde_json::Value, texts: &[&str]) {
    let bytes = serde_json::to_vec(json).unwrap();
    let pie = Arc::new(
        std::str::from_utf8(&bytes)
            .unwrap()
            .parse::<Tokenizer>()
            .unwrap(),
    );
    let hf = HfTokenizer::from_bytes(&bytes).unwrap();

    assert_eq!(pie.vocab_size(), hf.get_vocab_size(true));
    for &text in texts {
        let ids = pie.encode(text);
        let hf_ids = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(ids, hf_ids, "encoding {text:?}");
        assert_eq!(
            pie.decode(&hf_ids, Specials::Keep),
            hf.decode(&hf_ids, false).unwrap(),
            "HF→Pie decoding {text:?}"
        );
        assert_eq!(
            pie.decode(&ids, Specials::Keep),
            hf.decode(&ids, false).unwrap(),
            "Pie→HF decoding {text:?}"
        );
        assert_eq!(
            pie.decode(&hf_ids, Specials::Skip),
            hf.decode(&hf_ids, true).unwrap(),
            "special-token filtering {text:?}"
        );

        let mut decoder = pie.decoder(Specials::Keep);
        let mut incremental = String::new();
        for token in &hf_ids {
            incremental.push_str(&decoder.feed(std::slice::from_ref(token)));
        }
        incremental.push_str(&decoder.finish());
        assert_eq!(
            incremental,
            pie.decode(&hf_ids, Specials::Keep),
            "incremental decoding {text:?}"
        );
    }
}

#[test]
fn profiles_every_case() {
    a_unigram_falls_back_to_bytes_and_fuses_its_unknowns_as_hugging_face_does();
    a_unigram_normalizes_and_splits_as_hugging_face_does();
    qwen3_profile_is_exact();
    qwen36_string_merges_are_exact();
    glm_and_nemotron_ignore_merges_are_exact();
    deepseek_multi_regex_profile_is_exact();
    gpt2_standalone_byte_level_and_legacy_model_type_are_exact();
    byte_fallback_over_a_complete_byte_level_vocabulary_is_exact();
    an_interval_a_plus_follows_repeats_as_oniguruma_reads_it();
    a_lone_replace_normalizer_without_a_pre_tokenizer_is_exact();
    a_normalized_marker_token_matches_what_the_normalizer_writes();
    a_metaspace_bpe_normalizes_splits_and_fuses_its_unknowns_as_hugging_face_does();
    falcon_punctuation_digits_byte_level_profile_is_exact();
    clip_end_of_word_suffix_and_normalizer_profile_is_exact();
    chatterbox_whitespace_char_bpe_profile_is_exact();
    bert_wordpiece_profile_is_exact();
    gemma_byte_fallback_profile_is_exact();
    grammar_bytes_are_decoder_aware_and_exclude_specials();
    a_token_s_text_is_the_bytes_it_stands_for();
    a_unigram_walks_exactly_as_hugging_face_does();
    a_unigram_survives_being_baked_and_read_back();
    a_unigram_appends_nothing_its_release_s_template_does();
    a_bpe_tokenizer_writes_no_score_plane();
}

fn qwen3_profile_is_exact() {
    let tokenizer = byte_level_json(
        json!({"type": "NFC"}),
        &[r"\p{N}|[^\p{N}]+"],
        false,
        MergeFormat::Tuple,
        false,
    );
    assert_exact(&tokenizer, &["abc", "1234", "a\u{0301}", "<|special|>abc"]);
}

fn qwen36_string_merges_are_exact() {
    let tokenizer = byte_level_json(
        json!({"type": "NFC"}),
        &[r"\p{N}|[\p{L}\p{M}]+|[^\p{L}\p{M}\p{N}]+"],
        false,
        MergeFormat::String,
        false,
    );
    assert_exact(&tokenizer, &["abc", "1234", "a\u{0301}", "Hello!"]);
}

fn glm_and_nemotron_ignore_merges_are_exact() {
    let tokenizer = byte_level_json(
        serde_json::Value::Null,
        &[r"\p{N}{1,3}|[^\p{N}]+"],
        true,
        MergeFormat::Tuple,
        false,
    );
    assert_exact(&tokenizer, &["abc", "1234", "abc<|special|>"]);

    let pie: Tokenizer = tokenizer.to_string().parse().unwrap();
    assert_eq!(pie.encode("abc"), vec![259]);
    assert_eq!(pie.encode("1234"), vec![257, b'4' as u32]);
}

fn deepseek_multi_regex_profile_is_exact() {
    let tokenizer = byte_level_json(
        json!({"type": "Sequence", "normalizers": []}),
        &[
            r"\p{N}{1,3}",
            r"[一-龥぀-ゟ゠-ヿ]+",
            r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s+",
        ],
        false,
        MergeFormat::Tuple,
        true,
    );
    assert_exact(&tokenizer, &["abc", "1234", "你好1234", "<|special|>abc"]);
}

fn byte_fallback_over_a_complete_byte_level_vocabulary_is_exact() {
    // Every byte's symbol is a token, so fallback never fires: the flag reads
    // as Hugging Face reads it, changing nothing.
    let mut tokenizer = byte_level_json(
        json!({"type": "Sequence", "normalizers": []}),
        &[r"\p{N}{1,3}|[^\p{N}]+"],
        false,
        MergeFormat::Tuple,
        false,
    );
    tokenizer["model"]["byte_fallback"] = json!(true);
    assert_exact(
        &tokenizer,
        &["abc", "1234", "héllo wörld 🙂", "abc<|special|>"],
    );

    // The bytes no UTF-8 text holds are never asked for, and may be missing.
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    for byte in [0xC0, 0xC1].into_iter().chain(0xF5..=0xFFu8) {
        let id = vocab.remove(&crate::common::mapped(&[byte])).unwrap();
        vocab.insert(format!("unused {byte}"), id);
    }
    assert_exact(
        &tokenizer,
        &["abc", "1234", "héllo wörld 🙂", "\u{10FFFF}\0"],
    );

    // A byte's symbol gone: fallback could fire, and it is refused by name.
    let a = crate::common::mapped(b"a");
    tokenizer["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove(&a);
    let Err(why) = serde_json::to_string(&tokenizer)
        .unwrap()
        .parse::<Tokenizer>()
    else {
        panic!("a byte_fallback over an incomplete byte-level vocabulary is read");
    };
    let why = format!("{why:#}");
    assert!(
        why.contains("byte_fallback") && why.contains("0x61"),
        "{why}"
    );
}

fn an_interval_a_plus_follows_repeats_as_oniguruma_reads_it() {
    let tokenizer = byte_level_json(
        serde_json::Value::Null,
        &[
            r"\p{Nd}+",
            r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)",
            r"\A\p{Nd}{3}|\G\p{Nd}{3}",
        ],
        false,
        MergeFormat::Tuple,
        false,
    );
    let texts = ["1234567890", "a1234567 12345", "123456", "1 22 333 4444"];
    assert_exact(&tokenizer, &texts);
}

fn gpt2_standalone_byte_level_and_legacy_model_type_are_exact() {
    let mut tokenizer = byte_level_json(
        serde_json::Value::Null,
        &[r".+"],
        false,
        MergeFormat::String,
        false,
    );
    tokenizer["pre_tokenizer"] = json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": true,
    });
    tokenizer["model"].as_object_mut().unwrap().remove("type");
    assert_exact(
        &tokenizer,
        &[
            "abc",
            "Hello, world!",
            "It's 1234\n  you're   done!",
            "<|special|>abc 123",
        ],
    );
}

fn falcon_punctuation_digits_byte_level_profile_is_exact() {
    let mut tokenizer = byte_level_json(
        serde_json::Value::Null,
        &[r".+"],
        false,
        MergeFormat::String,
        false,
    );
    tokenizer["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Punctuation", "behavior": "Contiguous"},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            {"type": "Digits", "individual_digits": false},
            {"type": "Split", "pattern": {"Regex": "[0-9][0-9][0-9]"}, "behavior": "Isolated", "invert": false}
        ]
    });
    assert_exact(
        &tokenizer,
        &[
            "Hello, world!!!",
            "abc 1234567 def-89",
            "It's a test... 2026!",
            "<|special|>abc 12345",
        ],
    );
}

fn clip_end_of_word_suffix_and_normalizer_profile_is_exact() {
    let mut tokenizer = byte_level_json(
        json!({
            "type": "Sequence",
            "normalizers": [
                {"type": "NFC"},
                {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "},
                {"type": "Lowercase"}
            ]
        }),
        &[r"<\|special\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"],
        false,
        MergeFormat::String,
        false,
    );
    // Add `</w>` suffixed atoms and a couple of suffixed merges to match CLIP's vocab.
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let mut next_id = vocab.len() as u64;
    vocab.insert("ab".to_string(), json!(next_id));
    next_id += 1;
    for ch in ['a', 'b', 'c', '1', '2', '3', '!'] {
        vocab.insert(format!("{ch}</w>"), json!(next_id));
        next_id += 1;
    }
    vocab.insert("ab</w>".to_string(), json!(next_id));
    next_id += 1;
    vocab.insert("abc</w>".to_string(), json!(next_id));
    tokenizer["model"]["merges"] = json!(["a b", "a b</w>", "ab c</w>"]);
    tokenizer["model"]["end_of_word_suffix"] = json!("</w>");
    tokenizer["model"]["unk_token"] = json!("<|special|>");
    tokenizer["pre_tokenizer"] = json!({
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": r"<\|special\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"},
                "behavior": "Removed",
                "invert": true
            },
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}
        ]
    });
    assert_exact(
        &tokenizer,
        &["ABC", "A   B\t\nC!", "ab abc 123", "<|special|>ABC"],
    );
    // Canonical round-trip check
    let pie: Tokenizer = tokenizer.to_string().parse().unwrap();
    let baked = pie.to_canonical().expect("CLIP tokenizer bakes");
    let back = Tokenizer::from_canonical(&baked).expect("CLIP tokenizer reads back");
    for text in ["ABC", "A   B\t\nC!", "ab abc 123"] {
        assert_eq!(back.encode(text), pie.encode(text));
    }
}

fn chatterbox_whitespace_char_bpe_profile_is_exact() {
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "[STOP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "[START]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "[UNK]",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "vocab": {
                "[STOP]": 0,
                "[UNK]": 1,
                "[START]": 2,
                "a": 3,
                "b": 4,
                "c": 5,
                "!": 6,
                "ab": 7,
                "abc": 8
            },
            "merges": ["a b", "ab c"]
        }
    });
    assert_exact(&tokenizer, &["abc", "ab c!", "a z b", "[START]abc[STOP]"]);
    let pie: Tokenizer = tokenizer.to_string().parse().unwrap();
    let baked = pie.to_canonical().expect("CharBpe bakes");
    let back = Tokenizer::from_canonical(&baked).expect("CharBpe reads back");
    for text in ["abc", "ab c!", "a z b", "[START]abc[STOP]"] {
        assert_eq!(back.encode(text), pie.encode(text));
        assert_eq!(
            back.decode(&pie.encode(text), Specials::Keep),
            pie.decode(&pie.encode(text), Specials::Keep),
        );
    }
}

fn bert_wordpiece_profile_is_exact() {
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": null,
            "lowercase": true
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "hello": 4,
                "world": 5,
                "play": 6,
                "##ing": 7,
                "cafe": 8,
                ",": 9,
                "!": 10,
                "中": 11
            }
        }
    });
    assert_exact(
        &tokenizer,
        &[
            "Hello, World!",
            "Playing at Café",
            "中hello",
            "[CLS] playing [SEP]",
            "unknownword",
        ],
    );
    let pie: Tokenizer = tokenizer.to_string().parse().unwrap();
    let baked = pie.to_canonical().expect("WordPiece bakes");
    let back = Tokenizer::from_canonical(&baked).expect("WordPiece reads back");
    for text in ["Hello, World!", "Playing at Café", "中hello", "unknownword"] {
        assert_eq!(back.encode(text), pie.encode(text));
        assert_eq!(
            back.decode(&pie.encode(text), Specials::Keep),
            pie.decode(&pie.encode(text), Specials::Keep),
        );
    }
}

fn gemma_byte_fallback_profile_is_exact() {
    let tokenizer = gemma_json();
    assert_exact(&tokenizer, &["a b", "叫", "<special>a b"]);

    let pie: Tokenizer = tokenizer.to_string().parse().unwrap();
    assert_eq!(pie.decode(&[0xE5 + 6, 0x8F + 6], Specials::Keep), "��");
}

fn a_lone_replace_normalizer_without_a_pre_tokenizer_is_exact() {
    let mut tokenizer = gemma_json();
    tokenizer["pre_tokenizer"] = serde_json::Value::Null;
    assert_exact(&tokenizer, &["a b", "a  b ", "叫", "<special>a b"]);
}

fn a_normalized_marker_token_matches_what_the_normalizer_writes() {
    // `▁▁` is added, `normalized`: spaces and literal markers are one run to
    // it, where a token matched in the text as given would take the literal
    // pair alone.
    let mut tokenizer = gemma_json();
    tokenizer["pre_tokenizer"] = serde_json::Value::Null;
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.len() as u32;
    vocab.insert("▁▁".into(), json!(id));
    let token = |normalized: bool| {
        json!({"id": id, "content": "▁▁", "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": normalized, "special": false})
    };
    let texts = [
        "a  b",
        "a ▁▁ b",
        "a▁ b",
        "▁▁",
        " ▁",
        "<special>  a",
        "a   b",
    ];
    for normalized in [true, false] {
        let mut tokenizer = tokenizer.clone();
        (tokenizer["added_tokens"].as_array_mut().unwrap()).push(token(normalized));
        assert_exact(&tokenizer, &texts);

        let read: Tokenizer = tokenizer.to_string().parse().unwrap();
        let kept = Tokenizer::from_canonical(&read.to_canonical().unwrap()).unwrap();
        for text in texts {
            assert_eq!(kept.encode(text), read.encode(text), "{text:?}");
        }
    }
}

/// A SentencePiece BPE holding no byte pieces (NeMo's ASR vocabularies).
fn metaspace_bpe_json(prepend: &str, split: bool) -> serde_json::Value {
    let mut tokenizer = gemma_json();
    tokenizer["model"]["vocab"] = json!({
        "<unk>": 0, "a": 1, "▁": 2, "b": 3, "a▁": 4, "a▁b": 5, "▁▁": 6, "▁a": 7, "<special>": 8
    });
    tokenizer["model"]["merges"] = json!([["▁", "▁"], ["▁", "a"], ["a", "▁"], ["a▁", "b"]]);
    tokenizer["added_tokens"][0]["id"] = json!(8);
    tokenizer["normalizer"] = json!({"type": "Sequence", "normalizers": [
        {"type": "Replace", "pattern": {"String": "B"}, "content": "b"},
    ]});
    let metaspace = json!({
        "type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend, "split": split
    });
    tokenizer["pre_tokenizer"] = metaspace.clone();
    tokenizer["decoder"] = metaspace;
    tokenizer
}

fn a_metaspace_bpe_normalizes_splits_and_fuses_its_unknowns_as_hugging_face_does() {
    let texts = [
        "",
        " ",
        "a",
        "a b",
        "aB",
        "  a  b",
        "▁a ▁▁ b",
        "叫叫a叫",
        "叫 叫叫",
        "a<special>a 叫",
        "<special> a",
    ];
    for prepend in ["always", "first"] {
        for split in [true, false] {
            let json = metaspace_bpe_json(prepend, split).to_string();
            let hf = HfTokenizer::from_bytes(json.as_bytes()).unwrap();
            let pie: Tokenizer = json.parse().unwrap();
            let kept = Tokenizer::from_canonical(&pie.to_canonical().unwrap()).unwrap();
            for text in texts {
                let want = hf.encode(text, false).unwrap().get_ids().to_vec();
                assert_eq!(pie.encode(text), want, "{prepend} {split}: {text:?}");
                assert_eq!(
                    kept.encode(text),
                    want,
                    "baked, {prepend} {split}: {text:?}"
                );
            }
        }
    }
}

fn grammar_bytes_are_decoder_aware_and_exclude_specials() {
    let byte_level = byte_level_json(
        serde_json::Value::Null,
        &[r".+"],
        true,
        MergeFormat::Tuple,
        false,
    );
    let pie: Tokenizer = byte_level.to_string().parse().unwrap();
    assert_eq!(pie.decoded_token_bytes(0xC3), Some(&[0xC3][..]));
    assert_eq!(pie.decoded_token_bytes(0xA9), Some(&[0xA9][..]));
    assert_eq!(pie.decoded_token_bytes(260), None);
    assert!(!pie.sorted_token_ids().contains(&260));

    let gemma: Tokenizer = gemma_json().to_string().parse().unwrap();
    assert_eq!(gemma.decoded_token_bytes(4), Some(&b"a "[..]));
    assert_eq!(gemma.decoded_token_bytes(6 + 0xE5), Some(&[0xE5][..]));
}

/// What a guest decodes a reply from, finds a token by its prefix from and
/// looks a marker up by.
fn a_token_s_text_is_the_bytes_it_stands_for() {
    let null = serde_json::Value::Null;
    let byte_level = byte_level_json(null, &[r".+"], true, MergeFormat::Tuple, false);
    for json in [byte_level, gemma_json(), llama2_json(), unigram_json()] {
        let t: Tokenizer = json.to_string().parse().unwrap();
        for id in 0..t.vocab_size() as u32 {
            let text = t.id_to_text(id).unwrap();
            if t.special_token_ids().contains(&id) {
                assert_eq!(Some(text.to_vec()), t.id_to_token(id), "{id}");
            } else {
                assert_eq!(Some(&*text), t.decoded_token_bytes(id), "{id}");
            }
            let found = t.ids_with_prefix(&text);
            assert!(found.contains(&id), "{id}");
            for other in found {
                assert!(t.id_to_text(other).unwrap().starts_with(&text), "{other}");
            }
        }
        for (id, literal) in t.special_tokens() {
            assert_eq!(t.id_to_text(id).as_deref(), Some(literal));
        }
    }
    for json in [gemma_json(), llama2_json()] {
        let t: Tokenizer = json.to_string().parse().unwrap();
        assert_eq!(t.id_to_text(4).as_deref(), Some(&b"a "[..]));
        assert_eq!(t.id_to_text(6 + 0xE5).as_deref(), Some(&[0xE5][..]));
        assert_eq!(t.ids_with_prefix(b"a "), [4, 5]);
        // The space itself, and the byte that spells one.
        assert_eq!(t.ids_with_prefix(b" "), [2, 6 + 0x20]);
        assert_eq!(t.ids_with_prefix(&[0xE5]), [6 + 0xE5]);
    }
}

fn a_unigram_walks_exactly_as_hugging_face_does() {
    let json = unigram_json();
    let bytes = serde_json::to_vec(&json).unwrap();
    let pie = std::str::from_utf8(&bytes)
        .unwrap()
        .parse::<Tokenizer>()
        .unwrap();
    let hf = HfTokenizer::from_bytes(&bytes).unwrap();
    assert_eq!(pie.vocab_size(), hf.get_vocab_size(true));

    for text in ["ab", "a red", "red", "a  b", "", "aQb", "abab", "d"] {
        let ids = pie.encode(text);
        let hf_ids = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(ids, hf_ids, "encoding {text:?}");
        assert_eq!(
            pie.decode(&ids, Specials::Skip),
            hf.decode(&ids, true).unwrap(),
            "decoding {text:?}"
        );
    }
}

/// [`unigram_json`] with `byte_fallback`, the `<0xNN>` pieces, and the
/// normalizer and pre-tokenizer `edit` gives it.
fn unigram_variant(edit: impl FnOnce(&mut serde_json::Value)) -> serde_json::Value {
    let mut json = unigram_json();
    let vocab = json["model"]["vocab"].as_array_mut().unwrap();
    vocab.extend((0..=255u8).map(|b| json!([format!("<0x{b:02X}>"), -20.0])));
    json["model"]["byte_fallback"] = json!(true);
    edit(&mut json);
    json
}

fn a_unigram_falls_back_to_bytes_and_fuses_its_unknowns_as_hugging_face_does() {
    let texts = [
        "ab",
        "a red",
        "",
        "aQb",
        "a\u{4e16}\u{4e17}b",
        "QQ a",
        "  a  b  ",
        "re\u{e9}d",
    ];
    // Byte fallback: an unknown run as the bytes of its characters.
    let json = unigram_variant(|_| {});
    let bytes = serde_json::to_vec(&json).unwrap();
    let pie: Tokenizer = std::str::from_utf8(&bytes).unwrap().parse().unwrap();
    let hf = HfTokenizer::from_bytes(&bytes).unwrap();
    for text in texts {
        let hf_ids = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(pie.encode(text), hf_ids, "encoding {text:?}");
    }
    // A run of unknowns fused into one `unk` without it.
    let mut fused = unigram_json();
    fused["model"]["vocab"]
        .as_array_mut()
        .unwrap()
        .push(json!(["q", -1.0]));
    let bytes = serde_json::to_vec(&fused).unwrap();
    let pie: Tokenizer = std::str::from_utf8(&bytes).unwrap().parse().unwrap();
    let hf = HfTokenizer::from_bytes(&bytes).unwrap();
    for text in texts {
        let hf_ids = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(pie.encode(text), hf_ids, "encoding {text:?}");
        assert_eq!(
            pie.decode(&hf_ids, Specials::Skip),
            hf.decode(&hf_ids, true).unwrap(),
            "decoding {text:?}"
        );
    }
}

/// SigLIP's punctuation, which its normalizer drops.
const SIGLIP_PUNCT: &str = r#"[!"\#\$%\&'\(\)\*\+,\-\.:;=\?@\[\\]\^_`\{\|\}\~]"#;

fn a_unigram_normalizes_and_splits_as_hugging_face_does() {
    let texts = [
        "ab",
        "A Red!",
        "",
        "  a,  b.  ",
        "a\tre\nd",
        "RE-D a",
        "a\u{4e16}b",
    ];
    // SigLIP's normalizer: lowercase, punctuation dropped, whitespace
    // collapsed and stripped, runs of spaces collapsed.
    let siglip = unigram_variant(|json| {
        json["normalizer"] = json!({"type": "Sequence", "normalizers": [
            {"type": "Lowercase"},
            {"type": "Replace", "pattern": {"Regex": SIGLIP_PUNCT}, "content": ""},
            {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "},
            {"type": "Strip", "strip_left": true, "strip_right": true},
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "},
        ]});
    });
    // T5's: words split on whitespace, each prefixed.
    let t5 = unigram_variant(|json| {
        json["normalizer"] = serde_json::Value::Null;
        json["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "\u{2581}", "add_prefix_space": true},
        ]});
    });
    // A Metaspace that does not split, and one that never prefixes.
    let whole = unigram_variant(|json| {
        json["pre_tokenizer"]["split"] = json!(false);
        json["normalizer"] = json!({"type": "Replace", "pattern": {"String": "e"}, "content": "E"});
    });
    let never = unigram_variant(|json| {
        json["pre_tokenizer"]["prepend_scheme"] = json!("never");
    });
    for json in [siglip, t5, whole, never] {
        let bytes = serde_json::to_vec(&json).unwrap();
        let pie: Tokenizer = std::str::from_utf8(&bytes).unwrap().parse().unwrap();
        let hf = HfTokenizer::from_bytes(&bytes).unwrap();
        for text in texts {
            let hf_ids = hf.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(
                pie.encode(text),
                hf_ids,
                "encoding {text:?} by {}",
                json["normalizer"]
            );
        }
    }
}

fn a_unigram_survives_being_baked_and_read_back() {
    let bytes = serde_json::to_vec(&unigram_json()).unwrap();
    let pie = std::str::from_utf8(&bytes)
        .unwrap()
        .parse::<Tokenizer>()
        .unwrap();

    let baked = pie.to_canonical().expect("a Unigram bakes");
    assert!(
        baked.unigram_scores.is_some(),
        "a Unigram writes its score plane; without it the walk cannot be rebuilt"
    );
    assert_eq!(baked.unigram_scores.as_ref().unwrap().len(), 12 * 4);

    let names: Vec<&str> = baked.objects().iter().map(|(name, _)| *name).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(
        names, sorted,
        "canonical `.zt` form requires ascending names"
    );

    let back = Tokenizer::from_canonical(&baked).expect("and reads back");
    for text in ["ab", "a red", "red", "a  b", "", "aQb", "abab", "d"] {
        assert_eq!(back.encode(text), pie.encode(text), "encoding {text:?}");
        let ids = pie.encode(text);
        assert_eq!(
            back.decode(&ids, Specials::Skip),
            pie.decode(&ids, Specials::Skip),
            "decoding {text:?}"
        );
    }
}

fn a_unigram_appends_nothing_its_release_s_template_does() {
    // The fixture's post-processor is T5's `[sequence, </s>]`: the `</s>` is
    // the caller's to add, as the model's `eos` role, never the tokenizer's.
    let json = unigram_json().to_string();
    let hf = HfTokenizer::from_bytes(json.as_bytes()).unwrap();
    let pie: Tokenizer = json.parse().unwrap();
    let back = Tokenizer::from_canonical(&pie.to_canonical().unwrap()).unwrap();
    assert_eq!(pie.encode(""), Vec::<u32>::new());
    for text in ["ab", "a red", "<s>a"] {
        let mut ids = pie.encode(text);
        assert_eq!(back.encode(text), ids, "baked, encoding {text:?}");
        ids.push(pie.token_to_id("</s>").unwrap());
        assert_eq!(ids, hf.encode(text, true).unwrap().get_ids(), "{text:?}");
    }
}

fn a_bpe_tokenizer_writes_no_score_plane() {
    let bytes = serde_json::to_vec(&gemma_json()).unwrap();
    let pie = std::str::from_utf8(&bytes)
        .unwrap()
        .parse::<Tokenizer>()
        .unwrap();
    let baked = pie.to_canonical().expect("a BPE bakes");
    assert!(baked.unigram_scores.is_none());
    assert_eq!(baked.objects().len(), tokenizer::canonical::OBJECTS.len());
}

/// `PIE_TOKENIZER_JSON_CHECK` names released `tokenizer.json` files,
/// separated by `:`: each spells every text as Hugging Face's `tokenizers`
/// does, baked and read back as well, and decodes back as it does wherever
/// no piece fell back to bytes.
#[test]
#[ignore = "reads the tokenizer.json files `PIE_TOKENIZER_JSON_CHECK` names"]
fn released_tokenizer_jsons_encode_as_hugging_face_does() {
    let named = std::env::var("PIE_TOKENIZER_JSON_CHECK").expect("PIE_TOKENIZER_JSON_CHECK");
    let mut texts: Vec<String> = crate::common::TEXTS.iter().map(|t| t.to_string()).collect();
    texts.extend(
        [
            "A photo of TWO dogs, playing fetch!",
            "Ünïcödé ﬁ ① ｆｕｌｌｗｉｄｔｈ ﬀ",
            "translate English to German: The house is wonderful.",
            "e\u{301} \u{1e9b}\u{323} Å Å",
            "tabs\tand\nnew  lines\r\n end ",
            "\u{378}\u{379} unknown, \u{e000} private",
            "日本語 中文 한국어 ไทย العربية",
            "   ",
        ]
        .map(str::to_string),
    );
    for path in named.split(':') {
        let pie = Tokenizer::from_file(std::path::Path::new(path)).unwrap();
        let baked = Tokenizer::from_canonical(&pie.to_canonical().unwrap()).unwrap();
        let hf = HfTokenizer::from_file(path).unwrap();
        for text in &texts {
            // The text's ids alone: a post-processor's wrap is the prompt's to
            // write, not the tokenizer's.
            let hf_ids = hf.encode(text.as_str(), false).unwrap().get_ids().to_vec();
            assert_eq!(pie.encode(text), hf_ids, "{path}: encoding {text:?}");
            assert_eq!(
                baked.encode(text),
                hf_ids,
                "{path}: baked, encoding {text:?}"
            );
            let hf_text = hf.decode(&hf_ids, true).unwrap();
            if !hf_text.contains("<0x") {
                assert_eq!(
                    pie.decode(&hf_ids, Specials::Skip),
                    hf_text,
                    "{path}: decoding {text:?}"
                );
            }
        }
    }
}
