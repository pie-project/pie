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
    a_unigram_normalizes_and_splits_as_hugging_face_does();
    qwen3_profile_is_exact();
    an_interval_a_plus_follows_repeats_as_oniguruma_reads_it();
    a_metaspace_bpe_normalizes_splits_and_fuses_its_unknowns_as_hugging_face_does();
    bert_wordpiece_profile_is_exact();
    gemma_byte_fallback_profile_is_exact();
    grammar_bytes_are_decoder_aware_and_exclude_specials();
    a_token_s_text_is_the_bytes_it_stands_for();
    a_unigram_walks_exactly_as_hugging_face_does();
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

    // Steps of its own before the marker's: punctuation dropped, then what
    // whitespace it leaves at the ends.
    let mut cleaned = llama2_json();
    let steps = cleaned["normalizer"]["normalizers"].as_array_mut().unwrap();
    let dropped = json!({"type": "Replace", "pattern": {"Regex": "[\\p{P}&&[^.]]"}, "content": ""});
    steps.insert(0, dropped);
    steps.insert(
        1,
        json!({"type": "Strip", "strip_left": true, "strip_right": true}),
    );
    assert_exact(&cleaned, &["a, b", "- a b !", "?"]);

    // An id no token names spells nothing, as read and as stored.
    let vocab = cleaned["model"]["vocab"].as_object_mut().unwrap();
    let last = vocab.len();
    vocab.insert("zz".to_string(), json!(last + 1));
    let holed: Tokenizer = cleaned.to_string().parse().unwrap();
    let back = Tokenizer::from_canonical(&holed.to_canonical().unwrap()).unwrap();
    for tokenizer in [&holed, &back] {
        assert_eq!(tokenizer.vocab_size(), last + 2);
        assert_eq!(tokenizer.decode(&[last as u32], Specials::Keep), "");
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
