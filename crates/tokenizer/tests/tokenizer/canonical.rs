use crate::common::{MergeFormat, TEXTS, byte_level_json, gemma_json};
use serde_json::json;
use tokenizer::canonical::CanonicalTokenizer;
use tokenizer::{Specials, Tokenizer};

fn load(json: &serde_json::Value) -> Tokenizer {
    let bytes = serde_json::to_vec(json).unwrap();
    std::str::from_utf8(&bytes)
        .unwrap()
        .parse::<Tokenizer>()
        .unwrap()
}

fn assert_round_trips(original: &Tokenizer, what: &str) -> CanonicalTokenizer {
    let canonical = original
        .to_canonical()
        .unwrap_or_else(|err| panic!("{what}: serializing: {err}"));
    let rebuilt = Tokenizer::from_canonical(&canonical)
        .unwrap_or_else(|err| panic!("{what}: rebuilding: {err}"));

    assert_eq!(
        rebuilt.vocab_size(),
        original.vocab_size(),
        "{what}: vocab size"
    );
    assert_eq!(
        rebuilt.special_token_ids(),
        original.special_token_ids(),
        "{what}: special tokens"
    );

    for text in TEXTS {
        let expected = original.encode(text);
        assert_eq!(rebuilt.encode(text), expected, "{what}: encoding {text:?}");
        for specials in [Specials::Keep, Specials::Skip] {
            assert_eq!(
                rebuilt.decode(&expected, specials),
                original.decode(&expected, specials),
                "{what}: decoding {text:?} ({specials:?})"
            );
        }
    }

    let again = rebuilt.to_canonical().unwrap();
    assert_eq!(
        again, canonical,
        "{what}: serialization is not deterministic"
    );
    canonical
}

#[test]
fn canonical_every_case() {
    a_byte_level_bpe_profile_round_trips();
    a_byte_fallback_profile_round_trips();
}

fn a_byte_level_bpe_profile_round_trips() {
    let tokenizer = load(&byte_level_json(
        json!({"type": "NFC"}),
        &[r"\p{N}|[^\p{N}]+"],
        false,
        MergeFormat::Tuple,
        false,
    ));
    let canonical = assert_round_trips(&tokenizer, "byte-level");

    assert!(
        !canonical.merge_table.is_empty(),
        "the fixture's merges did not survive"
    );
    assert_eq!(canonical.merge_table.len() % 16, 0);
}

fn a_byte_fallback_profile_round_trips() {
    let tokenizer = load(&gemma_json());
    let canonical = assert_round_trips(&tokenizer, "byte-fallback");

    let descriptor: serde_json::Value = serde_json::from_slice(&canonical.descriptor).unwrap();
    assert_eq!(
        descriptor["pipeline"]["kind"],
        json!("byte_fallback_replace")
    );
    assert_eq!(descriptor["pipeline"]["normalizer_from"], json!(" "));
    assert_eq!(descriptor["pipeline"]["normalizer_to"], json!("▁"));

    let entries: Vec<u32> = canonical
        .byte_fallback
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    assert_eq!(entries.len(), 256);
    assert!(
        entries.iter().all(|&id| id != u32::MAX),
        "the byte-fallback table did not survive"
    );
}
