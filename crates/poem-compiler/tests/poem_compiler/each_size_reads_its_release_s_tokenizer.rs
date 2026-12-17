//! Each size states the tokenizer its release ships: every
//! id it spells, its added tokens pinned where the release pins them, the
//! split it pre-tokenizes by and its normalization, as the release's
//! `tokenizer.json` states them (kept as fixtures of those facts).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use tokenizer::{Kind, TokenizerSpec};

/// The tokenizer `entry`'s program states.
fn stated(entry: &str) -> TokenizerSpec {
    let program = poem_compiler::catalog::open_spelled(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    program.tokenizers()["tokenizer"].0.clone()
}

/// A release's tokenizer facts, from the fixture `name`.
fn released(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn assert_states(entry: &str, release: &Value) {
    let spec = stated(entry);
    let added: BTreeMap<String, u32> = release["added"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), u32::try_from(v.as_u64().unwrap()).unwrap()))
        .collect();
    assert_eq!(spec.specials, added, "{entry}: the added tokens");
    assert_eq!(
        u64::from(spec.vocab),
        release["vocab"].as_u64().unwrap(),
        "{entry}: the ids"
    );
    let Kind::ByteBpe { split, nfc, .. } = &spec.kind else {
        panic!("{entry}: a byte-level BPE");
    };
    // A release splitting in steps states them as a list.
    let steps: Option<Vec<&str>> = match &release["split"] {
        Value::String(one) => Some(vec![one.as_str()]),
        Value::Array(steps) => Some(steps.iter().map(|s| s.as_str().unwrap()).collect()),
        _ => None,
    };
    assert_eq!(
        split.as_ref().map(tokenizer::Split::steps),
        steps,
        "{entry}: the split"
    );
    assert_eq!(*nfc, release["nfc"].as_bool().unwrap(), "{entry}: NFC");
}

#[test]
fn qwen_3_s_tokenizer_is_stated_where_a_size_keeps_it() {
    // Qwen 3.5 3B; Qwen3-Next's release ships the same file.
    assert_states("qwen35(size=d3b).poem", &released("qwen3_tokenizer"));
}

#[test]
fn qwen_3_8_s_tokenizer_pins_its_audio_tokens() {
    let release = released("qwen38_tokenizer");
    for entry in [
        "qwen38_27b_mini.poem",
        "qwen38_max.poem",
        "qwen38_max_mini.poem",
    ] {
        assert_states(entry, &release);
    }
}

#[test]
fn minicpm_5_s_tokenizer_splits_in_two_steps() {
    let release = released("minicpm5_tokenizer");
    for entry in ["minicpm5_15b_a2p5b.poem", "minicpm5_15b_a2p5b_mini.poem"] {
        assert_states(entry, &release);
    }
}

#[test]
fn infix_s_tokenizer_splits_in_three_steps() {
    assert_states("infix_v1.poem", &released("infix_tokenizer"));
}

#[test]
fn qwen_3_5_s_tokenizer_pins_its_added_tokens() {
    let spec = stated("qwen35(size=d0p8b).poem");
    let ids = crate::equivalence::added_tokens("qwen35_added_tokens");
    assert_eq!(spec.specials, ids.into_iter().collect::<BTreeMap<_, _>>());
    assert_eq!(spec.vocab, 248_070);
}

#[test]
fn the_family_reads_its_tokenizer_from_a_release_s_json_else_a_gguf_s_tables() {
    let program = crate::equivalence::program("qwen35(size=d2b).poem");
    let candidates: Vec<&Vec<String>> = (program.tokenizers().values())
        .map(|(_, read)| read)
        .collect();
    assert_eq!(
        candidates,
        [&vec![
            "tokenizer.json".to_string(),
            "gguf:tokenizer.ggml".to_string()
        ]]
    );
}
