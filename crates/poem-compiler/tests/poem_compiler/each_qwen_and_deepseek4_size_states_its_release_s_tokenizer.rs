//! Each full-size Qwen 2.5, 3, 3 MoE, 3 Embedding, 4, Ternary-Bonsai and
//! DeepSeek-V4 entry states the tokenizer its release ships: the file the
//! release holds among its candidates, its ids, its added tokens, its split,
//! its normalization, and what its post-processor adds. The fixture keeps
//! those facts beside the repository each was read from, not the files.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use poem::star::{Program, Source};
use serde_json::Value;

#[test]
fn each_size_s_spec_is_its_release_s_file() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen_deepseek4_tokenizers.json");
    let releases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut sizes = 0;
    for release in &releases {
        let added: BTreeMap<String, u32> =
            serde_json::from_value(release["added"].clone()).unwrap();
        let appends: BTreeSet<&str> = strings(&release["appends"]).collect();
        for (entry, repo) in release["sizes"].as_object().unwrap() {
            let at = format!("{entry} ({repo})");
            let program = Program::open(&Source::dir(crate::equivalence::models()), entry)
                .unwrap_or_else(|e| panic!("{e:#}"));
            let (spec, candidates) = &program.tokenizers()["tokenizer"];
            let file = release["file"].as_str().unwrap().to_string();
            assert!(candidates.contains(&file), "{at}: {candidates:?}");

            // Added tokens may follow the ids a spec counts, and no others.
            let vocab = u32::try_from(release["vocab"].as_u64().unwrap()).unwrap();
            let past: BTreeSet<u32> = added
                .values()
                .copied()
                .filter(|id| *id >= spec.vocab)
                .collect();
            assert_eq!(
                past,
                (spec.vocab..vocab).collect(),
                "{at}: the ids past the spec's"
            );
            let stated: BTreeMap<String, u32> = added
                .iter()
                .filter(|(_, id)| **id < spec.vocab)
                .map(|(token, id)| (token.clone(), *id))
                .collect();
            assert_eq!(spec.specials, stated, "{at}: the added tokens");
            let roles: BTreeSet<&str> = spec.roles.values().map(String::as_str).collect();
            assert_eq!(roles, appends, "{at}: the tokens its post-processor adds");

            let kind = serde_json::to_value(&spec.kind).unwrap();
            assert_eq!(kind["type"], "byte_bpe", "{at}");
            assert_eq!(kind["nfc"], release["nfc"], "{at}: NFC");
            assert_eq!(
                kind["prefer_whole_token"], release["whole_token"],
                "{at}: whole tokens"
            );
            // A spec stating no split takes the file's.
            let split: Vec<&str> = strings(&kind["split"]).collect();
            let file_s: Vec<&str> = strings(&release["split"]).collect();
            assert!(
                split.is_empty() || split == file_s,
                "{at}: the split {split:?}"
            );
            sizes += 1;
        }
    }
    assert_eq!(sizes, 33);
}

/// A string, or each of an array's.
fn strings(value: &Value) -> impl Iterator<Item = &str> {
    let one = value.as_str().into_iter();
    one.chain(
        value
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str),
    )
}
