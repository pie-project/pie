//! Each speech size states the tokenizer its release ships: its ids, its
//! pipeline, the markers it pins and the tokens the release wraps a text in,
//! as the files each row's `source` names state them (kept as a fixture of
//! those facts). No weight gate sees these: a fixture checkpoint carries no
//! tokenizer.

use std::path::Path;

use serde_json::{Value, json};

#[test]
fn each_speech_size_states_what_its_release_s_tokenizer_does() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio_out_tokenizers.json");
    let releases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut checked = 0;
    for release in &releases {
        for entry in release["entries"].as_array().unwrap() {
            let entry = entry.as_str().unwrap();
            let program = poem::star::Program::open(
                &poem::star::Source::dir(crate::equivalence::models()),
                entry,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            let spec = &program.tokenizers()["tokenizer"].0;
            let at = format!("{entry} against {}", release["source"]);
            assert_eq!(json!(spec.vocab), release["vocab"], "{at}: ids");
            assert_eq!(json!(spec.specials), release["ids"], "{at}: markers");
            assert_eq!(json!(spec.roles), release["roles"], "{at}: roles");
            let offset = release.get("offset").cloned().unwrap_or(json!(0));
            assert_eq!(json!(spec.offset), offset, "{at}: offset");
            let kind = serde_json::to_value(&spec.kind).unwrap();
            for (stated, want) in release["kind"].as_object().unwrap() {
                assert_eq!(&kind[stated], want, "{at}: {stated}");
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 10);
}
