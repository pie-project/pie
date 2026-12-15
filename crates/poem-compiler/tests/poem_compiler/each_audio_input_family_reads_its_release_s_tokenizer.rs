//! Each audio-input size states the tokenizer its release ships: its ids, its
//! pipeline, the control tokens a driver frames a transcript with and the
//! tokens the release wraps a text in, as the release's own files state them
//! (kept as a fixture of those facts, each naming the repo it was read from).
//! A fixture checkpoint carries no tokenizer, so no weight gate sees a spec
//! its release's file refuses.

use std::path::Path;

use serde_json::Value;
use tokenizer::{Kind, Prepend};

#[test]
fn each_size_states_what_its_release_s_files_do() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio_in_tokenizers.json");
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
            assert_eq!(Value::from(spec.vocab), release["vocab"], "{at}: ids");
            assert_eq!(
                serde_json::to_value(&spec.specials).unwrap(),
                release["added"],
                "{at}: the pinned tokens"
            );
            let mut roles: Vec<&str> = spec.roles.values().map(String::as_str).collect();
            let mut wraps: Vec<&str> = (release["wraps"].as_array().unwrap().iter())
                .map(|token| token.as_str().unwrap())
                .collect();
            roles.sort_unstable();
            wraps.sort_unstable();
            assert_eq!(roles, wraps, "{at}: the roles");
            match &spec.kind {
                Kind::ByteBpe {
                    prefer_whole_token,
                    nfc,
                    ..
                } => {
                    assert_eq!(release["kind"], "byte_bpe", "{at}");
                    assert_eq!(Value::from(*nfc), release["nfc"], "{at}: NFC");
                    assert_eq!(
                        Value::from(*prefer_whole_token),
                        release["prefer_whole_token"],
                        "{at}: whole tokens"
                    );
                }
                Kind::SentencePieceBpe {
                    prepend, unk_id, ..
                } => {
                    assert_eq!(release["kind"], "sentencepiece_bpe", "{at}");
                    let prepend = prepend.map(|prepend| match prepend {
                        Prepend::None => "never",
                        Prepend::Always => "always",
                        Prepend::First => "first",
                    });
                    assert_eq!(prepend, release["prepend"].as_str(), "{at}: prepend");
                    assert_eq!(Value::from(*unk_id), release["unk"], "{at}: unknown");
                }
                other => panic!("{at}: {other:?}"),
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 11);
}
