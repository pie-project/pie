//! Each vision-language size states the tokenizer its release ships: its
//! ids, its pre-tokenizer, its control and media tokens where the release
//! holds them and the tokens its post-processor adds, as the release's
//! `tokenizer.json` states them (kept as a fixture of those facts). A spec
//! that states otherwise refuses its release's file at load, or frames a
//! still by the wrong ids.

use std::path::Path;

use serde_json::{Value, json};
use tokenizer::{Kind, Prepend};

#[test]
fn each_vision_language_size_states_what_its_release_s_tokenizer_json_does() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vision_language_tokenizers.json");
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
            assert_eq!(json!(spec.specials), release["pinned"], "{at}: pinned");
            assert_eq!(json!(spec.roles), release["roles"], "{at}: roles");
            for token in release["media"].as_array().unwrap() {
                assert!(
                    spec.specials.contains_key(token.as_str().unwrap()),
                    "{at}: {token} is pinned"
                );
            }
            match &spec.kind {
                Kind::ByteBpe {
                    split,
                    prefer_whole_token,
                    nfc,
                    ..
                } => {
                    assert_eq!(release["kind"], "byte_bpe", "{at}");
                    // A spec stating no split takes the file's.
                    if let Some(split) = split {
                        assert_eq!(json!(split.one()), release["split"], "{at}: split");
                    }
                    assert_eq!(
                        json!(prefer_whole_token),
                        release["prefer_whole_token"],
                        "{at}: whole tokens"
                    );
                    assert_eq!(json!(nfc), release["nfc"], "{at}: NFC");
                }
                Kind::SentencePieceBpe {
                    prepend, unk_id, ..
                } => {
                    assert_eq!(release["kind"], "sentencepiece_bpe", "{at}");
                    assert_eq!(release["prepend"], "none", "{at}");
                    assert_eq!(*prepend, Some(Prepend::None), "{at}: prepend");
                    assert_eq!(json!(unk_id), release["unk"], "{at}: unknown");
                }
                other => panic!("{at}: {other:?}"),
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 17);
}
