//! Each Llama, Mistral, Phi and Falcon size states the tokenizer its release
//! ships: its ids, its pre-tokenizer, its control tokens where the release
//! holds them and the token its post-processor adds, as the release's
//! `tokenizer.json` states them (kept as a fixture of those facts). A spec
//! that states otherwise refuses its release's file at load.

use std::path::Path;

use serde_json::Value;
use tokenizer::{Kind, Prepend};

#[test]
fn each_size_states_what_its_release_s_tokenizer_json_does() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/llama_mistral_phi_falcon_tokenizers.json");
    let releases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut checked = 0;
    let mut by_file = Vec::new();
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
            for (token, id) in &spec.specials {
                assert_eq!(Value::from(*id), release["added"][token], "{at}: {token}");
            }
            // Its one role is the token the post-processor puts first.
            assert_eq!(
                spec.roles.get("bos").map(String::as_str),
                release["bos"].as_str(),
                "{at}: bos"
            );
            assert!(spec.roles.keys().all(|r| r == "bos"), "{at}: roles");
            match &spec.kind {
                Kind::ByteBpe {
                    split,
                    prefer_whole_token,
                    ..
                } => {
                    // A spec stating no split takes the file's.
                    if let (Some(split), Some(released)) = (split, release["split"].as_str()) {
                        assert_eq!(split.one(), Some(released), "{at}: split");
                    }
                    assert_eq!(
                        Value::from(*prefer_whole_token),
                        release["prefer_whole_token"],
                        "{at}: whole tokens"
                    );
                }
                Kind::SentencePieceBpe { prepend, .. } => {
                    // A spec stating no `prepend` takes the file's.
                    let stated = prepend.map(|prepend| match prepend {
                        Prepend::None => "never",
                        Prepend::Always => "always",
                        Prepend::First => "first",
                    });
                    match stated {
                        None => by_file.push(entry.to_string()),
                        _ => assert_eq!(stated, release["prepend"].as_str(), "{at}: prepend"),
                    }
                }
                other => panic!("{at}: {other:?}"),
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 28);
    // Mixtral 8x7B's two releases, whose files differ in it.
    assert_eq!(by_file, ["mixtral_8x7b.poem", "mixtral_8x7b_instruct.poem"]);
}
