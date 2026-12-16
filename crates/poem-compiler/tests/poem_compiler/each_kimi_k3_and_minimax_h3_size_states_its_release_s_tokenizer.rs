//! Each Kimi-K3 and MiniMax H3 size states the tokenizer its release
//! ships: its ids, its split, its control and media
//! tokens and the token its post-processor adds, as the release's files state
//! them (kept as a fixture of those facts).

use std::path::Path;

use serde_json::Value;
use tokenizer::Kind;

#[test]
fn each_size_states_what_its_release_s_tokenizer_does() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/kimi_minimax_h3_tokenizers.json");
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
            for (token, id) in &spec.specials {
                assert_eq!(Value::from(*id), release["added"][token], "{at}: {token}");
            }
            // A `pad` role is no token the post-processor adds.
            let adds: Vec<&str> = spec
                .roles
                .iter()
                .filter(|(role, _)| *role != "pad")
                .map(|(_, token)| token.as_str())
                .collect();
            assert_eq!(Value::from(adds), release["adds"], "{at}: added tokens");
            match &spec.kind {
                Kind::ByteBpe { split, .. } => {
                    let split = split.as_ref().and_then(tokenizer::Split::one);
                    assert_eq!(split, release["split"].as_str(), "{at}: split");
                }
                other => panic!("{at}: {other:?}"),
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 4);
}
