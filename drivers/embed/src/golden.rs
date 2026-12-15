//! The driver against `tests/golden`: each release's own tokenizer's ids for
//! the same texts. The tokenizers are downloads, so the test is `#[ignore]`d;
//! `harness/ids.py` fetches them into RELEASE_DIR.

use super::tokens;
use serde_json::{Value, json};

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

#[test]
#[ignore = "needs RELEASE_DIR: where harness/ids.py keeps the releases' tokenizers"]
fn an_input_is_the_ids_its_releases_tokenizer_makes() {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let texts = golden("texts.json");
    let req = inferlet_wire::embeddings::parse(&json!({"model": "m", "input": texts})).unwrap();
    let expected = golden("expected.json");
    let releases = golden("releases.json");
    assert_eq!(expected.len(), releases.len());
    let mut differs = Vec::new();
    for (release, want) in releases.iter().zip(&expected) {
        assert_eq!(release["name"], want["release"]);
        let repo = release["repo"].as_str().unwrap().replace('/', "--");
        let revision = release["revision"].as_str().unwrap();
        let path = format!("{dir}/{repo}/{revision}/tokenizer.json");
        let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
        let role = |name: &str| {
            let literal = release[name].as_str()?;
            Some(t.token_to_id(literal).unwrap())
        };
        let got = tokens(&req, |text| t.encode(text), role("bos"), role("eos"));
        for ((text, got), want) in texts.iter().zip(got).zip(want["ids"].as_array().unwrap()) {
            if json!(got) != *want {
                differs.push(format!(
                    "{}: {text}\n  got {got:?}\n want {want}",
                    release["name"]
                ));
            }
        }
    }
    assert!(differs.is_empty(), "{}", differs.join("\n"));
}
