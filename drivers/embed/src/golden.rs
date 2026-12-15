//! The driver against `tests/golden`: each release's own tokenizer's ids for
//! the same texts. The tokenizers are downloads, so the tests are
//! `#[ignore]`d; `harness/ids.py` fetches them into RELEASE_DIR.

use super::{fit, tokens};
use serde_json::{Value, json};

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// The ids the driver makes of `texts` by `release`'s `tokenizer.json`.
fn ids(release: &Value, texts: &[Value]) -> Vec<Vec<u32>> {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let req = inferlet_wire::embeddings::parse(&json!({"model": "m", "input": texts})).unwrap();
    let repo = release["repo"].as_str().unwrap().replace('/', "--");
    let revision = release["revision"].as_str().unwrap();
    let path = format!("{dir}/{repo}/{revision}/tokenizer.json");
    let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
    let role = |name: &str| {
        let literal = release[name].as_str()?;
        Some(t.token_to_id(literal).unwrap())
    };
    let mut ids = tokens(&req, |text| t.encode(text), role("bos"), role("eos"));
    if let Some(length) = release["pad_to"].as_u64() {
        let pad = role("pad").expect("a padded release names its `pad`");
        for ids in &mut ids {
            fit(ids, length as usize, pad, role("eos"));
        }
    }
    ids
}

#[test]
#[ignore = "needs RELEASE_DIR: where harness/ids.py keeps the releases' tokenizers"]
fn an_input_is_the_ids_its_releases_tokenizer_makes() {
    let texts = golden("texts.json");
    let expected = golden("expected.json");
    let releases = golden("releases.json");
    let known = golden("known.json");
    assert_eq!(expected.len(), releases.len());
    let mut differs = Vec::new();
    for (release, want) in releases.iter().zip(&expected) {
        assert_eq!(release["name"], want["release"]);
        let got = ids(release, &texts);
        let want = want["ids"].as_array().unwrap();
        assert_eq!(want.len(), texts.len());
        for ((text, got), want) in texts.iter().zip(got).zip(want) {
            if want.is_null() {
                let listed = known
                    .iter()
                    .any(|row| row["release"] == release["name"] && row["text"] == *text);
                assert!(listed, "{}: {text} has no ids", release["name"]);
            } else if json!(got) != *want {
                differs.push(format!(
                    "{}: {text}\n  got {got:?}\n want {want}",
                    release["name"]
                ));
            }
        }
    }
    assert!(differs.is_empty(), "{}", differs.join("\n"));
}

/// Where a release's processor and its `tokenizer.json` read a text apart,
/// the driver follows the `tokenizer.json`. Both answers are recorded, so a
/// change in either shows.
#[test]
#[ignore = "needs RELEASE_DIR: where harness/ids.py keeps the releases' tokenizers"]
fn a_text_its_release_reads_two_ways_is_read_by_its_tokenizer_json() {
    let releases = golden("releases.json");
    let both = golden("known.expected.json");
    assert_eq!(both.len(), golden("known.json").len());
    for row in &both {
        let what = &row["what"];
        let release = releases.iter().find(|r| r["name"] == row["release"]);
        let got = ids(
            release.expect("a listed release"),
            std::slice::from_ref(&row["text"]),
        );
        assert_eq!(json!(got[0]), row["tokenizer_json"], "{what}");
        assert_ne!(json!(got[0]), row["processor"], "no longer differs: {what}");
    }
}
