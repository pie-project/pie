//! Each added token a release does not flag special is either ordinary text,
//! which a request's own text spells as the release does, or a marker, which
//! only a template spells (`text` of `tokenizer.byte_bpe(...)` and its
//! siblings). The flag does not say which: `<think>` and `<b>` are stored
//! alike. `fixtures/added_tokens.json` holds what was decided of every
//! release: those that add the same tokens, their text, their markers (`#` a
//! number, in the reserved `<unused#>`), and, where any is text, the entries
//! that state it. A release no entry serves yet names none.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use poem::star::Shelf;
use poem_compiler::catalog::entries;
use serde::Deserialize;
use serde_json::Value;

use crate::equivalence::models;

#[derive(Deserialize)]
struct Decided {
    releases: Vec<String>,
    #[serde(default)]
    entries: Vec<String>,
    text: BTreeSet<String>,
    markers: BTreeSet<String>,
}

fn decided() -> Vec<Decided> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/added_tokens.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_entries_state_as_text_what_was_decided_of_their_releases() {
    let wanted: BTreeMap<String, BTreeSet<String>> = decided()
        .into_iter()
        .flat_map(|row| row.entries.into_iter().map(move |e| (e, row.text.clone())))
        .collect();
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let mut stated = BTreeMap::new();
    for stem in entries() {
        let program = shelf.open(&format!("{stem}.poem")).unwrap();
        for (spec, _) in program.tokenizers().values() {
            if !spec.text.is_empty() {
                stated.insert(stem.clone(), spec.text.clone());
            }
        }
    }
    assert_eq!(stated, wanted);
}

/// Whitespace alone, SentencePiece's marker counted a space: text in any
/// release.
fn blank(token: &str) -> bool {
    token.chars().all(|c| c.is_whitespace() || c == '\u{2581}')
}

/// `token`, a reserved one's number out.
fn unnumbered(token: &str) -> String {
    if !token.starts_with("<unused") && !token.starts_with("[unused") {
        return token.to_string();
    }
    let mut out = String::new();
    for c in token.chars() {
        match c {
            '0'..='9' if out.ends_with('#') => {}
            '0'..='9' => out.push('#'),
            c => out.push(c),
        }
    }
    out
}

/// The added tokens under `dir` not flagged special, if it holds a tokenizer:
/// a `tokenizer.json`'s, or a rank file's `tokenizer_config.json`'s.
fn unflagged(dir: &Path) -> Option<BTreeSet<String>> {
    let read = |name: &str| -> Option<Value> {
        let text = std::fs::read(dir.join(name)).ok()?;
        Some(serde_json::from_slice(&text).unwrap())
    };
    let added: Vec<Value> = match read("tokenizer.json") {
        Some(file) => file["added_tokens"].as_array().cloned().unwrap_or_default(),
        None => {
            let config = read("tokenizer_config.json")?;
            let added = config["added_tokens_decoder"].as_object()?;
            added.values().cloned().collect()
        }
    };
    let tokens = added
        .iter()
        .filter(|token| token["special"] != true)
        .map(|token| token["content"].as_str().unwrap())
        .filter(|content| !blank(content))
        .map(unnumbered);
    Some(tokens.collect())
}

/// Each directory under `dir`, itself among them.
fn directories(dir: &Path, out: &mut Vec<PathBuf>) {
    out.push(dir.to_path_buf());
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            directories(&path, out);
        }
    }
}

#[test]
#[ignore = "needs RELEASE_DIR: the releases' tokenizers, each under its repo as `owner--name`"]
fn every_release_s_unflagged_tokens_are_decided() {
    let root = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let decided = decided();
    let mut found = Vec::new();
    directories(Path::new(&root), &mut found);
    let (mut read, mut wrong) = (0, Vec::new());
    for dir in found {
        let Some(tokens) = unflagged(&dir) else {
            continue;
        };
        read += 1;
        let repo = dir
            .strip_prefix(&root)
            .unwrap()
            .components()
            .next()
            .map(|c| c.as_os_str().to_str().unwrap().replacen("--", "/", 1))
            .unwrap_or_default();
        let row = decided.iter().find(|row| row.releases.contains(&repo));
        let (text, markers) = row.map_or_else(Default::default, |row| {
            (row.text.clone(), row.markers.clone())
        });
        let known: BTreeSet<String> = &text | &markers;
        for token in tokens.difference(&known) {
            wrong.push(format!(
                "{repo}: {token:?} is neither text nor a marker yet"
            ));
        }
        for token in known.difference(&tokens) {
            wrong.push(format!(
                "{repo}: {token:?} is decided and not added unflagged"
            ));
        }
    }
    assert!(read > 0, "{root} holds no tokenizer");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
