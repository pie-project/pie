//! A driver's prompts beside the tokens its releases' tokenizers make of
//! the same text (`tests/golden/render.expected.json`).
//!
//! A release encodes the text its template writes whole, so a message that
//! spells a marker becomes one. A driver's does not ([`Mark::Data`]), and
//! only there may the two differ. Such a row is listed in
//! `tests/golden/marked.json`: its scenario, the markers its data spells, and
//! the driver's tokens, the release's staying in `render.expected.json`.
//! Where the driver is meant to have changed, `GOLDEN_WRITE=1` writes the
//! list anew.

pub mod marked;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use inferlet::pieces::Mark;
use serde_json::{Value, json};
use tokenizer::Tokenizer;

/// Encodes one run of a prompt.
pub type Encode<'a> = &'a dyn Fn(&[(Mark, &str)]) -> Vec<u32>;

/// `run` by `tokenizer`, its marks kept.
#[must_use]
pub fn encode(tokenizer: &Tokenizer, run: &[(Mark, &str)]) -> Vec<u32> {
    let run: Vec<_> = run
        .iter()
        .map(|&(mark, text)| match mark {
            Mark::Control => (tokenizer::Mark::Control, text),
            Mark::Data => (tokenizer::Mark::Data, text),
        })
        .collect();
    tokenizer.encode_marked(&run)
}

/// A byte a token: what a test of a prompt's text encodes with.
#[must_use]
pub fn bytes(run: &[(Mark, &str)]) -> Vec<u32> {
    run.iter()
        .flat_map(|(_, text)| text.bytes().map(u32::from))
        .collect()
}

/// `release`'s tokenizer (a row of `releases.json`), kept under `RELEASE_DIR`
/// by `release_goldens.py`, its text tokens as its model states them.
///
/// # Panics
///
/// Where it is not kept there.
#[must_use]
pub fn tokenizer_of(release: &Value) -> Tokenizer {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let repo = release["repo"].as_str().unwrap();
    let path = Path::new(&dir)
        .join(repo.replace('/', "--"))
        .join(release["revision"].as_str().unwrap())
        .join("tokenizer.json");
    Tokenizer::from_file(&path)
        .unwrap_or_else(|why| panic!("{}: {why:#}", path.display()))
        .with_text(&text_tokens(repo), &BTreeMap::new())
        .unwrap()
}

/// The added tokens of `repo` that are ordinary text, as the model's entries
/// are held to state them (`every_added_token_is_text_or_a_marker`).
fn text_tokens(repo: &str) -> BTreeSet<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/poem-compiler/tests/fixtures/added_tokens.json"
    );
    let rows: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    rows.iter()
        .filter(|row| row["releases"].as_array().unwrap().contains(&json!(repo)))
        .flat_map(|row| row["text"].as_array().unwrap())
        .map(|token| token.as_str().unwrap().to_string())
        .collect()
}

/// The prompts of a driver held to its releases' tokens, row by row.
pub struct Goldens {
    path: PathBuf,
    /// The rows listed as differing, and those found to.
    listed: Vec<Value>,
    found: Vec<Value>,
}

impl Goldens {
    /// Of the driver at `manifest_dir` (its `CARGO_MANIFEST_DIR`).
    #[must_use]
    pub fn of(manifest_dir: &str) -> Self {
        let path = Path::new(manifest_dir).join("tests/golden/marked.json");
        let listed = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap(),
            Err(_) => Vec::new(),
        };
        Goldens {
            path,
            listed,
            found: Vec::new(),
        }
    }

    /// Holds the prompt `write` encodes to the release's `tokens`, for the
    /// row `want` names: the same where every piece is the template's, and
    /// the same but for the markers its data spells where each is as marked.
    ///
    /// # Panics
    ///
    /// Where it is not.
    pub fn check(
        &mut self,
        t: &Tokenizer,
        want: &Value,
        tokens: &Value,
        write: impl Fn(Encode<'_>) -> Vec<u32>,
    ) {
        let at = format!("{}/{}: {}", want["release"], want["name"], want["text"]);
        let unmarked = write(&|run| {
            let text: String = run.iter().map(|(_, text)| *text).collect();
            t.encode(&text)
        });
        assert_eq!(json!(unmarked), *tokens, "{at}");
        let ours = write(&|run| encode(t, run));
        if ours == unmarked {
            return;
        }
        let spells = fewer(&unmarked, &ours)
            .into_iter()
            .filter(|id| t.added_tokens().iter().any(|token| token.id == *id))
            .map(|id| String::from_utf8_lossy(&t.id_to_token(id).unwrap()).into_owned())
            .collect::<Vec<_>>();
        assert!(
            !spells.is_empty(),
            "differs, and its data spells no marker: {at}"
        );
        self.found.push(json!({
            "release": want["release"],
            "name": want["name"],
            "spells": spells,
            "tokens": ours,
        }));
    }

    /// Holds the rows that differ to those listed.
    ///
    /// # Panics
    ///
    /// Where a row differs and is not listed, or is listed and does not.
    pub fn finish(self) {
        if std::env::var_os("GOLDEN_WRITE").is_some() {
            if self.found.is_empty() {
                _ = std::fs::remove_file(&self.path);
                return;
            }
            let rows: Vec<String> = self.found.iter().map(Value::to_string).collect();
            let text = format!("[\n{}\n]\n", rows.join(",\n"));
            std::fs::write(&self.path, text).unwrap();
            return;
        }
        for row in &self.found {
            assert!(self.listed.contains(row), "not listed as differing: {row}");
        }
        for row in &self.listed {
            assert!(
                self.found.contains(row),
                "listed, and differs no more: {row}"
            );
        }
    }
}

/// The ids `from` holds more of than `to`, each once, in order.
fn fewer(from: &[u32], to: &[u32]) -> BTreeSet<u32> {
    let count = |ids: &[u32], id: u32| ids.iter().filter(|i| **i == id).count();
    from.iter()
        .copied()
        .filter(|id| count(from, *id) > count(to, *id))
        .collect()
}
