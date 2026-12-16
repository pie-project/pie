//! A vocabulary list (`vocab.txt`): one token a line, each token's id its
//! line's number from 0. It states no pipeline, so it is read only through a
//! [`TokenizerSpec`], whose kind supplies one; the spec's specials are its
//! added tokens, each checked to sit on the line at its id.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Tokenizer};

/// A vocabulary list states no pipeline: it is read only with a spec.
pub fn from_file(path: &Path) -> Result<Tokenizer> {
    bail!(
        "{} is a vocabulary list, which states no pipeline; it loads through \
         `Tokenizer::from_spec` with the model's tokenizer spec",
        path.display()
    )
}

/// Whether `path` names a vocabulary list.
pub(crate) fn is_vocab_list_path(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("vocab.txt")
}

/// The list `text`, read with the pipeline `spec` states: exactly
/// `spec.vocab` lines, each a distinct token, and each of `spec.specials` on
/// the line at its id, an added token matched before the pipeline runs.
pub(crate) fn from_spec(spec: &TokenizerSpec, text: &str) -> Result<Tokenizer> {
    let label = "vocabulary list";
    let pipeline = spec.kind.char_level_pipeline(label)?;
    let mut vocab: HashMap<String, u32> = HashMap::new();
    let mut by_id: Vec<&str> = Vec::new();
    for (line, token) in text.lines().enumerate() {
        let token = token.strip_suffix('\r').unwrap_or(token);
        ensure!(!token.is_empty(), "{label}:{}: an empty token", line + 1);
        let id = u32::try_from(line)?;
        if let Some(was) = vocab.insert(token.to_string(), id) {
            bail!(
                "{label}:{}: {token:?} is listed again (first at id {was})",
                line + 1
            );
        }
        by_id.push(token);
    }
    ensure!(
        by_id.len() == spec.vocab as usize,
        "the spec states a {}-token vocabulary and the {label} holds {}",
        spec.vocab,
        by_id.len()
    );
    let bpe = BpeTable::from_vocab_and_merges(&vocab, &[], false)?;
    let specials: BTreeMap<u32, &String> = spec.specials.iter().map(|(t, &id)| (id, t)).collect();
    let mut added = Vec::with_capacity(specials.len());
    for (id, token) in specials {
        let listed = by_id.get(id as usize).copied();
        ensure!(
            listed == Some(token.as_str()),
            "the spec pins {token:?} at id {id} and the {label} lists {listed:?} there"
        );
        added.push(AddedToken {
            id,
            content: token.clone(),
            special: true,
            lstrip: false,
            rstrip: false,
            text: false,
        });
    }
    Tokenizer::new(bpe, pipeline, added)
}
