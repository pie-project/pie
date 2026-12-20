//! A character map: a JSON object of single characters to ids, held under a
//! key of a JSON file (a model config's `"vocab"`). Each character spells as
//! its id; a character the map does not hold is dropped (or spelled as the
//! spec's `unk_id`, if it states one). The map states no pipeline and no id
//! count, so it is read only through a [`TokenizerSpec`]: its kind
//! (character-level) supplies the pipeline and its `vocab` the count, the
//! ids the map leaves unnamed held by placeholders no text spells.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Tokenizer};

/// The map under `key` of the JSON `file`, read with the pipeline `spec`
/// states: every id below `spec.vocab`, each character once, each of
/// `spec.specials` held at its id.
pub(crate) fn from_spec(spec: &TokenizerSpec, file: &[u8], key: &str) -> Result<Tokenizer> {
    let label = "character map";
    let pipeline = spec.kind.char_level_pipeline(label)?;
    let root: serde_json::Value =
        serde_json::from_slice(file).context("the character map's file is JSON")?;
    let map = root
        .get(key)
        .with_context(|| format!("the file holds no key {key:?}"))?
        .as_object()
        .with_context(|| format!("{key:?} is no JSON object of character to id"))?;
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(spec.vocab as usize);
    let mut by_id: BTreeMap<u32, &str> = BTreeMap::new();
    for (token, id) in map {
        let id = id
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .with_context(|| format!("{token:?} maps to {id}, which is no id"))?;
        ensure!(
            token.chars().count() == 1,
            "{token:?} is no single character; a {label} maps characters"
        );
        ensure!(
            id < spec.vocab,
            "{token:?} maps to id {id}, past the spec's {}-token vocabulary",
            spec.vocab
        );
        if let Some(was) = by_id.insert(id, token) {
            bail!("{was:?} and {token:?} both map to id {id}");
        }
        vocab.insert(token.clone(), id);
    }
    // The ids the map leaves unnamed: placeholders of several characters,
    // which a lookup one character at a time never meets.
    for id in 0..spec.vocab {
        if !by_id.contains_key(&id) {
            vocab.insert(format!("\u{0}<unnamed {id}>"), id);
        }
    }
    let bpe = BpeTable::from_vocab_and_merges(&vocab, &[], false)?;
    let mut added = Vec::with_capacity(spec.specials.len());
    for (token, &id) in &spec.specials {
        let held = by_id.get(&id).copied();
        ensure!(
            held == Some(token.as_str()),
            "the spec pins {token:?} at id {id} and the {label} maps {held:?} there"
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
