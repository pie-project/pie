//! A BPE vocabulary and its merges as two files, GPT-2's slow-tokenizer pair
//! (`vocab.json` + `merges.txt`): a JSON map of byte-level token to id, and
//! one merge a line (`left right`, a `#` header line first allowed). The pair
//! states no pipeline, so it is read only through a [`TokenizerSpec`] whose
//! kind (byte-level BPE) supplies one; the spec's specials are its added
//! tokens, each checked to be the vocabulary's token at its id.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Tokenizer};

/// The pair `vocab` and `merges`, read with the pipeline `spec` states:
/// exactly `spec.vocab` distinct ids from 0, every byte atom among them, and
/// each of `spec.specials` the vocabulary's token at its id, an added token
/// matched before the pipeline runs.
pub(crate) fn from_spec(spec: &TokenizerSpec, vocab: &[u8], merges: &str) -> Result<Tokenizer> {
    let label = "vocabulary and merges pair";
    let pipeline = spec.kind.pair_pipeline(label)?;
    let vocab: HashMap<String, u32> =
        serde_json::from_slice(vocab).context("the vocabulary is a JSON map of token to id")?;
    ensure!(
        vocab.len() == spec.vocab as usize,
        "the spec states a {}-token vocabulary and the {label}'s vocabulary holds {}",
        spec.vocab,
        vocab.len()
    );
    let mut pairs = Vec::new();
    for (line, text) in merges.lines().enumerate() {
        let text = text.strip_suffix('\r').unwrap_or(text);
        if text.is_empty() || (line == 0 && text.starts_with('#')) {
            continue;
        }
        let (left, right) = text
            .split_once(' ')
            .filter(|(l, r)| !l.is_empty() && !r.is_empty() && !r.contains(' '))
            .with_context(|| format!("merges:{}: {text:?} is no `left right` pair", line + 1))?;
        pairs.push((left.to_string(), right.to_string()));
    }
    let bpe = BpeTable::from_vocab_and_merges(&vocab, &pairs, true)?;
    ensure!(
        bpe.has_all_byte_atoms(),
        "the {label}'s vocabulary lacks a byte atom, which a byte-level BPE needs all 256 of"
    );
    let by_id: BTreeMap<u32, &String> = vocab.iter().map(|(t, &id)| (id, t)).collect();
    let mut added = Vec::with_capacity(spec.specials.len());
    let specials: BTreeMap<u32, &String> = spec.specials.iter().map(|(t, &id)| (id, t)).collect();
    for (id, token) in specials {
        let held = by_id.get(&id).copied();
        ensure!(
            held == Some(token),
            "the spec pins {token:?} at id {id} and the {label}'s vocabulary holds {held:?} there"
        );
        added.push(AddedToken {
            id,
            content: token.clone(),
            special: true,
            lstrip: false,
            rstrip: false,
        });
    }
    Tokenizer::new(bpe, pipeline, added)
}
