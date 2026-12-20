//! A BPE vocabulary and its merges as two files, GPT-2's slow-tokenizer pair
//! (`vocab.json` + `merges.txt`): a JSON map of byte-level token to id, and
//! one merge a line (`left right`, a `#` header line first allowed), with the
//! `tokenizer_config.json` beside them when there is one, whose
//! `added_tokens_decoder` names the added tokens. The pair states no
//! pipeline, so it is read only through a [`TokenizerSpec`] whose kind
//! (byte-level BPE) supplies one.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Tokenizer};

#[derive(serde::Deserialize)]
struct Config {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, ConfigToken>,
}

#[derive(serde::Deserialize)]
struct ConfigToken {
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
}

/// The pair `vocab` and `merges` (and `config`'s added tokens), read with
/// the pipeline `spec` states. The vocabulary's ids run from 0, every byte
/// atom among them; `config`'s added tokens either name a vocabulary token at
/// its own id or follow the vocabulary without a gap; the two together hold
/// exactly `spec.vocab` ids. Each of `spec.specials` is the token at its id,
/// matched whole before the pipeline runs.
pub(crate) fn from_spec(
    spec: &TokenizerSpec,
    vocab: &[u8],
    merges: &str,
    config: Option<&[u8]>,
) -> Result<Tokenizer> {
    let label = "vocabulary and merges pair";
    let pipeline = spec.kind.pair_pipeline(label)?;
    let vocab: HashMap<String, u32> =
        serde_json::from_slice(vocab).context("the vocabulary is a JSON map of token to id")?;
    let base = u32::try_from(vocab.len()).context("the vocabulary is too large")?;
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
    let mut bpe = BpeTable::from_vocab_and_merges(&vocab, &pairs, true)?;
    ensure!(
        bpe.has_all_byte_atoms(),
        "the {label}'s vocabulary lacks a byte atom, which a byte-level BPE needs all 256 of"
    );
    let by_id: BTreeMap<u32, &String> = vocab.iter().map(|(t, &id)| (id, t)).collect();

    // The added tokens: the config's, else none; then each special the
    // config does not name, which the vocabulary must hold at its id.
    let config: Config = match config {
        Some(bytes) => serde_json::from_slice(bytes)
            .context("parsing the tokenizer_config.json beside the pair")?,
        None => Config {
            added_tokens_decoder: HashMap::new(),
        },
    };
    let mut added: BTreeMap<u32, AddedToken> = BTreeMap::new();
    for (id, token) in config.added_tokens_decoder {
        let id = id
            .parse::<u32>()
            .with_context(|| format!("the config's added-token id {id:?} is no number"))?;
        if id < base {
            let held = by_id.get(&id).copied();
            ensure!(
                held == Some(&token.content),
                "the config adds {:?} at id {id} and the vocabulary holds {held:?} there",
                token.content
            );
        }
        added.insert(
            id,
            AddedToken {
                id,
                content: token.content,
                special: token.special,
                lstrip: token.lstrip,
                rstrip: token.rstrip,
                text: false,
            },
        );
    }
    let past: Vec<u32> = added.range(base..).map(|(&id, _)| id).collect();
    for (i, &id) in past.iter().enumerate() {
        if id != base + i as u32 {
            bail!(
                "the config's added tokens past the vocabulary leave a gap: id {id} where {} was due",
                base + i as u32
            );
        }
    }
    let total = base + past.len() as u32;
    ensure!(
        total == spec.vocab,
        "the spec states a {}-token vocabulary and the {label} holds {total} ({base} in its \
         vocabulary, {} added past it)",
        spec.vocab,
        past.len()
    );
    for (token, &id) in &spec.specials {
        match added.get(&id) {
            Some(held) => ensure!(
                &held.content == token,
                "the spec pins {token:?} at id {id} and the config adds {:?} there",
                held.content
            ),
            None => {
                let held = by_id.get(&id).copied();
                ensure!(
                    held == Some(token),
                    "the spec pins {token:?} at id {id} and the {label}'s vocabulary holds \
                     {held:?} there"
                );
                added.insert(
                    id,
                    AddedToken {
                        id,
                        content: token.clone(),
                        special: true,
                        lstrip: false,
                        rstrip: false,
                        text: false,
                    },
                );
            }
        }
    }
    for token in added.values().filter(|t| t.id >= base) {
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
    }
    Tokenizer::new(bpe, pipeline, added.into_values().collect())
}
