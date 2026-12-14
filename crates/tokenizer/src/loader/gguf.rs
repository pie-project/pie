use std::collections::HashMap;

use anyhow::{Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Pipeline, Tokenizer};

const NORMAL: i64 = 1;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;
const UNUSED: i64 = 5;

#[derive(Clone, Copy, Debug)]
pub struct Tables<'a> {
    pub model: &'a str,
    pub pre: Option<&'a str>,
    pub tokens: &'a [String],
    pub token_types: &'a [i64],
    pub merges: &'a [String],
}

/// GGUF names its pre-tokenizer (`tokenizer.ggml.pre`) rather than stating
/// its pattern, so its tables are read only through a [`TokenizerSpec`].
pub fn from_tables(tables: &Tables) -> Result<Tokenizer> {
    bail!(
        "this GGUF names its pre-tokenizer `{}` without stating its pattern; \
         its tokenizer loads through `Tokenizer::from_spec` with the model's \
         tokenizer spec",
        tables.pre.unwrap_or("(none)")
    )
}

/// The tables read with the pipeline `spec` states.
pub(crate) fn from_spec(spec: &TokenizerSpec, tables: &Tables) -> Result<Tokenizer> {
    let pipeline = spec.kind.byte_level_pipeline("GGUF")?;
    read(tables, pipeline)
}

fn read(tables: &Tables, pipeline: Pipeline) -> Result<Tokenizer> {
    ensure!(
        !tables.tokens.is_empty(),
        "this GGUF carries no tokenizer.ggml.tokens"
    );
    ensure!(
        tables.token_types.len() == tables.tokens.len(),
        "tokenizer.ggml.token_type has {} entries for {} tokens; \
         the two are parallel arrays and a short one cannot be aligned",
        tables.token_types.len(),
        tables.tokens.len()
    );
    ensure!(
        tables.model == "gpt2",
        "unsupported tokenizer.ggml.model `{}`; this reads byte-level BPE \
         (`gpt2`) and refuses the rest rather than compiling a SentencePiece \
         vocabulary into a byte-level pipeline",
        tables.model
    );

    let mut vocab = HashMap::with_capacity(tables.tokens.len());
    let mut added = Vec::new();
    let mut trailing_unused = 0usize;
    for (id, (token, kind)) in tables.tokens.iter().zip(tables.token_types).enumerate() {
        let id = u32::try_from(id).expect("a vocabulary that size cannot be indexed");
        match *kind {
            NORMAL => {
                ensure!(
                    vocab.insert(token.clone(), id).is_none(),
                    "duplicate token {token:?} in tokenizer.ggml.tokens"
                );
            }
            UNUSED => trailing_unused += 1,
            CONTROL | USER_DEFINED => added.push(AddedToken {
                id,
                content: token.clone(),
                special: *kind == CONTROL,
                lstrip: false,
                rstrip: false,
            }),
            other => bail!(
                "token {id} ({token:?}) has ggml token type {other}, which \
                 this build does not read"
            ),
        }
    }

    ensure!(
        vocab.len() + added.len() + trailing_unused == tables.tokens.len(),
        "token types do not partition the vocabulary"
    );
    let merge_pairs = tables
        .merges
        .iter()
        .map(|merge| {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| anyhow::anyhow!("merge {merge:?} is not a `left right` pair"))?;
            Ok((left.to_string(), right.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut bpe = BpeTable::from_vocab_and_merges(&vocab, &merge_pairs, true)?;
    ensure!(
        bpe.has_all_byte_atoms(),
        "byte-level profile requires all 256 byte atoms"
    );
    added.sort_by_key(|token| token.id);
    for token in &added {
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
    }

    Tokenizer::new(bpe, pipeline, added)
}
