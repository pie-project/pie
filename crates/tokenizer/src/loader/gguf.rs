use std::collections::HashMap;

use anyhow::{Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::spec::TokenizerSpec;
use crate::{AddedToken, Pipeline, Tokenizer};

const NORMAL: i64 = 1;
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;
const UNUSED: i64 = 5;
const BYTE: i64 = 6;

#[derive(Clone, Copy, Debug)]
pub struct Tables<'a> {
    pub model: &'a str,
    pub pre: Option<&'a str>,
    pub tokens: &'a [String],
    pub token_types: &'a [i64],
    pub merges: &'a [String],
    /// A SentencePiece vocabulary's scores, one a token.
    pub scores: &'a [f64],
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

/// The `tokenizer.ggml.model` of byte-level BPE, whatever pre-tokenizer
/// `tokenizer.ggml.pre` names.
const BYTE_LEVEL_BPE: &str = "gpt2";

/// The `tokenizer.ggml.model` of a SentencePiece BPE.
const SENTENCEPIECE_BPE: &str = "llama";

/// The tables read with the pipeline `spec` states. Only the vocabulary,
/// merges (or, where it states none, the scores that order them) and token
/// types come from the GGUF;
/// the split and normalization are the spec's, which also pins the specials,
/// and `tokenizer.ggml.pre` selects nothing.
pub(crate) fn from_spec(spec: &TokenizerSpec, tables: &Tables) -> Result<Tokenizer> {
    if tables.model == SENTENCEPIECE_BPE {
        let pipeline = spec.kind.sentencepiece_pipeline("GGUF")?;
        // A GGUF of a `tokenizer.json` states its merges, and may score
        // nothing beside them.
        let merges = match tables.merges {
            [] => merges_by_score(tables)?,
            _ => stated_merges(tables)?,
        };
        return read(tables, pipeline, merges, spec);
    }
    ensure!(
        tables.model == BYTE_LEVEL_BPE,
        "this GGUF's tokenizer.ggml.model is `{}`; GGUF metadata is read only \
         as byte-level BPE (`{BYTE_LEVEL_BPE}`) or SentencePiece BPE \
         (`{SENTENCEPIECE_BPE}`); a unigram or WordPiece vocabulary is read \
         from a tokenizer.json beside the checkpoint instead",
        tables.model
    );
    let pipeline = spec.kind.byte_level_pipeline("GGUF")?;
    read(tables, pipeline, stated_merges(tables)?, spec)
}

/// The merges `tokenizer.ggml.merges` states, in order.
fn stated_merges(tables: &Tables) -> Result<Vec<(String, String)>> {
    let pair = |merge: &String| {
        let (left, right) = merge
            .split_once(' ')
            .ok_or_else(|| anyhow::anyhow!("merge {merge:?} is not a `left right` pair"))?;
        Ok((left.to_string(), right.to_string()))
    };
    tables.merges.iter().map(pair).collect()
}

/// The merges a SentencePiece BPE's scores order: every two pieces that join
/// into a third, the third's score first, as Transformers derives them for a
/// `tokenizer.json` (ties by the longer left piece, then the longer right).
fn merges_by_score(tables: &Tables) -> Result<Vec<(String, String)>> {
    ensure!(
        tables.scores.len() == tables.tokens.len(),
        "tokenizer.ggml.scores has {} entries for {} tokens; a SentencePiece \
         vocabulary scores each",
        tables.scores.len(),
        tables.tokens.len()
    );
    let mut scored = (tables.scores.iter().zip(tables.token_types))
        .filter(|(_, kind)| **kind == NORMAL)
        .map(|(score, _)| score);
    let first = scored.next();
    ensure!(
        scored.any(|score| Some(score) != first),
        "this GGUF states no tokenizer.ggml.merges and scores every token \
         alike, so nothing orders its merges; it is read from a \
         tokenizer.json beside the checkpoint instead"
    );
    let ids: HashMap<&str, usize> = (tables.tokens.iter().enumerate())
        .map(|(id, token)| (token.as_str(), id))
        .collect();
    let mut merges = Vec::new();
    for (id, token) in tables.tokens.iter().enumerate() {
        if tables.token_types.get(id) != Some(&NORMAL) {
            continue;
        }
        let mut into: Vec<(usize, usize, &str, &str)> = (token.char_indices().skip(1))
            .filter_map(|(at, _)| {
                let (left, right) = token.split_at(at);
                Some((*ids.get(left)?, *ids.get(right)?, left, right))
            })
            .collect();
        into.sort_unstable_by_key(|&(left, right, ..)| (left, right));
        merges.extend(into.into_iter().map(|(_, _, left, right)| {
            let long = |piece: &str| piece.chars().count();
            ((tables.scores[id], long(left), long(right)), left, right)
        }));
    }
    merges.sort_by(|(a, ..), (b, ..)| {
        (b.0.total_cmp(&a.0)).then_with(|| (b.1, b.2).cmp(&(a.1, a.2)))
    });
    Ok(merges
        .into_iter()
        .map(|(_, left, right)| (left.to_string(), right.to_string()))
        .collect())
}

/// The tables' vocabulary and `merges` under `pipeline`, its specials the
/// control tokens but those `spec` states an answer shows.
fn read(
    tables: &Tables,
    pipeline: Pipeline,
    merges: Vec<(String, String)>,
    spec: &TokenizerSpec,
) -> Result<Tokenizer> {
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

    let mut vocab = HashMap::with_capacity(tables.tokens.len());
    let mut added = Vec::new();
    let mut trailing_unused = 0usize;
    for (id, (token, kind)) in tables.tokens.iter().zip(tables.token_types).enumerate() {
        let id = u32::try_from(id).expect("a vocabulary that size cannot be indexed");
        // A marker past the ids the model states is padding to it: a larger
        // sibling's (Qwen 3.5's audio markers), which its release lacks.
        let kind = match *kind {
            CONTROL | USER_DEFINED if id >= spec.vocab => UNUSED,
            kind => kind,
        };
        ensure!(
            trailing_unused == 0 || kind == UNUSED,
            "token {id} ({token:?}) follows an unused token; only the padding \
             at the end of tokenizer.ggml.tokens may be unused"
        );
        match kind {
            NORMAL | BYTE => {
                ensure!(
                    vocab.insert(token.clone(), id).is_none(),
                    "duplicate token {token:?} in tokenizer.ggml.tokens"
                );
            }
            UNUSED => trailing_unused += 1,
            UNKNOWN | CONTROL | USER_DEFINED => added.push(AddedToken {
                id,
                content: token.clone(),
                special: kind != USER_DEFINED && !spec.shown.contains(token),
                lstrip: false,
                rstrip: false,
                text: false,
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
    // Specials below the last of the vocabulary's own tokens hold their ids
    // in it, as a `tokenizer.json`'s vocabulary does.
    let last = vocab.values().copied().max().unwrap_or(0);
    for token in added.iter().filter(|token| token.id < last) {
        vocab.entry(token.content.clone()).or_insert(token.id);
    }
    let byte_level = tables.model == BYTE_LEVEL_BPE;

    let mut bpe = BpeTable::from_vocab_and_merges(&vocab, &merges, byte_level)?;
    ensure!(
        !byte_level || bpe.has_all_byte_atoms(),
        "byte-level profile requires all 256 byte atoms"
    );
    added.sort_by_key(|token| token.id);
    for token in &added {
        bpe.insert_added(token.content.as_bytes().to_vec(), token.id)?;
    }

    Tokenizer::new(bpe, pipeline, added)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::Source;

    /// A SentencePiece vocabulary's better score merges first, wherever its
    /// piece lies; a character no piece spells is its bytes' pieces; and a
    /// special below the vocabulary's own tokens keeps its id.
    #[test]
    fn a_sentencepiece_vocabulary_merges_by_its_scores() {
        let mut tokens: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
        let mut kinds = vec![UNKNOWN, CONTROL, CONTROL];
        let mut scores = vec![0.0; 3];
        for byte in 0..=255u8 {
            tokens.push(format!("<0x{byte:02X}>"));
            kinds.push(BYTE);
            scores.push(0.0);
        }
        for (piece, score) in [
            ("bc", -2.0),
            ("ab", -1.0),
            ("\u{2581}ab", -3.0),
            ("\u{2581}", -10.0),
            ("a", -11.0),
            ("b", -12.0),
            ("c", -13.0),
        ] {
            tokens.push(piece.into());
            kinds.push(NORMAL);
            scores.push(score);
        }
        let tables = Tables {
            model: SENTENCEPIECE_BPE,
            pre: None,
            tokens: &tokens,
            token_types: &kinds,
            merges: &[],
            scores: &scores,
        };
        let spec = |prepend: &str| -> TokenizerSpec {
            serde_json::from_value(serde_json::json!({
                "kind": {"type": "sentence_piece_bpe", "prepend": prepend, "unk_id": 0},
                "vocab": tokens.len(),
                "specials": {"<s>": 1, "</s>": 2},
            }))
            .expect("a spec")
        };
        let read = |prepend| Tokenizer::from_spec(&spec(prepend), Source::Gguf(tables));
        let [bc, _ab, marked, marker, a] = [259u32, 260, 261, 262, 263];
        let first = read("first").expect("it reads");
        // `abc` is `ab` + `c`, not `a` + `bc`: the better score is `ab`'s.
        assert_eq!(first.encode("abc bc</s>"), [marked, 265, marker, bc, 2]);
        assert_eq!(first.encode("aé"), [marker, a, 3 + 0xC3, 3 + 0xA9]);
        assert_eq!(read("none").expect("it reads").encode("bc"), [bc]);
        // Merges the header states go before any score.
        let merges = ["b c".to_string()];
        let stated = Tables {
            merges: &merges,
            scores: &vec![0.0; tokens.len()],
            ..tables
        };
        let read = Tokenizer::from_spec(&spec("first"), Source::Gguf(stated)).expect("it reads");
        assert_eq!(read.encode("abc"), [marker, a, bc]);
        let alike = Tables {
            merges: &[],
            ..stated
        };
        let why = Tokenizer::from_spec(&spec("first"), Source::Gguf(alike)).err();
        let why = format!("{:#}", why.expect("nothing orders its merges"));
        assert!(why.contains("tokenizer.ggml.merges"), "{why}");
        let short = Tables {
            scores: &scores[1..],
            ..tables
        };
        let why = Tokenizer::from_spec(&spec("first"), Source::Gguf(short)).err();
        let why = why.expect("a score is missing");
        assert!(
            format!("{why:#}").contains("tokenizer.ggml.scores"),
            "{why:#}"
        );
    }

    /// A control token the model states an answer shows is no special, and a
    /// marker past the ids it states is none of its tokens.
    #[test]
    fn a_control_token_is_what_the_model_states_of_it() {
        let byte = |b: u8| crate::bpe::byte_level_symbol(b).to_string();
        let mut tokens: Vec<String> = (0..=255).map(byte).collect();
        tokens.extend(["<|end|>", "<|fim|>", "<|audio|>"].map(String::from));
        let kinds: Vec<i64> = [NORMAL; 256].into_iter().chain([CONTROL; 3]).collect();
        let tables = Tables {
            model: BYTE_LEVEL_BPE,
            pre: None,
            tokens: &tokens,
            token_types: &kinds,
            merges: &[],
            scores: &[],
        };
        let spec: TokenizerSpec = serde_json::from_value(serde_json::json!({
            "kind": {"type": "byte_bpe", "split": "\\S+|\\s+"},
            "vocab": 258,
            "specials": {"<|end|>": 256},
            "shown": ["<|fim|>"],
        }))
        .expect("a spec");
        let read = Tokenizer::from_spec(&spec, Source::Gguf(tables)).expect("it reads");
        assert_eq!(read.special_token_ids(), [256]);
        assert_eq!(read.encode("<|audio|>").len(), "<|audio|>".len());
    }
}
