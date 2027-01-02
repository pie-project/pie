//! One immutable text codec. A caller supplies its data and chooses its use.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};
use std::sync::Arc;

pub mod canonical;
mod vocabulary;
pub use vocabulary::{Token, Vocabulary};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Missing(String),
    Invalid(String),
    Unsupported(String),
    UnknownId(u32),
    Closed,
    Limit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece<'a> {
    Control(&'a str),
    Data(&'a str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Specials {
    Keep,
    Skip,
    /// Suppress exactly these validated IDs. The caller chooses e.g. pad and unk.
    Mute(Vec<u32>),
}

pub use canonical::Algorithm;

#[spec(
    "Keep the entire ordered pipeline, including the algorithm, normalization, pre-tokenization, added-token matching, merges or scores, fallback, roles and decoding. Equal vocabularies need not encode alike.",
    "No path, model, prompt, grammar or process-wide default belongs to a codec."
)]
#[derive(Clone)]
pub struct Tokenizer {
    vocabulary: Arc<Vocabulary>,
    rules: Arc<Rules>,
}

struct Rules {
    split_regex: Option<String>,
    /// Complete checked behavior, including the inverse map and scoring precision.
    definition: canonical::Definition,
}

impl Tokenizer {
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    pub fn algorithm(&self) -> &Algorithm {
        &self.rules.definition.algorithm
    }

    /// Available only for a single exact regex split.
    pub fn split_regex(&self) -> Option<&str> {
        self.rules.split_regex.as_deref()
    }

    /// Plain text is caller data. A template can explicitly mark control spans.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_marked(&[Piece::Data(text)])
    }

    #[spec(
        "Encode one continuous run. Mark a control literal only when every contributing character is control. Whitespace-only and declared text additions may match in data. Preserve origin across normalization, stripping and boundaries.",
        "Respect the declared order of added-token matching, Unicode normalization, splitters, gaps, dummy prefixes and CJK splitting. Allow ordinary merges across pieces. Splitting a piece without changing its mark preserves IDs.",
        "Apply the exact BPE rank and whole-token rules, character suffixes, Unigram scores and ties, or WordPiece continuation and length rules. Respect byte fallback, unknown runs and reserved IDs. Never insert template tokens. Fail on unsupported rules, split errors or invalid IDs."
    )]
    pub fn encode_marked(&self, run: &[Piece<'_>]) -> Result<Vec<u32>, Error> {
        sketch!(
            "Track marks over a single input, including before and after normalization. Apply the same final ID expansion for all paths."
        )
    }

    #[spec(
        "A new stream starts at the beginning of text. Reject unknown mute IDs before consuming input."
    )]
    pub fn decoder(&self, specials: Specials) -> Result<Decoder, Error> {
        sketch!("Start with empty byte and cleanup buffers. Keep the codec immutable.")
    }

    #[spec(
        "For every partition of the same IDs, concatenate feed results and finish exactly once to obtain the same text."
    )]
    pub fn decode(&self, ids: &[u32], specials: Specials) -> Result<String, Error> {
        let mut stream = self.decoder(specials)?;
        let mut text = stream.feed(ids)?;
        text.push_str(&stream.finish()?);
        Ok(text)
    }
}

/// A clone is an independent continuation, including pending bytes and first-piece state.
#[derive(Clone)]
pub struct Decoder {
    codec: Tokenizer,
    specials: Specials,
    pending: Vec<u8>,
    started: bool,
    finished: bool,
}

impl Decoder {
    #[spec(
        "Emit only irrevocable text. Carry incomplete UTF-8, fallback runs, initial-space removal, character separators, WordPiece joining and cleanup across calls. Keep literal specials according to the chosen policy.",
        "Empty input makes no progress. Reject unknown or reserved IDs and calls after finish. Refusal leaves state unchanged."
    )]
    pub fn feed(&mut self, ids: &[u32]) -> Result<String, Error> {
        sketch!(
            "Validate the run, advance the declared decoding rules and retain every undecided suffix."
        )
    }

    #[spec(
        "Flush the suffix using the codec's final byte and cleanup rules, including replacement for incomplete UTF-8. Close until reset. A second finish returns Closed."
    )]
    pub fn finish(&mut self) -> Result<String, Error> {
        sketch!("Resolve pending text once without adding a delimiter.")
    }

    #[spec(
        "Advance over caller-supplied literal text only at a stable insertion boundary. Refuse ambiguous joins or pending output without mutation. Preserve initial-space and separator state for the next ID."
    )]
    pub fn insert_text(&mut self, text: &str) -> Result<(), Error> {
        sketch!(
            "Treat an explicit literal as already emitted. Do not re-encode it or alter previous output."
        )
    }

    #[spec("Discard all history, including a pending fragment. Preserve the codec and policy.")]
    pub fn reset(&mut self) {
        self.pending.clear();
        self.started = false;
        self.finished = false;
    }
}
