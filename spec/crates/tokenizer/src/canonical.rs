//! One set of in-memory tables. The caller binds its name and source snapshot.
use crate::{Error, Tokenizer};
use spec_macros::{sketch, spec};

pub type Tables = Vec<(String, Vec<u8>)>;

#[spec(
    "A producer supplies resolved facts in memory. The versioned pipeline describes ordered normalization, splits, added token flags, fallback, encode and decode rules. Preserve explicit IDs, holes, aliases, merge order and role names. The payload contains no executable code."
)]
pub struct Definition {
    pub algorithm: Algorithm,
    pub normalization: Vec<Normalize>,
    pub added: Vec<Added>,
    pub special_ids: Vec<u32>,
    pub unknown: Option<u32>,
    pub fallback: Vec<(u8, u32)>,
    pub span: u64,
    pub pieces: Vec<(u32, Vec<u8>)>,
    /// Explicit choice for a spelling with multiple IDs.
    pub preferred: Vec<(Vec<u8>, u32)>,
    pub roles: Vec<(String, u32)>,
    /// Ordered (left ID, right ID, result ID) triples, highest priority first.
    pub merges: Vec<(u32, u32, u32)>,
    pub scores: Vec<(u32, f64)>,
}

pub enum Normalize {
    Lowercase,
    Nfc,
    Nfkc,
    CollapseWhitespace,
    ReplaceLiteral(String, String),
    ReplaceRegex(String, String),
    Strip { left: bool, right: bool },
    Precompiled(Vec<u8>),
    LongestMatchMap(Vec<u8>),
}

pub struct Added {
    pub id: u32,
    pub ordinary_text: bool,
    pub normalized: bool,
    pub strip_left: bool,
    pub strip_right: bool,
}

pub struct Split {
    pub regex: String,
    pub keep_gaps: bool,
}
pub enum Prefix {
    None,
    EverySegment,
    EveryUnmarkedSegment,
    FirstSegment,
    Input,
}
pub enum Segments {
    Whole,
    Metaspace,
    Whitespace,
    Words,
}

pub enum Algorithm {
    ByteBpe {
        splits: Vec<Split>,
        prefer_whole: bool,
        end_of_word: Option<String>,
    },
    CharBpe {
        splits: Vec<Split>,
        space_id: Option<u32>,
        join_with_space: bool,
    },
    SentencePieceBpe {
        from: String,
        marker: String,
        prefix: Prefix,
        strip_initial: bool,
        split_markers: bool,
        split_cjk: bool,
        squeeze_spaces: bool,
    },
    Unigram {
        marker: String,
        prepend: bool,
        segments: Segments,
    },
    WordPiece {
        continuation: String,
        max_chars: usize,
        clean_text: bool,
        split_chinese: bool,
        strip_accents: bool,
        lowercase: bool,
        cleanup: bool,
    },
    RawChar,
}

impl Tokenizer {
    #[spec(
        "Check a complete codec before publication. Resolve every role, including multiple named starts, to one valid ID. Refuse conflicting maps, invalid pins, incompatible pipeline versions and unrepresentable scores."
    )]
    pub fn build(definition: Definition, pins: &[(&[u8], u32)]) -> Result<Self, Error> {
        sketch!(
            "Validate codec-specific companions and compile the immutable rules. Check every requested pin against the effective inverse map."
        )
    }

    #[spec(
        "Accept exactly one complete supported format. Require descriptor, vocab bytes and offsets, merge table and byte fallback. Require scores for Unigram. Validate lengths, types, bounds, uniqueness, fallback IDs, roles, pins, encoding map and all cross-references before use.",
        "Reject mixed formats, unknown rules and malformed companions. Never probe files or consult a model. The provider verifies source identity, integrity and the aggregate byte limit."
    )]
    pub fn from_weights(tables: &[(&str, &[u8])]) -> Result<Self, Error> {
        sketch!(
            "Validate the version first. Reconstruct the exact codec, including ordinary added text, displayed specials, ID offsets already applied and named roles."
        )
    }

    #[spec(
        "Emit deterministic, self-contained tables with stable token IDs, effective rules, role mappings, special classification and exact scores. Round trips preserve marked encodings, lookup, streaming and batch text for every supported policy.",
        "Never silently narrow a score or overwrite an existing format's meaning. Use a lossless revision or report Unsupported. Reject nonrepresentable inverse maps."
    )]
    pub fn to_weights(&self) -> Result<Tables, Error> {
        sketch!(
            "Check recovered scores with check_scores in ID order. Preserve the order of operations. Keep file layout and set names outside the tables."
        )
    }
}

/// An import check for the scores actually recovered from the serialized tables.
pub fn check_scores(original: &[f64], restored: &[f64]) -> Result<(), Error> {
    if original.len() != restored.len()
        || original
            .iter()
            .zip(restored)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(Error::Unsupported("lossy Unigram scores".into()));
    }
    Ok(())
}
