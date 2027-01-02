//! Constraints over the text produced by a specific decoder.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]
use spec_macros::{sketch, spec};
use tokenizer::{Decoder, Specials, Tokenizer};

mod mask;
pub use mask::Mask;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Json,
    JsonSchema {
        schema: String,
        any_whitespace: bool,
        strict: bool,
    },
    Regex(String),
    Ebnf {
        text: String,
        root: String,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(String),
    Unsupported(String),
    Limit,
    Rejected { index: usize },
    Closed,
}

#[derive(Clone)]
pub struct Limits {
    pub source_bytes: usize,
    pub rules: usize,
    pub expressions: usize,
    pub repetition: u32,
    pub states_per_rule: usize,
    pub total_states: usize,
    pub compile_time: std::time::Duration,
    pub mask_bytes: usize,
    pub cache_bytes: usize,
    pub history_tokens: usize,
}

#[spec(
    "Bind to one immutable codec and output policy. Cache only equivalent grammar sources, options, ID mappings, special classes and decoder transitions within the caller's scope. Recheck limits on hits.",
    "The grammar owns its token index, trie and automata. A context-free token byte shortcut needs proof for every reachable decoder state. Refuse unsupported semantics explicitly."
)]
#[derive(Clone)]
pub struct Constraint {
    codec: Tokenizer,
    specials: Specials,
    limits: Limits,
    source: Source,
    compiled: std::sync::Arc<Automaton>,
}

struct Automaton {
    _private: (),
}
struct ParseState {
    _private: (),
}

#[spec(
    "Check syntax, root, schema options and every resource limit, including NFA and DFA construction. No global compiler, implicit stop token or default vocabulary. Diagnostics never become a serialized grammar.",
    "Compile the language of decoded output, including delayed bytes, initial spaces, cleanup and final flush. Reject any unsupported combination before publishing a constraint."
)]
pub fn compile(
    source: Source,
    codec: &Tokenizer,
    specials: Specials,
    limits: Limits,
) -> Result<Constraint, Error> {
    sketch!(
        "Construct a bounded grammar over the codec's streaming transitions. Use sorted byte prefixes where equivalent. Cache immutable work only."
    )
}

impl Constraint {
    #[spec(
        "Validate caller-supplied stop IDs and rollback capacity. Exclude holes, reserved IDs and ordinary consumption of special or muted control tokens. Preserve any explicitly enabled text-space exception. No invisible token may bypass constraints."
    )]
    pub fn matcher(&self, stops: &[u32], history: usize) -> Result<Matcher, Error> {
        sketch!(
            "Start a fresh parser and decoder. Share only the checked constraint. Keep stops and mutable history local."
        )
    }
}

pub struct Matcher {
    constraint: Constraint,
    decoder: Decoder,
    parser: ParseState,
    stops: Vec<u32>,
    ended: bool,
    history: usize,
    history_limit: usize,
}

impl Matcher {
    #[spec(
        "Advance one ID at a time, preserving a viable continuation of the decoded prefix, including any provisional suffix. A stop consumes no text. Accept it exactly when can_end holds, then mark the matcher ended.",
        "Reject the entire slice atomically on the first invalid ID, reporting its index. A failed operation cannot change the decoder, termination or rollback history. After a stop reject further input until rollback or reset."
    )]
    pub fn accept(&mut self, ids: &[u32]) -> Result<(), Error> {
        sketch!(
            "Try the run on a fork and commit only complete success. Track every accepted token including a stop and tokens that emit no bytes yet."
        )
    }

    #[spec(
        "Insert explicit text into the same parser at a stable decoder boundary. Refuse if pending output or boundary effects make ordering ambiguous. Failure has no effect. A successful nonempty insertion starts a new rollback window."
    )]
    pub fn accept_text(&mut self, text: &str) -> Result<(), Error> {
        sketch!(
            "On a fork, call Decoder::insert_text and advance the parser by the literal. Commit both together."
        )
    }

    #[spec(
        "Before termination each bit agrees with accepting that one ID on a fork under the same limits. A completed match can still allow extensions. After a stop no bit is set. Mask inspection is read-only."
    )]
    pub fn mask(&self) -> Result<Mask, Error> {
        sketch!(
            "Prune impossible prefixes. Include the selected stop IDs only at valid ends. Never sample or fabricate a token for an empty set."
        )
    }

    #[spec(
        "True exactly when finishing a copy of this decoder now gives a complete accepted string. Never flush the live stream."
    )]
    pub fn can_end(&self) -> bool {
        sketch!(
            "Check accepting states after finalization. A JSON number can end and still admit another digit."
        )
    }
    pub fn ended(&self) -> bool {
        self.ended
    }

    #[spec(
        "Fork at the same position with independent parser, decoder, termination and bounded history."
    )]
    pub fn fork(&self) -> Self {
        sketch!("A branch cannot change its parent, including pending UTF-8 and undo records.")
    }
    /// The number of tokens that can currently be undone.
    pub fn rollback_capacity(&self) -> usize {
        self.history
    }

    #[spec(
        "Undo at most the retained token count and return the actual number undone. Restore the exact decoder, parser and end flag even across a stop."
    )]
    pub fn rollback(&mut self, count: usize) -> usize {
        sketch!("Restore token checkpoints, not a count of emitted bytes.")
    }

    #[spec("Return to the empty prefix with the same constraint, stops and history limit.")]
    pub fn reset(&mut self) {
        sketch!("Clear parser, decoder, termination and undo history together.")
    }
}
