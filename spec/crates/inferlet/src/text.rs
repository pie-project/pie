//! Guest resources shared by the Rust, Python and JavaScript SDK contracts.
use super::{Error, Session};
use spec_macros::{sketch, spec};

pub enum Piece<'a> {
    Data(&'a str),
    Control(&'a str),
}
pub enum Specials {
    Keep,
    Skip,
    Mute(Vec<u32>),
}
pub enum Grammar<'a> {
    Json,
    JsonSchema {
        schema: &'a str,
        any_whitespace: bool,
        strict: bool,
    },
    Regex(&'a str),
    Ebnf {
        text: &'a str,
        root: &'a str,
    },
}

/// Dropping a resource releases its store-local handle. No ambient default.
pub struct Tokenizer(u64);
pub struct Decoder(u64);
pub struct Constraint(u64);
pub struct Matcher(u64);
pub struct Token {
    pub id: u32,
    pub piece: Vec<u8>,
    pub text: Vec<u8>,
    pub special: bool,
    pub added: bool,
}

impl Session {
    pub fn tokenizers(&self) -> Result<Vec<String>, Error> {
        sketch!("List this guest's granted names. An available service may grant none.")
    }

    #[spec(
        "The application selects a name for each purpose. Multiple handles may be used in one call. Opening a codec never rebinds a graph weight."
    )]
    pub async fn tokenizer(&self, name: &str) -> Result<Tokenizer, Error> {
        sketch!("Request one handle. Propagate the failure for that set only.")
    }

    #[spec(
        "Legacy convenience only. Require exactly one granted name. Never pick the first of several."
    )]
    pub async fn only_tokenizer(&self) -> Result<Tokenizer, Error> {
        let names = self.tokenizers()?;
        let [name] = names.as_slice() else {
            return Err(Error::Invalid);
        };
        self.tokenizer(name).await
    }
}

impl Tokenizer {
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_marked(&[Piece::Data(text)])
    }

    #[spec(
        "Template fragments are explicit Control. Pass one continuous run between media or explicit token insertions. The application chooses all prompt, truncation and padding rules."
    )]
    pub fn encode_marked(&self, input: &[Piece<'_>]) -> Result<Vec<u32>, Error> {
        sketch!("Submit one marked run. Never tokenize each piece independently.")
    }
    pub fn decode(&self, ids: &[u32], policy: Specials) -> Result<String, Error> {
        sketch!("Use the selected codec's batch decoder.")
    }
    pub fn decoder(&self, policy: Specials) -> Result<Decoder, Error> {
        sketch!("Allocate an independent stream.")
    }
    pub fn role(&self, name: &str) -> Result<Option<u32>, Error> {
        sketch!("Use this set's named ID. The caller chooses how to use it.")
    }
    pub fn token_id(&self, literal: &[u8]) -> Result<Option<u32>, Error> {
        sketch!("Look up the exact stored piece.")
    }
    pub fn token_bytes(&self, ids: &[u32]) -> Result<Vec<Vec<u8>>, Error> {
        sketch!("Return lookup bytes in request order with repeats. Refuse invalid IDs.")
    }
    pub fn tokens_with_prefix(&self, prefix: &[u8]) -> Result<Vec<u32>, Error> {
        sketch!("Search on the host and return ascending matching IDs.")
    }
    pub fn tokens(&self) -> Result<Vec<Token>, Error> {
        sketch!("Enumerate valid entries only on explicit request.")
    }
    pub fn special_tokens(&self) -> Result<Vec<Token>, Error> {
        sketch!("List classified specials. A role alone does not establish membership.")
    }
    pub fn id_span(&self) -> Result<u64, Error> {
        sketch!("Return the declared ID span including reserved slots.")
    }
    pub fn split_regex(&self) -> Result<Option<String>, Error> {
        sketch!("Return None unless the entire split is one regex.")
    }
    pub async fn compile(
        &self,
        source: Grammar<'_>,
        policy: Specials,
    ) -> Result<Constraint, Error> {
        sketch!("Bind this exact codec and output policy. Propagate unsupported combinations.")
    }
    #[spec(
        "Bind a lent client resource on first use. On resume require the same authorized codec semantics, output policy, stops and session."
    )]
    pub async fn resume(
        &self,
        slot: &str,
        policy: Specials,
        stops: &[u32],
        history: usize,
    ) -> Result<Matcher, Error> {
        sketch!("Ask the host to claim the exclusive lease. Return it exactly once on teardown.")
    }
}

impl Decoder {
    pub fn feed(&mut self, ids: &[u32]) -> Result<String, Error> {
        sketch!("Deliver only final text. Preserve partial characters.")
    }
    pub fn insert_text(&mut self, text: &str) -> Result<(), Error> {
        sketch!("Advance over already emitted literal text at a stable boundary.")
    }
    pub fn finish(&mut self) -> Result<String, Error> {
        sketch!("Flush the stream once.")
    }
    pub fn reset(&mut self) -> Result<(), Error> {
        sketch!("Drop all pending output and start a new stream.")
    }
}

impl Constraint {
    pub fn matcher(&self, stops: &[u32], history: usize) -> Result<Matcher, Error> {
        sketch!("Create a new matcher under the guest quota.")
    }
    pub fn describe(&self) -> Result<String, Error> {
        sketch!("Return diagnostics only. The spelling is unstable.")
    }
}

impl Matcher {
    pub fn accept(&mut self, ids: &[u32]) -> Result<(), Error> {
        sketch!("Accept atomically or return the first rejected index.")
    }
    pub fn accept_text(&mut self, text: &str) -> Result<(), Error> {
        sketch!("Require a stable boundary and start a new undo window on insertion.")
    }
    pub fn mask(&self) -> Result<Vec<u32>, Error> {
        sketch!("Return packed allowed IDs. Zero bits permit nothing.")
    }
    pub fn can_end(&self) -> Result<bool, Error> {
        sketch!("Test possible completion without changing state.")
    }
    pub fn ended(&self) -> Result<bool, Error> {
        sketch!("Report an accepted stop.")
    }
    pub fn fork(&self) -> Result<Self, Error> {
        sketch!("Clone this branch including its decoder and undo history.")
    }
    pub fn rollback(&mut self, count: usize) -> Result<usize, Error> {
        sketch!("Return the actual number undone.")
    }
    pub fn rollback_capacity(&self) -> Result<usize, Error> {
        sketch!("Report retained tokens.")
    }
    pub fn reset(&mut self) -> Result<(), Error> {
        sketch!("Reset parser and decoder.")
    }
}

#[spec(
    "A constraint with no allowed candidates stays empty. Absence of a constraint is represented separately by None. Use the actual output width. Reject an unrepresentable required ID. The application checks the selected codec and any explicit ID remapping first."
)]
pub fn fit_mask(words: &[u32], width: u32, required: &[u32]) -> Result<Vec<u32>, Error> {
    if required.iter().any(|&id| id >= width) {
        return Err(Error::Invalid);
    }
    let mut fitted = vec![0; width.div_ceil(32) as usize];
    for (to, from) in fitted.iter_mut().zip(words) {
        *to = *from;
    }
    if !width.is_multiple_of(32)
        && let Some(last) = fitted.last_mut()
    {
        *last &= (1 << (width % 32)) - 1;
    }
    Ok(fitted)
}

#[test]
fn output_padding_never_creates_candidates() {
    assert_eq!(fit_mask(&[], 33, &[]).ok(), Some(vec![0, 0]));
    assert_eq!(fit_mask(&[1], 65, &[]).ok(), Some(vec![1, 0, 0]));
    assert_eq!(fit_mask(&[0, u32::MAX], 33, &[32]).ok(), Some(vec![0, 1]));
    assert!(fit_mask(&[0], 32, &[32]).is_err());
}
