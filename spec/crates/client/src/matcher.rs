//! A client can lend a constraint to a guest without loading a codec itself.
use super::{Client, Error, Request, Response};
use spec_macros::{sketch, spec};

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
pub struct Matcher {
    session: u64,
    handle: u64,
}
pub enum Status {
    Unbound,
    Available,
    Lent,
    Uncertain,
    Closed,
}

impl Client {
    pub async fn new_matcher(&self, session: u64, source: Source) -> Result<Matcher, Error> {
        sketch!(
            "Register a bounded source under the authenticated session. Defer codec selection to first use by a guest."
        )
    }
    #[spec(
        "Lend exclusive access under distinct slots in this session. Return untouched handles on admission failure. Return accepted progress once. Fence an uncertain lease until resolved. Never replay the request implicitly."
    )]
    pub async fn send_with_matchers(
        &self,
        request: Request,
        slots: &[(&str, &Matcher)],
    ) -> Result<Response, Error> {
        sketch!(
            "Validate all names, sessions, availability and uniqueness before transfer. Return each resource when its guest finishes."
        )
    }
    pub async fn matcher_status(&self, matcher: &Matcher) -> Result<Status, Error> {
        sketch!("Report lifetime only to the authorized session.")
    }
    pub async fn fork_matcher(&self, matcher: &Matcher) -> Result<Matcher, Error> {
        sketch!(
            "Fork an available matcher or copy an unbound source. Reject a lent or uncertain handle."
        )
    }
    pub async fn close_matcher(&self, matcher: &Matcher) -> Result<(), Error> {
        sketch!("Prevent new loans and retain outstanding resources through confirmed return.")
    }
}
