//! Rust SDK for writing inference applications.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub mod media;
pub mod text;

pub use inferlet_macros::{driver, entry};
pub use tensor_dsl::{Builder, Program};

pub struct Graph(pub u64);
pub struct State(pub u64);
pub struct Tensor(pub u64);
pub struct Output {
    pub port: u32,
    pub rows: std::ops::Range<u64>,
}
pub struct Invocation {
    pub graph: Graph,
    pub inputs: Vec<(u32, Tensor)>,
    pub options: Vec<(u32, Tensor)>,
    pub positions: Vec<(u32, Vec<u64>)>,
    pub state: Vec<State>,
    pub outputs: Vec<Output>,
}
pub enum Error {
    Cancelled,
    ProviderFailure(String),
    Denied,
    MissingSet,
    IncompleteSet,
    CorruptSet,
    UnsupportedText(String),
    Rejected { index: usize },
    Unsupported { signature: String, target: String },
    Invalid,
    Closed,
    Limit,
    Unavailable,
    Uncertain,
}
pub enum Edit {
    Fork,
    Truncate(u64),
    Select {
        parents: Vec<State>,
        indices: Tensor,
    },
    Discard,
}
pub enum Fit {
    Whole,
    Splittable,
    Impossible,
}
pub struct Session {
    handle: u64,
}

impl Session {
    #[spec(
        "Query static admission for this graph and these declared port shapes. Include joint constraints and verified splits. Current free memory and tuning cannot change the answer. No synthetic invocation."
    )]
    pub async fn fits(&self, graph: &Graph, shapes: &[(u32, Vec<u64>)]) -> Result<Fit, Error> {
        sketch!(
            "Require the selected options and any data-dependent facts before promising a fit. Report Unavailable if shape alone cannot decide."
        )
    }
    #[spec(
        "Register a guest computation against current permissions. Discover optional services explicitly."
    )]
    pub async fn register(&self, program: Program) -> Result<Graph, Error> {
        sketch!(
            "Send the encoded graph to the host. Keep the returned capability scoped to this session."
        )
    }

    #[spec(
        "The inferlet chooses the algorithm, sampling rule, stopping condition and speculation bound."
    )]
    pub async fn invoke(&self, call: Invocation) -> Result<Vec<Tensor>, Error> {
        sketch!(
            "Submit only this graph call and its selected rows. Keep device results usable as inputs without a host read."
        )
    }

    #[spec(
        "Beam search, speculative acceptance and branching use the same authorized state operations."
    )]
    pub async fn edit(&self, state: State, operation: Edit) -> Result<Vec<State>, Error> {
        sketch!(
            "Ask the host to fork, truncate, select or discard. The application chooses the parents."
        )
    }
}
