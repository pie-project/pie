//! Registration describes alternatives. A match gives no permission to run code.
use crate::Error;
use program::{Entry, Kernel};
use spec_macros::{sketch, spec};
use target::Target;
use tensor::{Layout, TensorType};
use tensor_ir::{Graph, Numerics, Value};

pub struct Pattern {
    pub fragment: Graph,
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
}

pub struct Match<'a> {
    /// Only the matched operations, with boundary values as inputs and every live result as output.
    pub fragment: &'a Graph,
    pub values: &'a [(Value, TensorType, Option<Layout>)],
    pub required_outputs: &'a [Value],
    pub installed: &'a [Entry],
}

pub struct Candidate {
    /// One proposal can contain several calls to the same body.
    pub kernels: Vec<Kernel>,
    pub fragment: command::CommandGraph,
    pub preserved: Vec<Value>,
    pub numerics: Vec<Numerics>,
}

#[spec(
    "Offer zero or more alternatives for the same match. Empty means decline. The compiler independently checks each fragment. Never require measurements from a package or let a package grant itself rights. Errors carry a reason. No live pointers enter a match. Requirements belong to each implementation. An unproved condition excludes that candidate. A narrower proven scope cannot authorize another shape."
)]
pub trait Lowering: Send + Sync {
    fn propose(&self, call: &Match<'_>, target: &Target) -> Result<Vec<Candidate>, Error>;
}

#[derive(Default)]
pub struct Registry {
    entries: Vec<(Pattern, Box<dyn Lowering>)>,
}

impl Registry {
    #[spec(
        "The application selects extensions before loading. An empty external kernel directory always works."
    )]
    pub fn builtins() -> Self {
        sketch!("Install trusted built-ins for this compiler. Never discover packages here.")
    }

    #[spec(
        "Add alternatives without replacing earlier choices. Freeze the registry as a compiler input. No driver queries, timing, random choices or mutable global state."
    )]
    #[requires(
        "External packages stay disabled unless the application isolates them and enforces their declared accesses. Model loading grants no such authority."
    )]
    pub fn register(&mut self, pattern: Pattern, lowering: Box<dyn Lowering>) -> Result<(), Error> {
        sketch! { r#"
            Check the typed pattern, including live intermediate results of a fusion.
            Accept translated pattern_def and configure declarations through the same interface. Project only allowed target fields to external code. Never substitute a default GPU or expose unverified peer access.
            A hand-written CUDA body can bypass kernel IR. Require an independently authorized revision and enforceable bounds before accepting it. A file, signature match or guest registration cannot confer trust.
        "# }
    }
}
