//! Builds guest tensor programs and encodes them for the host.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

#[derive(Clone, Copy)]
pub struct Value(pub u32);
pub enum Stage {
    Prologue,
    Epilogue,
    Standalone,
}
/// Guest-local identifiers are resolved by the decoder.
pub enum Length {
    Fixed(u64),
    Symbol(String),
    Value(Value),
}
pub enum Dimension {
    Dense(Length),
    Named { axis: u32, length: Length },
}
pub struct Port {
    pub name: String,
    pub dtype: dtype::DType,
    pub dimensions: Vec<Dimension>,
    pub index_of: Option<u32>,
}
pub enum Effect {
    Peek(u32),
    Take(u32),
    Put(u32, Value),
    Update(u32),
}
#[spec(
    "Any textual type in a guest program must use its canonical spelling. Reject aliases even in operation attributes. The host verifies this independently.",
    "The program version defines admitted types, tags and packing. Reject unknown tags. Never serialize a Rust discriminant or treat a channel tag as a scalar."
)]
pub struct Program {
    pub version: u32,
    pub bytes: Vec<u8>,
}
pub struct Builder {
    stage: Stage,
    inputs: Vec<Port>,
    nodes: Vec<Node>,
}
struct Node {
    operation: String,
    attributes: Vec<(String, String)>,
    inputs: Vec<Value>,
    outputs: Vec<Port>,
    effects: Vec<Effect>,
}
pub struct Invalid(pub String);

impl Builder {
    #[spec(
        "Guests describe typed computations and ordered effects. Building a program cannot consume a message."
    )]
    pub fn new(stage: Stage, inputs: Vec<Port>) -> Self {
        Self {
            stage,
            inputs,
            nodes: Vec::new(),
        }
    }

    #[spec(
        "Use only the versioned guest vocabulary. Preserve casts, stage, axis references, explicit channel actions and order. A stream advance is a state update. Reject unknown names and native calls."
    )]
    pub fn apply(
        &mut self,
        op: &str,
        attributes: &[(String, String)],
        inputs: &[Value],
        outputs: &[Port],
        effects: &[Effect],
    ) -> Result<Vec<Value>, Invalid> {
        sketch!(
            "Record operands, attribute values and declared effects without touching guest resources."
        )
    }

    #[spec(
        "Encode a versioned graph with exactly the requested outputs and ordered observable effects."
    )]
    pub fn finish(self, outputs: &[Value]) -> Result<Program, Invalid> {
        sketch!(
            "Validate local references and serialize the guest interface. Preserve effect-only computations."
        )
    }
}
