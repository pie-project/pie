//! Evaluates one call at a time for independent tests of results and effects.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

pub mod attention;
use spec_macros::{sketch, spec};

use tensor::TensorType;
use tensor_ir::{Effect, Graph, Value};

pub struct Data {
    pub ty: TensorType,
    pub bytes: Vec<u8>,
}
pub struct Inputs {
    pub values: Vec<(Value, Data)>,
    pub prior: Vec<Data>,
    pub messages: Vec<Data>,
    pub random: Vec<u64>,
}
pub struct Event {
    pub operation: u32,
    pub effect: Effect,
    pub payload: Vec<Data>,
}
pub struct Expected {
    /// Operation, source and coordinates actually read, in order.
    pub reads: Vec<(u32, Value, Vec<u64>)>,
    pub outputs: Vec<(Value, Data)>,
    pub effects: Vec<Event>,
}

#[spec(
    "Evaluate one isolated call with independent CPU arithmetic, indexing and state transitions."
)]
pub fn evaluate(graph: &Graph, inputs: Inputs) -> Result<Expected, String> {
    sketch! { r#"
        Visit enabled operations in graph order using the supplied inputs and prior state.
        Interpret codes and factors directly. Honor casts, rounding, index types and overflow.
        Evaluate access predicates before any lookup. Trace every active coordinate. Respect segments, empty reductions, visible scores and observation filters separately. Record effects even when a call returns no values. Never call production kernels or packing code.
    "# }
}
