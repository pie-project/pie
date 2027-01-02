//! One tensor language before and after specialization. See the [guide](../README.md).
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

mod axis;
pub mod library;
mod operation;
pub use axis::*;
pub use operation::*;

use dtype::DType;
use spec_macros::{sketch, spec};
use tensor::parameter::Parameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Value(pub u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rounding {
    Exact,
    NearestEven,
    TowardZero,
    Floor,
    Ceil,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Overflow {
    Reject,
    Wrap,
    Saturate,
    Ieee,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Arithmetic {
    Ordered,
    Reassociate {
        absolute_error: f64,
        relative_error: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
#[spec(
    "An error allowance cannot change an index, guard, owner or effect. Preserve all declared rounding points. Require finite nonnegative tolerances."
)]
pub struct Numerics {
    pub compute: DType,
    pub accumulator: Option<DType>,
    pub rounding: Rounding,
    pub overflow: Overflow,
    pub arithmetic: Arithmetic,
}

pub struct Operation {
    pub op: Op,
    pub active_rows: Option<Value>,
    pub results: Vec<Value>,
    /// Additional ordering, including writes or sends without tensor users.
    pub predecessors: Vec<u32>,
    pub numerics: Option<Numerics>,
}

pub enum Port {
    State {
        elements: TensorType,
        writable: bool,
    },
    Channel {
        message: TensorType,
        allowed: Vec<Channel>,
    },
    Group {
        id: u32,
    },
}

/// Required at model opening, even when some batches skip its reads.
pub struct ParameterInput {
    pub value: Value,
    pub parameter: Parameter,
}

pub struct Definition {
    pub axes: Axes,
    pub inputs: Vec<Value>,
    pub parameters: Vec<ParameterInput>,
    pub ports: Vec<Port>,
    pub values: Vec<TensorType>,
    pub operations: Vec<Operation>,
    pub outputs: Vec<Value>,
}

pub struct Graph(Definition);

impl Graph {
    #[spec(
        "Check both source and rank graphs with the same rules. A well-typed graph confers no access. Reject undefined uses, cyclic sizes, invalid ports and hidden effects.",
        "Each enabled use must have one producer. Check guards before optional request inputs, indices and writes. Preserve row identity through views. A dense axis cannot stand in for a named one without a proved correspondence.",
        "Derive the footprint of each read from its range, offsets, masks and indices. When unknown assume the full source. Unknown permissions require refusal. Keep visibility, position, address, state changes and observation independent.",
        "Order conflicting effects even without results. Only put carries a message. Peek observes the current head, take consumes it. An explicit state update advances a stream. Random itself is pure.",
        "Scan resets at segment boundaries and its body uses only the inputs and carry. Reject recursive calls or an impure body. Declare reduction identity, empty behavior, tie order and any allowed reassociation."
    )]
    pub fn check(source: Definition) -> Result<Self, Invalid> {
        sketch! { r#"
            Match each Op variant explicitly. Visit active_rows and all input references, including masks, sizes, indices and segment offsets. Check a Scan body in its own scope.
            Check results as definitions and predecessors as ordering edges. Neither is an input operand.
            Derive each operation's types and accesses, then check ordered versions and branch coverage.
            Check numerical rules and leave data-dependent checks at their first safe use.
        "# }
    }

    pub fn definition(&self) -> &Definition {
        &self.0
    }
}

/// A claim about two graphs. Neither a command position nor a storage assumption belongs here.
pub struct Derivation {
    pub original: Vec<u32>,
    pub specialized: Vec<u32>,
    pub rule: Rule,
    pub conditions: Vec<Condition>,
    pub produced: Vec<(Value, Value)>,
    /// Original and specialized operation ordinals, including effect-only nodes.
    pub effects: Vec<(u32, u32)>,
}

pub enum Rule {
    Identity,
    Bind,
    Restrict,
    Pack,
    Project,
    Exchange,
}
pub enum Condition {
    Enabled(Value),
    Length(AxisId, u64),
    SameCoordinates(AxisId, AxisId),
    Partition(Vec<Value>),
}
