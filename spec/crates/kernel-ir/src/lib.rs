//! Defines tile values, operations and memory effects independently of hardware.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub use dtype::DType;
use std::ops::Range;
use tensor::Layout;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Value(pub u32);

pub struct Tile {
    pub element: DType,
    pub axes: Vec<u32>,
}
pub struct Field {
    pub byte: u64,
    pub first_bit: u8,
    pub width_bits: u8,
}

#[spec(
    "A slice maps coordinate i through its parent at origin + i, even for row-dependent permutations."
)]
pub enum Address {
    Layout(Layout),
    /// A logical index may select a different permutation on each row.
    Lookup {
        shape: Vec<u64>,
        fields: Vec<Field>,
    },
    Slice {
        parent: Box<Address>,
        origin: Vec<u64>,
    },
    Permute {
        parent: Box<Address>,
        axes: Vec<usize>,
    },
}

impl Address {
    #[spec(
        "Resolve a logical coordinate to a storage field. Check the width of the actual access too."
    )]
    pub fn field(&self, coordinate: &[u64]) -> Option<Field> {
        sketch!("Compose maps from the original view. Decline inaccessible representations.")
    }
}

pub enum Rights {
    Read,
    Write,
    ReadWrite,
    Atomic,
}
pub struct View {
    pub element: DType,
    pub shape: Vec<u64>,
    pub binding: u32,
    pub bytes: Range<u64>,
    pub address: Address,
    pub rights: Rights,
}
pub enum Fold {
    Sum,
    Max,
    Min,
    Product,
}
pub enum Binary {
    Add,
    Multiply,
    Divide,
    Less,
    Select { mask: Value },
}

#[spec(
    "A tile is immutable. Disabled loads read nothing and use the fill. Disabled writes touch nothing."
)]
pub enum Op {
    Constant(Vec<u8>),
    Instance {
        axis: usize,
    },
    Coordinate {
        axis: usize,
    },
    Index {
        input: Value,
        coordinates: Vec<Value>,
    },
    Load {
        view: u32,
        at: Vec<Value>,
        mask: Value,
        fill: Value,
    },
    Store {
        view: u32,
        at: Vec<Value>,
        mask: Value,
        value: Value,
    },
    Atomic {
        view: u32,
        at: Vec<Value>,
        value: Value,
        operation: Fold,
        mask: Value,
    },
    Binary(Binary, Value, Value),
    Exp(Value),
    Cast {
        value: Value,
        to: DType,
        rounding: String,
    },
    Reduce {
        input: Value,
        axis: usize,
        op: Fold,
    },
    Scan {
        input: Value,
        axis: usize,
        op: Fold,
    },
    Dot {
        lhs: Value,
        rhs: Value,
        accumulator: DType,
    },
    Branch {
        condition: Value,
        yes: Block,
        no: Block,
    },
    Loop {
        count: Value,
        initial: Vec<Value>,
        body: Block,
    },
}

pub struct Block {
    pub arguments: Vec<Value>,
    pub operations: Vec<(Op, Vec<Value>)>,
    pub yields: Vec<Value>,
}

pub struct Kernel {
    pub grid: Vec<u64>,
    pub views: Vec<View>,
    pub values: Vec<Tile>,
    pub body: Block,
}

pub struct Invalid(pub String);

impl Kernel {
    #[spec(
        "Every logical program instance has semantics before a target, thread or warp is chosen."
    )]
    #[ensures(
        "Reject undefined values, invalid masks and unaccounted memory conflicts, including writes to separate fields in one word."
    )]
    pub fn check(&self) -> Result<(), Invalid> {
        sketch! { r#"
            Check scalar, boolean mask and fixed tile shapes, branch results and loop-carried values.
            Verify bounds, field conflicts and explicit effects, including word-wide packed writes.
            Count logical elements once per instance. A broadcast can create new elements.
        "# }
    }
}
