//! Closed operation families. Values and effects are read from the typed operands.
use crate::{Axis, Graph, Value};
use dtype::DType;
use spec_macros::spec;

pub enum Map {
    Add,
    Sub,
    Mul,
    Div,
    FloorMod,
    Rem,
    Pow,
    Min,
    Max,
    Exp,
    Log,
    Neg,
    Recip,
    Abs,
    Sign,
    Sin,
    Cos,
    Sqrt,
    Rsqrt,
    Tanh,
    Erf,
    Floor,
    Sigmoid,
    Silu,
    Gelu { tanh: bool },
    Atan,
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    And,
    Or,
    Not,
    Xor,
    ShiftLeft,
    ShiftRight,
    Select,
}

#[spec(
    "Every view states its coordinate correspondence. A reshape cannot silently erase row identity or manufacture a permutation."
)]
pub enum View {
    Reshape(Vec<Axis>),
    Transpose(Vec<usize>),
    Broadcast {
        axes: Vec<Axis>,
        input_to_output: Vec<usize>,
    },
    Slice {
        axis: usize,
        start: Value,
        length: Value,
        stride: u64,
    },
}

pub enum Selection {
    All,
    Range { start: Value, end: Value },
    Indices { ids: Value, shared_axes: usize },
}

#[spec(
    "Evaluate the predicate before any lookup, including the request or page table. An excluded read has no value unless an explicit fill is supplied. A masked write leaves its destination unchanged."
)]
pub struct Access {
    pub axis: usize,
    pub selection: Selection,
    pub valid: Option<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collision {
    Reject,
    LastInOrder,
    Add,
}
pub enum Reduction {
    Sum,
    Product,
    Min,
    Max,
    ArgMax,
}
pub enum Ties {
    First,
    Last,
}
pub enum Nan {
    Exclude,
    Propagate,
    First,
    Last,
}
pub enum Distribution {
    Uniform,
    Gumbel,
    Normal,
}
pub enum Seed {
    Stream { seed: Value, stream: u32 },
    Keyed { key: Value, counter: Value },
}

#[spec(
    "Offsets are monotone, in bounds, and may describe empty segments. Excluded terms never enter the reduction. The result axis names the segments."
)]
pub struct Segments {
    pub offsets: Value,
    pub axis: Axis,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Channel {
    Peek,
    Take,
    Put,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Communication {
    Send { peer: u32, tag: u32 },
    Receive { peer: u32, tag: u32 },
    AllReduce,
    AllGather,
    ReduceScatter,
    Exchange,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Effect {
    ReadState {
        port: u32,
        version: u32,
    },
    Update {
        port: u32,
        prior: u32,
        next: u32,
    },
    Channel {
        port: u32,
        action: Channel,
    },
    Communicate {
        group: u32,
        order: u64,
        action: Communication,
    },
}

pub enum State {
    Read {
        version: u32,
        fill: Option<Value>,
    },
    Update {
        prior: u32,
        next: u32,
        value: Value,
        collision: Collision,
    },
}

#[spec(
    "A value has one producer. Validate typed operands, arity and all results. Derive reads, result axes and ordered effects from the operation. No opaque custom calls.",
    "Select reads defined operands. Merge requires exactly one defining arm per required coordinate. Guards restrict all accesses and effects before evaluation.",
    "Preserve quantized parameter groups and factors. Explicit activation calibration is a separate operand per matrix or expert. Only an explicit cast changes the declared dtype of a value.",
    "For g16_e2m1_gr_e4m3_f32_n_n weights and calibrated four-bit activations require one f32 input scale per matrix, including each expert. Unquantized 16-bit activations do not consume this scale."
)]
pub enum Op {
    Const {
        bytes: Vec<u8>,
    },
    Iota {
        axis: usize,
    },
    Map {
        function: Map,
        inputs: Vec<Value>,
    },
    Cast {
        input: Value,
        to: DType,
    },
    View {
        input: Value,
        view: View,
    },
    Concat {
        axis: usize,
        parts: Vec<Value>,
    },
    Gather {
        source: Value,
        access: Access,
        fill: Option<Value>,
    },
    Scatter {
        base: Value,
        access: Access,
        updates: Value,
        collision: Collision,
    },
    Reduce {
        input: Value,
        axes: Vec<usize>,
        segments: Option<Segments>,
        include: Option<Value>,
        function: Reduction,
        initial: Value,
        ties: Ties,
        nan: Nan,
    },
    /// The pure body receives carry and one element. Return the sequence and final carry.
    Scan {
        input: Vec<Value>,
        axis: usize,
        segments: Option<Segments>,
        initial: Vec<Value>,
        body: Box<Graph>,
    },
    /// Return values and indices. A rank threshold that keeps ties is a separate composition.
    Order {
        input: Value,
        axis: usize,
        descending: bool,
        limit: Option<Value>,
        ties: Ties,
        nan: Nan,
    },
    Contract {
        left: Value,
        right: Value,
        batch: Vec<(usize, usize)>,
        sum: Vec<(usize, usize)>,
        calibration: Option<Value>,
    },
    Random {
        distribution: Distribution,
        seed: Seed,
        logical_index: Value,
    },
    Merge {
        arms: Vec<(Value, Value)>,
    },
    State {
        port: u32,
        access: Access,
        action: State,
    },
    Channel {
        port: u32,
        action: Channel,
        message: Option<Value>,
    },
    Communicate {
        group: u32,
        order: u64,
        action: Communication,
        inputs: Vec<Value>,
    },
}

impl Op {
    pub fn effect(&self) -> Option<Effect> {
        Some(match *self {
            Self::State {
                port,
                action: State::Read { version, .. },
                ..
            } => Effect::ReadState { port, version },
            Self::State {
                port,
                action: State::Update { prior, next, .. },
                ..
            } => Effect::Update { port, prior, next },
            Self::Channel { port, action, .. } => Effect::Channel { port, action },
            Self::Communicate {
                group,
                order,
                action,
                ..
            } => Effect::Communicate {
                group,
                order,
                action,
            },
            Self::Const { .. }
            | Self::Iota { .. }
            | Self::Map { .. }
            | Self::Cast { .. }
            | Self::View { .. }
            | Self::Concat { .. }
            | Self::Gather { .. }
            | Self::Scatter { .. }
            | Self::Reduce { .. }
            | Self::Scan { .. }
            | Self::Order { .. }
            | Self::Contract { .. }
            | Self::Random { .. }
            | Self::Merge { .. } => return None,
        })
    }
}
