//! Values are finite expressions. Layout belongs to the stored image and
//! placement to its destination. Neither decides which values to compute.
use crate::Error;
use dtype::DType;
use spec_macros::spec;
use tensor::{Layout, Slice, TensorType, parameter::ParameterSlice};

/// A helper for authoring views. A caller projects each axis exactly once.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Partition {
    pub rank: u32,
    pub world: u32,
}

impl Partition {
    #[spec(
        "Ranks in each consecutive replica group read the same share. Require equal whole shares."
    )]
    pub fn share(self, length: u64, replicas: u32) -> Result<std::ops::Range<u64>, Error> {
        if self.rank >= self.world || replicas == 0 || !self.world.is_multiple_of(replicas) {
            return Err(Error::InvalidContract("rank or replication".into()));
        }
        let parts = u64::from(self.world / replicas);
        if !length.is_multiple_of(parts) {
            return Err(Error::InvalidContract("uneven partition".into()));
        }
        let width = length / parts;
        let start = u64::from(self.rank / replicas) * width;
        Ok(start..start + width)
    }

    #[spec(
        "Cyclic expert placement keeps repetitions and wraps at the bank boundary. Use the expert rank independently of head partitioning."
    )]
    pub fn expert(self, experts: u64, slots: u64, slot: u64) -> Result<u64, Error> {
        if self.rank >= self.world || experts == 0 || slot >= slots {
            return Err(Error::InvalidContract("expert slot".into()));
        }
        let index = u128::from(self.rank) * u128::from(slots) + u128::from(slot);
        Ok((index % u128::from(experts)) as u64)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "Each name denotes one typed value. Private definitions and public outputs share an acyclic namespace. Out references a value, never an address. Reject cycles, duplicate names and missing definitions even in unused branches.",
    "Expand indexed families in declared order. Check every instance and any exceptions. A request can contain only the layer, expert or replacement set needed now."
)]
pub struct Contract {
    pub definitions: Vec<Definition>,
    pub outputs: Vec<Output>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definition {
    pub name: String,
    pub tensor: TensorType,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "Each named output is an independent obligation. Repeating a value in another window does not authorize aliasing. Check the complete required set against the consumer before allocation."
)]
pub struct Output {
    pub definition: Definition,
    pub layout: Layout,
    pub placement: Placement,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    pub rank: u32,
    pub destination: DestinationKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[spec(
    "Free leaves arena order to the planner. Fixed retains a particular slot, offset and live address across refits. Window targets a caller-owned range. Stream delivers a complete output to a bounded sink in sequence order.",
    "A tied view needs an explicit backing output and compatible layout, contents and lifetime. It contributes a public name without an extra write."
)]
pub enum DestinationKind {
    Free,
    Fixed { slot: u64, offset: u64 },
    Window { slot: u64, offset: u64, bytes: u64 },
    Stream { sink: u64, sequence: u64 },
    Alias { output: String, region: Slice },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unary {
    Reciprocal,
    Rsqrt,
    Sqrt,
    Square,
    Sigmoid,
    NegLog,
    AtLeast(u32),
    Remainder(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "Require static shapes, exact keys, explicit bounds and known indices. Indexed lists every member. Assemble gives one expression per destination box. Logical zeros and typed literal bytes are values. Check the exact literal size, encoding and padding. Check unary domains, including reciprocal, logarithm and nonzero integer modulus, before use. Physical padding never supplies a missing value.",
    "Retain segment boundaries and original coordinates through every view. Project Q, K and V with their own replica rules before joining. Refuse an undifferentiated split of a known composite axis. A View already specifies its original version and box.",
    "Preserve the complete encoding including the association of each code with its gain, bias or zero point. A standalone group must be whole. A partial view retains the parent grid and phase through its last consumer or fails.",
    "Coordinate changes act on whole groups or ungrouped axes. Reshape never reinterprets bits. Format readers admit raw bytes. Lower word-level permutations as checked whole-group moves.",
    "Only conversion may derive new numbers. Attach requires proof that the planes already belong to this encoding and grid. It cannot retag a canonical value or invent an association. Cast names its precision, rounding and quantization rule. Sum retains reduced axes at extent one and accumulates in f32. Apply names a declared operation with ordered operands, including broadcast scale, bias and multi-plane decoding."
)]
pub enum Expr {
    Src(String),
    Indexed {
        names: Vec<String>,
        axis: usize,
    },
    Out(String),
    View(Box<ParameterSlice>),
    Assemble(Vec<(Slice, Expr)>),
    Zero(TensorType),
    Constant {
        tensor: TensorType,
        bytes: Vec<u8>,
    },
    Slice {
        input: Box<Expr>,
        region: Slice,
    },
    Select {
        input: Box<Expr>,
        axis: usize,
        index: u64,
    },
    Stride {
        input: Box<Expr>,
        axis: usize,
        start: u64,
        count: u64,
        step: u64,
    },
    Gather {
        input: Box<Expr>,
        axis: usize,
        indices: Vec<u64>,
    },
    Permute {
        input: Box<Expr>,
        axes: Vec<usize>,
    },
    Concat {
        axis: usize,
        parts: Vec<Expr>,
    },
    Reshape {
        input: Box<Expr>,
        shape: Vec<u64>,
    },
    Attach {
        codes: Box<Expr>,
        gain: Box<Expr>,
        offset: Option<Box<Expr>>,
        element: DType,
    },
    Cast {
        input: Box<Expr>,
        element: DType,
        rule: String,
    },
    Unary {
        input: Box<Expr>,
        op: Unary,
    },
    Sum {
        input: Box<Expr>,
        axes: Vec<usize>,
    },
    Apply {
        rule: String,
        inputs: Vec<Expr>,
        output: TensorType,
    },
}

impl Contract {
    /// A syntactic gate. Typing must still reject a changed encoding or factor grid.
    pub fn check_preservation(&self) -> Result<(), Error> {
        self.definitions
            .iter()
            .chain(self.outputs.iter().map(|o| &o.definition))
            .try_for_each(|d| d.value.check_preservation())
    }
}

impl Expr {
    fn check_preservation(&self) -> Result<(), Error> {
        match self {
            Self::Cast { .. } | Self::Unary { .. } | Self::Sum { .. } | Self::Apply { .. } => Err(
                Error::InvalidContract("explicit conversion required".into()),
            ),
            Self::Assemble(pieces) => pieces.iter().try_for_each(|(_, e)| e.check_preservation()),
            Self::Concat { parts, .. } => parts.iter().try_for_each(Self::check_preservation),
            Self::Attach {
                codes,
                gain,
                offset,
                ..
            } => {
                codes.check_preservation()?;
                gain.check_preservation()?;
                offset.iter().try_for_each(|e| e.check_preservation())
            }
            Self::Slice { input, .. }
            | Self::Select { input, .. }
            | Self::Stride { input, .. }
            | Self::Gather { input, .. }
            | Self::Permute { input, .. }
            | Self::Reshape { input, .. } => input.check_preservation(),
            Self::Src(_)
            | Self::Indexed { .. }
            | Self::Out(_)
            | Self::View(_)
            | Self::Zero(_)
            | Self::Constant { .. } => Ok(()),
        }
    }
}
