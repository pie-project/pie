//! Immutable parameter identity and the requested destination for a slice.
use crate::{Layout, Slice, TensorType};
use alloc::string::String;
use spec_macros::spec;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "Name and version identify immutable values within the owning snapshot. A new physical layout cannot change them."
)]
pub struct Parameter {
    pub name: String,
    pub version: u64,
    pub tensor: TensorType,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "The slice refers to the original tensor. Its destination layout never changes the parameter identity or selects a data source."
)]
pub struct ParameterSlice {
    pub parameter: Parameter,
    pub slice: Slice,
    pub layout: Layout,
}

/// How to assemble one typed image. Slot numbering belongs to its caller.
#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "Cover each destination window exactly once. Keep original versions, group origins, segment order and repetitions. An explicit zero is a logical value. Padding is part of layout.",
    "A consumer checks rank selection and replication separately. An assembly grants no right to read a source or write storage."
)]
pub struct Assembly {
    pub tensor: TensorType,
    pub layout: Layout,
    pub pieces: alloc::vec::Vec<Piece>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Piece {
    Copy {
        source: alloc::boxed::Box<ParameterSlice>,
        destination: Slice,
    },
    Zero {
        destination: Slice,
    },
}

/// Rank-local logical coordinates, before the compiler chooses its layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Projection {
    pub tensor: TensorType,
    pub pieces: alloc::vec::Vec<Part>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Part {
    Copy {
        parameter: Parameter,
        slice: Slice,
        destination: Slice,
    },
    Zero {
        destination: Slice,
    },
}

impl Assembly {
    #[spec(
        "Match the checked logical projection in order, including duplicates and fills. Layout legality and source authorization require separate checks."
    )]
    pub fn realizes(&self, projection: &Projection) -> bool {
        self.tensor == projection.tensor
            && self.pieces.len() == projection.pieces.len()
            && self
                .pieces
                .iter()
                .zip(&projection.pieces)
                .all(|(a, p)| match (a, p) {
                    (
                        Piece::Copy {
                            source,
                            destination,
                        },
                        Part::Copy {
                            parameter,
                            slice,
                            destination: window,
                        },
                    ) => {
                        source.parameter == *parameter
                            && source.slice == *slice
                            && destination == window
                    }
                    (
                        Piece::Zero { destination },
                        Part::Zero {
                            destination: window,
                        },
                    ) => destination == window,
                    _ => false,
                })
    }
}
