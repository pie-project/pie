use core::fmt;

use dtype::Dtype;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Unsupported {
        op: &'static str,
    },

    DtypeUnsupported {
        op: &'static str,
        dtype: Dtype,
    },

    Backend {
        op: &'static str,
        detail: String,
    },

    /// A scratch slab request exceeded the pre-laid workspace (`Fault::Unplaced`),
    /// allowing callers like expanded MLA to fall back cleanly without string matching.
    Unplaced {
        op: &'static str,
        detail: String,
    },
}

impl Error {
    #[must_use]
    pub const fn is_unplaced(&self) -> bool {
        matches!(self, Self::Unplaced { .. })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { op } => write!(f, "this backend has no `{op}`"),
            Self::DtypeUnsupported { op, dtype } => {
                write!(f, "`{op}` has no {dtype:?} kernel")
            }
            Self::Backend { op, detail } | Self::Unplaced { op, detail } => {
                write!(f, "`{op}` would not enqueue: {detail}")
            }
        }
    }
}

impl std::error::Error for Error {}
