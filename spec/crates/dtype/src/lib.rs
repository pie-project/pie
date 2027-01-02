//! Canonical scalar and grouped value types. No files, buffers or parameter identity.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
use alloc::{boxed::Box, vec::Vec};
use spec_macros::spec;
mod grammar;
mod grouping;
pub use grouping::RowUnit;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[spec(
    "Integer widths are 1 through 64 bits. Signed integers have the two's complement value range. Bool occupies one byte and admits only zero and one.",
    "The E formats follow OCP MX 1.0. Equal widths do not imply equal values."
)]
pub enum Scalar {
    Bool,
    /// Signed ternary values −1, 0 and +1. The radix is three.
    T3,
    Unsigned(u8),
    Signed(u8),
    F16,
    BF16,
    F32,
    F64,
    E2M1,
    E2M3,
    E3M2,
    E4M3,
    E5M2,
    E8M0,
}

impl Scalar {
    fn validate(self) -> Result<(), Invalid> {
        match self {
            Self::Unsigned(n) | Self::Signed(n) if !(1..=64).contains(&n) => Err(Invalid::Width),
            _ => Ok(()),
        }
    }

    #[spec(
        "Return a fixed width when one exists. T3 has no fixed width. Unsigned(3) occupies three bits and admits 0 through 7."
    )]
    pub fn bits(self) -> Result<u8, Invalid> {
        self.validate()?;
        match self {
            Self::T3 => Err(Invalid::NoFixedWidth),
            Self::Unsigned(n) | Self::Signed(n) => Ok(n),
            Self::E2M1 => Ok(4),
            Self::E2M3 | Self::E3M2 => Ok(6),
            Self::Bool | Self::E4M3 | Self::E5M2 | Self::E8M0 => Ok(8),
            Self::BF16 | Self::F16 => Ok(16),
            Self::F32 => Ok(32),
            Self::F64 => Ok(64),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "The structure follows the canonical type algebra. Source aliases, packing and kernel selection never participate in dtype identity.",
    "Text input accepts only the exact canonical term. Display, to_string and serialized type names emit that term alone.",
    "Only debug diagnostics may append a verified alias. Keep labels outside the type, its hash, cache keys and kernel selection.",
    "Each position has one code. Its gain and optional offset share the factor coordinate and each has its own recursive type.",
    "None means code × gain. Bias means code × gain + bias. ZeroPoint means (code − zero) × gain. Evaluation precision belongs to the operation."
)]
pub enum DType {
    Scalar(Scalar),
    Grouped {
        codes: Scalar,
        group: Group,
        gain: Box<DType>,
        offset: Offset,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Offset {
    None,
    Bias(Box<DType>),
    ZeroPoint(Box<DType>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Group {
    Consecutive(u64),
    Tile(u64, u64),
    Row,
    Tensor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Factor {
    Gain,
    Bias,
    ZeroPoint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Invalid {
    Syntax,
    Width,
    NoFixedWidth,
    Group,
    Overflow,
}

impl Group {
    #[spec(
        "Compute the factor shape on the full parent. Consecutive groups divide the last axis exactly. Tiles keep partial edge tiles.",
        "Factor indices use floor division on grouped axes. Row drops the last axis. Tensor always selects the scalar, even for an empty code plane."
    )]
    pub fn factor_shape(self, shape: &[u64]) -> Result<Vec<u64>, Invalid> {
        let mut factors = shape.to_vec();
        match (self, factors.as_mut_slice()) {
            (Self::Consecutive(n), [.., k]) if n > 0 && k.is_multiple_of(n) => *k /= n,
            (Self::Tile(r, c), [.., h, w]) if r >= 2 && c > 0 => {
                *h = h.div_ceil(r);
                *w = w.div_ceil(c);
            }
            (Self::Row, [.., _]) => {
                factors.pop();
            }
            (Self::Tensor, _) => factors.clear(),
            _ => return Err(Invalid::Group),
        }
        Ok(factors)
    }
}

impl DType {
    #[spec(
        "Only ungrouped types are scalars. Query the code separately for grouped values. A ternary code has no fixed bit width."
    )]
    pub fn scalar(&self) -> Option<Scalar> {
        match self {
            Self::Scalar(value) => Some(*value),
            Self::Grouped { .. } => None,
        }
    }

    pub fn code(&self) -> Scalar {
        match self {
            Self::Scalar(value) => *value,
            Self::Grouped { codes, .. } => *codes,
        }
    }

    pub fn validate_shape(&self, shape: &[u64]) -> Result<(), Invalid> {
        self.code().validate()?;
        if let Self::Grouped {
            group,
            gain,
            offset,
            ..
        } = self
        {
            let factors = group.factor_shape(shape)?;
            gain.validate_shape(&factors)?;
            if let Offset::Bias(other) | Offset::ZeroPoint(other) = offset {
                other.validate_shape(&factors)?;
            }
        }
        Ok(())
    }
}
