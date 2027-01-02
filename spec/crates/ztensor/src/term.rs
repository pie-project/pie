//! The file version controls the admitted subset of the shared type grammar.
use crate::{Error, Layout};
use dtype::{DType, Factor, Group, Offset, Scalar};
use spec_macros::spec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    Standard(DType),
    Extension(String),
}

const MAX_GROUPS: u8 = 8;

impl Type {
    #[spec(
        "Use the canonical parser with the v5 depth bound on both branches. A versioned type requires an explicit layout. An alias never names a standard term."
    )]
    pub fn parse(text: &str, layout: Option<&Layout>) -> Result<Self, Error> {
        let ty = if versioned_id(text) {
            Self::Extension(text.into())
        } else {
            Self::Standard(
                DType::parse_bounded(text, MAX_GROUPS)
                    .map_err(|_| Error::InvalidTerm(text.into()))?,
            )
        };
        ty.validate(layout)?;
        Ok(ty)
    }

    #[spec(
        "Validate programmatically constructed types before use or publication. Adding a scalar to dtype never grants it a v5 spelling."
    )]
    pub fn validate(&self, layout: Option<&Layout>) -> Result<(), Error> {
        match self {
            Self::Standard(t) if admitted(t, MAX_GROUPS) => Ok(()),
            Self::Standard(_) => Err(Error::InvalidTerm("outside the v5 type grammar".into())),
            Self::Extension(id) if versioned_id(id) && layout.is_some() => Ok(()),
            Self::Extension(id) => Err(Error::InvalidTerm(id.clone())),
        }
    }

    pub fn spelling(&self, layout: Option<&Layout>) -> Result<String, Error> {
        self.validate(layout)?;
        Ok(match self {
            Self::Standard(t) => t.to_string(),
            Self::Extension(id) => id.clone(),
        })
    }
}

pub(crate) fn v5_leaf(leaf: Scalar) -> bool {
    use Scalar::*;
    matches!(
        leaf,
        Unsigned(1..=64)
            | Signed(1..=64)
            | T3
            | Bool
            | F16
            | BF16
            | F32
            | F64
            | E2M1
            | E2M3
            | E3M2
            | E4M3
            | E5M2
            | E8M0
    )
}

fn admitted(t: &DType, remaining: u8) -> bool {
    match t {
        DType::Scalar(s) => v5_leaf(*s),
        DType::Grouped {
            group,
            codes,
            gain,
            offset,
        } => {
            remaining > 0
                && matches!(
                    group,
                    Group::Consecutive(1..) | Group::Tile(2.., 1..) | Group::Row | Group::Tensor
                )
                && v5_leaf(*codes)
                && admitted(gain, remaining - 1)
                && match offset {
                    Offset::None => true,
                    Offset::Bias(t) | Offset::ZeroPoint(t) => admitted(t, remaining - 1),
                }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "A path selects a factor subtree from the root. Its array holds the leaf or the group's codes. An empty path selects the original codes."
)]
pub enum Role {
    Values(Vec<Factor>),
    RowPointers,
    Columns,
}

#[spec(
    "Match the entire versioned ID. The zt. namespace belongs to the standard. Syntax alone does not mean support."
)]
pub fn versioned_id(text: &str) -> bool {
    let Some((name, version)) = text.split_once('/') else {
        return false;
    };
    text.len() <= 128
        && name.contains('.')
        && name.split('.').all(|part| {
            part.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                && part
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-".contains(&b))
        })
        && !version.is_empty()
        && !version.starts_with('0')
        && version.bytes().all(|b| b.is_ascii_digit())
}
