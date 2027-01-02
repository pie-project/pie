//! Exact canonical names. Wire formats may bound depth and restrict the vocabulary.
use crate::{DType, Group, Invalid, Offset, Scalar};
use alloc::boxed::Box;
use core::{fmt, str::FromStr};
use spec_macros::spec;

fn positive(text: &str) -> Option<u64> {
    if text.starts_with('0') || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

impl FromStr for Scalar {
    type Err = Invalid;

    fn from_str(text: &str) -> Result<Self, Invalid> {
        let width = |digits: &str| {
            positive(digits)
                .filter(|&n| n <= 64)
                .map(|n| n as u8)
                .ok_or(Invalid::Width)
        };
        Ok(match text {
            "t3" => Self::T3,
            "bool" => Self::Bool,
            "f16" => Self::F16,
            "bf16" => Self::BF16,
            "f32" => Self::F32,
            "f64" => Self::F64,
            "e2m1" => Self::E2M1,
            "e2m3" => Self::E2M3,
            "e3m2" => Self::E3M2,
            "e4m3" => Self::E4M3,
            "e5m2" => Self::E5M2,
            "e8m0" => Self::E8M0,
            s if s.starts_with('u') => Self::Unsigned(width(&s[1..])?),
            s if s.starts_with('i') => Self::Signed(width(&s[1..])?),
            _ => return Err(Invalid::Syntax),
        })
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unsigned(n) => return write!(f, "u{n}"),
            Self::Signed(n) => return write!(f, "i{n}"),
            Self::T3 => "t3",
            Self::Bool => "bool",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::E2M1 => "e2m1",
            Self::E2M3 => "e2m3",
            Self::E3M2 => "e3m2",
            Self::E4M3 => "e4m3",
            Self::E5M2 => "e5m2",
            Self::E8M0 => "e8m0",
        })
    }
}

impl FromStr for DType {
    type Err = Invalid;
    fn from_str(text: &str) -> Result<Self, Invalid> {
        Self::parse_bounded(text, u8::MAX)
    }
}

impl DType {
    #[spec(
        "Consume the entire canonical term. Bound recursion before descending into either factor. Reject aliases, whitespace, case variants, layout suffixes and debug annotations."
    )]
    pub fn parse_bounded(text: &str, max_groups: u8) -> Result<Self, Invalid> {
        let mut tokens = text.split('_');
        Self::read(&mut tokens, max_groups)
            .filter(|_| tokens.next().is_none())
            .ok_or(Invalid::Syntax)
    }

    fn read(tokens: &mut core::str::Split<'_, char>, remaining: u8) -> Option<Self> {
        let token = tokens.next()?;
        let Some(group) = token.strip_prefix('g') else {
            return Some(Self::Scalar(token.parse().ok()?));
        };
        let next = remaining.checked_sub(1)?;
        let group = match group {
            "r" => Group::Row,
            "t" => Group::Tensor,
            s => match s.split_once('x') {
                Some((h, w)) => Group::Tile(positive(h).filter(|&n| n >= 2)?, positive(w)?),
                None => Group::Consecutive(positive(s)?),
            },
        };
        let codes = tokens.next()?.parse().ok()?;
        let gain = Box::new(Self::read(tokens, next)?);
        let offset = match tokens.next()? {
            "n" => Offset::None,
            "b" => Offset::Bias(Box::new(Self::read(tokens, next)?)),
            "z" => Offset::ZeroPoint(Box::new(Self::read(tokens, next)?)),
            _ => return None,
        };
        Some(Self::Grouped {
            group,
            codes,
            gain,
            offset,
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(leaf) => leaf.fmt(f),
            Self::Grouped {
                group,
                codes,
                gain,
                offset,
            } => {
                match group {
                    Group::Row => f.write_str("gr")?,
                    Group::Tensor => f.write_str("gt")?,
                    Group::Consecutive(n) => write!(f, "g{n}")?,
                    Group::Tile(h, w) => write!(f, "g{h}x{w}")?,
                }
                write!(f, "_{codes}_{gain}_")?;
                match offset {
                    Offset::None => f.write_str("n"),
                    Offset::Bias(t) => write!(f, "b_{t}"),
                    Offset::ZeroPoint(t) => write!(f, "z_{t}"),
                }
            }
        }
    }
}
