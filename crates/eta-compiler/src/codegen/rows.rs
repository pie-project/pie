//! The shape rules every backend's rows analysis shares (`metal::rows`,
//! `simt::rows`, `wgsl_rows`): which values are planes of rows, which
//! values lie along a plane's row, and which ops compute an element of a
//! plane from elements of their operands.

use eta_ir::artifact::{Dimension, LaunchPlanValue};
use eta_ir::op::tags;

use crate::plan::SymbolicType;

/// A value's type, by its dimensions.
pub trait Dims {
    fn dims(&self) -> &[Dimension];
}

impl Dims for SymbolicType {
    fn dims(&self) -> &[Dimension] {
        &self.dims
    }
}

impl Dims for LaunchPlanValue {
    fn dims(&self) -> &[Dimension] {
        &self.axes
    }
}

/// Where a broadcast's source, or an op's operand, lies along the row of
/// a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Along {
    /// One value a row.
    Row,
    /// One value for every row.
    One,
}

/// A value's rows and the elements of a row, where it is a plane of rows
/// more than one element wide.
#[must_use]
pub fn plane_of(dims: &[Dimension]) -> Option<(Dimension, u32)> {
    match dims[..] {
        [rows, Dimension::Static(width)] if width > 1 => Some((rows, width)),
        _ => None,
    }
}

/// Whether two row counts are one: equal, or one of them the bind's.
#[must_use]
pub fn same_rows(a: Dimension, b: Dimension) -> bool {
    a == b || matches!(a, Dimension::Symbolic(_)) || matches!(b, Dimension::Symbolic(_))
}

/// Whether `value` is a plane of the same rows and row as `of`.
#[must_use]
pub fn same_plane<T: Dims>(types: &[T], value: u32, of: u32) -> bool {
    let plane = |at: u32| types.get(at as usize).and_then(|ty| plane_of(ty.dims()));
    let (Some(a), Some(b)) = (plane(value), plane(of)) else {
        return false;
    };
    a.1 == b.1 && same_rows(a.0, b.0)
}

/// Whether `value` holds one element.
#[must_use]
pub fn single<T: Dims>(types: &[T], value: u32) -> bool {
    types.get(value as usize).is_some_and(|ty| {
        ty.dims()
            .iter()
            .all(|&dimension| dimension == Dimension::Static(1))
    })
}

/// How `source` lies along the `[rows, width]` plane `result`, where it is
/// a row's value or one: its dims, padded to two with trailing ones as a
/// broadcast aligns them, `[rows, 1]` or `[1, 1]`. A `[1, 1]` source of a
/// one-row plane is its row's.
#[must_use]
pub fn per_row<T: Dims>(types: &[T], source: u32, result: u32) -> Option<Along> {
    let source = types.get(source as usize)?.dims();
    let (rows, _) = plane_of(types.get(result as usize)?.dims())?;
    let one = Dimension::Static(1);
    let (first, last) = match *source {
        [] => (one, one),
        [first] => (first, one),
        [first, last] => (first, last),
        _ => return None,
    };
    match (first, last) {
        (first, last) if last == one && first == one && rows != one => Some(Along::One),
        (first, last) if last == one && same_rows(first, rows) => Some(Along::Row),
        _ => None,
    }
}

/// Whether `tag` computes each element of its result from the same
/// element of its operands (a single value read at its one element).
#[must_use]
pub fn is_elementwise(tag: u8) -> bool {
    matches!(
        tag,
        tags::EXP
            | tags::LOG
            | tags::RECIP
            | tags::SIN
            | tags::COS
            | tags::SQRT
            | tags::RSQRT
            | tags::NEG
            | tags::ABS
            | tags::SIGN
            | tags::CAST
            | tags::ADD
            | tags::SUB
            | tags::MUL
            | tags::DIV
            | tags::MAX_ELEM
            | tags::MIN_ELEM
            | tags::REM
            | tags::GT
            | tags::GE
            | tags::EQ
            | tags::NE
            | tags::LT
            | tags::LE
            | tags::AND
            | tags::OR
            | tags::NOT
            | tags::SELECT
    )
}
