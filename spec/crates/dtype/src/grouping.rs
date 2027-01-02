//! Horizontal grouping depends only on the type tree.
use crate::{DType, Group, Invalid, Offset};
use spec_macros::spec;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowUnit {
    Elements(u64),
    WholeRow,
}

impl DType {
    #[spec(
        "Smallest horizontal repeat that closes every factor group. Combine independent branches by least common multiple.",
        "Row and tensor factors need the whole row. This says nothing about other axes, edge tiles, or whether a slice can read shared factors."
    )]
    pub fn row_unit(&self) -> Result<RowUnit, Invalid> {
        use RowUnit::{Elements, WholeRow};
        self.code().validate()?;
        let Self::Grouped {
            group,
            gain,
            offset,
            ..
        } = self
        else {
            return Ok(Elements(1));
        };
        let scale = gain.row_unit()?;
        let shift = match offset {
            Offset::None => Elements(1),
            Offset::ZeroPoint(x) | Offset::Bias(x) => x.row_unit()?,
        };
        let width = match *group {
            Group::Consecutive(n) | Group::Tile(2.., n) if n > 0 => n,
            Group::Row | Group::Tensor => return Ok(WholeRow),
            _ => return Err(Invalid::Group),
        };
        let (Elements(a), Elements(b)) = (scale, shift) else {
            return Ok(WholeRow);
        };
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        (a / x)
            .checked_mul(b)
            .and_then(|n| n.checked_mul(width))
            .map(Elements)
            .ok_or(Invalid::Overflow)
    }
}
