//! What a launch binds of each value it reads or writes, worked out once for
//! every engine: its rows in the launch's window, where a kernel steps to
//! them, the bytes they are, and what a copied window holds instead. Which
//! buffer a value lies in is the engine's to say.

use poem_ir::{Def, Dim, Dtype, GeomKind, Operation, RowAxis, RuntimeInput, Ty};
use poem_ir::{ValueDecl, ValueId};

use super::clips::ClipStarts;
use super::pieces::{Limits, Piece, Steps};
use super::reach::{Readouts, Rows};
use super::window::Window;

/// The values of a launch, and the window it runs over.
#[derive(Debug, Clone, Copy)]
pub struct Operands<'a> {
    pub values: &'a [ValueDecl],
    pub laid: &'a Rows,
    pub window: &'a Window,
    pub read_out: Readouts<'a>,
    pub clips: &'a ClipStarts,
    /// The rows in hand, where the launch is cut into several by them.
    pub piece: Option<&'a Piece>,
}

/// What a copied window's launch reads in a value's place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copied {
    /// The value as it lies in the fire.
    Whole,
    /// The copy's own table of this kind, where it carries one.
    Table(GeomKind),
    /// The column its rows were gathered into.
    Column,
}

/// Some rows of a value: the bytes before them, their own, and how many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    pub skip: u64,
    pub bytes: u64,
    pub rows: u32,
}

impl Extent {
    /// Rows `first` on, `keep` of them, of a value of `rows` by `width`;
    /// `None` where they are all of it.
    ///
    /// # Errors
    ///
    /// Where `dtype` has no element size, so no row to step by.
    pub fn of(
        (rows, width, dtype): (u32, u32, Dtype),
        (first, keep): (u32, u32),
    ) -> Result<Option<Extent>, String> {
        if first == 0 && keep >= rows {
            return Ok(None);
        }
        let element = poem_compiler::arena::elem_bytes(dtype).ok_or_else(|| {
            format!("a {dtype:?} rectangle has no element size and so no row to step by")
        })?;
        let row = u64::from(width) * element;
        let rows = keep.min(rows.saturating_sub(first));
        Ok(Some(Extent {
            skip: u64::from(first) * row,
            bytes: u64::from(rows) * row,
            rows,
        }))
    }
}

impl Operands<'_> {
    fn decl(&self, id: ValueId) -> Option<&ValueDecl> {
        self.values.get(id.0 as usize)
    }

    /// The first row of value `id` the launch reaches, and how many; `None`
    /// where it reads the value whole ([`Rows::cut`]).
    #[must_use]
    pub fn span(&self, id: ValueId) -> Option<(u32, u32)> {
        let span = (self.laid).cut(self.values, id, self.window, self.read_out, self.clips)?;
        Some(self.piece.map_or(span, |piece| piece.of(id, span)))
    }

    /// For a kernel that is bound value `id` whole, of `rows` rows, and steps
    /// to the window's itself: the first of them, and how many. The mask and
    /// a page table's indices are read by what their entries say, from 0.
    #[must_use]
    pub fn stepped(&self, id: ValueId, rows: u32) -> (u32, u32) {
        let read_whole = matches!(
            self.decl(id).map(|decl| &decl.def),
            Some(Def::Input(
                RuntimeInput::Mask
                    | RuntimeInput::Geometry {
                        kind: GeomKind::Indices,
                        ..
                    }
            ))
        );
        match self.span(id) {
            Some((first, keep)) if !read_whole => (first, keep.min(rows.saturating_sub(first))),
            _ => (0, rows),
        }
    }

    /// What a copied window's launch reads in value `id`'s place. A row's
    /// mask says where its own columns lie, in a copy as in the fire.
    #[must_use]
    pub fn copied(&self, id: ValueId) -> Copied {
        match self.decl(id) {
            Some(ValueDecl {
                def: Def::Input(RuntimeInput::Mask),
                ..
            }) => Copied::Whole,
            Some(ValueDecl {
                def: Def::Input(RuntimeInput::Geometry { kind }),
                ..
            }) => Copied::Table(*kind),
            Some(ValueDecl {
                ty: Ty::Tensor { shape, .. },
                ..
            }) if shape.first() == Some(&Dim::Tokens) => Copied::Column,
            _ => Copied::Whole,
        }
    }

    /// The row the table `segments` counts `rows`' first at
    /// ([`Rows::segments_base`]).
    ///
    /// # Errors
    ///
    /// As [`Rows::segments_base`].
    pub fn segments_base(&self, segments: ValueId, rows: ValueId) -> Result<u32, String> {
        let asked = (segments, rows);
        (self.laid).segments_base(self.values, asked, self.window, self.read_out, self.clips)
    }

    /// The row `grid` counts `rows`' first at ([`Rows::grid_base`]).
    ///
    /// # Errors
    ///
    /// As [`Rows::grid_base`].
    pub fn grid_base(&self, grid: ValueId, rows: ValueId) -> Result<u32, String> {
        (self.laid).grid_base(self.values, (grid, rows), self.window, self.clips)
    }

    /// Whether value `id` lies by voxel rows, the one axis whose rows may
    /// pass what a device launches at once.
    fn voxel_rowed(&self, id: ValueId) -> bool {
        matches!(self.decl(id).map(|decl| &decl.ty), Some(Ty::Tensor { shape, .. })
            if matches!(shape.first(), Some(Dim::Voxels | Dim::VoxelsScaled(..))))
    }

    /// Whether a value of `op` holds more voxel rows, in this window or at
    /// the most the load lays (`room`), than an axis launches groups.
    pub fn past_an_axis(
        &self,
        op: &impl poem_ir::Operands,
        room: impl Fn(ValueId) -> u32,
        limits: Limits,
    ) -> bool {
        let mut held = Vec::new();
        op.inputs(&mut held);
        op.outputs(&mut held);
        held.into_iter().any(|id| {
            self.voxel_rowed(id)
                && (room(id) > limits.groups
                    || (self.span(id)).is_some_and(|(_, rows)| rows > limits.groups))
        })
    }

    /// The steps `ops` may be cut by, the rows they land here and the most
    /// the load lays; `None` where they fit an axis, or a row reads others.
    pub fn steps<'o>(
        &self,
        ops: impl DoubleEndedIterator<Item = &'o Operation> + Clone,
        room: impl Fn(ValueId) -> u32,
        limits: Limits,
    ) -> Option<(Steps, u32, u32)> {
        if !(ops.clone()).any(|op| self.past_an_axis(op, &room, limits)) {
            return None;
        }
        let steps = Steps::of(ops, self.values)?;
        let rows = steps.rows(|id| {
            let span = self.voxel_rowed(id).then(|| self.span(id))?;
            span.map(|(_, rows)| rows)
        })?;
        let most = steps.room(&room).max(rows);
        Some((steps, rows, most))
    }

    /// The axis a window cuts value `id` on ([`Rows::axis`]).
    #[must_use]
    pub fn axis(&self, id: ValueId) -> Option<RowAxis> {
        self.laid.axis(self.values, id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cut's bytes are those of its rows, and no row past the value's.
    #[test]
    fn a_cut_is_its_rows_bytes_and_none_past_the_value() {
        let of = |span| Extent::of((10, 3, Dtype::Bf16), span).expect("bf16 has a size");
        let extent = |skip, bytes, rows| Some(Extent { skip, bytes, rows });
        assert_eq!(of((0, 10)), None);
        assert_eq!(of((0, 4)), extent(0, 24, 4));
        assert_eq!(of((7, 9)), extent(42, 18, 3));
        assert_eq!(of((12, 1)), extent(72, 0, 0));
        assert!(Extent::of((10, 3, Dtype::U4g64), (1, 2)).is_err());
    }
}
