//! Which rows of a value a window reaches, worked out once for every engine:
//! where its rows lie in the fire's, for a value of tokens, patches or
//! voxels, of what the window's lanes read out, or of a tower's merged
//! patches; and where the fire's own tables count those rows from.

use poem_ir::{Def, Dim, GeomKind, RowAxis, RuntimeInput, Trace, Ty, ValueDecl, ValueId};

use super::window::Window;

/// A table its readers look up by their lane's number in the whole fire
/// (`request_of_token`), so never cut at a window: a kernel that takes one
/// says so in its type, and [`Rows::cut`] gives none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByFireLane<T>(T);

impl<T> ByFireLane<T> {
    /// `table` as the fire staged it, whole.
    #[must_use]
    pub const fn whole(table: T) -> ByFireLane<T> {
        ByFireLane(table)
    }

    #[must_use]
    pub fn get(self) -> T {
        self.0
    }
}

/// The rows a fire reads out: each lane's end after the one before it, and
/// the rows bound where a window's lanes read out every one.
#[derive(Debug, Clone, Copy)]
pub struct Readouts<'a> {
    pub bounds: &'a [u32],
    pub every: u32,
}

impl Readouts<'_> {
    /// The first row read out by `lanes` lanes from `first` on, and how many.
    #[must_use]
    pub fn of(&self, first: u32, lanes: u32) -> (u32, u32) {
        let all = self.bounds.last().copied().unwrap_or(0);
        let at = |lane: u32| self.bounds.get(lane as usize).copied().unwrap_or(all);
        let (from, to) = (at(first), at(first + lanes));
        if from == 0 && to == all {
            return (0, self.every);
        }
        (from, to - from)
    }
}

/// How a program's values lie by row, beyond their declared shapes.
#[derive(Debug, Clone, Default)]
pub struct Rows {
    /// Indexed by a selection's groups or lanes, never by the fire's
    /// ([`poem_ir::packing_rowed`]).
    packed: Vec<bool>,
    /// Declared over tokens, but of the rows read out
    /// ([`poem_ir::readout_rowed`]).
    readouts: Vec<bool>,
    /// The patches one row of the value is made of ([`Trace::patch_folds`]).
    folds: Vec<u32>,
}

/// A program whose values lie as they are declared.
pub static DECLARED: Rows = Rows {
    packed: Vec::new(),
    readouts: Vec::new(),
    folds: Vec::new(),
};

impl Rows {
    #[must_use]
    pub fn of(trace: &Trace) -> Rows {
        Rows {
            packed: poem_ir::packing_rowed(trace),
            readouts: poem_ir::readout_rowed(trace),
            folds: trace.patch_folds(),
        }
    }

    /// The patches a row of value `id` is made of.
    #[must_use]
    pub fn fold(&self, id: ValueId) -> u32 {
        self.folds.get(id.0 as usize).map_or(1, |&fold| fold.max(1))
    }

    /// The first row of value `id` that `window` reaches, and how many;
    /// `None` where it reads the value whole.
    #[must_use]
    pub fn cut(
        &self,
        values: &[ValueDecl],
        id: ValueId,
        window: &Window,
        read_out: Readouts<'_>,
    ) -> Option<(u32, u32)> {
        let at = id.0 as usize;
        let decl = values.get(at)?;
        // A row's mask says where its own columns lie.
        if matches!(decl.def, Def::Input(RuntimeInput::Mask))
            || self.packed.get(at).copied().unwrap_or(false)
        {
            return None;
        }
        let Ty::Tensor { shape, .. } = &decl.ty else {
            return None;
        };
        let dim = *shape.first()?;
        let span = match dim.axis()? {
            RowAxis::Tokens => window.tokens,
            RowAxis::Patches => window.patch,
            RowAxis::Voxels => window.voxel,
        };
        let lanes = |plus: u32| (span.lane_offset, span.lanes + plus);
        let read = || read_out.of(window.tokens.lane_offset, window.tokens.lanes);
        let of_readouts = self.readouts.get(at).copied().unwrap_or(false);
        let times = |(first, rows): (u32, u32), k: u32| (first * k, rows.saturating_mul(k));
        Some(match dim {
            Dim::Tokens if of_readouts => read(),
            Dim::TokensTimes(k) if of_readouts => times(read(), k),
            Dim::Readouts => read(),
            Dim::Tokens | Dim::Voxels => (span.row_offset, span.rows),
            Dim::TokensTimes(k) => times((span.row_offset, span.rows), k),
            // A clip's image holds whole merges, so its merged rows start at
            // a whole one too.
            Dim::Patches => {
                poem_ir::value::scaled_span(1, self.fold(id), span.row_offset, span.rows)
            }
            Dim::VoxelsScaled(num, den) | Dim::Ragged { num, den, .. } => {
                poem_ir::value::scaled_span(num, den, span.row_offset, span.rows)
            }
            Dim::Lanes | Dim::Images | Dim::Clips => lanes(0),
            Dim::LanesPlus(k) | Dim::ImagesPlus(k) | Dim::ClipsPlus(k) => lanes(k),
            // A capturing lane's row lies in its program's guest region.
            Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages | Dim::Const(_) => {
                return None;
            }
        })
    }

    /// The row the table `segments` counts `rows`' first in `window` at: a
    /// table of the fire's counts the fire's rows, an op's its window's own.
    ///
    /// # Errors
    ///
    /// Where the fire's table holds no bounds of such rows, or `window` is a
    /// copy, whose rows stand elsewhere than the fire counts them.
    pub fn segments_base(
        &self,
        values: &[ValueDecl],
        (segments, rows): (ValueId, ValueId),
        window: &Window,
        read_out: Readouts<'_>,
    ) -> Result<u32, String> {
        let Def::Input(input) = &values[segments.0 as usize].def else {
            return Ok(0);
        };
        let bounds = match input {
            RuntimeInput::PatchSegments | RuntimeInput::RunSegments => {
                if self.fold(rows) > 1 {
                    return Err(format!(
                        "the fire's {input:?} counts patches, and a row here is {} of them",
                        self.fold(rows)
                    ));
                }
                true
            }
            RuntimeInput::Geometry { kind } => matches!(
                kind,
                GeomKind::GroupIndptr { .. }
                    | GeomKind::GroupIndptrAt { .. }
                    | GeomKind::LaneIndptr { .. }
            ),
            _ => false,
        };
        if !bounds {
            return Err(format!("the fire's {input:?} holds no row bounds"));
        }
        if window.copied.is_some() {
            return Err("a copied window's rows stand where the fire's bounds do not count".into());
        }
        Ok(self
            .cut(values, rows, window, read_out)
            .map_or(0, |(first, _)| first))
    }
}

/// The row `grid` addresses `rows`' first in `window` at: the fire's grids
/// address the fire's rows, one an op made its window's own.
#[must_use]
pub fn grid_base(values: &[ValueDecl], grid: ValueId, rows: ValueId, window: &Window) -> u32 {
    let of_fire = matches!(
        values[grid.0 as usize].def,
        Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
    );
    let Ty::Tensor { shape, .. } = &values[rows.0 as usize].ty else {
        return 0;
    };
    match shape.first() {
        _ if !of_fire || window.copied.is_some() => 0,
        Some(Dim::Tokens) => window.tokens.row_offset,
        Some(Dim::Voxels) => window.voxel.row_offset,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::MaskSpan;
    use poem_ir::Dtype;

    fn window() -> Window {
        let span = |row_offset, rows, lane_offset, lanes| MaskSpan {
            row_offset,
            rows,
            lane_offset,
            lanes,
        };
        Window {
            axis: RowAxis::Tokens,
            span: span(3, 5, 1, 2),
            tokens: span(3, 5, 1, 2),
            patch: span(12, 20, 1, 2),
            voxel: span(6, 9, 1, 1),
            bounds: vec![0, 2, 5],
            groups: Vec::new(),
            copied: None,
        }
    }

    fn reach(rows: &Rows, lead: Dim) -> Option<(u32, u32)> {
        let values = [ValueDecl {
            def: Def::Op(0),
            ty: Ty::Tensor {
                shape: vec![lead, Dim::Const(4)],
                dtype: Dtype::F32,
            },
        }];
        let read_out = Readouts {
            bounds: &[0, 4, 5, 7],
            every: 7,
        };
        rows.cut(&values, ValueId(0), &window(), read_out)
    }

    #[test]
    fn a_window_reaches_its_own_rows_of_every_kind() {
        let plain = Rows::default();
        for (lead, want) in [
            (Dim::Tokens, Some((3, 5))),
            (Dim::TokensTimes(2), Some((6, 10))),
            (Dim::Lanes, Some((1, 2))),
            (Dim::LanesPlus(1), Some((1, 3))),
            (Dim::Readouts, Some((4, 3))),
            (Dim::Patches, Some((12, 20))),
            (Dim::ImagesPlus(1), Some((1, 3))),
            (Dim::Voxels, Some((6, 9))),
            (Dim::VoxelsScaled(1, 2), Some((3, 5))),
            (Dim::Capturing, None),
            (Dim::Const(8), None),
        ] {
            assert_eq!(reach(&plain, lead), want, "{lead:?}");
        }
        let packed = Rows {
            packed: vec![true],
            ..Rows::default()
        };
        assert_eq!(reach(&packed, Dim::Lanes), None);
        let read = Rows {
            readouts: vec![true],
            ..Rows::default()
        };
        assert_eq!(reach(&read, Dim::Tokens), Some((4, 3)));
    }

    /// Four patches to a row: a class behind three merged rows of another
    /// starts at the third, not at the twelfth.
    #[test]
    fn a_merged_row_lies_at_its_patches_over_the_merge() {
        let merged = Rows {
            folds: vec![4],
            ..Rows::default()
        };
        assert_eq!(reach(&merged, Dim::Patches), Some((3, 5)));
    }
}
