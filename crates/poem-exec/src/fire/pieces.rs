//! A launch of more rows than a device takes at once, cut into several by its
//! rows where the ops it runs read none but their own.

use poem_ir::{Def, Dim, Operands, Operation, Reads, Ty, ValueDecl, ValueId};

/// What a device takes at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Workgroups an axis.
    pub groups: u32,
    /// The bytes a binding's first row stands on a multiple of.
    pub align: u32,
}

/// The rows each value of a launch brings for one row it lands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Steps(Vec<(ValueId, u32)>);

/// Some rows of a launch: the first it lands, and how many.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    steps: Steps,
    pub first: u32,
    pub rows: u32,
}

impl Steps {
    /// Those of `ops`, in the order they run; `None` where a row of one reads
    /// another row of its input, or two readers cut a value differently.
    #[must_use]
    pub fn of<'o, I>(ops: I, values: &[ValueDecl]) -> Option<Steps>
    where
        I: IntoIterator<Item = &'o Operation>,
        I::IntoIter: DoubleEndedIterator,
    {
        let mut steps = Steps::default();
        for op in ops.into_iter().rev() {
            // (its rows are their own, the frames it keeps moved once a fire)
            if matches!(op, Operation::Conv(poem_ir::Conv::CacheStore { .. })) {
                return None;
            }
            let mut outs = Vec::new();
            op.outputs(&mut outs);
            // What nothing in the launch reads lands a row at a time.
            let step = outs.iter().find_map(|&y| steps.step(y)).unwrap_or(1);
            for y in outs {
                steps.take(y, step, values)?;
            }
            for (x, reads) in op.reads() {
                match reads {
                    Reads::Unrowed => {}
                    Reads::Own => steps.take(x, step, values)?,
                    Reads::Fold(n) => steps.take(x, step.checked_mul(n)?, values)?,
                    Reads::Cells(_) | Reads::Carried | Reads::Whole => {
                        if rowed(x, values) {
                            return None;
                        }
                    }
                }
            }
        }
        Some(steps)
    }

    fn step(&self, id: ValueId) -> Option<u32> {
        (self.0.iter())
            .find(|(of, _)| *of == id)
            .map(|&(_, step)| step)
    }

    fn take(&mut self, id: ValueId, step: u32, values: &[ValueDecl]) -> Option<()> {
        if !rowed(id, values) {
            return Some(());
        }
        match self.step(id) {
            Some(before) => (before == step).then_some(()),
            None => {
                self.0.push((id, step));
                Some(())
            }
        }
    }

    /// The rows the launch lands where value `id` holds `held(id)`; `None`
    /// where two of its values disagree, or one is read whole.
    pub fn rows(&self, held: impl Fn(ValueId) -> Option<u32>) -> Option<u32> {
        let mut rows = None;
        for &(id, step) in &self.0 {
            let (held, step) = (held(id)?, step.max(1));
            let own = held.is_multiple_of(step).then_some(held / step)?;
            if rows.is_some_and(|before| before != own) {
                return None;
            }
            rows = Some(own);
        }
        rows
    }

    /// The most rows the launch lands where value `id` has room for `room(id)`.
    pub fn room(&self, room: impl Fn(ValueId) -> u32) -> u32 {
        (self.0.iter())
            .map(|&(id, step)| room(id).div_ceil(step.max(1)))
            .max()
            .unwrap_or(0)
    }

    /// The most rows a piece lands: every value's within `limits`, each
    /// piece's first row aligned at any even width.
    #[must_use]
    pub fn most(&self, limits: Limits) -> u32 {
        let widest = self.0.iter().map(|&(_, step)| step).max().unwrap_or(1);
        let grain = (limits.align / 2).max(1);
        let most = limits.groups / widest.max(1);
        (most - most % grain).max(1)
    }

    #[must_use]
    pub fn piece(&self, first: u32, rows: u32) -> Piece {
        Piece {
            steps: self.clone(),
            first,
            rows,
        }
    }
}

impl Piece {
    /// The piece's share of the `(first, rows)` value `id` holds.
    #[must_use]
    pub fn of(&self, id: ValueId, (first, rows): (u32, u32)) -> (u32, u32) {
        let Some(step) = self.steps.step(id) else {
            return (first, rows);
        };
        let skip = self.first * step;
        (
            first + skip,
            (self.rows * step).min(rows.saturating_sub(skip)),
        )
    }
}

/// Whether a fire's rows are value `id`'s.
fn rowed(id: ValueId, values: &[ValueDecl]) -> bool {
    let Some(decl) = values.get(id.0 as usize) else {
        return true;
    };
    if matches!(decl.def, Def::Weight(_) | Def::Bank(_)) {
        return false;
    }
    match &decl.ty {
        Ty::Tensor { shape, .. } => !matches!(shape.first(), Some(Dim::Const(_)) | None),
        Ty::Struct(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{Dtype, Elemwise, Gather, UnaryOp};

    const LIMITS: Limits = Limits {
        groups: 65_535,
        align: 256,
    };

    fn voxels(count: u32) -> Vec<ValueDecl> {
        (0..count)
            .map(|at| ValueDecl {
                ty: Ty::Tensor {
                    shape: vec![Dim::Voxels, Dim::Const(2)],
                    dtype: Dtype::Bf16,
                },
                def: Def::Op(at),
            })
            .collect()
    }

    fn unary(x: u32, y: u32) -> Operation {
        Operation::Elemwise(Elemwise::Unary {
            x: ValueId(x),
            op: UnaryOp::Neg,
            y: ValueId(y),
        })
    }

    #[test]
    fn a_fold_behind_a_row_s_own_op_brings_its_rows() {
        let pool = Operation::Gather(Gather::MergeRows {
            x: ValueId(1),
            side: 2,
            y: ValueId(2),
        });
        let steps = Steps::of(&[unary(0, 1), pool, unary(2, 3)], &voxels(4)).expect("row by row");
        assert_eq!(
            steps.rows(|id| Some(if id.0 < 2 { 400_000 } else { 100_000 })),
            Some(100_000)
        );
        let most = steps.most(LIMITS);
        assert_eq!(most, 16_256);
        let last = steps.piece(6 * most, most);
        assert_eq!(last.of(ValueId(0), (8, 400_000)), (8 + 390_144, 9_856));
        assert_eq!(last.of(ValueId(3), (2, 100_000)), (2 + 97_536, 2_464));
        // A plane that holds other rows than its reader lands is no piece's.
        assert_eq!(steps.rows(|_| Some(400_000)), None);
    }

    #[test]
    fn rows_an_index_names_are_not_cut() {
        let rows = Operation::Gather(Gather::Rows {
            x: ValueId(0),
            rows: ValueId(1),
            y: ValueId(2),
        });
        assert_eq!(Steps::of(&[rows, unary(2, 3)], &voxels(4)), None);
    }
}
