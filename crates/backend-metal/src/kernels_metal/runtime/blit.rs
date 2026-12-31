use crate::kernels_metal::error::Error;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::ssm::{Committed, Paged};
use crate::kernels_metal::tensor::Tensor;

/// What a copy of buffered rows moves at once: a word, or a 16-bit value
/// where a row is an odd count of them, whose last word holds its
/// neighbour's first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Word,
    Half,
}

impl Unit {
    /// The unit rows of `row_bytes` are copied by.
    pub fn of(op: &'static str, row_bytes: u64) -> Result<Unit, Error> {
        match row_bytes % 4 {
            0 => Ok(Unit::Word),
            2 => Ok(Unit::Half),
            _ => Err(refuse(
                op,
                format!(
                    "a buffered row of {row_bytes} bytes is not a whole number of 16-bit values"
                ),
            )),
        }
    }

    const fn bytes(self) -> u64 {
        match self {
            Unit::Word => 4,
            Unit::Half => 2,
        }
    }

    /// How many `bytes` are, for a launch's grid.
    fn count(self, op: &'static str, bytes: u64) -> Result<u32, Error> {
        u32::try_from(bytes / self.bytes()).map_err(|_| {
            refuse(
                op,
                format!("{bytes} bytes is more than one launch addresses"),
            )
        })
    }

    /// The kernel `word` or its twin `half`.
    const fn kernel(self, word: &'static str, half: &'static str) -> Fire {
        let entry = match self {
            Unit::Word => word,
            Unit::Half => half,
        };
        Fire::at("runtime/blit.metal", entry)
    }

    const fn copy(self) -> Fire {
        self.kernel("rs_copy_words", "rs_copy_halves")
    }

    const fn copy4(self) -> Fire {
        self.kernel("rs_copy_words4", "rs_copy_halves4")
    }

    const fn extend(self) -> Fire {
        self.kernel("rs_extend_paged", "rs_extend_paged_halves")
    }

    const fn scatter(self) -> Fire {
        self.kernel("rs_scatter_paged", "rs_scatter_paged_halves")
    }
}

fn copy_rows(ctx: &Ctx<'_>, unit: Unit, src: Tensor, dst: Tensor, bytes: u64) -> Result<(), Error> {
    const OP: &str = "gather.rs_copy";
    let units = unit.count(OP, bytes)?;
    ctx.fire(
        (unit.copy()).apply(Grid::of([units, 1, 1], [units.min(256), 1, 1])),
        &[src.arg(), dst.arg_mut(), stated(OP, units)?.arg()],
    )
}

/// The row copies' pipelines: [`copy_rows_batch`]'s and the page table's
/// ([`extend_paged`], [`scatter_paged`]), each by the word and by the half.
/// Which one a recurrent op launches is its lanes' count of row runs (one
/// copy, or two to four side by side), which no walked fire states in full;
/// they are fixed pipelines ([`super::fixed_pipelines`]).
#[must_use]
pub fn pipelines() -> [Fire; 8] {
    let [word, half] = [Unit::Word, Unit::Half]
        .map(|unit| [unit.copy(), unit.copy4(), unit.extend(), unit.scatter()]);
    let ([a, b, c, d], [e, f, g, h]) = (word, half);
    [a, b, c, d, e, f, g, h]
}

/// Up to four copies of whole `unit`s in one launch, `(src, dst, bytes)`
/// each; the copies must not overlap one another, since they run side by side.
pub fn copy_rows_batch(
    ctx: &Ctx<'_>,
    unit: Unit,
    copies: &[(Tensor, Tensor, u64)],
) -> Result<(), Error> {
    const OP: &str = "gather.rs_copy";
    let copies: Vec<&(Tensor, Tensor, u64)> = copies.iter().filter(|c| c.2 > 0).collect();
    match copies.as_slice() {
        [] => return Ok(()),
        [(src, dst, bytes)] => return copy_rows(ctx, unit, *src, *dst, *bytes),
        _ => {}
    }
    if copies.len() > 4 {
        return Err(refuse(
            OP,
            format!("{} copies is more than one launch takes", copies.len()),
        ));
    }
    let mut units = [0u32; 4];
    let mut args = Vec::with_capacity(12);
    for (at, held) in units.iter_mut().enumerate() {
        match copies.get(at) {
            Some((src, dst, bytes)) => {
                *held = unit.count(OP, *bytes)?;
                args.push(src.arg());
                args.push(dst.arg_mut());
            }
            None => {
                args.push(ctx.absent()?);
                args.push(ctx.absent()?);
            }
        }
    }
    let widest = units.iter().copied().max().unwrap_or(1).max(1);
    args.extend(units.iter().map(|w| w.arg()));
    ctx.fire(
        unit.copy4().apply(Grid::of(
            [widest, copies.len() as u32, 1],
            [widest.min(256), 1, 1],
        )),
        &args,
    )
}

/// The unit a buffered plane's row is copied by, how many it holds, and the
/// launch of `rows` such rows over `lanes` lanes.
fn paged_grid(
    op: &'static str,
    plane: &Paged,
    rows: u32,
    lanes: u32,
) -> Result<(Unit, u32, Grid), Error> {
    let row_bytes = u64::from(plane.row_bytes);
    let unit = Unit::of(op, row_bytes)?;
    let units = unit.count(op, row_bytes)?;
    let grid = Grid::of([units, rows, lanes], [units.clamp(1, 256), 1, 1]);
    Ok((unit, units, grid))
}

/// Lays a plane's extended rows in `ext`: each lane's carried rows from its
/// buffer through the page table, then its own rows of `own`, landed in the
/// buffer too. `rows` is the most extended rows a lane of the window lays.
pub fn extend_paged(
    ctx: &Ctx<'_>,
    own: Tensor,
    ext: Tensor,
    plane: Paged,
    indptr: Tensor,
    committed: &Committed,
    rows: u32,
) -> Result<(), Error> {
    const OP: &str = "rs.extend";
    let lanes = indptr.rows.saturating_sub(1);
    if rows == 0 || lanes == 0 {
        return Ok(());
    }
    let (unit, units, grid) = paged_grid(OP, &plane, rows, lanes)?;
    ctx.fire(
        unit.extend().apply(grid),
        &[
            own.arg(),
            ext.arg_mut(),
            plane.slab.arg_mut(),
            plane.pages.arg(),
            plane.page_tokens.arg(),
            plane.page_bytes.arg(),
            units.arg(),
            plane.page_ints.arg(),
            indptr.arg(),
            committed.replay.arg(),
            committed.ext_replay.arg(),
            committed.lane0.arg(),
        ],
    )
}

/// Lands each lane's own rows of `own` in its buffer through the page
/// table. `rows` is the most own rows a lane of the window has.
pub fn scatter_paged(
    ctx: &Ctx<'_>,
    own: Tensor,
    plane: Paged,
    indptr: Tensor,
    committed: &Committed,
    rows: u32,
) -> Result<(), Error> {
    const OP: &str = "rs.scatter";
    let lanes = indptr.rows.saturating_sub(1);
    if rows == 0 || lanes == 0 {
        return Ok(());
    }
    let (unit, units, grid) = paged_grid(OP, &plane, rows, lanes)?;
    ctx.fire(
        unit.scatter().apply(grid),
        &[
            own.arg(),
            plane.slab.arg_mut(),
            plane.pages.arg(),
            plane.page_tokens.arg(),
            plane.page_bytes.arg(),
            units.arg(),
            plane.page_ints.arg(),
            indptr.arg(),
            committed.replay.arg(),
            committed.lane0.arg(),
        ],
    )
}
