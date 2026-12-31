//! Embedding lookups (`gather.embed`, `gather.embed`,
//! `gather.embed`) from `kernels/gather/embed.slang`, into bf16 rows
//! a word a lane: from a bf16 table or an affine-quantized bank. The ids and
//! the landed rows are bound whole, a launch's rows of them its `window`'s.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise_rows, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::{Bank, Placed, Tensor};

const EMBED: &str = "gather/embed.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// The words of a `width`-wide bf16 row.
fn words(op: &'static str, what: &str, width: u32) -> Result<u32, Error> {
    if width == 0 || !width.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!("the {what} is {width} wide, and a bf16 row lands as whole words"),
        ));
    }
    Ok(width / 2)
}

/// `y[n] = table[ids[n]]`; an id outside `vocab` reads row 0.
pub fn embed(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    embedded(ctx, ids, table, None, vocab, y, window)
}

/// [`embed`] from one run of a table's rows: `table` holds its rows
/// `first ..`, and only the ids whose row (row 0 for one outside `vocab`)
/// the run holds land, so a table's runs land what the whole table would.
pub fn embed_rows(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    first: u32,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    embedded(ctx, ids, table, Some(first), vocab, y, window)
}

fn embedded(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    first: Option<u32>,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    // The gather moves words: an f32 column is one, two bf16 columns are one.
    let halves = dtype_dispatch!(OP, table.dtype, { Bf16 => y.width, F32 => 2 * y.width });
    // The table's rows land as they are.
    if table.dtype != y.dtype {
        let dtype = table.dtype;
        return Err(Error::DtypeUnsupported { op: OP, dtype });
    }
    nonzero(OP, "the row count this embedding table states", vocab)?;
    if halves % 2 == 1 {
        return embedded_odd(ctx, OP, ids, table, first, vocab, y, window);
    }
    let words = words(OP, "embedding row", halves)?;
    let grid = Grid::of(elementwise_rows(OP, words, window.rows)?, [GROUP, 1, 1]);
    let (halves, vocab) = (stated(OP, halves)?, stated(OP, vocab)?);
    match first {
        None => ctx.fire(
            Fire::at(EMBED, "gather_embed_bf16").apply(grid),
            &[
                ids.arg(),
                table.arg(),
                y.arg_mut(),
                halves.arg(),
                vocab.arg(),
                window.row0.arg(),
                1u32.arg(),
            ],
        ),
        Some(first) => ctx.fire(
            Fire::at(EMBED, "gather_embed_rows_bf16").apply(grid),
            &[
                ids.arg(),
                table.arg(),
                y.arg_mut(),
                halves.arg(),
                vocab.arg(),
                stated(OP, first)?.arg(),
                stated(OP, table.rows)?.arg(),
                window.row0.arg(),
                1u32.arg(),
            ],
        ),
    }
}

/// The values `window` lands of `y`, a launch of a word an invocation.
fn odd_grid(op: &'static str, y: Tensor, window: RowSpan) -> Result<Grid, Error> {
    let rows = nonzero(op, "rows", window.rows)?;
    super::rows::by_halves(op, u64::from(rows) * u64::from(y.width))
}

/// [`embedded`] of bf16 rows of an odd width, which start or end mid-word.
#[allow(clippy::too_many_arguments)]
fn embedded_odd(
    ctx: &Ctx<'_>,
    op: &'static str,
    ids: Tensor,
    table: Tensor,
    first: Option<u32>,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    let entry = match first {
        None => "gather_embed_halves",
        Some(_) => "gather_embed_rows_halves",
    };
    let mut args = vec![
        ids.arg(),
        table.arg(),
        y.arg_mut(),
        stated(op, y.width)?.arg(),
        stated(op, vocab)?.arg(),
    ];
    if let Some(first) = first {
        args.extend([stated(op, first)?.arg(), stated(op, table.rows)?.arg()]);
    }
    args.extend([window.row0.arg(), 1u32.arg(), window.rows.arg()]);
    ctx.fire(
        Fire::at(EMBED, entry).apply(odd_grid(op, y, window)?),
        &args,
    )
}

/// A table the weight cache streams by its rows, as [`embed_tabled`] reads
/// it: block `b` (`block_rows` rows) lies in pool unit `blocks[b]` (a slot,
/// `unit_words` words a unit) or, `u32::MAX`, is not held, its rows this
/// fire's `stage` rows (`staged[first + n]` row `n`'s, `u32::MAX` none: a
/// stage laid by the fire's rows, each on a word, read by a gather of rows
/// from `first`). In a slot the table's row of id `i` starts `origin + (i %
/// block_rows) * atom` 16-bit values in. `hits` counts a read a row of its
/// block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTable {
    pub blocks: Tensor,
    pub staged: Tensor,
    pub stage: Tensor,
    pub hits: Tensor,
    pub pool: crate::kernels_slang::tensor::Segments,
    pub block_rows: u32,
    pub unit_words: u32,
    pub origin: u32,
    pub atom: u32,
    pub first: u32,
}

/// `y[n] = table[ids[n]]` through a row table: each row from the pool slot
/// its block lies in, or from the rows staged for this fire; an id outside
/// `vocab` reads row 0. Lands the bits [`embed`] lands from the whole table.
/// `ids` lie in rows of a token's, `window` counts the landed rows, one an id.
pub fn embed_tabled(
    ctx: &Ctx<'_>,
    ids: impl Into<Placed>,
    table: &RowTable,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let ids: Placed = ids.into();
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    nonzero(OP, "the row count this embedding table states", vocab)?;
    nonzero(OP, "the rows a block of this table holds", table.block_rows)?;
    // A row, or the atom it lies in, of an odd count of 16-bit values starts
    // or ends mid-word.
    let odd = [y.width, table.origin, table.atom]
        .iter()
        .any(|n| n % 2 == 1);
    let (fire, origin, atom) = if odd {
        let fire = Fire::at(EMBED, "gather_embed_tabled_halves");
        (
            fire.apply(odd_grid(OP, y, window)?),
            table.origin,
            table.atom,
        )
    } else {
        let words = words(OP, "embedding row", y.width)?;
        let grid = Grid::of(elementwise_rows(OP, words, window.rows)?, [GROUP, 1, 1]);
        let fire = Fire::at(EMBED, "gather_embed_tabled_bf16");
        (fire.apply(grid), table.origin / 2, table.atom / 2)
    };
    let count = window.rows.arg();
    ctx.fire(
        fire,
        &[
            &[
                ids.arg(),
                table.blocks.arg(),
                table.staged.arg(),
                table.stage.arg(),
                table.hits.arg_mut(),
                y.arg_mut(),
            ][..],
            &table.pool.args(false),
            &[
                stated(OP, y.width)?.arg(),
                stated(OP, vocab)?.arg(),
                table.block_rows.arg(),
                table.pool.words.arg(),
                table.unit_words.arg(),
                origin.arg(),
                atom.arg(),
                table.first.arg(),
                window.row0.arg(),
                ids.at.arg(),
            ],
            if odd {
                std::slice::from_ref(&count)
            } else {
                &[]
            },
        ]
        .concat(),
    )
}

/// The ids of each row and the width of one table row, for `ids.width`
/// table rows side by side in each landed row.
fn concat_slices(
    op: &'static str,
    ids: Tensor,
    y: Tensor,
    window: RowSpan,
) -> Result<(u32, u32), Error> {
    let heads = nonzero(op, "the ids per row", ids.width)?;
    if y.width == 0 || !y.width.is_multiple_of(heads) {
        return Err(refuse(
            op,
            format!(
                "the {}-wide landing is not {heads} table rows side by side",
                y.width
            ),
        ));
    }
    let slices = window.rows.checked_mul(heads).ok_or_else(|| {
        refuse(
            op,
            format!(
                "the grid will not launch: {} rows x {heads} ids",
                window.rows
            ),
        )
    })?;
    Ok((slices, y.width / heads))
}

/// `ids.width` table rows side by side in each row of `y`; an id outside
/// `vocab` lands zeros.
pub fn embed_concat(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let entry = dtype_dispatch!(OP, table.dtype, { Bf16 => "gather_embed_concat_bf16" });
    nonzero(OP, "the row count this embedding table states", vocab)?;
    let (slices, width) = concat_slices(OP, ids, y, window)?;
    let words = words(OP, "table row", width)?;
    ctx.fire(
        Fire::at(EMBED, entry).apply(Grid::of(
            elementwise_rows(OP, words, slices)?,
            [GROUP, 1, 1],
        )),
        &[
            ids.arg(),
            table.arg(),
            y.arg_mut(),
            stated(OP, width)?.arg(),
            stated(OP, vocab)?.arg(),
            window.row0.arg(),
            ids.width.arg(),
        ],
    )
}

/// [`embed`] from an affine-quantized bank; an id outside `vocab` lands
/// zeros.
pub fn embed_banked(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Bank,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    banked(
        ctx,
        OP,
        ids,
        table,
        0,
        vocab,
        y,
        (window.rows, y.width),
        (window, 1),
    )
}

/// [`embed_banked`] from one run of a table's rows: `table` holds its rows
/// `first ..`, `vocab` of them. An id in the run lands its row; one outside
/// lands zeros from the first run alone (`first` 0), so the runs of a table
/// landed in order land every id as the whole table would.
pub fn embed_banked_rows(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Bank,
    first: u32,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    banked(
        ctx,
        OP,
        ids,
        table,
        first,
        vocab,
        y,
        (window.rows, y.width),
        (window, 1),
    )
}

/// [`embed_concat`] from an affine-quantized bank.
pub fn embed_concat_banked(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Bank,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let (slices, width) = concat_slices(OP, ids, y, window)?;
    banked(
        ctx,
        OP,
        ids,
        table,
        0,
        vocab,
        y,
        (slices, width),
        (window, ids.width),
    )
}

#[allow(clippy::too_many_arguments)]
fn banked(
    ctx: &Ctx<'_>,
    op: &'static str,
    ids: Tensor,
    table: Bank,
    first: u32,
    vocab: u32,
    y: Tensor,
    (slices, width): (u32, u32),
    (window, per): (RowSpan, u32),
) -> Result<(), Error> {
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{op}` gathers by i32 token ids");
    nonzero(op, "the row count this embedding table states", vocab)?;
    let Some(biases) = table.biases else {
        return Err(refuse(
            op,
            format!(
                "the table is a symmetric {}-bit bank in groups of {}, and the gather \
                 is instantiated for affine banks alone",
                table.bits, table.group
            ),
        ));
    };
    let entry = match (table.group, table.bits) {
        (32, 2) => "gather_embed_affine_bf16_gs_32_b_2",
        (32, 4) => "gather_embed_affine_bf16_gs_32_b_4",
        (32, 8) => "gather_embed_affine_bf16_gs_32_b_8",
        (64, 2) => "gather_embed_affine_bf16_gs_64_b_2",
        (64, 4) => "gather_embed_affine_bf16_gs_64_b_4",
        (64, 8) => "gather_embed_affine_bf16_gs_64_b_8",
        (128, 2) => "gather_embed_affine_bf16_gs_128_b_2",
        (128, 4) => "gather_embed_affine_bf16_gs_128_b_4",
        (128, 8) => "gather_embed_affine_bf16_gs_128_b_8",
        (group, bits) => {
            return Err(refuse(
                op,
                format!("no gather is instantiated at group size {group}, {bits} bits"),
            ));
        }
    };
    if !width.is_multiple_of(table.group) {
        return Err(refuse(
            op,
            format!(
                "the {width}-wide row is not a whole number of {}-code groups",
                table.group
            ),
        ));
    }
    dtype_dispatch!(op, y.dtype, { Bf16 => () });
    let words = words(op, "gathered row", width)?;
    ctx.fire(
        Fire::at(EMBED, entry).apply(Grid::of(
            elementwise_rows(op, words, slices)?,
            [GROUP, 1, 1],
        )),
        &[
            table.codes.arg(),
            table.scales.arg(),
            biases.arg(),
            ids.arg(),
            y.arg_mut(),
            stated(op, width)?.arg(),
            stated(op, vocab)?.arg(),
            stated(op, first)?.arg(),
            window.row0.arg(),
            per.arg(),
        ],
    )
}

/// `y[n] = sum_t weights[n, t] * table[ids[n, t]]`; an id outside `vocab`
/// reads row 0.
pub fn embed_weighted(
    ctx: &Ctx<'_>,
    ids: Tensor,
    weights: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let entry = dtype_dispatch!(OP, table.dtype, { Bf16 => "gather_embed_weighted_bf16" });
    debug_assert_eq!(
        y.dtype, table.dtype,
        "`{OP}` gathers into the table's element"
    );
    if ids.dtype != Dtype::I32 {
        return Err(refuse(
            OP,
            format!(
                "the taps this gather is handed are {:?}, and it reads i32 rows",
                ids.dtype
            ),
        ));
    }
    if weights.dtype != Dtype::F32 {
        return Err(refuse(
            OP,
            format!(
                "the interpolation weights are {:?}, and this gather reads f32",
                weights.dtype
            ),
        ));
    }
    if ids.rows != weights.rows || ids.width != weights.width {
        return Err(refuse(
            OP,
            format!(
                "{} x {} taps and {} x {} weights; every tap is weighted and every weight taps",
                ids.rows, ids.width, weights.rows, weights.width
            ),
        ));
    }
    if ids.rows < window.row0 + window.rows || y.rows < window.row0 + window.rows {
        return Err(refuse(
            OP,
            format!(
                "{} rows of taps land {} rows, and the launch is rows {} to {}",
                ids.rows,
                y.rows,
                window.row0,
                window.row0 + window.rows
            ),
        ));
    }
    let taps = stated(OP, nonzero(OP, "the taps per row", ids.width)?)?;
    let vocab = stated(OP, nonzero(OP, "the table's row count", vocab)?)?;
    let rows = nonzero(OP, "rows", window.rows)?;
    let words = words(OP, "gathered row", y.width)?;
    ctx.fire(
        Fire::at(EMBED, entry).apply(Grid::of(elementwise_rows(OP, words, rows)?, [GROUP, 1, 1])),
        &[
            ids.arg(),
            weights.arg(),
            table.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            vocab.arg(),
            taps.arg(),
            stated(OP, rows)?.arg(),
            window.row0.arg(),
        ],
    )
}
