use crate::kernels_metal::error::Error;
use dtype::Dtype;

use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise_rows, nonzero, refuse, stated, unstamped,
};
use crate::kernels_metal::tensor::{Bank, Tensor};

pub mod ngram;

/// Where the blocks of a table's rows lie, for [`embed_tabled`]: `at` holds
/// one GPU address a block (`kernels/gather/embed.metal`'s `RowAt`), the
/// first of its `block_rows` rows, each laid as in the table; `hits`, where
/// stated, a `u32` a block that each row read adds one to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowTable {
    pub at: Tensor,
    pub block_rows: u32,
    pub hits: Option<Tensor>,
}

/// Where the blocks of a quantized table's rows lie, for
/// [`embed_gather_mb_4bit`]: one address table a plane (codes, scales, zero
/// points), one GPU address a block of `block_rows` rows each, laid as in
/// the plane; `hits`, where stated, a `u32` a block each row read adds one
/// to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankRows {
    pub codes: Tensor,
    pub scales: Tensor,
    pub biases: Tensor,
    pub block_rows: u32,
    pub hits: Option<Tensor>,
}

pub fn embed(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    embed_tabled(ctx, ids, table, None, vocab, y)
}

/// [`embed`] reading `table`'s rows where `rows` says (the weight cache's
/// row table: a block in a pool slot, or in the table's own copy), or the
/// contiguous `table` where `rows` is `None`. One kernel either way; under a
/// row table `table` is not bound, so a recording never holds it.
pub fn embed_tabled(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    rows: Option<RowTable>,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let entry = dtype_dispatch!(OP, table.dtype, {
        Bf16 => "embed_bfloat16",
        F16 => "embed_bfloat16",
        F32 => "embed_float32",
    });
    nonzero(OP, "the row count this embedding table states", vocab)?;
    // Routed ids (`[Tokens, k]`) hold `k` routes a token, each a row landed.
    debug_assert_eq!(
        ids.rows * ids.width.max(1),
        y.rows,
        "the token ids handed over are the rows this gather lands"
    );
    let [rows_at, block_rows, hits, counting] = row_args(ctx, OP, rows)?;
    ctx.fire(
        Fire::at("gather/embed.metal", entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            ids.arg(),
            rows.map_or(table, |rows| rows.at).arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            stated(OP, vocab)?.arg(),
            rows_at,
            block_rows,
            hits,
            counting,
        ],
    )
}

/// [`embed`] of a PTQ1_0 table (`g128_t3_f16_n`), its rows' ternary blocks
/// decoded to bf16 as they land.
pub fn embed_ptq1_0(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(table.dtype, Dtype::Ptq1_0, "a ternary table");
    let entry = dtype_dispatch!(OP, y.dtype, { Bf16 => "embed_ptq1_0_bfloat16" });
    if table.width != y.width || !y.width.is_multiple_of(128) {
        return Err(refuse(
            OP,
            format!(
                "a PTQ1_0 table {} wide lands {}-wide rows: its rows are whole \
                 128-weight blocks of them",
                table.width, y.width
            ),
        ));
    }
    nonzero(OP, "the row count this embedding table states", vocab)?;
    ctx.fire(
        Fire::at("gather/embed_ptq1_0.metal", entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            ids.arg(),
            table.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            stated(OP, vocab)?.arg(),
        ],
    )
}

/// The first row of the vocabulary a tensor-parallel rank's band of a
/// vocab-split table holds: `rank` bands of `rows` before it, where the
/// table holds fewer rows than the `vocab` it is gathered over (the trace
/// cut it on its rows, each rank a band of equal rows, and sums the ranks'
/// gathers with an all-reduce); 0 for a whole table.
#[must_use]
pub fn band_start(rows: u32, vocab: u32, rank: u32) -> u32 {
    if rows > 0 && rows < vocab {
        rank.saturating_mul(rows)
    } else {
        0
    }
}

/// A tensor-parallel rank's band of a vocab-split embedding table (`table`
/// holds `local` rows of the vocabulary from rank `rank`'s offset): a token
/// in the band lands its row, any other lands zeros, which the following
/// all-reduce sums into the whole embedding.
pub fn embed_vocab_shard(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    rank: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed_vocab_shard";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let fire = crate::plugins::resolve_manifest_fire(OP, "x", table.dtype)?;
    let local = nonzero(OP, "this rank's band of the embedding table", table.rows)?;
    ctx.fire(
        fire.apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            ids.arg(),
            table.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            stated(OP, local)?.arg(),
            stated(OP, rank.saturating_mul(local))?.arg(),
        ],
    )
}

/// Which of the 1, 2, 4 and 8-byte instances of a kernel that only moves
/// elements moves `dtype`'s: their bits, whatever they mean. A packed
/// element (under a byte, or a block's) is refused by name.
fn moved(op: &'static str, dtype: Dtype) -> Result<usize, Error> {
    match dtype.elem().map(|_| dtype.bits()) {
        Some(8) => Ok(0),
        Some(16) => Ok(1),
        Some(32) => Ok(2),
        Some(64) => Ok(3),
        _ => Err(Error::DtypeUnsupported { op, dtype }),
    }
}

/// The row-table arguments of `embed.metal`: the address table, its rows a
/// block (0: the contiguous table), the hit counters and whether to count.
fn row_args(
    ctx: &Ctx<'_>,
    op: &'static str,
    rows: Option<RowTable>,
) -> Result<[crate::kernels_metal::encode::ArgValue; 4], Error> {
    Ok(match rows {
        None => [ctx.absent()?, 0i32.arg(), ctx.absent()?, 0i32.arg()],
        Some(rows) => [
            rows.at.arg(),
            stated(
                op,
                nonzero(op, "a row table's rows a block", rows.block_rows)?,
            )?
            .arg(),
            match rows.hits {
                Some(hits) => hits.arg_mut(),
                None => ctx.absent()?,
            },
            i32::from(rows.hits.is_some()).arg(),
        ],
    })
}

fn concat_slices(op: &'static str, ids: Tensor, y: Tensor) -> Result<(u32, u32), Error> {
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
    debug_assert_eq!(
        ids.rows, y.rows,
        "the token rows handed over are the rows this gather lands"
    );
    let slices = ids.rows.checked_mul(heads).ok_or_else(|| {
        refuse(
            op,
            format!("the grid will not launch: {} rows x {heads} ids", ids.rows),
        )
    })?;
    Ok((slices, y.width / heads))
}

/// [`embed_tabled`] landing each row's ids side by side.
pub fn embed_concat(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Tensor,
    rows: Option<RowTable>,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let entry = dtype_dispatch!(OP, table.dtype, {
        Bf16 => "embed_concat_bfloat16",
        F16 => "embed_concat_bfloat16",
        F32 => "embed_concat_float32",
    });
    nonzero(OP, "the row count this embedding table states", vocab)?;
    let (slices, width) = concat_slices(OP, ids, y)?;
    let [rows_at, block_rows, hits, counting] = row_args(ctx, OP, rows)?;
    ctx.fire(
        Fire::at("gather/embed.metal", entry)
            .apply(Grid::of(elementwise_rows(OP, width, slices)?, [256, 1, 1])),
        &[
            ids.arg(),
            rows.map_or(table, |rows| rows.at).arg(),
            y.arg_mut(),
            stated(OP, width)?.arg(),
            stated(OP, vocab)?.arg(),
            rows_at,
            block_rows,
            hits,
            counting,
        ],
    )
}

/// An MXFP8 table's rows side by side: `codes` e4m3 `[rows, width]`, `exps`
/// e8m0 `[rows, width / 32]`, each element decoded on the gather to `y`'s
/// bf16; an id at or past `vocab` lands zeros. The table is read where it is
/// bound (a mapped checkpoint's pages), not copied; or, where `rows` names
/// the weight cache's row tables of its codes and its exponents, through
/// them (a block of rows in a pool slot, or in the table's own copy), the
/// planes then unbound. A tensor-parallel rank's band of a vocab-split table
/// holds rows `offset..offset + vocab` of the vocabulary: an id in the band
/// lands its row (`id - offset`), any other zeros, which the all-reduce the
/// trace places after the gather sums over the ranks into the whole one
/// (`offset` 0: the whole table, as [`embed_vocab_shard`] is for bf16).
#[allow(clippy::too_many_arguments)]
pub fn embed_concat_mxfp8(
    ctx: &Ctx<'_>,
    ids: Tensor,
    codes: Tensor,
    exps: Tensor,
    rows: Option<(RowTable, RowTable)>,
    vocab: u32,
    offset: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed(mxfp8)";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let entry = dtype_dispatch!(OP, y.dtype, { Bf16 => "embed_concat_mxfp8_bfloat16" });
    nonzero(OP, "the row count this embedding table states", vocab)?;
    let (slices, width) = concat_slices(OP, ids, y)?;
    if !width.is_multiple_of(32) || codes.width != width || exps.width != width / 32 {
        return Err(refuse(
            OP,
            format!(
                "a {width}-wide row reads {} codes beside {} exponents; MXFP8 holds one \
                 exponent a 32",
                codes.width, exps.width
            ),
        ));
    }
    if codes.rows < vocab || exps.rows < vocab {
        return Err(refuse(
            OP,
            format!(
                "the table holds {} code rows and {} exponent rows of the {vocab} it states",
                codes.rows, exps.rows
            ),
        ));
    }
    if let Some((at_codes, at_exps)) = rows
        && at_codes.block_rows != at_exps.block_rows
    {
        return Err(refuse(
            OP,
            format!(
                "its codes stream {} rows a block and its exponents {}; one block holds both",
                at_codes.block_rows, at_exps.block_rows
            ),
        ));
    }
    let [codes_at, block_rows, hits, counting] = row_args(
        ctx,
        OP,
        rows.map(|(at_codes, at_exps)| RowTable {
            hits: at_codes.hits.or(at_exps.hits),
            ..at_codes
        }),
    )?;
    let exps_at = match rows {
        Some((_, at_exps)) => at_exps.at.arg(),
        None => ctx.absent()?,
    };
    let (codes, exps) = match rows {
        Some((at_codes, at_exps)) => (at_codes.at.arg(), at_exps.at.arg()),
        None => (codes.arg(), exps.arg()),
    };
    ctx.fire(
        Fire::at("gather/embed.metal", entry)
            .apply(Grid::of(elementwise_rows(OP, width, slices)?, [256, 1, 1])),
        &[
            ids.arg(),
            codes,
            exps,
            y.arg_mut(),
            stated(OP, width)?.arg(),
            stated(OP, vocab)?.arg(),
            codes_at,
            exps_at,
            block_rows,
            hits,
            counting,
            stated(OP, offset)?.arg(),
        ],
    )
}

pub fn embed_concat_mb_4bit(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Bank,
    rows: Option<BankRows>,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let (slices, width) = concat_slices(OP, ids, y)?;
    gather_mb_4bit(ctx, OP, ids, table, rows, vocab, y, slices, width)
}

pub fn split_qkv(
    ctx: &Ctx<'_>,
    packed: Tensor,
    q_width: u32,
    kv_width: u32,
    q: Tensor,
    k: Tensor,
    v: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.split_qkv";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "split_qkv_bf16" });
    ctx.fire(
        Fire::at("gather/split_qkv.metal", entry).apply(Grid::of(
            elementwise_rows(OP, packed.width, packed.rows)?,
            [256, 1, 1],
        )),
        &[
            packed.arg(),
            q.arg_mut(),
            k.arg_mut(),
            v.arg_mut(),
            q_width.arg(),
            kv_width.arg(),
        ],
    )
}

/// A packed row of `heads[0]` queries and `heads[1]` keys, `widths[0]` wide,
/// and as many values, `widths[1]` wide, cut into heads `head_dim` wide, each
/// zero past its width.
#[allow(clippy::too_many_arguments)]
pub fn split_qkv_padded(
    ctx: &Ctx<'_>,
    packed: Tensor,
    heads: [u32; 2],
    widths: [u32; 2],
    head_dim: u32,
    q: Tensor,
    k: Tensor,
    v: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.split_qkv_padded";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "split_qkv_padded_bf16" });
    debug_assert_eq!(
        packed.width,
        (heads[0] + heads[1]) * widths[0] + heads[1] * widths[1]
    );
    debug_assert!(widths[0] <= head_dim && widths[1] <= head_dim);
    ctx.fire(
        Fire::at("gather/split_qkv.metal", entry).apply(Grid::of(
            elementwise_rows(OP, (heads[0] + 2 * heads[1]) * head_dim, packed.rows)?,
            [256, 1, 1],
        )),
        &[
            packed.arg(),
            q.arg_mut(),
            k.arg_mut(),
            v.arg_mut(),
            heads[0].arg(),
            heads[1].arg(),
            widths[0].arg(),
            widths[1].arg(),
            head_dim.arg(),
        ],
    )
}

/// The fire [`split_rows`] launches for bf16 rows: what a load builds for
/// a product whose split it lands at some row counts and copies at others
/// (`linear::gemm::Out::Split`).
#[must_use]
pub fn split_rows_bf16_fire() -> Fire {
    Fire::at("gather/deinterleave.metal", "split_rows_b16")
}

pub fn split_rows(
    ctx: &Ctx<'_>,
    x: Tensor,
    width: u32,
    left: Tensor,
    right: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.split_rows";
    // A cut moves its elements' bits, whatever they mean.
    let entry = [
        "split_rows_b8",
        "split_rows_b16",
        "split_rows_b32",
        "split_rows_b64",
    ][moved(OP, x.dtype)?];
    // Either half may be empty, the row it cuts not.
    nonzero(OP, "the row this cut halves", x.width)?;
    debug_assert_eq!(
        left.width, width,
        "the left half is the width this cut states"
    );
    debug_assert_eq!(
        left.width + right.width,
        x.width,
        "the two halves cover the packed row"
    );
    ctx.fire(
        Fire::at("gather/deinterleave.metal", entry).apply(Grid::of(
            elementwise_rows(OP, x.width, x.rows)?,
            [256, 1, 1],
        )),
        &[
            x.arg(),
            left.arg_mut(),
            right.arg_mut(),
            stated(OP, left.width)?.arg(),
            stated(OP, right.width)?.arg(),
        ],
    )
}

pub fn concat_cols(ctx: &Ctx<'_>, xs: &[Tensor], y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.concat_cols";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "place_cols_bfloat16",
        F16 => "place_cols_bfloat16",
        F32 => "place_cols_float32",
        I32 => "place_cols_int32",
    });
    let total: u32 = xs.iter().map(|x| x.width).sum();
    if total != y.width || xs.iter().any(|x| x.dtype != y.dtype || x.rows < y.rows) {
        return Err(refuse(
            OP,
            "the inputs share the output's element and rows, and their widths sum to its",
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    let mut at = 0u32;
    for x in xs {
        if x.width > 0 {
            ctx.fire(
                Fire::at("gather/deinterleave.metal", entry).apply(Grid::of(
                    elementwise_rows(OP, x.width, y.rows)?,
                    [256, 1, 1],
                )),
                &[
                    x.arg(),
                    y.arg_mut(),
                    stated(OP, y.width)?.arg(),
                    stated(OP, at)?.arg(),
                    stated(OP, x.width)?.arg(),
                ],
            )?;
        }
        at += x.width;
    }
    Ok(())
}

pub fn slice(ctx: &Ctx<'_>, x: Tensor, offset: u32, width: u32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.slice";
    let entry = [
        "select_slice_b8",
        "select_slice_b16",
        "select_slice_b32",
        "select_slice_b64",
    ][moved(OP, x.dtype)?];
    nonzero(OP, "slice width", width)?;
    debug_assert_eq!(
        y.width, width,
        "the sliced output is the width the statement states"
    );
    if offset.checked_add(width).is_none_or(|end| end > x.width) {
        return Err(refuse(
            OP,
            format!(
                "slice {offset}..{} exceeds row width {}",
                u64::from(offset) + u64::from(width),
                x.width
            ),
        ));
    }
    ctx.fire(
        Fire::at("gather/deinterleave.metal", entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, x.width)?.arg(),
            stated(OP, offset)?.arg(),
            stated(OP, width)?.arg(),
        ],
    )
}

/// Each row of `x` read as `dims`, its axes permuted by `perm`: axis `o` of
/// `y`'s row is axis `perm[o]` of `x`'s. At most four axes.
pub fn transpose(
    ctx: &Ctx<'_>,
    x: Tensor,
    dims: &[u32],
    perm: &[u8],
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.transpose";
    let entry = [
        "transpose_row_b8",
        "transpose_row_b16",
        "transpose_row_b32",
        "transpose_row_b64",
    ][moved(OP, x.dtype)?];
    let rank = dims.len();
    if !(1..=4).contains(&rank) {
        return Err(refuse(OP, format!("{rank} axes a row (1 to 4)")));
    }
    if perm.len() != rank || (0..rank).any(|axis| !perm.contains(&(axis as u8))) {
        return Err(refuse(
            OP,
            format!("{perm:?} is no permutation of {rank} axes"),
        ));
    }
    let width = dims.iter().try_fold(1u32, |n, &d| n.checked_mul(d));
    if width != Some(x.width) || y.width != x.width || y.rows != x.rows || y.dtype != x.dtype {
        return Err(refuse(
            OP,
            format!(
                "rows of {dims:?} from {} of {} {:?} to {} of {} {:?}",
                x.rows, x.width, x.dtype, y.rows, y.width, y.dtype
            ),
        ));
    }
    let (mut shape, mut strides) = ([1i32; 4], [0i32; 4]);
    for (o, &axis) in perm.iter().enumerate() {
        let axis = usize::from(axis);
        shape[4 - rank + o] = stated(OP, dims[axis])?;
        strides[4 - rank + o] = stated(OP, dims[axis + 1..].iter().product())?;
    }
    let last = shape[3].unsigned_abs();
    ctx.fire(
        Fire::at("gather/deinterleave.metal", entry).apply(Grid::of(
            [
                nonzero(OP, "the row width", last)?,
                y.width / last,
                nonzero(OP, "rows", y.rows)?,
            ],
            [last.min(64), (y.width / last).min(4), 1],
        )),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, x.width)?.arg(),
            shape[1].arg(),
            shape[2].arg(),
            shape[3].arg(),
            strides[0].arg(),
            strides[1].arg(),
            strides[2].arg(),
            strides[3].arg(),
        ],
    )
}

fn affine_point(op: &'static str, group: i32, bits: i32) -> Result<usize, Error> {
    let g = match group {
        32 => 0,
        64 => 1,
        128 => 2,
        _ => {
            return Err(unstamped(
                op,
                format!("no affine point at group size {group}"),
            ));
        }
    };
    let b = match bits {
        2 => 0,
        4 => 1,
        8 => 2,
        _ => {
            return Err(unstamped(
                op,
                format!("no affine point at bit width {bits}"),
            ));
        }
    };
    Ok(g * 3 + b)
}

pub fn embed_gather_mb_4bit(
    ctx: &Ctx<'_>,
    ids: Tensor,
    table: Bank,
    rows: Option<BankRows>,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(
        ids.rows, y.rows,
        "the token ids handed over are the rows this gather lands"
    );
    gather_mb_4bit(ctx, OP, ids, table, rows, vocab, y, y.rows, y.width)
}

#[allow(clippy::too_many_arguments)]
fn gather_mb_4bit(
    ctx: &Ctx<'_>,
    op: &'static str,
    ids: Tensor,
    table: Bank,
    rows: Option<BankRows>,
    vocab: u32,
    y: Tensor,
    slices: u32,
    width: u32,
) -> Result<(), Error> {
    const ENTRIES: [&str; 9] = [
        "embed_gather_mb_4bit_bfloat16_gs_32_b_2",
        "embed_gather_mb_4bit_bfloat16_gs_32_b_4",
        "embed_gather_mb_4bit_bfloat16_gs_32_b_8",
        "embed_gather_mb_4bit_bfloat16_gs_64_b_2",
        "embed_gather_mb_4bit_bfloat16_gs_64_b_4",
        "embed_gather_mb_4bit_bfloat16_gs_64_b_8",
        "embed_gather_mb_4bit_bfloat16_gs_128_b_2",
        "embed_gather_mb_4bit_bfloat16_gs_128_b_4",
        "embed_gather_mb_4bit_bfloat16_gs_128_b_8",
    ];
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{op}` gathers by i32 token ids");
    nonzero(op, "the row count this embedding table states", vocab)?;
    let Some(biases) = table.biases else {
        return Err(unstamped(
            op,
            format!(
                "the table is a symmetric {}-bit bank in groups of {}, and \
                 `embed_gather.metal` stamps the affine gather alone",
                table.bits, table.group
            ),
        ));
    };
    let point = affine_point(
        op,
        i32::try_from(table.group).unwrap_or(i32::MAX),
        i32::try_from(table.bits).unwrap_or(i32::MAX),
    )?;
    let _ = y;
    ctx.fire(
        Fire::at("gather/embed_gather.metal", ENTRIES[point])
            .apply(Grid::of(elementwise_rows(op, width, slices)?, [256, 1, 1])),
        &[
            table.codes.arg(),
            table.scales.arg(),
            biases.arg(),
            ids.arg(),
            y.arg_mut(),
            stated(op, width)?.arg(),
            stated(op, vocab)?.arg(),
            match rows {
                Some(rows) => rows.codes.arg(),
                None => ctx.absent()?,
            },
            match rows {
                Some(rows) => rows.scales.arg(),
                None => ctx.absent()?,
            },
            match rows {
                Some(rows) => rows.biases.arg(),
                None => ctx.absent()?,
            },
            match rows {
                Some(rows) => stated(
                    op,
                    nonzero(op, "a row table's rows a block", rows.block_rows)?,
                )?
                .arg(),
                None => 0i32.arg(),
            },
            match rows.and_then(|rows| rows.hits) {
                Some(hits) => hits.arg_mut(),
                None => ctx.absent()?,
            },
            i32::from(rows.is_some_and(|rows| rows.hits.is_some())).arg(),
        ],
    )
}

fn move_rows(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    wide: Tensor,
    tight: Tensor,
    index: Tensor,
    args: [Tensor; 2],
) -> Result<(), Error> {
    if index.dtype != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire rows this copy is handed are {:?}, and it reads an i32 row map",
                index.dtype
            ),
        ));
    }
    if index.rows != tight.rows {
        return Err(refuse(
            op,
            format!("{} rows to move and {} rows named", tight.rows, index.rows),
        ));
    }
    if wide.dtype != tight.dtype || wide.width != tight.width {
        return Err(refuse(
            op,
            format!(
                "the fire-wide rectangle is {} x {:?} and the compacted one {} x {:?}; \
                 a row copy does not reshape",
                wide.width, wide.dtype, tight.width, tight.dtype
            ),
        ));
    }
    let rows = nonzero(op, "rows to move", tight.rows)?;
    let width = nonzero(op, "the width of a row this copy moves", tight.width)?;
    ctx.fire(
        Fire::at("gather/rows.metal", entry)
            .apply(Grid::of(elementwise_rows(op, width, rows)?, [256, 1, 1])),
        &[
            args[0].arg(),
            args[1].arg_mut(),
            index.arg(),
            width.arg(),
            rows.arg(),
        ],
    )
}

pub fn gather_rows(ctx: &Ctx<'_>, wide: Tensor, index: Tensor, tight: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.rows";
    let entry = dtype_dispatch!(OP, tight.dtype, {
        Bf16 => "row_gather_bfloat16",
        F16 => "row_gather_bfloat16",
        F32 => "row_gather_float32",
        I32 => "row_gather_int32",
    });
    move_rows(ctx, OP, entry, wide, tight, index, [wide, tight])
}

pub fn scatter_rows(
    ctx: &Ctx<'_>,
    tight: Tensor,
    index: Tensor,
    wide: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.scatter_rows";
    let entry = dtype_dispatch!(OP, tight.dtype, {
        Bf16 => "row_scatter_bfloat16",
        F16 => "row_scatter_bfloat16",
        F32 => "row_scatter_float32",
    });
    move_rows(ctx, OP, entry, wide, tight, index, [tight, wide])
}

#[allow(clippy::too_many_arguments)]
fn permute_rows(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    x: Tensor,
    perm: Tensor,
    o: Tensor,
    args: [Tensor; 2],
    rows: u32,
) -> Result<(), Error> {
    if perm.dtype != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the permutation is {:?}, and a row map is i32 — one row named per moved row",
                perm.dtype
            ),
        ));
    }
    let rows = nonzero(op, "rows to move", rows)?;
    if u64::from(perm.rows) * u64::from(perm.width) < u64::from(rows) {
        return Err(refuse(
            op,
            format!(
                "the permutation is {} x {} and this launch moves {rows} rows",
                perm.rows, perm.width
            ),
        ));
    }
    if x.dtype != o.dtype || x.width != o.width {
        return Err(refuse(
            op,
            format!(
                "the source rectangle is {} x {:?} and the destination {} x {:?}; a row \
                 permutation does not reshape",
                x.width, x.dtype, o.width, o.dtype
            ),
        ));
    }
    let width = nonzero(op, "the width of a row this permutation moves", o.width)?;
    ctx.fire(
        Fire::at("gather/rows.metal", entry)
            .apply(Grid::of(elementwise_rows(op, width, rows)?, [256, 1, 1])),
        &[
            args[0].arg(),
            args[1].arg_mut(),
            perm.arg(),
            width.arg(),
            rows.arg(),
        ],
    )
}

pub fn pack_rows(ctx: &Ctx<'_>, x: Tensor, perm: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.pack_rows";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "row_gather_bfloat16",
        F16 => "row_gather_bfloat16",
        F32 => "row_gather_float32",
    });
    permute_rows(ctx, OP, entry, x, perm, o, [x, o], o.rows)
}

pub fn unpack_rows(ctx: &Ctx<'_>, x: Tensor, perm: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.unpack_rows";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "row_scatter_bfloat16",
        F16 => "row_scatter_bfloat16",
        F32 => "row_scatter_float32",
    });
    permute_rows(ctx, OP, entry, x, perm, o, [x, o], x.rows)
}

/// Each lane's rows of `x`, those `bounds` (`[lanes, 2]`) states for its seat,
/// `[first, end)`, pooled to one f32 row of `y` (`poem_ir::Pooling::code`);
/// zeros for a lane of none.
pub fn segment_pool(
    ctx: &Ctx<'_>,
    x: Tensor,
    bounds: Tensor,
    pooling: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.segment_pool";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "segment_pool_bfloat16",
        F32 => "segment_pool_float32",
    });
    if bounds.dtype != Dtype::I32
        || bounds.width != 2
        || y.dtype != Dtype::F32
        || y.width != x.width
    {
        return Err(refuse(
            OP,
            format!(
                "a pair of i32 bounds a lane pools {} columns to as many f32 ones, and these are \
                 {} of {:?} and {} columns of {:?}",
                x.width, bounds.width, bounds.dtype, y.width, y.dtype
            ),
        ));
    }
    ctx.fire(
        Fire::at("gather/rows.metal", entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            x.arg(),
            bounds.arg(),
            y.arg_mut(),
            stated(OP, x.width)?.arg(),
            stated(OP, x.rows)?.arg(),
            stated(OP, bounds.rows)?.arg(),
            stated(OP, pooling)?.arg(),
        ],
    )
}

fn fold_extent(op: &'static str, x: Tensor, side: u32) -> Result<(u32, u32), Error> {
    nonzero(op, "the folding square's side", side)?;
    nonzero(op, "the folded row's width", x.width)?;
    let block = side.checked_mul(side).ok_or_else(|| {
        refuse(
            op,
            format!("a {side}-wide folding square has no row count that fits a u32"),
        )
    })?;
    if x.rows < block {
        return Err(refuse(
            op,
            format!(
                "{} rows do not fill one {side}x{side} fold, and a fold with no whole block \
                 would leave the destination unwritten",
                x.rows
            ),
        ));
    }
    Ok((block, x.rows / block))
}

pub fn pool_rows(ctx: &Ctx<'_>, x: Tensor, side: u32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.pool_rows";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "pool_rows_bfloat16" });
    debug_assert_eq!(y.dtype, x.dtype, "`{OP}` pools into the element it reads");

    let (block, out) = fold_extent(OP, x, side)?;
    if y.width != x.width {
        return Err(refuse(
            OP,
            format!(
                "the source rows are {} wide and the destination's are {}; a pool folds rows \
                 and never a row",
                x.width, y.width
            ),
        ));
    }
    if y.rows < out {
        return Err(refuse(
            OP,
            format!(
                "{} source rows fold into {out} pooled rows and the destination holds {}",
                x.rows, y.rows
            ),
        ));
    }
    let lanes = elementwise_rows(OP, x.width, out)?;
    ctx.fire(
        Fire::at("gather/fold.metal", entry).apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, x.width)?.arg(),
            stated(OP, block)?.arg(),
        ],
    )
}

pub fn merge_rows(ctx: &Ctx<'_>, x: Tensor, side: u32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.merge_rows";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "merge_rows_bfloat16" });
    debug_assert_eq!(y.dtype, x.dtype, "`{OP}` merges into the element it reads");

    let (block, out) = fold_extent(OP, x, side)?;
    let merged = block.checked_mul(x.width).ok_or_else(|| {
        refuse(
            OP,
            format!(
                "{block} rows of {} do not concatenate into a row that fits a u32",
                x.width
            ),
        )
    })?;
    if y.width != merged {
        return Err(refuse(
            OP,
            format!(
                "{block} rows of {} concatenate into {merged}, and the destination's rows \
                 are {} wide",
                x.width, y.width
            ),
        ));
    }
    if y.rows < out {
        return Err(refuse(
            OP,
            format!(
                "{} source rows fold into {out} merged rows and the destination holds {}",
                x.rows, y.rows
            ),
        ));
    }
    let lanes = elementwise_rows(OP, merged, out)?;
    ctx.fire(
        Fire::at("gather/fold.metal", entry).apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[x.arg(), y.arg_mut(), stated(OP, merged)?.arg()],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pixels(
    ctx: &Ctx<'_>,
    x: Tensor,
    patch: u32,
    mean: [f32; 3],
    std: [f32; 3],
    channel_major: bool,
    temporal: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.pixels";
    let entry = dtype_dispatch!(
        OP,
        y.dtype,
        { Bf16 => "pixels_bfloat16", F32 => "pixels_float32" }
    );
    if x.dtype != Dtype::U8 {
        return Err(refuse(
            OP,
            format!("pixel rows are u8 bytes, not {:?}", x.dtype),
        ));
    }
    let in_width = 3 * patch * patch;
    if x.width != in_width || y.width != temporal * in_width || y.rows < x.rows {
        return Err(refuse(
            OP,
            format!(
                "{} x {} pixel rows of {patch} x {patch} patches do not land as {} x {} rows \
                 repeated {temporal} times",
                x.rows, x.width, y.rows, y.width
            ),
        ));
    }
    if std.contains(&0.0) {
        return Err(refuse(OP, "a channel's std is zero"));
    }
    let lanes = elementwise_rows(OP, y.width, x.rows)?;
    let order: i32 = if channel_major { 0 } else { 1 };
    ctx.fire(
        Fire::at("gather/pixels.metal", entry).apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, patch)?.arg(),
            stated(OP, y.width)?.arg(),
            order.arg(),
            mean[0].arg(),
            mean[1].arg(),
            mean[2].arg(),
            std[0].arg(),
            std[1].arg(),
            std[2].arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn grid_taps(
    ctx: &Ctx<'_>,
    positions: Tensor,
    grids: Tensor,
    segments: Tensor,
    kind: u32,
    side: u32,
    ids: Tensor,
    weights: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.grid_taps";
    let taps: u32 = if kind == 1 { 2 } else { 4 };
    if positions.dtype != Dtype::I32 || grids.dtype != Dtype::I32 || segments.dtype != Dtype::I32 {
        return Err(refuse(OP, "positions, grids and segments are i32"));
    }
    if positions.width != 3 || grids.width != 3 {
        return Err(refuse(OP, "positions and grids are three wide"));
    }
    if ids.width != taps || weights.width != taps || ids.rows < positions.rows {
        return Err(refuse(
            OP,
            format!(
                "{taps} taps a row, and the destinations are {} x {} and {} x {}",
                ids.rows, ids.width, weights.rows, weights.width
            ),
        ));
    }
    let images = segments.rows.saturating_sub(1);
    if images == 0 || positions.rows == 0 {
        return Ok(());
    }
    let kind = stated(OP, kind)?;
    let lanes = [positions.rows, 1, 1];
    ctx.fire(
        Fire::at("gather/grid_taps.metal", "grid_taps")
            .apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[
            positions.arg(),
            grids.arg(),
            segments.arg(),
            ids.arg_mut(),
            weights.arg_mut(),
            kind.arg(),
            stated(OP, side)?.arg(),
            stated(OP, images)?.arg(),
        ],
    )
}

pub fn scatter_live_rows(
    ctx: &Ctx<'_>,
    src: Tensor,
    routes: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.scatter_live_rows";
    let entry = dtype_dispatch!(OP, src.dtype, {
        Bf16 => "row_scatter_live_bfloat16",
        F32 => "row_scatter_live_float32",
    });
    move_rows(ctx, OP, entry, y, src, routes, [src, y])
}

pub fn embed_weighted(
    ctx: &Ctx<'_>,
    ids: Tensor,
    weights: Tensor,
    table: Tensor,
    vocab: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let entry = dtype_dispatch!(OP, table.dtype, { Bf16 => "embed_weighted_bfloat16" });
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
                "the interpolation weights are {:?}, and this gather reads f32 — they are the \
                 preprocessor's arithmetic and not the activation's",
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
    if ids.rows != y.rows {
        return Err(refuse(
            OP,
            format!(
                "{} rows of taps land {} rows; a gather answers one row per index row",
                ids.rows, y.rows
            ),
        ));
    }
    let taps = stated(OP, nonzero(OP, "the taps per row", ids.width)?)?;
    let vocab = stated(OP, nonzero(OP, "the table's row count", vocab)?)?;
    ctx.fire(
        Fire::at("gather/embed_weighted.metal", entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [256, 1, 1],
        )),
        &[
            ids.arg(),
            weights.arg(),
            table.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            vocab.arg(),
            taps.arg(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kernels_metal::probe::Probe;

    fn bf16(buf: u32, rows: u32, width: u32) -> Tensor {
        Tensor::new(buf, rows, width, Dtype::Bf16)
    }

    fn map(rows: u32) -> Tensor {
        Tensor::new(7, rows, 1, Dtype::I32)
    }

    fn u4_bank(vocab: u32, width: u32) -> Bank {
        Bank {
            mpp_codes: None,
            gains: None,
            codes: Tensor::new(10, vocab, width / 8, Dtype::U32),
            scales: Tensor::new(11, vocab, width / 32, Dtype::Bf16),
            biases: Some(Tensor::new(12, vocab, width / 32, Dtype::Bf16)),
            group: 32,
            bits: 4,
            ld: width,
        }
    }

    #[test]
    fn gather_every_case() {
        a_banked_table_of_no_rows_is_refused_by_name();
        a_row_map_that_is_not_an_i32_vector_is_refused_by_name();
        a_map_that_names_a_different_number_of_rows_is_refused_by_name();
        a_copy_does_not_reshape();
        an_element_with_no_instantiation_is_refused_by_dtype();
        a_rectangle_thinner_than_one_block_is_refused_by_name();
        a_destination_of_the_wrong_width_is_refused_in_the_folds_own_words();
        a_destination_too_short_for_the_blocks_is_refused_by_name();
    }

    fn a_banked_table_of_no_rows_is_refused_by_name() {
        let probe = Probe::default();
        let why = embed_gather_mb_4bit(
            &probe,
            Tensor::new(3, 8, 1, Dtype::I32),
            u4_bank(4096, 64),
            None,
            0,
            bf16(2, 8, 64),
        )
        .expect_err("a table of no rows");
        assert!(
            format!("{why}").contains("row count this embedding table states"),
            "{why}"
        );
        assert!(probe.fires().is_empty());
    }

    fn a_row_map_that_is_not_an_i32_vector_is_refused_by_name() {
        let probe = Probe::default();
        let why = scatter_rows(
            &probe,
            bf16(2, 8, 64),
            Tensor::new(7, 8, 1, Dtype::U32),
            bf16(1, 64, 64),
        )
        .expect_err("the row map is i32 on both planes");
        assert!(format!("{why}").contains("i32 row map"), "{why}");
        assert!(probe.fires().is_empty());
    }

    fn a_map_that_names_a_different_number_of_rows_is_refused_by_name() {
        let probe = Probe::default();
        let why = gather_rows(&probe, bf16(1, 64, 64), map(7), bf16(2, 8, 64))
            .expect_err("eight rows to move and seven named");
        assert!(format!("{why}").contains("rows named"), "{why}");
    }

    fn a_copy_does_not_reshape() {
        let probe = Probe::default();
        let why = gather_rows(&probe, bf16(1, 64, 128), map(8), bf16(2, 8, 64))
            .expect_err("a row copy does not reshape");
        assert!(format!("{why}").contains("does not reshape"), "{why}");
    }

    fn an_element_with_no_instantiation_is_refused_by_dtype() {
        let probe = Probe::default();
        let why = gather_rows(
            &probe,
            Tensor::new(1, 64, 8, Dtype::U8),
            map(8),
            Tensor::new(2, 8, 8, Dtype::U8),
        )
        .expect_err("this plane stamps the row copy for elements of 16 and 32 bits");
        assert!(matches!(why, Error::DtypeUnsupported { .. }), "{why}");
    }

    fn a_rectangle_thinner_than_one_block_is_refused_by_name() {
        let probe = Probe::default();
        let why = pool_rows(&probe, bf16(1, 8, 64), 3, bf16(2, 8, 64))
            .expect_err("eight rows do not fill one 3x3 fold");
        assert!(
            format!("{why}").contains("do not fill one 3x3 fold"),
            "{why}"
        );

        let merged = merge_rows(&probe, bf16(1, 3, 64), 2, bf16(2, 8, 256))
            .expect_err("three rows do not fill one 2x2 fold");
        assert!(
            format!("{merged}").contains("do not fill one 2x2 fold"),
            "{merged}"
        );
        assert!(probe.fires().is_empty());
    }

    fn a_destination_of_the_wrong_width_is_refused_in_the_folds_own_words() {
        let probe = Probe::default();
        let pooled = pool_rows(&probe, bf16(1, 36, 64), 3, bf16(2, 4, 128))
            .expect_err("a pool does not widen a row");
        assert!(format!("{pooled}").contains("never a row"), "{pooled}");

        let merged = merge_rows(&probe, bf16(1, 36, 64), 3, bf16(2, 4, 64))
            .expect_err("a merge does widen a row, by exactly side²");
        assert!(
            format!("{merged}").contains("concatenate into 576"),
            "{merged}"
        );
    }

    fn a_destination_too_short_for_the_blocks_is_refused_by_name() {
        let probe = Probe::default();
        let why = pool_rows(&probe, bf16(1, 90, 64), 3, bf16(2, 4, 64))
            .expect_err("ten pooled rows do not fit four");
        assert!(
            format!("{why}").contains("the destination holds 4"),
            "{why}"
        );
    }
}
