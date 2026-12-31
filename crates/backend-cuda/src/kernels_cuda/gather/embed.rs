//! Host-only: fallback launcher and tests for `kernels/cuda/gather/embed.cu`
//! (owned on CUDA by `kernels/cuda/gather/gather.poem`).

#![allow(unsafe_code)]
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, aligned16, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::linear::moe::RowTable;
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

const FILE: &str = "gather/embed.cu";

/// The elements of `dtype` a gather moves at once: 16 bytes.
fn vec_width(dtype: Dtype) -> u32 {
    128 / dtype.bits() as u32
}

fn vectorisable(hidden: u32, dtype: Dtype, table: u64, y: u64) -> bool {
    hidden.is_multiple_of(vec_width(dtype)) && aligned16(table) && aligned16(y)
}

pub fn embed(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    embed_tabled(ctx, ids, table, RowTable::RESIDENT, vocab, y)
}

/// [`embed`] of a PTQ1_0 table (`g128_t3_f16_n`), its rows' ternary blocks
/// decoded to bf16 as they land.
pub fn embed_ptq1_0(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(table.dtype, Dtype::Ptq1_0, "a ternary table");
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    let hidden = nonzero(OP, "the embedded row's width", y.width)?;
    if table.width != hidden || !hidden.is_multiple_of(128) {
        return Err(refuse(
            OP,
            format!(
                "a PTQ1_0 table {} wide lands {hidden}-wide rows: its rows are whole \
                 128-weight blocks of them",
                table.width
            ),
        ));
    }
    let vocab = stated(OP, nonzero(OP, "the embedding table's row count", vocab)?)?;
    let rows = nonzero(OP, "rows", y.rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::gather::embed_ptq1_0"))
            .apply(Launch::grid([rows, hidden / 128, 1], [128, 1, 1])),
        &[
            ids.arg(),
            table.arg(),
            y.arg(),
            stated(OP, hidden)?.arg(),
            vocab.arg(),
            ctx.stage(),
        ],
    )
}

/// The bits and the super-block's bytes of a GGUF K-quant an import keeps
/// stored as it is (`Dtype::U2g16k`, `I3g16k`: llama.cpp's Q2_K and Q3_K;
/// the wider ones land in affine codes); `None` for any other dtype.
#[must_use]
pub fn k_quant_block(dtype: Dtype) -> Option<(u32, u32)> {
    Some(match dtype {
        Dtype::U2g16k => (2, 84),
        Dtype::I3g16k => (3, 110),
        _ => return None,
    })
}

/// [`embed`] of a GGUF K-quant table stored as it is ([`k_quant_block`]),
/// its rows' super-blocks decoded to bf16 as they land: the tied table a
/// head reads as stored stays once in memory.
pub fn embed_kquant(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let Some((bits, block_bytes)) = k_quant_block(table.dtype) else {
        return Err(refuse(
            OP,
            format!("a {:?} table is no GGUF K-quant", table.dtype),
        ));
    };
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    let hidden = nonzero(OP, "the embedded row's width", y.width)?;
    let blocks = hidden / 256;
    if !hidden.is_multiple_of(256) || table.width != blocks * block_bytes {
        return Err(refuse(
            OP,
            format!(
                "a {:?} table of {}-byte rows lands {hidden}-wide rows: its rows are \
                 whole 256-weight super-blocks of {block_bytes} bytes",
                table.dtype, table.width
            ),
        ));
    }
    let (table_rows, offset, band) = vocab_band(OP, ctx, vocab, table.rows)?;
    let rows = nonzero(OP, "rows", y.rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::gather::embed_kquant<{bits}, {block_bytes}>"),
        ))
        .apply(Launch::grid([rows, blocks, 1], [256, 1, 1])),
        &[
            ids.arg(),
            table.arg(),
            y.arg(),
            stated(OP, hidden)?.arg(),
            table_rows.arg(),
            offset.arg(),
            band.arg(),
            ctx.stage(),
        ],
    )
}

/// The ids a stored table of `rows` rows reads of a `vocab`-id table, as the
/// decoding gathers take them: the whole table (its rows, no offset, no
/// band), or a rank's band of whole rows (`rows` from the rank's offset),
/// which lands zeros for the other bands' ids.
fn vocab_band(
    op: &'static str,
    ctx: &Ctx,
    vocab: u32,
    rows: u32,
) -> Result<(i32, i32, i32), Error> {
    let vocab = nonzero(op, "the embedding table's row count", vocab)?;
    let rows = nonzero(op, "the table's rows", rows)?;
    if rows >= vocab {
        return Ok((stated(op, vocab)?, 0, 0));
    }
    if !vocab.is_multiple_of(rows) {
        return Err(refuse(
            op,
            format!("a {rows}-row band does not cut a {vocab}-id table into whole bands"),
        ));
    }
    let offset = comm_rank(ctx, op)?.saturating_mul(rows);
    Ok((stated(op, rows)?, stated(op, offset)?, stated(op, rows)?))
}

/// [`embed`] of an offset-binary table (`Dtype::I4g32`, `I8g32`: GGUF's
/// Q4_0 and Q8_0 as they land), its codes beside one f16 gain a 32-weight
/// group, each weight decoded as it lands.
pub fn embed_offset_binary(
    ctx: &Ctx,
    ids: Tensor,
    codes: Tensor,
    gains: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let bits: u32 = match codes.dtype {
        Dtype::I4g32 => 4,
        Dtype::I8g32 => 8,
        other => {
            return Err(refuse(
                OP,
                format!("{other:?} codes are no offset-binary table"),
            ));
        }
    };
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    let hidden = nonzero(OP, "the embedded row's width", y.width)?;
    let code_width = if bits == 4 { hidden / 2 } else { hidden };
    if !hidden.is_multiple_of(32)
        || codes.width != code_width
        || gains.width != hidden / 32 * 2
        || gains.rows != codes.rows
    {
        return Err(refuse(
            OP,
            format!(
                "a {:?} table of {}-byte code rows and {}-byte gain rows does not land \
                 {hidden}-wide rows of {vocab} ids",
                codes.dtype, codes.width, gains.width
            ),
        ));
    }
    let (table_rows, offset, band) = vocab_band(OP, ctx, vocab, codes.rows)?;
    let rows = nonzero(OP, "rows", y.rows)?;
    let total = u64::from(rows) * u64::from(hidden);
    let lanes = u32::try_from(total).map_err(|_| {
        refuse(
            OP,
            format!("{total} elements do not fit a 32-bit launch extent"),
        )
    })?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::gather::embed_offset_binary<{bits}>"),
        ))
        .apply(Launch::flat(lanes, BLOCK)),
        &[
            ids.arg(),
            codes.arg(),
            gains.arg(),
            y.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, hidden)?.arg(),
            table_rows.arg(),
            offset.arg(),
            band.arg(),
            ctx.stage(),
        ],
    )
}

/// [`embed`] over a table whose row blocks lie where `rows` says (the weight
/// cache's: a block in a pool slot, or in the mapped host copy), each read a
/// plain load. A null row table is the contiguous `table`.
pub fn embed_tabled(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    rows_at: RowTable,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    // A row moves as its elements' bits, and lands at the table's width.
    let t = dtype_dispatch!(OP, table.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    if y.dtype != table.dtype {
        return Err(refuse(
            OP,
            format!(
                "a {:?} table lands {:?} rows; a gather moves its rows as they are",
                table.dtype, y.dtype
            ),
        ));
    }
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    // A token's ids (`[tokens, fan]`) land a row each.
    let fan = ids.width.max(1);
    debug_assert_eq!(
        ids.rows * fan,
        y.rows,
        "the token ids handed over are the rows this gather lands"
    );
    let vocab = stated(OP, nonzero(OP, "the embedding table's row count", vocab)?)?;
    let hidden = stated(OP, nonzero(OP, "the embedded row's width", y.width)?)?;
    let rows = stated(OP, nonzero(OP, "rows", y.rows)?)?;

    let vec = vectorisable(y.width, table.dtype, table.ptr, y.ptr);
    let per_row = if vec {
        y.width / vec_width(table.dtype)
    } else {
        y.width
    };
    let total = u64::from(y.rows) * u64::from(per_row);
    let blocks = u32::try_from(total.div_ceil(u64::from(BLOCK)))
        .map_err(|_| refuse(OP, format!("{total} gather lanes do not fit a 32-bit grid")))?;
    let instantiation = format!("::pie::gather::embed<::pie::{vec}_type::value, {t}>");
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &instantiation)).apply(Launch::grid([blocks, 1, 1], [BLOCK, 1, 1])),
        &[
            ids.arg(),
            table.arg(),
            y.arg(),
            hidden.arg(),
            vocab.arg(),
            rows.arg(),
            stated(OP, per_row)?.arg(),
            ctx.stage(),
            crate::kernels_cuda::jit::ArgValue::Ptr(rows_at.table),
            stated(
                OP,
                nonzero(OP, "a row table's rows a block", rows_at.block_rows)?,
            )?
            .arg(),
            crate::kernels_cuda::jit::ArgValue::Ptr(rows_at.hits),
            stated(OP, fan)?.arg(),
        ],
    )
}

pub fn embed_vocab_shard(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed_vocab_shard";
    let t = dtype_dispatch!(OP, table.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    debug_assert_eq!(ids.rows, y.rows, "the ids handed over are the rows landed");
    let local = nonzero(OP, "this rank's band of the embedding table", table.rows)?;
    let hidden = stated(OP, nonzero(OP, "the embedded row's width", y.width)?)?;
    let rows = nonzero(OP, "rows", y.rows)?;
    let rank = comm_rank(ctx, OP)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::gather::embed_vocab_shard<{t}>"),
        ))
        .apply(Launch::grid([rows, 1, 1], [BLOCK, 1, 1])),
        &[
            ids.arg(),
            table.arg(),
            y.arg(),
            hidden.arg(),
            stated(OP, local)?.arg(),
            stated(OP, rank.saturating_mul(local))?.arg(),
            ctx.stage(),
        ],
    )
}

pub(crate) fn comm_rank(ctx: &Ctx, op: &'static str) -> Result<u32, Error> {
    if let Some(rank) = ctx.rank() {
        return Ok(rank);
    }
    let comm = ctx.comm(op)?;
    #[cfg(feature = "cuda")]
    {
        use cudarc::nccl::sys as nccl;
        let mut rank: i32 = 0;
        // SAFETY: `comm` is the live communicator this context fires its
        // collectives on; the out-parameter is a stack i32.
        let code = unsafe { nccl::ncclCommUserRank(comm.cast(), &mut rank) };
        crate::kernels_cuda::collective::answered(op, "ncclCommUserRank", code)?;
        Ok(u32::try_from(rank).unwrap_or(0))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = comm;
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

const BLOCK: u32 = 256;

pub fn embed_concat(
    ctx: &Ctx,
    ids: Tensor,
    table: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 rows");
    let t = dtype_dispatch!(OP, table.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let heads = nonzero(OP, "the hashed head count", ids.width)?;
    let width = nonzero(OP, "the table row width", table.width)?;
    debug_assert_eq!(
        y.width,
        heads * width,
        "the output row is every head's table row, side by side"
    );
    debug_assert_eq!(y.rows, ids.rows, "one output row per id row");
    let rows = nonzero(OP, "rows", ids.rows)?;
    let total = u64::from(rows) * u64::from(heads) * u64::from(width);
    let lanes = u32::try_from(total).map_err(|_| {
        refuse(
            OP,
            format!("{total} elements do not fit a 32-bit launch extent"),
        )
    })?;
    // a table the ranks split by row: this rank holds its band, the others' rows land zero
    let held = table.rows.min(vocab);
    let base = if held < vocab {
        comm_rank(ctx, OP)?.saturating_mul(held)
    } else {
        0
    };
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &format!("::pie::gather::embed_concat<{t}>")))
            .apply(Launch::flat(lanes, BLOCK)),
        &[
            ids.arg(),
            table.arg(),
            y.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, width)?.arg(),
            stated(OP, vocab)?.arg(),
            stated(OP, held)?.arg(),
            stated(OP, base)?.arg(),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn embed_concat_mlxu4(
    ctx: &Ctx,
    ids: Tensor,
    codes: Tensor,
    scales: Tensor,
    biases: Option<Tensor>,
    vocab: u32,
    seat: crate::kernels_cuda::linear::moe::GroupSeat,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 rows");
    let t = dtype_dispatch!(OP, y.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let Some(biases) = biases else {
        return Err(refuse(
            OP,
            "an mxfp4 table has no gather point on this plane; the affine \
             triplet is the packed landing this gather reads",
        ));
    };
    let heads = nonzero(OP, "the hashed head count", ids.width)?;
    if y.width == 0 || !y.width.is_multiple_of(heads) {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide output is not a whole number of {heads} head slices",
                y.width
            ),
        ));
    }
    let width = y.width / heads;
    let factor_rows = nonzero(OP, "the factor plane's rows", scales.rows)?;
    let per_row = scales.width / 2;
    if factor_rows != vocab || per_row == 0 || !width.is_multiple_of(per_row) {
        return Err(refuse(
            OP,
            format!(
                "a [{factor_rows} x {per_row}] factor plane does not group a \
                 [{vocab} x {width}] table"
            ),
        ));
    }
    let group = width / per_row;
    debug_assert_eq!(y.rows, ids.rows, "one output row per id row");
    let rows = nonzero(OP, "rows", ids.rows)?;
    let total = u64::from(rows) * u64::from(heads) * u64::from(width);
    let lanes = u32::try_from(total).map_err(|_| {
        refuse(
            OP,
            format!("{total} elements do not fit a 32-bit launch extent"),
        )
    })?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::gather::embed_concat_mlxu4<{t}>"),
        ))
        .apply(Launch::flat(lanes, BLOCK)),
        &[
            ids.arg(),
            codes.arg(),
            scales.arg(),
            biases.arg(),
            y.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, width)?.arg(),
            stated(OP, group)?.arg(),
            stated(OP, vocab)?.arg(),
            stated(OP, 0u32)?.arg(),
            crate::kernels_cuda::jit::ArgValue::Ptr(seat.cell),
            crate::kernels_cuda::jit::ArgValue::Ptr(seat.hits),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn embed_mlx_affine(
    ctx: &Ctx,
    ids: Tensor,
    codes: Tensor,
    scales: Tensor,
    biases: Option<Tensor>,
    vocab: u32,
    seat: crate::kernels_cuda::linear::moe::GroupSeat,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` gathers by i32 token ids");
    let t = dtype_dispatch!(OP, y.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let Some(biases) = biases else {
        return Err(refuse(
            OP,
            "an mxfp4 table has no gather point on this plane; the affine \
             triplet is the packed landing this gather reads",
        ));
    };
    let width = nonzero(OP, "the embedded row's width", y.width)?;
    let entry = if codes.width == width {
        "embed_concat_mlxu8"
    } else if codes.width * 2 == width {
        "embed_concat_mlxu4"
    } else {
        return Err(refuse(
            OP,
            format!(
                "a {}-byte code row stores a {width}-wide row at neither four \
                 nor eight bits",
                codes.width
            ),
        ));
    };
    let band = nonzero(OP, "the factor plane's rows", scales.rows)?;
    let per_row = scales.width / 2;
    let Some(group) = affine_band_group(vocab, band, width, per_row) else {
        return Err(refuse(
            OP,
            format!(
                "a [{band} x {per_row}] factor plane does not group a \
                 [{vocab} x {width}] table"
            ),
        ));
    };
    // A tensor-parallel vocab band gathers only its own ids and lands zeros for
    // the rest; the model's all-reduce after the embed sums the bands.
    let offset = if band < vocab {
        crate::kernels_cuda::gather::comm_rank(ctx, OP)?.saturating_mul(band)
    } else {
        0
    };
    debug_assert_eq!(y.rows, ids.rows, "one output row per id row");
    let rows = nonzero(OP, "rows", ids.rows)?;
    let total = u64::from(rows) * u64::from(width);
    let lanes = u32::try_from(total).map_err(|_| {
        refuse(
            OP,
            format!("{total} elements do not fit a 32-bit launch extent"),
        )
    })?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &format!("::pie::gather::{entry}<{t}>")))
            .apply(Launch::flat(lanes, BLOCK)),
        &[
            ids.arg(),
            codes.arg(),
            scales.arg(),
            biases.arg(),
            y.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, 1u32)?.arg(),
            stated(OP, width)?.arg(),
            stated(OP, group)?.arg(),
            stated(OP, band)?.arg(),
            stated(OP, offset)?.arg(),
            crate::kernels_cuda::jit::ArgValue::Ptr(seat.cell),
            crate::kernels_cuda::jit::ArgValue::Ptr(seat.hits),
            ctx.stage(),
        ],
    )
}

fn affine_band_group(vocab: u32, band: u32, width: u32, per_row: u32) -> Option<u32> {
    let whole_or_band = band == vocab || (band < vocab && vocab.is_multiple_of(band));
    (whole_or_band && per_row != 0 && width.is_multiple_of(per_row)).then(|| width / per_row)
}

// A hashed table stored e4m3 under one f32 scale (`Dtype::E4m3tensor`) or
// one ue8m0 exponent a 32 of each row (`Dtype::Mxfp8`), gathered and
// widened only at the rows its ids name, so the table stays at a byte a
// value on the device.

/// The heads `ids` names a row and each one's width of `y`.
fn head_width(op: &'static str, ids: Tensor, y: &Tensor) -> Result<(u32, u32), Error> {
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{op}` gathers by i32 rows");
    let heads = nonzero(op, "the hashed head count", ids.width)?;
    if y.width == 0 || !y.width.is_multiple_of(heads) {
        return Err(refuse(
            op,
            format!(
                "the {}-wide output is not a whole number of {heads} head slices",
                y.width
            ),
        ));
    }
    debug_assert_eq!(y.rows, ids.rows, "one output row per id row");
    Ok((heads, y.width / heads))
}

/// The gather a thread `per` of each head's slice of a row.
#[allow(clippy::too_many_arguments)]
fn gather(
    ctx: &Ctx,
    op: &'static str,
    entry: &str,
    ids: Tensor,
    codes: Tensor,
    scale: Tensor,
    vocab: u32,
    (heads, width, per): (u32, u32, u32),
    row_tables: Option<Option<(RowTable, RowTable)>>,
    y: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, y.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let rows = nonzero(op, "rows", ids.rows)?;
    let total = u64::from(rows) * u64::from(heads) * u64::from(per);
    let lanes = u32::try_from(total).map_err(|_| {
        refuse(
            op,
            format!("{total} elements do not fit a 32-bit launch extent"),
        )
    })?;
    let entry = entry.replace('T', t);
    let mut args = vec![
        ids.arg(),
        codes.arg(),
        scale.arg(),
        y.arg(),
        stated(op, rows)?.arg(),
        stated(op, heads)?.arg(),
        stated(op, width)?.arg(),
        stated(op, vocab)?.arg(),
        ctx.stage(),
    ];
    if let Some(tabled) = row_tables {
        let (codes_at, exps_at, block_rows, hits) = match tabled {
            Some((at_codes, at_exps)) => {
                if at_codes.block_rows != at_exps.block_rows {
                    return Err(refuse(
                        op,
                        format!(
                            "its codes stream {} rows a block and its exponents {}; one block \
                             holds both",
                            at_codes.block_rows, at_exps.block_rows
                        ),
                    ));
                }
                let hits = if at_codes.hits != 0 {
                    at_codes.hits
                } else {
                    at_exps.hits
                };
                (
                    at_codes.table,
                    at_exps.table,
                    nonzero(op, "a row table's rows a block", at_codes.block_rows)?,
                    hits,
                )
            }
            None => (0, 0, 1, 0),
        };
        args.push(crate::kernels_cuda::jit::ArgValue::Ptr(codes_at));
        args.push(crate::kernels_cuda::jit::ArgValue::Ptr(exps_at));
        args.push(stated(op, block_rows)?.arg());
        args.push(crate::kernels_cuda::jit::ArgValue::Ptr(hits));
    }
    ctx.fire(
        op,
        Fire::at(kernel(FILE, &format!("::pie::gather::{entry}")))
            .apply(Launch::flat(lanes, BLOCK)),
        &args,
    )
}

/// `y[r, h * width ..]` is `codes[ids[r, h]] · scale`: `codes` the `[vocab,
/// width]` table bound as bytes, `scale` its one f32 bound as four bytes.
pub fn embed_concat_e4m3(
    ctx: &Ctx,
    ids: Tensor,
    codes: Tensor,
    scale: Tensor,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let (heads, width) = head_width(OP, ids, y)?;
    let held = u64::from(codes.rows) * u64::from(codes.width);
    if held != u64::from(vocab) * u64::from(width) || scale.rows * scale.width != 4 {
        return Err(refuse(
            OP,
            format!(
                "a {held}-byte table under a {}-byte scale is not [{vocab} x {width}] e4m3 \
                 under one f32",
                scale.rows * scale.width
            ),
        ));
    }
    // Sixteen codes a thread where every row is whole 16-byte runs of an
    // aligned table: the same widening in a sixteenth of the requests.
    let (entry, per, row_tables) = if width.is_multiple_of(16) && codes.ptr.is_multiple_of(16) {
        ("embed_concat_e4m3_vec16<T, false>", width / 16, Some(None))
    } else {
        ("embed_concat_e4m3<T>", width, None)
    };
    gather(
        ctx,
        OP,
        entry,
        ids,
        codes,
        scale,
        vocab,
        (heads, width, per),
        row_tables,
        y,
    )
}

/// `y[r, h * width ..]` is `codes[ids[r, h]]` under its row's exponents:
/// `codes` the `[vocab, width]` MXFP8 table's e4m3 codes, `exps` its
/// `[vocab, width / 32]` ue8m0 exponents. When `rows` names the weight
/// cache's row tables for `codes` and `exps`, each block is read through
/// them and hits are counted a block.
pub fn embed_concat_mxfp8(
    ctx: &Ctx,
    ids: Tensor,
    codes: Tensor,
    exps: Tensor,
    rows: Option<(RowTable, RowTable)>,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let (heads, width) = head_width(OP, ids, y)?;
    if !width.is_multiple_of(32) || (rows.is_none() && !codes.ptr.is_multiple_of(16)) {
        return Err(refuse(
            OP,
            format!("an MXFP8 row is whole 32-wide blocks on 16-byte runs, not {width} wide"),
        ));
    }
    let held = u64::from(codes.rows) * u64::from(codes.width);
    let scales = u64::from(exps.rows) * u64::from(exps.width);
    if held != u64::from(vocab) * u64::from(width) || scales != held / 32 {
        return Err(refuse(
            OP,
            format!(
                "{held} codes under {scales} exponents are not a [{vocab} x {width}] MXFP8 table"
            ),
        ));
    }
    let entry = "embed_concat_e4m3_vec16<T, true>";
    gather(
        ctx,
        OP,
        entry,
        ids,
        codes,
        exps,
        vocab,
        (heads, width, width / 16),
        Some(rows),
        y,
    )
}

const WARP: u32 = 32;

const MAX_BLOCK: u32 = 1024;

#[allow(clippy::too_many_arguments)]
pub fn embed_weighted(
    ctx: &Ctx,
    ids: Tensor,
    weights: Tensor,
    table: Tensor,
    expert_table: crate::kernels_cuda::linear::moe::ExpertTable,
    vocab: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.embed";
    let t = dtype_dispatch!(OP, table.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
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
    let hidden = stated(OP, nonzero(OP, "the gathered row's width", y.width)?)?;
    let rows = nonzero(OP, "rows", y.rows)?;
    let threads = y
        .width
        .div_ceil(WARP)
        .max(1)
        .saturating_mul(WARP)
        .min(MAX_BLOCK);
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &format!("::pie::gather::embed_weighted<{t}>")))
            .apply(Launch::per_row(rows, threads)),
        &[
            ids.arg(),
            weights.arg(),
            table.arg(),
            y.arg(),
            hidden.arg(),
            vocab.arg(),
            taps.arg(),
            ctx.stage(),
            crate::kernels_cuda::ArgValue::Ptr(expert_table.at()),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::affine_band_group;

    #[test]
    fn a_tp2_vocab_band_groups_its_half_of_the_table() {
        assert_eq!(affine_band_group(262_144, 262_144, 5376, 84), Some(64));
        assert_eq!(affine_band_group(262_144, 131_072, 5376, 84), Some(64));
        assert_eq!(affine_band_group(262_144, 100_000, 5376, 84), None);
        assert_eq!(affine_band_group(262_144, 131_072, 5376, 0), None);
    }

    /// A Q2_K or Q3_K table's rows land as the checkpoint's own decode of
    /// their blocks reads them (llama.cpp's `dequantize_row_q2_K`, `_q3_K`),
    /// each weight rounded once to bf16; an id out of the table lands row 0,
    /// as the plain gather's does.
    #[cfg(all(feature = "cuda", feature = "device"))]
    #[test]
    fn a_k_quant_table_s_rows_land_as_their_blocks_decode() {
        use crate::device::{Buffer, Context};
        use crate::kernels_cuda::tensor::Tensor;
        use checkpoint::executor::walk::decode_gguf_block_into;
        use checkpoint::types::QuantScheme;
        use dtype::Dtype;

        if !crate::device::present() {
            return;
        }
        let dev = Context::bind(0, None).expect("cuda device 0");
        const VOCAB: usize = 6;
        const HIDDEN: usize = 512;
        const BLOCKS: usize = HIDDEN / 256;
        let ids_host: [i32; 5] = [3, 0, 5, -1, 3];
        let kinds = [
            (Dtype::U2g16k, QuantScheme::GgufQ2K, 84, &[80usize, 82][..]),
            (Dtype::I3g16k, QuantScheme::GgufQ3K, 110, &[108][..]),
        ];
        let mut ids_buf = Buffer::zeroed(ids_host.len() * 4).unwrap();
        let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        ids_buf.write(0, &ids_bytes).unwrap();
        let ids = Tensor::new(ids_buf.ptr(), ids_host.len() as u32, 1, Dtype::I32);
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for (dtype, scheme, block_bytes, factors) in kinds {
            let mut table = vec![0u8; VOCAB * BLOCKS * block_bytes];
            for b in &mut table {
                *b = next() as u8;
            }
            // Each super-block's f16 factors finite and of either sign.
            for block in table.chunks_mut(block_bytes) {
                for &at in factors {
                    let f = (f32::from(next() as u16 % 2000) - 1000.0) * 1e-6;
                    block[at..at + 2].copy_from_slice(&half::f16::from_f32(f).to_le_bytes());
                }
            }
            let mut table_buf = Buffer::zeroed(table.len()).unwrap();
            table_buf.write(0, &table).unwrap();
            let y_buf = Buffer::zeroed(ids_host.len() * HIDDEN * 2).unwrap();
            let table_t = Tensor::new(
                table_buf.ptr(),
                VOCAB as u32,
                (BLOCKS * block_bytes) as u32,
                dtype,
            );
            let mut y = Tensor::new(
                y_buf.ptr(),
                ids_host.len() as u32,
                HIDDEN as u32,
                Dtype::Bf16,
            );
            super::embed_kquant(dev.ctx(), ids, table_t, VOCAB as u32, &mut y)
                .unwrap_or_else(|e| panic!("{dtype:?} gather: {e}"));
            dev.synchronize().expect("sync");
            let mut got = vec![0u8; ids_host.len() * HIDDEN * 2];
            y_buf.read(0, &mut got).unwrap();

            for (r, &id) in ids_host.iter().enumerate() {
                let row = if (0..VOCAB as i32).contains(&id) {
                    id as usize
                } else {
                    0
                };
                let mut values = vec![0f32; HIDDEN];
                for (b, out) in values.chunks_mut(256).enumerate() {
                    let at = (row * BLOCKS + b) * block_bytes;
                    decode_gguf_block_into(scheme, &table[at..at + block_bytes], out);
                }
                for (e, v) in values.iter().enumerate() {
                    let at = (r * HIDDEN + e) * 2;
                    let landed = half::bf16::from_le_bytes([got[at], got[at + 1]]);
                    assert_eq!(
                        landed.to_bits(),
                        half::bf16::from_f32(*v).to_bits(),
                        "{dtype:?}: row {r} (id {id}) weight {e} lands {landed}, its block decodes {v}"
                    );
                }
            }
        }
    }

    /// A Q4_0 or Q8_0 table landed as the import lands it (offset-binary
    /// codes under f16 gains) gathers each row as the checkpoint's decode of
    /// its GGUF blocks reads them, each weight rounded once to bf16.
    #[cfg(all(feature = "cuda", feature = "device"))]
    #[test]
    fn a_q4_0_or_q8_0_table_s_rows_land_as_their_blocks_decode() {
        use crate::device::{Buffer, Context};
        use crate::kernels_cuda::tensor::Tensor;
        use checkpoint::codec::gguf_split::{GROUP, Q4_0_BYTES, Q8_0_BYTES, q4_0, q8_0};
        use checkpoint::executor::walk::decode_gguf_block_into;
        use checkpoint::types::QuantScheme;
        use dtype::Dtype;

        if !crate::device::present() {
            return;
        }
        let dev = Context::bind(0, None).expect("cuda device 0");
        const VOCAB: usize = 5;
        const HIDDEN: usize = 128;
        const GROUPS: usize = HIDDEN / GROUP;
        let ids_host: [i32; 4] = [4, 1, 7, 4];
        let mut ids_buf = Buffer::zeroed(ids_host.len() * 4).unwrap();
        let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        ids_buf.write(0, &ids_bytes).unwrap();
        let ids = Tensor::new(ids_buf.ptr(), ids_host.len() as u32, 1, Dtype::I32);
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        type Land = fn(&[u8], &mut [u8], &mut [[u8; 2]]);
        let kinds: [(Dtype, QuantScheme, usize, usize, Land); 2] = [
            (
                Dtype::I4g32,
                QuantScheme::GgufQ4_0,
                Q4_0_BYTES,
                GROUP / 2,
                q4_0,
            ),
            (Dtype::I8g32, QuantScheme::GgufQ8_0, Q8_0_BYTES, GROUP, q8_0),
        ];
        for (dtype, scheme, block_bytes, code_bytes, land) in kinds {
            let mut blocks = vec![0u8; VOCAB * GROUPS * block_bytes];
            for b in &mut blocks {
                *b = next() as u8;
            }
            for block in blocks.chunks_mut(block_bytes) {
                let d = (f32::from(next() as u16 % 2000) - 1000.0) * 1e-5;
                block[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            }
            let mut codes = vec![0u8; VOCAB * GROUPS * code_bytes];
            let mut gains = [[0u8; 2]; VOCAB * GROUPS];
            for (g, block) in blocks.chunks(block_bytes).enumerate() {
                land(
                    block,
                    &mut codes[g * code_bytes..(g + 1) * code_bytes],
                    &mut gains[g..=g],
                );
            }
            let gains: Vec<u8> = gains.concat();
            let mut codes_buf = Buffer::zeroed(codes.len()).unwrap();
            codes_buf.write(0, &codes).unwrap();
            let mut gains_buf = Buffer::zeroed(gains.len()).unwrap();
            gains_buf.write(0, &gains).unwrap();
            let y_buf = Buffer::zeroed(ids_host.len() * HIDDEN * 2).unwrap();
            let codes_t = Tensor::new(
                codes_buf.ptr(),
                VOCAB as u32,
                (GROUPS * code_bytes) as u32,
                dtype,
            );
            let gains_t = Tensor::new(
                gains_buf.ptr(),
                VOCAB as u32,
                (GROUPS * 2) as u32,
                Dtype::F16,
            );
            let mut y = Tensor::new(
                y_buf.ptr(),
                ids_host.len() as u32,
                HIDDEN as u32,
                Dtype::Bf16,
            );
            super::embed_offset_binary(dev.ctx(), ids, codes_t, gains_t, VOCAB as u32, &mut y)
                .unwrap_or_else(|e| panic!("{dtype:?} gather: {e}"));
            dev.synchronize().expect("sync");
            let mut got = vec![0u8; ids_host.len() * HIDDEN * 2];
            y_buf.read(0, &mut got).unwrap();
            for (r, &id) in ids_host.iter().enumerate() {
                let row = if (0..VOCAB as i32).contains(&id) {
                    id as usize
                } else {
                    0
                };
                let mut values = vec![0f32; HIDDEN];
                for (g, out) in values.chunks_mut(GROUP).enumerate() {
                    let at = (row * GROUPS + g) * block_bytes;
                    decode_gguf_block_into(scheme, &blocks[at..at + block_bytes], out);
                }
                for (e, v) in values.iter().enumerate() {
                    let at = (r * HIDDEN + e) * 2;
                    let landed = half::bf16::from_le_bytes([got[at], got[at + 1]]);
                    assert_eq!(
                        landed.to_bits(),
                        half::bf16::from_f32(*v).to_bits(),
                        "{dtype:?}: row {r} (id {id}) weight {e} lands {landed}, its block decodes {v}"
                    );
                }
            }
        }
    }

    /// `embed_concat_mxfp8` through scattered per-block row tables matches the
    /// contiguous table bit-for-bit and counts one hit per `(row, head)` gather.
    #[cfg(all(feature = "cuda", feature = "device"))]
    #[test]
    fn mxfp8_row_tabled_gather_matches_contiguous_and_counts_hits() {
        use crate::device::{Buffer, Context};
        use crate::kernels_cuda::linear::moe::RowTable;
        use crate::kernels_cuda::tensor::Tensor;
        use dtype::Dtype;

        if !crate::device::present() {
            return;
        }
        let dev = Context::bind(0, None).expect("cuda device 0");
        const VOCAB: usize = 12;
        const BLOCK_ROWS: usize = 4;
        const BLOCKS: usize = VOCAB / BLOCK_ROWS;
        const WIDTH: usize = 64;
        const EXP_W: usize = WIDTH / 32;
        const TOKENS: usize = 3;
        const HEADS: usize = 4;

        let mut codes_host = vec![0u8; VOCAB * WIDTH];
        for (i, b) in codes_host.iter_mut().enumerate() {
            // Avoid e4m3 NaN (0x7f / 0xff).
            let v = ((i * 37 + 13) & 0x7e) as u8;
            *b = if (i & 1) == 0 { v } else { v | 0x80 };
        }
        let mut exps_host = vec![0u8; VOCAB * EXP_W];
        for (i, b) in exps_host.iter_mut().enumerate() {
            *b = 120 + (i % 15) as u8;
        }
        // Include out-of-range ids (-1, VOCAB) to confirm zero-fill + no hit.
        let ids_host: [i32; TOKENS * HEADS] = [0, 5, 11, -1, 4, 4, 7, 12, 1, 8, 9, 3];

        let mut ids_buf = Buffer::zeroed(ids_host.len() * 4).unwrap();
        let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        ids_buf.write(0, &ids_bytes).unwrap();
        let mut codes_buf = Buffer::zeroed(codes_host.len()).unwrap();
        codes_buf.write(0, &codes_host).unwrap();
        let mut exps_buf = Buffer::zeroed(exps_host.len()).unwrap();
        exps_buf.write(0, &exps_host).unwrap();

        // Scatter the 3 blocks into reversed order inside separate slots.
        let slot_codes = BLOCK_ROWS * WIDTH;
        let slot_exps = BLOCK_ROWS * EXP_W;
        let slot_stride = (slot_codes + slot_exps).next_multiple_of(256);
        let mut pool_buf = Buffer::zeroed(BLOCKS * slot_stride).unwrap();
        let mut codes_ptrs = [0u64; BLOCKS];
        let mut exps_ptrs = [0u64; BLOCKS];
        for blk in 0..BLOCKS {
            let slot = BLOCKS - 1 - blk;
            let base = slot * slot_stride;
            pool_buf
                .write(
                    base as u64,
                    &codes_host[blk * slot_codes..(blk + 1) * slot_codes],
                )
                .unwrap();
            pool_buf
                .write(
                    (base + slot_codes) as u64,
                    &exps_host[blk * slot_exps..(blk + 1) * slot_exps],
                )
                .unwrap();
            codes_ptrs[blk] = pool_buf.ptr() + base as u64;
            exps_ptrs[blk] = pool_buf.ptr() + (base + slot_codes) as u64;
        }
        let mut codes_tbl = Buffer::zeroed(BLOCKS * 8).unwrap();
        codes_tbl
            .write(
                0,
                &codes_ptrs
                    .iter()
                    .flat_map(|p| p.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut exps_tbl = Buffer::zeroed(BLOCKS * 8).unwrap();
        exps_tbl
            .write(
                0,
                &exps_ptrs
                    .iter()
                    .flat_map(|p| p.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let hits_buf = Buffer::zeroed(BLOCKS * 4).unwrap();

        let y_contig = Buffer::zeroed(TOKENS * HEADS * WIDTH * 2).unwrap();
        let y_tabled = Buffer::zeroed(TOKENS * HEADS * WIDTH * 2).unwrap();

        let ids_t = Tensor::new(ids_buf.ptr(), TOKENS as u32, HEADS as u32, Dtype::I32);
        let codes_t = Tensor::new(codes_buf.ptr(), VOCAB as u32, WIDTH as u32, Dtype::E4m3);
        let exps_t = Tensor::new(exps_buf.ptr(), VOCAB as u32, EXP_W as u32, Dtype::E8m0);
        let mut yc_t = Tensor::new(
            y_contig.ptr(),
            TOKENS as u32,
            (HEADS * WIDTH) as u32,
            Dtype::Bf16,
        );
        let mut yt_t = Tensor::new(
            y_tabled.ptr(),
            TOKENS as u32,
            (HEADS * WIDTH) as u32,
            Dtype::Bf16,
        );

        super::embed_concat_mxfp8(
            dev.ctx(),
            ids_t,
            codes_t,
            exps_t,
            None,
            VOCAB as u32,
            &mut yc_t,
        )
        .expect("contiguous mxfp8 gather");
        let rt_codes =
            RowTable::located(codes_tbl.ptr(), BLOCK_ROWS as u32).counting(hits_buf.ptr());
        let rt_exps = RowTable::located(exps_tbl.ptr(), BLOCK_ROWS as u32);
        super::embed_concat_mxfp8(
            dev.ctx(),
            ids_t,
            codes_t,
            exps_t,
            Some((rt_codes, rt_exps)),
            VOCAB as u32,
            &mut yt_t,
        )
        .expect("tabled mxfp8 gather");
        dev.synchronize().expect("sync");

        let mut out_c = vec![0u8; TOKENS * HEADS * WIDTH * 2];
        let mut out_t = vec![0u8; TOKENS * HEADS * WIDTH * 2];
        y_contig.read(0, &mut out_c).unwrap();
        y_tabled.read(0, &mut out_t).unwrap();
        assert_eq!(
            out_c, out_t,
            "row-tabled mxfp8 gather must match contiguous bit-for-bit"
        );

        let mut hits_bytes = [0u8; BLOCKS * 4];
        hits_buf.read(0, &mut hits_bytes).unwrap();
        let hits: Vec<u32> = hits_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Valid ids: block 0 has {0, 1, 3} -> 3; block 1 has {5, 4, 4, 7} -> 4; block 2 has {11, 8, 9} -> 3.
        assert_eq!(hits, vec![3, 4, 3], "per-block hit counts");
    }
}
