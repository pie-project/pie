use crate::kernels_metal::error::Error;

use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise_rows, nonzero, refuse, stated,
};
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "elemwise/hc.metal";

const BLOCK: u32 = 256;

const MAX_HC_MULT: u32 = 8;

fn stream_fan(op: &'static str, wide: u32, hidden: u32) -> Result<u32, Error> {
    nonzero(op, "the hidden width", hidden)?;
    if wide == 0 || !wide.is_multiple_of(hidden) {
        return Err(refuse(
            op,
            format!(
                "the {wide}-wide row is not a whole number of {hidden}-wide \
                 hyper-connection streams"
            ),
        ));
    }
    let fan = wide / hidden;
    if fan > MAX_HC_MULT {
        return Err(refuse(
            op,
            format!(
                "the stream count is {fan}, above the {MAX_HC_MULT} the mixers unroll into \
                 register and threadgroup arrays"
            ),
        ));
    }
    Ok(fan)
}

fn per_row(op: &'static str, rows: u32) -> Result<Grid, Error> {
    let rows = nonzero(op, "rows", rows)?;
    let lanes = rows.checked_mul(BLOCK).ok_or_else(|| {
        refuse(
            op,
            format!("the grid will not launch: {rows} rows x {BLOCK}"),
        )
    })?;
    Ok(Grid::of([lanes, 1, 1], [BLOCK, 1, 1]))
}

pub fn expand(ctx: &Ctx<'_>, x: Tensor, streams: u32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_expand";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "hc_expand_bfloat16" });
    debug_assert_eq!(y.rows, x.rows, "the expansion lands one wide row per row");
    let fan = stream_fan(OP, y.width, x.width)?;
    debug_assert_eq!(
        fan, streams,
        "the row's stream fan is the count the statement states"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(
            elementwise_rows(OP, x.width, x.rows)?,
            [BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, x.rows)?.arg(),
            stated(OP, fan)?.arg(),
            stated(OP, x.width)?.arg(),
        ],
    )
}

pub fn rmsnorm_f32(ctx: &Ctx<'_>, streams: Tensor, eps: f32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_rmsnorm_f32";
    let entry = dtype_dispatch!(OP, streams.dtype, { Bf16 => "hc_rmsnorm_f32_bfloat16" });
    debug_assert_eq!(y.dtype, dtype::Dtype::F32, "`{OP}` widens to f32");
    debug_assert!(
        y.rows == streams.rows && y.width == streams.width,
        "the normed rectangle is the stream rectangle"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(per_row(OP, y.rows)?),
        &[
            streams.arg(),
            y.arg_mut(),
            stated(OP, nonzero(OP, "the normed row's width", y.width)?)?.arg(),
            eps.arg(),
        ],
    )
}

pub fn project(
    ctx: &Ctx<'_>,
    normed: Tensor,
    hc_fn: Tensor,
    stream_count: u32,
    mixes: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_project";
    debug_assert!(
        normed.dtype == dtype::Dtype::F32
            && hc_fn.dtype == dtype::Dtype::F32
            && mixes.dtype == dtype::Dtype::F32,
        "`{OP}` projects an f32 row through an f32 plane into an f32 row"
    );
    debug_assert_eq!(
        mixes.rows, normed.rows,
        "the projection lands one mix row per stream row"
    );
    let fan = nonzero(OP, "the stream row this projection contracts", normed.width)?;
    if hc_fn.width != fan {
        return Err(refuse(
            OP,
            format!(
                "the dynamic plane contracts {} and the stream row is {fan} wide",
                hc_fn.width
            ),
        ));
    }
    if stream_count == 0 || stream_count > MAX_HC_MULT {
        return Err(refuse(
            OP,
            format!(
                "the stream count is {stream_count}, not one of the {MAX_HC_MULT} the \
                 mixers unroll"
            ),
        ));
    }
    let mix_hc = hc_fn.rows;
    let layer_row = 2 * stream_count + stream_count * stream_count;
    let independent_row = 2 * stream_count;
    if mixes.width != mix_hc
        || (mix_hc != layer_row && mix_hc != independent_row && mix_hc != stream_count)
    {
        return Err(refuse(
            OP,
            format!(
                "a {stream_count}-stream mix row is {layer_row} wide ({independent_row} without \
                 its combine) and a trunk collapse row is {stream_count}; the plane lands {} \
                 rows into a {}-wide row",
                hc_fn.rows, mixes.width
            ),
        ));
    }
    let rows = nonzero(OP, "rows", mixes.rows)?;
    let lanes = rows
        .checked_mul(mix_hc)
        .and_then(|points| points.checked_mul(BLOCK))
        .ok_or_else(|| {
            refuse(
                OP,
                format!("the grid will not launch: {rows} rows x {mix_hc} x {BLOCK}"),
            )
        })?;
    ctx.fire(
        Fire::at(FILE, "hc_project").apply(Grid::of([lanes, 1, 1], [BLOCK, 1, 1])),
        &[
            normed.arg(),
            hc_fn.arg(),
            mixes.arg_mut(),
            stated(OP, fan)?.arg(),
            stated(OP, mix_hc)?.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gates(
    ctx: &Ctx<'_>,
    normed: Tensor,
    streams: Tensor,
    scale: Tensor,
    base: Tensor,
    stream_count: u32,
    gate_eps: f32,
    alpha: f32,
    sinkhorn: u32,
    comb: bool,
    x: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_gates";
    let entry = dtype_dispatch!(OP, streams.dtype, { Bf16 => "hc_gates_bfloat16" });
    debug_assert_eq!(
        normed.dtype,
        dtype::Dtype::F32,
        "`{OP}` reads an f32 mix row"
    );
    debug_assert_eq!(
        scale.dtype,
        dtype::Dtype::F32,
        "`{OP}` reads f32 mix scales"
    );
    debug_assert_eq!(base.dtype, dtype::Dtype::F32, "`{OP}` reads f32 mix bases");
    debug_assert!(
        post_mix.dtype == dtype::Dtype::F32 && comb_mix.dtype == dtype::Dtype::F32,
        "`{OP}` lands f32 gate matrices"
    );
    let fan = stream_fan(OP, streams.width, x.width)?;
    debug_assert_eq!(
        fan, stream_count,
        "the row's stream fan is the count the statement states"
    );
    // The mix row a form reads: the pre and post logits, and the combine's
    // M x M where it combines. Read at another width it is read past its row.
    let mix = if comb { 2 * fan + fan * fan } else { 2 * fan };
    if normed.width != mix {
        return Err(refuse(
            OP,
            format!(
                "the {} gates of {fan} streams read a {mix}-wide mix row, and it is {} wide",
                if comb { "combined" } else { "independent" },
                normed.width
            ),
        ));
    }
    debug_assert!(
        post_mix.width == fan && comb_mix.width == fan * fan,
        "the gate matrices are `[N, M]` and `[N, M, M]`"
    );
    let rows = nonzero(OP, "rows", x.rows)?;
    let chunks = nonzero(OP, "the hidden width", x.width)?.div_ceil(256);
    let lanes = rows.checked_mul(BLOCK).ok_or_else(|| {
        refuse(
            OP,
            format!("the grid will not launch: {rows} rows x {BLOCK}"),
        )
    })?;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of([lanes, chunks, 1], [BLOCK, 1, 1])),
        &[
            normed.arg(),
            scale.arg(),
            base.arg(),
            streams.arg(),
            post_mix.arg_mut(),
            comb_mix.arg_mut(),
            x.arg_mut(),
            stated(OP, fan)?.arg(),
            stated(OP, nonzero(OP, "the hidden width", x.width)?)?.arg(),
            gate_eps.arg(),
            alpha.arg(),
            stated(OP, sinkhorn)?.arg(),
            i32::from(comb).arg(),
        ],
    )
}

pub fn fold(
    ctx: &Ctx<'_>,
    x: Tensor,
    streams: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_fold";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "hc_fold_bfloat16" });
    debug_assert!(
        y.rows == streams.rows && y.width == streams.width,
        "the fold lands the stream rectangle it mixes"
    );
    let fan = stream_fan(OP, y.width, x.width)?;
    debug_assert!(
        post_mix.dtype == dtype::Dtype::F32 && comb_mix.dtype == dtype::Dtype::F32,
        "`{OP}` reads f32 gate matrices"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(
            elementwise_rows(OP, x.width, y.rows)?,
            [BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            streams.arg(),
            post_mix.arg(),
            comb_mix.arg(),
            y.arg_mut(),
            stated(OP, y.rows)?.arg(),
            stated(OP, fan)?.arg(),
            stated(OP, x.width)?.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn collapse(
    ctx: &Ctx<'_>,
    mixes: Tensor,
    streams: Tensor,
    scale: Tensor,
    base: Tensor,
    stream_count: u32,
    hc_eps: f32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_collapse";
    let entry = dtype_dispatch!(OP, streams.dtype, { Bf16 => "hc_collapse_bfloat16" });
    debug_assert_eq!(
        mixes.dtype,
        dtype::Dtype::F32,
        "`{OP}` reads an f32 mix row"
    );
    debug_assert_eq!(
        scale.dtype,
        dtype::Dtype::F32,
        "`{OP}` reads an f32 mix scale"
    );
    debug_assert_eq!(base.dtype, dtype::Dtype::F32, "`{OP}` reads f32 mix bases");
    debug_assert_eq!(y.dtype, streams.dtype, "`{OP}` lands the streams' element");
    let fan = stream_fan(OP, streams.width, y.width)?;
    debug_assert_eq!(
        fan, stream_count,
        "the row's stream fan is the count the statement states"
    );
    if mixes.width != fan || mixes.rows != y.rows {
        return Err(refuse(
            OP,
            format!(
                "the trunk collapse folds {fan} streams under a {}-wide mix row over {} of {} rows",
                mixes.width, mixes.rows, y.rows
            ),
        ));
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(per_row(OP, y.rows)?),
        &[
            mixes.arg(),
            scale.arg(),
            base.arg(),
            streams.arg(),
            y.arg_mut(),
            stated(OP, fan)?.arg(),
            stated(OP, nonzero(OP, "the hidden width", y.width)?)?.arg(),
            hc_eps.arg(),
        ],
    )
}

pub fn mix(
    ctx: &Ctx<'_>,
    gates: Tensor,
    normed: Tensor,
    streams: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_mix";
    let entry = dtype_dispatch!(OP, y.dtype, { Bf16 => "hc_mix_bfloat16" });
    let fan = stream_fan(OP, normed.width, y.width)?;
    if fan != streams {
        return Err(refuse(
            OP,
            format!("the wide row fans {fan} ways and the statement states {streams}"),
        ));
    }
    debug_assert!(
        gates.width == normed.width && gates.rows == normed.rows,
        "`{OP}` gates the normed rectangle element for element"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(
            elementwise_rows(OP, y.width, y.rows)?,
            [BLOCK, 1, 1],
        )),
        &[
            gates.arg(),
            normed.arg(),
            y.arg_mut(),
            stated(OP, y.rows)?.arg(),
            stated(OP, fan)?.arg(),
            stated(OP, y.width)?.arg(),
        ],
    )
}

pub fn inject(
    ctx: &Ctx<'_>,
    o: Tensor,
    gates: Tensor,
    streams: u32,
    hyper: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_inject";
    let entry = dtype_dispatch!(OP, hyper.dtype, { Bf16 => "hc_inject_bfloat16" });
    let fan = stream_fan(OP, hyper.width, o.width)?;
    if fan != streams {
        return Err(refuse(
            OP,
            format!("the wide row fans {fan} ways and the statement states {streams}"),
        ));
    }
    debug_assert_eq!(
        gates.width, fan,
        "`{OP}` reads one gate logit per stream, not one per element"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(
            elementwise_rows(OP, o.width, hyper.rows)?,
            [BLOCK, 1, 1],
        )),
        &[
            o.arg(),
            gates.arg(),
            hyper.arg_mut(),
            stated(OP, hyper.rows)?.arg(),
            stated(OP, fan)?.arg(),
            stated(OP, o.width)?.arg(),
        ],
    )
}

pub fn ple_gate(
    ctx: &Ctx<'_>,
    key: Tensor,
    query: Tensor,
    value: Tensor,
    streams: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.ple_gate";
    let entry = dtype_dispatch!(OP, y.dtype, { Bf16 => "ple_gate_bfloat16" });
    let fan = stream_fan(OP, y.width, value.width)?;
    if fan != streams {
        return Err(refuse(
            OP,
            format!("the wide row fans {fan} ways and the statement states {streams}"),
        ));
    }
    debug_assert!(
        key.width == y.width && query.width == y.width,
        "`{OP}` dots the key and query over the stream row it gates"
    );
    let groups = y.rows.checked_mul(fan).ok_or_else(|| {
        refuse(
            OP,
            format!("the grid will not launch: {} rows x {fan} streams", y.rows),
        )
    })?;
    ctx.fire(
        Fire::at(FILE, entry).apply(per_row(OP, groups)?),
        &[
            key.arg(),
            query.arg(),
            value.arg(),
            y.arg_mut(),
            stated(OP, fan)?.arg(),
            stated(OP, value.width)?.arg(),
        ],
    )
}

#[cfg(test)]
mod tests {

    use super::*;

    use crate::kernels_metal::probe::Probe;
    use dtype::Dtype;

    const M: u32 = 4;
    const H: u32 = 512;
    const ROWS: u32 = 3;

    fn bf16(buf: u32, rows: u32, width: u32) -> Tensor {
        Tensor::new(buf, rows, width, Dtype::Bf16)
    }

    fn f32t(buf: u32, rows: u32, width: u32) -> Tensor {
        Tensor::new(buf, rows, width, Dtype::F32)
    }

    #[test]
    fn hc_every_case() {
        a_fan_past_the_unrolled_maximum_is_refused_by_name();
        a_row_that_is_not_whole_streams_is_refused_by_name();
        an_unstamped_dtype_is_refused_by_name();
    }

    fn a_fan_past_the_unrolled_maximum_is_refused_by_name() {
        let probe = Probe::default();
        let err = expand(&probe, bf16(1, ROWS, H), 9, bf16(2, ROWS, 9 * H))
            .expect_err("nine streams do not fit the mixers");
        match err {
            Error::Backend { op, detail } => {
                assert_eq!(op, "elemwise.hc_expand");
                assert!(detail.contains("stream count is 9"), "{detail}");
            }
            other => panic!("expected a backend refusal, got {other:?}"),
        }
        assert!(probe.fires().is_empty(), "a refused entry fired anyway");
    }

    fn a_row_that_is_not_whole_streams_is_refused_by_name() {
        let probe = Probe::default();
        let err = fold(
            &probe,
            bf16(1, ROWS, H),
            bf16(2, ROWS, M * H + 1),
            f32t(3, ROWS, M),
            f32t(4, ROWS, M * M),
            bf16(5, ROWS, M * H + 1),
        )
        .expect_err("a ragged wide row has no fan");
        assert!(matches!(err, Error::Backend { op, .. } if op == "elemwise.hc_fold"));
    }

    fn an_unstamped_dtype_is_refused_by_name() {
        let probe = Probe::default();
        let err = expand(
            &probe,
            Tensor::new(1, ROWS, H, Dtype::F16),
            M,
            Tensor::new(2, ROWS, M * H, Dtype::F16),
        )
        .expect_err("f16 is unstamped here");
        assert!(matches!(
            err,
            Error::DtypeUnsupported { op, dtype } if op == "elemwise.hc_expand" && dtype == Dtype::F16
        ));
    }
}
