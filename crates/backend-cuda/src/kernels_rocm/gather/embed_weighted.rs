use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::linear::moe::ExpertTable;
use crate::kernels_cuda::tensor::Tensor;

const FILE: &str = "gather/embed_weighted.hip";

/// Lanes per wavefront on CDNA: a block is a whole number of them.
const WAVE: u32 = 64;

const MAX_BLOCK: u32 = 1024;

#[allow(clippy::too_many_arguments)]
pub fn embed_weighted(
    ctx: &Ctx,
    ids: Tensor,
    weights: Tensor,
    table: Tensor,
    expert_table: ExpertTable,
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
        .div_ceil(WAVE)
        .max(1)
        .saturating_mul(WAVE)
        .min(MAX_BLOCK);
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &format!("::pie::layout::embed_weighted<{t}>")))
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
            ArgValue::Ptr(expert_table.at()),
        ],
    )
}
