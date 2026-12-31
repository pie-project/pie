//! The residual blend (`elemwise.res_blend`) over candidates that lie
//! anywhere, from `kernels/elemwise/blend.slang`: a few of them a dispatch,
//! into a running sum of each row.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const BLEND: &str = "elemwise/blend.slang";

const OP: &str = "elemwise.res_blend";

const GROUP: u32 = 256;

/// The candidates one dispatch takes.
const A_DISPATCH: usize = 4;

/// The f32 the running sum holds a row beside its values: the largest logit
/// so far and the weights' sum.
pub const HEAD: u32 = 2;

/// `y` blended from `cands`; `run`: `[y.rows, y.width + HEAD]` f32 of
/// scratch.
pub fn scattered(
    ctx: &Ctx<'_>,
    cands: &[Placed],
    weight: Tensor,
    eps: f32,
    proj: Tensor,
    run: Tensor,
    y: Placed,
) -> Result<(), Error> {
    if let Some(t) = (cands.iter().map(|cand| &cand.of))
        .chain([&weight, &proj, &y.of])
        .find(|t| t.dtype != Dtype::Bf16)
    {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let rows = nonzero(OP, "rows", y.rows)?;
    let hidden = nonzero(OP, "the blended row's width", y.width)?;
    if !hidden.is_multiple_of(2)
        || cands.iter().any(|t| (t.rows, t.width) != (rows, hidden))
        || run.dtype != Dtype::F32
        || u64::from(run.rows) * u64::from(run.width) < u64::from(rows) * u64::from(hidden + HEAD)
    {
        return Err(refuse(
            OP,
            format!(
                "candidates and a blend of {rows} rows of one even width, {hidden}, and a \
                 scratch of {HEAD} more f32 a row: {} x {} {:?}",
                run.rows, run.width, run.dtype
            ),
        ));
    }
    let last = cands.len().div_ceil(A_DISPATCH).saturating_sub(1);
    for (at, some) in cands.chunks(A_DISPATCH).enumerate() {
        let mut args = Vec::with_capacity(18);
        for slot in 0..A_DISPATCH {
            args.push(match some.get(slot) {
                Some(cand) => cand.arg(),
                None => ctx.absent()?,
            });
        }
        args.extend([
            weight.arg(),
            proj.arg(),
            run.arg_mut(),
            y.arg_mut(),
            stated(OP, u32::try_from(some.len()).unwrap_or(u32::MAX))?.arg(),
            stated(OP, hidden)?.arg(),
            eps.arg(),
            i32::from(at == 0).arg(),
            i32::from(at == last).arg(),
        ]);
        args.extend((0..A_DISPATCH).map(|slot| some.get(slot).map_or(0, |cand| cand.at).arg()));
        args.push(y.at.arg());
        ctx.fire(
            Fire::at(BLEND, "elemwise_blend_run_bf16")
                .apply(Grid::of([rows * GROUP, 1, 1], [GROUP, 1, 1])),
            &args,
        )?;
    }
    Ok(())
}
