//! Host-only: the dense products on the vendor's libraries. `cublas` runs a
//! bf16 product on a streaming skeleton where one covers its few rows, else
//! on cuBLASLt's first heuristic algorithm for its shape; `cublas_lt_fp8` is
//! cuBLASLt's fp8 product over `act_quant`'s scales.

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{Ctx, count, dtype_dispatch, stated};
use crate::kernels_cuda::linear::skeleton::{Epilogue, In, Paging};
use crate::kernels_cuda::tensor::Tensor;

use dtype::Dtype;

#[cfg(feature = "cuda")]
pub(crate) mod cublas;

/// The plane an anchored region's unfused leg lands its products in.
pub(crate) const ANCHOR_PRODUCTS: &str = "linear.anchor_products";
/// The most scratch the unfused leg's products take at once.
#[cfg(feature = "device")]
pub(crate) const UNFUSED_BYTES: usize = 256 << 20;
/// What the unfused leg's products need to work, a stream: a run that fills
/// 16 MiB of f32 products (4M of them) takes far longer than the launch
/// that starts it, so a wider run hardly speeds a product, where a run of a
/// row each would launch once a row. A sixteenth of [`UNFUSED_BYTES`].
pub(crate) const ANCHOR_WORKING_BYTES: u64 = 16 << 20;
/// A bias of zeros, one a column: the twin's, its products already biased.
pub(crate) const ANCHOR_ZERO_BIAS: &str = "linear.anchor_zero_bias";
/// cuBLASLt's workspace, one a stream.
pub(crate) const LT_WORKSPACE: &str = "linear.lt_workspace";

/// The slabs a product asks one a stream: the unfused leg's products at
/// what it needs to work, a run of whole rows within
/// [`ANCHOR_WORKING_BYTES`] of the widest of `products` (each its rows and
/// its weight's rows; [`adaptive_most`] is the most it takes), a
/// zero bias as wide as the widest product (`widest` bf16 columns), and
/// cuBLASLt's workspace (`workspace_mb`, the tuning's). What a voxel fit
/// counts beside the slabs a dispatch states at its rows.
#[must_use]
pub(crate) fn stream_slabs(
    workspace_mb: u32,
    widest: u64,
    products: &[(u32, u64)],
) -> [(&'static str, u64, crate::dispatch::Laid); 3] {
    use crate::dispatch::Laid;
    let anchored = (products.iter())
        .map(|&(m, wide)| rows_within(ANCHOR_WORKING_BYTES, m, wide))
        .max()
        .unwrap_or(0);
    [
        (ANCHOR_PRODUCTS, anchored, Laid::Stream),
        (ANCHOR_ZERO_BIAS, widest * 2, Laid::Stream),
        (LT_WORKSPACE, u64::from(workspace_mb) << 20, Laid::Stream),
    ]
}
/// The slabs a kernel runs in pieces of whatever is laid of them (the
/// unfused leg's products, `cublas::unfused`, runs a product in runs of the
/// rows its slab holds): a fit charges each at what it needs to work
/// ([`stream_slabs`]), and it takes more only from the room the fit leaves.
pub(crate) const ADAPTIVE: &[&str] = &[ANCHOR_PRODUCTS];

/// The most an [`ADAPTIVE`] slab of a stream takes for `products` (each
/// its rows and its weight's rows): the unfused leg's at the widest of
/// them ([`anchor_bytes`]).
#[cfg(feature = "device")]
#[must_use]
pub(crate) fn adaptive_most(products: &[(u32, u64)]) -> Option<(&'static str, u64)> {
    (products.iter())
        .map(|&(m, wide)| anchor_bytes(m, wide))
        .max()
        .map(|most| (ANCHOR_PRODUCTS, most))
}

/// What the unfused leg of a product of `m` rows against a weight of `wide`
/// rows (its parts' columns together) takes of [`ANCHOR_PRODUCTS`]: a run
/// of whole rows within [`UNFUSED_BYTES`], at least one, of f32 products
/// (`cublas::unfused`, which runs a wider product in such runs and asks no
/// more than the slab laid).
#[cfg(feature = "device")]
#[must_use]
pub(crate) fn anchor_bytes(m: u32, wide: u64) -> u64 {
    rows_within(UNFUSED_BYTES as u64, m, wide)
}

/// The bytes of the most whole rows of a product of `m` rows against a
/// weight of `wide` rows that `bytes` holds of its f32 products, at least
/// one.
fn rows_within(bytes: u64, m: u32, wide: u64) -> u64 {
    let row = wide * 4;
    if row == 0 {
        return 0;
    }
    (bytes / row).clamp(1, u64::from(m.max(1))) * row
}

/// MXFP8 products' slabs on cuBLASLt (`cublas_lt_fp8::matmul_mx`), one a
/// stream: the rows quantized e4m3, their 1x32 scales in atoms, and the
/// padded tile a product of rows not a whole 128 lands its last in.
pub(crate) const LT_MX_X: &str = "linear.lt_mx_x";
pub(crate) const LT_MX_XS: &str = "linear.lt_mx_xs";
pub(crate) const LT_MX_D: &str = "linear.lt_mx_d";

/// The slabs an MXFP8 product of `m` rows, `k` deep and `n` wide asks on
/// cuBLASLt, each at its most: the quantized rows and their atoms over
/// the rows padded to whole 128s, and the landing tile, which is 128 rows
/// on either route (the last tile past whole 128s, or every row where
/// there are fewer than 128).
#[must_use]
pub(crate) fn mx_slabs(m: u32, n: u32, k: u32) -> [(&'static str, u64); 3] {
    let mpad = u64::from(m.div_ceil(128)) * 128;
    let (n, k) = (u64::from(n), u64::from(k));
    [
        (LT_MX_X, mpad * k),
        (LT_MX_XS, mpad / 128 * k.div_ceil(128) * 512),
        (LT_MX_D, 128 * n * 2),
    ]
}

/// The slabs a block-FP8 (128-wide blocks) product of `m` rows, `k` deep
/// and `n` wide asks on cuBLASLt (`cublas_lt_fp8`), each at its most: the
/// rows quantized e4m3 and their block scales over the rows padded to whole
/// fours, and the landing tile of the padded rows (laid only where the
/// rows are not whole fours, so stated at its most).
#[must_use]
pub(crate) fn fp8_slabs(m: u32, n: u32, k: u32) -> [(&'static str, u64); 3] {
    let mpad = u64::from(m.div_ceil(4)) * 4;
    let (n, k) = (u64::from(n), u64::from(k));
    [
        ("linear.lt_fp8_x", mpad * k),
        ("linear.lt_fp8_xs", k / 128 * mpad * 4),
        ("linear.lt_fp8_d", mpad * n * 2),
    ]
}

#[cfg(feature = "cuda")]
pub use cublas::{Tile, skinny_rows, tile, tile_rows};
#[cfg(feature = "cuda")]
pub mod cublas_lt_fp8;

/// The workgroups (blocks) of the few-rows kernel serving runs a plain bf16
/// product of `m x n x k` on (the rows skeleton, `m` up to its
/// [`crate::kernels_cuda::linear::skeleton::ROWS_M`]) one multiprocessor of the current
/// device holds at once, at its launch's threads: the driver's occupancy
/// calculator (`cuOccupancyMaxActiveBlocksPerMultiprocessor`) over the
/// kernel's registers and shared memory against the multiprocessor's.
pub fn few_rows_resident_blocks(ctx: &Ctx, m: u32, n: u32, k: u32) -> Result<u32, Error> {
    const OP: &str = "linear.few_rows_occupancy";
    let _ = ctx;
    if !(1..=FEW_ROWS).contains(&m) {
        return Err(crate::kernels_cuda::jit::refuse(
            OP,
            format!("the few-rows kernel takes 1..={FEW_ROWS} rows, not {m}"),
        ));
    }
    #[cfg(feature = "cuda")]
    {
        crate::kernels_cuda::linear::gemv::rows_resident_blocks(
            count(OP, "the rows", m)?,
            count(OP, "the columns", n)?,
            count(OP, "the contraction", k)?,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (n, k);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// The blocks (each cluster's blocks counted) of the few-rows kernel a
/// dense bf16 product of `m x n x k` runs on, where it does: the rows
/// skeleton's grid from 2 to [`FEW_ROWS`] rows (one row runs the gemv,
/// more cuBLASLt's algorithm). `None` elsewhere.
#[cfg(feature = "cuda")]
#[must_use]
pub fn few_rows_grid(m: u32, n: u32, k: u32) -> Option<u32> {
    let (n, k) = (i32::try_from(n).ok()?, i32::try_from(k).ok()?);
    ((2..=FEW_ROWS).contains(&m) && n > 0 && k > 0 && k % 8 == 0).then(|| {
        crate::kernels_cuda::linear::gemv::rows_blocks(n, k)
            * crate::kernels_cuda::linear::gemv::rows_cluster(n, k)
    })
}

/// The waves cuBLASLt's first heuristic algorithm fills on the current
/// device for a dense bf16 product of `m x n x k` serving runs on it (past
/// the few-rows kernel's rows, and short of `kernel.gemm.bf16_split_from`,
/// where cuBLAS's own algorithm runs): its `wavesCount`, its tiles (and
/// split-K slices) over the blocks of its kernel the device holds at once.
/// Short of one such wave, the waves its tiles fill of the multiprocessors
/// (at most one): a block alone on a multiprocessor runs it near its rate
/// (L40S, width 2048 at 724 rows: 96 tiles of a kernel two a
/// multiprocessor, 0.34 of `wavesCount`'s wave, ran 152 TFLOP/s against
/// 227 at 2048 rows), so the device is short only the multiprocessors it
/// leaves idle. `None` where serving runs another kernel or cuBLASLt states
/// none.
#[cfg(feature = "cuda")]
#[must_use]
pub fn waves(tuning: &crate::kernels_cuda::tuning::Tuning, m: u32, n: u32, k: u32) -> Option<f64> {
    if m <= FEW_ROWS || (tuning.gemm_bf16_split_from > 0 && m >= tuning.gemm_bf16_split_from) {
        return None;
    }
    let t = tile(tuning, m, n, k)?;
    let stated = f64::from(t.waves);
    if !(stated.is_finite() && stated > 0.0) {
        return None;
    }
    if stated >= 1.0 {
        return Some(stated);
    }
    let tiles =
        f64::from(m.div_ceil(t.rows)) * f64::from(n.div_ceil(t.cols)) * f64::from(t.split_k);
    let sms = f64::from(multiprocessors()?);
    Some((tiles / sms).min(1.0))
}

/// The current device's multiprocessors, where it answers.
#[cfg(feature = "cuda")]
#[must_use]
pub fn multiprocessors() -> Option<u32> {
    crate::kernels_cuda::jit::device::multiprocessors()
}

/// The most rows CUDA's few-rows kernel (the rows skeleton) takes.
pub const FEW_ROWS: u32 = crate::kernels_cuda::linear::skeleton::ROWS_M;

pub fn matmul(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    act_x_wt(ctx, "linear.matmul", act, w, y)
}

/// `act . w^T` over bf16 operands landing f32 (a router's logits).
pub fn matmul_f32(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "linear.matmul_f32";
    dtype_dispatch!(OP, act.dtype, { Bf16 => () });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { F32 => () });
    let n = count(OP, "the columns this projection lands", y.width)?;
    let k = count(OP, "the contraction this projection walks", act.width)?;
    if w.rows != y.width || w.width != act.width {
        return Err(crate::kernels_cuda::jit::refuse(
            OP,
            format!(
                "the weight is {} x {} and this projection contracts {k} into {n}",
                w.rows, w.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    let m = ctx.opaque_rows(stated(OP, y.rows)?);
    #[cfg(feature = "cuda")]
    {
        cublas::act_x_wt_f32(ctx, OP, act.ptr, w.ptr, y.ptr, m, n, k)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = m;
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// `outs = epi(act . w^T)`: an anchored region (poem-loop's, its epilogue
/// printed for the contraction skeletons, [`Epilogue`]) over a dense bf16 bank
/// of `parts · n` rows, `n` its results' width, `ins` its epilogue's inputs.
/// The GEMM tuner times, per shape and epilogue, each contraction skeleton
/// that covers it fused against the plain product's own tactic followed by
/// the epilogue on the row skeleton, and fires the fastest; a fusion never
/// forces a slower product. A shape no skeleton covers (or one a capture meets
/// untimed) runs that unfused leg. False, landing nothing, only where the
/// row skeleton does not carry the leg either ([`crate::kernels_cuda::linear::skeleton::serves`]
/// says which do), which the fold never forms.
#[allow(clippy::too_many_arguments)]
pub fn anchored(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: Tensor,
    w: Tensor,
    ins: &[In],
    outs: &[Tensor],
    paging: Option<Paging>,
) -> Result<bool, Error> {
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    dtype_dispatch!(op, w.dtype, { Bf16 => () });
    if outs.is_empty() {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            "an anchored region of no result",
        ));
    }
    let tile = w.rows / epi.parts().max(1);
    let n = count(op, "the columns this projection lands", tile)?;
    let k = count(op, "the contraction this projection walks", act.width)?;
    // Each result its window of the tile (every column, or a split's piece).
    // A paged result's plane is its cache's: rows its pages hold, its
    // elements the cache's.
    let shaped = (0..outs.len())
        .zip(outs)
        .all(|(at, y)| match epi.paged(at) {
            None => {
                y.dtype == Dtype::Bf16
                    && y.width == epi.window(at, tile).width
                    && y.rows == act.rows
            }
            Some(paged) => {
                let element = match paged.dtype {
                    crate::kernels_cuda::linear::skeleton::CacheDtype::Bf16 => Dtype::Bf16,
                    crate::kernels_cuda::linear::skeleton::CacheDtype::E4m3 { .. } => Dtype::E4m3,
                };
                y.dtype == element && y.width == epi.window(at, tile).width && paging.is_some()
            }
        });
    if !shaped || w.width != act.width || w.rows != tile * epi.parts() || !epi.fits(tile) {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            format!(
                "the weight is {} x {} and the region contracts {k} into {} part(s) of {n}, \
                 every result bf16, of the activation's rows and its window's columns",
                w.rows,
                w.width,
                epi.parts()
            ),
        ));
    }
    if act.rows == 0 {
        return Ok(true);
    }
    let m = ctx.opaque_rows(stated(op, act.rows)?);
    #[cfg(feature = "cuda")]
    {
        let planes: Vec<u64> = outs.iter().map(|y| y.ptr).collect();
        cublas::anchored(ctx, op, epi, act.ptr, w.ptr, ins, &planes, paging, m, n, k)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ins, paging, m, n, k);
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

/// `outs = epi(y)`: an anchored region's epilogue over a product its own op
/// landed (`y`, bf16, `parts · n` wide), on the row skeleton (the region's
/// unfused leg, every piece of the row), `ins` its inputs and `outs` its
/// results (a paged one's its cache's plane, `paging` where its rows
/// live). False, landing nothing, where the row skeleton does not carry the
/// epilogue.
pub fn epilogue(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    y: Tensor,
    ins: &[In],
    outs: &[Tensor],
    paging: Option<Paging>,
) -> Result<bool, Error> {
    dtype_dispatch!(op, y.dtype, { Bf16 => () });
    let parts = epi.parts().max(1);
    let tile = y.width / parts;
    if y.width != tile * parts || !epi.rounds() {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            "an epilogue over a landed product reads its bf16 parts as stored",
        ));
    }
    if epi.pages() && paging.is_none() {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            "a paged result fired with no paging",
        ));
    }
    if y.rows == 0 {
        return Ok(true);
    }
    #[cfg(feature = "cuda")]
    {
        let Some(leg) = crate::kernels_cuda::linear::skeleton::RowLeg::of(epi, tile) else {
            return Ok(false);
        };
        let m = ctx.opaque_rows(stated(op, y.rows)?);
        let planes: Vec<u64> = outs.iter().map(|t| t.ptr).collect();
        leg.fire(
            epi,
            ctx,
            y.ptr,
            ins,
            &planes,
            paging,
            m.unsigned_abs(),
            tile,
        )?;
        Ok(true)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx, ins, outs, paging);
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

/// `out = epi(act . w^T)` on cuBLASLt's own epilogue alone (a bias, a ReLU,
/// or a bias then a ReLU: [`Epilogue::lt`]), at cuBLASLt's first heuristic
/// algorithm for the product with it, as [`anchored`] runs a region no
/// streaming skeleton covers. `ins` is the bias, where the epilogue reads
/// one. False, landing nothing, where no cuBLASLt epilogue lands `epi`'s or
/// cuBLASLt offers no algorithm for it.
pub fn anchored_on_lt(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: Tensor,
    w: Tensor,
    ins: &[In],
    out: Tensor,
) -> Result<bool, Error> {
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    dtype_dispatch!(op, w.dtype, { Bf16 => () });
    let n = count(op, "the columns this projection lands", out.width)?;
    let k = count(op, "the contraction this projection walks", act.width)?;
    if out.dtype != Dtype::Bf16
        || w.rows != out.width
        || w.width != act.width
        || out.rows != act.rows
    {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            "the weight, the activation and the result are not one dense bf16 product",
        ));
    }
    if act.rows == 0 {
        return Ok(true);
    }
    let m = ctx.opaque_rows(stated(op, act.rows)?);
    #[cfg(feature = "cuda")]
    {
        cublas::on_lt(ctx, op, epi, act.ptr, w.ptr, ins, out.ptr, m, n, k)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (epi, ins, m, n, k);
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

pub fn lm_head(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    act_x_wt(ctx, "linear.matmul", act, w, y)
}

pub fn act_x_wt(
    ctx: &Ctx,
    op: &'static str,
    act: Tensor,
    w: Tensor,
    y: &mut Tensor,
) -> Result<(), Error> {
    // The product reads both operands at the activation's width, bf16
    // (`cublas::act_x_wt`) or f16 (`cublas::act_x_wt_f16`), and lands the
    // result at it: a weight or result held at another is refused by name,
    // never read at this one.
    let half = dtype_dispatch!(op, act.dtype, { Bf16 => false, F16 => true });
    if half {
        dtype_dispatch!(op, w.dtype, { F16 => () });
        dtype_dispatch!(op, y.dtype, { F16 => () });
    } else {
        dtype_dispatch!(op, w.dtype, { Bf16 => () });
    }
    debug_assert_eq!(
        act.rows, y.rows,
        "the activation's rows are the rows the result lands"
    );
    let n = count(op, "the columns this projection lands", y.width)?;
    let k = count(op, "the contraction this projection walks", act.width)?;
    if y.rows == 0 {
        return Ok(());
    }
    let m = ctx.opaque_rows(stated(op, y.rows)?);

    #[cfg(feature = "cuda")]
    {
        if half {
            return cublas::act_x_wt_f16(ctx, op, act.ptr, w.ptr, y.ptr, m, n, k);
        }
        cublas::act_x_wt(ctx, op, act.ptr, w.ptr, y.ptr, m, n, k)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx, w, m, n, k, half);
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}
