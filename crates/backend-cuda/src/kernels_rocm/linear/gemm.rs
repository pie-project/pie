use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{Ctx, count, dtype_dispatch, stated};
use crate::kernels_cuda::tensor::Tensor;

#[cfg(feature = "rocm")]
use super::dense;
use dtype::Dtype;

/// The workgroups (blocks) of the skinny kernel, ROCm's few-rows kernel,
/// walking a plain bf16 product of `m x n x k` (`m` up to its 8 rows) one
/// compute unit of the current device holds at once, at its launch's
/// threads and LDS: HIP's occupancy calculator
/// (`hipModuleOccupancyMaxActiveBlocksPerMultiprocessor`) over the kernel's
/// registers and LDS against the compute unit's.
pub fn few_rows_resident_blocks(ctx: &Ctx, m: u32, n: u32, k: u32) -> Result<u32, Error> {
    const OP: &str = "linear.few_rows_occupancy";
    let (m, n, k) = (
        count(OP, "the rows", m)?,
        count(OP, "the columns", n)?,
        count(OP, "the contraction", k)?,
    );
    #[cfg(feature = "rocm")]
    {
        super::gemv::skinny_resident_blocks(ctx, m, n, k)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (ctx, m, n, k);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// The waves hipBLASLt's first heuristic algorithm for a dense bf16 product
/// of `m x n x k` fills on the current device, as its library states the
/// algorithm's kernel (`hip::lt::waves`). `None` where it offers no
/// algorithm or states no waves; where its solution could not be read, the
/// reason is kept for `hip::lt_kernel::pricing`.
#[cfg(feature = "rocm")]
#[must_use]
pub fn waves(m: u32, n: u32, k: u32) -> Option<f64> {
    crate::kernels_cuda::hip::lt::waves(crate::kernels_cuda::hip::lt::Shape {
        m,
        n,
        k,
        bias: false,
        groups: 1,
        f32_out: false,
    })
    .unwrap_or_else(|why| {
        crate::kernels_cuda::hip::lt_kernel::unread(why);
        None
    })
}

/// The most rows ROCm's few-rows kernel (the skinny kernel) walks.
pub const FEW_ROWS: u32 = 8;

pub fn matmul(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    act_x_wt(ctx, "linear.matmul", act, w, None, y)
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
    #[cfg(feature = "rocm")]
    {
        dense::act_x_wt_f32(ctx, OP, act.ptr, w.ptr, y.ptr, m, n, k)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (ctx, m, n, k);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

pub fn lm_head(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    act_x_wt(ctx, "linear.matmul", act, w, None, y)
}

/// [`lm_head`] over a body's padded readouts, `live` a device word holding
/// how many of act's rows are live: past `kernel.gemm.live_from` padded rows
/// only those are multiplied (the rest of y keeps what it held).
pub fn lm_head_live(
    ctx: &Ctx,
    act: Tensor,
    w: Tensor,
    live: u64,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul";
    #[cfg(feature = "rocm")]
    {
        let from = ctx.tuning().gemm_live_from();
        if live != 0
            && from > 0
            && y.rows >= from
            && act.dtype == Dtype::Bf16
            && w.dtype == Dtype::Bf16
            && y.dtype == Dtype::Bf16
            && act.rows == y.rows
            && w.rows == y.width
            && w.width == act.width
            && act.width.is_multiple_of(8)
            && dense::act_x_wt_live(
                ctx, OP, act.ptr, w.ptr, live, y.ptr, y.rows, y.width, act.width,
            )?
        {
            return Ok(());
        }
    }
    let _ = live;
    act_x_wt(ctx, OP, act, w, None, y)
}

pub fn act_x_wt(
    ctx: &Ctx,
    op: &'static str,
    act: Tensor,
    w: Tensor,
    bias: Option<Tensor>,
    y: &mut Tensor,
) -> Result<(), Error> {
    // The libraries' products and the kernels before them are bf16's: a product
    // over f16 takes the one written over its elements.
    if act.dtype == Dtype::F16 {
        super::lane_gemm::act_x_wt(ctx, op, act, w, y)?;
        return match bias {
            Some(bias) => crate::kernels_cuda::elemwise::pointwise::add_bias(ctx, bias, y),
            None => Ok(()),
        };
    }
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    // A weight held at another width than bf16 is refused by name, never read
    // at this one.
    dtype_dispatch!(op, w.dtype, { Bf16 => () });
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

    #[cfg(feature = "rocm")]
    {
        // The gemv folds a bf16 bias into its store; any other tactic leaves it
        // to the add.
        let folded = bias
            .filter(|bias| bias.dtype == Dtype::Bf16)
            .map_or(0, |bias| bias.ptr);
        if dense::act_x_wt(ctx, op, act.ptr, w.ptr, folded, y.ptr, m, n, k)? {
            return Ok(());
        }
        match bias {
            Some(bias) => crate::kernels_cuda::elemwise::pointwise::add_bias(ctx, bias, y),
            None => Ok(()),
        }
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (ctx, w, bias, m, n, k);
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

/// The slab hipBLASLt's products take their workspace in, one a stream
/// (`linear/dense.rs`).
pub(crate) const LT_WORKSPACE: &str = "linear.lt_workspace";

/// The slabs a stream that runs products lays whatever its products' widths
/// (`widest`, `products`, which no ROCm slab here reads): hipBLASLt's workspace at
/// `workspace_mb`. rocBLAS's own workspace is sized by the call that asks
/// it, which no trace states; the walk lays it.
#[must_use]
pub(crate) fn stream_slabs(
    workspace_mb: u32,
    widest: u64,
    products: &[(u32, u64)],
    run: u64,
) -> [(&'static str, u64, crate::dispatch::Laid); 1] {
    let _ = (widest, products, run);
    // (hipBLASLt's workspace is taken by the lane: `scratch_shared`)
    [(
        LT_WORKSPACE,
        u64::from(workspace_mb) << 20,
        crate::dispatch::Laid::Shared,
    )]
}

/// The slabs a kernel runs in pieces of whatever is laid of them: none on
/// ROCm.
pub(crate) const ADAPTIVE: &[&str] = &[];

/// The run the unfused leg's products are laid at a stream, and the least
/// it is halved to: no ROCm kernel runs a product in pieces of a slab
/// ([`ADAPTIVE`]), so neither sizes one; stated as CUDA states them.
pub(crate) const UNFUSED_BYTES: usize = 256 << 20;
/// See [`UNFUSED_BYTES`].
pub(crate) const ANCHOR_WORKING_BYTES: u64 = 16 << 20;

/// The slabs a product of `m` rows over a `[n, k]` plane of 128-wide FP8
/// blocks lays a stream: its rows' e4m3 codes and their block scales
/// (`act_quant::quantized_codes`), and the f32 partials of the most K
/// slices a tile splits into (`act_quant::fp8_partials`, at most eight).
#[must_use]
pub(crate) fn fp8_slabs(m: u32, n: u32, k: u32) -> [(&'static str, u64); 3] {
    let (m, n, k) = (u64::from(m), u64::from(n), u64::from(k));
    [
        ("linear.act_quant_codes", (m * k).max(16)),
        ("linear.act_quant_scales", (m * (k / 128) * 4).max(16)),
        ("linear.fp8_partials", 8 * m * n * 4),
    ]
}

/// The slabs a product of `m` rows over a `[n, k]` MXFP8 plane lays a
/// stream: its rows' e4m3 codes and their 32-wide blocks' exponents
/// (`act_quant::matmul_fp8b32_lanes`).
#[must_use]
pub(crate) fn mx_slabs(m: u32, n: u32, k: u32) -> [(&'static str, u64); 2] {
    let _ = n;
    let (m, k) = (u64::from(m), u64::from(k));
    [
        ("linear.act_quant_codes", (m * k).max(16)),
        ("linear.act_quant_scales", (m * (k / 32)).max(16)),
    ]
}
