//! The vendor-library leg: rocBLAS's batched GEMM over the routes bucketed by expert.

#[allow(clippy::wildcard_imports)]
use super::*;

#[cfg(feature = "rocm")]
pub(super) const fn block_rows(per_expert: u32) -> u32 {
    let want = per_expert.next_power_of_two();
    if want < 16 {
        16
    } else if want > 128 {
        128
    } else {
        want
    }
}

/// The most the rocBLAS leg stages (its blocks' rows in and out), held for
/// good (`jit::device` places every slab at load): a chosen bound, not a measured one; a wider
/// shape takes the grouped kernels.
#[cfg(feature = "rocm")]
pub(super) const GROUP_WORKSPACE_CAP: u64 = 512 << 20;

/// Whether the rocBLAS leg seats its experts and its staged workspace fits.
#[cfg(feature = "rocm")]
pub(super) fn blas_worth(x: Tensor, y: &Tensor, fan: &Selected, count: u32) -> bool {
    if count > MAX_EXPERTS {
        return false;
    }
    let block = block_rows(fan.route_count.div_ceil(count));
    let blocks = u64::from(count) + u64::from(fan.route_count.div_ceil(block));
    let staged = (blocks * u64::from(block))
        .saturating_mul(u64::from(x.width) + u64::from(y.width))
        .saturating_mul(x.dtype.bytes_ceil());
    staged <= GROUP_WORKSPACE_CAP
}

/// The rocBLAS leg: routes bucketed into blocks of one expert, gathered,
/// multiplied as one batched GEMM, and scattered back.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
pub(super) fn select_grouped_blas(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    bank: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    experts: u32,
    table: ExpertTable,
) -> Result<(), Error> {
    use crate::kernels_cuda::hip::blas::{self, Operand};
    use crate::kernels_cuda::hip::sys;

    let (t, scalar) = match x.dtype {
        Dtype::Bf16 => ("::pie::bf16", sys::BLAS_BF16),
        Dtype::F16 => ("::pie::f16", sys::BLAS_F16),
        other => {
            return Err(refuse(
                op,
                format!("the grouped leg hands rocBLAS a 16-bit bank and this one is {other:?}"),
            ));
        }
    };
    let handle = ctx.blas(op)?;

    let fan = selected(op, x, routes, y)?;
    let per_expert = fan.route_count.div_ceil(experts);
    let block = block_rows(per_expert);
    let blocks = experts + fan.route_count.div_ceil(block);
    let rows = blocks.checked_mul(block).ok_or_else(|| {
        refuse(
            op,
            format!("{blocks} blocks of {block} rows overflow the fire"),
        )
    })?;

    let k = stated(op, x.width)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", y.width)?)?;
    let route_count = stated(op, fan.route_count)?;
    let aligned_rows = stated(op, rows)?;
    let block_size = stated(op, block)?;
    let max_blocks = stated(op, blocks)?;
    let expert_count = stated(op, experts)?;

    let elem = x.dtype.bytes_ceil();
    let slab = |name: &'static str, bytes: u64| -> Result<u64, Error> {
        usize::try_from(bytes)
            .map_err(|_| {
                refuse(
                    op,
                    format!("{name} wants {bytes} bytes, past this host's usize"),
                )
            })
            .and_then(|bytes| ctx.scratch(op, name, bytes))
            .map(|ptr| ptr as usize as u64)
    };
    let sorted = slab("linear.moe_group_sorted", u64::from(rows) * 4)?;
    let expert_ids = slab("linear.moe_group_experts", u64::from(blocks) * 4)?;
    let staged_in = slab(
        "linear.moe_group_in",
        u64::from(rows) * u64::from(x.width) * elem,
    )?;
    let staged_out = slab(
        "linear.moe_group_out",
        u64::from(rows) * u64::from(y.width) * elem,
    )?;
    let ptrs = slab("linear.moe_group_ptrs", u64::from(blocks) * 3 * 8)?;
    let w_ptrs = ptrs;
    let act_ptrs = ptrs + u64::from(blocks) * 8;
    let out_ptrs = ptrs + u64::from(blocks) * 16;

    ctx.fire(
        op,
        Fire::at(kernel(FILE, "::pie::linear::moe_align_decode<::pie::i32>"))
            .apply(Launch::grid([1, 1, 1], [BLOCK, 1, 1]).smem((3 * experts + 34) * 4)),
        &[
            routes.arg(),
            ArgValue::Ptr(sorted),
            ArgValue::Ptr(expert_ids),
            ArgValue::ABSENT,
            route_count.arg(),
            expert_count.arg(),
            block_size.arg(),
            max_blocks.arg(),
            ArgValue::ABSENT,
        ],
    )?;

    let gather_fan = if fan.by_token { fan.top_k } else { 1 };
    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::gather_moe_aligned_inputs<{t}>"),
        ))
        .apply(Launch::grid(
            [rows, x.width.div_ceil(BLOCK), 1],
            [BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            ArgValue::Ptr(sorted),
            ArgValue::Ptr(staged_in),
            route_count.arg(),
            aligned_rows.arg(),
            gather_fan.arg(),
            k.arg(),
            (-1i32).arg(),
            stated(op, x.rows)?.arg(),
        ],
    )?;

    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::build_moe_leg_ptrs<{t}>"),
        ))
        .apply(Launch::flat(blocks, BLOCK)),
        &[
            ArgValue::Ptr(expert_ids),
            bank.arg(),
            ArgValue::Ptr(staged_in),
            ArgValue::Ptr(staged_out),
            ArgValue::Ptr(w_ptrs),
            ArgValue::Ptr(act_ptrs),
            ArgValue::Ptr(out_ptrs),
            max_blocks.arg(),
            block_size.arg(),
            k.arg(),
            n.arg(),
            ArgValue::Ptr(table.table),
            ArgValue::Ptr(table.hits),
            ArgValue::Ptr(sorted),
            route_count.arg(),
        ],
    )?;

    // SAFETY: `handle` is this context's live rocBLAS handle. The three
    // pointer arrays hold `blocks` entries each, written by the launch above
    // into slabs this context owns and holds for the fire's life.
    unsafe {
        blas::bind(handle, ctx.stream())?;
        blas::gemm_batched(
            handle,
            sys::BLAS_OP_T,
            sys::BLAS_OP_N,
            n,
            block_size,
            k,
            Operand::new(w_ptrs, scalar, k),
            Operand::new(act_ptrs, scalar, k),
            Operand::new(out_ptrs, scalar, n),
            max_blocks,
            &mut ctx.blas_workspace(op),
        )
    }
    .map_err(|why| {
        refuse(
            op,
            format!("{why} at {max_blocks} blocks of M={block_size} N={n} K={k}"),
        )
    })?;

    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::reorder_moe_aligned_output<{t}>"),
        ))
        .apply(Launch::grid(
            [rows, y.width.div_ceil(BLOCK), 1],
            [BLOCK, 1, 1],
        )),
        &[
            ArgValue::Ptr(staged_out),
            ArgValue::Ptr(sorted),
            y.arg(),
            route_count.arg(),
            aligned_rows.arg(),
            n.arg(),
            (-1i32).arg(),
            0i32.arg(),
            ArgValue::ABSENT,
        ],
    )
}
