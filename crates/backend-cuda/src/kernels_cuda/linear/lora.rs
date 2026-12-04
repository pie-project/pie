//! Host-only: fallback launcher for `kernels/cuda/linear/lora.cu` (owned by
//! `kernels/cuda/linear/linear.poem` `fused.lora_shrink_expand`), plus uncovered
//! `Def::Bank(AdapterBundle)` `Linear::IndexedMatmul` (`bank_select`) and
//! `Gather::Rows` (`bank_gather`) reference floor kernels.

use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const LORA: &str = "linear/lora.cu";

const BLOCK: u32 = 256;

const WAIST: &str = "linear.lora.waist";

#[derive(Debug, Clone, Copy)]
pub struct Segments {
    pub list: Tensor,
    pub count: u32,
    pub cap: u32,
    pub max_rows: u32,
}

fn elem_bytes(dt: Dtype) -> usize {
    match dt {
        Dtype::F32 => 4,
        _ => 2,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn correct(
    ctx: &Ctx,
    x: Tensor,
    bank_a: Tensor,
    bank_b: Tensor,
    routes: Tensor,
    y_in: Tensor,
    y_out: &mut Tensor,
    scaling: f32,
    segments: Option<Segments>,
) -> Result<(), Error> {
    const OP: &str = "fused.lora_shrink_expand";

    let t = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        F32 => "float"
    });
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{OP}` walks i32 adapter ids");
    debug_assert_eq!(bank_a.dtype, x.dtype);
    debug_assert_eq!(bank_b.dtype, x.dtype);

    let rows = nonzero(OP, "rows", x.rows)?;
    let in_width = nonzero(OP, "the correction's input width", x.width)?;
    let out_width = nonzero(OP, "the correction's output width", y_out.width)?;
    let rank = nonzero(OP, "the adapter bank's rank", bank_a.rows)?;
    if bank_a.width != in_width || bank_b.rows != out_width || bank_b.width != rank {
        return Err(refuse(
            OP,
            format!(
                "adapter banks [{}, {}] and [{}, {}] do not match in={in_width}, out={out_width}",
                bank_a.rows, bank_a.width, bank_b.rows, bank_b.width
            ),
        ));
    }

    if let Some(seg) = segments
        && seg.count == 0
    {
        return Ok(());
    }

    let bytes = (rows as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(elem_bytes(x.dtype));
    let waist = ctx.scratch_shared(OP, WAIST, bytes)?;
    let projected = Tensor::new(waist as u64, rows, rank, x.dtype);

    let in_i = stated(OP, in_width)?;
    let rank_i = stated(OP, rank)?;
    let out_i = stated(OP, out_width)?;
    let (grid_a, grid_b, list, segs) = match segments {
        None => (
            [rank.div_ceil(BLOCK), rows, 1],
            [out_width.div_ceil(BLOCK), rows, 1],
            ArgValue::ABSENT,
            0i32,
        ),
        Some(seg) => {
            let gy = seg.max_rows.max(1);
            let gz = seg.cap.max(seg.count).max(1);
            (
                [rank.div_ceil(BLOCK), gy, gz],
                [out_width.div_ceil(BLOCK), gy, gz],
                seg.list.arg(),
                stated(OP, seg.count)?,
            )
        }
    };

    ctx.fire(
        OP,
        Fire::at(kernel(LORA, &format!("::pie::linear::lora_project<{t}>")))
            .apply(Launch::grid(grid_a, [BLOCK, 1, 1])),
        &[
            routes.arg(),
            x.arg(),
            bank_a.arg(),
            projected.arg(),
            list,
            segs.arg(),
            in_i.arg(),
            rank_i.arg(),
            ctx.stage(),
        ],
    )?;

    ctx.fire(
        OP,
        Fire::at(kernel(LORA, &format!("::pie::linear::lora_combine<{t}>")))
            .apply(Launch::grid(grid_b, [BLOCK, 1, 1])),
        &[
            routes.arg(),
            projected.arg(),
            bank_b.arg(),
            y_in.arg(),
            y_out.arg(),
            list,
            segs.arg(),
            rank_i.arg(),
            out_i.arg(),
            scaling.arg(),
            ctx.stage(),
        ],
    )
}

/// Uncovered fallback for `Linear::IndexedMatmul` over a 2D `Def::Bank(AdapterBundle)`.
pub fn bank_select(
    ctx: &Ctx,
    x: Tensor,
    bank: Tensor,
    routes: Tensor,
    y_out: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    let t = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        F32 => "float"
    });
    let rows = nonzero(OP, "rows", x.rows)?;
    let in_width = nonzero(OP, "input width", x.width)?;
    let out_width = nonzero(OP, "output width", y_out.width)?;
    let in_i = stated(OP, in_width)?;
    let out_i = stated(OP, out_width)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            LORA,
            &format!("::pie::linear::lora_bank_select<{t}>"),
        ))
        .apply(Launch::grid(
            [out_width.div_ceil(BLOCK), rows, 1],
            [BLOCK, 1, 1],
        )),
        &[
            routes.arg(),
            x.arg(),
            bank.arg(),
            y_out.arg(),
            in_i.arg(),
            out_i.arg(),
            ctx.stage(),
        ],
    )
}

/// Uncovered fallback for `Gather::Rows` over a 1D `Def::Bank(AdapterBundle)`.
pub fn bank_gather(
    ctx: &Ctx,
    bank: Tensor,
    routes: Tensor,
    y_out: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.rows";
    let t = dtype_dispatch!(OP, y_out.dtype, {
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        F32 => "float"
    });
    let rows = nonzero(OP, "rows", y_out.rows)?;
    let width = nonzero(OP, "width", y_out.width)?;
    let width_i = stated(OP, width)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            LORA,
            &format!("::pie::linear::lora_bank_gather<{t}>"),
        ))
        .apply(Launch::grid([width.div_ceil(BLOCK), rows, 1], [BLOCK, 1, 1])),
        &[routes.arg(), bank.arg(), y_out.arg(), width_i.arg(), ctx.stage()],
    )
}
