//! The LoRA correction (`linear.lora_correct`) from
//! `kernels/linear/lora.slang`: a row a workgroup, its adapter's down
//! projection into workgroup memory and the up projection added onto the
//! row.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, Tier, dtype_dispatch, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const LORA: &str = "linear/lora.slang";

/// The workgroup a row runs on.
const GROUP: u32 = 256;

/// The largest rank the shader stages.
const MAX_RANK: u32 = 256;

/// `y += up(down(x))` per row, `routes` naming each row's adapter in the
/// bank (negative: none), from the window's first element of each. At
/// `Tier::Subgroup` (SPIR-V) subgroups fold the down projection; the baseline
/// folds through workgroup memory and lands column pairs, so it refuses an
/// odd output width.
pub fn correct(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: impl Into<Placed>,
    bank_a: Tensor,
    bank_b: Tensor,
    routes: impl Into<Placed>,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "linear.lora_correct";
    let [x, routes, y]: [Placed; 3] = [x.into(), routes.into(), y.into()];
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_lora_correct_bf16" });
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{OP}` walks i32 adapter ids");
    debug_assert_eq!(y.rows, x.rows, "a correction lands one row per input row");
    debug_assert_eq!(routes.rows, x.rows, "one adapter id per token row");

    let rows = nonzero(OP, "rows", x.rows)?;
    let in_width = nonzero(OP, "the correction's input width", x.width)?;
    let out_width = nonzero(OP, "the correction's output width", y.width)?;
    if !bank_a.width.is_multiple_of(in_width) {
        return Err(refuse(
            OP,
            format!(
                "the down bank is {} wide over an input of {in_width}, which is not a \
                 whole number of ranks",
                bank_a.width
            ),
        ));
    }
    let rank = nonzero(OP, "the adapter bank's rank", bank_a.width / in_width)?;
    if bank_b.width != out_width.saturating_mul(rank) {
        return Err(refuse(
            OP,
            format!(
                "the up bank is {} wide where {out_width} x {rank} is {}",
                bank_b.width,
                out_width.saturating_mul(rank),
            ),
        ));
    }
    if bank_a.rows != bank_b.rows {
        return Err(refuse(
            OP,
            format!(
                "the bank's two planes seat {} and {} adapters",
                bank_a.rows, bank_b.rows
            ),
        ));
    }
    if rank > MAX_RANK {
        return Err(refuse(
            OP,
            format!("the bank's rank is {rank}, above the {MAX_RANK} the shader stages"),
        ));
    }
    let tier = if tier == Tier::Subgroup {
        Tier::Subgroup
    } else {
        Tier::Baseline
    };
    if tier == Tier::Baseline && !out_width.is_multiple_of(2) {
        return Err(refuse(
            OP,
            format!(
                "the correction lands {out_width} columns, odd: the baseline adds column pairs"
            ),
        ));
    }
    ctx.fire(
        Fire::at(LORA, entry)
            .tier(tier)
            .groups([1, rows, 1])
            .group([GROUP, 1, 1]),
        &[
            x.arg(),
            bank_a.arg(),
            bank_b.arg(),
            routes.arg(),
            y.arg_mut(),
            stated(OP, in_width)?.arg(),
            stated(OP, out_width)?.arg(),
            stated(OP, rank)?.arg(),
            1.0f32.arg(),
            x.at.arg(),
            routes.at.arg(),
            y.at.arg(),
        ],
    )
}
