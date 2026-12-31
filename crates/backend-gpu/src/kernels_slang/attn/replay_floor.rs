//! `attn.replay_floor` from `kernels/attn/replay_floor.slang`: each row's
//! lane's floor, marked past its rows or read from its state.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, flat_grid, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::{RowSpan, StatePool};
use crate::kernels_slang::tensor::Tensor;

/// `floors`, a row each of the window's: with `mark` the position past its
/// lane's last row, which the lane's state takes; without, what the state
/// holds. `window` is its rows of `positions` and `floors`, bound whole; row
/// `r`'s record is at row `row0 + r` of `state.slots`.
pub fn replay_floor(
    ctx: &Ctx<'_>,
    [positions, floors]: [Tensor; 2],
    (indptr, lanes): (Tensor, u32),
    state: &StatePool,
    mark: bool,
    row0: u32,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "attn.replay_floor";
    if [positions, indptr, floors, state.bank]
        .iter()
        .any(|t| t.dtype != Dtype::I32 || t.width != 1)
        || positions.rows != floors.rows
    {
        return Err(refuse(
            OP,
            "positions, the floors they land and a lane's own are one i32 each",
        ));
    }
    let count = if mark { lanes } else { window.rows };
    if count == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at("attn/replay_floor.slang", "attn_replay_floor").apply(flat_grid(count)),
        &[
            &[
                positions.arg(),
                indptr.arg(),
                state.slots.arg(),
                floors.arg_mut(),
            ][..],
            &state.piece_args(true),
            &[
                u32::from(mark).arg(),
                count.arg(),
                row0.arg(),
                window.row0.arg(),
            ],
        ]
        .concat(),
    )
}
