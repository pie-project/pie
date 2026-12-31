//! `sampling.selector_walk` from `kernels/sampling/selector_walk.slang`: a
//! block draft's greedy walk over its candidates, one workgroup a lane.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::sampling::fold;
use crate::kernels_slang::ssm::Csr;
use crate::kernels_slang::tensor::{Placed, Tensor};

const WALK: &str = "sampling/selector_walk.slang";

/// The workgroup width it is built at: an invocation a candidate.
const GROUP: u32 = 16;

/// Each lane's rows of `cand` walked in order: a candidate scores
/// `unary + sum(pred[prev] * hp[row] * succ[candidate])` (`hp` 1 where there
/// is none), the first largest is the row's pick and the next row's `prev`,
/// the lane's token its first row's. With `first` 1 a lane's anchor row takes
/// its first candidate unscored.
#[allow(clippy::too_many_arguments)]
pub fn selector_walk(
    ctx: &Ctx<'_>,
    cand: Placed,
    csr: Csr,
    unary: Placed,
    hp: Option<Placed>,
    tokens: Placed,
    pred: Tensor,
    succ: Tensor,
    first: u32,
    picks: Placed,
) -> Result<(), Error> {
    const OP: &str = "sampling.selector_walk";
    let rows = nonzero(OP, "rows", cand.rows)?;
    let k = nonzero(OP, "candidates a row", cand.width)?;
    let rank = nonzero(OP, "the codebooks' rank", pred.width)?;
    let vocab = nonzero(OP, "the codebooks' vocabulary", pred.rows)?;
    let lanes = csr.lanes(OP)?;
    if k > GROUP {
        return Err(refuse(
            OP,
            format!("{k} candidates a row, above the {GROUP} it scores"),
        ));
    }
    if first > 1 {
        return Err(refuse(
            OP,
            format!("the first scored row is {first}; a block's anchor is row 0"),
        ));
    }
    for (what, t, shape, dtype) in [
        ("candidates", Some(*cand), [rows, k], Dtype::I32),
        ("unary logits", Some(*unary), [rows, k], Dtype::F32),
        (
            "projected hidden",
            hp.map(|hp| *hp),
            [rows, rank],
            Dtype::Bf16,
        ),
        ("tokens", Some(*tokens), [rows, 1], Dtype::I32),
        ("picks", Some(*picks), [rows, 1], Dtype::I32),
        ("predecessors", Some(pred), [vocab, rank], Dtype::Bf16),
        ("successors", Some(succ), [vocab, rank], Dtype::Bf16),
    ] {
        if let Some(t) = t
            && ([t.rows, t.width] != shape || t.dtype != dtype)
        {
            return Err(refuse(
                OP,
                format!(
                    "the {what} are [{}, {}] {}, not {shape:?} {dtype}",
                    t.rows, t.width, t.dtype
                ),
            ));
        }
    }
    let (hidden, hp_from) = match hp {
        Some(hp) => (hp.arg(), hp.at),
        None => (ctx.absent()?, 0),
    };
    ctx.fire(
        Fire::at(WALK, "sampling_selector_walk_bf16").apply(fold(lanes, GROUP)),
        &[
            cand.arg(),
            csr.table.arg(),
            unary.arg(),
            hidden,
            tokens.arg(),
            pred.arg(),
            succ.arg(),
            picks.arg_mut(),
            k.arg(),
            rank.arg(),
            stated(OP, vocab)?.arg(),
            u32::from(hp.is_some()).arg(),
            first.arg(),
            csr.at.arg(),
            lanes.arg(),
            rows.arg(),
            cand.at.arg(),
            unary.at.arg(),
            hp_from.arg(),
            tokens.at.arg(),
            picks.at.arg(),
        ],
    )
}
