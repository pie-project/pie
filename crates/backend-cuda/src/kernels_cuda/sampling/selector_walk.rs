//! Host-only: fallback launcher and tests for `kernels/cuda/sampling/selector_walk.cu`
//! (owned on CUDA by `kernels/cuda/sampling/sampling.poem`).

use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::{RaggedTensor, Tensor};

const FILE: &str = "sampling/selector_walk.cu";

const THREADS: u32 = 256;

const MAX_K: u32 = THREADS / 16;

#[allow(clippy::too_many_arguments)]
pub fn selector_walk(
    ctx: &Ctx,
    cand: RaggedTensor,
    unary: Tensor,
    hp: Option<Tensor>,
    tokens: Tensor,
    pred: Tensor,
    succ: Tensor,
    first: u32,
    picks: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "sampling.selector_walk";
    let t = dtype_dispatch!(OP, pred.dtype, { Bf16 => "::pie::bf16", F32 => "float" });
    if succ.dtype != pred.dtype || hp.is_some_and(|h| h.dtype != pred.dtype) {
        return Err(refuse(
            OP,
            format!(
                "the codebooks are {:?} / {:?} and the projected hidden {:?}; the kernel reads one element type",
                pred.dtype,
                succ.dtype,
                hp.map(|h| h.dtype)
            ),
        ));
    }
    if first > 1 {
        return Err(refuse(
            OP,
            format!(
                "the first slot row is {first}; a span's anchor is row 0 and its first mask row 1"
            ),
        ));
    }
    if cand.data.dtype != Dtype::I32
        || cand.indptr.dtype != Dtype::I32
        || tokens.dtype != Dtype::I32
    {
        return Err(refuse(OP, "the candidates, the CSR and the tokens are i32"));
    }
    if unary.dtype != Dtype::F32 || picks.dtype != Dtype::I32 {
        return Err(refuse(OP, "the unary logits are f32 and the picks i32"));
    }
    let lanes = match cand.indptr.rows.checked_sub(1) {
        Some(lanes) if lanes > 0 => lanes,
        _ => {
            return Err(refuse(
                OP,
                "the request CSR this fire names spans no request",
            ));
        }
    };
    let k = nonzero(OP, "candidates a slot", cand.data.width)?;
    if k > MAX_K {
        return Err(refuse(
            OP,
            format!("{k} candidates a slot; the walk lanes out at {MAX_K}"),
        ));
    }
    let rank = nonzero(OP, "the codebooks' rank", pred.width)?;
    if succ.width != rank || hp.is_some_and(|h| h.width != rank) {
        return Err(refuse(
            OP,
            format!(
                "the codebooks are {} / {} wide and the projected hidden {:?}",
                pred.width,
                succ.width,
                hp.map(|h| h.width)
            ),
        ));
    }
    if pred.rows != succ.rows {
        return Err(refuse(
            OP,
            format!(
                "the codebooks disagree on the vocabulary: {} against {} rows",
                pred.rows, succ.rows
            ),
        ));
    }
    let vocab = nonzero(OP, "the codebooks' vocabulary", pred.rows)?;
    if unary.rows != cand.data.rows || unary.width != k {
        return Err(refuse(
            OP,
            "the unary logits are not one row of `k` per candidate row",
        ));
    }
    if picks.rows != cand.data.rows
        || tokens.rows != cand.data.rows
        || hp.is_some_and(|h| h.rows != cand.data.rows)
    {
        return Err(refuse(
            OP,
            format!(
                "hp, tokens and picks carry one row per candidate row: {} candidate rows \
                 against picks {}, tokens {}, hp {:?}",
                cand.data.rows,
                picks.rows,
                tokens.rows,
                hp.map(|h| h.rows)
            ),
        ));
    }
    let hp_arg = hp.map_or_else(|| pred.arg(), |h| h.arg());
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::sampling::selector_walk<{t}>"),
        ))
        .apply(Launch::per_row(lanes, THREADS)),
        &[
            cand.data.arg(),
            cand.indptr.arg(),
            unary.arg(),
            hp_arg,
            tokens.arg(),
            pred.arg(),
            succ.arg(),
            picks.arg(),
            stated(OP, k)?.arg(),
            stated(OP, rank)?.arg(),
            stated(OP, vocab)?.arg(),
            stated(OP, u32::from(hp.is_some()))?.arg(),
            stated(OP, first)?.arg(),
            ctx.stage(),
        ],
    )
}
