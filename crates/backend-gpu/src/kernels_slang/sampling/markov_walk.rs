//! `sampling.markov_walk` from `kernels/sampling/markov_walk.slang`: a
//! dispatch a depth of the block picks its rows' tokens, then one lands every
//! biased row.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, dtype_dispatch, flat_grid, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::sampling::fold;
use crate::kernels_slang::tensor::{Placed, Tensor};

const WALK: &str = "sampling/markov_walk.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// `biased[r] = logits[r] + head . embed[t]`, `t` the token the row before
/// picked, or at a block's first row its own; `picks[r]` the first largest of
/// that sum in f32, before it is rounded to the logits' element, NaNs
/// skipped. A row's place in its block is `positions - (ends - block + 1)`: a
/// row outside it keeps its logits and picks -1, as one of NaNs alone does,
/// and a token outside the embeddings biases nothing.
#[allow(clippy::too_many_arguments)]
pub fn markov_walk(
    ctx: &Ctx<'_>,
    logits: Placed,
    tokens: Placed,
    positions: Placed,
    ends: Placed,
    embed: Tensor,
    head: Tensor,
    block: u32,
    biased: Placed,
    picks: Placed,
) -> Result<(), Error> {
    const OP: &str = "sampling.markov_walk";
    let (pick, land) = dtype_dispatch!(OP, logits.dtype, {
        Bf16 => ("sampling_markov_walk_pick_bf16", "sampling_markov_walk_land_bf16"),
        F32 => ("sampling_markov_walk_pick_f32", "sampling_markov_walk_land_f32"),
    });
    let rows = nonzero(OP, "rows", logits.rows)?;
    let vocab = nonzero(OP, "the vocabulary", logits.width)?;
    let rank = nonzero(OP, "the embeddings' rank", embed.width)?;
    let block = nonzero(OP, "the block's rows", block)?;
    for (what, t, shape, dtype) in [
        ("biased logits", *biased, [rows, vocab], logits.dtype),
        ("tokens", *tokens, [rows, 1], Dtype::I32),
        ("positions", *positions, [rows, 1], Dtype::I32),
        ("ends", *ends, [rows, 1], Dtype::I32),
        ("picks", *picks, [rows, 1], Dtype::I32),
        ("embeddings", embed, [embed.rows, rank], Dtype::Bf16),
        ("head", head, [vocab, rank], Dtype::Bf16),
    ] {
        if [t.rows, t.width] != shape || t.dtype != dtype {
            return Err(refuse(
                OP,
                format!(
                    "the {what} are [{}, {}] {}, not {shape:?} {dtype}",
                    t.rows, t.width, t.dtype
                ),
            ));
        }
    }
    let halves = rows
        .checked_mul(vocab)
        .and_then(|n| n.checked_add(biased.at % 2))
        .ok_or_else(|| refuse(OP, format!("{rows} rows of {vocab} will not launch")))?;
    let words = match logits.dtype {
        Dtype::Bf16 => halves.div_ceil(2),
        _ => halves,
    };
    let (embeds, steps) = (stated(OP, embed.rows)?, stated(OP, block)?);
    for step in 0..steps {
        ctx.fire(
            Fire::at(WALK, pick).apply(fold(rows, GROUP)),
            &[
                logits.arg(),
                tokens.arg(),
                positions.arg(),
                ends.arg(),
                embed.arg(),
                head.arg(),
                picks.arg_mut(),
                vocab.arg(),
                rank.arg(),
                embeds.arg(),
                steps.arg(),
                step.arg(),
                rows.arg(),
                logits.at.arg(),
                tokens.at.arg(),
                positions.at.arg(),
                ends.at.arg(),
                picks.at.arg(),
            ],
        )?;
    }
    ctx.fire(
        Fire::at(WALK, land).apply(flat_grid(words)),
        &[
            logits.arg(),
            tokens.arg(),
            positions.arg(),
            ends.arg(),
            embed.arg(),
            head.arg(),
            picks.arg(),
            biased.arg_mut(),
            vocab.arg(),
            rank.arg(),
            embeds.arg(),
            steps.arg(),
            rows.arg(),
            logits.at.arg(),
            tokens.at.arg(),
            positions.at.arg(),
            ends.at.arg(),
            picks.at.arg(),
            biased.at.arg(),
        ],
    )
}
