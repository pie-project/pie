use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel, nonzero, refuse, stated};
use crate::kernels_cuda::ssm::Carry;
use crate::kernels_cuda::tensor::{RaggedTensor, RecurrentPool, Tensor};

const FILE: &str = "gather/ngram.hip";

const BLOCK: u32 = 128;

/// The decode update's block: a thread per (row, head), whole rows a block.
const UPDATE_BLOCK: u32 = 256;

#[allow(clippy::cast_sign_loss)]
fn update_launch(rows: u32, heads: i32) -> Launch {
    let heads = heads.max(1) as u32;
    let per_block = (UPDATE_BLOCK / heads).max(1);
    Launch::grid([rows.div_ceil(per_block), 1, 1], [per_block * heads, 1, 1])
}

#[repr(C)]
struct PleHash {
    mults: [u64; 4],
    primes: [u64; 32],
    offsets: [u64; 32],
    ngram: i32,
    heads: i32,
    heads_per_ngram: i32,
    eos: i32,
}

fn hash_arg(
    op: &'static str,
    eos: u32,
    mults: &[u64],
    primes: &[u64],
    offsets: &[u64],
    heads_per_ngram: u32,
) -> Result<PleHash, Error> {
    if mults.is_empty() || mults.len() > 4 {
        return Err(refuse(
            op,
            format!("{} multipliers do not fit the 4-gram ceiling", mults.len()),
        ));
    }
    if primes.len() != offsets.len() || primes.is_empty() || primes.len() > 32 {
        return Err(refuse(
            op,
            format!(
                "{} primes against {} offsets do not fit the 32-head ceiling",
                primes.len(),
                offsets.len()
            ),
        ));
    }
    let expected = (mults.len() - 1) * heads_per_ngram as usize;
    if primes.len() != expected {
        return Err(refuse(
            op,
            format!(
                "{} heads against {} n-gram orders of {heads_per_ngram}",
                primes.len(),
                mults.len() - 1
            ),
        ));
    }
    let mut h = PleHash {
        mults: [0; 4],
        primes: [0; 32],
        offsets: [0; 32],
        ngram: mults.len() as i32,
        heads: primes.len() as i32,
        heads_per_ngram: heads_per_ngram as i32,
        eos: eos as i32,
    };
    h.mults[..mults.len()].copy_from_slice(mults);
    h.primes[..primes.len()].copy_from_slice(primes);
    h.offsets[..offsets.len()].copy_from_slice(offsets);
    Ok(h)
}

#[allow(clippy::too_many_arguments)]
pub fn ngram_ids(
    ctx: &Ctx,
    ids: Tensor,
    state: &RecurrentPool,
    eos: u32,
    mults: &[u64],
    primes: &[u64],
    offsets: &[u64],
    heads_per_ngram: u32,
    map: Option<Tensor>,
    ngram_ids: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.ngram_ids";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` reads i32 token ids");
    id_map(OP, map.as_ref())?;
    debug_assert_eq!(ngram_ids.dtype, Dtype::I32, "`{OP}` lands i32 table rows");
    let h = hash_arg(OP, eos, mults, primes, offsets, heads_per_ngram)?;
    debug_assert_eq!(
        ngram_ids.width,
        primes.len() as u32,
        "one output column per hashed head"
    );
    let n = nonzero(OP, "rows", ids.rows)?;
    // The id window is uncuttable: a piece is the whole row.
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, 1)?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::attn::ple_ngram_ids_update"))
            .apply(update_launch(n, h.heads)),
        &[
            ids.arg(),
            rows.arg(),
            ngram_ids.arg(),
            stated(OP, n)?.arg(),
            ArgValue::of(&h),
            ArgValue::Ptr(map.map_or(0, |t| t.ptr)),
            ctx.stage(),
        ],
    )
}

/// Engram's tokenizer-compressed ids: one i64 per vocabulary row.
fn id_map(op: &'static str, map: Option<&Tensor>) -> Result<(), Error> {
    if let Some(map) = map {
        if map.dtype != Dtype::I64 {
            return Err(refuse(
                op,
                format!(
                    "the id map is {:?}, and the hasher maps through i64",
                    map.dtype
                ),
            ));
        }
        nonzero(op, "the id map's rows", map.rows)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn ngram_ids_chunked(
    ctx: &Ctx,
    ids: RaggedTensor,
    state: &RecurrentPool,
    eos: u32,
    mults: &[u64],
    primes: &[u64],
    offsets: &[u64],
    heads_per_ngram: u32,
    map: Option<Tensor>,
    ngram_ids: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.ngram_ids_chunked";
    debug_assert_eq!(ids.data.dtype, Dtype::I32, "`{OP}` reads i32 token ids");
    id_map(OP, map.as_ref())?;
    debug_assert_eq!(ngram_ids.dtype, Dtype::I32, "`{OP}` lands i32 table rows");
    let h = hash_arg(OP, eos, mults, primes, offsets, heads_per_ngram)?;
    let lanes = nonzero(OP, "request lanes", ids.indptr.rows.saturating_sub(1))?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, 1)?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::attn::ple_ngram_ids_chunked"))
            .apply(Launch::grid([lanes, 1, 1], [BLOCK, 1, 1])),
        &[
            ids.data.arg(),
            rows.arg(),
            ids.indptr.arg(),
            ngram_ids.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            ArgValue::of(&h),
            ArgValue::Ptr(map.map_or(0, |t| t.ptr)),
            state.snapshots.indptr.arg(),
            state.snapshots.rows.arg(),
            state.snapshots.slots.arg(),
            ctx.stage(),
        ],
    )
}

/// The ids of a fire whose lanes buffer their rows ([`Carry`], plane 0 the
/// ids): each lane's window reads the rows it carries past its state, its own
/// rows land in its buffer, and the state is stored at the lane's commit
/// length where it folds. `indptr` absent: a row a lane.
#[allow(clippy::too_many_arguments)]
pub fn ngram_ids_carried(
    ctx: &Ctx,
    ids: Tensor,
    indptr: Option<Tensor>,
    state: &RecurrentPool,
    eos: u32,
    mults: &[u64],
    primes: &[u64],
    offsets: &[u64],
    heads_per_ngram: u32,
    map: Option<Tensor>,
    ngram_ids: &mut Tensor,
    carry: &Carry,
) -> Result<(), Error> {
    const OP: &str = "gather.ngram_ids";
    debug_assert_eq!(ids.dtype, Dtype::I32, "`{OP}` reads i32 token ids");
    id_map(OP, map.as_ref())?;
    debug_assert_eq!(ngram_ids.dtype, Dtype::I32, "`{OP}` lands i32 table rows");
    let h = hash_arg(OP, eos, mults, primes, offsets, heads_per_ngram)?;
    let lanes = indptr.map_or(ids.rows, |indptr| indptr.rows.saturating_sub(1));
    let lanes = nonzero(OP, "request lanes", lanes)?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, 1)?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::attn::ple_ngram_ids_carried"))
            .apply(Launch::grid([lanes, 1, 1], [BLOCK, 1, 1])),
        &[
            ids.arg(),
            rows.arg(),
            ArgValue::Ptr(indptr.map_or(0, |indptr| indptr.ptr)),
            ngram_ids.arg(),
            stated(OP, lanes)?.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            carry.arg(),
            ArgValue::of(&h),
            ArgValue::Ptr(map.map_or(0, |t| t.ptr)),
            ctx.stage(),
        ],
    )
}

/// Folds each beam group's shared rows into its window of `span` ids, ahead
/// of the step that reads it.
pub fn ngram_ids_fold(
    ctx: &Ctx,
    state: &RecurrentPool,
    span: u32,
    carry: &Carry,
    folds: Tensor,
    groups: u32,
) -> Result<(), Error> {
    const OP: &str = "gather.ngram_ids group fold";
    if groups == 0 {
        return Ok(());
    }
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, 1)?;
    ctx.fire(
        OP,
        Fire::at(fold_kernel()).apply(Launch::grid([1, 1, 1], [1, 1, 1])),
        &[
            rows.arg(),
            stated(OP, span)?.arg(),
            carry.arg(),
            folds.arg(),
            stated(OP, groups)?.arg(),
        ],
    )
}

/// The window's group fold kernel ([`ngram_ids_fold`]).
pub(crate) fn fold_kernel() -> &'static crate::kernels_cuda::jit::Kernel {
    kernel(FILE, "::pie::attn::ple_ngram_ids_fold")
}
