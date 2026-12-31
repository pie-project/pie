//! Host-only: fallback launcher and helpers for `kernels/cuda/attn/merge.cu`
//! (owned on CUDA by `kernels/cuda/attn/attn.poem`).
//!
//! Partial attention states folded into one (`attn/merge.cu`): the split-KV
//! fold, the LSE merge, the sink rescale and the logit softcap.
#![allow(unsafe_code)]

use crate::kernels_cuda::attn::fa2::NUM_THREADS;
use crate::kernels_cuda::attn::fa2::abi::Partials;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Kernel, Launch, kernel, refuse};
const MERGE: &str = "attn/merge.cu";

const NUM_SMEM_STAGES: u32 = 4;

#[must_use]
const fn merge_geometry(head_dim: u32) -> Option<(u32, u32, u32)> {
    let vec_size = match head_dim {
        64 | 128 | 256 => 8,
        512 => 16,
        _ => return None,
    };
    let bdx = head_dim / vec_size;
    Some((vec_size, bdx, NUM_THREADS / bdx))
}

#[must_use]
const fn merge_smem_bytes(head_dim: u32) -> Option<u32> {
    let Some((_, _, bdy)) = merge_geometry(head_dim) else {
        return None;
    };
    Some(NUM_SMEM_STAGES * bdy * head_dim * 2 + NUM_THREADS * 4)
}

pub(crate) fn merge_varlen_inst(head_dim: u32) -> Option<String> {
    let (vec_size, bdx, bdy) = merge_geometry(head_dim)?;
    Some(format!(
        "::pie::attn::fa2::PersistentVariableLengthMergeStatesKernel<\
         {vec_size}, {bdx}, {bdy}, {NUM_SMEM_STAGES}, \
         ::pie::attn::merge_lse::DTypeIn, ::pie::attn::merge_lse::DTypeO, \
         ::pie::attn::merge_lse::IdType>",
    ))
}

fn no_merge_row(op: &'static str) -> Error {
    refuse(
        op,
        "no cascade merge is stamped at this head width -- 64, 128, 256 and 512 are here",
    )
}

fn grid_blocks(per_sm: u32, max_seq_len: u32, num_heads: u32, num_sms: u32) -> u32 {
    let work_bound = max_seq_len
        .saturating_mul(num_heads)
        .div_ceil(num_sms)
        .max(1);
    per_sm.min(work_bound).saturating_mul(num_sms).max(num_sms)
}

#[cfg(feature = "cuda")]
fn merge_blocks_per_sm(merge: &'static Kernel, smem: u32) -> u32 {
    use cudarc::driver::sys as dr;

    let Ok(resolved) = merge.resolve() else {
        return 1;
    };
    let mut blocks: core::ffi::c_int = 0;

    // SAFETY: `blocks` is a local out-pointer and `resolved.function` is a
    // handle the cache keeps loaded for the process; the query launches
    // nothing.
    let code = unsafe {
        dr::cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &raw mut blocks,
            resolved.function,
            i32::try_from(NUM_THREADS).unwrap_or(i32::MAX),
            usize::try_from(smem).unwrap_or(usize::MAX),
        )
    };
    if code != dr::CUresult::CUDA_SUCCESS {
        return 1;
    }
    u32::try_from(blocks).unwrap_or(1).max(1)
}

#[cfg(not(feature = "cuda"))]
fn merge_blocks_per_sm(_merge: &'static Kernel, _smem: u32) -> u32 {
    1
}

/// The split's partials folded a warp a (row, head), straight from global
/// memory: a decode's rows hold two or three partials each, which the
/// staged persistent merge spends most of its time synchronizing over.
fn fold_warp(ctx: &Ctx, op: &'static str, split: &Partials, num_sms: u32) -> Result<(), Error> {
    let sink = if split.sinks_f32 {
        "float"
    } else {
        "::pie::bf16"
    };
    const WARPS: u32 = 8;
    let pairs = split.max_seq_len.saturating_mul(split.num_heads);
    let blocks = pairs.div_ceil(WARPS).clamp(1, num_sms.saturating_mul(8));
    // A narrower live width folds its columns alone.
    let live = match split.live {
        live if live != 0 && live < split.head_dim && live.is_multiple_of(64) => {
            format!(", {live}")
        }
        _ => String::new(),
    };
    ctx.fire(
        op,
        Fire::at(kernel(
            MERGE,
            &format!(
                "::pie::attn::merge_partials_warp<{}, {sink}{live}>",
                split.head_dim
            ),
        ))
        .apply(Launch::grid([blocks, 1, 1], [32 * WARPS, 1, 1])),
        &[
            ArgValue::Ptr(split.tmp_v),
            ArgValue::Ptr(split.tmp_s),
            ArgValue::Ptr(split.indptr),
            ArgValue::Ptr(split.o),
            ArgValue::Ptr(split.lse),
            split.max_seq_len.arg(),
            ArgValue::Ptr(split.seq_len),
            split.num_heads.arg(),
            ArgValue::Ptr(split.sinks),
            ctx.stage(),
        ],
    )
}

/// Folds the split's partials; `Ok(true)` where the fold also scaled the
/// output by the split's sinks (the warp fold, where the profile takes it),
/// `Ok(false)` where the caller still owes them.
pub(crate) fn fold(ctx: &Ctx, op: &'static str, split: &Partials) -> Result<bool, Error> {
    let head_dim = split.head_dim;
    let (_, bdx, bdy) = merge_geometry(head_dim).ok_or_else(|| no_merge_row(op))?;
    let smem = merge_smem_bytes(head_dim).ok_or_else(|| no_merge_row(op))?;
    let merge = kernel(
        MERGE,
        &merge_varlen_inst(head_dim).ok_or_else(|| no_merge_row(op))?,
    );
    for (ptr, which) in [
        (split.tmp_v, "the partial value plane"),
        (split.tmp_s, "the partial state plane"),
        (split.indptr, "the merge indptr"),
        (split.o, "the folded output"),
    ] {
        if ptr == 0 {
            return Err(refuse(op, format!("{which} the fold reads is null")));
        }
    }

    let num_sms = ctx.multiprocessors().unwrap_or(1).max(1);
    // A wide batch's rows hold a few partials each and fold a warp a row; a
    // narrow one's rows hold many, which the staged merge pipelines.
    // With sinks the warp fold takes every batch: it lands them in the same
    // pass, which outweighs the staged merge's edge on a narrow batch.
    let pairs = split.max_seq_len.saturating_mul(split.num_heads);
    if ctx.tuning().merge_warp()
        && head_dim.is_multiple_of(64)
        && (pairs >= num_sms * 8 || split.sinks != 0)
    {
        return fold_warp(ctx, op, split, num_sms).map(|()| split.sinks != 0);
    }
    let unsinked = Partials { sinks: 0, ..*split };
    let split = &unsinked;
    let blocks = grid_blocks(
        merge_blocks_per_sm(merge, smem),
        split.max_seq_len,
        split.num_heads,
        num_sms,
    );

    ctx.fire(
        op,
        Fire::at(merge).apply(
            Launch::grid([blocks, 1, 1], [bdx, bdy, 1])
                .smem(smem)
                .programmatic(ctx.tuning().pdl()),
        ),
        &[
            ArgValue::Ptr(split.tmp_v),
            ArgValue::Ptr(split.tmp_s),
            ArgValue::Ptr(split.indptr),
            ArgValue::Ptr(split.o),
            ArgValue::Ptr(split.lse),
            split.max_seq_len.arg(),
            ArgValue::Ptr(split.seq_len),
            split.num_heads.arg(),
            ctx.stage(),
        ],
    )
    .map(|()| false)
}
