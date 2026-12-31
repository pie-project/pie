use super::{DecodePlan, Front, Paged};
use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, stated};
use crate::kernels_metal::tuning::SdpaMppRows;
use crate::kernels_metal::{Error, KvPool, Tensor};
use dtype::Dtype;

pub fn enabled(pool: &KvPool, dim: u32) -> bool {
    pool.q8
        && matches!(dim, 64 | 128 | 256 | 512)
        && pool.keys.dtype == Dtype::Bf16
        && pool.values.dtype == Dtype::Bf16
        && pool.head_stride == u64::from(dim)
        && pool.keys.width == pool.values.width
        && u64::from(pool.keys.width) == pool.seq_stride
}

/// Whether the MPP kernel serves a `dim`-wide head over a bf16 pool of
/// `page_size`-token pages at all: what no row count or mask changes. A
/// 32-key tile is one page of 32 or two of 16.
pub(super) fn mpp_serves(dim: u32, page_size: i32) -> bool {
    matches!(dim, 64 | 128 | 256) && super::arbiter::MPP_PAGE_SIZES.contains(&page_size)
}

/// Whether the register-fed kernel alone serves a `dim`-wide head over a bf16
/// pool of `page_size`-token pages: 512-wide heads (Gemma 4's global layers),
/// four simdgroups a head, which the MPP kernel has no form of.
pub(super) fn register_only(dim: u32, page_size: i32, register: bool) -> bool {
    register && dim == 512 && super::arbiter::MPP_PAGE_SIZES.contains(&page_size)
}

/// Whether the MPP kernel serves these rows over a pool stored as it was written.
pub(super) fn mpp_fits(
    q: Tensor,
    pool: &KvPool,
    dim: u32,
    front: Front,
    lse: bool,
    rows: SdpaMppRows,
) -> bool {
    // (rows that read past their own key too: the register-fed kernel's)
    (front.causal() || rows.register)
        && (!lse || dim == 64)
        && q.rows >= rows.from
        && (mpp_serves(dim, pool.page_size) || register_only(dim, pool.page_size, rows.register))
        && pool.keys.dtype == Dtype::Bf16
        && pool.values.dtype == Dtype::Bf16
        && pool.head_stride == u64::from(dim)
        && pool.keys.width == pool.values.width
        && u64::from(pool.keys.width) == pool.seq_stride
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    plan: &DecodePlan,
    window: Option<u32>,
    front: Front,
    dim: u32,
    scale: f32,
    out: Tensor,
    lse: Option<Tensor>,
    allow_mpp: bool,
    rows: SdpaMppRows,
) -> Result<(), Error> {
    let shape = Paged::of(op, q, pool, window, front, dim)?;
    let q8 = enabled(pool, dim);
    let SdpaMppRows {
        from,
        direct_from,
        paired_below,
        register,
    } = rows;
    let wide = !q8 && register_only(dim, pool.page_size, register);
    let mpp = allow_mpp
        && (front.causal() || (register && !q8))
        && (lse.is_none() || (dim == 64 && !q8))
        // A q8 pool's kernels read 32-token pages; a bf16 pool's, 32 or 16.
        && (pool.page_size == 32 || (!q8 && mpp_serves(dim, pool.page_size)) || wide)
        && (matches!(dim, 128 | 256) || (dim == 64 && !q8) || wide)
        && q.rows >= from;
    let p16 = mpp && pool.page_size == 16;
    // The register-resident kernel: 16 rows of up to four neighbouring heads a
    // threadgroup, a simdgroup a head (two for a 256-wide head, each owning
    // half its width), so a GQA group's heads share their key and value reads.
    let nax = mpp
        && register
        && !q8
        && match dim {
            64 => true,
            128 | 256 | 512 => lse.is_none(),
            _ => false,
        };
    let split = match dim {
        256 => 2u32,
        512 => 4,
        _ => 1,
    };
    let nax_heads = [4 / split, 2]
        .into_iter()
        .find(|h| shape.q_heads.is_multiple_of(*h))
        .unwrap_or(1);
    let paired = !mpp
        && dim == 256
        && shape.rows < paired_below
        && shape.gqa.is_multiple_of(2)
        && pool.page_size == 32
        && front.causal()
        && window.is_none()
        && lse.is_none();
    let entry = if paired {
        "q8_vector_gqa_2"
    } else if nax {
        match (lse.is_some(), dim, pool.page_size) {
            (false, 512, 16) => "sdpa_nax_d512_p16",
            (false, 512, _) => "sdpa_nax_d512_p32",
            (false, 256, 16) => "sdpa_nax_d256_p16",
            (false, 256, _) => "sdpa_nax_d256_p32",
            (false, 128, 16) => "sdpa_nax_d128_p16",
            (false, 128, _) => "sdpa_nax_d128_p32",
            (false, _, 16) => "sdpa_nax_d64_p16",
            (false, _, _) => "sdpa_nax_d64_p32",
            (true, _, 16) => "sdpa_nax_lse_d64_p16",
            (true, _, _) => "sdpa_nax_lse_d64_p32",
        }
    } else {
        match (mpp, lse.is_some(), dim) {
            (true, _, 128) if q8 => "q8_mpp_d128",
            (true, _, 256) if q8 && q.rows >= direct_from => "q8_visit_direct",
            (true, _, 256) if q8 => "q8_mpp_d256",
            (true, false, 64) if p16 => "sdpa_mpp_d64_p16",
            (true, true, 64) if p16 => "sdpa_mpp_lse_d64_p16",
            (true, _, 128) if p16 => "sdpa_mpp_d128_p16",
            (true, _, 256) if p16 && q.rows >= direct_from => "sdpa_visit_direct_p16",
            (true, _, 256) if p16 => "sdpa_mpp_d256_p16",
            (true, false, 64) => "sdpa_mpp_d64",
            (true, true, 64) => "sdpa_mpp_lse_d64",
            (true, _, 128) => "sdpa_mpp_d128",
            (true, _, 256) if q.rows >= direct_from => "sdpa_visit_direct",
            (true, _, 256) => "sdpa_mpp_d256",
            (_, false, 64) => "q8_decode_bfloat16_d_64",
            (_, false, 128) => "q8_decode_bfloat16_d_128",
            (_, false, 256) => "q8_decode_bfloat16_d_256",
            (_, false, 512) => "q8_decode_bfloat16_d_512",
            (_, true, 64) => "q8_decode_lse_bfloat16_d_64",
            (_, true, 128) => "q8_decode_lse_bfloat16_d_128",
            (_, true, 256) => "q8_decode_lse_bfloat16_d_256",
            (_, true, 512) => "q8_decode_lse_bfloat16_d_512",
            _ => unreachable!("enabled validates Q8 head widths"),
        }
    };
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        out.arg_mut(),
        stated(op, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(op, shape.kv_heads)?.arg(),
        scale.arg(),
        plan.mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
    ];
    if mpp {
        args.push(stated(op, q.rows)?.arg());
    }
    if let Some(lse) = lse {
        super::lse_plane(op, lse, &shape);
        args.push(lse.arg_mut());
    } else if mpp {
        args.push(ctx.absent()?);
    }
    let threads = if nax {
        32 * nax_heads * split
    } else if mpp {
        256
    } else {
        1024
    };
    let grid = if nax {
        [shape.q_heads * 32 * split, q.rows.div_ceil(16), 1]
    } else if mpp {
        [shape.q_heads * threads, q.rows.div_ceil(32), 1]
    } else {
        super::vector_grid(op, shape.q_heads / if paired { 2 } else { 1 }, q.rows)?
    };
    args.extend(pool.page_args());
    ctx.fire(
        Fire::at(
            if nax {
                "attn/sdpa_nax.metal"
            } else if mpp {
                "attn/q8_mpp.metal"
            } else {
                "attn/q8_decode.metal"
            },
            entry,
        )
        .apply(Grid::of(grid, [threads, 1, 1])),
        &args,
    )
}
