use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::attn::index::POOL_BLOCK;
use crate::kernels_cuda::attn::index::pool_pitch;
use crate::kernels_cuda::attn::kv;
use crate::kernels_cuda::attn::mla::{latent, naive};
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, count, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::{KvPool, RaggedTensor, Tensor};

const FILE: &str = "attn/pool.hip";

const META_BLOCK: u32 = 128;

const WAVE: u32 = 64;

fn route_rows(rows: u32, width: u32) -> Launch {
    const MAX_BLOCK: u32 = 1024;

    Launch::per_row(
        rows,
        width
            .div_ceil(WAVE)
            .max(1)
            .saturating_mul(WAVE)
            .min(MAX_BLOCK),
    )
}

const fn compressor_coff(ratio: i32) -> i32 {
    if ratio == 4 { 2 } else { 1 }
}

fn pooling_ratio(op: &'static str, ratio: u32) -> Result<i32, Error> {
    count(op, "the pooling ratio this statement states", ratio)
}

fn boundary_rope_table(op: &'static str, boundary_pos: &Tensor, boundary_rope: &Tensor) {
    debug_assert_eq!(
        boundary_rope.dtype,
        Dtype::I32,
        "`{op}` writes i32 compressed-row rope positions"
    );
    debug_assert_eq!(
        boundary_pos.rows, boundary_rope.rows,
        "`{op}`'s rope column is one entry per token row"
    );
}

fn boundary_tables(op: &'static str, boundary_pos: &Tensor, boundary_req: &Tensor) {
    debug_assert_eq!(
        boundary_pos.dtype,
        Dtype::I32,
        "`{op}` reads i32 boundary positions"
    );
    debug_assert_eq!(
        boundary_req.dtype,
        Dtype::I32,
        "`{op}` reads i32 boundary requests"
    );
    debug_assert_eq!(
        boundary_pos.rows, boundary_req.rows,
        "`{op}`'s boundary tables are one entry per token row"
    );
}

#[allow(clippy::too_many_arguments)]
pub fn boundary_decode(
    ctx: &Ctx,
    positions: Tensor,
    req_of_token: Tensor,
    row_valid: Tensor,
    ratio: u32,
    boundary_pos: &mut Tensor,
    boundary_req: &mut Tensor,
    boundary_rope: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_boundary";
    boundary_tables(OP, boundary_pos, boundary_req);
    boundary_rope_table(OP, boundary_pos, boundary_rope);
    let ratio = pooling_ratio(OP, ratio)?;
    let rows = count(OP, "rows", boundary_pos.rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            "::pie::attn::pool_boundary_decode<::pie::i32>",
        ))
        .apply(Launch::flat(boundary_pos.rows, META_BLOCK)),
        &[
            positions.arg(),
            req_of_token.arg(),
            boundary_pos.arg(),
            boundary_req.arg(),
            boundary_rope.arg(),
            rows.arg(),
            ratio.arg(),
            row_valid.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn boundary_prefill(
    ctx: &Ctx,
    positions: RaggedTensor,
    req_of_token: Tensor,
    row_valid: Tensor,
    ratio: u32,
    boundary_pos: &mut Tensor,
    boundary_req: &mut Tensor,
    boundary_rope: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_boundary";
    boundary_tables(OP, boundary_pos, boundary_req);
    boundary_rope_table(OP, boundary_pos, boundary_rope);
    let ratio = pooling_ratio(OP, ratio)?;
    let rows = count(OP, "rows", boundary_pos.rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            "::pie::attn::pool_boundary_prefill<::pie::i32>",
        ))
        .apply(Launch::flat(boundary_pos.rows, META_BLOCK)),
        &[
            positions.data.arg(),
            req_of_token.arg(),
            boundary_pos.arg(),
            boundary_req.arg(),
            boundary_rope.arg(),
            rows.arg(),
            ratio.arg(),
            row_valid.arg(),
        ],
    )
}

/// A compressor state slab's page stride as the kernels take it: the
/// elements between two pages' rows (0: a page's rows right after the page
/// before's).
fn state_stride_of(op: &'static str, stride: i64) -> Result<i64, Error> {
    if stride < 0 {
        return Err(refuse(
            op,
            format!("compressor state pages {stride} elements apart"),
        ));
    }
    Ok(stride)
}

#[allow(clippy::too_many_arguments)]
pub fn state_write(
    ctx: &Ctx,
    kv: Tensor,
    score: Tensor,
    pages: &KvPool,
    write_page: Tensor,
    write_offset: Tensor,
    head_dim: u32,
    ratio: u32,
    state_kv: Tensor,
    state_score: Tensor,
    state_stride: i64,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_state_write";
    let entry = format!(
        "::pie::attn::pool_state_write<{}, {}>",
        kv::element(OP, kv.dtype)?,
        kv::element(OP, state_kv.dtype)?
    );
    let state_stride = state_stride_of(OP, state_stride)?;
    let ratio = pooling_ratio(OP, ratio)?;
    let head_dim = count(OP, "the head width this compressor states", head_dim)?;
    let width = count(OP, "the compressor's row width", kv.width)?;
    if (width != head_dim && width != 2 * head_dim) || score.width != kv.width {
        return Err(refuse(
            OP,
            format!(
                "a ratio-{ratio:?} compressor projects head width {head_dim} or twice it; \
                 the pair handed over is {} and {}",
                kv.width, score.width
            ),
        ));
    }
    let pitch = count(OP, "the state plane's row pitch", state_kv.width)?;
    if state_score.width != state_kv.width {
        return Err(refuse(
            OP,
            "the two state slabs are one plane laid at one pitch",
        ));
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &entry)).apply(route_rows(kv.rows, width.unsigned_abs())),
        &[
            kv.arg(),
            score.arg(),
            state_kv.arg(),
            state_score.arg(),
            write_page.arg(),
            write_offset.arg(),
            width.arg(),
            pages.page_size.arg(),
            pitch.arg(),
            state_stride.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gather(
    ctx: &Ctx,
    boundary_pos: Tensor,
    boundary_req: Tensor,
    pages: &KvPool,
    head_dim: u32,
    ratio: u32,
    state_kv: Tensor,
    state_score: Tensor,
    state_stride: i64,
    ape: Tensor,
    entries: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_gather";
    let entry = format!(
        "::pie::attn::pool_gather_paged<{}>",
        kv::element(OP, entries.dtype)?
    );
    if state_kv.dtype != entries.dtype {
        return Err(refuse(
            OP,
            "a compressor's state is held in the element of the entry it lands",
        ));
    }
    let state_stride = state_stride_of(OP, state_stride)?;
    boundary_tables(OP, &boundary_pos, &boundary_req);
    if entries.width != head_dim {
        return Err(refuse(
            OP,
            format!(
                "the stated head width {head_dim} is not the {}-wide entry it sized",
                entries.width
            ),
        ));
    }
    let ratio = pooling_ratio(OP, ratio)?;
    let head_dim = count(OP, "the head width this gather states", head_dim)?;
    let coff = if ape.is_absent() {
        compressor_coff(ratio)
    } else {
        match count(OP, "the ape's row width", ape.width)? {
            w if w == head_dim => 1,
            w if w == 2 * head_dim => 2,
            w => {
                return Err(refuse(
                    OP,
                    format!("an ape {w} wide is neither one head width ({head_dim}) nor two"),
                ));
            }
        }
    };
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &entry))
            .apply(route_rows(boundary_pos.rows, head_dim.unsigned_abs())),
        &[
            state_kv.arg(),
            state_score.arg(),
            ape.arg(),
            boundary_pos.arg(),
            boundary_req.arg(),
            pages.page_indices.arg(),
            pages.page_indptr.arg(),
            entries.arg(),
            head_dim.arg(),
            ratio.arg(),
            coff.arg(),
            pages.page_size.arg(),
            count(OP, "the state plane's row pitch", state_kv.width)?.arg(),
            state_stride.arg(),
            ctx.stage(),
        ],
    )
}

/// Whether `pool` holds its compressed entries compact, a row each: its
/// positions `row / ratio` wide (in its plane's elements), a page of
/// `page_size` positions `page_size / ratio` entries `row` wide. Else an
/// entry is a position's row at its group's last position.
#[must_use]
pub fn compact(pool: &KvPool, ratio: u32, row: i64) -> bool {
    ratio > 1
        && pool.layout == 0
        && pool.page_size > 0
        && pool.page_size % i32::try_from(ratio).unwrap_or(i32::MAX) == 0
        && pool.seq_stride.saturating_mul(i64::from(ratio)) == row
}

/// The ratio a writer packs `row`-wide entries into `pool` by: the times its
/// positions' rows divide one (a compact pool's ratio), 1 where an entry is a
/// position's row.
fn packing(op: &'static str, pool: &KvPool, row: i64) -> Result<i32, Error> {
    let stride = pool.seq_stride;
    if stride <= 0 || stride >= row {
        return Ok(1);
    }
    let div = row / stride;
    if row % stride != 0
        || pool.page_size <= 0
        || pool.page_size % i32::try_from(div).unwrap_or(i32::MAX) != 0
    {
        return Err(refuse(
            op,
            format!(
                "a {row}-wide entry does not pack into a pool {stride} wide a position at {} a page",
                pool.page_size
            ),
        ));
    }
    Ok(i32::try_from(div).unwrap_or(1))
}

pub fn kv_append(
    ctx: &Ctx,
    entries: Tensor,
    boundary_pos: Tensor,
    boundary_req: Tensor,
    pool: &KvPool,
    write_page: Tensor,
    write_offset: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_kv_append";
    let _ = (write_page, write_offset);
    let entry = format!(
        "::pie::attn::pool_store_entries<{}, {}>",
        kv::element(OP, entries.dtype)?,
        kv::element(OP, pool.keys.dtype)?
    );
    boundary_tables(OP, &boundary_pos, &boundary_req);
    let head_dim = count(OP, "the pooled entry's width", entries.width)?;
    let div = packing(OP, pool, i64::from(head_dim))?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &entry)).apply(route_rows(entries.rows, entries.width)),
        &[
            entries.arg(),
            pool.keys.arg(),
            boundary_pos.arg(),
            boundary_req.arg(),
            pool.page_indices.arg(),
            pool.page_indptr.arg(),
            head_dim.arg(),
            pool.page_size.arg(),
            div.arg(),
            kv::page_elems(OP, pool, 0)?.arg(),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
/// What an attention over a pool reads, before the walk is picked.
struct PoolRead<'a> {
    q: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    selection: Option<Tensor>,
    entries: &'a KvPool,
    ratio: u32,
    heads: u32,
    head_dim: u32,
    sm_scale: f32,
}

/// The attention over a pool: the latent walk for 512-wide entries, the
/// reference walk (a wavefront per row and key stride) for any other width.
fn attend_pool(
    ctx: &Ctx,
    op: &'static str,
    read: &PoolRead<'_>,
    o: &mut Tensor,
    lse: &mut Tensor,
) -> Result<(), Error> {
    debug_assert_eq!(
        lse.dtype,
        Dtype::F32,
        "`{op}` lands an f32 log-sum-exp plane"
    );
    debug_assert_eq!(
        read.request_of_token.dtype,
        Dtype::I32,
        "`{op}` reads an i32 owning request per token"
    );
    let entries = read.entries;
    if entries.page_size <= 0 {
        return Err(refuse(op, "the compressed cache page size is zero"));
    }
    let ratio = pooling_ratio(op, read.ratio)?;
    let num_q_heads = count(op, "the head count this attention states", read.heads)?;
    let head_dim = count(op, "the head width this attention states", read.head_dim)?;
    let compact = compact(entries, read.ratio, i64::from(head_dim));
    if entries.layout != 0 || (!compact && entries.seq_stride != i64::from(head_dim)) {
        return Err(refuse(
            op,
            format!(
                "the pool's entries are not contiguous {head_dim}-wide rows (pitch {})",
                entries.seq_stride
            ),
        ));
    }
    let rows = nonzero(op, "rows", o.rows)?;
    let (selection, top_k) = match read.selection {
        Some(sel) => (sel.ptr, count(op, "the selection budget", sel.width)?),
        None => (0, 0),
    };

    // (the latent walk reads bf16 rows and a bf16 pool)
    let narrow = read.q.dtype == Dtype::Bf16 && entries.keys.dtype == Dtype::Bf16;
    if narrow && head_dim == latent::RANK {
        let max_list = if selection != 0 {
            i64::from(top_k)
        } else {
            i64::from(entries.max_pages_per_request) * i64::from(entries.page_size)
                / i64::from(ratio)
        };
        return latent::gather(
            ctx,
            op,
            crate::kernels_cuda::attn::mla::latent::RANK,
            0,
            false,
            rows,
            latent::Gather {
                q_nope: read.q.ptr,
                ckv: entries.keys.ptr,
                ckv_stride: kv::page_elems(op, entries, 0)?,
                page_indices: entries.page_indices.ptr,
                page_indptr: entries.page_indptr.ptr,
                positions: read.positions.ptr,
                req_of_token: read.request_of_token.ptr,
                selection,
                o: o.ptr,
                lse: lse.ptr,
                top_k,
                num_heads: num_q_heads,
                page_size: entries.page_size,
                ratio,
                splits: latent::splits(ctx.multiprocessors(op)?, rows, num_q_heads, max_list),
                scale_log2: read.sm_scale * core::f32::consts::LOG2_E,
                compact: i32::from(compact),
                ..latent::Gather::default()
            },
        );
    }

    if head_dim > naive::MAX_LATENT {
        return Err(refuse(
            op,
            format!(
                "the head width {head_dim} is wider than the {} a lane-split walk holds",
                naive::MAX_LATENT
            ),
        ));
    }
    let entry = format!(
        "::pie::attn::pool_lse_paged<{}, {}>",
        kv::element(op, read.q.dtype)?,
        kv::element(op, entries.keys.dtype)?
    );
    let g = naive::wave_group(num_q_heads, stated(op, rows)?, ctx.multiprocessors(op)?);
    #[allow(clippy::cast_sign_loss)]
    let launch = Launch::grid(
        [rows, (num_q_heads / g).max(1) as u32, 1],
        [naive::NAIVE_BLOCK, 1, 1],
    )
    .smem(naive::naive_smem_bytes(head_dim));
    ctx.fire(
        op,
        Fire::at(kernel(FILE, &entry)).apply(launch),
        &[
            read.q.arg(),
            entries.keys.arg(),
            o.arg(),
            lse.arg(),
            read.positions.arg(),
            entries.page_indices.arg(),
            entries.page_indptr.arg(),
            read.request_of_token.arg(),
            ArgValue::Ptr(selection),
            top_k.arg(),
            num_q_heads.arg(),
            head_dim.arg(),
            ratio.arg(),
            entries.page_size.arg(),
            kv::page_elems(op, entries, 0)?.arg(),
            read.sm_scale.arg(),
            g.arg(),
            i32::from(compact).arg(),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_lse(
    ctx: &Ctx,
    q: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    entries: &KvPool,
    ratio: u32,
    heads: u32,
    head_dim: u32,
    sm_scale: f32,
    o: &mut Tensor,
    lse: &mut Tensor,
) -> Result<(), Error> {
    attend_pool(
        ctx,
        "attn.pool_lse",
        &PoolRead {
            q,
            positions,
            request_of_token,
            selection: None,
            entries,
            ratio,
            heads,
            head_dim,
            sm_scale,
        },
        o,
        lse,
    )
}

/// The attention over the pool entries an indexer selected: row t reads
/// the entries its selection row lists (−1 and entries it cannot see yet
/// skipped), as `attn.pool_lse` reads all it sees.
#[allow(clippy::too_many_arguments)]
pub fn attention_lse_selected(
    ctx: &Ctx,
    q: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    selection: Tensor,
    entries: &KvPool,
    ratio: u32,
    top_k: u32,
    heads: u32,
    head_dim: u32,
    sm_scale: f32,
    o: &mut Tensor,
    lse: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.pool_lse";
    debug_assert_eq!(
        selection.dtype,
        Dtype::I32,
        "`{OP}` walks the i32 compressed-row ids `attn.index_topk` published"
    );
    if selection.ptr == 0 {
        return Err(refuse(OP, "the selection this attention reads is null"));
    }
    if selection.width != top_k {
        return Err(refuse(
            OP,
            "the selection this statement allocated is not the budget it stated",
        ));
    }
    if selection.rows != o.rows {
        return Err(refuse(
            OP,
            "the selection does not carry one row per query row",
        ));
    }
    attend_pool(
        ctx,
        OP,
        &PoolRead {
            q,
            positions,
            request_of_token,
            selection: Some(selection),
            entries,
            ratio,
            heads,
            head_dim,
            sm_scale,
        },
        o,
        lse,
    )
}

pub fn block_mean(
    ctx: &Ctx,
    boundary_pos: Tensor,
    boundary_req: Tensor,
    keys: &KvPool,
    head_dim: u32,
    ratio: u32,
    entries: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.index_block_mean";
    let entry = format!(
        "::pie::attn::index_block_mean_paged<{}, {}>",
        kv::element(OP, entries.dtype)?,
        kv::element(OP, keys.keys.dtype)?
    );
    debug_assert!(
        boundary_pos.dtype == Dtype::I32 && boundary_req.dtype == Dtype::I32,
        "`{OP}` reads the i32 block tables `attn.pool_boundary_*` published"
    );
    let head_dim = count(OP, "the key width this mean states", head_dim)?;
    pool_pitch(OP, keys, head_dim)?;
    if stated(OP, entries.width)? != head_dim {
        return Err(refuse(
            OP,
            "the stated head width is not the entry this mean sized",
        ));
    }
    let ratio = count(OP, "the block width this mean pools over", ratio)?;
    let rows = count(OP, "rows", boundary_pos.rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel("attn/pool.hip", &entry))
            .apply(Launch::per_row(boundary_pos.rows, POOL_BLOCK)),
        &[
            keys.keys.arg(),
            entries.arg(),
            boundary_pos.arg(),
            boundary_req.arg(),
            keys.page_indices.arg(),
            keys.page_indptr.arg(),
            head_dim.arg(),
            ratio.arg(),
            keys.page_size.arg(),
            kv::page_elems(OP, keys, 0)?.arg(),
            ctx.stage(),
        ],
    )?;
    let _ = rows;
    Ok(())
}
