pub mod arbiter;
pub mod channel;
pub mod dense;
pub mod kv_codec;
pub mod merge;
pub mod q8;
pub mod ragged;
pub mod rel_pos;
pub mod score;
pub mod split;
pub mod voxel;
pub mod voxel_window;

use crate::kernels_metal::error::Error;
use dtype::Dtype;

use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise, head_grid, head_group, nonzero, refuse,
    stated, unstamped,
};
use crate::kernels_metal::tensor::{KvPool, RaggedTensor, Tensor};

const FILE: &str = "attn/sdpa_paged.metal";

const SDPA_THREADS: u32 = 1024;

const SDPA_TILE: u32 = 32;

const SDPA_WIDTHS: [u32; 4] = [64, 128, 256, 512];

const SDPA_DECODE: [&str; 4] = [
    "sdpa_paged_decode_bfloat16_d_64",
    "sdpa_paged_decode_bfloat16_d_128",
    "sdpa_paged_decode_bfloat16_d_256",
    "sdpa_paged_decode_bfloat16_d_512",
];

const SDPA_SELECTED: [&str; 4] = [
    "sdpa_paged_selected_bfloat16_d_64",
    "sdpa_paged_selected_bfloat16_d_128",
    "sdpa_paged_selected_bfloat16_d_256",
    "sdpa_paged_selected_bfloat16_d_512",
];

const SDPA_TILED: [&str; 4] = [
    "sdpa_paged_tiled_bfloat16_d_64",
    "sdpa_paged_tiled_bfloat16_d_128",
    "sdpa_paged_tiled_bfloat16_d_256",
    "sdpa_paged_tiled_bfloat16_d_512",
];

const SDPA_DECODE_LSE: [&str; 4] = [
    "sdpa_paged_decode_lse_bfloat16_d_64",
    "sdpa_paged_decode_lse_bfloat16_d_128",
    "sdpa_paged_decode_lse_bfloat16_d_256",
    "sdpa_paged_decode_lse_bfloat16_d_512",
];

const SDPA_DECODE_REL: [&str; 4] = [
    "sdpa_paged_decode_rel_bfloat16_d_64",
    "sdpa_paged_decode_rel_bfloat16_d_128",
    "sdpa_paged_decode_rel_bfloat16_d_256",
    "",
];

const SDPA_DECODE_REL_NOLSE: [&str; 4] = [
    "sdpa_paged_decode_rel_nolse_bfloat16_d_64",
    "sdpa_paged_decode_rel_nolse_bfloat16_d_128",
    "sdpa_paged_decode_rel_nolse_bfloat16_d_256",
    "",
];

const SDPA_TILED_LSE: [&str; 4] = [
    "sdpa_paged_tiled_lse_bfloat16_d_64",
    "sdpa_paged_tiled_lse_bfloat16_d_128",
    "sdpa_paged_tiled_lse_bfloat16_d_256",
    "sdpa_paged_tiled_lse_bfloat16_d_512",
];

const SDPA_BOUNDED: [&str; 4] = [
    "sdpa_paged_bounded_bfloat16_d_64",
    "sdpa_paged_bounded_bfloat16_d_128",
    "sdpa_paged_bounded_bfloat16_d_256",
    "sdpa_paged_bounded_bfloat16_d_512",
];

// C2c — the packed 4-bit KV reads. A packed kv head is one whole head_dim-block,
// so the codec block IS the head_dim; the read shaders are stamped per head_dim
// (mirroring the bf16 SDPA widths) and the dispatch selects by the pool's head
// width. The widths stamped for the packed path:
const SDPA_KV_U4_WIDTHS: [u32; 2] = [128, 256];

// C2c-1 — the packed 4-bit KV decode read, per head_dim.
const SDPA_DECODE_KV_U4: [&str; 2] = [
    "sdpa_paged_decode_kv_u4_bfloat16_d_128",
    "sdpa_paged_decode_kv_u4_bfloat16_d_256",
];

// C2c-2 — the packed 4-bit KV tiled read (prefill / masked) and its lse variant
// (prefill_lse), per head_dim.
const SDPA_TILED_KV_U4: [&str; 2] = [
    "sdpa_paged_tiled_kv_u4_bfloat16_d_128",
    "sdpa_paged_tiled_kv_u4_bfloat16_d_256",
];
const SDPA_TILED_LSE_KV_U4: [&str; 2] = [
    "sdpa_paged_tiled_lse_kv_u4_bfloat16_d_128",
    "sdpa_paged_tiled_lse_kv_u4_bfloat16_d_256",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub positions: Tensor,

    pub request_of_token: Tensor,

    pub mask: Tensor,

    /// One u32 a row: its enable flag (bits 0-1: 1 masked, 2 wide) and its
    /// lane's committed boundary (bits 2-31), the key the plane's column 0
    /// is (`pie_mask_admits`, `prim/kv_page.h`).
    pub mask_enabled: Tensor,

    pub mask_stride: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub positions: Tensor,

    /// Each request's keys on its last page.
    pub last_page_len: Tensor,

    pub request_of_token: Tensor,

    pub mask: Tensor,

    /// One u32 a row: its enable flag (bits 0-1: 1 masked, 2 wide) and its
    /// lane's committed boundary (bits 2-31), the key the plane's column 0
    /// is (`pie_mask_admits`, `prim/kv_page.h`).
    pub mask_enabled: Tensor,

    pub mask_stride: u32,
}

fn tables_agree(
    op: &'static str,
    positions: Tensor,
    request_of_token: Tensor,
    mask: Tensor,
    mask_enabled: Tensor,
) -> Result<(), Error> {
    if positions.dtype != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire's position table is {:?}, and this plan carries i32 positions",
                positions.dtype
            ),
        ));
    }
    if request_of_token.dtype != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire's owning-request table is {:?}, and this plan carries an i32 \
                 request per token",
                request_of_token.dtype
            ),
        ));
    }
    if mask.dtype != Dtype::U8 {
        return Err(refuse(
            op,
            format!(
                "the fire's mask planes are {:?}, and this plan carries a packed u8 mask",
                mask.dtype
            ),
        ));
    }
    if mask_enabled.dtype != Dtype::U32 {
        return Err(refuse(
            op,
            format!(
                "the fire's mask words are {:?}, and this plan carries one u32 per row \
                 (its enable flag and its lane's committed boundary)",
                mask_enabled.dtype
            ),
        ));
    }
    if positions.rows != request_of_token.rows {
        return Err(refuse(
            op,
            format!(
                "the fire tables disagree: {} positions beside {} owning requests, and \
                 both are one entry per token",
                positions.rows, request_of_token.rows
            ),
        ));
    }
    Ok(())
}

pub fn plan_decode(
    ctx: &Ctx<'_>,
    kv_len: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    mask: Tensor,
    mask_enabled: Tensor,
    mask_stride: u32,
) -> Result<DecodePlan, Error> {
    let _ = (ctx, kv_len);
    tables_agree(
        "attn.plan_decode",
        positions,
        request_of_token,
        mask,
        mask_enabled,
    )?;
    Ok(DecodePlan {
        positions,
        request_of_token,
        mask,
        mask_enabled,
        mask_stride,
    })
}

pub fn plan_prefill(
    ctx: &Ctx<'_>,
    last_page_len: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    mask: Tensor,
    mask_enabled: Tensor,
    mask_stride: u32,
) -> Result<PrefillPlan, Error> {
    let _ = ctx;
    tables_agree(
        "attn.plan_prefill",
        positions,
        request_of_token,
        mask,
        mask_enabled,
    )?;
    Ok(PrefillPlan {
        positions,
        last_page_len,
        request_of_token,
        mask,
        mask_enabled,
        mask_stride,
    })
}

fn head_point(op: &'static str, head_dim: u32, points: &[u32]) -> Result<usize, Error> {
    points.iter().position(|&p| p == head_dim).ok_or_else(|| {
        unstamped(
            op,
            format!("no sdpa shader is stamped at head width {head_dim}"),
        )
    })
}

/// The stamp a bf16 pool's `head_dim`-wide heads run at: the narrowest no
/// narrower than them ([`head_constants`] states the width it pads).
fn head_stamp(op: &'static str, head_dim: u32) -> Result<usize, Error> {
    (SDPA_WIDTHS.iter().position(|&stamp| stamp >= head_dim)).ok_or_else(|| {
        unstamped(
            op,
            format!("no sdpa shader is stamped as wide as a {head_dim}-wide head"),
        )
    })
}

/// The head width a paged kernel is specialized on (`sdpa_fc_head`), where
/// it is no stamp's own.
fn head_constants(head_dim: u32) -> &'static [(u32, super::encode::FunctionConst)] {
    if SDPA_WIDTHS.contains(&head_dim) {
        return &[];
    }
    crate::plugins::intern_constants(&[(14, poem_ir::ConstantValue::U32(head_dim))])
}

fn window_extent(op: &'static str, window: Option<u32>) -> Result<i32, Error> {
    match window {
        None => Ok(0),
        Some(w) => {
            nonzero(op, "the sliding extent this attention states", w)?;
            stated(op, w)
        }
    }
}

/// The keys a row reads past its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Front {
    /// None: a causal row.
    Causal,
    /// Every one its lane holds, or this many.
    Keys(Option<u32>),
}

impl Front {
    #[must_use]
    pub const fn of(causal: bool, ahead: Option<u32>) -> Self {
        if causal {
            Self::Causal
        } else {
            Self::Keys(ahead)
        }
    }

    #[must_use]
    pub const fn causal(self) -> bool {
        matches!(self, Self::Causal)
    }
}

/// The word the shaders read a window from (`prim/kv_page.h`'s
/// `pie_window_*`): a causal row's extent, or `-1 - (extent | (ahead + 1) <<
/// 16)`, the high half 0 where nothing bounds the keys ahead.
fn encoded_window(op: &'static str, window: Option<u32>, front: Front) -> Result<i32, Error> {
    let extent = window_extent(op, window)?;
    let Front::Keys(ahead) = front else {
        return Ok(extent);
    };
    let ahead = match ahead {
        None => 0,
        Some(keys) => stated(op, keys)?.saturating_add(1),
    };
    if extent > 0xffff || ahead > 0x7fff {
        return Err(refuse(
            op,
            format!("a two-sided window of {extent} keys and {ahead} ahead passes its word"),
        ));
    }
    Ok(-1 - (extent | ahead << 16))
}

fn pool_heads(op: &'static str, pool: &KvPool, head_dim: u32) -> Result<u32, Error> {
    nonzero(op, "the head width this attention states", head_dim)?;
    if pool.head_stride != u64::from(head_dim) {
        return Err(refuse(
            op,
            format!(
                "the stated head width {head_dim} is not the pool row's head stride {}",
                pool.head_stride
            ),
        ));
    }
    if pool.seq_stride == 0 || !pool.seq_stride.is_multiple_of(pool.head_stride) {
        return Err(refuse(
            op,
            format!(
                "the pool's sequence stride {} is not a whole number of {head_dim}-wide kv heads",
                pool.seq_stride
            ),
        ));
    }
    u32::try_from(pool.seq_stride / pool.head_stride).map_err(|_| {
        refuse(
            op,
            "the kv head count this pool row's strides spell does not fit the shader's int",
        )
    })
}

fn kv_heads_agree(
    op: &'static str,
    pool: &KvPool,
    head_dim: u32,
    kv_heads: u32,
) -> Result<(), Error> {
    let spelled = pool_heads(op, pool, head_dim)?;
    if kv_heads != spelled {
        return Err(refuse(
            op,
            format!(
                "the stated kv head count {kv_heads} is not the {spelled} the pool row's \
                 strides spell"
            ),
        ));
    }
    Ok(())
}

fn row_heads(op: &'static str, width: u32, head_dim: u32) -> Result<u32, Error> {
    nonzero(op, "the head width this attention states", head_dim)?;
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!(
                "the {width}-wide query row does not divide by the stated head width {head_dim}"
            ),
        ));
    }
    Ok(width / head_dim)
}

struct Paged {
    q_heads: u32,

    kv_heads: u32,

    gqa: u32,

    window: i32,

    rows: u32,

    at: usize,
}

impl Paged {
    fn of(
        op: &'static str,
        q: Tensor,
        pool: &KvPool,
        window: Option<u32>,
        front: Front,
        head_dim: u32,
    ) -> Result<Self, Error> {
        if pool.page_size <= 0 {
            return Err(refuse(op, "the kv page size is zero"));
        }
        let kv_heads = pool_heads(op, pool, head_dim)?;
        let q_heads = row_heads(op, q.width, head_dim)?;
        if q_heads % kv_heads != 0 {
            return Err(refuse(
                op,
                format!(
                    "the {q_heads} query heads this row divides into are not a whole number \
                     of the pool row's {kv_heads} kv heads"
                ),
            ));
        }
        Ok(Self {
            q_heads,
            kv_heads,
            gqa: q_heads / kv_heads,
            window: encoded_window(op, window, front)?,
            rows: nonzero(op, "rows", q.rows)?,
            at: head_stamp(op, head_dim)?,
        })
    }
}

fn lse_plane(op: &'static str, lse: Tensor, shape: &Paged) {
    debug_assert_eq!(
        lse.dtype,
        Dtype::F32,
        "`{op}` lands an f32 log-sum-exp plane"
    );
    debug_assert!(
        lse.rows == shape.rows && lse.width == shape.q_heads,
        "`{op}`'s log-sum-exp plane is one f32 per head per row"
    );
}

fn vector_grid(op: &'static str, q_heads: u32, rows: u32) -> Result<[u32; 3], Error> {
    let x = q_heads.checked_mul(SDPA_THREADS).ok_or_else(|| {
        refuse(
            op,
            format!("the grid will not launch: {q_heads} query heads, one {SDPA_THREADS}-thread group each"),
        )
    })?;
    Ok([x, rows, 1])
}

fn tiled_grid(op: &'static str, q_heads: u32, rows: u32) -> Result<[u32; 3], Error> {
    let x = q_heads.checked_mul(SDPA_THREADS).ok_or_else(|| {
        refuse(
            op,
            format!("the grid will not launch: {q_heads} query heads, one {SDPA_THREADS}-thread group each"),
        )
    })?;
    Ok([x, rows.div_ceil(SDPA_TILE), 1])
}

#[allow(clippy::too_many_arguments)]
fn vector(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    plan: &DecodePlan,
    window: Option<u32>,
    front: Front,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Option<Tensor>,
    tuning: &crate::kernels_metal::Tuning,
) -> Result<(), Error> {
    dtype_dispatch!(op, q.dtype, { Bf16 => () });
    debug_assert!(
        o.rows == q.rows && o.width == q.width && o.dtype == q.dtype,
        "the attention lands one output row per query row"
    );
    if q8::enabled(pool, head_dim) {
        return q8::attention(
            ctx,
            op,
            q,
            pool,
            plan,
            window,
            front,
            head_dim,
            sm_scale,
            o,
            lse,
            false,
            tuning.sdpa_mpp_rows(),
        );
    }
    let shape = Paged::of(op, q, pool, window, front, head_dim)?;
    // The read kernel is chosen by the POOL's dtype — the first KV-dtype dispatch
    // axis, mirroring how `append_paged` branches its write on `pool.keys.dtype`.
    // A bf16 pool takes the element-indexed decode; a packed KvU4 pool takes the
    // dequantizing decode (C2c-1), which exists only as the plain d=256 decode.
    let entry = match pool.keys.dtype {
        Dtype::Bf16 => match lse {
            None => SDPA_DECODE[shape.at],
            Some(_) => SDPA_DECODE_LSE[shape.at],
        },
        Dtype::KvU4 => {
            if lse.is_some() {
                return Err(refuse(
                    op,
                    "the packed 4-bit KV cache has no log-sum-exp decode; C2c-1 stamps only the \
                     plain dequantizing read",
                ));
            }
            SDPA_DECODE_KV_U4[head_point(op, head_dim, &SDPA_KV_U4_WIDTHS)?]
        }
        other => return Err(Error::DtypeUnsupported { op, dtype: other }),
    };
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(op, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(op, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        plan.mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
    ];
    if let Some(lse) = lse {
        lse_plane(op, lse, &shape);
        args.push(lse.arg_mut());
    }
    args.extend(pool.page_args());
    ctx.fire(
        Fire::at(FILE, entry)
            .page_strides(pool.page_stride)
            .function_constants(head_constants(head_dim))
            .apply(Grid::of(
                vector_grid(op, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &args,
    )
}

/// Inkling's attention (`attn.paged` with a relative bias): each row's query
/// against its lane's keys (the last `window`, where stated), each score
/// plus the row's bias at its key's distance below `rel.extent` (`bias`,
/// `[rows, heads * extent]` f32) and times the log scale past
/// `rel.log_floor` keys; the log-sum-exp landed for the row's sinks. Every
/// row reads its keys with the vector decode, the prompt's too.
#[allow(clippy::too_many_arguments)]
pub fn relative_lse(
    ctx: &Ctx<'_>,
    q: Tensor,
    pool: &KvPool,
    plan: &DecodePlan,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    bias: Tensor,
    rel: poem_ir::Relative,
    o: Tensor,
    lse: Option<Tensor>,
) -> Result<(), Error> {
    const OP: &str = "attn.paged";
    dtype_dispatch!(OP, q.dtype, { Bf16 => () });
    if pool.keys.dtype != Dtype::Bf16 || q8::enabled(pool, head_dim) {
        return Err(refuse(
            OP,
            "a relative bias reads a bf16 pool; this pool is packed or 8-bit",
        ));
    }
    let shape = Paged::of(OP, q, pool, window, Front::Causal, head_dim)?;
    let table = if lse.is_some() {
        &SDPA_DECODE_REL
    } else {
        &SDPA_DECODE_REL_NOLSE
    };
    let entry = table[shape.at];
    if entry.is_empty() {
        return Err(unstamped(
            OP,
            format!("no relative-bias decode is stamped at head width {head_dim}"),
        ));
    }
    debug_assert!(
        bias.dtype == Dtype::F32
            && bias.rows == q.rows
            && u64::from(bias.width) == u64::from(shape.q_heads) * u64::from(rel.extent),
        "`{OP}`'s relative bias is `extent` f32 a head a row"
    );
    if let Some(lse) = lse {
        lse_plane(OP, lse, &shape);
    }
    let lse_arg = match lse {
        Some(lse) => lse.arg_mut(),
        None => ctx.absent()?,
    };
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(OP, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(OP, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        plan.mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
        lse_arg,
    ];
    args.extend(pool.page_args());
    args.extend([
        bias.arg(),
        stated(OP, rel.extent)?.arg(),
        (rel.log_floor as f32).arg(),
        rel.log_alpha.arg(),
    ]);
    ctx.fire(
        Fire::at(FILE, entry)
            .page_strides(pool.page_stride)
            .function_constants(head_constants(head_dim))
            .apply(Grid::of(
                vector_grid(OP, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &args,
    )
}

#[allow(clippy::too_many_arguments)]
fn selected(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    positions: Tensor,
    request_of_token: Tensor,
    mask: Tensor,
    mask_enabled: Tensor,
    mask_stride: u32,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    ratio: u32,
    selection: Tensor,
    per_head: bool,
    o: Tensor,
) -> Result<(), Error> {
    dtype_dispatch!(op, q.dtype, { Bf16 => () });
    debug_assert!(
        o.rows == q.rows && o.width == q.width && o.dtype == q.dtype,
        "the attention lands one output row per query row"
    );
    debug_assert_eq!(
        selection.dtype,
        Dtype::I32,
        "`{op}` walks the i32 block ids `attn.index_topk` published"
    );
    if window.is_some() {
        return Err(refuse(
            op,
            "a selection and a sliding window are two answers to which keys a row reads",
        ));
    }
    if q8::enabled(pool, head_dim) {
        return Err(refuse(op, "selected attention requires BF16 KV"));
    }
    let shape = Paged::of(op, q, pool, None, Front::Causal, head_dim)?;
    let ratio = nonzero(op, "the block width this reader expands", ratio)?;
    let top_k = nonzero(op, "the selection budget", selection.width)?;
    // One run per kv head: each head's budget is its share of the row.
    let top_k = if per_head {
        if !top_k.is_multiple_of(shape.kv_heads) {
            return Err(refuse(
                op,
                format!(
                    "a {top_k}-wide selection is not one run per each of {} kv heads",
                    shape.kv_heads
                ),
            ));
        }
        top_k / shape.kv_heads
    } else {
        top_k
    };
    if selection.rows < shape.rows {
        return Err(refuse(
            op,
            format!(
                "the selection seats {} rows and this reader launches {}",
                selection.rows, shape.rows
            ),
        ));
    }
    ctx.fire(
        Fire::at(FILE, SDPA_SELECTED[shape.at])
            .function_constants(head_constants(head_dim))
            .apply(Grid::of(
                vector_grid(op, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &[
            q.arg(),
            pool.keys.arg(),
            pool.values.arg(),
            o.arg_mut(),
            stated(op, shape.gqa)?.arg(),
            positions.arg(),
            request_of_token.arg(),
            pool.page_indices.arg(),
            pool.page_indptr.arg(),
            pool.page_size.arg(),
            stated(op, shape.kv_heads)?.arg(),
            sm_scale.arg(),
            mask.arg(),
            mask_stride.arg(),
            mask_enabled.arg(),
            shape.window.arg(),
            ctx.absent()?,
            selection.arg(),
            stated(op, top_k)?.arg(),
            stated(op, ratio)?.arg(),
            i32::from(per_head).arg(),
            pool.page_stride[0].arg(),
            pool.page_stride[1].arg(),
            crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_selected(
    ctx: &Ctx<'_>,
    q: Tensor,
    plan: &DecodePlan,
    selection: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    ratio: u32,
    per_head: bool,
    o: Tensor,
) -> Result<(), Error> {
    selected(
        ctx,
        "attn.decode",
        q,
        pool,
        plan.positions,
        plan.request_of_token,
        plan.mask,
        plan.mask_enabled,
        plan.mask_stride,
        window,
        head_dim,
        sm_scale,
        ratio,
        selection,
        per_head,
        o,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_selected(
    ctx: &Ctx<'_>,
    q: RaggedTensor,
    plan: &PrefillPlan,
    selection: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    ratio: u32,
    per_head: bool,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    selected(
        ctx,
        OP,
        q.data,
        pool,
        plan.positions,
        plan.request_of_token,
        plan.mask,
        plan.mask_enabled,
        plan.mask_stride,
        window,
        head_dim,
        sm_scale,
        ratio,
        selection,
        per_head,
        o,
    )
}

#[allow(clippy::too_many_arguments)]
fn tiled(
    ctx: &Ctx<'_>,
    op: &'static str,
    q: Tensor,
    pool: &KvPool,
    plan: &PrefillPlan,
    mask: Tensor,
    window: Option<u32>,
    front: Front,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Option<Tensor>,
    tuning: &crate::kernels_metal::Tuning,
) -> Result<(), Error> {
    dtype_dispatch!(op, q.dtype, { Bf16 => () });
    debug_assert!(
        o.rows == q.rows && o.width == q.width && o.dtype == q.dtype,
        "the attention lands one output row per query row"
    );
    if q8::enabled(pool, head_dim) {
        let decode = DecodePlan {
            positions: plan.positions,
            request_of_token: plan.request_of_token,
            mask,
            mask_enabled: plan.mask_enabled,
            mask_stride: plan.mask_stride,
        };
        return q8::attention(
            ctx,
            op,
            q,
            pool,
            &decode,
            window,
            front,
            head_dim,
            sm_scale,
            o,
            lse,
            tuning.sdpa_mpp(),
            tuning.sdpa_mpp_rows(),
        );
    }
    let shape = Paged::of(op, q, pool, window, front, head_dim)?;
    // The tiled read kernel is chosen by the POOL's dtype — the same KV-dtype
    // dispatch axis C2c-1 added to `vector()` and C2b added to `append_paged`.
    // A bf16 pool takes the element-indexed tiled read; a packed KvU4 pool takes
    // the dequantizing tiled read (C2c-2), which — unlike the decode read — DOES
    // carry an lse variant, so prefill / masked / prefill_lse are all covered.
    // It exists only at d = 256 (a packed kv head is one whole 256-block).
    let entry = match pool.keys.dtype {
        Dtype::Bf16 => match lse {
            None => SDPA_TILED[shape.at],
            Some(_) => SDPA_TILED_LSE[shape.at],
        },
        Dtype::KvU4 => {
            let at = head_point(op, head_dim, &SDPA_KV_U4_WIDTHS)?;
            match lse {
                None => SDPA_TILED_KV_U4[at],
                Some(_) => SDPA_TILED_LSE_KV_U4[at],
            }
        }
        other => return Err(Error::DtypeUnsupported { op, dtype: other }),
    };
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(op, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(op, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        ctx.absent()?,
        stated(op, shape.rows)?.arg(),
    ];
    if let Some(lse) = lse {
        lse_plane(op, lse, &shape);
        args.push(lse.arg_mut());
    }
    args.extend(pool.page_args());
    ctx.fire(
        Fire::at(FILE, entry)
            .function_constants(head_constants(head_dim))
            .apply(Grid::of(
                tiled_grid(op, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &args,
    )
}

/// Causal rows, each read from its `floor` (where that lies past its window's
/// first key) to its `ceiling`, its last key outright (-1, or none stated: its
/// own): a picture's rows, an encoder-decoder's memory and the tokens past it.
/// Over a pool stored as it was written.
#[allow(clippy::too_many_arguments)]
pub fn bounded(
    ctx: &Ctx<'_>,
    q: Tensor,
    plan: &DecodePlan,
    (floor, ceiling): (Option<Tensor>, Option<Tensor>),
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.paged";
    dtype_dispatch!(OP, q.dtype, { Bf16 => () });
    dtype_dispatch!(OP, pool.keys.dtype, { Bf16 => () });
    if q8::enabled(pool, head_dim) {
        return Err(refuse(
            OP,
            "no shader reads a q8 pool within a row's bounds",
        ));
    }
    let stated_bounds = u32::from(floor.is_some()) | u32::from(ceiling.is_some()) << 1;
    let Some(either) = floor.or(ceiling) else {
        return Err(refuse(OP, "a bounded read states no bound"));
    };
    for bound in [floor, ceiling].into_iter().flatten() {
        if bound.rows != q.rows || bound.width != 1 || bound.dtype != Dtype::I32 {
            return Err(refuse(
                OP,
                format!(
                    "{} bounds beside {} rows; each row states one i32",
                    bound.rows, q.rows
                ),
            ));
        }
    }
    let shape = Paged::of(OP, q, pool, window, Front::Causal, head_dim)?;
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(OP, shape.gqa)?.arg(),
        plan.positions.arg(),
        plan.request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(OP, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        plan.mask.arg(),
        plan.mask_stride.arg(),
        plan.mask_enabled.arg(),
        shape.window.arg(),
        // (a bound no row states is bound as the other, and read by neither)
        floor.unwrap_or(either).arg(),
        ceiling.unwrap_or(either).arg(),
        stated(OP, shape.rows)?.arg(),
    ];
    args.extend(pool.page_args());
    args.push(stated_bounds.arg());
    ctx.fire(
        Fire::at(FILE, SDPA_BOUNDED[shape.at])
            .function_constants(head_constants(head_dim))
            .apply(Grid::of(
                tiled_grid(OP, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &args,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode(
    ctx: &Ctx<'_>,
    tuning: &crate::kernels_metal::Tuning,
    q: Tensor,
    plan: &DecodePlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    vector(
        ctx,
        "attn.decode",
        q,
        pool,
        plan,
        window,
        Front::Causal,
        head_dim,
        sm_scale,
        o,
        None,
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_lse(
    ctx: &Ctx<'_>,
    tuning: &crate::kernels_metal::Tuning,
    q: Tensor,
    plan: &DecodePlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Tensor,
) -> Result<(), Error> {
    vector(
        ctx,
        "attn.decode",
        q,
        pool,
        plan,
        window,
        Front::Causal,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prefill(
    ctx: &Ctx<'_>,
    tuning: &crate::kernels_metal::Tuning,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    tiled(
        ctx,
        OP,
        q.data,
        pool,
        plan,
        plan.mask,
        window,
        Front::Causal,
        head_dim,
        sm_scale,
        o,
        None,
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prefill_lse(
    ctx: &Ctx<'_>,
    tuning: &crate::kernels_metal::Tuning,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: Tensor,
    lse: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    tiled(
        ctx,
        OP,
        q.data,
        pool,
        plan,
        plan.mask,
        window,
        Front::Causal,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        tuning,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn masked(
    ctx: &Ctx<'_>,
    tuning: &crate::kernels_metal::Tuning,
    q: RaggedTensor,
    plan: &PrefillPlan,
    mask: Tensor,
    pool: &KvPool,
    window: Option<u32>,
    head_dim: u32,
    front: Front,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.prefill";
    if mask.dtype != Dtype::U8 {
        return Err(refuse(
            OP,
            format!(
                "the mask this op states is {:?}, and the shader reads packed u8 mask planes",
                mask.dtype
            ),
        ));
    }
    tiled(
        ctx, OP, q.data, pool, plan, mask, window, front, head_dim, sm_scale, o, None, tuning,
    )
}

pub fn sink(
    ctx: &Ctx<'_>,
    o: Tensor,
    lse: Tensor,
    sink: Tensor,
    head_dim: u32,
) -> Result<(), Error> {
    const OP: &str = "attn.sink";
    let mut entry = dtype_dispatch!(OP, o.dtype, { Bf16 => "attn_sink_rescale_bfloat16" });
    if sink.dtype == Dtype::F32 {
        entry = "attn_sink_rescale_bfloat16_f32";
    } else if sink.dtype != o.dtype {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: sink.dtype,
        });
    }
    debug_assert_eq!(
        lse.dtype,
        Dtype::F32,
        "`{OP}` reads an f32 log-sum-exp plane"
    );
    let heads = row_heads(OP, o.width, head_dim)?;
    debug_assert!(
        lse.rows == o.rows && lse.width == heads,
        "`{OP}`'s log-sum-exp plane is one f32 per head per row"
    );
    // A row's own sinks (`[rows, heads]`) where it holds one a head a row;
    // else one a head every row shares (a single row reads either alike).
    if sink.rows > 1 && sink.width == heads {
        if sink.rows != o.rows || sink.dtype != Dtype::Bf16 {
            return Err(Error::Unsupported { op: OP });
        }
        entry = "attn_sink_rescale_rows_bfloat16";
    }
    let lanes = head_grid(OP, head_dim, heads, o.rows)?;
    ctx.fire(
        Fire::at("attn/sink.metal", entry).apply(Grid::of(lanes, head_group(lanes))),
        &[o.arg(), o.arg_mut(), lse.arg(), sink.arg()],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn merge_lse(
    ctx: &Ctx<'_>,
    o1: Tensor,
    lse1: Tensor,
    o2: Tensor,
    lse2: Tensor,
    heads: u32,
    head_dim: u32,
    o: Tensor,
    lse: Tensor,
) -> Result<(), Error> {
    merge::merge_lse(ctx, o1, lse1, o2, lse2, heads, head_dim, o, lse)
}

pub fn logit_softcap(ctx: &Ctx<'_>, x: Tensor, cap: f32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.softcap";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "logit_softcap_bfloat16" });
    ctx.fire(
        Fire::at("attn/logit_softcap.metal", entry)
            .apply(Grid::of(elementwise(OP, x.width, x.rows)?, [256, 1, 1])),
        &[x.arg(), y.arg_mut(), cap.arg()],
    )
}

fn head_split(op: &'static str, pool: &KvPool, row: u32) -> Result<(u32, u32), Error> {
    let head_dim = u32::try_from(pool.head_stride)
        .ok()
        .filter(|&d| d > 0)
        .ok_or_else(|| {
            refuse(
                op,
                format!(
                    "the pool row's head stride {} spells no head width",
                    pool.head_stride
                ),
            )
        })?;
    if row == 0 || !row.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!(
                "the {row}-wide appended row does not divide by the pool's head stride {head_dim}"
            ),
        ));
    }
    let heads = row / head_dim;
    if pool.seq_stride != u64::from(heads) * u64::from(head_dim) {
        return Err(refuse(
            op,
            format!(
                "the pool's sequence stride {} is not the page row this appender writes",
                pool.seq_stride
            ),
        ));
    }
    Ok((head_dim, heads))
}

#[allow(clippy::too_many_arguments)]
fn append_paged(
    ctx: &Ctx<'_>,
    op: &'static str,
    k: Tensor,
    v: Tensor,
    pool: &KvPool,
    write_page: Tensor,
    write_offset: Tensor,
) -> Result<(), Error> {
    if pool.page_size <= 0 {
        return Err(refuse(op, "the kv page size is zero"));
    }
    debug_assert!(
        v.rows == k.rows && v.width == k.width && v.dtype == k.dtype,
        "the value plane is appended beside the key plane, one rectangle"
    );
    debug_assert!(
        write_page.dtype == Dtype::U32 && write_offset.dtype == Dtype::U32,
        "the write tables are u32: one destination page and one in-page slot per lane"
    );
    let (head_dim, heads) = head_split(op, pool, k.width)?;
    // The write kernel is chosen by the POOL's dtype, not the incoming
    // activation's: a bf16 pool copies element-for-element, a packed KvU4 pool
    // quantizes the incoming bf16 head into the 130-byte v1 block. The arg
    // vector is identical for both — only the entry point and, for the packed
    // path, the 256-block head constraint differ.
    let entry = match pool.keys.dtype {
        Dtype::Bf16 => dtype_dispatch!(op, k.dtype, { Bf16 => "kv_append_paged_bfloat16" }),
        Dtype::KvU4 => {
            // The packed KV codec packs one whole head (an N-block, N == head_dim)
            // per threadgroup; the write shader is stamped per head_dim. Select it
            // from the pool's head_dim, refusing a width with no stamped block.
            dtype_dispatch!(op, k.dtype, { Bf16 => () });
            match head_dim {
                128 => "kv_append_paged_pack_sym4_bfloat16_d_128",
                256 => "kv_append_paged_pack_sym4_bfloat16_d_256",
                other => {
                    return Err(unstamped(
                        op,
                        format!(
                            "the packed KV codec has no write shader stamped at head width \
                             {other}; it packs whole {:?}-element heads",
                            crate::kernels_metal::attn::kv_codec::BLOCKS
                        ),
                    ));
                }
            }
        }
        other => return Err(Error::DtypeUnsupported { op, dtype: other }),
    };
    let lanes = head_grid(op, head_dim, heads, k.rows)?;
    let q8 = q8::enabled(pool, head_dim);
    let (file, entry, grid) = if q8 {
        (
            "attn/q8_write.metal",
            "kv_append_paged_q8",
            Grid::of([32, heads, k.rows], [32, 1, 1]),
        )
    } else {
        (
            "attn/kv_write.metal",
            entry,
            Grid::of(lanes, head_group(lanes)),
        )
    };
    ctx.fire(
        Fire::at(file, entry).apply(grid),
        &[
            k.arg(),
            v.arg(),
            pool.keys.arg_mut(),
            pool.values.arg_mut(),
            ctx.absent()?, // the linear appender's position stream (buffer 4)
            stated(op, head_dim)?.arg(),
            ctx.absent()?,
            ctx.absent()?,
            ctx.absent()?,
            ctx.absent()?,
            pool.page_size.arg(),
            ctx.absent()?,
            stated(op, heads)?.arg(),
            write_page.arg(),
            write_offset.arg(),
            0_i32.arg(),
            pool.page_stride[0].arg(),
            pool.page_stride[1].arg(),
            crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
        ],
    )
}

pub fn kv_append(
    ctx: &Ctx<'_>,
    k: Tensor,
    v: Tensor,
    pool: &KvPool,
    write_page: Tensor,
    write_offset: Tensor,
) -> Result<(), Error> {
    append_paged(ctx, "attn.kv_append", k, v, pool, write_page, write_offset)
}

pub fn kv_append_shared(
    ctx: &Ctx<'_>,
    plane: Tensor,
    pool: &KvPool,
    write_page: Tensor,
    write_offset: Tensor,
) -> Result<(), Error> {
    append_paged(
        ctx,
        "attn.kv_append",
        plane,
        plane,
        pool,
        write_page,
        write_offset,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kernels_metal::probe::Probe;

    const HEAD_DIM: u32 = 64;
    const Q_HEADS: u32 = 4;
    const KV_HEADS: u32 = 2;

    fn bf16(buf: u32, rows: u32, width: u32) -> Tensor {
        Tensor::new(buf, rows, width, Dtype::Bf16)
    }

    fn i32t(buf: u32, rows: u32) -> Tensor {
        Tensor::new(buf, rows, 1, Dtype::I32)
    }

    fn u32t(buf: u32, rows: u32) -> Tensor {
        Tensor::new(buf, rows, 1, Dtype::U32)
    }

    /// The window's word, read back as `prim/kv_page.h` reads it.
    #[test]
    fn a_window_word_carries_both_its_bounds() {
        let word = |window, front| encoded_window("attn.paged", window, front);
        let read = |word: i32| {
            let both = -1 - word;
            if word < 0 {
                (both & 0xffff, both >> 16)
            } else {
                (word, 0)
            }
        };
        assert_eq!(word(Some(128), Front::Causal).unwrap(), 128);
        assert_eq!(word(None, Front::Keys(None)).unwrap(), -1);
        assert_eq!(word(Some(128), Front::Keys(None)).unwrap(), -129);
        for (window, ahead) in [(65, 64), (9, 8), (1, 0), (0xffff, 0x7ffe)] {
            let word = word(Some(window), Front::Keys(Some(ahead))).unwrap();
            assert_eq!(read(word), (window as i32, ahead as i32 + 1));
        }
        assert!(word(Some(0x1_0000), Front::Keys(None)).is_err());
        assert!(word(Some(65), Front::Keys(Some(0x7fff))).is_err());
    }

    fn gqa_pool() -> KvPool {
        let plane = KV_HEADS * HEAD_DIM;
        KvPool {
            keys: bf16(60, 4096, plane),
            values: bf16(61, 4096, plane),
            page_indices: u32t(62, 64),
            page_indptr: u32t(63, 8),
            page_size: 16,
            seq_stride: u64::from(plane),
            head_stride: u64::from(HEAD_DIM),
            q8: false,
            page_stride: [0; 2],
        }
        .paged_densely()
    }

    fn decode_plan() -> DecodePlan {
        DecodePlan {
            positions: i32t(7, 2),
            request_of_token: i32t(8, 2),
            mask: Tensor::new(9, 2, 64, Dtype::U8),
            mask_enabled: Tensor::new(10, 2, 1, Dtype::U32),
            mask_stride: 64,
        }
    }

    #[test]
    fn attn_2_every_case() {
        every_selected_entry_is_a_kernel_a_shader_stamps();
        a_selection_and_a_window_are_not_asked_for_together();
        a_zero_block_width_expands_to_nothing_and_is_refused();
        a_selection_short_of_the_launch_is_refused();
    }

    // `Fire::at` names an entry point by string and nothing resolves it until a
    // real device does, where a typo is a nil pipeline. This holds the two sides
    // together: the shipped width is `d_256` and no test launches it.
    //
    // A shader stamps its entry points through an `instantiate_*` macro, so the
    // name never appears whole in the source; read the invocations and spell the
    // names the way the macro pastes them.
    fn every_selected_entry_is_a_kernel_a_shader_stamps() {
        fn stamped(file: &str, macro_name: &str, spell: fn(&[&str]) -> String) -> Vec<String> {
            let source = crate::kernels_metal::sources::resolve(file)
                .unwrap_or_else(|why| panic!("{file} resolves: {why}"));
            source
                .lines()
                .map(str::trim)
                .filter(|line| line.starts_with(&format!("{macro_name}(")))
                .map(|line| {
                    let args = line
                        .trim_start_matches(&format!("{macro_name}("))
                        .trim_end_matches(')')
                        .split(',')
                        .map(str::trim)
                        .collect::<Vec<_>>();
                    spell(&args)
                })
                .collect()
        }

        let paged = stamped(
            "attn/sdpa_paged.metal",
            "instantiate_sdpa_paged_selected",
            |args| format!("sdpa_paged_selected_{}_d_{}", args[0], args[2]),
        );
        for entry in SDPA_SELECTED {
            assert!(
                paged.iter().any(|stamped| stamped == entry),
                "`{entry}` is named by the host and stamped by no shader; \
                 attn/sdpa_paged.metal stamps {paged:?}"
            );
        }

        let pool = stamped(
            "attn/pool.metal",
            "instantiate_index_block_mean_paged",
            |args| format!("index_block_mean_paged_{}", args[0]),
        );
        assert!(
            pool.contains(&"index_block_mean_paged_bfloat16".to_string()),
            "the block mean is named by the host and stamped by no shader; \
             attn/pool.metal stamps {pool:?}"
        );
    }

    // A window names the last n cells and a selection names these blocks; taking
    // both would let one of them silently win.
    fn a_selection_and_a_window_are_not_asked_for_together() {
        let probe = Probe::default();
        let why = decode_selected(
            &probe,
            bf16(1, 2, Q_HEADS * HEAD_DIM),
            &decode_plan(),
            i32t(11, 2),
            &gqa_pool(),
            Some(32),
            HEAD_DIM,
            0.125,
            4,
            false,
            bf16(12, 2, Q_HEADS * HEAD_DIM),
        )
        .expect_err("a window and a selection are two answers to one question");
        assert!(format!("{why}").contains("sliding window"), "{why}");
        assert!(probe.fires().is_empty());
    }

    fn a_zero_block_width_expands_to_nothing_and_is_refused() {
        let probe = Probe::default();
        let why = decode_selected(
            &probe,
            bf16(1, 2, Q_HEADS * HEAD_DIM),
            &decode_plan(),
            i32t(11, 2),
            &gqa_pool(),
            None,
            HEAD_DIM,
            0.125,
            0,
            false,
            bf16(12, 2, Q_HEADS * HEAD_DIM),
        )
        .expect_err("a zero block width names no cells");
        assert!(format!("{why}").contains("block width"), "{why}");
        assert!(probe.fires().is_empty());
    }

    fn a_selection_short_of_the_launch_is_refused() {
        let probe = Probe::default();
        let why = decode_selected(
            &probe,
            bf16(1, 4, Q_HEADS * HEAD_DIM),
            &decode_plan(),
            Tensor::new(11, 2, 8, Dtype::I32),
            &gqa_pool(),
            None,
            HEAD_DIM,
            0.125,
            4,
            false,
            bf16(12, 4, Q_HEADS * HEAD_DIM),
        )
        .expect_err("two selection rows do not seat four query rows");
        assert!(format!("{why}").contains("seats 2 rows"), "{why}");
        assert!(probe.fires().is_empty());
    }
}

pub mod mla {
    use dtype::Dtype;

    use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, refuse, stated};
    use crate::kernels_metal::error::Error;
    use crate::kernels_metal::tensor::{KvPool, RaggedTensor, Tensor};

    const FILE: &str = "attn/mla.metal";

    const PREP_THREADS: u32 = 256;

    const SIMD: u32 = 32;

    const MAX_CKV: u32 = 16 * SIMD;
    const MAX_KPE: u32 = 4 * SIMD;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct MlaPlan;

    pub fn plan(
        _ctx: &Ctx<'_>,
        _kv_indptr: Tensor,
        _kv_indices: Tensor,
        _last_page_len: Tensor,
        _kv_len: Tensor,
    ) -> Result<MlaPlan, Error> {
        Ok(MlaPlan)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn latents(
        ctx: &Ctx<'_>,
        kv_a: Tensor,
        weight: Tensor,
        eps: f32,
        kv_lora_rank: u32,
        kv_c: Tensor,
        k_pe: Tensor,
    ) -> Result<(), Error> {
        split_kv_a_norm(
            ctx,
            "attn.mla_latents",
            kv_a,
            weight,
            eps,
            kv_lora_rank,
            kv_c,
            k_pe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn latents_rope(
        ctx: &Ctx<'_>,
        kv_a: Tensor,
        positions: Tensor,
        weight: Tensor,
        eps: f32,
        kv_lora_rank: u32,
        rope_dim: u32,
        theta: f32,
        kv_c: Tensor,
        k_pe: Tensor,
    ) -> Result<(), Error> {
        split_kv_a_norm(
            ctx,
            "attn.mla_latents_rope",
            kv_a,
            weight,
            eps,
            kv_lora_rank,
            kv_c,
            k_pe,
        )?;
        crate::kernels_metal::elemwise::rope::partial_q(
            ctx,
            k_pe,
            positions,
            rope_dim,
            rope_dim,
            theta,
            rope_dim / 2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn split_kv_a_norm(
        ctx: &Ctx<'_>,
        op: &'static str,
        kv_a: Tensor,
        weight: Tensor,
        eps: f32,
        kv_lora_rank: u32,
        kv_c: Tensor,
        k_pe: Tensor,
    ) -> Result<(), Error> {
        let entry = dtype_dispatch!(op, kv_a.dtype, { Bf16 => "mla_latents_bfloat16" });
        debug_assert!(
            kv_c.width == kv_lora_rank && kv_c.rows == kv_a.rows,
            "the latent output is the stated rank wide, one row per source row"
        );
        debug_assert!(
            k_pe.rows == kv_a.rows,
            "the rope tail is one row per source row"
        );
        let kv_lora = stated(op, kv_lora_rank)?;
        let rope = stated(op, k_pe.width)?;
        let src_row_stride = stated(op, kv_a.width)?;
        if kv_a.width < kv_lora_rank + k_pe.width {
            return Err(refuse(
                op,
                format!(
                    "the {}-wide source row does not hold the {kv_lora_rank}-wide latent beside \
                     the {}-wide rope tail",
                    kv_a.width, k_pe.width
                ),
            ));
        }
        let rows = crate::kernels_metal::encode::nonzero(op, "rows", kv_a.rows)?;
        ctx.fire(
            Fire::at(FILE, entry)
                .apply(Grid::of([PREP_THREADS * rows, 1, 1], [PREP_THREADS, 1, 1])),
            &[
                kv_a.arg(),
                weight.arg(),
                kv_c.arg_mut(),
                k_pe.arg_mut(),
                kv_lora.arg(),
                rope.arg(),
                src_row_stride.arg(),
                eps.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_q_b(
        ctx: &Ctx<'_>,
        q_b: Tensor,
        heads: u32,
        nope_dim: u32,
        rope_dim: u32,
        q_nope: Tensor,
        q_pe: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.mla_split_q_b";
        let entry = dtype_dispatch!(OP, q_b.dtype, { Bf16 => "mla_split_q_b_bfloat16" });
        let heads = stated(OP, heads)?;
        let nope = stated(OP, nope_dim)?;
        let rope = stated(OP, rope_dim)?;
        let per = i64::from(nope) + i64::from(rope);
        let total = i64::from(q_b.rows) * i64::from(heads) * per;
        let total = i32::try_from(total).map_err(|_| {
            refuse(
                OP,
                format!("{total} split elements do not fit the shader's int"),
            )
        })?;
        let lanes =
            u32::try_from(total).map_err(|_| refuse(OP, "the split grid will not launch"))?;
        debug_assert!(
            q_nope.width == u32::try_from(i64::from(heads) * i64::from(nope)).unwrap_or(u32::MAX)
                && q_pe.width
                    == u32::try_from(i64::from(heads) * i64::from(rope)).unwrap_or(u32::MAX),
            "the nope and rope planes are the per-head cut of q_b's row"
        );
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([lanes, 1, 1], [256, 1, 1])),
            &[
                q_b.arg(),
                q_nope.arg_mut(),
                q_pe.arg_mut(),
                total.arg(),
                heads.arg(),
                nope.arg(),
                rope.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn absorb_q(
        ctx: &Ctx<'_>,
        q_nope: Tensor,
        kv_b: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        nope_dim: u32,
        v_head_dim: u32,
        q_latent: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.mla_absorb_q";
        let entry = dtype_dispatch!(OP, q_nope.dtype, { Bf16 => "mla_absorb_q_bfloat16" });
        let heads_i = stated(OP, heads)?;
        let rank = stated(OP, kv_lora_rank)?;
        let nope = stated(OP, nope_dim)?;
        let v_dim = stated(OP, v_head_dim)?;
        let rows = crate::kernels_metal::encode::nonzero(OP, "rows", q_nope.rows)?;
        debug_assert!(
            q_latent.width == heads * kv_lora_rank && q_latent.rows == q_nope.rows,
            "the absorbed q is `heads · rank` wide, one row per token"
        );
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of(
                [kv_lora_rank, heads, rows],
                [SIMD.min(kv_lora_rank), 1, 1],
            )),
            &[
                q_nope.arg(),
                kv_b.arg(),
                q_latent.arg_mut(),
                heads_i.arg(),
                rank.arg(),
                nope.arg(),
                v_dim.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn absorb_out(
        ctx: &Ctx<'_>,
        latent: Tensor,
        kv_b: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        v_head_dim: u32,
        nope_dim: u32,
        o: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.mla_absorb_out";
        let entry = dtype_dispatch!(OP, latent.dtype, { Bf16 => "mla_absorb_out_bfloat16" });
        let heads_i = stated(OP, heads)?;
        let rank = stated(OP, kv_lora_rank)?;
        let v_dim = stated(
            OP,
            crate::kernels_metal::encode::nonzero(OP, "the value head dim", v_head_dim)?,
        )?;
        let nope = stated(OP, nope_dim)?;
        let rows = crate::kernels_metal::encode::nonzero(OP, "rows", latent.rows)?;
        debug_assert!(
            latent.width == heads * kv_lora_rank,
            "the latent reading is `heads · rank` wide, one row per token"
        );
        debug_assert!(
            o.width == heads * v_head_dim && o.rows == latent.rows,
            "the value-space output is `heads · v_dim` wide, one row per token"
        );
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of(
                [v_head_dim, heads, rows],
                [SIMD.min(v_head_dim), 1, 1],
            )),
            &[
                latent.arg(),
                kv_b.arg(),
                o.arg_mut(),
                heads_i.arg(),
                rank.arg(),
                v_dim.arg(),
                nope.arg(),
            ],
        )
    }

    pub fn kv_append(
        ctx: &Ctx<'_>,
        kv_c: Tensor,
        k_pe: Tensor,
        pool: &KvPool,
        write_page: Tensor,
        write_offset: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.mla_kv_append";
        let entry = dtype_dispatch!(OP, kv_c.dtype, { Bf16 => "mla_kv_append_bfloat16" });
        if pool.page_size <= 0 {
            return Err(refuse(OP, "the kv page size is zero"));
        }
        debug_assert!(
            k_pe.rows == kv_c.rows,
            "the rope plane is appended beside the latent plane, one row each"
        );
        debug_assert!(
            write_page.dtype == Dtype::U32 && write_offset.dtype == Dtype::U32,
            "the write tables are u32: one destination page and one in-page slot per row"
        );
        let rows = crate::kernels_metal::encode::nonzero(OP, "rows", kv_c.rows)?;
        let width = kv_c.width.max(k_pe.width);
        let width = crate::kernels_metal::encode::nonzero(OP, "the appended latent width", width)?;
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([width, rows, 1], [width.min(256), 1, 1])),
            &[
                kv_c.arg(),
                k_pe.arg(),
                pool.keys.arg_mut(),
                pool.values.arg_mut(),
                write_page.arg(),
                write_offset.arg(),
                pool.page_size.arg(),
                stated(OP, kv_c.width)?.arg(),
                stated(OP, k_pe.width)?.arg(),
                pool.page_stride[0].arg(),
                pool.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn flash(
        ctx: &Ctx<'_>,
        op: &'static str,
        q: Tensor,
        q_pe: Tensor,
        selection: Option<Tensor>,
        pool: &KvPool,
        window: Option<u32>,
        positions: Tensor,
        request_of_token: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Option<Tensor>,
    ) -> Result<(), Error> {
        // Past `MAX_CKV` each simdgroup holds twice the columns; a
        // selection's kernels stop there.
        let wide = selection.is_none() && kv_lora_rank > MAX_CKV;
        let max_ckv = if wide { 2 * MAX_CKV } else { MAX_CKV };
        let entry = match (selection, lse) {
            (None, None) if wide => {
                dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_wide_bfloat16" })
            }
            (None, None) => dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_bfloat16" }),
            (Some(_), None) => {
                dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_selected_bfloat16" })
            }
            (Some(_), Some(_)) => {
                dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_selected_lse_bfloat16" })
            }
            (None, Some(_)) if wide => {
                dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_wide_lse_bfloat16" })
            }
            (None, Some(_)) => {
                dtype_dispatch!(op, q.dtype, { Bf16 => "mla_tile_paged_lse_bfloat16" })
            }
        };
        if pool.page_size <= 0 {
            return Err(refuse(op, "the kv page size is zero"));
        }
        let heads = crate::kernels_metal::encode::nonzero(
            op,
            "the head count this attention states",
            heads,
        )?;
        let rows = crate::kernels_metal::encode::nonzero(op, "rows", q.rows)?;
        let ckv = latent_strip(op, "latent rank", kv_lora_rank, max_ckv)?;
        if !q_pe.width.is_multiple_of(heads) {
            return Err(refuse(
                op,
                format!(
                    "the {}-wide rotated q plane does not divide by the {heads} heads",
                    q_pe.width
                ),
            ));
        }
        let kpe = if q_pe.width == 0 {
            0
        } else {
            latent_strip(op, "rope width", q_pe.width / heads, MAX_KPE)?
        };
        debug_assert!(
            positions.dtype == Dtype::I32 && request_of_token.dtype == Dtype::I32,
            "the fire's position and owning-request tables are i32, one entry per row"
        );
        debug_assert!(
            o.rows == q.rows && o.width == heads * kv_lora_rank,
            "the latent reading is `heads · rank` wide, one row per query row"
        );
        let mut args = vec![
            q.arg(),
            q_pe.arg(),
            pool.keys.arg(),
            pool.values.arg(),
            o.arg_mut(),
            positions.arg(),
            request_of_token.arg(),
            pool.page_indices.arg(),
            pool.page_indptr.arg(),
            pool.page_size.arg(),
            stated(op, heads)?.arg(),
            ckv.arg(),
            kpe.arg(),
            sm_scale.arg(),
        ];
        if let Some(selection) = selection {
            debug_assert!(
                selection.dtype == Dtype::I32,
                "the selection is an i32 key-index row"
            );
            if selection.rows != o.rows {
                return Err(refuse(
                    op,
                    "the selection does not carry one row per query row",
                ));
            }
            args.push(selection.arg());
            args.push(stated(op, selection.width)?.arg());
        }
        if let Some(lse) = lse {
            debug_assert!(
                lse.dtype == Dtype::F32 && lse.rows == o.rows && lse.width == heads,
                "the log-sum-exp is f32, one per query row and head"
            );
            args.push(lse.arg_mut());
        }
        args.extend(pool.page_args());
        if selection.is_none() {
            args.push(window.map_or(Ok(0), |w| stated(op, w))?.arg());
        }
        let lanes = SIMD * MLA_SPLIT;
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of(
                [heads.div_ceil(MLA_HEADS) * lanes, rows, 1],
                [lanes, 1, 1],
            )),
            &args,
        )
    }

    const MLA_SPLIT: u32 = 8;
    /// The heads one threadgroup of `mla_tile_paged` reads a row for.
    const MLA_HEADS: u32 = 8;

    fn latent_strip(op: &'static str, what: &str, width: u32, max: u32) -> Result<i32, Error> {
        if width == 0 || !width.is_multiple_of(SIMD) || width > max {
            return Err(refuse(
                op,
                format!(
                    "the {what} {width} is not one this kernel can lane-split \
                     (a nonzero multiple of {SIMD}, at most {max})"
                ),
            ));
        }
        stated(op, width)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode(
        ctx: &Ctx<'_>,
        q: Tensor,
        q_pe: Tensor,
        pool: &KvPool,
        window: Option<u32>,
        positions: Tensor,
        request_of_token: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Option<Tensor>,
    ) -> Result<(), Error> {
        flash(
            ctx,
            "attn.mla_decode",
            q,
            q_pe,
            None,
            pool,
            window,
            positions,
            request_of_token,
            heads,
            kv_lora_rank,
            sm_scale,
            o,
            lse,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill(
        ctx: &Ctx<'_>,
        q: RaggedTensor,
        q_pe: Tensor,
        pool: &KvPool,
        window: Option<u32>,
        positions: Tensor,
        request_of_token: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Option<Tensor>,
    ) -> Result<(), Error> {
        flash(
            ctx,
            "attn.mla_prefill",
            q.data,
            q_pe,
            None,
            pool,
            window,
            positions,
            request_of_token,
            heads,
            kv_lora_rank,
            sm_scale,
            o,
            lse,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_selected(
        ctx: &Ctx<'_>,
        q: Tensor,
        q_pe: Tensor,
        selection: Tensor,
        pool: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Option<Tensor>,
    ) -> Result<(), Error> {
        flash(
            ctx,
            "attn.mla_decode",
            q,
            q_pe,
            Some(selection),
            pool,
            None,
            positions,
            request_of_token,
            heads,
            kv_lora_rank,
            sm_scale,
            o,
            lse,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_selected(
        ctx: &Ctx<'_>,
        q: RaggedTensor,
        q_pe: Tensor,
        selection: Tensor,
        pool: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Option<Tensor>,
    ) -> Result<(), Error> {
        flash(
            ctx,
            "attn.mla_prefill",
            q.data,
            q_pe,
            Some(selection),
            pool,
            None,
            positions,
            request_of_token,
            heads,
            kv_lora_rank,
            sm_scale,
            o,
            lse,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        use crate::kernels_metal::probe::Probe;

        const RANK: u32 = 512;
        const ROPE: u32 = 64;
        const NOPE: u32 = 128;
        const HEADS: u32 = 4;

        fn bf16(buf: u32, rows: u32, width: u32) -> Tensor {
            Tensor::new(buf, rows, width, Dtype::Bf16)
        }

        fn i32t(buf: u32, rows: u32) -> Tensor {
            Tensor::new(buf, rows, 1, Dtype::I32)
        }

        fn u32t(buf: u32, rows: u32) -> Tensor {
            Tensor::new(buf, rows, 1, Dtype::U32)
        }

        fn latent_pool() -> KvPool {
            KvPool {
                keys: bf16(30, 4096, RANK),
                values: bf16(31, 4096, ROPE),
                page_indices: u32t(32, 64),
                page_indptr: u32t(33, 8),
                page_size: 16,
                seq_stride: u64::from(RANK),
                head_stride: u64::from(RANK),
                q8: false,
                page_stride: [0; 2],
            }
            .paged_densely()
        }

        #[test]
        fn attn_every_case() {
            a_rank_the_strips_cannot_hold_is_refused();
            a_zero_value_width_is_refused_rather_than_launched();
            a_selection_that_is_not_one_row_per_query_is_refused();
            the_selected_point_refuses_the_geometries_the_dense_one_does();
        }

        fn a_rank_the_strips_cannot_hold_is_refused() {
            let probe = Probe::default();
            let pool = latent_pool();
            let why = attention_decode(
                &probe,
                bf16(1, 1, HEADS * 500),
                bf16(2, 1, HEADS * ROPE),
                &pool,
                None,
                i32t(7, 1),
                i32t(8, 1),
                HEADS,
                500,
                0.5,
                bf16(3, 1, HEADS * 500),
                None,
            )
            .expect_err("500 is not a multiple of 32");
            assert!(format!("{why}").contains("lane-split"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn a_zero_value_width_is_refused_rather_than_launched() {
            let probe = Probe::default();
            let why = absorb_out(
                &probe,
                bf16(1, 1, HEADS * RANK),
                bf16(2, HEADS * NOPE, RANK),
                HEADS,
                RANK,
                0,
                NOPE,
                bf16(3, 1, 1),
            )
            .expect_err("a zero value head dim");
            assert!(format!("{why}").contains("value head dim"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn sel(buf: u32, rows: u32, top_k: u32) -> Tensor {
            Tensor::new(buf, rows, top_k, Dtype::I32)
        }

        fn a_selection_that_is_not_one_row_per_query_is_refused() {
            let probe = Probe::default();
            let pool = latent_pool();
            let why = attention_decode_selected(
                &probe,
                bf16(1, 2, HEADS * RANK),
                bf16(2, 2, HEADS * ROPE),
                sel(4, 1, 128),
                &pool,
                i32t(7, 2),
                i32t(8, 2),
                HEADS,
                RANK,
                0.5,
                bf16(3, 2, HEADS * RANK),
                None,
            )
            .expect_err("one selection row does not serve two query rows");
            assert!(format!("{why}").contains("one row per query row"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn the_selected_point_refuses_the_geometries_the_dense_one_does() {
            let probe = Probe::default();
            let pool = latent_pool();
            let why = attention_decode_selected(
                &probe,
                bf16(1, 1, HEADS * 500),
                bf16(2, 1, HEADS * ROPE),
                sel(4, 1, 8),
                &pool,
                i32t(7, 1),
                i32t(8, 1),
                HEADS,
                500,
                0.5,
                bf16(3, 1, HEADS * 500),
                None,
            )
            .expect_err("500 is not a multiple of 32");
            assert!(format!("{why}").contains("lane-split"), "{why}");
            assert!(probe.fires().is_empty());
        }
    }
}

pub mod index {
    use dtype::Dtype;

    use crate::kernels_metal::encode::{
        Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated,
    };
    use crate::kernels_metal::error::Error;
    use crate::kernels_metal::tensor::{KvPool, Tensor};

    const FILE: &str = "attn/index.metal";

    const FILE_POOL: &str = "attn/pool.metal";

    const K_BLOCK: u32 = 256;

    const MAX_ROPE_DIM: u32 = 256;

    #[must_use]
    fn q_rope_block(n_heads: u32) -> u32 {
        (n_heads.div_ceil(32) * 32).max(32)
    }

    fn rotated(op: &'static str, rope_dim: u32, head_dim: u32) -> Result<i32, Error> {
        if !rope_dim.is_multiple_of(2) {
            return Err(refuse(
                op,
                format!("the rotated prefix {rope_dim} is odd, and this rotation turns pairs"),
            ));
        }
        if rope_dim > head_dim {
            return Err(refuse(
                op,
                format!(
                    "the rotated prefix {rope_dim} is wider than the {head_dim}-wide row it \
                     rotates"
                ),
            ));
        }
        if rope_dim > MAX_ROPE_DIM {
            return Err(refuse(
                op,
                format!(
                    "the rotated prefix {rope_dim} is above the {MAX_ROPE_DIM} this indexer \
                     rotates"
                ),
            ));
        }
        stated(op, rope_dim)
    }

    fn pool_pitch(op: &'static str, pool: &KvPool, row: u32) -> Result<(), Error> {
        if row == 0 {
            return Err(refuse(op, "the index key row is zero-wide"));
        }
        if pool.seq_stride != u64::from(row) {
            return Err(refuse(
                op,
                format!(
                    "the pool's token pitch {} is not the {row}-wide row this index writes",
                    pool.seq_stride
                ),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_rope(
        ctx: &Ctx<'_>,
        k: Tensor,
        positions: Tensor,
        weight: Tensor,
        bias: Tensor,
        eps: f32,
        rope_dim: u32,
        theta: f32,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_layernorm_rope";
        let entry = dtype_dispatch!(OP, k.dtype, { Bf16 => "index_knorm_rope_bfloat16" });
        debug_assert_eq!(positions.dtype, Dtype::I32, "`{OP}` reads i32 positions");
        let head_dim = nonzero(OP, "the index key row's width", k.width)?;
        let rope_dim = rotated(OP, rope_dim, head_dim)?;
        let rows = nonzero(OP, "rows", k.rows)?;
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([K_BLOCK, rows, 1], [K_BLOCK, 1, 1])),
            &[
                k.arg_mut(),
                weight.arg(),
                bias.arg(),
                positions.arg(),
                stated(OP, head_dim)?.arg(),
                rope_dim.arg(),
                theta.arg(),
                eps.arg(),
            ],
        )
    }

    pub fn rope(
        ctx: &Ctx<'_>,
        q: Tensor,
        positions: Tensor,
        heads: u32,
        head_dim: u32,
        rope_dim: u32,
        theta: f32,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_rope";
        let entry = dtype_dispatch!(OP, q.dtype, { Bf16 => "index_q_rope_bfloat16" });
        debug_assert_eq!(positions.dtype, Dtype::I32, "`{OP}` reads i32 positions");
        let n_heads = nonzero(OP, "the head count this rotation states", heads)?;
        let head_dim = nonzero(OP, "the head width this rotation states", head_dim)?;
        let rope_dim = rotated(OP, rope_dim, head_dim)?;
        let rows = nonzero(OP, "rows", q.rows)?;
        let block = q_rope_block(n_heads);
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([block, rows, 1], [block, 1, 1])),
            &[
                q.arg_mut(),
                positions.arg(),
                stated(OP, n_heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                rope_dim.arg(),
                theta.arg(),
            ],
        )
    }

    pub fn kv_append(
        ctx: &Ctx<'_>,
        k: Tensor,
        keys: &KvPool,
        write_page: Tensor,
        write_offset: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_kv_append";
        dtype_dispatch!(OP, k.dtype, { Bf16 => () });
        pool_pitch(OP, keys, k.width)?;
        let no_rope = Tensor::new(k.buf, k.rows, 0, k.dtype);
        super::mla::kv_append(ctx, k, no_rope, keys, write_page, write_offset)
    }

    pub fn block_mean(
        ctx: &Ctx<'_>,
        boundary_pos: Tensor,
        boundary_req: Tensor,
        keys: &KvPool,
        head_dim: u32,
        ratio: u32,
        entries: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_block_mean";
        let entry =
            dtype_dispatch!(OP, entries.dtype, { Bf16 => "index_block_mean_paged_bfloat16" });
        debug_assert!(
            boundary_pos.dtype == Dtype::I32 && boundary_req.dtype == Dtype::I32,
            "`{OP}` reads the i32 block tables `attn.pool_boundary_*` published"
        );
        if keys.page_size <= 0 {
            return Err(refuse(OP, "the index cache page size is zero"));
        }
        let head_dim = nonzero(OP, "the key width this mean states", head_dim)?;
        pool_pitch(OP, keys, head_dim)?;
        if entries.width != head_dim {
            return Err(refuse(
                OP,
                format!(
                    "the stated head width {head_dim} is not the {}-wide entry it sized",
                    entries.width
                ),
            ));
        }
        let ratio = nonzero(OP, "the block width this mean pools over", ratio)?;
        let rows = nonzero(OP, "rows", boundary_pos.rows)?;
        ctx.fire(
            Fire::at(FILE_POOL, entry).apply(Grid::of([head_dim, rows, 1], [head_dim, 1, 1])),
            &[
                keys.keys.arg(),
                entries.arg_mut(),
                boundary_pos.arg(),
                boundary_req.arg(),
                keys.page_indices.arg(),
                keys.page_indptr.arg(),
                stated(OP, head_dim)?.arg(),
                stated(OP, ratio)?.arg(),
                keys.page_size.arg(),
                keys.page_stride[0].arg(),
                keys.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk(
        ctx: &Ctx<'_>,
        q: Tensor,
        weights: Option<Tensor>,
        keys: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        scores: Tensor,
        heads: u32,
        head_dim: u32,
        top_k: u32,
        ratio: u32,
        selection: Tensor,
    ) -> Result<(), Error> {
        ranked(
            ctx,
            q,
            weights,
            keys,
            positions,
            request_of_token,
            scores,
            heads,
            head_dim,
            top_k,
            ratio,
            selection,
            top_k,
        )
    }

    /// [`topk`]'s blocks read back as the tokens each stands for, then the
    /// row's own open block's (`top_k * ratio + ratio - 1` a row, -1 unused):
    /// `attn.index_topk` scored `pooled_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_tokens(
        ctx: &Ctx<'_>,
        q: Tensor,
        weights: Option<Tensor>,
        keys: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        scores: Tensor,
        heads: u32,
        head_dim: u32,
        top_k: u32,
        ratio: u32,
        selection: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_topk";
        let ratio = nonzero(OP, "the key stride this ranking states", ratio)?;
        let width = top_k
            .checked_mul(ratio)
            .and_then(|w| w.checked_add(ratio - 1))
            .ok_or_else(|| refuse(OP, "the token selection's width overflows"))?;
        if selection.width != width {
            return Err(refuse(
                OP,
                format!(
                    "a {top_k}-block selection at ratio {ratio} reads back as {width} tokens, \
                     not {}",
                    selection.width
                ),
            ));
        }
        // The blocks land at the head of each token row, read back in place.
        ranked(
            ctx,
            q,
            weights,
            keys,
            positions,
            request_of_token,
            scores,
            heads,
            head_dim,
            top_k,
            ratio,
            Tensor::new(selection.buf, selection.rows, top_k, Dtype::I32),
            width,
        )?;
        let rows = nonzero(OP, "rows", selection.rows)?;
        ctx.fire(
            Fire::at(FILE, "index_pool_tokens").apply(Grid::of(
                [rows.div_ceil(K_BLOCK) * K_BLOCK, 1, 1],
                [K_BLOCK, 1, 1],
            )),
            &[
                selection.arg_mut(),
                positions.arg(),
                stated(OP, rows)?.arg(),
                stated(OP, top_k)?.arg(),
                stated(OP, ratio)?.arg(),
            ],
        )
    }

    /// Each row's blocks, one run of `top_k` per head (`attn.index_topk`
    /// scored `block_max`): a block scores the best `q_h.k` among its keys the
    /// row sees, the row's own block always kept, ascending, -1 past the end.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_block_max(
        ctx: &Ctx<'_>,
        q: Tensor,
        keys: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        scores: Tensor,
        heads: u32,
        head_dim: u32,
        top_k: u32,
        block: u32,
        selection: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_topk";
        let entry = dtype_dispatch!(OP, q.dtype, { Bf16 => "index_topk_block_max_bfloat16" });
        let heads = nonzero(OP, "the head count this ranking states", heads)?;
        let head_dim = nonzero(OP, "the key width this ranking states", head_dim)?;
        let top_k = nonzero(OP, "the selection budget this ranking states", top_k)?;
        let block = nonzero(OP, "the block width this ranking scores", block)?;
        if heads > 8 || !head_dim.is_multiple_of(32) || head_dim / 32 > 8 {
            return Err(refuse(
                OP,
                format!(
                    "a block-max ranking holds at most 8 heads of a multiple of 32 up to 256 \
                     wide, not {heads} of {head_dim}"
                ),
            ));
        }
        if keys.page_size <= 0 {
            return Err(refuse(OP, "the index cache page size is zero"));
        }
        pool_pitch(OP, keys, head_dim)?;
        if q.width != heads.saturating_mul(head_dim) {
            return Err(refuse(
                OP,
                format!(
                    "the {}-wide index query does not divide by the stated head count and \
                     width",
                    q.width
                ),
            ));
        }
        if selection.width != heads.saturating_mul(top_k) {
            return Err(refuse(
                OP,
                "the selection this statement allocated is not one budget per head",
            ));
        }
        let rows = nonzero(OP, "rows", selection.rows)?;
        // Each head's block scores sit in the row's score slab, `blocks` apart.
        let slab = nonzero(OP, "the score slab's key stride", scores.width)?;
        let blocks = (slab - 1) / block + 1;
        if scores.rows < rows || blocks.saturating_mul(heads) > slab {
            return Err(refuse(
                OP,
                format!(
                    "the score slab seats {} rows of {slab} and this ranking launches {rows} \
                     of {heads} x {blocks}",
                    scores.rows
                ),
            ));
        }
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([K_BLOCK, rows, 1], [K_BLOCK, 1, 1])),
            &[
                q.arg(),
                keys.keys.arg(),
                positions.arg(),
                request_of_token.arg(),
                keys.page_indices.arg(),
                keys.page_indptr.arg(),
                scores.arg_mut(),
                selection.arg_mut(),
                stated(OP, heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                keys.page_size.arg(),
                stated(OP, slab)?.arg(),
                stated(OP, blocks)?.arg(),
                stated(OP, top_k)?.arg(),
                stated(OP, block)?.arg(),
                keys.page_stride[0].arg(),
                keys.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ranked(
        ctx: &Ctx<'_>,
        q: Tensor,
        weights: Option<Tensor>,
        keys: &KvPool,
        positions: Tensor,
        request_of_token: Tensor,
        scores: Tensor,
        heads: u32,
        head_dim: u32,
        top_k: u32,
        ratio: u32,
        selection: Tensor,
        row_stride: u32,
    ) -> Result<(), Error> {
        const OP: &str = "attn.index_topk";
        let entry = dtype_dispatch!(OP, q.dtype, { Bf16 => "index_score_paged_bfloat16" });
        debug_assert_eq!(
            selection.dtype,
            Dtype::I32,
            "`{OP}` writes i32 cached positions"
        );
        debug_assert_eq!(scores.dtype, Dtype::F32, "`{OP}` ranks an f32 score slab");
        debug_assert!(
            positions.dtype == Dtype::I32 && request_of_token.dtype == Dtype::I32,
            "the fire's position and owning-request tables are i32, one entry per row"
        );
        let heads = nonzero(OP, "the head count this ranking states", heads)?;
        let head_dim = nonzero(OP, "the key width this ranking states", head_dim)?;
        let top_k = nonzero(OP, "the selection budget this ranking states", top_k)?;
        let ratio = nonzero(OP, "the key stride this ranking states", ratio)?;
        if keys.page_size <= 0 {
            return Err(refuse(OP, "the index cache page size is zero"));
        }
        let pitch = super::pool::pitch(OP, keys, head_dim)?;
        if q.width != heads.saturating_mul(head_dim) {
            return Err(refuse(
                OP,
                format!(
                    "the {}-wide index query does not divide by the stated head count and \
                     width",
                    q.width
                ),
            ));
        }
        if weights.is_some_and(|w| w.width != heads) {
            return Err(refuse(
                OP,
                "the index head weights are not one per stated head",
            ));
        }
        if selection.width != top_k {
            return Err(refuse(
                OP,
                "the selection this statement allocated is not the budget it stated",
            ));
        }
        let rows = nonzero(OP, "rows", selection.rows)?;
        if scores.rows < rows {
            return Err(refuse(
                OP,
                format!(
                    "the score slab seats {} rows and this ranking launches {rows}",
                    scores.rows
                ),
            ));
        }
        if !head_dim.is_multiple_of(8) || head_dim > MAX_INDEX_DIM {
            return Err(refuse(
                OP,
                format!(
                    "a {head_dim}-wide index key: the scorer takes whole eights, at most \
                     {MAX_INDEX_DIM}"
                ),
            ));
        }
        let stride = nonzero(OP, "the score slab's key stride", scores.width)?;
        // Few rows are each scored by several threadgroups, so they fill the
        // device as many rows do.
        let parts = SCORE_GROUPS.div_ceil(rows).min(stride.div_ceil(SCORE_KEYS));
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([K_BLOCK * parts, rows, 1], [K_BLOCK, 1, 1])),
            &[
                q.arg(),
                weights.unwrap_or(q).arg(),
                keys.keys.arg(),
                positions.arg(),
                request_of_token.arg(),
                keys.page_indices.arg(),
                keys.page_indptr.arg(),
                scores.arg_mut(),
                stated(OP, heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                keys.page_size.arg(),
                stated(OP, stride)?.arg(),
                stated(OP, top_k)?.arg(),
                stated(OP, ratio)?.arg(),
                i32::from(weights.is_some()).arg(),
                pitch.arg(),
                keys.page_stride[0].arg(),
                keys.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )?;
        ctx.fire(
            Fire::at(FILE, "index_pick").apply(Grid::of([K_BLOCK, rows, 1], [K_BLOCK, 1, 1])),
            &[
                positions.arg(),
                scores.arg(),
                selection.arg_mut(),
                stated(OP, stride)?.arg(),
                stated(OP, top_k)?.arg(),
                stated(OP, ratio)?.arg(),
                stated(OP, row_stride)?.arg(),
            ],
        )
    }

    /// The threadgroups a fire's scores are cut into at least, where its rows
    /// are fewer, and the keys one scores at least of a full slab.
    const SCORE_GROUPS: u32 = 64;
    const SCORE_KEYS: u32 = 256;
    /// The widest index key, `kTileMaxDim` of `index.metal`.
    const MAX_INDEX_DIM: u32 = 128;

    /// The KV cells a selection of block ids names, in file order: every complete
    /// block's `ratio` cells, then the open block that runs to `q_pos`.
    #[must_use]
    pub fn selected_block_cells(selection: &[i32], ratio: i32, q_pos: i32) -> Vec<i32> {
        let j_end = q_pos + 1;
        let nblocks = if ratio > 0 { j_end / ratio } else { 0 };
        let mut cells = Vec::new();
        for &c in selection {
            if c < 0 || c >= nblocks {
                continue;
            }
            cells.extend((0..ratio).map(|i| c * ratio + i));
        }
        cells.extend(nblocks * ratio..j_end);
        cells
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        use crate::kernels_metal::probe::Probe;

        const HEADS: u32 = 64;
        const DIM: u32 = 128;
        const TOPK: u32 = 512;

        fn bf16(buf: u32, rows: u32, width: u32) -> Tensor {
            Tensor::new(buf, rows, width, Dtype::Bf16)
        }
        fn i32t(buf: u32, rows: u32, width: u32) -> Tensor {
            Tensor::new(buf, rows, width, Dtype::I32)
        }
        fn u32t(buf: u32, rows: u32) -> Tensor {
            Tensor::new(buf, rows, 1, Dtype::U32)
        }
        fn f32t(buf: u32, rows: u32, width: u32) -> Tensor {
            Tensor::new(buf, rows, width, Dtype::F32)
        }

        fn index_pool() -> KvPool {
            KvPool {
                keys: bf16(50, 4096, DIM),
                values: bf16(51, 4096, DIM),
                page_indices: u32t(52, 64),
                page_indptr: u32t(53, 8),
                page_size: 16,
                seq_stride: u64::from(DIM),
                head_stride: u64::from(DIM),
                q8: false,
                page_stride: [0; 2],
            }
            .paged_densely()
        }

        #[test]
        fn attn_1_every_case() {
            kv_append_refuses_a_pool_that_is_not_one_row_per_token();
            topk_refuses_a_zero_key_stride();
            topk_refuses_the_three_shapes_its_cuda_twin_refuses();
            topk_refuses_a_score_slab_shorter_than_the_launch();
            topk_takes_a_ranking_with_no_weighting_vector();
            block_mean_refuses_a_zero_block_width();
            block_mean_refuses_an_entry_that_is_not_the_stated_head();
            a_selection_names_its_blocks_cells_and_then_the_open_block();
            naming_every_block_is_naming_every_cell();
            a_block_boundary_query_reads_no_open_block();
            a_selection_drops_its_sentinels_and_anything_past_the_query();
        }

        fn topk_takes_a_ranking_with_no_weighting_vector() {
            let probe = Probe::default();
            let pool = index_pool();
            topk(
                &probe,
                bf16(1, 4, HEADS * DIM),
                None,
                &pool,
                i32t(9, 4, 1),
                i32t(10, 4, 1),
                f32t(3, 4, 4096),
                HEADS,
                DIM,
                TOPK,
                4,
                i32t(4, 4, TOPK),
            )
            .expect("a checkpoint with no weights_proj ranks by the bare rectified sum");
            assert_eq!(probe.fires().len(), 2, "the scores and their pick");
        }

        fn block_mean_refuses_a_zero_block_width() {
            let probe = Probe::default();
            let pool = index_pool();
            let why = block_mean(
                &probe,
                i32t(1, 4, 1),
                i32t(2, 4, 1),
                &pool,
                DIM,
                0,
                bf16(3, 4, DIM),
            )
            .expect_err("a zero block width pools nothing");
            assert!(format!("{why}").contains("block width"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn block_mean_refuses_an_entry_that_is_not_the_stated_head() {
            let probe = Probe::default();
            let pool = index_pool();
            let why = block_mean(
                &probe,
                i32t(1, 4, 1),
                i32t(2, 4, 1),
                &pool,
                DIM,
                4,
                bf16(3, 4, DIM / 2),
            )
            .expect_err("a half-width entry is not the head the mean states");
            assert!(format!("{why}").contains("wide entry"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn a_selection_names_its_blocks_cells_and_then_the_open_block() {
            // q_pos 13 closes three blocks; the open one is [12, 14).
            assert_eq!(
                selected_block_cells(&[0, 2, -1, -1], 4, 13),
                vec![0, 1, 2, 3, 8, 9, 10, 11, 12, 13],
            );
        }

        fn naming_every_block_is_naming_every_cell() {
            // The identity the whole design rests on: below the budget the
            // selection covers every complete block, and block cells plus the
            // open block are exactly the causal prefix.
            for q_pos in 0..40 {
                let blocks: Vec<i32> = (0..(q_pos + 1) / 4).collect();
                assert_eq!(
                    selected_block_cells(&blocks, 4, q_pos),
                    (0..=q_pos).collect::<Vec<i32>>(),
                    "q_pos {q_pos}"
                );
            }
        }

        fn a_block_boundary_query_reads_no_open_block() {
            // q_pos 11 closes block 2, so the query's own token competes in the
            // ranking like any other and the open block is empty.
            assert_eq!(selected_block_cells(&[2], 4, 11), vec![8, 9, 10, 11]);
            assert_eq!(selected_block_cells(&[], 4, 11), Vec::<i32>::new());
        }

        fn a_selection_drops_its_sentinels_and_anything_past_the_query() {
            // -1 pads and a block the query cannot see yet are both dropped, and
            // what survives is strictly ascending and duplicate-free.
            let cells = selected_block_cells(&[-1, 0, 9, -1], 4, 13);
            assert_eq!(cells, vec![0, 1, 2, 3, 12, 13]);
            assert!(cells.windows(2).all(|w| w[0] < w[1]));
        }

        fn kv_append_refuses_a_pool_that_is_not_one_row_per_token() {
            let probe = Probe::default();
            let pool = KvPool {
                seq_stride: u64::from(DIM) * 2,
                ..index_pool()
            };
            let why = kv_append(&probe, bf16(1, 4, DIM), &pool, u32t(7, 4), u32t(8, 4))
                .expect_err("a doubled pitch is not this row");
            assert!(format!("{why}").contains("token pitch"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn topk_refuses_a_zero_key_stride() {
            let probe = Probe::default();
            let pool = index_pool();
            let why = topk(
                &probe,
                bf16(1, 1, HEADS * DIM),
                Some(bf16(2, 1, HEADS)),
                &pool,
                i32t(9, 1, 1),
                i32t(10, 1, 1),
                f32t(11, 1, 8192),
                HEADS,
                DIM,
                TOPK,
                0,
                i32t(12, 1, TOPK),
            )
            .expect_err("zero is not a key stride");
            assert!(format!("{why}").contains("key stride"), "{why}");
            assert!(probe.fires().is_empty());
        }

        fn topk_refuses_the_three_shapes_its_cuda_twin_refuses() {
            let probe = Probe::default();
            let pool = index_pool();
            let bad_q = topk(
                &probe,
                bf16(1, 1, HEADS * DIM + 8),
                Some(bf16(2, 1, HEADS)),
                &pool,
                i32t(9, 1, 1),
                i32t(10, 1, 1),
                f32t(11, 1, 8192),
                HEADS,
                DIM,
                TOPK,
                1,
                i32t(12, 1, TOPK),
            )
            .expect_err("the query does not divide");
            assert!(format!("{bad_q}").contains("does not divide"), "{bad_q}");

            let bad_w = topk(
                &probe,
                bf16(1, 1, HEADS * DIM),
                Some(bf16(2, 1, HEADS - 1)),
                &pool,
                i32t(9, 1, 1),
                i32t(10, 1, 1),
                f32t(11, 1, 8192),
                HEADS,
                DIM,
                TOPK,
                1,
                i32t(12, 1, TOPK),
            )
            .expect_err("the weights are not one per head");
            assert!(
                format!("{bad_w}").contains("one per stated head"),
                "{bad_w}"
            );

            let bad_sel = topk(
                &probe,
                bf16(1, 1, HEADS * DIM),
                Some(bf16(2, 1, HEADS)),
                &pool,
                i32t(9, 1, 1),
                i32t(10, 1, 1),
                f32t(11, 1, 8192),
                HEADS,
                DIM,
                TOPK,
                1,
                i32t(12, 1, TOPK - 1),
            )
            .expect_err("the selection is not the budget");
            assert!(
                format!("{bad_sel}").contains("budget it stated"),
                "{bad_sel}"
            );

            assert!(probe.fires().is_empty());
        }

        fn topk_refuses_a_score_slab_shorter_than_the_launch() {
            let probe = Probe::default();
            let pool = index_pool();
            let why = topk(
                &probe,
                bf16(1, 8, HEADS * DIM),
                Some(bf16(2, 8, HEADS)),
                &pool,
                i32t(9, 8, 1),
                i32t(10, 8, 1),
                f32t(11, 4, 8192),
                HEADS,
                DIM,
                TOPK,
                1,
                i32t(12, 8, TOPK),
            )
            .expect_err("four slab rows do not seat eight query rows");
            assert!(format!("{why}").contains("seats 4 rows"), "{why}");
            assert!(probe.fires().is_empty());
        }
    }
}

pub mod pool {
    use dtype::Dtype;

    use crate::kernels_metal::encode::{
        Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated,
    };
    use crate::kernels_metal::error::Error;
    use crate::kernels_metal::tensor::{KvPool, RaggedTensor, Tensor};

    const FILE: &str = "attn/pool.metal";

    const META_BLOCK: u32 = 128;

    /// A compressor's state for the kv row its gather keys by: a projection
    /// plane and a score plane, a token a cell, paged as that row is (its
    /// page table, its page size), each plane bound at its rows of page 0
    /// and `page_stride` bytes a page.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PoolState {
        pub kv: Tensor,
        pub score: Tensor,
        pub page_stride: [u64; 2],
    }

    impl PoolState {
        /// Two slabs of their own, each a run of `page_size`-token pages.
        #[must_use]
        pub fn dense(kv: Tensor, score: Tensor, page_size: i32) -> PoolState {
            PoolState {
                kv,
                score,
                page_stride: [
                    KvPool::dense_page_stride(kv, page_size, 0),
                    KvPool::dense_page_stride(score, page_size, 0),
                ],
            }
        }
    }

    /// The pool's width a position: `row` itself, or a compact pool's
    /// `row / div` (`div` positions to an entry, whole within a page).
    pub(crate) fn pitch(op: &'static str, pool: &KvPool, row: u32) -> Result<i32, Error> {
        let pitch = pool.seq_stride;
        let row = u64::from(row);
        let div = row.checked_div(pitch).unwrap_or(0);
        if pitch == 0
            || row % pitch != 0
            || div == 0
            || pool.page_size <= 0
            || u64::from(pool.page_size.unsigned_abs()) % div != 0
        {
            return Err(refuse(
                op,
                format!(
                    "the pool's token pitch {pitch} does not pack the {row}-wide entry at {} a page",
                    pool.page_size
                ),
            ));
        }
        stated(op, u32::try_from(pitch).unwrap_or(u32::MAX))
    }

    /// Each row's replay floor into `floors` (i32 a row): with `mark` the
    /// position past its lane's last row, written to the lane's state too;
    /// without, the floor the lane's state holds (`attn.replay_floor`).
    pub fn replay_floor(
        ctx: &Ctx<'_>,
        positions: RaggedTensor,
        state: &crate::kernels_metal::tensor::RecurrentPool,
        mark: bool,
        floors: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.replay_floor";
        debug_assert_eq!(
            positions.data.dtype,
            Dtype::I32,
            "`{OP}` reads i32 positions"
        );
        debug_assert_eq!(floors.dtype, Dtype::I32, "`{OP}` lands i32 floors");
        let rows = positions.data.rows.min(floors.rows);
        if rows == 0 {
            return Ok(());
        }
        let lanes = positions.indptr.rows.saturating_sub(1);
        let threads = if mark { lanes } else { rows };
        if threads == 0 {
            return Ok(());
        }
        ctx.fire(
            Fire::at(FILE, "replay_floor").apply(Grid::of(
                [threads.div_ceil(META_BLOCK) * META_BLOCK, 1, 1],
                [META_BLOCK, 1, 1],
            )),
            &[
                positions.data.arg(),
                state.state.arg_mut(),
                state.slots.arg(),
                positions.indptr.arg(),
                floors.arg_mut(),
                stated(OP, state.state.width)?.arg(),
                stated(OP, rows)?.arg(),
                stated(OP, lanes)?.arg(),
                i32::from(mark).arg(),
                state.segments.arg(),
            ],
        )
    }

    const ATTN_BLOCK: u32 = 128;
    /// `pool_lse_selected_paged`'s threadgroup (`POOL_SELECTED_BLOCK`).
    const SELECTED_BLOCK: u32 = 256;

    const POOL_HEAD_MAX: u32 = 512;

    const fn compressor_coff(ratio: u32) -> i32 {
        if ratio == 4 { 2 } else { 1 }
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

    #[allow(clippy::too_many_arguments)]
    pub fn boundary_decode(
        ctx: &Ctx<'_>,
        positions: Tensor,
        request_of_token: Tensor,
        row_valid: Tensor,
        ratio: u32,
        boundary_pos: Tensor,
        boundary_req: Tensor,
        boundary_rope: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_boundary";
        boundary_tables(OP, &boundary_pos, &boundary_req);
        boundary_rope_table(OP, &boundary_pos, &boundary_rope);
        let n = stated(OP, nonzero(OP, "rows", boundary_pos.rows)?)?;
        let ratio = stated(OP, nonzero(OP, "the pooling ratio", ratio)?)?;
        ctx.fire(
            Fire::at(FILE, "pool_boundary_decode")
                .apply(Grid::of([boundary_pos.rows, 1, 1], [META_BLOCK, 1, 1])),
            &[
                positions.arg(),
                boundary_pos.arg_mut(),
                boundary_req.arg_mut(),
                boundary_rope.arg_mut(),
                n.arg(),
                ratio.arg(),
                row_valid.arg(),
                request_of_token.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn boundary_prefill(
        ctx: &Ctx<'_>,
        positions: RaggedTensor,
        request_of_token: Tensor,
        row_valid: Tensor,
        ratio: u32,
        boundary_pos: Tensor,
        boundary_req: Tensor,
        boundary_rope: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_boundary";
        boundary_tables(OP, &boundary_pos, &boundary_req);
        boundary_rope_table(OP, &boundary_pos, &boundary_rope);
        let n = stated(OP, nonzero(OP, "rows", boundary_pos.rows)?)?;
        let ratio = stated(OP, nonzero(OP, "the pooling ratio", ratio)?)?;
        ctx.fire(
            Fire::at(FILE, "pool_boundary_prefill")
                .apply(Grid::of([boundary_pos.rows, 1, 1], [META_BLOCK, 1, 1])),
            &[
                positions.data.arg(),
                boundary_pos.arg_mut(),
                boundary_req.arg_mut(),
                boundary_rope.arg_mut(),
                n.arg(),
                ratio.arg(),
                row_valid.arg(),
                request_of_token.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn state_write(
        ctx: &Ctx<'_>,
        kv: Tensor,
        score: Tensor,
        pages: &KvPool,
        write_page: Tensor,
        write_offset: Tensor,
        head_dim: u32,
        ratio: u32,
        state: PoolState,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_state_write";
        let (state_kv, state_score) = (state.kv, state.score);
        let entry = dtype_dispatch!(OP, kv.dtype, { Bf16 => "pool_state_write_bfloat16" });
        debug_assert_eq!(
            score.dtype, kv.dtype,
            "`{OP}` writes both projections in one element"
        );
        debug_assert!(
            state_kv.dtype == kv.dtype && state_score.dtype == kv.dtype,
            "`{OP}` lands the state plane in the projections' own element"
        );
        debug_assert!(
            write_page.dtype == Dtype::U32 && write_offset.dtype == Dtype::U32,
            "the write tables are u32: one destination page and one in-page slot per row"
        );
        if pages.page_size <= 0 {
            return Err(refuse(OP, "the source pool's page size is zero"));
        }
        let head_dim = nonzero(OP, "the head width this compressor states", head_dim)?;
        let ratio = nonzero(OP, "the pooling ratio", ratio)?;
        let width = nonzero(OP, "the compressor's row width", kv.width)?;
        if (width != head_dim && width != 2 * head_dim) || score.width != width {
            return Err(refuse(
                OP,
                format!(
                    "a ratio-{ratio} compressor projects head width {head_dim} or twice \
                     it; the pair handed over is {} and {}",
                    kv.width, score.width
                ),
            ));
        }
        let coff = width / head_dim;
        debug_assert_eq!(
            score.rows, kv.rows,
            "the two projections are one row per token row"
        );
        let pitch = state_kv.width;
        if state_score.width != pitch {
            return Err(refuse(
                OP,
                format!(
                    "`state_kv` is {pitch} wide and `state_score` is {} — the two state \
                     slabs are one plane laid at one pitch",
                    state_score.width
                ),
            ));
        }
        if pitch < width {
            return Err(refuse(
                OP,
                format!(
                    "the state slabs are {pitch} wide and this compressor writes coff \
                     {coff} x head width {head_dim} = {width} columns of every row"
                ),
            ));
        }
        let rows = nonzero(OP, "rows", kv.rows)?;
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([width, rows, 1], [width.min(256), 1, 1])),
            &[
                kv.arg(),
                score.arg(),
                state_kv.arg_mut(),
                state_score.arg_mut(),
                write_page.arg(),
                write_offset.arg(),
                stated(OP, width)?.arg(),
                pages.page_size.arg(),
                stated(OP, pitch)?.arg(),
                // The compressor's two planes page with the row they key by.
                state.page_stride[0].arg(),
                state.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather(
        ctx: &Ctx<'_>,
        boundary_pos: Tensor,
        boundary_req: Tensor,
        pages: &KvPool,
        head_dim: u32,
        ratio: u32,
        state: PoolState,
        ape: Option<Tensor>,
        entries: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_gather";
        let (state_kv, state_score) = (state.kv, state.score);
        let entry = dtype_dispatch!(OP, entries.dtype, { Bf16 => "pool_gather_paged_bfloat16" });
        boundary_tables(OP, &boundary_pos, &boundary_req);
        debug_assert_eq!(
            state_kv.dtype, entries.dtype,
            "`{OP}` pools the state plane into an entry of its own element"
        );
        debug_assert_eq!(
            state_score.dtype, entries.dtype,
            "`{OP}` reads the gate logits in the state plane's element"
        );
        if pages.page_size <= 0 {
            return Err(refuse(OP, "the pooled space's page size is zero"));
        }
        let head_dim = nonzero(OP, "the head width this gather states", head_dim)?;
        if head_dim != entries.width {
            return Err(refuse(
                OP,
                format!(
                    "the stated head width {head_dim} is not the {}-wide entry it sized",
                    entries.width
                ),
            ));
        }
        if head_dim > POOL_HEAD_MAX {
            return Err(refuse(
                OP,
                format!(
                    "the head width {head_dim} is above the {POOL_HEAD_MAX} this pool \
                     launches as one threadgroup"
                ),
            ));
        }
        let rows = nonzero(OP, "rows", boundary_pos.rows)?;
        let ratio = nonzero(OP, "the pooling ratio", ratio)?;
        let coff = match ape {
            None => compressor_coff(ratio),
            Some(ape) if ape.width == head_dim => 1,
            Some(ape) if ape.width == 2 * head_dim => 2,
            Some(ape) => {
                return Err(refuse(
                    OP,
                    format!(
                        "an ape {} wide is neither one head width ({head_dim}) nor two",
                        ape.width
                    ),
                ));
            }
        };
        let width = head_dim.saturating_mul(coff.unsigned_abs());
        let pitch = state_kv.width;
        if state_score.width != pitch {
            return Err(refuse(
                OP,
                format!(
                    "`state_kv` is {pitch} wide and `state_score` is {} — the two state \
                     slabs are one plane laid at one pitch",
                    state_score.width
                ),
            ));
        }
        if pitch < width {
            return Err(refuse(
                OP,
                format!(
                    "the state slabs are {pitch} wide and this gather reads coff {coff} x \
                     head width {head_dim} = {width} columns of every row"
                ),
            ));
        }
        if let Some(ape) = ape {
            if ape.dtype != Dtype::F32 {
                return Err(refuse(OP, "the absolute-position plane is read as f32"));
            }
            if ape.width != width || ape.rows != ratio {
                return Err(refuse(
                    OP,
                    format!(
                        "the absolute-position plane is {} x {} and this gather reads it at \
                         [ratio {ratio}, {width}]",
                        ape.rows, ape.width
                    ),
                ));
            }
        }
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([head_dim, rows, 1], [head_dim, 1, 1])),
            &[
                state_kv.arg(),
                state_score.arg(),
                ape.unwrap_or(state_score).arg(),
                boundary_pos.arg(),
                boundary_req.arg(),
                pages.page_indices.arg(),
                pages.page_indptr.arg(),
                entries.arg_mut(),
                stated(OP, head_dim)?.arg(),
                stated(OP, ratio)?.arg(),
                coff.arg(),
                pages.page_size.arg(),
                i32::from(ape.is_some()).arg(),
                stated(OP, pitch)?.arg(),
                // The compressor's two planes page with the row they key by.
                state.page_stride[0].arg(),
                state.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append(
        ctx: &Ctx<'_>,
        entries: Tensor,
        boundary_pos: Tensor,
        boundary_req: Tensor,
        pool: &KvPool,
        write_page: Tensor,
        write_offset: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_kv_append";
        let _ = (write_page, write_offset);
        let entry = dtype_dispatch!(OP, entries.dtype, { Bf16 => "pool_store_entries_bfloat16" });
        boundary_tables(OP, &boundary_pos, &boundary_req);
        if pool.page_size <= 0 {
            return Err(refuse(OP, "the compressed cache page size is zero"));
        }
        let head_dim = nonzero(OP, "the pooled entry's width", entries.width)?;
        if head_dim > POOL_HEAD_MAX {
            return Err(refuse(
                OP,
                format!(
                    "the pooled entry width {head_dim} is above the {POOL_HEAD_MAX} this store launches as one threadgroup"
                ),
            ));
        }
        let rows = nonzero(OP, "rows", entries.rows)?;
        ctx.fire(
            Fire::at(FILE, entry).apply(Grid::of([head_dim, rows, 1], [head_dim, 1, 1])),
            &[
                entries.arg(),
                pool.keys.arg_mut(),
                boundary_pos.arg(),
                boundary_req.arg(),
                pool.page_indices.arg(),
                pool.page_indptr.arg(),
                stated(OP, head_dim)?.arg(),
                pool.page_size.arg(),
                pitch(OP, pool, head_dim)?.arg(),
                pool.page_stride[0].arg(),
                pool.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_lse(
        ctx: &Ctx<'_>,
        q: Tensor,
        positions: Tensor,
        request_of_token: Tensor,
        entries: &KvPool,
        ratio: u32,
        heads: u32,
        head_dim: u32,
        sm_scale: f32,
        o: Tensor,
        lse: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_lse";
        dtype_dispatch!(OP, q.dtype, { Bf16 => () });
        debug_assert_eq!(
            lse.dtype,
            Dtype::F32,
            "`{OP}` lands an f32 log-sum-exp plane"
        );
        debug_assert_eq!(
            request_of_token.dtype,
            Dtype::I32,
            "`{OP}` reads an i32 owning request per token"
        );
        if entries.page_size <= 0 {
            return Err(refuse(OP, "the compressed cache page size is zero"));
        }
        let num_q_heads = nonzero(OP, "heads", heads)?;
        let head_dim = nonzero(OP, "the head width", head_dim)?;
        if head_dim > POOL_HEAD_MAX {
            return Err(refuse(
                OP,
                format!(
                    "the head width {head_dim} is above the {POOL_HEAD_MAX} this flash reader tiles in threadgroup memory"
                ),
            ));
        }
        let rows = nonzero(OP, "rows", o.rows)?;
        let ratio = stated(OP, nonzero(OP, "the pooling ratio", ratio)?)?;
        ctx.fire(
            Fire::at(FILE, "pool_lse_paged").apply(Grid::of(
                [ATTN_BLOCK, rows, num_q_heads],
                [ATTN_BLOCK, 1, 1],
            )),
            &[
                q.arg(),
                entries.keys.arg(),
                o.arg_mut(),
                lse.arg_mut(),
                positions.arg(),
                entries.page_indices.arg(),
                entries.page_indptr.arg(),
                request_of_token.arg(),
                stated(OP, num_q_heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                ratio.arg(),
                entries.page_size.arg(),
                sm_scale.arg(),
                pitch(OP, entries, head_dim)?.arg(),
                entries.page_stride[0].arg(),
                entries.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_lse_selected(
        ctx: &Ctx<'_>,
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
        o: Tensor,
        lse: Tensor,
    ) -> Result<(), Error> {
        const OP: &str = "attn.pool_lse";
        dtype_dispatch!(OP, q.dtype, { Bf16 => () });
        debug_assert_eq!(
            lse.dtype,
            Dtype::F32,
            "`{OP}` lands an f32 log-sum-exp plane"
        );
        debug_assert_eq!(
            selection.dtype,
            Dtype::I32,
            "`{OP}` walks the i32 compressed-row ids `attn.index_topk` published"
        );
        debug_assert_eq!(
            request_of_token.dtype,
            Dtype::I32,
            "`{OP}` reads an i32 owning request per token"
        );
        if entries.page_size <= 0 {
            return Err(refuse(OP, "the compressed cache page size is zero"));
        }
        let num_q_heads = nonzero(OP, "heads", heads)?;
        let head_dim = nonzero(OP, "the head width", head_dim)?;
        if head_dim > POOL_HEAD_MAX {
            return Err(refuse(
                OP,
                format!(
                    "the head width {head_dim} is above the {POOL_HEAD_MAX} this flash reader tiles in threadgroup memory"
                ),
            ));
        }
        let rows = nonzero(OP, "rows", o.rows)?;
        let ratio = nonzero(OP, "the pooling ratio", ratio)?;
        let top_k = nonzero(OP, "the selection budget this reader states", top_k)?;
        if selection.width != top_k {
            return Err(refuse(
                OP,
                format!(
                    "the selection is {} wide and this reader walks the {top_k} ids it states",
                    selection.width
                ),
            ));
        }
        if selection.rows < rows {
            return Err(refuse(
                OP,
                format!(
                    "the selection seats {} rows and this reader launches {rows}",
                    selection.rows
                ),
            ));
        }
        ctx.fire(
            Fire::at(FILE, "pool_lse_selected_paged").apply(Grid::of(
                [SELECTED_BLOCK, rows, num_q_heads],
                [SELECTED_BLOCK, 1, 1],
            )),
            &[
                q.arg(),
                entries.keys.arg(),
                selection.arg(),
                o.arg_mut(),
                lse.arg_mut(),
                positions.arg(),
                entries.page_indices.arg(),
                entries.page_indptr.arg(),
                request_of_token.arg(),
                stated(OP, num_q_heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                stated(OP, ratio)?.arg(),
                stated(OP, top_k)?.arg(),
                entries.page_size.arg(),
                sm_scale.arg(),
                pitch(OP, entries, head_dim)?.arg(),
                entries.page_stride[0].arg(),
                entries.page_stride[1].arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
                crate::kernels_metal::tensor::PLANE_AT_BINDING.arg(),
            ],
        )
    }
}

/// DeepSeek's window attention with its sinks (`attn.window_sink`): each row
/// reads the `window` keys of its lane ending at `positions` (a DSpark
/// block's rows each the window ending at its block's last key, whatever its
/// own position), each head's sink in the denominator. The paged decode's
/// read, its sink folded in, no mask.
#[allow(clippy::too_many_arguments)]
pub fn window_sink(
    ctx: &Ctx<'_>,
    q: Tensor,
    positions: Tensor,
    request_of_token: Tensor,
    pool: &KvPool,
    sink: Tensor,
    window: u32,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.window_sink";
    dtype_dispatch!(OP, q.dtype, { Bf16 => () });
    if pool.keys.dtype != Dtype::Bf16 || q8::enabled(pool, head_dim) {
        return Err(refuse(OP, "a DSpark window reads a bf16 kv pool"));
    }
    if head_dim != 512 {
        return Err(refuse(
            OP,
            format!("a DSpark window is read at head_dim 512, not {head_dim}"),
        ));
    }
    let entry = match sink.dtype {
        Dtype::F32 => "sdpa_paged_window_sink_bfloat16_f32_d_512",
        Dtype::Bf16 => "sdpa_paged_window_sink_bfloat16_d_512",
        other => {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: other,
            });
        }
    };
    let shape = Paged::of(OP, q, pool, Some(window), Front::Causal, head_dim)?;
    if sink.rows.saturating_mul(sink.width) != shape.q_heads {
        return Err(refuse(OP, "a window's sinks are one a query head"));
    }
    let mut args = vec![
        q.arg(),
        pool.keys.arg(),
        pool.values.arg(),
        o.arg_mut(),
        stated(OP, shape.gqa)?.arg(),
        positions.arg(),
        request_of_token.arg(),
        pool.page_indices.arg(),
        pool.page_indptr.arg(),
        pool.page_size.arg(),
        stated(OP, shape.kv_heads)?.arg(),
        sm_scale.arg(),
        shape.window.arg(),
        sink.arg(),
    ];
    args.extend(pool.page_args());
    ctx.fire(
        Fire::at(FILE, entry)
            .page_strides(pool.page_stride)
            .apply(Grid::of(
                vector_grid(OP, shape.q_heads, shape.rows)?,
                [SDPA_THREADS, 1, 1],
            )),
        &args,
    )
}

/// Each row's lane's last key position in `pool` (`attn.kv_ends`): its kv
/// extent less one, `last_page_lens` its lanes' last pages' depths; -1 for a
/// row of no lane.
pub fn kv_ends(
    ctx: &Ctx<'_>,
    request_of_token: Tensor,
    pool: &KvPool,
    last_page_lens: poem_exec::fire::reach::ByFireLane<Tensor>,
    ends: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.kv_ends";
    let rows = ends.rows.min(request_of_token.rows);
    if rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at("attn/kv_write.metal", "attn_kv_ends")
            .apply(Grid::of([rows.div_ceil(64) * 64, 1, 1], [64, 1, 1])),
        &[
            request_of_token.arg(),
            pool.page_indptr.arg(),
            last_page_lens.get().arg(),
            pool.page_size.arg(),
            ends.arg_mut(),
            stated(OP, rows)?.arg(),
        ],
    )
}
