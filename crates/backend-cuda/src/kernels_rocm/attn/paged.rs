//! Attn over the paged KV cache on AMD: the launches of
//! `kernels/attn/paged.hip`, fed by the work list a decode or prefill plan
//! staged. A split plan writes f32 partials per kv chunk, and
//! [`merge`] folds them into the output rows.

use crate::kernels_cuda::attn::kv;
use crate::kernels_cuda::attn::plan::{DecodePlan, PrefillPlan};
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{ArgValue, Ctx, Fire, Launch, kernel, refuse};
use crate::kernels_cuda::tensor::{KvPool, RaggedTensor, Tensor};

pub const FILE: &str = "attn/paged.hip";

/// The prefill kernel's query tile: 64 packed (token, head) rows a block.
/// The prefill scheduler cuts its work list at this tile.
pub const PREFILL_TILE_Q: u32 = 128;

const LDS_BYTES: u32 = 64 * 1024;

/// `pie::attn::Paged`, field for field.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Args {
    q: u64,
    k: u64,
    v: u64,
    page_indices: u64,
    page_indptr: u64,
    last_page_len: u64,
    q_indptr: u64,
    o_indptr: u64,
    request_indices: u64,
    qo_tile_indices: u64,
    kv_tile_indices: u64,
    kv_chunk_size: u64,
    block_valid: u64,
    /// A captured prefill grid's live work items, staged each fire (null: all).
    block_live: u64,
    o: u64,
    lse: u64,
    num_qo_heads: i32,
    num_kv_heads: i32,
    page_size: i32,
    q_stride_n: i32,
    q_stride_h: i32,
    window_left: i32,
    scale_log2: f32,
    partition: i32,
    rel_bias: u64,
    rel_extent: i32,
    rel_log_floor: i32,
    rel_log_alpha: f32,
    rel_pad: i32,
    /// Elements from a page's rows to the next page's, keys and values alike.
    stride_page: i64,
}

const _: () = assert!(core::mem::size_of::<Args>() == 192);

/// A learned relative-position bias and Inkling's logit growth, as the
/// matrix-core walks read it: `bias` f32 `[rows, heads · extent]`.
#[derive(Clone, Copy, Debug)]
pub struct Rel {
    pub bias: u64,
    pub extent: i32,
    pub log_floor: i32,
    pub log_alpha: f32,
}

impl Args {
    fn rel(&mut self, rel: Option<Rel>) {
        if let Some(rel) = rel {
            self.rel_bias = rel.bias;
            self.rel_extent = rel.extent;
            self.rel_log_floor = rel.log_floor;
            self.rel_log_alpha = rel.log_alpha;
        }
    }
}

/// Whether the matrix-core decode (and, at these widths, the tiled prefill)
/// takes a relative bias at this group and head width.
#[must_use]
pub fn rel_walks(group: u32, head_dim: u32) -> bool {
    group <= 16 && matches!(head_dim, 128 | 256)
}

const fn at(base: u64, offset: Option<u32>) -> u64 {
    match offset {
        Some(off) => base + off as u64,
        None => 0,
    }
}

/// The scores' scale in the log2 domain, with an e4m3 pool's unit folded
/// in (its keys read as half their value: `attn/kv.hip`'s `kE4m3Unit`).
fn scale_log2(sm_scale: f32, head_dim: u32, pool: &KvPool) -> f32 {
    let scale = if sm_scale > 0.0 {
        sm_scale
    } else {
        1.0 / (head_dim as f32).sqrt()
    };
    let unit = if kv::native_e4m3(pool) { 2.0 } else { 1.0 };
    scale * unit * core::f32::consts::LOG2_E
}

fn head_dim_built(op: &'static str, head_dim: u32) -> Result<(), Error> {
    if matches!(head_dim, 64 | 128 | 256 | 512) {
        return Ok(());
    }
    Err(refuse(
        op,
        format!(
            "no paged attention is built at head width {head_dim}; it is built at 64/128/256/512"
        ),
    ))
}

fn pool_args(
    op: &'static str,
    q: RaggedTensor,
    pool: &KvPool,
    num_qo_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
) -> Result<Args, Error> {
    if !kv::native_bf16(pool) && !kv::native_e4m3(pool) {
        return Err(refuse(op, "the paged attention reads bf16 or e4m3 pages"));
    }
    Ok(Args {
        q: q.data.ptr,
        k: pool.keys.ptr,
        v: pool.values.ptr,
        page_indices: pool.page_indices.ptr,
        page_indptr: pool.page_indptr.ptr,
        last_page_len: pool.last_page_lens.ptr,
        q_indptr: q.indptr.ptr,
        num_qo_heads: num_qo_heads as i32,
        num_kv_heads: num_kv_heads as i32,
        page_size: pool.page_size,
        q_stride_n: (num_qo_heads * head_dim) as i32,
        q_stride_h: head_dim as i32,
        stride_page: kv::shared_page_elems(op, pool)?,
        ..Args::default()
    })
}

/// The partials a split plan wrote, and where they fold to.
struct Partials {
    parts: u64,
    part_lse: u64,
    indptr: u64,
    o: u64,
    lse: u64,
    max_rows: u32,
    rows_ptr: u64,
    heads: u32,
    head_dim: u32,
}

/// Wavefronts per decode block: as many as four whose partial states, with
/// the query, fit in LDS.
fn decode_waves(group: u32, head_dim: u32) -> u32 {
    [4u32, 2, 1]
        .into_iter()
        .find(|w| (w + 1) * group * head_dim * 4 + 2 * w * group * 4 <= LDS_BYTES)
        .unwrap_or(1)
}

/// Whether the matrix-core decode weighs values on the matrix core too (`PVM`).
#[must_use]
pub const fn mfma_pvm(group: u32, head_dim: u32) -> bool {
    32 * group > head_dim || 8 * group + head_dim / 4 >= 128
}

/// Shared-memory bytes required by vector `paged_decode`.
#[must_use]
const fn decode_vec_lds_bytes(group: u32, head_dim: u32, waves: u32) -> u64 {
    (group as u64 * head_dim as u64 * (1 + waves as u64) + 2 * waves as u64 * group as u64) * 4
}

fn decode_mfma_entry(
    head_dim: u32,
    group: u32,
    hnd_layout: bool,
    waves: u32,
    pvm: bool,
    fp8: bool,
    masked: bool,
) -> String {
    let hnd = if hnd_layout { "true" } else { "false" };
    format!(
        "::pie::attn::paged_decode_mfma<{head_dim}, {group}, {hnd}, {waves}, true, {pvm}, {fp8}, {masked}>"
    )
}

fn decode_vec_entry(
    head_dim: u32,
    group: u32,
    waves: u32,
    hnd_layout: bool,
    fp8: bool,
    masked: bool,
) -> String {
    let hnd = if hnd_layout { "true" } else { "false" };
    format!("::pie::attn::paged_decode<{head_dim}, {group}, {waves}, {hnd}, {fp8}, {masked}>")
}

fn merge_entry(head_dim: u32) -> String {
    format!("::pie::attn::merge_partials<{head_dim}>")
}

/// A built-in `attn/paged.hip` instantiation resolved ahead of serving.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PagedKernel {
    pub entry: String,
}

impl PagedKernel {
    pub fn load(&self) -> Result<(), Error> {
        kernel(FILE, &self.entry).load()
    }
}

/// All built-in decode and merge instantiations reachable for a trace's
/// `Attn::Paged` geometry across every runtime work-item count (`waves` = 4
/// and 8 where both are reachable, plus `merge_partials` for split-KV fires).
#[must_use]
pub fn preload_decode_entries(
    head_dim: u32,
    group: u32,
    hnd_layout: bool,
    fp8: bool,
    masked: bool,
) -> Vec<PagedKernel> {
    if !matches!(head_dim, 64 | 128 | 256 | 512) || group == 0 {
        return Vec::new();
    }
    let mut entries = Vec::new();
    if group <= 16 && head_dim.is_multiple_of(32) {
        let pvm = mfma_pvm(group, head_dim);
        let waves_choices: &[u32] = if pvm && head_dim > 128 { &[4] } else { &[4, 8] };
        for &waves in waves_choices {
            entries.push(PagedKernel {
                entry: decode_mfma_entry(head_dim, group, hnd_layout, waves, pvm, fp8, masked),
            });
        }
    } else {
        let waves = decode_waves(group, head_dim);
        if decode_vec_lds_bytes(group, head_dim, waves) <= 65_536 {
            entries.push(PagedKernel {
                entry: decode_vec_entry(head_dim, group, waves, hnd_layout, fp8, masked),
            });
        }
    }
    entries.push(PagedKernel {
        entry: merge_entry(head_dim),
    });
    entries
}

/// Built-in prefill and merge instantiations reachable for a trace's
/// `Attn::Paged` geometry.
#[must_use]
pub fn preload_prefill_entries(
    head_dim: u32,
    hnd_layout: bool,
    causal: bool,
    fp8: bool,
    masked: bool,
    selected: bool,
    has_rel: bool,
) -> Vec<PagedKernel> {
    if !matches!(head_dim, 64 | 128 | 256 | 512) {
        return Vec::new();
    }
    let hnd = if hnd_layout { "true" } else { "false" };
    let causal_str = if causal { "true" } else { "false" };
    let mut entries = Vec::new();
    if selected {
        if matches!(head_dim, 128 | 256) && causal && !fp8 {
            entries.push(PagedKernel {
                entry: format!("::pie::attn::paged_prefill_selected<{head_dim}, {hnd}>"),
            });
            entries.push(PagedKernel {
                entry: merge_entry(head_dim),
            });
        }
        return entries;
    }
    if masked {
        if !fp8 && !has_rel {
            if matches!(head_dim, 128 | 256) {
                if causal {
                    entries.push(PagedKernel {
                        entry: format!("::pie::attn::paged_prefill_unmasked_of<{head_dim}, {hnd}>"),
                    });
                }
                entries.push(PagedKernel {
                    entry: format!(
                        "::pie::attn::paged_prefill_masked<{head_dim}, {hnd}, {causal_str}>"
                    ),
                });
            } else {
                entries.push(PagedKernel {
                    entry: format!("::pie::attn::paged_prefill_wide_masked<{head_dim}, {hnd}>"),
                });
            }
            entries.push(PagedKernel {
                entry: merge_entry(head_dim),
            });
        }
        return entries;
    }
    let family = if matches!(head_dim, 128 | 256) {
        "paged_prefill"
    } else {
        "paged_prefill_wide"
    };
    entries.push(PagedKernel {
        entry: format!("::pie::attn::{family}<{head_dim}, {hnd}, {causal_str}, {fp8}>"),
    });
    entries.push(PagedKernel {
        entry: merge_entry(head_dim),
    });
    entries
}

/// The grid a decode plan may fill without splitting the kv: a few blocks
/// per CU, over the kv heads each request launches.
#[must_use]
pub fn decode_max_grid_size(num_kv_heads: u32, num_cus: u32) -> u32 {
    const BLOCKS_PER_CU: u32 = 4;
    (num_cus.max(1) * BLOCKS_PER_CU / num_kv_heads.max(1)).max(1)
}

/// `pie::attn::DecodeMask`, field for field: a fire's per-lane masks as a
/// decode reads them (a lane's boundary word and its plane of bits).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeMask {
    /// The packed bits, request r's plane from byte `indptr[r]`.
    pub bits: u64,
    /// i64 byte offsets, a request each.
    pub indptr: u64,
    /// u32 words, a request each: its boundary (bit 31 the wide bit).
    pub origin: u64,
}

const _: () = assert!(core::mem::size_of::<DecodeMask>() == 24);

#[allow(clippy::too_many_arguments)]
pub fn decode(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    plan: &DecodePlan,
    pool: &KvPool,
    window_left: i32,
    sm_scale: f32,
    o: &Tensor,
    lse: u64,
    rel: Option<Rel>,
    mask: Option<DecodeMask>,
) -> Result<(), Error> {
    let shape = &plan.shape;
    head_dim_built(op, shape.head_dim)?;
    let group = shape.group_size();
    if rel.is_some() && !rel_walks(group, shape.head_dim) {
        return Err(refuse(
            op,
            "a relative bias rides the matrix-core decode only",
        ));
    }
    let info = &plan.info;
    let int = plan.workspace.int_ptr;
    let float = plan.workspace.float_ptr;
    let mut args = pool_args(
        op,
        q,
        pool,
        shape.num_q_heads,
        shape.num_kv_heads,
        shape.head_dim,
    )?;
    args.request_indices = at(int, info.request_indices_offset);
    args.kv_tile_indices = at(int, info.kv_tile_indices_offset);
    args.kv_chunk_size = at(int, info.kv_chunk_size_ptr_offset);
    args.window_left = window_left;
    args.scale_log2 = scale_log2(sm_scale, shape.head_dim, pool);
    args.partition = i32::from(info.split_kv);
    args.rel(rel);
    let split = info.split_kv.then(|| Partials {
        parts: at(float, info.v_offset),
        part_lse: at(float, info.s_offset),
        indptr: at(int, info.o_indptr_offset),
        o: o.ptr,
        lse,
        max_rows: shape.num_requests,
        rows_ptr: at(int, info.live_requests_offset),
        heads: shape.num_q_heads,
        head_dim: shape.head_dim,
    });
    // The blocks past the live work items exit on the staged mask.
    args.block_valid = at(int, info.block_valid_mask_offset);
    match &split {
        Some(parts) => {
            args.o = parts.parts;
            args.lse = parts.part_lse;
        }
        None => {
            args.o = o.ptr;
            args.lse = lse;
        }
    }
    let fp8 = kv::native_e4m3(pool);
    // The matrix-core decode takes a group within one 16-column tile; a
    // wider group takes the vector decode.
    let blocks = (info.padded_batch_size as u32).saturating_mul(shape.num_kv_heads);
    let (entry, threads) = if group <= 16 && shape.head_dim.is_multiple_of(32) {
        // The values are weighed on the matrix core too (`PVM`) where a
        // lane's vector form would cost more: its G·8 accumulators past the
        // key row's D/32 raws and a round's value reads (D/8 VGPRs each),
        // 32·G > D, where its G·D/8 FMAs a lane a round exceed the D/16
        // MFMAs. At the boundary (32·G = D) the two tie and the keys decide
        // (on an MI300X, D=128 at G=4 over 64 lanes: PVM 15-25% slower
        // under 128 keys, 4-8% faster past 512), so the vector form keeps
        // it; past it PVM wins at every length (D=64: 20-61% from G=4;
        // D=128: 18-30% at G=8). And wherever the vector form's registers
        // reach half a lane's 256, 8·G + D/4 >= 128, past which it spills
        // into scratch (every 512-wide head, D=256 at G=8, 128 or 64 at
        // G=16): there the matrix core's accumulator tiles sit in the
        // AGPRs, the round's value rows staged in LDS a column half at a
        // time past 256-wide heads.
        let pvm = mfma_pvm(group, shape.head_dim);
        // Eight wavefronts, or four (three or four blocks a CU, not one)
        // once the grid is two blocks a CU; four where the staged rows are
        // 256 columns wide.
        let waves = if blocks >= 2 * plan.device.num_sm || (pvm && shape.head_dim > 128) {
            4
        } else {
            8
        };
        (
            decode_mfma_entry(
                shape.head_dim,
                group,
                shape.hnd_layout,
                waves,
                pvm,
                fp8,
                mask.is_some(),
            ),
            64 * waves,
        )
    } else {
        let waves = decode_waves(group, shape.head_dim);
        // `paged_decode` declares `__shared__ float qs[G][D]`, `part_m/part_l[WAVES][G]`,
        // and `part_o[WAVES][G][D]`; refuse before HIPRTC if LDS exceeds the 64 KiB cap
        // (e.g. `hd=512, group=64` wants 262,656 B and must route through prefill).
        let lds_bytes = decode_vec_lds_bytes(group, shape.head_dim, waves);
        if lds_bytes > 65_536 {
            return Err(refuse(
                op,
                format!(
                    "paged_decode<{}, {group}, {waves}> requires {lds_bytes} B LDS (> 65536 B); \
                     route wide-GQA decode through paged_prefill_wide",
                    shape.head_dim
                ),
            ));
        }
        (
            decode_vec_entry(
                shape.head_dim,
                group,
                waves,
                shape.hnd_layout,
                fp8,
                mask.is_some(),
            ),
            64 * waves,
        )
    };
    ctx.fire(
        op,
        Fire::at(kernel(FILE, &entry)).apply(Launch::grid(
            [info.padded_batch_size as u32, shape.num_kv_heads, 1],
            [threads, 1, 1],
        )),
        &[ArgValue::of(&args), ArgValue::of(&mask.unwrap_or_default())],
    )?;
    match split {
        Some(parts) => merge(ctx, op, &parts),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prefill(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window_left: i32,
    sm_scale: f32,
    o: &Tensor,
    lse: u64,
    rel: Option<Rel>,
) -> Result<(), Error> {
    prefill_walk(
        ctx,
        op,
        q,
        plan,
        pool,
        window_left,
        sm_scale,
        o,
        lse,
        None,
        None,
        rel,
    )
}

/// `pie::attn::PrefillMask`, field for field: a masked prefill's two
/// segments, a request each (its committed run read whole, its buffer read
/// by the bits of its plane past `origin`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PrefillMask {
    /// The packed bits, a request's plane from byte `indptr[req]`.
    pub bits: u64,
    /// i64 byte offsets, a request each.
    pub indptr: u64,
    /// u32 words, a request each: its origin, the wide bit at 31; 0 for none
    /// (origin 0, wide).
    pub origin: u64,
}

const _: () = assert!(core::mem::size_of::<PrefillMask>() == 24);

/// The prefill over `plan` whose rows read their committed runs whole and
/// their buffers by `mask` (`paged_prefill_masked`).
#[allow(clippy::too_many_arguments)]
pub fn prefill_masked(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window_left: i32,
    sm_scale: f32,
    o: &Tensor,
    lse: u64,
    mask: PrefillMask,
) -> Result<(), Error> {
    prefill_walk(
        ctx,
        op,
        q,
        plan,
        pool,
        window_left,
        sm_scale,
        o,
        lse,
        None,
        Some(mask),
        None,
    )
}

/// `pie::attn::PrefillSel`, field for field: the selection rows a selected
/// prefill masks its keys by.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PrefillSel {
    pub selection: u64,
    pub top_k: i32,
    pub ratio: i32,
    /// Nonzero: the row holds a run of `top_k` for each kv head.
    pub per_head: i32,
}

const _: () = assert!(core::mem::size_of::<PrefillSel>() == 24);

/// The tokens of a 128-row tile whose selections the selected prefill holds
/// (`kSelTokens`), and the pooled blocks a token's bitmap spans
/// (`kSelBlocks`).
pub const SEL_TOKENS: u32 = 16;
pub const SEL_BLOCKS: u32 = 2048;

/// The causal prefill over `plan` with every row's keys cut to the pooled
/// blocks its selection row names and its open block
/// (`paged_prefill_selected`).
#[allow(clippy::too_many_arguments)]
pub fn prefill_selected(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    sm_scale: f32,
    o: &Tensor,
    sel: PrefillSel,
) -> Result<(), Error> {
    prefill_walk(
        ctx,
        op,
        q,
        plan,
        pool,
        -1,
        sm_scale,
        o,
        0,
        Some(sel),
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_walk(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    plan: &PrefillPlan,
    pool: &KvPool,
    window_left: i32,
    sm_scale: f32,
    o: &Tensor,
    lse: u64,
    sel: Option<PrefillSel>,
    mask: Option<PrefillMask>,
    rel: Option<Rel>,
) -> Result<(), Error> {
    let shape = &plan.shape;
    head_dim_built(op, shape.head_dim)?;
    let info = &plan.info;
    if info.cta_tile_q != i64::from(PREFILL_TILE_Q) {
        return Err(refuse(
            op,
            format!(
                "the plan cut {}-row query tiles and the kernel walks {PREFILL_TILE_Q}",
                info.cta_tile_q
            ),
        ));
    }
    let int = plan.workspace.int_ptr;
    let float = plan.workspace.float_ptr;
    let mut args = pool_args(
        op,
        q,
        pool,
        shape.num_q_heads,
        shape.num_kv_heads,
        shape.head_dim,
    )?;
    args.o_indptr = at(int, info.o_indptr_offset);
    args.request_indices = at(int, info.request_indices_offset);
    args.qo_tile_indices = at(int, info.qo_tile_indices_offset);
    args.kv_tile_indices = at(int, info.kv_tile_indices_offset);
    args.kv_chunk_size = at(int, info.kv_chunk_size_ptr_offset);
    args.window_left = window_left;
    args.scale_log2 = scale_log2(sm_scale, shape.head_dim, pool);
    args.partition = i32::from(info.split_kv);
    if rel.is_some() && !rel_walks(shape.group_size(), shape.head_dim) {
        return Err(refuse(op, "a relative bias rides the tiled prefill only"));
    }
    args.rel(rel);
    let split = info.split_kv.then(|| Partials {
        parts: at(float, info.v_offset),
        part_lse: at(float, info.s_offset),
        indptr: at(int, info.merge_indptr_offset),
        o: o.ptr,
        lse,
        max_rows: info.total_num_rows as u32,
        rows_ptr: at(int, info.total_num_rows_offset),
        heads: shape.num_q_heads,
        head_dim: shape.head_dim,
    });
    if info.enable_cuda_graph {
        args.block_valid = at(int, info.block_valid_mask_offset);
        args.block_live = at(int, info.block_live_offset);
    }
    match &split {
        Some(parts) => {
            args.o = parts.parts;
            args.lse = parts.part_lse;
        }
        None => {
            args.o = o.ptr;
            args.lse = lse;
        }
    }
    let hnd = if shape.hnd_layout { "true" } else { "false" };
    let causal = if plan.causal { "true" } else { "false" };
    let launch = Launch::grid(
        [info.padded_batch_size as u32, shape.num_kv_heads, 1],
        [512, 1, 1],
    );
    let fp8 = kv::native_e4m3(pool);
    if let Some(mask) = mask {
        if fp8 || rel.is_some() {
            return Err(refuse(
                op,
                "the masked prefill walks bf16 pages, with no relative bias",
            ));
        }
        // The same two families the unmasked prefill picks between; the
        // narrow one in the plan's block order, as the unmasked one is.
        let entry = if matches!(shape.head_dim, 128 | 256) {
            // A causal one first runs its requests that read no bit on the
            // unmasked body (`paged_prefill_unmasked_of`); the masked kernel
            // then skips exactly those. Each request's word, staged per
            // fire, picks its kernel, so no body is keyed by it.
            if plan.causal {
                let plain = format!(
                    "::pie::attn::paged_prefill_unmasked_of<{}, {hnd}>",
                    shape.head_dim
                );
                ctx.fire(
                    op,
                    Fire::at(kernel(FILE, &plain)).apply(launch),
                    &[ArgValue::of(&args), ArgValue::of(&mask)],
                )?;
            }
            format!(
                "::pie::attn::paged_prefill_masked<{}, {hnd}, {causal}>",
                shape.head_dim
            )
        } else {
            format!(
                "::pie::attn::paged_prefill_wide_masked<{}, {hnd}>",
                shape.head_dim
            )
        };
        ctx.fire(
            op,
            Fire::at(kernel(FILE, &entry)).apply(launch),
            &[ArgValue::of(&args), ArgValue::of(&mask)],
        )?;
    } else if let Some(sel) = sel {
        if !matches!(shape.head_dim, 128 | 256) || !plan.causal || fp8 {
            return Err(refuse(
                op,
                "the selected prefill walks causal 128- or 256-wide heads of bf16 pages only",
            ));
        }
        let entry = format!(
            "::pie::attn::paged_prefill_selected<{}, {hnd}>",
            shape.head_dim
        );
        ctx.fire(
            op,
            Fire::at(kernel(FILE, &entry)).apply(launch),
            &[ArgValue::of(&args), ArgValue::of(&sel)],
        )?;
    } else {
        let family = if matches!(shape.head_dim, 128 | 256) {
            "paged_prefill"
        } else {
            "paged_prefill_wide"
        };
        let entry = format!(
            "::pie::attn::{family}<{}, {hnd}, {causal}, {fp8}>",
            shape.head_dim
        );
        ctx.fire(
            op,
            Fire::at(kernel(FILE, &entry)).apply(launch),
            &[ArgValue::of(&args)],
        )?;
    }
    match split {
        Some(parts) => merge(ctx, op, &parts),
        None => Ok(()),
    }
}

fn merge(ctx: &Ctx, op: &'static str, parts: &Partials) -> Result<(), Error> {
    if parts.parts == 0 || parts.part_lse == 0 || parts.indptr == 0 {
        return Err(refuse(op, "the split plan staged no partials to fold"));
    }
    let blocks = parts.max_rows.saturating_mul(parts.heads);
    if blocks == 0 {
        return Ok(());
    }
    ctx.fire(
        op,
        Fire::at(kernel(FILE, &merge_entry(parts.head_dim)))
            .apply(Launch::grid([blocks, 1, 1], [256, 1, 1])),
        &[
            ArgValue::Ptr(parts.parts),
            ArgValue::Ptr(parts.part_lse),
            ArgValue::Ptr(parts.indptr),
            ArgValue::Ptr(parts.o),
            ArgValue::Ptr(parts.lse),
            ArgValue::I32(parts.max_rows as i32),
            ArgValue::Ptr(parts.rows_ptr),
            ArgValue::I32(parts.heads as i32),
            ctx.stage(),
        ],
    )
}

#[cfg(test)]
mod preload_tests {
    use super::*;

    #[test]
    fn decode_preload_covers_both_waves_for_non_pvm_wide_and_single_wave_for_pvm_gt_128() {
        let q35: Vec<String> = preload_decode_entries(256, 4, false, false, true)
            .into_iter()
            .map(|k| k.entry)
            .collect();
        assert_eq!(
            q35,
            vec![
                "::pie::attn::paged_decode_mfma<256, 4, false, 4, true, false, false, true>",
                "::pie::attn::paged_decode_mfma<256, 4, false, 8, true, false, false, true>",
                "::pie::attn::merge_partials<256>",
            ]
        );

        let gemma_256: Vec<String> = preload_decode_entries(256, 8, false, false, true)
            .into_iter()
            .map(|k| k.entry)
            .collect();
        assert_eq!(
            gemma_256,
            vec![
                "::pie::attn::paged_decode_mfma<256, 8, false, 4, true, true, false, true>",
                "::pie::attn::merge_partials<256>",
            ]
        );

        let gemma_512: Vec<String> = preload_decode_entries(512, 4, false, false, true)
            .into_iter()
            .map(|k| k.entry)
            .collect();
        assert_eq!(
            gemma_512,
            vec![
                "::pie::attn::paged_decode_mfma<512, 4, false, 4, true, true, false, true>",
                "::pie::attn::merge_partials<512>",
            ]
        );

        let wide_gqa: Vec<String> = preload_decode_entries(512, 64, false, false, false)
            .into_iter()
            .map(|k| k.entry)
            .collect();
        assert_eq!(wide_gqa, vec!["::pie::attn::merge_partials<512>"]);
    }

    #[test]
    fn prefill_preload_matches_masked_and_unmasked_families() {
        let masked_256: Vec<String> =
            preload_prefill_entries(256, false, true, false, true, false, false)
                .into_iter()
                .map(|k| k.entry)
                .collect();
        assert_eq!(
            masked_256,
            vec![
                "::pie::attn::paged_prefill_unmasked_of<256, false>",
                "::pie::attn::paged_prefill_masked<256, false, true>",
                "::pie::attn::merge_partials<256>",
            ]
        );

        let wide_512: Vec<String> =
            preload_prefill_entries(512, false, true, false, true, false, false)
                .into_iter()
                .map(|k| k.entry)
                .collect();
        assert_eq!(
            wide_512,
            vec![
                "::pie::attn::paged_prefill_wide_masked<512, false>",
                "::pie::attn::merge_partials<512>",
            ]
        );

        let plain_128: Vec<String> =
            preload_prefill_entries(128, false, true, false, false, false, false)
                .into_iter()
                .map(|k| k.entry)
                .collect();
        assert_eq!(
            plain_128,
            vec![
                "::pie::attn::paged_prefill<128, false, true, false>",
                "::pie::attn::merge_partials<128>",
            ]
        );
    }
}
