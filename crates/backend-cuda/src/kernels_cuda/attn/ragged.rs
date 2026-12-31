//! Host-only: FlashAttention-2 ragged prefill launcher and parameter packing.

use crate::kernels_cuda::attn::fa2::abi::{
    PrefillRaggedBiasParams, PrefillRaggedParams, UintFastdiv, sm_scale_or_default,
};
use crate::kernels_cuda::attn::fa2::{self, RaggedArm, RaggedPoint};
use crate::kernels_cuda::attn::kv;
use crate::kernels_cuda::attn::plan::Device;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, count, dtype_dispatch, kernel, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

const RAGGED: &str = "attn/ragged.cu";

/// The threads the plain kernel, of f32 rows, scores keys on.
const PLAIN_THREADS: u32 = 128;

const OP: &str = "attn.ragged";

/// The slab a ragged attention lays its work schedule in.
pub(crate) const SCHEDULE: &str = "attn.ragged.schedule";

const SCHEDULE_BLOCK: u32 = 1024;

const HEAD_DIMS: [u32; 3] = [64, 128, 256];

/// The width of the tile a `head_dim`-wide head runs in on the tensor-core
/// kernel: the next stamped, its columns loaded eight at a time. None where
/// the scalar kernel runs it.
fn tile_dim(head_dim: u32) -> Option<u32> {
    HEAD_DIMS
        .into_iter()
        .find(|&tile| head_dim <= tile && head_dim > 0 && head_dim.is_multiple_of(8))
}

const MAX_GENERAL_HEAD_DIM: u32 = 512;

const GENERAL_WARPS: u32 = 4;

const KV_CHUNK_SENTINEL: i32 = i32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RaggedMask {
    None,
    /// Keeps group `g`'s pair `(q, k)` where bit `q * kv_len + k` from byte `indptr[g]` is set.
    Custom {
        bits: Tensor,
        indptr: Tensor,
    },
    /// `table[head, kv - q]`, times `gate[q row, head]` where one is stated.
    RelativeBias {
        table: Tensor,
        max_len: u32,
        gate: Option<Tensor>,
    },
}

#[must_use]
const fn cta_tile_q(head_dim: u32) -> u32 {
    if head_dim >= 256 { 64 } else { 128 }
}

fn row_heads(what: &str, width: u32, head_dim: u32) -> Result<u32, Error> {
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            OP,
            format!("the {width}-wide {what} row does not divide by the head width {head_dim}"),
        ));
    }
    Ok(width / head_dim)
}

#[must_use]
pub fn padded_work_items(rows: u32, groups: u32, group_size: u32, head_dim: u32) -> u64 {
    let tile = u64::from(cta_tile_q(head_dim));
    let packed = u64::from(rows) * u64::from(group_size.max(1));
    (packed + u64::from(groups) * (tile - 1))
        .div_ceil(tile)
        .max(1)
}

/// The work items the schedule tables are laid for over `rows` query rows
/// split into at most `groups` groups: the most any split of them pads to,
/// a group a row or as many as the tables spell, whichever is more (a
/// tiling's table spells empty groups past its windows, each of which pads
/// a tile all the same).
fn schedule_items(rows: u32, groups: u32, group_size: u32, head_dim: u32) -> u64 {
    padded_work_items(rows, rows.max(groups).max(1), group_size, head_dim)
}

/// The bytes of the schedule slab ([`SCHEDULE`]) a ragged attention over
/// `rows` query rows asks, its tables spelling at most `groups` groups,
/// `group_size` query heads to a key head of `head_dim`: what its dispatch
/// lays, so what its dispatch states and a voxel fit counts.
#[must_use]
pub(crate) fn schedule_bytes(rows: u32, groups: u32, group_size: u32, head_dim: u32) -> u64 {
    Tables::lay(schedule_items(rows, groups, group_size, head_dim)).bytes
}

/// The named slabs a ragged attention over `rows` query rows, its tables
/// spelling at most `groups` groups, lays, each a region: its schedule
/// ([`SCHEDULE`], [`schedule_bytes`]), where the tensor-core kernel runs it.
#[must_use]
pub(crate) fn stated_scratch(
    rows: u32,
    groups: u32,
    group_size: u32,
    head_dim: u32,
) -> Vec<(&'static str, u64)> {
    (tile_dim(head_dim).into_iter())
        .map(|tile| (SCHEDULE, schedule_bytes(rows, groups, group_size, tile)))
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Tables {
    request_indices: u64,
    qo_tile_indices: u64,
    kv_tile_indices: u64,
    block_valid_mask: u64,
    kv_chunk_size: u64,
    bytes: u64,
}

impl Tables {
    fn lay(padded: u64) -> Self {
        const fn align16(n: u64) -> u64 {
            n.div_ceil(16) * 16
        }
        let ints = align16(padded * 4);
        let request_indices = 0;
        let qo_tile_indices = request_indices + ints;
        let kv_tile_indices = qo_tile_indices + ints;
        let block_valid_mask = kv_tile_indices + ints;
        let kv_chunk_size = block_valid_mask + align16(padded);
        Self {
            request_indices,
            qo_tile_indices,
            kv_tile_indices,
            block_valid_mask,
            kv_chunk_size,
            bytes: kv_chunk_size + 16,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ragged(
    ctx: &Ctx,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    head_dim: u32,
    sm_scale: f32,
    mask: RaggedMask,
    o: &mut Tensor,
) -> Result<(), Error> {
    let half = dtype_dispatch!(OP, q.dtype, { Bf16 => false, F16 => true, F32 => false });
    debug_assert_eq!(k.dtype, q.dtype, "`{OP}` reads q, k and v in one element");
    debug_assert_eq!(v.dtype, q.dtype, "`{OP}` reads q, k and v in one element");
    if head_dim == 0 || head_dim > MAX_GENERAL_HEAD_DIM {
        return Err(refuse(
            OP,
            format!(
                "ragged attention supports head widths 1..={MAX_GENERAL_HEAD_DIM}; got {head_dim}"
            ),
        ));
    }
    let num_q_heads = row_heads("query", q.width, head_dim)?;
    let num_kv_heads = row_heads("key", k.width, head_dim)?;
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(refuse(
            OP,
            format!("{num_q_heads} query heads do not group over {num_kv_heads} kv heads"),
        ));
    }
    if v.width != k.width {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide value row is not the {}-wide key row",
                v.width, k.width
            ),
        ));
    }
    debug_assert!(
        o.rows == q.rows && o.width == q.width && o.dtype == q.dtype,
        "`{OP}` lands one output row per query row"
    );
    debug_assert_eq!(k.rows, v.rows, "`{OP}` reads one value row per key row");
    if kv_indptr.dtype != q_indptr.dtype {
        return Err(refuse(
            OP,
            format!(
                "the query table is {:?} and the key table {:?}; a group is one entry of each",
                q_indptr.dtype, kv_indptr.dtype
            ),
        ));
    }
    // A tiling's table (`conv.windows`) holds its windows' bounds, then its
    // last bound repeated to its carve's end. A pooled query's and its keys'
    // tile the same windows at different shares, so they part only in the
    // empty groups past them: the shorter table's groups are every group
    // either holds a row of.
    let shorter = if kv_indptr.rows < q_indptr.rows {
        kv_indptr
    } else {
        q_indptr
    };
    let groups = kv::lanes_of(OP, shorter)?;
    let tile_dim = (q.dtype != Dtype::F32)
        .then(|| tile_dim(head_dim))
        .flatten();
    let Some(tile_dim) = tile_dim else {
        if half {
            return Err(refuse(
                OP,
                format!(
                    "f16 rows run on the tensor-core kernel alone, at heads a multiple of 8 wide \
                     up to {}; this head is {head_dim} wide",
                    HEAD_DIMS[HEAD_DIMS.len() - 1]
                ),
            ));
        }
        return ragged_general(
            ctx,
            q,
            k,
            v,
            q_indptr,
            kv_indptr,
            groups,
            num_q_heads,
            num_kv_heads,
            head_dim,
            sm_scale,
            mask,
            o,
        );
    };
    let rows = count(OP, "the query rows this attention answers", q.rows)?;
    let group_size = num_q_heads / num_kv_heads;

    let padded = padded_work_items(q.rows, groups.unsigned_abs(), group_size, tile_dim);
    let padded_u32 = u32::try_from(padded)
        .ok()
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or_else(|| {
            refuse(
                OP,
                format!("{padded} work items do not fit the device's i32"),
            )
        })?;
    // The schedule slab is laid ahead by a size-only walk of the fires it
    // serves, which knows a fire's rows and its tables' length but not how
    // the rows split into groups; each group pads its last tile, so the
    // tables are laid for the most groups either bound allows: one a row,
    // or each group the tables spell. The kernel still schedules `padded`
    // items.
    let tables = Tables::lay(schedule_items(
        q.rows,
        groups.unsigned_abs(),
        group_size,
        tile_dim,
    ));
    debug_assert!(tables.bytes >= Tables::lay(padded).bytes);
    let bytes = usize::try_from(tables.bytes).map_err(|_| {
        refuse(
            OP,
            "the schedule tables do not fit this host's address space",
        )
    })?;
    let slab = ctx.scratch(OP, SCHEDULE, bytes)? as u64;

    ctx.fire(
        OP,
        Fire::at(kernel(RAGGED, "::pie::attn::ragged_schedule"))
            .apply(Launch::grid([1, 1, 1], [SCHEDULE_BLOCK, 1, 1]).smem(SCHEDULE_BLOCK * 4)),
        &[
            q_indptr.arg(),
            groups.arg(),
            stated(OP, padded_u32)?.arg(),
            stated(OP, group_size)?.arg(),
            stated(OP, cta_tile_q(tile_dim))?.arg(),
            KV_CHUNK_SENTINEL.arg(),
            ArgValue::Ptr(slab + tables.request_indices),
            ArgValue::Ptr(slab + tables.qo_tile_indices),
            ArgValue::Ptr(slab + tables.kv_tile_indices),
            ArgValue::Ptr(slab + tables.block_valid_mask),
            ArgValue::Ptr(slab + tables.kv_chunk_size),
            ArgValue::ABSENT,
        ],
    )?;

    let params = PrefillRaggedParams {
        q: q.ptr,
        k: k.ptr,
        v: v.ptr,
        q_indptr: q_indptr.ptr,
        kv_indptr: kv_indptr.ptr,
        o: o.ptr,
        group_size: UintFastdiv::new(group_size),
        num_qo_heads: num_q_heads,
        num_kv_heads,
        q_stride_n: q.width,
        q_stride_h: head_dim,
        k_stride_n: k.width,
        k_stride_h: head_dim,
        v_stride_n: v.width,
        v_stride_h: head_dim,
        window_left: -1,
        logits_soft_cap: 0.0,
        sm_scale: sm_scale_or_default(sm_scale, head_dim),
        rope_rcp_scale: 1.0,
        rope_rcp_theta: 1.0,
        request_indices: slab + tables.request_indices,
        qo_tile_indices: slab + tables.qo_tile_indices,
        kv_tile_indices: slab + tables.kv_tile_indices,
        o_indptr: q_indptr.ptr,
        kv_chunk_size_ptr: slab + tables.kv_chunk_size,
        block_valid_mask: slab + tables.block_valid_mask,
        max_total_num_rows: rows.unsigned_abs(),
        padded_batch_size: padded_u32,
        partition_kv: false,
        ..PrefillRaggedParams::default()
    };
    let device = Device::probe(ctx).ok_or_else(|| {
        refuse(
            OP,
            "the device would not say its multiprocessor count, compute capability or shared memory",
        )
    })?;
    let point = |arm: RaggedArm| RaggedPoint {
        head_dim,
        tile_dim,
        cta_tile_q: cta_tile_q(tile_dim),
        arm,
        padded_batch_size: padded_u32,
        num_kv_heads,
        device,
        half,
    };
    match mask {
        RaggedMask::None => fa2::prefill_ragged(ctx, OP, point(RaggedArm::Full), &params),
        RaggedMask::Custom { bits, indptr } => {
            if bits.dtype != Dtype::U8 || indptr.dtype != Dtype::I64 || indptr.rows != q_indptr.rows
            {
                return Err(refuse(
                    OP,
                    format!(
                        "a custom mask is u8 bits and an i64 byte offset a group; this one is \
                         {:?} bits and {} {:?} offsets for {} groups",
                        bits.dtype,
                        indptr.rows,
                        indptr.dtype,
                        q_indptr.rows.saturating_sub(1)
                    ),
                ));
            }
            fa2::prefill_ragged(
                ctx,
                OP,
                point(RaggedArm::Custom),
                &PrefillRaggedParams {
                    maybe_custom_mask: bits.ptr,
                    maybe_mask_indptr: indptr.ptr,
                    ..params
                },
            )
        }
        RaggedMask::RelativeBias {
            table,
            max_len,
            gate,
        } => {
            let span = max_len
                .checked_mul(2)
                .and_then(|n| n.checked_sub(1))
                .filter(|_| max_len > 0)
                .ok_or_else(|| {
                    refuse(
                        OP,
                        format!("a relative bias over {max_len} positions has no table width"),
                    )
                })?;
            if table.dtype != Dtype::F32 || table.rows < num_q_heads || table.width != span {
                return Err(refuse(
                    OP,
                    format!(
                        "the relative bias table is {} x {} {:?}; the arm reads one f32 row of \
                         {span} (2 · {max_len} − 1) per query head, {num_q_heads} of them",
                        table.rows, table.width, table.dtype
                    ),
                ));
            }
            if let Some(gate) = gate
                && (gate.dtype != Dtype::F32 || gate.rows < q.rows || gate.width != num_q_heads)
            {
                return Err(refuse(
                    OP,
                    format!(
                        "the relative bias' gate is {} x {} {:?}; the arm reads one f32 row of \
                         {num_q_heads} heads for each of {} query rows",
                        gate.rows, gate.width, gate.dtype, q.rows
                    ),
                ));
            }
            fa2::prefill_ragged(
                ctx,
                OP,
                point(RaggedArm::RelativeBias),
                &PrefillRaggedBiasParams {
                    base: params,
                    bias: table.ptr,
                    max_len,
                    gate: gate.map_or(0, |gate| gate.ptr),
                },
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ragged_general(
    ctx: &Ctx,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    groups: i32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    sm_scale: f32,
    mask: RaggedMask,
    o: &mut Tensor,
) -> Result<(), Error> {
    if q.rows == 0 {
        return Ok(());
    }
    let head_dim_max = match head_dim {
        1..=64 => 64u32,
        65..=128 => 128,
        129..=256 => 256,
        257..=512 => 512,
        _ => unreachable!("checked by caller"),
    };
    let (mask_mode, mask_bits, mask_indptr, rel_bias, max_len, gate) = match mask {
        RaggedMask::None => (
            0u32,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            0u32,
            ArgValue::ABSENT,
        ),
        RaggedMask::Custom { bits, indptr } => {
            if bits.dtype != Dtype::U8 || indptr.dtype != Dtype::I64 || indptr.rows != q_indptr.rows
            {
                return Err(refuse(
                    OP,
                    format!(
                        "a custom mask is u8 bits and an i64 byte offset a group; this one is \
                         {:?} bits and {} {:?} offsets for {} groups",
                        bits.dtype,
                        indptr.rows,
                        indptr.dtype,
                        q_indptr.rows.saturating_sub(1)
                    ),
                ));
            }
            (
                1u32,
                bits.arg(),
                indptr.arg(),
                ArgValue::ABSENT,
                0u32,
                ArgValue::ABSENT,
            )
        }
        RaggedMask::RelativeBias {
            table,
            max_len,
            gate,
        } => {
            let span = max_len
                .checked_mul(2)
                .and_then(|n| n.checked_sub(1))
                .filter(|_| max_len > 0)
                .ok_or_else(|| {
                    refuse(
                        OP,
                        format!("a relative bias over {max_len} positions has no table width"),
                    )
                })?;
            if table.dtype != Dtype::F32 || table.rows < num_q_heads || table.width != span {
                return Err(refuse(
                    OP,
                    format!(
                        "the relative bias table is {} x {} {:?}; the arm reads one f32 row of \
                         {span} (2 · {max_len} − 1) per query head, {num_q_heads} of them",
                        table.rows, table.width, table.dtype
                    ),
                ));
            }
            if let Some(gate) = gate
                && (gate.dtype != Dtype::F32 || gate.rows < q.rows || gate.width != num_q_heads)
            {
                return Err(refuse(
                    OP,
                    format!(
                        "the relative bias' gate is {} x {} {:?}; the arm reads one f32 row of \
                         {num_q_heads} heads for each of {} query rows",
                        gate.rows, gate.width, gate.dtype, q.rows
                    ),
                ));
            }
            (
                2u32,
                ArgValue::ABSENT,
                ArgValue::ABSENT,
                table.arg(),
                max_len,
                gate.map_or(ArgValue::ABSENT, |gate| gate.arg()),
            )
        }
    };
    let (sym, threads, smem) = if q.dtype == Dtype::F32 {
        (
            "::pie::attn::ragged_plain<float>".to_string(),
            PLAIN_THREADS,
            (2 * head_dim + PLAIN_THREADS) * 4,
        )
    } else {
        (
            format!("::pie::attn::ragged_general<{head_dim_max}, {GENERAL_WARPS}, {mask_mode}>"),
            GENERAL_WARPS * 32,
            (head_dim + GENERAL_WARPS * head_dim + 2 * GENERAL_WARPS) * 4,
        )
    };
    ctx.fire(
        OP,
        Fire::at(kernel(RAGGED, &sym))
            .apply(Launch::grid([q.rows, num_q_heads, 1], [threads, 1, 1]).smem(smem)),
        &[
            q.arg(),
            k.arg(),
            v.arg(),
            o.arg(),
            q_indptr.arg(),
            kv_indptr.arg(),
            groups.arg(),
            stated(OP, num_q_heads)?.arg(),
            stated(OP, num_kv_heads)?.arg(),
            stated(OP, head_dim)?.arg(),
            sm_scale_or_default(sm_scale, head_dim).arg(),
            mask_bits,
            mask_indptr,
            rel_bias,
            max_len.arg(),
            gate,
        ],
    )
}
