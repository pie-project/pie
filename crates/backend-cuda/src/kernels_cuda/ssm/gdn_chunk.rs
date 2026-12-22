//! Host-only: chunked Gated Delta Net host launcher (`ssm/gdn_chunk.cu`).

use super::*;
use crate::kernels_cuda::jit::kernel;
use crate::kernels_cuda::ssm_walk::{GdnDevice, GdnShape, GdnWalk, SCAN_BV, scan_smem_at};

const GDN_CHUNK: &str = "ssm/gdn_chunk.cu";

const GDN_CHUNK_SM80: &str = "ssm/gdn_chunk_sm80.cu";

/// What of this device decides the walk a chunked gated-delta fire takes
/// ([`GdnDevice::walk`]): whether it runs the tcgen05 walk, whether its
/// tuning takes the two-launch scan and the shared memory a block opts
/// into, and the most rows a fire scans in order.
#[must_use]
pub fn gdn_device(ctx: &Ctx) -> GdnDevice {
    let tuning = ctx.tuning();
    #[cfg(feature = "cuda")]
    let tc5 = crate::kernels_cuda::linear::gemm_sm100::supported() && tuning.ssm_gdn_tc5();
    #[cfg(not(feature = "cuda"))]
    let tc5 = false;
    GdnDevice {
        tc5,
        fused: tuning.ssm_gdn_fused_scan(),
        smem_optin: ctx.smem_per_block_optin(),
        scan_until: tuning.ssm_gdn_scan_until(),
    }
}

/// Whether a prefill of the gated delta rule at key width `k_dim` lands its
/// state snapshots on this device: the two-launch scan and the serial walk
/// seat them, the wmma launches and the tcgen05 walk do not.
#[must_use]
pub fn gdn_lands_snapshots(ctx: &Ctx, k_dim: u32) -> bool {
    k_dim == 128 && gdn_device(ctx).fused_scan(k_dim).is_some()
}

/// `pie::ssm::sm100::Params`, field for field.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Tc5Params {
    gates: u64,
    rows: StateRows,
    qo_indptr: u64,
    commit_len: u64,
    begin_at: u64,
    write_state_mask: u64,
    out: u64,
    win: u64,
    lanes: i32,
    k_heads: i32,
    v_heads: i32,
    write_state: i32,
    q_scale: f32,
    out_bf16: i32,
}

/// The one-launch tcgen05 walk (`attn/gdn_tc5.cuh`), where the profile
/// asks for it and the device and operands admit it: 128-wide heads, rows
/// TMA can read. `Ok(false)` leaves the prefill to the scans.
#[cfg(feature = "cuda")]
fn gated_delta_chunked_tc5(
    ctx: &Ctx,
    op: &'static str,
    shape: &Delta,
    qkv: RaggedTensor,
    gates: Tensor,
    state: &RecurrentPool,
    y: &mut Tensor,
) -> Result<bool, Error> {
    use crate::kernels_cuda::linear::gemm_sm100::{Map, encode};
    use cudarc::driver::sys as dr;
    const GDN_CHUNK_SM100: &str = "ssm/gdn_chunk_sm100.cu";
    /// `pie::ssm::sm100::smem_bytes()`.
    const SMEM: u32 = 213_504 + 1024;
    // (asked only where [`GdnDevice::walk`] takes it: the device, the
    // widths and the snapshots decided; what is left is the fire's own)
    if !(aligned16(qkv.data.ptr) && aligned16(y.ptr) && state.slot_stride_elems > 0) {
        return Ok(false);
    }
    let lanes = requests(op, qkv)?;
    seated(op, state, "sm100::gdn_chunked", true, true, true)?;
    let map = crate::kernels_cuda::attn::bf16_map(
        qkv.data.ptr,
        [shape.conv_dim, qkv.data.rows, 1],
        [
            u64::from(shape.conv_dim) * 2,
            u64::from(shape.conv_dim) * 2 * u64::from(qkv.data.rows.max(1)),
        ],
        [64, 64, 1],
    )?;
    // A whole chunk's output, 64 rows of a value head, stored by TMA, in
    // bf16 where the trace narrowed it for its gated norm.
    let out_bf16 = y.dtype == Dtype::Bf16;
    let out_bytes: u64 = if out_bf16 { 2 } else { 4 };
    let out_width = shape.v_heads * shape.v_dim;
    let map_out = encode(Map {
        ptr: y.ptr,
        ty: if out_bf16 {
            dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
        } else {
            dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32
        },
        dims: [out_width, y.rows, 1],
        strides: [
            u64::from(out_width) * out_bytes,
            u64::from(out_width) * out_bytes * u64::from(y.rows.max(1)),
        ],
        boxes: [128, 64, 1],
        swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    })?;
    #[allow(clippy::cast_precision_loss)]
    let q_scale = (shape.k_dim as f32).sqrt().recip();
    let int = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
    let ArgValue::Ptr(win) = ctx.stage() else {
        return Ok(false);
    };
    let params = Tc5Params {
        gates: gates.ptr,
        rows: state.rows(op, state.slab, state.slot_stride_elems, shape.v_heads)?,
        qo_indptr: qkv.indptr.ptr,
        commit_len: state.commit_len.ptr,
        begin_at: state.begin_at.ptr,
        write_state_mask: state.write_state_mask.ptr,
        out: y.ptr,
        win,
        lanes: int(lanes),
        k_heads: int(shape.k_heads),
        v_heads: int(shape.v_heads),
        write_state: i32::from(state.write_state),
        q_scale,
        out_bf16: i32::from(out_bf16),
    };
    let tiles = lanes.saturating_mul(shape.v_heads);
    let grid = tiles.min(ctx.multiprocessors().unwrap_or(148)).max(1);
    ctx.fire(
        op,
        Fire::at(kernel(GDN_CHUNK_SM100, "::pie::ssm::sm100::gdn_chunked"))
            .apply(Launch::grid([grid, 1, 1], [384, 1, 1]).smem(SMEM)),
        &[
            ArgValue::of(&map),
            ArgValue::of(&map_out),
            ArgValue::of(&params),
        ],
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_chunked_fla(
    ctx: &Ctx,
    op: &'static str,
    shape: &Delta,
    qkv: RaggedTensor,
    gates: Tensor,
    state: &RecurrentPool,
    y: &mut Tensor,
    bv: u32,
) -> Result<(), Error> {
    const CH: u32 = 64;
    const BLOCK: u32 = 128;
    const LD: u32 = 136;
    const LDC: u32 = 72;
    const LDA: u32 = 68;
    let lanes = requests(op, qkv)?;
    seated(op, state, "ssm_gdn_chunk", true, true, true)?;
    let rows = state.rows(op, state.slab, state.slot_stride_elems, shape.v_heads)?;
    let (k_dim, v_dim, v_heads, k_heads) = (shape.k_dim, shape.v_dim, shape.v_heads, shape.k_heads);
    let slots = crate::kernels_cuda::ssm_slots::chunk_slots(shape.n, lanes, state.snapshots.count);
    let [snap, snap_rows, snap_slots] = state.snapshots.args();
    let padded = Delta {
        n: shape.n + CH,
        ..*shape
    };
    let gcum = plane(ctx, op, "attn.ssm_gdn_chunk_gcum", padded.elems(v_heads, 1))?;
    let qn = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_qn",
        padded.elems(k_heads, k_dim),
    )?;
    let kn = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_kn",
        padded.elems(k_heads, k_dim),
    )?;
    let w = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_w",
        padded.elems(v_heads, k_dim),
    )?;
    let u = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_u",
        padded.elems(v_heads, v_dim),
    )?;
    let pm = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_p",
        u64::from(slots) * u64::from(v_heads) * u64::from(CH * CH),
    )?;
    #[allow(clippy::cast_precision_loss)]
    let q_scale = (k_dim as f32).sqrt().recip();
    let prep_smem =
        2 * CH * LD * 2 + 2 * CH * LDC * 2 + CH * LDA * FLOAT + 3 * CH * FLOAT + 4 * 256 * FLOAT;
    ctx.fire(
        op,
        Fire::at(kernel(
            GDN_CHUNK_SM80,
            "::pie::ssm::gdn_chunk_prep<128, 128>",
        ))
        .apply(Launch::grid([v_heads, slots, 1], [2 * BLOCK, 1, 1]).smem(prep_smem)),
        &[
            qkv.data.arg(),
            gates.arg(),
            rows.arg(),
            qkv.indptr.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            ArgValue::Ptr(gcum),
            ArgValue::Ptr(qn),
            ArgValue::Ptr(kn),
            ArgValue::Ptr(w),
            ArgValue::Ptr(u),
            ArgValue::Ptr(pm),
            stated(op, lanes)?.arg(),
            stated(op, k_heads)?.arg(),
            stated(op, v_heads)?.arg(),
            stated(op, shape.conv_dim)?.arg(),
            q_scale.arg(),
            snap,
            snap_rows,
            ctx.stage(),
        ],
    )?;
    let scan_smem = scan_smem_at(k_dim, bv);
    let entry = if bv == SCAN_BV {
        "::pie::ssm::gdn_chunk_scan<64>"
    } else {
        "::pie::ssm::gdn_chunk_scan<32>"
    };
    ctx.fire(
        op,
        Fire::at(kernel(GDN_CHUNK_SM80, entry)).apply(
            Launch::grid([lanes * v_heads * (v_dim / bv), 1, 1], [2 * BLOCK, 1, 1]).smem(scan_smem),
        ),
        &[
            ArgValue::Ptr(gcum),
            ArgValue::Ptr(qn),
            ArgValue::Ptr(kn),
            ArgValue::Ptr(w),
            ArgValue::Ptr(u),
            ArgValue::Ptr(pm),
            rows.arg(),
            qkv.indptr.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            y.arg(),
            stated(op, lanes)?.arg(),
            stated(op, k_heads)?.arg(),
            stated(op, v_heads)?.arg(),
            snap,
            snap_rows,
            snap_slots,
            ctx.stage(),
        ],
    )
}

/// The chunked rule in three wmma launches over the staged planes: the
/// update directions per chunk, the state walk per sixteen value columns,
/// and the output per chunk. No block holds more than 41 KiB of shared
/// memory, so every card runs it.
#[allow(clippy::too_many_arguments)]
fn gated_delta_chunked_split(
    ctx: &Ctx,
    op: &'static str,
    shape: &Delta,
    staged: &DeltaStaged,
    qkv: RaggedTensor,
    state: &RecurrentPool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const CH: u32 = 64;
    const BVT: u32 = 16;
    const BLOCK: u32 = 256;
    let lanes = requests(op, qkv)?;
    seated(op, state, "ssm_gdn_chunk", true, true, true)?;
    if state.snapshots.count > 0 {
        return Err(refuse(
            op,
            "this fire lands state snapshots and the three wmma launches have no seat for them",
        ));
    }
    let rows = state.rows(op, state.slab, state.slot_stride_elems, shape.v_heads)?;
    let (k_dim, v_dim, v_heads, k_heads) = (shape.k_dim, shape.v_dim, shape.v_heads, shape.k_heads);
    let slots = shape.n.div_ceil(CH) + lanes;
    let padded = Delta {
        n: shape.n + CH,
        ..*shape
    };
    let per_slot = |heads: u32, width: u32| u64::from(slots) * u64::from(heads) * u64::from(width);
    let gcum = plane(ctx, op, "attn.ssm_gdn_chunk_gcum", shape.elems(v_heads, 1))?;
    let qb = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_qb",
        padded.elems(k_heads, k_dim),
    )?;
    let kb = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_kb",
        padded.elems(k_heads, k_dim),
    )?;
    let kt = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_kt",
        per_slot(k_heads, k_dim * CH),
    )?;
    let w = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_w",
        padded.elems(v_heads, k_dim),
    )?;
    let u = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_u",
        padded.elems(v_heads, v_dim),
    )?;
    let vnt = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_vnt",
        per_slot(v_heads, v_dim * CH),
    )?;
    let hct = plane_bf16(
        ctx,
        op,
        "attn.ssm_gdn_chunk_hct",
        per_slot(v_heads, v_dim * k_dim),
    )?;
    let wu_smem = CH * CH * FLOAT + CH * k_dim * 2 + CH * CH * 2 + 4 * CH * FLOAT;
    ctx.fire(
        op,
        Fire::at(kernel(GDN_CHUNK_SM80, "::pie::ssm::gdn_chunk_wu<128, 128>"))
            .apply(Launch::grid([slots, v_heads, 1], [BLOCK, 1, 1]).smem(wu_smem)),
        &[
            ArgValue::Ptr(staged.q_norm),
            ArgValue::Ptr(staged.k_norm),
            ArgValue::Ptr(staged.v),
            ArgValue::Ptr(staged.g_log),
            ArgValue::Ptr(staged.beta),
            rows.arg(),
            qkv.indptr.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            ArgValue::Ptr(gcum),
            ArgValue::Ptr(qb),
            ArgValue::Ptr(kb),
            ArgValue::Ptr(kt),
            ArgValue::Ptr(w),
            ArgValue::Ptr(u),
            stated(op, lanes)?.arg(),
            stated(op, k_heads)?.arg(),
            stated(op, v_heads)?.arg(),
            ctx.stage(),
        ],
    )?;
    ctx.fire(
        op,
        Fire::at(kernel(
            GDN_CHUNK_SM80,
            "::pie::ssm::gdn_chunk_h<::pie::ssm::state_bf16, 128, 128, 16>",
        ))
        .apply(Launch::grid(
            [lanes * v_heads * (v_dim / BVT), 1, 1],
            [BLOCK, 1, 1],
        )),
        &[
            ArgValue::Ptr(gcum),
            ArgValue::Ptr(kt),
            ArgValue::Ptr(w),
            ArgValue::Ptr(u),
            ArgValue::Ptr(vnt),
            ArgValue::Ptr(hct),
            rows.arg(),
            qkv.indptr.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            stated(op, lanes)?.arg(),
            stated(op, k_heads)?.arg(),
            stated(op, v_heads)?.arg(),
            ctx.stage(),
        ],
    )?;
    ctx.fire(
        op,
        Fire::at(kernel(
            GDN_CHUNK_SM80,
            "::pie::ssm::gdn_chunk_o<128, 128, 16>",
        ))
        .apply(Launch::grid([slots, v_heads, 1], [BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(gcum),
            ArgValue::Ptr(qb),
            ArgValue::Ptr(kb),
            ArgValue::Ptr(vnt),
            ArgValue::Ptr(hct),
            rows.arg(),
            qkv.indptr.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            y.arg(),
            stated(op, lanes)?.arg(),
            stated(op, k_heads)?.arg(),
            stated(op, v_heads)?.arg(),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta_chunked_serial(
    ctx: &Ctx,
    qkv: RaggedTensor,
    z: Tensor,
    gates: Tensor,
    state: &RecurrentPool,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    SERIAL_SCAN.with(|flag| flag.set(true));
    let out = gated_delta_chunked(ctx, qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, y);
    SERIAL_SCAN.with(|flag| flag.set(false));
    out
}

thread_local! {
    static SERIAL_SCAN: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta_chunked(
    ctx: &Ctx,
    qkv: RaggedTensor,
    z: Tensor,
    gates: Tensor,
    state: &RecurrentPool,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    gated_delta_chunked_inner(
        ctx, qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, y, false,
    )
}

/// Runs `gated_delta_chunked` for a committed prefix `state` and optional
/// speculative `tail`. When both run on the short serial `FP32_STATE` path over
/// the same split boundary (`tail.begin_at == state.commit_len`), executes them
/// in a single `EVAL_TAIL = true` kernel launch so speculative rows see the
/// exact FP32 carried state (`S_{t-1}_bf16 + delta_{t-1}_fp32`) that `w=1`
/// `gdn_step_carried` computes, while cutting GDN kernel launches in half.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_chunked_with_tail(
    ctx: &Ctx,
    qkv: RaggedTensor,
    z: Tensor,
    gates: Tensor,
    state: &RecurrentPool,
    tail: Option<&RecurrentPool>,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const BK_MAX_FLA: u32 = 128;
    let scan =
        y.rows <= ctx.tuning().ssm_gdn_scan_until() || SERIAL_SCAN.with(core::cell::Cell::get);
    if let Some(t) = tail
        && scan
        && state.fused_decay
        && k_dim <= BK_MAX_FLA
        && v_dim.is_multiple_of(32)
        && state.begin_at.is_absent()
        && !state.commit_len.is_absent()
        && t.begin_at.ptr == state.commit_len.ptr
        && t.commit_len.is_absent()
        && !t.write_state
        && t.snapshots.count == 0
        && t.slab.ptr == state.slab.ptr
        && t.slot_ids.ptr == state.slot_ids.ptr
    {
        return gated_delta_chunked_inner(
            ctx, qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, y, true,
        );
    }
    gated_delta_chunked_inner(
        ctx, qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, y, false,
    )?;
    if let Some(t) = tail {
        gated_delta_chunked_inner(
            ctx, qkv, z, gates, t, k_heads, v_heads, k_dim, v_dim, y, false,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_chunked_inner(
    ctx: &Ctx,
    qkv: RaggedTensor,
    z: Tensor,
    gates: Tensor,
    state: &RecurrentPool,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    y: &mut Tensor,
    eval_tail: bool,
) -> Result<(), Error> {
    const OP: &str = "ssm.gated_delta_chunked";

    const BK_MAX_FLA: u32 = 128;

    const BV_FLA: u32 = 128;

    const WARP_TILED_K_MAX: u32 = 256;

    const SCAN_WARPS: u32 = 4;

    let _ = z;
    dtype_dispatch!(OP, qkv.data.dtype, { Bf16 => () });
    debug_assert_eq!(gates.dtype, Dtype::F32, "`{OP}` reads an f32 decay row");
    // A short fire (a verify, a fold) scans its rows in order instead.
    let device = gdn_device(ctx);
    let scanned = eval_tail || SERIAL_SCAN.with(core::cell::Cell::get);
    let (fire_rows, snapshots) = (y.rows, state.snapshots.count > 0);
    let walk_of = |device: GdnDevice| {
        device.walk(
            fire_rows,
            GdnShape {
                k_heads,
                v_heads,
                k_dim,
                v_dim,
            },
            scanned,
            snapshots,
        )
    };
    if y.dtype == Dtype::Bf16 {
        // Narrowed for its gated norm: the tcgen05 walk lands bf16 itself;
        // any other walk lands f32 in a plane, cast after.
        let wide_y = Tensor::new(y.ptr, y.rows, y.width, Dtype::F32);
        let shape = Delta::of(OP, qkv.data, gates, &wide_y, k_heads, v_heads, k_dim, v_dim)?;
        #[cfg(feature = "cuda")]
        if walk_of(device) == GdnWalk::Tc5
            && gated_delta_chunked_tc5(ctx, OP, &shape, qkv, gates, state, y)?
        {
            return Ok(());
        }
        let _ = shape;
        // A staged window lands its rows past its base, within twice the
        // fire's rows.
        let plane_at = plane(ctx, OP, "attn.ssm_gdn_wide_out", 2 * y.elements())?;
        let mut wide = Tensor::new(plane_at, y.rows, y.width, Dtype::F32);
        gated_delta_chunked_inner(
            ctx, qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, &mut wide, eval_tail,
        )?;
        let width = stated(OP, y.width)?;
        let rows = nonzero(OP, "rows", y.rows)?;
        return ctx.fire(
            OP,
            Fire::at(kernel(GDN_CHUNK_SM80, "::pie::ssm::gdn_narrow_rows")).apply(Launch::grid(
                [rows, y.width.div_ceil(4 * 128), 1],
                [128, 1, 1],
            )),
            &[wide.arg(), y.arg(), width.arg(), ctx.stage()],
        );
    }
    debug_assert_eq!(y.dtype, Dtype::F32, "`{OP}` lands an f32 accumulator");
    let shape = Delta::of(OP, qkv.data, gates, y, k_heads, v_heads, k_dim, v_dim)?;
    let lanes = requests(OP, qkv)?;
    let rows = state.rows(OP, state.slab, state.slot_stride_elems, v_heads)?;
    let walk = match walk_of(device) {
        #[cfg(feature = "cuda")]
        GdnWalk::Tc5 if gated_delta_chunked_tc5(ctx, OP, &shape, qkv, gates, state, y)? => {
            return Ok(());
        }
        // (a fire the tcgen05 walk declines walks as a device without it)
        GdnWalk::Tc5 => walk_of(GdnDevice {
            tc5: false,
            ..device
        }),
        walk => walk,
    };
    if let GdnWalk::Fused(bv) = walk
        && rows.keeps(8)
        && [qkv.data.ptr, y.ptr, state.slab.ptr]
            .iter()
            .all(|&at| aligned16(at))
    {
        return gated_delta_chunked_fla(ctx, OP, &shape, qkv, gates, state, y, bv);
    }
    let staged = shape.stage(ctx, OP, qkv.data, gates, StagePlanes::Chunk)?;
    let [snap, snap_rows, snap_slots] = state.snapshots.args();
    if walk == GdnWalk::Split {
        return gated_delta_chunked_split(ctx, OP, &shape, &staged, qkv, state, y);
    }
    if k_dim <= BK_MAX_FLA && v_dim.is_multiple_of(32) && state.fused_decay {
        const BV_FAST: u32 = 32;
        seated(OP, state, "gdn_chunked_fla", true, true, true)?;
        let entry = if eval_tail {
            "::pie::ssm::gdn_chunked_fla<::pie::ssm::state_bf16, 32, 128, true, true>"
        } else {
            "::pie::ssm::gdn_chunked_fla<::pie::ssm::state_bf16, 32, 128, true, false>"
        };
        return ctx.fire(
            OP,
            Fire::at(kernel(GDN_CHUNK, entry)).apply(
                Launch::grid([v_dim / BV_FAST, lanes, v_heads], [BV_FAST, 1, 1])
                    .smem(2 * BK_MAX_FLA * FLOAT),
            ),
            &[
                ArgValue::Ptr(staged.q_norm),
                ArgValue::Ptr(staged.k_norm),
                ArgValue::Ptr(staged.v),
                ArgValue::Ptr(staged.g_log),
                ArgValue::Ptr(staged.beta),
                rows.arg(),
                qkv.indptr.arg(),
                y.arg(),
                stated(OP, k_heads)?.arg(),
                stated(OP, v_heads)?.arg(),
                stated(OP, k_dim)?.arg(),
                stated(OP, v_dim)?.arg(),
                state.write_state.arg(),
                state.commit_len.arg(),
                state.write_state_mask.arg(),
                state.begin_at.arg(),
                state.fused_decay.arg(),
                snap,
                snap_rows,
                snap_slots,
                ctx.stage(),
            ],
        );
    }
    if k_dim <= BK_MAX_FLA && v_dim.is_multiple_of(BV_FLA) {
        seated(OP, state, "gdn_chunked_fla", true, true, true)?;
        return ctx.fire(
            OP,
            Fire::at(kernel(
                GDN_CHUNK,
                "::pie::ssm::gdn_chunked_fla<::pie::ssm::state_bf16, 128, 128>",
            ))
            .apply(
                Launch::grid([v_dim / BV_FLA, lanes, v_heads], [BV_FLA, 1, 1])
                    .smem(2 * BK_MAX_FLA * FLOAT),
            ),
            &[
                ArgValue::Ptr(staged.q_norm),
                ArgValue::Ptr(staged.k_norm),
                ArgValue::Ptr(staged.v),
                ArgValue::Ptr(staged.g_log),
                ArgValue::Ptr(staged.beta),
                rows.arg(),
                qkv.indptr.arg(),
                y.arg(),
                stated(OP, k_heads)?.arg(),
                stated(OP, v_heads)?.arg(),
                stated(OP, k_dim)?.arg(),
                stated(OP, v_dim)?.arg(),
                state.write_state.arg(),
                state.commit_len.arg(),
                state.write_state_mask.arg(),
                state.begin_at.arg(),
                state.fused_decay.arg(),
                snap,
                snap_rows,
                snap_slots,
                ctx.stage(),
            ],
        );
    }
    if state.snapshots.count > 0 {
        return Err(refuse(
            OP,
            "this fire lands state snapshots and the warp-tiled scan has no seat for them",
        ));
    }

    if k_dim <= WARP_TILED_K_MAX {
        seated(OP, state, "gdn_chunked_warp_tiled", true, true, true)?;
        return ctx.fire(
            OP,
            Fire::at(kernel(
                GDN_CHUNK,
                "::pie::ssm::gdn_chunked_warp_tiled<::pie::ssm::state_bf16, false>",
            ))
            .apply(Launch::grid(
                [lanes, v_heads, v_dim.div_ceil(SCAN_WARPS)],
                [SCAN_WARPS * WARP, 1, 1],
            )),
            &[
                ArgValue::Ptr(staged.q_norm),
                ArgValue::Ptr(staged.k_norm),
                ArgValue::Ptr(staged.v),
                ArgValue::Ptr(staged.g_log),
                ArgValue::Ptr(staged.beta),
                rows.arg(),
                qkv.indptr.arg(),
                y.arg(),
                stated(OP, k_heads)?.arg(),
                stated(OP, v_heads)?.arg(),
                stated(OP, k_dim)?.arg(),
                stated(OP, v_dim)?.arg(),
                state.write_state.arg(),
                state.commit_len.arg(),
                state.write_state_mask.arg(),
                state.begin_at.arg(),
                ctx.stage(),
            ],
        );
    }

    seated(OP, state, "gdn_chunked", false, false, false)?;
    let (q_norm, k_norm) = if v_heads == k_heads {
        (staged.q_norm, staged.k_norm)
    } else {
        let wide = shape.elems(v_heads, k_dim);
        let repeated = plane(ctx, OP, "attn.ssm_gdn_chunk_repeat", 2 * wide)?;
        let (q, k) = (repeated, repeated + wide * u64::from(FLOAT));
        for (src, dst) in [(staged.q_norm, q), (staged.k_norm, k)] {
            ctx.fire(
                OP,
                Fire::at(kernel(
                    GDN_PREP,
                    "::pie::ssm::repeat_heads_f32<::pie::ssm::f32>",
                ))
                .apply(Launch::grid([shape.n, v_heads, 1], [BLOCK, 1, 1])),
                &[
                    ArgValue::Ptr(src),
                    ArgValue::Ptr(dst),
                    stated(OP, k_heads)?.arg(),
                    stated(OP, v_heads)?.arg(),
                    stated(OP, k_dim)?.arg(),
                    stated(OP, v_heads / k_heads)?.arg(),
                    ctx.stage(),
                ],
            )?;
        }
        (q, k)
    };
    ctx.fire(
        OP,
        Fire::at(kernel(
            GDN_CHUNK,
            "::pie::ssm::gdn_chunked<::pie::ssm::state_bf16, false>",
        ))
        .apply(Launch::grid([lanes, v_heads, 1], [GDN_BLOCK, 1, 1]).smem(2 * k_dim * FLOAT)),
        &[
            ArgValue::Ptr(q_norm),
            ArgValue::Ptr(k_norm),
            ArgValue::Ptr(staged.v),
            ArgValue::Ptr(staged.g_log),
            ArgValue::Ptr(staged.beta),
            rows.arg(),
            qkv.indptr.arg(),
            y.arg(),
            stated(OP, v_heads)?.arg(),
            stated(OP, k_dim)?.arg(),
            stated(OP, v_dim)?.arg(),
            ctx.stage(),
        ],
    )
}

/// The scratch planes a gated-delta recurrence over at most `n` rows of
/// `lanes` lanes lays on `device`, by name, each at the most any fire of
/// it asks: the walk a fire of `n` rows takes ([`GdnDevice::walk`]), and
/// the staged scan of a fire short enough to scan in order (at most the
/// device's [`GdnDevice::scan_until`] rows) where that is another; a
/// step's staged planes (a fire of a row a lane, `lanes` rows at most)
/// where its widths do not walk it fused; the wide f32 landing of a walk
/// whose output is held bf16 (`narrowed`) where it lands f32. What its
/// dispatch states, so what a voxel fit counts beside the slabs a fire's
/// walk lays. A fire lands at most `snapshots` snapshot rows.
#[must_use]
pub(crate) fn stated_scratch(
    n: u32,
    lanes: u32,
    snapshots: u32,
    shape: GdnShape,
    device: GdnDevice,
    narrowed: bool,
) -> Vec<(&'static str, u64)> {
    const CH: u64 = 64;
    const F32: u64 = FLOAT as u64;
    let GdnShape {
        k_heads,
        v_heads,
        k_dim,
        v_dim,
    } = shape;
    let (kh, vh, kd, vd) = (
        u64::from(k_heads),
        u64::from(v_heads),
        u64::from(k_dim),
        u64::from(v_dim),
    );
    let staged = |planes: StagePlanes, n: u64| {
        let (qk, v, gates) = planes.names();
        [
            (qk, 2 * n * kh * kd * F32),
            (v, n * vh * vd * F32),
            (gates, 2 * n * vh * F32),
        ]
    };
    // A walk's planes at `rows` rows: what it lays of its own, and the wide
    // landing of an output held bf16, where it lands f32.
    let walked = |walk: GdnWalk, rows: u32| -> Vec<(&'static str, u64)> {
        let slots = |snapshots| {
            u64::from(crate::kernels_cuda::ssm_slots::chunk_slots(
                rows, lanes, snapshots,
            ))
        };
        let n = u64::from(rows);
        let padded = n + CH;
        let mut planes: Vec<(&'static str, u64)> = match walk {
            GdnWalk::Tc5 => Vec::new(),
            GdnWalk::Fused(_) => vec![
                ("attn.ssm_gdn_chunk_gcum", padded * vh * F32),
                ("attn.ssm_gdn_chunk_qn", padded * kh * kd * 2),
                ("attn.ssm_gdn_chunk_kn", padded * kh * kd * 2),
                ("attn.ssm_gdn_chunk_w", padded * vh * kd * 2),
                ("attn.ssm_gdn_chunk_u", padded * vh * vd * 2),
                ("attn.ssm_gdn_chunk_p", slots(snapshots) * vh * CH * CH * 2),
            ],
            // (it refuses a fire landing snapshots: its slots are the rows')
            GdnWalk::Split => (staged(StagePlanes::Chunk, n).into_iter())
                .chain([
                    ("attn.ssm_gdn_chunk_gcum", n * vh * F32),
                    ("attn.ssm_gdn_chunk_qb", padded * kh * kd * 2),
                    ("attn.ssm_gdn_chunk_kb", padded * kh * kd * 2),
                    ("attn.ssm_gdn_chunk_kt", slots(0) * kh * kd * CH * 2),
                    ("attn.ssm_gdn_chunk_w", padded * vh * kd * 2),
                    ("attn.ssm_gdn_chunk_u", padded * vh * vd * 2),
                    ("attn.ssm_gdn_chunk_vnt", slots(0) * vh * vd * CH * 2),
                    ("attn.ssm_gdn_chunk_hct", slots(0) * vh * vd * kd * 2),
                ])
                .collect(),
            GdnWalk::Staged => (staged(StagePlanes::Chunk, n).into_iter())
                .chain(
                    shape
                        .repeats_keys()
                        .then_some(("attn.ssm_gdn_chunk_repeat", 2 * n * vh * kd * F32)),
                )
                .collect(),
        };
        if narrowed && walk != GdnWalk::Tc5 {
            planes.push(("attn.ssm_gdn_wide_out", 2 * n * vh * vd * F32));
        }
        planes
    };
    let short = n.min(device.scan_until);
    let mut planes = walked(device.walk(n, shape, false, snapshots > 0), n);
    if short > 0 {
        planes.extend(walked(GdnWalk::Staged, short));
    }
    if !shape.steps_fused() {
        planes.extend(staged(StagePlanes::Step, u64::from(n.min(lanes))));
    }
    // each name at the most any fire asks of it
    let mut most: Vec<(&'static str, u64)> = Vec::new();
    for (name, bytes) in planes {
        match most.iter_mut().find(|(at, _)| *at == name) {
            Some((_, at)) => *at = (*at).max(bytes),
            None => most.push((name, bytes)),
        }
    }
    most
}

#[cfg(all(test, feature = "cuda", feature = "device"))]
mod tests {
    use super::*;

    /// A chunked gated-delta fire on this card lays, by name, what the
    /// ledger counts of it ([`stated_scratch`] on [`gdn_device`]): a size-
    /// only walk of a fire of `n` rows and of a fire short enough to scan in
    /// order (its lanes no more than its rows), each slab at the most either
    /// asks. haru's widths (16 key
    /// heads, 32 value heads, 128 wide), its audio part's extended run on
    /// an L40S (77936 rows of 512 lanes) among them; its output f32, and
    /// bf16 as a load narrowing it holds it.
    #[test]
    fn a_scan_lays_what_its_ledger_counts_on_this_card() {
        if !crate::device::present() {
            eprintln!("no device: skipping");
            return;
        }
        let mut device = crate::device::Context::bind(0, None).expect("a device context");
        let (major, minor) = device.capability();
        let measured = crate::chip::facts(
            u32::try_from(major).unwrap_or(0),
            u32::try_from(minor).unwrap_or(0),
            device.device().num_sm,
        );
        let keys = crate::stored::Keys::of(0, device.name());
        let (chip, _) = crate::chip::resolve_keyed(device.name(), &measured, None, &keys);
        device.set_tuning(crate::kernels_cuda::tuning::Tuning::of(&chip));
        let ctx = device.ctx();
        let shape = GdnShape {
            k_heads: 16,
            v_heads: 32,
            k_dim: 128,
            v_dim: 128,
        };
        let conv = 2 * shape.k_heads * shape.k_dim + shape.v_heads * shape.v_dim;
        let gdn = gdn_device(ctx);
        // A size-only walk of a fire of `rows` rows over `lanes` lanes: what
        // it lays, by name.
        let walk = |rows: u32, lanes: u32, out: Dtype| {
            let pool = RecurrentPool {
                slab: Tensor::new(
                    0,
                    lanes,
                    shape.v_heads * shape.k_dim * shape.v_dim,
                    Dtype::Bf16,
                ),
                slot_ids: Tensor::new(0, lanes, 1, Dtype::I32),
                slot_stride_elems: i64::from(shape.v_heads * shape.k_dim * shape.v_dim),
                conv_slab: Tensor::ABSENT,
                conv_stride: 0,
                write_state: true,
                write_state_mask: Tensor::ABSENT,
                commit_len: Tensor::ABSENT,
                begin_at: Tensor::ABSENT,
                fused_decay: false,
                segments: crate::kernels_cuda::Segments::ONE,
                snapshots: crate::kernels_cuda::Snapshots::NONE,
            };
            crate::sizing::begin();
            gated_delta_chunked(
                ctx,
                RaggedTensor {
                    data: Tensor::new(0, rows, conv, Dtype::Bf16),
                    indptr: Tensor::new(0, lanes + 1, 1, Dtype::I32),
                },
                Tensor::ABSENT,
                Tensor::new(0, rows, 2 * shape.v_heads, Dtype::F32),
                &pool,
                shape.k_heads,
                shape.v_heads,
                shape.k_dim,
                shape.v_dim,
                &mut Tensor::new(0, rows, shape.v_heads * shape.v_dim, out),
            )
            .expect("a size-only walk lays its planes");
            crate::sizing::end().slabs
        };
        for (rows, lanes, out) in [
            (77_936, 512, Dtype::F32),
            (77_936, 512, Dtype::Bf16),
            (4096, 4, Dtype::F32),
            (24, 4, Dtype::F32),
        ] {
            // (a fire short enough to scan in order: a row a lane at most)
            let short = rows.min(gdn.scan_until).max(1);
            let mut laid = std::collections::BTreeMap::<&str, u64>::new();
            for (name, bytes) in
                walk(rows, lanes, out)
                    .into_iter()
                    .chain(walk(short, short.min(lanes), out))
            {
                let most = laid.entry(name).or_insert(0);
                *most = (*most).max(u64::try_from(bytes).unwrap_or(u64::MAX));
            }
            let counted: std::collections::BTreeMap<&str, u64> =
                stated_scratch(rows, lanes, 0, shape, gdn, out == Dtype::Bf16)
                    .into_iter()
                    .collect();
            assert_eq!(
                laid, counted,
                "{rows} rows of {lanes} lanes, {out:?} out, on {gdn:?}"
            );
        }
    }
}
