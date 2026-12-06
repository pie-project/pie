//! Host-only: chunked Gated Delta Net host launcher (`ssm/gdn_chunk.cu`).

use super::*;
use crate::kernels_cuda::jit::kernel;

const GDN_CHUNK: &str = "ssm/gdn_chunk.cu";

const GDN_CHUNK_SM80: &str = "ssm/gdn_chunk_sm80.cu";

/// The value columns one block of the chunked scan carries: half a head,
/// so a lone long request still spreads over twice its heads' blocks. A
/// captured fire states its bucket's lanes, not the live ones, so the width
/// cannot follow the batch.
const SCAN_BV: u32 = 64;

/// A quarter head a block, where a block cannot hold half a head's scan
/// (99 KiB: an RTX 30/40/50, an A40, an L4, a DGX Spark).
const SCAN_BV_NARROW: u32 = 32;

/// The shared memory one block of the chunked scan holds at key width
/// `k_dim` and `bv` value columns: its prep is smaller.
const fn scan_smem_at(k_dim: u32, bv: u32) -> u32 {
    const CH: u32 = 64;
    const LD: u32 = 136;
    const LDC: u32 = 72;
    let ldv = bv + 8;
    (3 * CH * LD + CH * ldv + CH * LDC + k_dim * ldv + 2 * CH * ldv) * 2 + 2 * CH * FLOAT
}

/// The value columns a 128-wide prefill's two-launch scan takes a block,
/// where the profile turns the scan on and this device's blocks can opt
/// into its shared memory at half a head, else a quarter.
fn fused_scan(ctx: &Ctx, k_dim: u32) -> Option<u32> {
    if !ctx.tuning().ssm_gdn_fused_scan() {
        return None;
    }
    let cap = ctx.smem_per_block_optin()?;
    [SCAN_BV, SCAN_BV_NARROW]
        .into_iter()
        .find(|&bv| cap >= scan_smem_at(k_dim, bv))
}

/// Whether a prefill of the gated delta rule at key width `k_dim` lands its
/// state snapshots on this device: the two-launch scan and the serial walk
/// seat them, the wmma launches and the tcgen05 walk do not.
#[must_use]
pub fn gdn_lands_snapshots(ctx: &Ctx, k_dim: u32) -> bool {
    k_dim == 128 && fused_scan(ctx, k_dim).is_some()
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
    use crate::kernels_cuda::linear::gemm_sm100::{Map, encode, supported};
    use cudarc::driver::sys as dr;
    const GDN_CHUNK_SM100: &str = "ssm/gdn_chunk_sm100.cu";
    /// `pie::ssm::sm100::smem_bytes()`.
    const SMEM: u32 = 213_504 + 1024;
    if !(supported()
        && ctx.tuning().ssm_gdn_tc5()
        && shape.k_dim == 128
        && shape.v_dim == 128
        && shape.v_heads.is_multiple_of(shape.k_heads.max(1))
        && (shape.conv_dim * 2).is_multiple_of(16)
        && aligned16(qkv.data.ptr)
        && aligned16(y.ptr)
        && state.slot_stride_elems > 0
        && state.snapshots.count == 0)
    {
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
    // A snapshot cuts a lane's chunk where it lands: one more chunk slot each.
    let slots = shape.n.div_ceil(CH) + lanes + state.snapshots.count;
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
    let scan = y.rows <= ctx.tuning().ssm_gdn_scan_until() || SERIAL_SCAN.with(core::cell::Cell::get);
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
    let scan = eval_tail || y.rows <= ctx.tuning().ssm_gdn_scan_until();
    if y.dtype == Dtype::Bf16 {
        // Narrowed for its gated norm: the tcgen05 walk lands bf16 itself;
        // any other walk lands f32 in a plane, cast after.
        let wide_y = Tensor::new(y.ptr, y.rows, y.width, Dtype::F32);
        let shape = Delta::of(OP, qkv.data, gates, &wide_y, k_heads, v_heads, k_dim, v_dim)?;
        #[cfg(feature = "cuda")]
        if k_dim == 128
            && v_dim == 128
            && !SERIAL_SCAN.with(core::cell::Cell::get)
            && !scan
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
    let wide =
        k_dim == BK_MAX_FLA && v_dim == BV_FLA && !SERIAL_SCAN.with(core::cell::Cell::get) && !scan;
    #[cfg(feature = "cuda")]
    if wide && gated_delta_chunked_tc5(ctx, OP, &shape, qkv, gates, state, y)? {
        return Ok(());
    }
    let scan_bv = if wide { fused_scan(ctx, k_dim) } else { None };
    let fused = scan_bv.is_some();
    if let Some(bv) = scan_bv
        && shape.conv_dim.is_multiple_of(8)
        && (k_heads * k_dim).is_multiple_of(8)
        && rows.keeps(8)
        && [qkv.data.ptr, y.ptr, state.slab.ptr]
            .iter()
            .all(|&at| aligned16(at))
    {
        return gated_delta_chunked_fla(ctx, OP, &shape, qkv, gates, state, y, bv);
    }
    let staged = shape.stage(ctx, OP, qkv.data, gates, StagePlanes::Chunk)?;
    let [snap, snap_rows, snap_slots] = state.snapshots.args();
    if wide && !fused {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A B200 or H100 block opts into 227 KiB, an A100 into 163 KiB; an
    /// RTX 30/40/50 or a DGX Spark into 99 KiB, short of the scan.
    #[test]
    fn the_scan_fits_a_datacenter_block_and_not_a_99_kib_one() {
        assert!(scan_smem_at(128, SCAN_BV) <= 232_448);
        assert!(scan_smem_at(128, SCAN_BV) <= 166_912);
        assert!(scan_smem_at(128, SCAN_BV) > 101_376);
        assert!(scan_smem_at(128, SCAN_BV_NARROW) <= 101_376);
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[allow(unsafe_code)]
    #[test]
    fn gdn_chunked_serial_rollback_and_w1_parity() {
        if !crate::device::ctx::present() {
            return;
        }
        let dev = crate::device::ctx::Context::bind(0, None).expect("bind cuda device");
        let k_heads = 2u32;
        let v_heads = 4u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim; // 1024
        let state_elems = (v_heads * k_dim * v_dim) as usize;

        // Size and place every scratch slab needed by `gated_delta_chunked_serial` and `gated_delta`.
        let sizing_slab = {
            let dummy = Tensor::new(256, 2, conv_dim, Dtype::Bf16);
            let dummy_ind = Tensor::new(256, 2, 1, Dtype::I32);
            let dummy_gates = Tensor::new(256, 2, 2 * v_heads, Dtype::F32);
            let mut dummy_y = Tensor::new(256, 2, v_heads * v_dim, Dtype::F32);
            let dummy_pool = RecurrentPool {
                slab: Tensor::new(256, 1, state_elems as u32, Dtype::Bf16),
                slot_ids: Tensor::new(256, 1, 1, Dtype::I32),
                slot_stride_elems: state_elems as i64,
                conv_slab: Tensor::ABSENT,
                conv_stride: 0,
                write_state: true,
                commit_len: Tensor::ABSENT,
                write_state_mask: Tensor::ABSENT,
                begin_at: Tensor::ABSENT,
                fused_decay: false,
                snapshots: crate::kernels_cuda::Snapshots::NONE,
                segments: crate::kernels_cuda::Segments::ONE,
            };
            crate::kernels_cuda::sizing::begin();
            let _ = gated_delta_chunked_serial(
                dev.ctx(),
                RaggedTensor { data: dummy, indptr: dummy_ind },
                Tensor::ABSENT,
                dummy_gates,
                &dummy_pool,
                k_heads, v_heads, k_dim, v_dim,
                &mut dummy_y,
            );
            let _ = crate::kernels_cuda::ssm::gated_delta(
                dev.ctx(),
                Tensor::new(256, 1, conv_dim, Dtype::Bf16),
                Tensor::ABSENT,
                Tensor::new(256, 1, 2 * v_heads, Dtype::F32),
                &dummy_pool,
                k_heads, v_heads, k_dim, v_dim,
                &mut Tensor::new(256, 1, v_heads * v_dim, Dtype::F32),
            );
            let placed = crate::kernels_cuda::sizing::end().placed();
            let buf = crate::device::alloc::Buffer::zeroed(
                crate::kernels_cuda::jit::Slabs::placed_bytes(&placed).max(256),
            )
            .unwrap();
            unsafe {
                crate::kernels_cuda::jit::Slabs::place(
                    buf.ptr() as *mut core::ffi::c_void,
                    &placed,
                );
            }
            buf
        };
        let _keep_scratch = &sizing_slab;

        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
        };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };
        let u16_bytes = |v: &[u16]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let i32_bytes = |v: &[i32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let bytes_to_u16 = |b: &[u8]| -> Vec<u16> {
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let bytes_to_f32 = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // Initial non-zero BF16 state + 8 steps of (good_tok, rejected_draft) pairs.
        let init_state: Vec<u16> = (0..state_elems)
            .map(|i| f32_to_bf16((((i * 37 + 13) % 97) as f32 - 48.0) * 0.01))
            .collect();

        for fused_decay in [false, true] {
            let mut s_clean_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
            let mut s_roll_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
            let mut s_step_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
            let mut s_carried_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
            s_clean_buf.write(0, &u16_bytes(&init_state)).unwrap();
            s_roll_buf.write(0, &u16_bytes(&init_state)).unwrap();
            s_step_buf.write(0, &u16_bytes(&init_state)).unwrap();
            s_carried_buf.write(0, &u16_bytes(&init_state)).unwrap();

            // Dummy zeroed buffers for `GdnGated` (unused by `gdn_step_carried` when `Carry::lanes == 0` / `n == 0`)
            let ba_dummy = crate::device::alloc::Buffer::zeroed((2 * v_heads as usize) * 2).unwrap();
            let dt_bias_dummy = crate::device::alloc::Buffer::zeroed((v_heads as usize) * 2).unwrap();
            let a_log_dummy = crate::device::alloc::Buffer::zeroed((v_heads as usize) * 4).unwrap();
            let gated_dummy = crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba_dummy.ptr(), 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: Tensor::new(dt_bias_dummy.ptr(), v_heads, 1, Dtype::Bf16),
                a_log: Tensor::new(a_log_dummy.ptr(), v_heads, 1, Dtype::F32),
            };
            let carry_empty = crate::kernels_cuda::ssm::Carry {
                lanes: 0,
                pages: 0,
                replay_spans: 0,
                commit_len: 0,
                plane_off: [0; 4],
                plane_stride: [0; 4],
                page_tokens: 1,
                pad: 0,
                split: 0,
                lane_rows: 0,
            };

            let mut slot_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
            slot_buf.write(0, &i32_bytes(&[0])).unwrap();
            let slot_t = Tensor::new(slot_buf.ptr(), 1, 1, Dtype::I32);

            let mut ind1_buf = crate::device::alloc::Buffer::zeroed(8).unwrap();
            ind1_buf.write(0, &i32_bytes(&[0, 1])).unwrap();
            let ind1_t = Tensor::new(ind1_buf.ptr(), 2, 1, Dtype::I32);

            let mut ind2_buf = crate::device::alloc::Buffer::zeroed(8).unwrap();
            ind2_buf.write(0, &i32_bytes(&[0, 2])).unwrap();
            let ind2_t = Tensor::new(ind2_buf.ptr(), 2, 1, Dtype::I32);

            let mut commit1_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
            commit1_buf.write(0, &i32_bytes(&[1])).unwrap();
            let commit1_t = Tensor::new(commit1_buf.ptr(), 1, 1, Dtype::I32);

            let mut max_y_rollback_diff = 0.0f32;
            let mut max_y_step_vs_scan_diff = 0.0f32;
            let mut max_y_carried_vs_scan_diff = 0.0f32;

            for step in 0..8usize {
                let mut qkv2 = vec![0u16; 2 * conv_dim as usize];
                for r in 0..2 {
                    for c in 0..conv_dim as usize {
                        // Make row 1 (rejected draft) wildly different from row 0!
                        let v = if r == 0 {
                            (((step * 101 + c * 19 + 5) % 89) as f32 - 44.0) * 0.03
                        } else {
                            (((step * 211 + c * 43 + 17) % 83) as f32 - 41.0) * 0.25
                        };
                        qkv2[r * conv_dim as usize + c] = f32_to_bf16(v);
                    }
                }
                let mut gates2 = vec![0.0f32; 2 * 2 * v_heads as usize];
                for r in 0..2 {
                    for h in 0..v_heads as usize {
                        // g_log in [-0.5, -0.05], beta in [0.1, 0.9]
                        let g = if r == 0 {
                            -0.05 - ((step * 7 + h * 13) % 10) as f32 * 0.04
                        } else {
                            -1.5 - (h as f32) * 0.2
                        };
                        let b = if r == 0 {
                            0.2 + ((step * 5 + h * 11) % 7) as f32 * 0.1
                        } else {
                            0.95
                        };
                        gates2[r * 2 * v_heads as usize + h] = g;
                        gates2[r * 2 * v_heads as usize + v_heads as usize + h] = b;
                    }
                }

                let mut qkv_buf = crate::device::alloc::Buffer::zeroed(qkv2.len() * 2).unwrap();
                let mut gates_buf = crate::device::alloc::Buffer::zeroed(gates2.len() * 4).unwrap();
                qkv_buf.write(0, &u16_bytes(&qkv2)).unwrap();
                gates_buf.write(0, &f32_bytes(&gates2)).unwrap();

                let qkv1_t = Tensor::new(qkv_buf.ptr(), 1, conv_dim, Dtype::Bf16);
                let qkv2_t = Tensor::new(qkv_buf.ptr(), 2, conv_dim, Dtype::Bf16);
                let gates1_t = Tensor::new(gates_buf.ptr(), 1, 2 * v_heads, Dtype::F32);
                let gates2_t = Tensor::new(gates_buf.ptr(), 2, 2 * v_heads, Dtype::F32);

                let y_clean_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
                let y_roll_buf = crate::device::alloc::Buffer::zeroed((2 * v_heads * v_dim) as usize * 4).unwrap();
                let y_step_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
                let y_carried_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
                let mut y_clean_t = Tensor::new(y_clean_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
                let mut y_roll_t = Tensor::new(y_roll_buf.ptr(), 2, v_heads * v_dim, Dtype::F32);
                let mut y_step_t = Tensor::new(y_step_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
                let mut y_carried_t = Tensor::new(y_carried_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);

                // (A) Clean 1-token serial scan (never saw rejected draft row 1)
                let pool_clean = RecurrentPool {
                    slab: Tensor::new(s_clean_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
                    slot_ids: slot_t,
                    slot_stride_elems: state_elems as i64,
                    conv_slab: Tensor::ABSENT,
                    conv_stride: 0,
                    write_state: true,
                    commit_len: Tensor::ABSENT,
                    write_state_mask: Tensor::ABSENT,
                    begin_at: Tensor::ABSENT,
                    fused_decay,
                    snapshots: crate::kernels_cuda::Snapshots::NONE,
                    segments: crate::kernels_cuda::Segments::ONE,
                };
                gated_delta_chunked_serial(
                    dev.ctx(),
                    RaggedTensor { data: qkv1_t, indptr: ind1_t },
                    Tensor::ABSENT,
                    gates1_t,
                    &pool_clean,
                    k_heads, v_heads, k_dim, v_dim,
                    &mut y_clean_t,
                ).expect("clean serial");

                // (B) 2-row verify with commit_len=1 + tail (row 1 rejected & rolled back)
                let pool_roll_commit = RecurrentPool {
                    slab: Tensor::new(s_roll_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
                    commit_len: commit1_t,
                    ..pool_clean
                };
                let pool_roll_tail = RecurrentPool {
                    slab: Tensor::new(s_roll_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
                    write_state: false,
                    commit_len: Tensor::ABSENT,
                    begin_at: commit1_t,
                    ..pool_clean
                };
                gated_delta_chunked_serial(
                    dev.ctx(),
                    RaggedTensor { data: qkv2_t, indptr: ind2_t },
                    Tensor::ABSENT,
                    gates2_t,
                    &pool_roll_commit,
                    k_heads, v_heads, k_dim, v_dim,
                    &mut y_roll_t,
                ).expect("rollback commit");
                gated_delta_chunked_serial(
                    dev.ctx(),
                    RaggedTensor { data: qkv2_t, indptr: ind2_t },
                    Tensor::ABSENT,
                    gates2_t,
                    &pool_roll_tail,
                    k_heads, v_heads, k_dim, v_dim,
                    &mut y_roll_t,
                ).expect("rollback tail");

                // (C) Decode step kernel (w=1 `gdn_step_fused`, double-rounding)
                let pool_step = RecurrentPool {
                    slab: Tensor::new(s_step_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
                    ..pool_clean
                };
                crate::kernels_cuda::ssm::gated_delta(
                    dev.ctx(),
                    qkv1_t,
                    Tensor::ABSENT,
                    gates1_t,
                    &pool_step,
                    k_heads, v_heads, k_dim, v_dim,
                    &mut y_step_t,
                ).expect("decode step");

                // (D) Real w=1 decode kernel on Qwen3.5-9B (`gdn_step_carried`, single-round FP32)
                let pool_carried = RecurrentPool {
                    slab: Tensor::new(s_carried_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
                    ..pool_clean
                };
                crate::kernels_cuda::ssm::gated_delta_carried(
                    dev.ctx(),
                    qkv1_t,
                    gates1_t,
                    &pool_carried,
                    k_heads, v_heads, k_dim, v_dim,
                    &mut y_carried_t,
                    gated_dummy,
                    &carry_empty,
                ).expect("decode step carried");

                crate::device::ctx::sync(dev.stream()).unwrap();

                let mut yc_b = vec![0u8; (v_heads * v_dim) as usize * 4];
                let mut yr_b = vec![0u8; (2 * v_heads * v_dim) as usize * 4];
                let mut ys_b = vec![0u8; (v_heads * v_dim) as usize * 4];
                let mut yk_b = vec![0u8; (v_heads * v_dim) as usize * 4];
                y_clean_buf.read(0, &mut yc_b).unwrap();
                y_roll_buf.read(0, &mut yr_b).unwrap();
                y_step_buf.read(0, &mut ys_b).unwrap();
                y_carried_buf.read(0, &mut yk_b).unwrap();
                let yc = bytes_to_f32(&yc_b);
                let yr = bytes_to_f32(&yr_b);
                let ys = bytes_to_f32(&ys_b);
                let yk = bytes_to_f32(&yk_b);

                for i in 0..yc.len() {
                    // row 0 after rollback must be BIT-EXACT to clean serial scan!
                    assert_eq!(
                        yc[i].to_bits(),
                        yr[i].to_bits(),
                        "rollback corrupted row 0 (fused_decay={fused_decay}, step={step}, i={i}): clean={} roll={}",
                        yc[i], yr[i]
                    );
                    max_y_rollback_diff = max_y_rollback_diff.max((yc[i] - yr[i]).abs());
                    max_y_step_vs_scan_diff = max_y_step_vs_scan_diff.max((ys[i] - yc[i]).abs());
                    max_y_carried_vs_scan_diff = max_y_carried_vs_scan_diff.max((yk[i] - yc[i]).abs());
                }
            }

            let mut sc_b = vec![0u8; state_elems * 2];
            let mut sr_b = vec![0u8; state_elems * 2];
            let mut ss_b = vec![0u8; state_elems * 2];
            let mut sk_b = vec![0u8; state_elems * 2];
            s_clean_buf.read(0, &mut sc_b).unwrap();
            s_roll_buf.read(0, &mut sr_b).unwrap();
            s_step_buf.read(0, &mut ss_b).unwrap();
            s_carried_buf.read(0, &mut sk_b).unwrap();
            let sc = bytes_to_u16(&sc_b);
            let sr = bytes_to_u16(&sr_b);
            let ss = bytes_to_u16(&ss_b);
            let sk = bytes_to_u16(&sk_b);

            // final recurrent state after 8 rollback steps must be BIT-EXACT to clean!
            assert_eq!(sc, sr, "recurrent state after rollback diverged from clean (fused_decay={fused_decay})");

            let state_step_vs_scan_max = sc
                .iter()
                .zip(&ss)
                .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
                .fold(0.0f32, f32::max);
            let state_step_vs_scan_mismatches = sc.iter().zip(&ss).filter(|(a, b)| a != b).count();
            let state_carried_vs_scan_max = sc
                .iter()
                .zip(&sk)
                .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
                .fold(0.0f32, f32::max);
            let state_carried_vs_scan_mismatches = sc.iter().zip(&sk).filter(|(a, b)| a != b).count();
            eprintln!(
                "GDN parity (fused_decay={fused_decay}): rollback_y_max={max_y_rollback_diff:.6e} \
                 rollback_state=BIT_EXACT | gdn_step_fused_vs_scan: y_max={max_y_step_vs_scan_diff:.6e}, \
                 state_max={state_step_vs_scan_max:.6e} ({state_step_vs_scan_mismatches}/{state_elems} bf16 bits differ) | \
                 gdn_step_carried_vs_scan: y_max={max_y_carried_vs_scan_diff:.6e}, \
                 state_max={state_carried_vs_scan_max:.6e} ({state_carried_vs_scan_mismatches}/{state_elems} bf16 bits differ)"
            );
            if fused_decay {
                assert!(
                    max_y_carried_vs_scan_diff <= 1e-6,
                    "gdn_chunked_fla(FP32_STATE) diverged from real w=1 gdn_step_carried: y_max={max_y_carried_vs_scan_diff}"
                );
                assert_eq!(
                    state_carried_vs_scan_mismatches, 0,
                    "gdn_chunked_fla(FP32_STATE) state diverged from real w=1 gdn_step_carried: \
                     state_max={state_carried_vs_scan_max} ({state_carried_vs_scan_mismatches}/{state_elems} bf16 bits differ)"
                );
            }
        }
    }

    /// verifies the `T=2` chunked `gdn_chunked_fla` (`FP32_STATE=true`)
    /// path against two consecutive `gdn_step_carried` (`w=1`) steps, BOTH from a
    /// non-zero committed state AND starting from a real non-empty `Carry` buffer
    /// (`replay = 1` uncommitted carried row folded alongside the next two steps).
    #[test]
    #[allow(unsafe_code)]
    fn gdn_chunked_t2_matches_two_gdn_step_carried_steps_with_nonempty_carry() {
        if crate::device::ctx::count() == 0 {
            return;
        }
        let dev = crate::device::ctx::Context::bind(0, None).expect("bind cuda device");
        let k_heads = 2u32;
        let v_heads = 4u32;
        let k_dim = 128u32;
        let v_dim = 128u32;
        let conv_dim = 2 * k_heads * k_dim + v_heads * v_dim;
        let state_elems = (v_heads * k_dim * v_dim) as usize;

        // Size and place scratch slabs for T<=3 chunked serial scan.
        let sizing_slab = {
            let dummy = Tensor::new(256, 3, conv_dim, Dtype::Bf16);
            let dummy_ind = Tensor::new(256, 2, 1, Dtype::I32);
            let dummy_gates = Tensor::new(256, 3, 2 * v_heads, Dtype::F32);
            let mut dummy_y = Tensor::new(256, 3, v_heads * v_dim, Dtype::F32);
            let dummy_pool = RecurrentPool {
                slab: Tensor::new(256, 1, state_elems as u32, Dtype::Bf16),
                slot_ids: Tensor::new(256, 1, 1, Dtype::I32),
                slot_stride_elems: state_elems as i64,
                conv_slab: Tensor::ABSENT,
                conv_stride: 0,
                write_state: true,
                commit_len: Tensor::ABSENT,
                write_state_mask: Tensor::ABSENT,
                begin_at: Tensor::ABSENT,
                fused_decay: true,
                snapshots: crate::kernels_cuda::Snapshots::NONE,
                segments: crate::kernels_cuda::Segments::ONE,
            };
            crate::kernels_cuda::sizing::begin();
            let _ = gated_delta_chunked_serial(
                dev.ctx(),
                RaggedTensor { data: dummy, indptr: dummy_ind },
                Tensor::ABSENT,
                dummy_gates,
                &dummy_pool,
                k_heads, v_heads, k_dim, v_dim,
                &mut dummy_y,
            );
            let placed = crate::kernels_cuda::sizing::end().placed();
            let buf = crate::device::alloc::Buffer::zeroed(
                crate::kernels_cuda::jit::Slabs::placed_bytes(&placed).max(256),
            )
            .unwrap();
            unsafe {
                crate::kernels_cuda::jit::Slabs::place(
                    buf.ptr() as *mut core::ffi::c_void,
                    &placed,
                );
            }
            buf
        };
        let _keep_scratch = &sizing_slab;

        let f32_to_bf16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            (round >> 16) as u16
        };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let u16_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let u64_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let bytes_to_f32 = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let bytes_to_u16 = |b: &[u8]| -> Vec<u16> {
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        // Non-zero initial committed state
        let init_state: Vec<u16> = (0..state_elems)
            .map(|i| f32_to_bf16((((i * 41 + 17) % 97) as f32 - 48.0) * 0.015))
            .collect();

        // Build 3 deterministic tokens: tok0 (carried row), tok1, tok2
        let mut qkv3 = vec![0u16; 3 * conv_dim as usize];
        for r in 0..3usize {
            for c in 0..conv_dim as usize {
                let v = (((r * 131 + c * 23 + 7) % 89) as f32 - 44.0) * 0.03;
                qkv3[r * conv_dim as usize + c] = f32_to_bf16(v);
            }
        }
        // Build `ba`, `dt_bias`, `a_log` and compute `gates` via `gdn_gates` so
        // `gdn_step_carried`'s carried-row `gdn_log_gate(ba)` matches `gates` bit-for-bit!
        let mut ba3 = vec![0u16; 3 * (2 * v_heads as usize)];
        for r in 0..3usize {
            for h in 0..v_heads as usize {
                let b_val = ((r * 5 + h * 7) as f32 - 4.0) * 0.25;
                let a_val = ((r * 3 + h * 11) as f32 - 5.0) * 0.2;
                ba3[r * (2 * v_heads as usize) + h] = f32_to_bf16(b_val);
                ba3[r * (2 * v_heads as usize) + v_heads as usize + h] = f32_to_bf16(a_val);
            }
        }
        let dt_bias_h: Vec<u16> = (0..v_heads as usize)
            .map(|h| f32_to_bf16(-0.5 + (h as f32) * 0.15))
            .collect();
        let a_log_h: Vec<f32> = (0..v_heads as usize)
            .map(|h| -1.2 + (h as f32) * 0.2)
            .collect();

        let mut qkv3_buf = crate::device::alloc::Buffer::zeroed(qkv3.len() * 2).unwrap();
        let mut ba3_buf = crate::device::alloc::Buffer::zeroed(ba3.len() * 2).unwrap();
        let mut dt_bias_buf = crate::device::alloc::Buffer::zeroed(dt_bias_h.len() * 2).unwrap();
        let mut a_log_buf = crate::device::alloc::Buffer::zeroed(a_log_h.len() * 4).unwrap();
        let gates3_buf = crate::device::alloc::Buffer::zeroed(3 * (2 * v_heads as usize) * 4).unwrap();
        qkv3_buf.write(0, &u16_bytes(&qkv3)).unwrap();
        ba3_buf.write(0, &u16_bytes(&ba3)).unwrap();
        dt_bias_buf.write(0, &u16_bytes(&dt_bias_h)).unwrap();
        a_log_buf.write(0, &f32_bytes(&a_log_h)).unwrap();

        let ba3_t = Tensor::new(ba3_buf.ptr(), 3, 2 * v_heads, Dtype::Bf16);
        let dt_bias_t = Tensor::new(dt_bias_buf.ptr(), v_heads, 1, Dtype::Bf16);
        let a_log_t = Tensor::new(a_log_buf.ptr(), v_heads, 1, Dtype::F32);
        let mut gates3_t = Tensor::new(gates3_buf.ptr(), 3, 2 * v_heads, Dtype::F32);
        crate::kernels_cuda::ssm::gdn_gates(dev.ctx(), ba3_t, dt_bias_t, a_log_t, &mut gates3_t)
            .expect("gdn_gates");

        let mut slot_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
        slot_buf.write(0, &i32_bytes(&[0])).unwrap();
        let slot_t = Tensor::new(slot_buf.ptr(), 1, 1, Dtype::I32);

        // ---- Part 1: Direct T=2 chunked (`tok0, tok1`) vs two consecutive `gdn_step_carried` steps ----
        let mut s_t2_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
        let mut s_w1_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
        s_t2_buf.write(0, &u16_bytes(&init_state)).unwrap();
        s_w1_buf.write(0, &u16_bytes(&init_state)).unwrap();

        let mut ind2_buf = crate::device::alloc::Buffer::zeroed(8).unwrap();
        ind2_buf.write(0, &i32_bytes(&[0, 2])).unwrap();
        let ind2_t = Tensor::new(ind2_buf.ptr(), 2, 1, Dtype::I32);

        let y_t2_buf = crate::device::alloc::Buffer::zeroed(2 * (v_heads * v_dim) as usize * 4).unwrap();
        let mut y_t2_t = Tensor::new(y_t2_buf.ptr(), 2, v_heads * v_dim, Dtype::F32);
        let pool_t2 = RecurrentPool {
            slab: Tensor::new(s_t2_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            slot_ids: slot_t,
            slot_stride_elems: state_elems as i64,
            conv_slab: Tensor::ABSENT,
            conv_stride: 0,
            write_state: true,
            commit_len: Tensor::ABSENT,
            write_state_mask: Tensor::ABSENT,
            begin_at: Tensor::ABSENT,
            fused_decay: true,
            snapshots: crate::kernels_cuda::Snapshots::NONE,
            segments: crate::kernels_cuda::Segments::ONE,
        };
        gated_delta_chunked_serial(
            dev.ctx(),
            RaggedTensor {
                data: Tensor::new(qkv3_buf.ptr(), 2, conv_dim, Dtype::Bf16),
                indptr: ind2_t,
            },
            Tensor::ABSENT,
            Tensor::new(gates3_buf.ptr(), 2, 2 * v_heads, Dtype::F32),
            &pool_t2,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_t2_t,
        ).expect("T=2 chunked serial");

        let carry_empty = crate::kernels_cuda::ssm::Carry {
            lanes: 0,
            pages: 0,
            replay_spans: 0,
            commit_len: 0,
            plane_off: [0; 4],
            plane_stride: [0; 4],
            page_tokens: 1,
            pad: 0,
            split: 0,
            lane_rows: 0,
        };
        let y_w1_0_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
        let y_w1_1_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
        let mut y_w1_0_t = Tensor::new(y_w1_0_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
        let mut y_w1_1_t = Tensor::new(y_w1_1_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
        let pool_w1 = RecurrentPool {
            slab: Tensor::new(s_w1_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            ..pool_t2
        };
        let qkv_row_bytes = (conv_dim as u64) * 2;
        let gates_row_bytes = (2 * v_heads as u64) * 4;
        let ba_row_bytes = (2 * v_heads as u64) * 2;
        crate::kernels_cuda::ssm::gated_delta_carried(
            dev.ctx(),
            Tensor::new(qkv3_buf.ptr(), 1, conv_dim, Dtype::Bf16),
            Tensor::new(gates3_buf.ptr(), 1, 2 * v_heads, Dtype::F32),
            &pool_w1,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_w1_0_t,
            crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba3_buf.ptr(), 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: dt_bias_t,
                a_log: a_log_t,
            },
            &carry_empty,
        ).expect("w=1 step 0");
        crate::kernels_cuda::ssm::gated_delta_carried(
            dev.ctx(),
            Tensor::new(qkv3_buf.ptr() + qkv_row_bytes, 1, conv_dim, Dtype::Bf16),
            Tensor::new(gates3_buf.ptr() + gates_row_bytes, 1, 2 * v_heads, Dtype::F32),
            &pool_w1,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_w1_1_t,
            crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba3_buf.ptr() + ba_row_bytes, 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: dt_bias_t,
                a_log: a_log_t,
            },
            &carry_empty,
        ).expect("w=1 step 1");

        // ---- Part 2: Non-empty `Carry` buffer! ----
        // Step A (carried, commit=0): buffers tok0 into `Carry` page slot 0 (planes: ba, k, u), state NOT folded.
        // Step B (carried, replay=1, commit=2): reads buffered tok0 from Carry + runs tok1, folds BOTH into state.
        // Step C (carried, replay=0, commit=1): runs tok2 on the committed state.
        // Compare against ONE `T=3` `gated_delta_chunked_serial` (`tok0, tok1, tok2`) on the exact same `init_state`!
        let mut s_carry_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
        let mut s_t3_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
        s_carry_buf.write(0, &u16_bytes(&init_state)).unwrap();
        s_t3_buf.write(0, &u16_bytes(&init_state)).unwrap();

        let page_tokens = 4u32;
        let ba_stride = (2 * v_heads as u64) * 2;
        let k_stride = (k_heads * k_dim) as u64 * 2;
        let u_stride = (v_heads * v_dim) as u64 * 4;
        let align16 = |x: u64| (x + 15) & !15;
        let off0 = 0u64;
        let off1 = align16(off0 + (page_tokens as u64) * ba_stride);
        let off2 = align16(off1 + (page_tokens as u64) * k_stride);
        let page_bytes = align16(off2 + (page_tokens as u64) * u_stride) as usize;
        let mut page_buf = crate::device::alloc::Buffer::zeroed(page_bytes).unwrap();
        // Pre-populate tok0's `ba` (plane 0) and `k` (plane 1) in buffer token 0 (runtime lands them via conv/ba).
        let k_off_in_qkv = (k_heads * k_dim) as usize;
        page_buf.write(off0, &u16_bytes(&ba3[0..(2 * v_heads as usize)])).unwrap();
        page_buf.write(
            off1,
            &u16_bytes(&qkv3[k_off_in_qkv..k_off_in_qkv + (k_heads * k_dim) as usize]),
        ).unwrap();
        // Also pre-populate tok1's `ba` and `k` at buffer token 1.
        page_buf.write(off0 + ba_stride, &u16_bytes(&ba3[(2 * v_heads as usize)..2 * (2 * v_heads as usize)])).unwrap();
        let t1_base = conv_dim as usize + k_off_in_qkv;
        page_buf.write(
            off1 + k_stride,
            &u16_bytes(&qkv3[t1_base..t1_base + (k_heads * k_dim) as usize]),
        ).unwrap();

        let mut pages_tbl = crate::device::alloc::Buffer::zeroed(8).unwrap();
        pages_tbl.write(0, &u64_bytes(&[page_buf.ptr()])).unwrap();
        let mut spans_tbl = crate::device::alloc::Buffer::zeroed(8).unwrap();
        spans_tbl.write(0, &u32_bytes(&[0u32, 1u32])).unwrap(); // span (start=0, count=1)

        // Step A: CarryLane { at: 0, replay: 0, replay_off: 0, page_off: 0, ext: 0 }, commit_len = 0 (buffers tok0 `u` into plane 2!)
        let mut lane_a = crate::device::alloc::Buffer::zeroed(20).unwrap();
        lane_a.write(0, &u32_bytes(&[0, 0, 0, 0, 0])).unwrap();
        let mut commit0_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
        commit0_buf.write(0, &i32_bytes(&[0])).unwrap();
        let carry_a = crate::kernels_cuda::ssm::Carry {
            lanes: lane_a.ptr(),
            pages: pages_tbl.ptr(),
            replay_spans: spans_tbl.ptr(),
            commit_len: commit0_buf.ptr(),
            plane_off: [off0, off1, off2, 0],
            plane_stride: [ba_stride, k_stride, u_stride, 0],
            page_tokens,
            pad: 0,
            split: 0,
            lane_rows: 0,
        };
        let pool_carry_nofold = RecurrentPool {
            slab: Tensor::new(s_carry_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            write_state: false,
            ..pool_t2
        };
        let y_ca_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
        let mut y_ca_t = Tensor::new(y_ca_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
        crate::kernels_cuda::ssm::gated_delta_carried(
            dev.ctx(),
            Tensor::new(qkv3_buf.ptr(), 1, conv_dim, Dtype::Bf16),
            Tensor::new(gates3_buf.ptr(), 1, 2 * v_heads, Dtype::F32),
            &pool_carry_nofold,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_ca_t,
            crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba3_buf.ptr(), 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: dt_bias_t,
                a_log: a_log_t,
            },
            &carry_a,
        ).expect("carried step A (buffer tok0)");

        // Step B: non-empty carry (`replay = 1` reading tok0 from Carry buffer, `at = 1`, `commit = 2` folding tok0+tok1!)
        let mut lane_b = crate::device::alloc::Buffer::zeroed(20).unwrap();
        lane_b.write(0, &u32_bytes(&[1, 1, 0, 0, 0])).unwrap();
        let mut commit2_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
        commit2_buf.write(0, &i32_bytes(&[2])).unwrap();
        let carry_b = crate::kernels_cuda::ssm::Carry {
            lanes: lane_b.ptr(),
            commit_len: commit2_buf.ptr(),
            ..carry_a
        };
        let pool_carry_fold = RecurrentPool {
            slab: Tensor::new(s_carry_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            write_state: true,
            ..pool_t2
        };
        let y_cb_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
        let mut y_cb_t = Tensor::new(y_cb_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
        crate::kernels_cuda::ssm::gated_delta_carried(
            dev.ctx(),
            Tensor::new(qkv3_buf.ptr() + qkv_row_bytes, 1, conv_dim, Dtype::Bf16),
            Tensor::new(gates3_buf.ptr() + gates_row_bytes, 1, 2 * v_heads, Dtype::F32),
            &pool_carry_fold,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_cb_t,
            crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba3_buf.ptr() + ba_row_bytes, 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: dt_bias_t,
                a_log: a_log_t,
            },
            &carry_b,
        ).expect("carried step B (non-empty carry replay=1 + commit=2)");

        // Step C: runs tok2 on the folded state
        let y_cc_buf = crate::device::alloc::Buffer::zeroed((v_heads * v_dim) as usize * 4).unwrap();
        let mut y_cc_t = Tensor::new(y_cc_buf.ptr(), 1, v_heads * v_dim, Dtype::F32);
        crate::kernels_cuda::ssm::gated_delta_carried(
            dev.ctx(),
            Tensor::new(qkv3_buf.ptr() + 2 * qkv_row_bytes, 1, conv_dim, Dtype::Bf16),
            Tensor::new(gates3_buf.ptr() + 2 * gates_row_bytes, 1, 2 * v_heads, Dtype::F32),
            &pool_carry_fold,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_cc_t,
            crate::kernels_cuda::ssm::GdnGated {
                ba: Tensor::new(ba3_buf.ptr() + 2 * ba_row_bytes, 1, 2 * v_heads, Dtype::Bf16),
                dt_bias: dt_bias_t,
                a_log: a_log_t,
            },
            &carry_empty,
        ).expect("carried step C (tok2)");

        // Reference: ONE T=3 chunked call (`tok0, tok1, tok2`)
        let mut ind3_buf = crate::device::alloc::Buffer::zeroed(8).unwrap();
        ind3_buf.write(0, &i32_bytes(&[0, 3])).unwrap();
        let ind3_t = Tensor::new(ind3_buf.ptr(), 2, 1, Dtype::I32);
        let y_t3_buf = crate::device::alloc::Buffer::zeroed(3 * (v_heads * v_dim) as usize * 4).unwrap();
        let mut y_t3_t = Tensor::new(y_t3_buf.ptr(), 3, v_heads * v_dim, Dtype::F32);
        let pool_t3 = RecurrentPool {
            slab: Tensor::new(s_t3_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            ..pool_t2
        };
        gated_delta_chunked_serial(
            dev.ctx(),
            RaggedTensor {
                data: Tensor::new(qkv3_buf.ptr(), 3, conv_dim, Dtype::Bf16),
                indptr: ind3_t,
            },
            Tensor::ABSENT,
            Tensor::new(gates3_buf.ptr(), 3, 2 * v_heads, Dtype::F32),
            &pool_t3,
            k_heads, v_heads, k_dim, v_dim,
            &mut y_t3_t,
        ).expect("T=3 chunked serial");

        // Part 3: Single-pass `EVAL_TAIL = true` (`gated_delta_chunked_with_tail`)
        // with `commit_len = 1` and `tail.begin_at = commit_len` on `T=3` (`tok0, tok1, tok2`):
        // commits `tok0` to BF16 state and keeps FP32 carry into `tok1`, matching
        // `gdn_step_carried` (`replay=1`) on `tok1` to FP32 tolerance (`<= 1e-6`)
        // instead of the 2-pass BF16-round `1.44e-4` gap!
        let mut s_tail_buf = crate::device::alloc::Buffer::zeroed(state_elems * 2).unwrap();
        s_tail_buf.write(0, &u16_bytes(&init_state)).unwrap();
        let mut commit1_buf = crate::device::alloc::Buffer::zeroed(4).unwrap();
        commit1_buf.write(0, &i32_bytes(&[1])).unwrap();
        let commit1_t = Tensor::new(commit1_buf.ptr(), 1, 1, Dtype::I32);
        let y_tail_buf = crate::device::alloc::Buffer::zeroed(3 * (v_heads * v_dim) as usize * 4).unwrap();
        let mut y_tail_t = Tensor::new(y_tail_buf.ptr(), 3, v_heads * v_dim, Dtype::F32);
        let pool_tail_head = RecurrentPool {
            slab: Tensor::new(s_tail_buf.ptr(), 1, state_elems as u32, Dtype::Bf16),
            commit_len: commit1_t,
            ..pool_t2
        };
        let pool_tail_spec = RecurrentPool {
            write_state: false,
            commit_len: Tensor::ABSENT,
            begin_at: commit1_t,
            ..pool_tail_head
        };
        gated_delta_chunked_with_tail(
            dev.ctx(),
            RaggedTensor {
                data: Tensor::new(qkv3_buf.ptr(), 3, conv_dim, Dtype::Bf16),
                indptr: ind3_t,
            },
            Tensor::ABSENT,
            Tensor::new(gates3_buf.ptr(), 3, 2 * v_heads, Dtype::F32),
            &pool_tail_head,
            Some(&pool_tail_spec),
            k_heads, v_heads, k_dim, v_dim,
            &mut y_tail_t,
        ).expect("T=3 single-pass eval_tail");

        crate::device::ctx::sync(dev.stream()).unwrap();

        let n_out = (v_heads * v_dim) as usize;
        let mut ytail_b = vec![0u8; 3 * n_out * 4];
        y_tail_buf.read(0, &mut ytail_b).unwrap();
        let ytail = bytes_to_f32(&ytail_b);
        let mut stail_b = vec![0u8; state_elems * 2];
        s_tail_buf.read(0, &mut stail_b).unwrap();
        let stail = bytes_to_u16(&stail_b);
        let mut yt2_b = vec![0u8; 2 * n_out * 4];
        let mut yw0_b = vec![0u8; n_out * 4];
        let mut yw1_b = vec![0u8; n_out * 4];
        y_t2_buf.read(0, &mut yt2_b).unwrap();
        y_w1_0_buf.read(0, &mut yw0_b).unwrap();
        y_w1_1_buf.read(0, &mut yw1_b).unwrap();
        let yt2 = bytes_to_f32(&yt2_b);
        let yw0 = bytes_to_f32(&yw0_b);
        let yw1 = bytes_to_f32(&yw1_b);
        let t2_y0_max = (0..n_out).map(|i| (yt2[i] - yw0[i]).abs()).fold(0.0f32, f32::max);
        let t2_y1_max = (0..n_out).map(|i| (yt2[n_out + i] - yw1[i]).abs()).fold(0.0f32, f32::max);
        let mut st2_b = vec![0u8; state_elems * 2];
        let mut sw1_b = vec![0u8; state_elems * 2];
        s_t2_buf.read(0, &mut st2_b).unwrap();
        s_w1_buf.read(0, &mut sw1_b).unwrap();
        let st2 = bytes_to_u16(&st2_b);
        let sw1 = bytes_to_u16(&sw1_b);
        let t2_state_diff = st2.iter().zip(&sw1).filter(|(a, b)| a != b).count();

        let mut yt3_b = vec![0u8; 3 * n_out * 4];
        let mut yca_b = vec![0u8; n_out * 4];
        let mut ycb_b = vec![0u8; n_out * 4];
        let mut ycc_b = vec![0u8; n_out * 4];
        y_t3_buf.read(0, &mut yt3_b).unwrap();
        y_ca_buf.read(0, &mut yca_b).unwrap();
        y_cb_buf.read(0, &mut ycb_b).unwrap();
        y_cc_buf.read(0, &mut ycc_b).unwrap();
        let yt3 = bytes_to_f32(&yt3_b);
        let yca = bytes_to_f32(&yca_b);
        let ycb = bytes_to_f32(&ycb_b);
        let ycc = bytes_to_f32(&ycc_b);
        let carry_y0_max = (0..n_out).map(|i| (yt3[i] - yca[i]).abs()).fold(0.0f32, f32::max);
        let carry_y1_max = (0..n_out).map(|i| (yt3[n_out + i] - ycb[i]).abs()).fold(0.0f32, f32::max);
        let carry_y2_max = (0..n_out).map(|i| (yt3[2 * n_out + i] - ycc[i]).abs()).fold(0.0f32, f32::max);
        let tail_y0_vs_carry = (0..n_out).map(|i| (ytail[i] - yca[i]).abs()).fold(0.0f32, f32::max);
        let tail_y1_vs_carry = (0..n_out).map(|i| (ytail[n_out + i] - ycb[i]).abs()).fold(0.0f32, f32::max);
        let tail_y2_vs_t3 = (0..n_out).map(|i| (ytail[2 * n_out + i] - yt3[2 * n_out + i]).abs()).fold(0.0f32, f32::max);
        let mut sc_b = vec![0u8; state_elems * 2];
        let mut st3_b = vec![0u8; state_elems * 2];
        s_carry_buf.read(0, &mut sc_b).unwrap();
        s_t3_buf.read(0, &mut st3_b).unwrap();
        let sc = bytes_to_u16(&sc_b);
        let st3 = bytes_to_u16(&st3_b);
        let carry_state_max = sc
            .iter()
            .zip(&st3)
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        let carry_state_diff = sc.iter().zip(&st3).filter(|(a, b)| a != b).count();
        let _ = stail;

        eprintln!(
            "GDN T=2 & non-empty Carry parity: \
             T2_vs_2x_carried: y0_max={t2_y0_max:.6e} y1_max={t2_y1_max:.6e} state_bit_diffs={t2_state_diff}/{state_elems} | \
             nonempty_carry(replay=1,commit=2)_vs_T3: y0_max={carry_y0_max:.6e} y1_max={carry_y1_max:.6e} \
             y2_max={carry_y2_max:.6e} state_max={carry_state_max:.6e} state_bit_diffs={carry_state_diff}/{state_elems} | \
             single_pass_eval_tail_vs_carry: y0_max={tail_y0_vs_carry:.6e} y1_max={tail_y1_vs_carry:.6e} y2_vs_t3={tail_y2_vs_t3:.6e}"
        );
        // T=2 chunked vs two consecutive committed w=1 `gdn_step_carried` steps: bit-identical reduction order!
        assert!(
            t2_y0_max <= 1e-6 && t2_y1_max <= 1e-6,
            "T=2 chunked diverged from 2x gdn_step_carried: y0_max={t2_y0_max}, y1_max={t2_y1_max}"
        );
        assert_eq!(
            t2_state_diff, 0,
            "T=2 chunked final state diverged from 2x gdn_step_carried ({t2_state_diff}/{state_elems} bf16 bits differ)"
        );
        // Single-pass `EVAL_TAIL = true` keeps FP32 carry across `commit_len = 1`,
        // eliminating the 2-pass BF16-round `1.44e-4` gap on `tok1` down to FP32 `<= 1e-5`!
        assert!(
            tail_y0_vs_carry == 0.0 && tail_y1_vs_carry <= 1e-5,
            "single-pass eval_tail diverged from gdn_step_carried(replay=1): y0={tail_y0_vs_carry} y1={tail_y1_vs_carry}"
        );
        // Non-empty carry (`replay=1, commit=2`) keeps tok0 in FP32 carry and folds
        // tok0 + tok1 in FP32 before rounding to BF16 once at store, whereas `T=3`
        // chunked rounds state to BF16 between tokens (matching consecutive committed
        // `w=1` steps). Tolerance: 1 BF16 ULP (`2^-7 = 7.8125e-3` at |s| ~ 1).
        assert!(
            carry_y0_max == 0.0 && carry_y1_max <= 1e-3 && carry_y2_max <= 1e-3 && carry_state_max <= 8e-3,
            "non-empty carry diverged beyond 1-BF16-ULP carry-vs-round tolerance: \
             y0={carry_y0_max} y1={carry_y1_max} y2={carry_y2_max} state={carry_state_max}"
        );
    }
}
