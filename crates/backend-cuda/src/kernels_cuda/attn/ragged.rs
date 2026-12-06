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

const OP: &str = "attn.ragged";

const SCRATCH: &str = "attn.ragged.schedule";

const SCHEDULE_BLOCK: u32 = 1024;

const HEAD_DIMS: [u32; 3] = [64, 128, 256];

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
    RelativeBias {
        table: Tensor,
        max_len: u32,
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
    dtype_dispatch!(OP, q.dtype, { Bf16 => () });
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
    let groups = kv::lanes_of(OP, q_indptr)?;
    if kv_indptr.rows != q_indptr.rows || kv_indptr.dtype != q_indptr.dtype {
        return Err(refuse(
            OP,
            format!(
                "the query table spells {} groups and the key table {}; a group is one entry \
                 of each",
                q_indptr.rows.saturating_sub(1),
                kv_indptr.rows.saturating_sub(1)
            ),
        ));
    }
    if !HEAD_DIMS.contains(&head_dim) {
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
    }
    let rows = count(OP, "the query rows this attention answers", q.rows)?;
    let group_size = num_q_heads / num_kv_heads;

    let padded = padded_work_items(q.rows, groups.unsigned_abs(), group_size, head_dim);
    let padded_u32 = u32::try_from(padded)
        .ok()
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or_else(|| {
            refuse(
                OP,
                format!("{padded} work items do not fit the device's i32"),
            )
        })?;
    let tables = Tables::lay(padded);
    let bytes = usize::try_from(tables.bytes).map_err(|_| {
        refuse(
            OP,
            "the schedule tables do not fit this host's address space",
        )
    })?;
    let slab = ctx.scratch(OP, SCRATCH, bytes)? as u64;

    ctx.fire(
        OP,
        Fire::at(kernel(RAGGED, "::pie::attn::ragged_schedule"))
            .apply(Launch::grid([1, 1, 1], [SCHEDULE_BLOCK, 1, 1]).smem(SCHEDULE_BLOCK * 4)),
        &[
            q_indptr.arg(),
            groups.arg(),
            stated(OP, padded_u32)?.arg(),
            stated(OP, group_size)?.arg(),
            stated(OP, cta_tile_q(head_dim))?.arg(),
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
        cta_tile_q: cta_tile_q(head_dim),
        arm,
        padded_batch_size: padded_u32,
        num_kv_heads,
        device,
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
        RaggedMask::RelativeBias { table, max_len } => {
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
            fa2::prefill_ragged(
                ctx,
                OP,
                point(RaggedArm::RelativeBias),
                &PrefillRaggedBiasParams {
                    base: params,
                    bias: table.ptr,
                    max_len,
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
    let (mask_mode, mask_bits, mask_indptr, rel_bias, max_len) = match mask {
        RaggedMask::None => (
            0u32,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            0u32,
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
            (1u32, bits.arg(), indptr.arg(), ArgValue::ABSENT, 0u32)
        }
        RaggedMask::RelativeBias { table, max_len } => {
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
            (
                2u32,
                ArgValue::ABSENT,
                ArgValue::ABSENT,
                table.arg(),
                max_len,
            )
        }
    };
    let smem = (head_dim + GENERAL_WARPS * head_dim + 2 * GENERAL_WARPS) * 4;
    let sym = format!("::pie::attn::ragged_general<{head_dim_max}, {GENERAL_WARPS}, {mask_mode}>");
    ctx.fire(
        OP,
        Fire::at(kernel(RAGGED, &sym))
            .apply(Launch::grid([q.rows, num_q_heads, 1], [GENERAL_WARPS * 32, 1, 1]).smem(smem)),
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
        ],
    )
}

#[cfg(all(test, feature = "device", feature = "cuda"))]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::device::{Buffer, Context};

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = v.to_bits();
            let round = 0x7fffu32 + ((bits >> 16) & 1);
            let b = ((bits.wrapping_add(round)) >> 16) as u16;
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    fn from_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    }

    /// Regression test (Qwen2.5-7B): FA2 softmax initializes `m = -math::inf`
    /// in unscaled Q.K space. With `math::inf = 5e4`, any head whose raw `q.k < -50,000`
    /// (e.g. Qwen2.5-7B layer 27 qh=10 at `-75,788` and qh=13 at `-64,889`) leaves `m`
    /// clamped at `-5e4`, underflowing `exp2((q.k - m) * sm_scale)` to 0 and zeroing the head.
    #[test]
    fn fa2_preserves_head_when_raw_qk_below_minus_5e4() {
        let head_dim: u32 = 128;
        let num_q_heads: u32 = 7;
        let num_kv_heads: u32 = 1;
        let ctx_guard = Context::bind(0, None).expect("cuda context");
        let mut q_host = vec![1.0f32; (num_q_heads * head_dim) as usize];
        // Heads 3 and 6 get q = +25.0 against k = -25.0 -> raw q.k = 128 * -625 = -80,000 < -5e4.
        for &qh in &[3usize, 6usize] {
            for d in 0..head_dim as usize {
                q_host[qh * head_dim as usize + d] = 25.0;
            }
        }
        let k_host = vec![-25.0f32; (num_kv_heads * head_dim) as usize];
        let v_host = vec![42.0f32; (num_kv_heads * head_dim) as usize];
        let indptr_host: Vec<u8> = [0i32, 1i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let q_bytes = bf16_bytes(&q_host);
        let k_bytes = bf16_bytes(&k_host);
        let v_bytes = bf16_bytes(&v_host);

        let mut q_buf = Buffer::zeroed(q_bytes.len()).expect("q buf");
        let mut k_buf = Buffer::zeroed(k_bytes.len()).expect("k buf");
        let mut v_buf = Buffer::zeroed(v_bytes.len()).expect("v buf");
        let o_buf = Buffer::zeroed(q_bytes.len()).expect("o buf");
        let mut q_ind_buf = Buffer::zeroed(indptr_host.len()).expect("q_ind buf");
        let mut kv_ind_buf = Buffer::zeroed(indptr_host.len()).expect("kv_ind buf");
        q_buf.write(0, &q_bytes).unwrap();
        k_buf.write(0, &k_bytes).unwrap();
        v_buf.write(0, &v_bytes).unwrap();
        q_ind_buf.write(0, &indptr_host).unwrap();
        kv_ind_buf.write(0, &indptr_host).unwrap();

        let q_t = Tensor::new(q_buf.ptr(), 1, num_q_heads * head_dim, Dtype::Bf16);
        let k_t = Tensor::new(k_buf.ptr(), 1, num_kv_heads * head_dim, Dtype::Bf16);
        let v_t = Tensor::new(v_buf.ptr(), 1, num_kv_heads * head_dim, Dtype::Bf16);
        let mut o_t = Tensor::new(o_buf.ptr(), 1, num_q_heads * head_dim, Dtype::Bf16);
        let q_ind = Tensor::new(q_ind_buf.ptr(), 2, 1, Dtype::I32);
        let kv_ind = Tensor::new(kv_ind_buf.ptr(), 2, 1, Dtype::I32);

        let ctx = ctx_guard.ctx();
        crate::kernels_cuda::sizing::begin();
        ragged(
            ctx,
            q_t,
            k_t,
            v_t,
            q_ind,
            kv_ind,
            head_dim,
            0.0,
            RaggedMask::None,
            &mut o_t,
        )
        .expect("ragged fa2 sizing walk");
        let placed = crate::kernels_cuda::sizing::end().placed();
        let slab_buf = Buffer::zeroed(
            crate::kernels_cuda::jit::Slabs::placed_bytes(&placed).max(256),
        )
        .expect("slab buf");
        unsafe {
            crate::kernels_cuda::jit::Slabs::place(
                slab_buf.ptr() as *mut core::ffi::c_void,
                &placed,
            );
        }
        ragged(
            ctx,
            q_t,
            k_t,
            v_t,
            q_ind,
            kv_ind,
            head_dim,
            0.0,
            RaggedMask::None,
            &mut o_t,
        )
        .expect("ragged fa2 launch");
        ctx_guard.synchronize().expect("cuda sync");

        let mut out_bytes = vec![0u8; q_bytes.len()];
        o_buf.read(0, &mut out_bytes).unwrap();
        let out = from_bf16_bytes(&out_bytes);
        for qh in 0..num_q_heads as usize {
            let got = out[qh * head_dim as usize];
            assert!(
                (got - 42.0).abs() < 0.5,
                "head {qh} produced {got} instead of 42.0 (raw q.k < -5e4 zeroed head!)"
            );
        }
    }

    /// Regression test: verify FA2 ragged prefill with `math::inf = 1e30f`
    /// across multiple key tiles (`kv_len = 200`) and custom masks:
    /// - Row 0: fully masked across all tiles -> finite 0.0 (no NaN/Inf from `-inf - (-inf)`).
    /// - Row 1: all keys unmasked, all raw `q.k < -5e4` (`-80,000` in early tiles vs `-70,400`
    ///   in a late tile) -> online softmax rescales cleanly to the late tile's value (`42.0`).
    /// - Row 2: early tiles completely masked, only late key 198 (`q.k = -80,000`) unmasked -> `19.0`.
    /// - Row 3: only early key 3 (`q.k = -80,000`) unmasked, later tiles completely masked -> `7.0`.
    #[test]
    fn fa2_handles_fully_masked_rows_and_multiple_key_tiles() {
        let head_dim: u32 = 128;
        let num_q_heads: u32 = 2;
        let num_kv_heads: u32 = 1;
        let q_len: usize = 4;
        let kv_len: usize = 200;
        let ctx_guard = Context::bind(0, None).expect("cuda context");

        let q_host = vec![25.0f32; q_len * (num_q_heads * head_dim) as usize];
        let mut k_host = vec![-25.0f32; kv_len * (num_kv_heads * head_dim) as usize];
        let mut v_host = vec![7.0f32; kv_len * (num_kv_heads * head_dim) as usize];
        for d in 0..head_dim as usize {
            // Key 195 (in a late KV tile): raw q.k = 128 * (25 * -22) = -70,400 (< -5e4, > -80,000).
            k_host[195 * head_dim as usize + d] = -22.0;
            v_host[195 * head_dim as usize + d] = 42.0;
            // Key 198 (in a late KV tile): raw q.k = -80,000, distinct value 19.0.
            v_host[198 * head_dim as usize + d] = 19.0;
        }

        // Pack custom bitmask: bit `q * kv_len + k` (LSB first).
        let n_bits = q_len * kv_len;
        let mut mask_bits = vec![0u8; n_bits.div_ceil(8)];
        let mut set_bit = |q: usize, k: usize| {
            let off = q * kv_len + k;
            mask_bits[off / 8] |= 1u8 << (off % 8);
        };
        // Row 0: fully masked (all 0s).
        // Row 1: unmasked across all 200 keys.
        for k in 0..kv_len {
            set_bit(1, k);
        }
        // Row 2: early tiles completely masked; only late key 198 unmasked.
        set_bit(2, 198);
        // Row 3: only early key 3 unmasked; all later tiles completely masked.
        set_bit(3, 3);

        let q_ind_host: Vec<u8> = [0i32, q_len as i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let kv_ind_host: Vec<u8> = [0i32, kv_len as i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mask_ind_host: Vec<u8> = [0i64, mask_bits.len() as i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let q_bytes = bf16_bytes(&q_host);
        let k_bytes = bf16_bytes(&k_host);
        let v_bytes = bf16_bytes(&v_host);

        let mut q_buf = Buffer::zeroed(q_bytes.len()).expect("q buf");
        let mut k_buf = Buffer::zeroed(k_bytes.len()).expect("k buf");
        let mut v_buf = Buffer::zeroed(v_bytes.len()).expect("v buf");
        let o_buf = Buffer::zeroed(q_bytes.len()).expect("o buf");
        let mut q_ind_buf = Buffer::zeroed(q_ind_host.len()).expect("q_ind buf");
        let mut kv_ind_buf = Buffer::zeroed(kv_ind_host.len()).expect("kv_ind buf");
        let mut mask_bits_buf = Buffer::zeroed(mask_bits.len()).expect("mask_bits buf");
        let mut mask_ind_buf = Buffer::zeroed(mask_ind_host.len()).expect("mask_ind buf");
        q_buf.write(0, &q_bytes).unwrap();
        k_buf.write(0, &k_bytes).unwrap();
        v_buf.write(0, &v_bytes).unwrap();
        q_ind_buf.write(0, &q_ind_host).unwrap();
        kv_ind_buf.write(0, &kv_ind_host).unwrap();
        mask_bits_buf.write(0, &mask_bits).unwrap();
        mask_ind_buf.write(0, &mask_ind_host).unwrap();

        let q_t = Tensor::new(q_buf.ptr(), q_len as u32, num_q_heads * head_dim, Dtype::Bf16);
        let k_t = Tensor::new(
            k_buf.ptr(),
            kv_len as u32,
            num_kv_heads * head_dim,
            Dtype::Bf16,
        );
        let v_t = Tensor::new(
            v_buf.ptr(),
            kv_len as u32,
            num_kv_heads * head_dim,
            Dtype::Bf16,
        );
        let mut o_t = Tensor::new(o_buf.ptr(), q_len as u32, num_q_heads * head_dim, Dtype::Bf16);
        let q_ind = Tensor::new(q_ind_buf.ptr(), 2, 1, Dtype::I32);
        let kv_ind = Tensor::new(kv_ind_buf.ptr(), 2, 1, Dtype::I32);
        let mask_t = RaggedMask::Custom {
            bits: Tensor::new(mask_bits_buf.ptr(), mask_bits.len() as u32, 1, Dtype::U8),
            indptr: Tensor::new(mask_ind_buf.ptr(), 2, 1, Dtype::I64),
        };

        let ctx = ctx_guard.ctx();
        crate::kernels_cuda::sizing::begin();
        ragged(ctx, q_t, k_t, v_t, q_ind, kv_ind, head_dim, 0.0, mask_t, &mut o_t)
            .expect("ragged fa2 custom-mask sizing walk");
        let placed = crate::kernels_cuda::sizing::end().placed();
        let slab_buf = Buffer::zeroed(
            crate::kernels_cuda::jit::Slabs::placed_bytes(&placed).max(256),
        )
        .expect("slab buf");
        unsafe {
            crate::kernels_cuda::jit::Slabs::place(
                slab_buf.ptr() as *mut core::ffi::c_void,
                &placed,
            );
        }
        ragged(ctx, q_t, k_t, v_t, q_ind, kv_ind, head_dim, 0.0, mask_t, &mut o_t)
            .expect("ragged fa2 custom-mask launch");
        ctx_guard.synchronize().expect("cuda sync");

        let mut out_bytes = vec![0u8; q_bytes.len()];
        o_buf.read(0, &mut out_bytes).unwrap();
        let out = from_bf16_bytes(&out_bytes);

        let expected = [0.0f32, 42.0f32, 19.0f32, 7.0f32];
        for (row, &exp) in expected.iter().enumerate() {
            for qh in 0..num_q_heads as usize {
                for d in 0..head_dim as usize {
                    let got = out[(row * num_q_heads as usize + qh) * head_dim as usize + d];
                    assert!(
                        got.is_finite(),
                        "row {row} head {qh} dim {d} produced non-finite {got}"
                    );
                    assert!(
                        (got - exp).abs() < 0.5,
                        "row {row} head {qh} dim {d} produced {got} instead of {exp}"
                    );
                }
            }
        }
    }
}
