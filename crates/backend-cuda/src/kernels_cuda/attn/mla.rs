#![allow(unsafe_code)]
use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::attn::kv;
use crate::kernels_cuda::attn::plan::MlaPlan;
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, count, dtype_dispatch, kernel, refuse, stated,
};
use crate::kernels_cuda::tensor::{KvPool, RaggedTensor, Tensor};
use prep::split_kv_a_norm;

pub(crate) mod decode;
pub mod expand;
pub mod prep;
#[cfg(feature = "cuda")]
mod sparse;

const BLOCK: u32 = 256;

pub(crate) const fn rms(rows: u32) -> Launch {
    Launch::per_row(rows, BLOCK).smem((BLOCK / 32) * 4)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    ckv_pages: u64,
    kpe_pages: u64,
    page_size: i32,
    /// Elements from a page's latent (rotated) rows to the next page's.
    ckv_stride: u32,
    kpe_stride: u32,
    kv_lora_rank: i32,
    rope_dim: i32,
}

impl Layer {
    fn of(
        op: &'static str,
        pool: &KvPool,
        kv_lora_rank: u32,
        rope_dim: i32,
    ) -> Result<Self, Error> {
        Ok(Self {
            ckv_pages: pool.keys.ptr,
            kpe_pages: pool.values.ptr,
            page_size: pool.page_size,
            ckv_stride: kv::page_elems_u32(op, pool, 0)?,
            kpe_stride: kv::page_elems_u32(op, pool, 1)?,
            kv_lora_rank: stated(op, kv_lora_rank)?,
            rope_dim,
        })
    }
}

/// Whether `pool` holds vLLM's standard fp8 MLA rows (`attn/mla.cuh`'s
/// `mla_kv_append_fp8`): one u8 plane, 512 latent and 64 or no rotated e4m3
/// codes a cell under one scale of 1.
fn fp8_rows(pool: &KvPool) -> bool {
    pool.keys.dtype == Dtype::U8 && matches!(pool.keys.width, 512 | 576)
}

fn rope_per_head(op: &'static str, q_pe: Tensor, heads: i32) -> Result<i32, Error> {
    if heads <= 0 {
        return Err(refuse(op, "the stated head count is zero"));
    }
    let width = stated(op, q_pe.width)?;
    if width < 0 || width % heads != 0 {
        return Err(refuse(
            op,
            format!("the {width}-wide rotated half does not divide by the {heads} stated heads"),
        ));
    }
    Ok(width / heads)
}

/// Where a scoring lands its rows' per-head base-2 log-sum-exp, if asked:
/// an f32 plane of one entry per head per row.
pub(crate) fn lse_plane(
    op: &'static str,
    lse: Option<&mut Tensor>,
    rows: u32,
    heads: i32,
) -> Result<u64, Error> {
    let Some(lse) = lse else {
        return Ok(0);
    };
    if lse.dtype != Dtype::F32 || lse.rows != rows || i64::from(lse.width) != i64::from(heads) {
        return Err(refuse(
            op,
            format!(
                "the log-sum-exp plane is {:?} [{}, {}] and the scores want f32 [{rows}, {heads}]",
                lse.dtype, lse.rows, lse.width
            ),
        ));
    }
    if lse.ptr == 0 {
        return Err(refuse(op, "the log-sum-exp plane is null"));
    }
    Ok(lse.ptr)
}

pub fn latents(
    ctx: &Ctx,
    kv_a: Tensor,
    weight: Tensor,
    eps: f32,
    kv_lora_rank: u32,
    kv_c: &mut Tensor,
    k_pe: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_latents";
    debug_assert_eq!(
        kv_c.width, kv_lora_rank,
        "the latent output is the stated rank wide"
    );
    split_kv_a_norm(ctx, OP, kv_a, weight, eps, kv_c, k_pe)
}

#[allow(clippy::too_many_arguments)]
pub fn latents_rope(
    ctx: &Ctx,
    kv_a: Tensor,
    positions: Tensor,
    weight: Tensor,
    eps: f32,
    kv_lora_rank: u32,
    rope_dim: u32,
    theta: f32,
    kv_c: &mut Tensor,
    k_pe: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_latents_rope";
    dtype_dispatch!(OP, kv_a.dtype, { Bf16 => () });
    debug_assert_eq!(
        kv_c.width, kv_lora_rank,
        "the latent output is the stated rank wide"
    );
    split_kv_a_norm(ctx, OP, kv_a, weight, eps, kv_c, k_pe)?;
    crate::kernels_cuda::elemwise::rope::partial_q(
        ctx,
        k_pe,
        positions,
        rope_dim,
        rope_dim,
        theta,
        rope_dim / 2,
    )
}

/// `y[t, h] = x[t, h] · W_h` for the f32 rows no batched GEMM multiplies
/// (`mla_absorb_plain`): `heads` matrices `w_stride` elements apart, input
/// `i` and output `o` meeting at `i * steps.0 + o * steps.1`.
#[allow(clippy::too_many_arguments)]
fn absorb_plain(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    (w, w_dtype): (u64, Dtype),
    heads: u32,
    (inputs, outputs): (u32, u32),
    steps: (u32, u32),
    w_stride: u64,
    y: &mut Tensor,
) -> Result<(), Error> {
    const BLOCK: u32 = 256;
    if x.rows == 0 {
        return Ok(());
    }
    let entry = format!(
        "::pie::attn::mla::mla_absorb_plain<{}, {}>",
        kv::element(op, x.dtype)?,
        kv::element(op, w_dtype)?
    );
    ctx.fire(
        op,
        Fire::at(kernel("attn/mla/prep.cu", &entry)).apply(
            Launch::grid([x.rows, heads, outputs.div_ceil(BLOCK)], [BLOCK, 1, 1]).smem(inputs * 4),
        ),
        &[
            x.arg(),
            ArgValue::Ptr(w),
            y.arg(),
            stated(op, heads)?.arg(),
            stated(op, inputs)?.arg(),
            stated(op, outputs)?.arg(),
            stated(op, steps.0)?.arg(),
            stated(op, steps.1)?.arg(),
            i64::try_from(w_stride).unwrap_or(i64::MAX).arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn absorb_q(
    ctx: &Ctx,
    q_nope: Tensor,
    kv_b: Tensor,
    heads: u32,
    kv_lora_rank: u32,
    nope_dim: u32,
    v_head_dim: u32,
    q_latent: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_absorb_q";
    if q_nope.dtype != Dtype::Bf16 {
        return absorb_plain(
            ctx,
            OP,
            q_nope,
            (kv_b.ptr, kv_b.dtype),
            heads,
            (nope_dim, kv_lora_rank),
            (kv_lora_rank, 1),
            u64::from(nope_dim + v_head_dim) * u64::from(kv_lora_rank),
            q_latent,
        );
    }
    let heads = count(OP, "the head count this absorb states", heads)?;
    let nope = stated(OP, nope_dim)?;
    let v_dim = stated(OP, v_head_dim)?;
    let rank = stated(OP, kv_lora_rank)?;
    let tokens = count(OP, "rows", q_nope.rows)?;
    let handle = ctx.cublas(OP)?;

    #[cfg(feature = "cuda")]
    // SAFETY: `handle` is the live cuBLAS handle `ctx` carries, bound to its
    // stream by `Ctx::with_cublas`'s contract. The strides and leading
    // dimensions are the shapes stated above; that `kv_b`, `q_nope` and
    // `q_latent` are device allocations that large is the caller's to vouch
    // for, as for every `Tensor` this crate takes.
    unsafe {
        absorb(
            handle,
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            kv_b.ptr,
            q_nope.ptr,
            q_latent.ptr,
            rank,
            tokens,
            nope,
            rank,
            i64::from(nope + v_dim) * i64::from(rank),
            heads * nope,
            i64::from(nope),
            heads * rank,
            i64::from(rank),
            heads,
        )
        .map_err(|status| cublas_refused(OP, status))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (handle, kv_b, q_latent, heads, nope, v_dim, rank, tokens);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn absorb_out(
    ctx: &Ctx,
    latent: Tensor,
    kv_b: Tensor,
    heads: u32,
    kv_lora_rank: u32,
    v_head_dim: u32,
    nope_dim: u32,
    o: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_absorb_out";
    if latent.dtype != Dtype::Bf16 {
        let past = u64::from(nope_dim) * u64::from(kv_lora_rank) * kv_b.dtype.bits().div_ceil(8);
        return absorb_plain(
            ctx,
            OP,
            latent,
            (kv_b.ptr.wrapping_add(past), kv_b.dtype),
            heads,
            (kv_lora_rank, v_head_dim),
            (1, kv_lora_rank),
            u64::from(nope_dim + v_head_dim) * u64::from(kv_lora_rank),
            o,
        );
    }
    let heads = count(OP, "the head count this absorb states", heads)?;
    let nope = stated(OP, nope_dim)?;
    let v_dim = stated(OP, v_head_dim)?;
    let rank = stated(OP, kv_lora_rank)?;
    let tokens = count(OP, "rows", latent.rows)?;
    let handle = ctx.cublas(OP)?;

    let wv = kv_b
        .ptr
        .wrapping_add(2 * u64::from(nope.unsigned_abs()) * u64::from(rank.unsigned_abs()));

    #[cfg(feature = "cuda")]
    // SAFETY: as in `absorb_q`: a live handle on `ctx`'s stream, and
    // `kv_b`, `latent` and `o` are the caller's device allocations; `wv` is
    // the V half of `kv_b`, past its `nope * rank` K half.
    unsafe {
        absorb(
            handle,
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
            wv,
            latent.ptr,
            o.ptr,
            v_dim,
            tokens,
            rank,
            rank,
            i64::from(nope + v_dim) * i64::from(rank),
            heads * rank,
            i64::from(rank),
            heads * v_dim,
            i64::from(v_dim),
            heads,
        )
        .map_err(|status| cublas_refused(OP, status))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (handle, wv, o, heads, v_dim, rank, tokens);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// Batched head-wise GEMM (`Linear::BatchedMatmul`):
/// `y[t, h, n] = sum_k act[t, h, k] * w[h, n, k]` (`w_transposed`) or
/// `sum_k act[t, h, k] * w[h, k, n]` (`!w_transposed`).
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul(
    ctx: &Ctx,
    act: Tensor,
    w: Tensor,
    heads: u32,
    k: u32,
    n: u32,
    w_transposed: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.batched_matmul";
    if act.dtype != Dtype::Bf16 && y.dtype == act.dtype {
        return absorb_plain(
            ctx,
            OP,
            act,
            (w.ptr, w.dtype),
            heads,
            (k, n),
            if w_transposed { (1, k) } else { (n, 1) },
            u64::from(n) * u64::from(k),
            y,
        );
    }
    dtype_dispatch!(OP, act.dtype, { Bf16 => () });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    let tokens = count(OP, "rows", act.rows)?;
    let heads_i = count(OP, "heads", heads)?;
    let k_i = stated(OP, k)?;
    let n_i = stated(OP, n)?;
    let handle = ctx.cublas(OP)?;
    #[cfg(feature = "cuda")]
    {
        use cudarc::cublas::sys::cublasOperation_t;
        let op_a = if w_transposed {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        };
        let lda = if w_transposed { k_i } else { n_i };
        let stride_a = i64::from(n) * i64::from(k);
        let ldb = stated(OP, heads.saturating_mul(k))?;
        let stride_b = i64::from(k);
        let ldc = stated(OP, heads.saturating_mul(n))?;
        let stride_c = i64::from(n);
        // SAFETY: `handle` is `ctx`'s bound cuBLAS handle and `act`, `w`, `y`
        // hold `heads` matrices of `tokens x k`, `n x k` (or `k x n`), and `tokens x n`.
        unsafe {
            absorb(
                handle, op_a, w.ptr, act.ptr, y.ptr, n_i, tokens, k_i, lda, stride_a, ldb,
                stride_b, ldc, stride_c, heads_i,
            )
        }
        .map_err(|status| cublas_refused(OP, status))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (handle, w, y, tokens, heads_i, k_i, n_i, w_transposed);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// Contraction over the head axis (`Linear::MixHeads`): `y[t, n, d] =
/// sum_h w[n, h] * act[t, h, d]` (`w` stored `[n, h]`, or `[h, n]` when
/// `!w_transposed`), one product a token over the one weight, accumulated
/// in f32.
#[allow(clippy::too_many_arguments)]
pub fn mix_heads(
    ctx: &Ctx,
    act: Tensor,
    w: Tensor,
    heads: u32,
    n: u32,
    d: u32,
    w_transposed: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.mix_heads";
    let tokens = count(OP, "rows", act.rows)?;
    let heads_i = stated(OP, heads)?;
    let n_i = stated(OP, n)?;
    let d_i = stated(OP, d)?;
    // The GEMM below reads `act` as `heads x d` a row, `w` as `n x heads`
    // and writes `y` as `n x d` a row: planes of other sizes are refused
    // before it reads past them.
    let act_width = u64::from(heads) * u64::from(d);
    let y_width = u64::from(n) * u64::from(d);
    let w_len = u64::from(n) * u64::from(heads);
    if u64::from(act.width) != act_width
        || u64::from(w.rows) * u64::from(w.width) != w_len
        || u64::from(y.width) != y_width
        || y.rows != act.rows
    {
        return Err(refuse(
            OP,
            format!(
                "act {}x{}, weight {}x{} and y {}x{}, not rows x {act_width}, \
                 {w_len} elements and rows x {y_width} ({heads} heads x {d}, {n} out)",
                act.rows, act.width, w.rows, w.width, y.rows, y.width
            ),
        ));
    }
    if act.dtype != Dtype::Bf16 && y.dtype == act.dtype {
        const BLOCK: u32 = 256;
        if act.rows == 0 {
            return Ok(());
        }
        let entry = format!(
            "::pie::attn::mla::mix_heads_plain<{}, {}, {w_transposed}>",
            kv::element(OP, act.dtype)?,
            kv::element(OP, w.dtype)?
        );
        return ctx.fire(
            OP,
            Fire::at(kernel("attn/mla/prep.cu", &entry)).apply(Launch::grid(
                [act.rows, y.width.div_ceil(BLOCK), 1],
                [BLOCK, 1, 1],
            )),
            &[
                act.arg(),
                w.arg(),
                y.arg(),
                heads_i.arg(),
                n_i.arg(),
                d_i.arg(),
            ],
        );
    }
    dtype_dispatch!(OP, act.dtype, { Bf16 => () });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    let handle = ctx.cublas(OP)?;
    #[cfg(feature = "cuda")]
    {
        use cudarc::cublas::sys::cublasOperation_t;
        // Row-major `y[t] = w . act[t]` read column-major is
        // `y[t]^T = act[t]^T . w^T`: `act[t]^T` is `d x heads` (ld `d`),
        // `w^T` is `heads x n`, what a `[n, heads]` weight is read
        // column-major (ld `heads`), and a `[heads, n]` one transposed.
        let op_b = if w_transposed {
            cublasOperation_t::CUBLAS_OP_N
        } else {
            cublasOperation_t::CUBLAS_OP_T
        };
        let ldb = if w_transposed { heads_i } else { n_i };
        let stride_act = i64::from(heads) * i64::from(d);
        let stride_y = i64::from(n) * i64::from(d);
        // SAFETY: `handle` is `ctx`'s bound cuBLAS handle; `act` and `y`
        // hold `tokens` matrices of `heads x d` and `n x d`, `w` the one
        // `n x heads` (or `heads x n`) read by every token (stride 0).
        unsafe {
            gemm_strided(
                handle,
                cublasOperation_t::CUBLAS_OP_N,
                op_b,
                act.ptr,
                w.ptr,
                y.ptr,
                d_i,
                n_i,
                heads_i,
                d_i,
                stride_act,
                ldb,
                0,
                d_i,
                stride_y,
                tokens,
            )
        }
        .map_err(|status| cublas_refused(OP, status))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (handle, act, w, y, tokens, heads_i, n_i, d_i, w_transposed);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

#[cfg(feature = "cuda")]
fn cublas_refused(op: &'static str, status: i32) -> Error {
    refuse(
        op,
        format!("`cublasGemmStridedBatchedEx` answered {status}"),
    )
}

/// # Safety
///
/// `handle` is a live cuBLAS handle; `a`, `b` and `c` are device addresses
/// of `heads` bf16 matrices each, at the given strides and leading
/// dimensions, with `c` writable and not overlapping `a` or `b`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
unsafe fn absorb(
    handle: *mut core::ffi::c_void,
    op_a: cudarc::cublas::sys::cublasOperation_t,
    a: u64,
    b: u64,
    c: u64,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    stride_a: i64,
    ldb: i32,
    stride_b: i64,
    ldc: i32,
    stride_c: i64,
    heads: i32,
) -> Result<(), i32> {
    let op_b = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N;
    // SAFETY: as this fn's contract states.
    unsafe {
        gemm_strided(
            handle, op_a, op_b, a, b, c, m, n, k, lda, stride_a, ldb, stride_b, ldc, stride_c,
            heads,
        )
    }
}

/// # Safety
///
/// `handle` is a live cuBLAS handle; `a`, `b` and `c` are device addresses
/// of `batch` bf16 matrices each, `op_a(a)` `m x k`, `op_b(b)` `k x n` and
/// `c` `m x n` column-major, at the given strides (0 for one read by every
/// product) and leading dimensions, with `c` writable and not overlapping
/// `a` or `b`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_strided(
    handle: *mut core::ffi::c_void,
    op_a: cudarc::cublas::sys::cublasOperation_t,
    op_b: cudarc::cublas::sys::cublasOperation_t,
    a: u64,
    b: u64,
    c: u64,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    stride_a: i64,
    ldb: i32,
    stride_b: i64,
    ldc: i32,
    stride_c: i64,
    batch: i32,
) -> Result<(), i32> {
    use cudarc::cublas::sys::{
        cublasComputeType_t, cublasContext, cublasGemmAlgo_t, cublasGemmStridedBatchedEx,
        cublasStatus_t, cudaDataType,
    };

    let alpha = 1.0f32;
    let beta = 0.0f32;

    let status = if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: the handle and the three operands are as this fn's contract
        // states; `alpha` and `beta` are host f32 locals, matching the default
        // host pointer mode and the 32F compute type, and outlive the call.
        unsafe {
            cublasGemmStridedBatchedEx(
                handle.cast::<cublasContext>(),
                op_a,
                op_b,
                m,
                n,
                k,
                core::ptr::from_ref(&alpha).cast(),
                a as usize as *const core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                lda,
                stride_a,
                b as usize as *const core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                ldb,
                stride_b,
                core::ptr::from_ref(&beta).cast(),
                c as usize as *mut core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                ldc,
                stride_c,
                batch,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
    };
    if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(status as i32)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dense(
    ctx: &Ctx,
    op: &'static str,
    plan: &MlaPlan,
    q_nope: Tensor,
    q_pe: Tensor,
    layer: &Layer,
    pool: &KvPool,
    qo_indptr: Tensor,
    num_heads: i32,
    sm_scale: f32,
    causal: bool,
    window: Option<u32>,
    o: &mut Tensor,
    lse: u64,
) -> Result<(), Error> {
    // `kernel.mla.path`: Blackwell profiles pick `naive`; otherwise the FA2
    // arm the plan's device fits. The FA2 arms read a 512-wide latent and
    // every row, so a window or another width is the naive kernel's too.
    // A rope part other than 64 wide (GLM-5.3-Flash's none) is the naive
    // kernel's too: the FA2 arms read a 64-wide one beside the latent.
    // An fp8 pool is the naive arm's tensor-core kernel's, which widens it.
    // So are f32 rows, or an f32 cache's.
    if ctx.tuning().mla_naive()
        || q_nope.dtype != Dtype::Bf16
        || (!fp8_rows(pool) && pool.keys.dtype != Dtype::Bf16)
        || window.is_some()
        || layer.kv_lora_rank != 512
        || layer.rope_dim != 64
        || fp8_rows(pool)
    {
        let window = match window {
            None => 0,
            Some(w) => i32::try_from(w)
                .ok()
                .filter(|&w| w > 0)
                .ok_or_else(|| refuse(op, format!("a {w}-token window is not one it reads")))?,
        };
        let num_requests = kv::lanes_of(op, qo_indptr)?;
        return decode::naive::fire(
            ctx,
            op,
            decode::naive::Ptrs {
                q_nope: q_nope.ptr,
                q_pe: q_pe.ptr,
                ckv_pages: layer.ckv_pages,
                kpe_pages: layer.kpe_pages,
                qo_indptr: qo_indptr.ptr,
                kv_page_indices: pool.page_indices.ptr,
                kv_page_indptr: pool.page_indptr.ptr,
                kv_last_page_lens: pool.last_page_lens.ptr,
                o: o.ptr,
                lse,
                selection: 0,
            },
            decode::naive::Shape {
                kv_lora_rank: layer.kv_lora_rank,
                rope_dim: layer.rope_dim,
                page_size: layer.page_size,
                ckv_stride: i64::from(layer.ckv_stride),
                kpe_stride: i64::from(layer.kpe_stride),
                total_tokens: stated(op, o.rows)?,
                num_requests,
                num_heads,
                sm_scale,
                causal,
                top_k: 0,
                window,
                rows: q_nope.dtype,
                cache: pool.keys.dtype,
                fp8: fp8_rows(pool),
            },
        );
    }

    let Some(arm) = decode::fa2::arm_index(plan.device.max_smem_per_sm) else {
        return Err(refuse(
            op,
            "no `DISPATCH_SMEM_CONFIG` arm fits this device's shared memory per SM",
        ));
    };

    let params = decode::fa2::pack(
        plan,
        layer,
        num_heads.unsigned_abs(),
        sm_scale,
        decode::fa2::Buffers {
            q_nope: q_nope.ptr,
            q_pe: q_pe.ptr,
            out: o.ptr,
            kv_page_indices: pool.page_indices.ptr,
            lse,
        },
        lse != 0,
    );
    decode::fa2::fire(
        ctx,
        op,
        arm,
        causal,
        &params,
        decode::fa2::grid(&plan.info, decode::fa2::ARMS[arm]),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_decode(
    ctx: &Ctx,
    q: RaggedTensor,
    plan: &MlaPlan,
    q_pe: Tensor,
    pool: &KvPool,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    window: Option<u32>,
    o: &mut Tensor,
    lse: Option<&mut Tensor>,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_decode";
    let heads = count(OP, "the head count this attention states", heads)?;
    let rope = rope_per_head(OP, q_pe, heads)?;
    let layer = Layer::of(OP, pool, kv_lora_rank, rope)?;
    dispatch_dense(
        ctx,
        OP,
        plan,
        q.data,
        q_pe,
        &layer,
        pool,
        q.indptr,
        heads,
        sm_scale,
        false,
        window,
        o,
        lse_plane(OP, lse, o.rows, heads)?,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_prefill(
    ctx: &Ctx,
    q: RaggedTensor,
    plan: &MlaPlan,
    q_pe: Tensor,
    pool: &KvPool,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    window: Option<u32>,
    o: &mut Tensor,
    lse: Option<&mut Tensor>,
) -> Result<(), Error> {
    const OP: &str = "attn.mla_prefill";
    let heads = count(OP, "the head count this attention states", heads)?;
    let rope = rope_per_head(OP, q_pe, heads)?;
    let layer = Layer::of(OP, pool, kv_lora_rank, rope)?;
    dispatch_dense(
        ctx,
        OP,
        plan,
        q.data,
        q_pe,
        &layer,
        pool,
        q.indptr,
        heads,
        sm_scale,
        true,
        window,
        o,
        lse_plane(OP, lse, o.rows, heads)?,
    )
}

#[allow(clippy::too_many_arguments)]
fn selected(
    ctx: &Ctx,
    op: &'static str,
    q: RaggedTensor,
    q_pe: Tensor,
    selection: Tensor,
    pool: &KvPool,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    causal: bool,
    o: &mut Tensor,
    lse: Option<&mut Tensor>,
) -> Result<(), Error> {
    debug_assert_eq!(selection.dtype, Dtype::I32, "the selection is i32 page ids");
    let heads = count(op, "the head count this attention states", heads)?;
    let rope = rope_per_head(op, q_pe, heads)?;
    let layer = Layer::of(op, pool, kv_lora_rank, rope)?;
    if selection.ptr == 0 {
        return Err(refuse(
            op,
            "the selection this attention attends over is null",
        ));
    }
    if selection.rows != o.rows {
        return Err(refuse(
            op,
            "the selection does not carry one row per query row",
        ));
    }
    let num_requests = kv::lanes_of(op, q.indptr)?;
    let lse = lse_plane(op, lse, o.rows, heads)?;
    #[cfg(feature = "cuda")]
    if let Some(fired) = sparse::fire(
        ctx,
        op,
        &sparse::Shape {
            q: q.data,
            qo_indptr: q.indptr.ptr,
            q_pe,
            selection,
            pool,
            heads,
            kv_lora_rank: layer.kv_lora_rank,
            rope: layer.rope_dim,
            requests: num_requests,
            sm_scale,
            causal,
            lse,
        },
        o,
    ) {
        return fired;
    }
    decode::naive::fire(
        ctx,
        op,
        decode::naive::Ptrs {
            q_nope: q.data.ptr,
            q_pe: q_pe.ptr,
            ckv_pages: layer.ckv_pages,
            kpe_pages: layer.kpe_pages,
            qo_indptr: q.indptr.ptr,
            kv_page_indices: pool.page_indices.ptr,
            kv_page_indptr: pool.page_indptr.ptr,
            kv_last_page_lens: pool.last_page_lens.ptr,
            o: o.ptr,
            lse,
            selection: selection.ptr,
        },
        decode::naive::Shape {
            kv_lora_rank: layer.kv_lora_rank,
            rope_dim: layer.rope_dim,
            page_size: layer.page_size,
            ckv_stride: i64::from(layer.ckv_stride),
            kpe_stride: i64::from(layer.kpe_stride),
            total_tokens: stated(op, o.rows)?,
            num_requests,
            num_heads: heads,
            sm_scale,
            causal,
            top_k: stated(op, selection.width)?,
            window: 0,
            rows: q.data.dtype,
            cache: pool.keys.dtype,
            fp8: fp8_rows(pool),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_decode_selected(
    ctx: &Ctx,
    q: RaggedTensor,
    plan: &MlaPlan,
    q_pe: Tensor,
    selection: Tensor,
    pool: &KvPool,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    o: &mut Tensor,
    lse: Option<&mut Tensor>,
) -> Result<(), Error> {
    let _ = plan;
    selected(
        ctx,
        "attn.mla_decode",
        q,
        q_pe,
        selection,
        pool,
        heads,
        kv_lora_rank,
        sm_scale,
        false,
        o,
        lse,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_selected(
    ctx: &Ctx,
    q: RaggedTensor,
    plan: &MlaPlan,
    q_pe: Tensor,
    selection: Tensor,
    pool: &KvPool,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    o: &mut Tensor,
    lse: Option<&mut Tensor>,
) -> Result<(), Error> {
    let _ = plan;
    selected(
        ctx,
        "attn.mla_prefill",
        q,
        q_pe,
        selection,
        pool,
        heads,
        kv_lora_rank,
        sm_scale,
        true,
        o,
        lse,
    )
}

#[cfg(feature = "cuda")]
#[cfg(test)]
mod tests {
    use super::decode::fa2::{ARMS, BLOCK, arm_index};
    use crate::kernels_cuda::attn::plan::Device;

    #[test]
    fn the_ada_ceiling_takes_the_sixteen_row_arm_and_it_fits_one_block() {
        let arm = arm_index(Device::L40S.max_smem_per_sm).expect("an arm fits the L40S");
        assert_eq!(ARMS[arm].cta_tile_kv, 16);
        assert!(ARMS[arm].smem <= Device::L40S.max_smem_per_block_optin);
        assert_eq!(
            BLOCK,
            [32, 4, 2],
            "a lane, a warp in its warpgroup, a warpgroup"
        );
    }
}
