//! Host-only: cuBLAS/cuBLASLt dense BF16 GEMM wrapper (invoked via `blas_gemm(...)` in `.poem`).

#![allow(clippy::too_many_arguments)]
#![allow(unsafe_code)]

//! The dense bf16 products, nothing timed and no table read: few rows a
//! streaming skeleton covers run on it, the epilogue fused (the gemv one
//! row; the rows skeleton up to its tile of 16 rows of one part, a
//! structural bound), the kernel streaming the weight once through every
//! row; every other
//! runs cuBLASLt's first heuristic algorithm for its shape
//! (its own ranking, deterministic for the shape, the workspace and the
//! library), an anchored region with an epilogue cuBLASLt lands on that
//! algorithm with it, else the product then its epilogue on the row
//! skeleton.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use crate::kernels_cuda::error::Error;
use cudarc::cublas::sys::{
    cublasComputeType_t, cublasContext, cublasGemmAlgo_t, cublasGemmEx, cublasHandle_t,
    cublasOperation_t, cublasSetWorkspace_v2, cublasStatus_t, cudaDataType,
};
use cudarc::cublaslt::sys as lt;
use cudarc::runtime::sys::{cudaGetDevice, cudaGetLastError};

use crate::kernels_cuda::jit::{Ctx, refuse};
use crate::kernels_cuda::linear::skeleton::LtEpilogue;
use crate::kernels_cuda::linear::skeleton::{
    Epilogue, In, MAX_INS, MAX_OUTS, Paging, RowLeg, Skeleton,
};

/// The skeleton that serves `m x n x k` with `epi`, its epilogue fused: the
/// gemv (one row) or the rows skeleton (up to its 16-row tile, one part),
/// the first that covers it, each a warp streaming a weight row through
/// every activation row; past them the skinny skeleton where it covers the
/// product and tiles its rows tighter than cuBLASLt would ([`skinny_rows`]).
/// `None` where none does: the product runs on cuBLASLt.
///
/// A batch-invariant load (`[engine] batch_invariant`) takes no CUDA-core
/// skeleton: they sum K in an order of their own, and a row would land other
/// bits alone than beside a pass's worth of others on the tensor cores. To
/// its 64 rows the skinny skeleton serves wherever it covers the product,
/// its epilogue fused, whatever a time would pick; past them cuBLASLt's
/// first algorithm of its order.
fn streamed(ctx: &Ctx, epi: &Epilogue, w: u64, m: i32, n: i32, k: i32) -> Option<Skeleton> {
    note_order_shape(
        m,
        n.saturating_mul(i32::try_from(epi.parts()).unwrap_or(1)),
        k,
    );
    let tuning = ctx.tuning();
    if tuning.batch_invariant {
        note_invariant(
            w,
            m,
            n.saturating_mul(i32::try_from(epi.parts()).unwrap_or(1)),
            k,
        );
        if m <= crate::kernels_cuda::linear::skinny::ROWS as i32
            && Skeleton::Skinny.covers(epi, m, n, k, &tuning)
        {
            return Some(Skeleton::Skinny);
        }
    }
    // At 12..=16 rows a 16-row `mma.sync` tile (`Skeleton::Skinny`) is >=75%
    // full; once the bank has enough 64-column tiles to occupy at least half
    // the device's SMs (e.g. wide QKV projections and `lm_head`), tensor-core
    // `skinny_skeleton` beats scalar-FMA `rows_skeleton` while narrow banks
    // stay on K-split `rows_skeleton`.
    if m >= 12
        && m <= crate::kernels_cuda::linear::skeleton::ROWS_M as i32
        && Skeleton::Skinny.covers(epi, m, n, k, &tuning)
    {
        let sms = ctx.multiprocessors().unwrap_or(1).max(1);
        let tiles = u32::try_from(n).unwrap_or(0) / 64;
        if tiles >= (sms / 2).max(1) {
            return Some(Skeleton::Skinny);
        }
    }
    // Past `kernel.gemm.streamed_until` rows the CUDA-core streaming
    // skeletons' FMAs outrun the weight's bytes: the tensor cores take them.
    let streams = !tuning.batch_invariant
        && u32::try_from(m).is_ok_and(|rows| rows <= tuning.gemm_streamed_until());
    [Skeleton::Gemv, Skeleton::Rows]
        .into_iter()
        .filter(|_| streams)
        .find(|s| s.covers(epi, m, n, k, &tuning))
        .or_else(|| {
            let rows = u32::try_from(m).ok()?;
            let cols = u32::try_from(n).ok()?.checked_mul(epi.parts())?;
            let depth = u32::try_from(k).ok()?;
            if !Skeleton::Skinny.covers(epi, m, n, k, &tuning) {
                return None;
            }
            let stated = skinny_rows(&tuning, rows, cols, depth).is_some();
            // Where the device's measured product times are laid (a served
            // load's), they choose among the candidates that sum in the
            // tile rule's stated one's order; unmeasured, the stated one
            // serves, noted.
            let Some(routes) = ctx.routes() else {
                return stated.then_some(Skeleton::Skinny);
            };
            let listed = candidates(&tuning, rows, cols, depth, stated);
            let codes: Vec<_> = listed
                .iter()
                .map(|c| crate::kernels_cuda::linear::routes::Candidate {
                    code: c.code,
                    reduction: c.serves.reduction(),
                })
                .collect();
            let shape = crate::kernels_cuda::linear::routes::Shape {
                kind: crate::kernels_cuda::linear::routes::Kind::Plain,
                rows: cols,
                k: depth,
                m: rows,
            };
            let picked = routes.pick(shape, w, &codes);
            let chosen = listed.iter().find(|c| c.code == picked)?;
            match chosen.serves {
                Serves::Skinny => {
                    clear_lt_pick(rows, cols, depth);
                    Some(Skeleton::Skinny)
                }
                Serves::Lt(heuristic, _) => {
                    lay_lt_pick(rows, cols, depth, heuristic);
                    None
                }
            }
        })
}

/// Pure host-side dispatch selector returning the exact instantiation key
/// chosen by [`streamed`] / [`Skeleton::kernel`] for a dense bf16 product of
/// `m x n x k` (using the same 12..=16 wide-bank skinny rule, `Skeleton::covers`,
/// and `skinny_rows` threshold as production dispatch; cuBLASLt fallback
/// builds no JIT instantiation).
#[cfg(test)]
pub(crate) fn select_instantiation_key(
    tuning: &crate::kernels_cuda::tuning::Tuning,
    sms: u32,
    epi: &Epilogue,
    m: u32,
    n: u32,
    k: u32,
    prefer_skinny_past_rows: bool,
) -> Option<String> {
    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
    let chosen = if mi >= 12
        && mi <= crate::kernels_cuda::linear::skeleton::ROWS_M as i32
        && Skeleton::Skinny.covers(epi, mi, ni, ki, tuning)
        && (n / 64) >= (sms.max(1) / 2).max(1)
    {
        Some(Skeleton::Skinny)
    } else if let Some(s) = [Skeleton::Gemv, Skeleton::Rows]
        .into_iter()
        .find(|s| s.covers(epi, mi, ni, ki, tuning))
    {
        Some(s)
    } else if Skeleton::Skinny.covers(epi, mi, ni, ki, tuning) && prefer_skinny_past_rows {
        Some(Skeleton::Skinny)
    } else {
        None
    };
    chosen.and_then(|s| {
        s.kernel(epi, m, n, k, tuning)
            .ok()
            .map(|k| k.name.to_owned())
    })
}

/// The rows the skinny skeleton pads `m` to, where it runs a dense product
/// of `m x n x k` in place of cuBLASLt: past the rows skeleton's 16-row tile
/// both stream the weight once over whole mma tiles of rows, so the one
/// whose tile pads the rows least does the least work. The skinny skeleton
/// tiles `m` in mma.sync's 16 rows within its one 64-row block; cuBLASLt's
/// first heuristic algorithm ([`tile`]) pads to its tile's rows. `Some`
/// where the skinny tile is the tighter (or cuBLASLt offers none), derived
/// from the two tiles: nothing timed. Up to the rows skeleton's tile a
/// product stays the streaming skeletons' or the library's few-row kernels'
/// (which split K to fill the device); the skeleton's coverage
/// (`kernel.gemm.skinny_rows`, the chip's own) bounds whether it runs at all.
#[must_use]
pub fn skinny_rows(
    tuning: &crate::kernels_cuda::tuning::Tuning,
    m: u32,
    n: u32,
    k: u32,
) -> Option<u32> {
    let skinny = m.next_multiple_of(16);
    if m <= crate::kernels_cuda::linear::skeleton::ROWS_M
        || skinny > crate::kernels_cuda::linear::skinny::ROWS.min(tuning.gemm_skinny_rows())
    {
        return None;
    }
    match tile_rows(tuning, m, n, k) {
        Some(rows) if m.next_multiple_of(rows) <= skinny => None,
        _ => Some(skinny),
    }
}

const fn dev(address: u64) -> *const c_void {
    address as usize as *const c_void
}

const fn dev_mut(address: u64) -> *mut c_void {
    address as usize as *mut c_void
}

fn clear_error() {
    // SAFETY: takes no arguments; it only clears this thread's sticky error.
    let _ = unsafe { cudaGetLastError() };
}

fn current_device() -> i32 {
    let mut device: i32 = 0;
    // SAFETY: `device` is a local out-pointer; on an error it keeps its 0.
    let _ = unsafe { cudaGetDevice(&raw mut device) };
    device
}

#[derive(Clone, Copy, Debug)]
struct Call {
    act: u64,
    w: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
}

/// `y = act . w^T` over bf16 operands, on cuBLASLt's first heuristic
/// algorithm for the shape.
pub(crate) fn act_x_wt(
    ctx: &Ctx,
    op: &'static str,
    act: u64,
    w: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), Error> {
    if m <= 0 || n <= 0 || k <= 0 {
        return Ok(());
    }
    let handle: cublasHandle_t = ctx.cublas(op)?.cast::<cublasContext>();
    let call = Call { act, w, y, m, n, k };
    let tuning = ctx.tuning();
    // A product bound by its weight's read streams it once.
    if let Some(skeleton) = streamed(ctx, Epilogue::store(), w, m, n, k) {
        skeleton.fire(ctx, Epilogue::store(), w, act, &[], &[y], None, m, n, k)?;
        size_lt_leg(ctx, op, skeleton)?;
        return Ok(());
    }
    // A prefill's wide product on cuBLAS's own algorithm with a split's
    // partials summed in bf16, as torch runs it by default
    // (`kernel.gemm.bf16_split_from`); the handle is set back at once.
    if tuning.gemm_bf16_split_from() > 0
        && m >= i32::try_from(tuning.gemm_bf16_split_from()).unwrap_or(i32::MAX)
    {
        // SAFETY: `handle` is this context's live cuBLAS handle.
        unsafe {
            cudarc::cublas::sys::cublasSetMathMode(
                handle,
                cudarc::cublas::sys::cublasMath_t::CUBLAS_DEFAULT_MATH,
            )
        };
        let status = gemm_ex(
            handle,
            call,
            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        // SAFETY: as above.
        unsafe {
            cudarc::cublas::sys::cublasSetMathMode(
                handle,
                cudarc::cublas::sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
        };
        if status != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(refuse(
                op,
                format!("`cublasGemmEx` answered {status:?} at M={m} N={n} K={k}"),
            ));
        }
        return Ok(());
    }
    let (plan, lt_handle, want) = with_device(|device| {
        device.configure(lt_workspace_bytes(&tuning));
        (
            device.plan_for(call),
            device.lt.handle,
            device.lt.workspace_bytes,
        )
    });
    let (ws, ws_bytes) = lt_workspace(ctx, op, want);
    // cuBLASLt's first heuristic where it offers one this context's
    // workspace holds, else cuBLAS's own algorithm: chosen up front, its
    // failure refused by name.
    if let Some(plan) = plan.as_deref()
        && let Some(heuristic) = plan.heuristics.first()
        && !lt_handle.is_null()
        && heuristic.workspaceSize <= ws_bytes
    {
        let status = run_lt(
            lt_handle,
            plan,
            &heuristic.algo,
            ctx.stream(),
            call,
            ws,
            ws_bytes,
        );
        if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            clear_error();
            return Err(refuse(
                op,
                format!("cuBLASLt's first heuristic answered {status:?} at M={m} N={n} K={k}"),
            ));
        }
        return Ok(());
    }
    // SAFETY: `handle` is this context's live cuBLAS handle, bound to its
    // stream; `ws` is a device slab of `ws_bytes` the context owns.
    unsafe {
        cublasSetWorkspace_v2(handle, ws, ws_bytes);
    }
    let status = gemm_ex(
        handle,
        call,
        cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    if status != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Err(refuse(
            op,
            format!(
                "cuBLASLt has no algorithm and `cublasGemmEx` answered {status:?} at M={m} N={n} K={k}"
            ),
        ));
    }
    Ok(())
}

/// In a size-only walk with the routes laid, a product the skinny skeleton
/// serves is one the routes may later serve on cuBLASLt
/// (`routes_by_body`): its cuBLASLt workspace is sized too, the slab alone,
/// asking cuBLASLt for no plan or heuristic of a product the walk does not
/// run on it.
fn size_lt_leg(ctx: &Ctx, op: &'static str, skeleton: Skeleton) -> Result<(), Error> {
    if !(crate::kernels_cuda::sizing::active()
        && matches!(skeleton, Skeleton::Skinny)
        && ctx.routes().is_some())
    {
        return Ok(());
    }
    let tuning = ctx.tuning();
    let want = with_device(|device| {
        device.configure(lt_workspace_bytes(&tuning));
        device.lt.workspace_bytes
    });
    ctx.scratch_stream(op, LT_WORKSPACE, want)?;
    Ok(())
}

/// The workspace cuBLASLt plans a product within under `tuning`
/// (`kernel.gemm.workspace_mb`). A batch-invariant load lays none: an
/// algorithm that splits K sums its partials in an order of its own, and
/// without a workspace cuBLASLt ranks only unsplit ones.
fn lt_workspace_bytes(tuning: &crate::kernels_cuda::tuning::Tuning) -> usize {
    if tuning.batch_invariant {
        0
    } else {
        (tuning.gemm_workspace_mb() as usize) << 20
    }
}

/// The cuBLASLt workspace a product runs with: the stream's slab of `want`
/// bytes, or none on a context that lays no such slab (a heuristic that
/// needs one is then not chosen).
fn lt_workspace(ctx: &Ctx, op: &'static str, want: usize) -> (*mut c_void, usize) {
    match ctx.scratch_stream(op, LT_WORKSPACE, want) {
        Ok(ws) if !ws.is_null() => (ws, want),
        _ => (std::ptr::null_mut(), 0),
    }
}

/// `outs = epi(act . w^T)`, an anchored region over a dense bf16 bank of
/// `parts · n` rows: on cuBLASLt's own epilogue where it lands it (one
/// result), else the plain product then the epilogue on the row skeleton.
/// False, landing nothing, only where the row skeleton does not carry that
/// leg either, which the fold never forms.
pub(crate) fn anchored(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: u64,
    w: u64,
    ins: &[In],
    outs: &[u64],
    paging: Option<Paging>,
    m: i32,
    n: i32,
    k: i32,
) -> Result<bool, Error> {
    if m <= 0 || n <= 0 || k <= 0 || epi.plain() || ins.len() > MAX_INS || outs.len() > MAX_OUTS {
        return Ok(false);
    }
    // Which leg serves a product turns on its rows (the streamed
    // skeletons' row bounds), and a fire's rows are not the walk's: a walk
    // lays the unfused legs' slabs wherever a fire of its composition may
    // reach them, whatever leg the walk itself takes.
    if crate::kernels_cuda::sizing::active()
        && let Some(rows) = unfused_rows(ctx, epi, outs.len(), m, n, k)
    {
        size_unfused_leg(ctx, op, epi, rows, n)?;
    }
    if let Some(skeleton) = streamed(ctx, epi, w, m, n, k) {
        skeleton.fire(ctx, epi, w, act, ins, outs, paging, m, n, k)?;
        size_lt_leg(ctx, op, skeleton)?;
        return Ok(true);
    }
    if let [out] = outs
        && epi.parts() == 1
        && on_lt(ctx, op, epi, act, w, ins, *out, m, n, k)?
    {
        return Ok(true);
    }
    unfused(ctx, op, epi, act, w, ins, outs, paging, m, n, k)
}

/// `out = epi(act . w^T)` on cuBLASLt's own epilogue alone, at cuBLASLt's
/// first heuristic algorithm for the product with that epilogue within the
/// workspace the context holds. False, landing nothing, where the epilogue
/// is none of cuBLASLt's or cuBLASLt offers no algorithm for it; the chosen
/// one failing is a fault.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_lt(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: u64,
    w: u64,
    ins: &[In],
    out: u64,
    m: i32,
    n: i32,
    k: i32,
) -> Result<bool, Error> {
    let Some(epilogue) = epi.lt() else {
        return Ok(false);
    };
    let tuning = ctx.tuning();
    let call = Call {
        act,
        w,
        y: out,
        m,
        n,
        k,
    };
    let (plan, lt_handle, want) = with_device(|device| {
        device.configure(lt_workspace_bytes(&tuning));
        (
            device.plan_for(call),
            device.lt.handle,
            device.lt.workspace_bytes,
        )
    });
    let Some(plan) = plan else {
        return Ok(false);
    };
    if lt_handle.is_null() {
        return Ok(false);
    }
    let (ws, ws_bytes) = lt_workspace(ctx, op, want);
    let bias = ins.first().map_or(0, |b| b.base());
    run_lt_epilogue(
        lt_handle,
        &plan,
        ctx.stream(),
        call,
        epilogue,
        bias,
        ws,
        ws_bytes,
    )
    .map_err(|why| {
        refuse(
            op,
            format!("cuBLASLt's epilogue {why} at M={m} N={n} K={k}"),
        )
    })
}

/// `outs = epi(act . w^T)` on the unfused leg: the plain product into
/// scratch, then the
/// epilogue over it on the row skeleton, a run of rows at a time so the
/// scratch stays within [`UNFUSED_BYTES`]. False, landing nothing, where
/// the row skeleton does not carry the leg.
#[allow(clippy::too_many_arguments)]
fn unfused(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: u64,
    w: u64,
    ins: &[In],
    outs: &[u64],
    paging: Option<Paging>,
    m: i32,
    n: i32,
    k: i32,
) -> Result<bool, Error> {
    if biased_on_lt(ctx, op, epi, act, w, ins, outs, paging, m, n, k)? {
        return Ok(true);
    }
    let Some(leg) = RowLeg::of(epi, n.unsigned_abs()) else {
        return Ok(false);
    };
    let wide = n as usize * epi.parts() as usize;
    let row_bytes = wide * epi.product_bytes();
    let budget = ctx
        .scratch_stream_laid(ANCHOR_PRODUCTS)
        .map_or(UNFUSED_BYTES, |laid| laid.min(UNFUSED_BYTES));
    let run = (budget / row_bytes).clamp(1, m as usize);
    let products = ctx
        .scratch_stream(op, ANCHOR_PRODUCTS, run * row_bytes)?
        .addr() as u64;
    let mut from = 0usize;
    while from < m as usize {
        let rows = run.min(m as usize - from);
        let at = |base: u64, width: usize| base + (from * width * 2) as u64;
        let ins: Vec<In> = ins.iter().map(|input| input.at_row(from)).collect();
        let outs: Vec<u64> = (0..outs.len())
            .zip(outs)
            .map(|(r, &out)| {
                // a cache's rows are its page's and slot's, not the run's
                if epi.paged(r).is_some() {
                    out
                } else {
                    at(out, epi.window(r, n.unsigned_abs()).width as usize)
                }
            })
            .collect();
        let rows_i = i32::try_from(rows).unwrap_or(i32::MAX);
        product(
            ctx,
            op,
            epi,
            at(act, k as usize),
            w,
            products,
            rows_i,
            wide as i32,
            k,
        )?;
        // a paged result's live rows from the run's first
        let paging = paging.map(|p| Paging {
            valid: if p.valid == 0 {
                0
            } else {
                p.valid + from as u64
            },
            ..p
        });
        leg.fire(
            epi,
            ctx,
            products,
            &ins,
            &outs,
            paging,
            rows_i.unsigned_abs(),
            n.unsigned_abs(),
        )?;
        from += rows;
    }
    Ok(true)
}

/// The unfused leg of an epilogue whose product is read only as its bias
/// sum rounded to bf16 ([`Epilogue::twin`]): cuBLASLt's bias epilogue lands
/// that rounded sum, bf16, and the twin's row leg reads it with the bias at
/// zero, so the f32 products are never stored. False, landing nothing, where
/// the epilogue has no twin, or cuBLASLt no algorithm for the bias epilogue.
#[allow(clippy::too_many_arguments)]
fn biased_on_lt(
    ctx: &Ctx,
    op: &'static str,
    epi: &'static Epilogue,
    act: u64,
    w: u64,
    ins: &[In],
    outs: &[u64],
    paging: Option<Paging>,
    m: i32,
    n: i32,
    k: i32,
) -> Result<bool, Error> {
    let Some((twin, bias_at)) = epi.twin() else {
        return Ok(false);
    };
    if epi.parts() != 1 || bias_at >= ins.len() {
        return Ok(false);
    }
    let Some(leg) = RowLeg::of(twin, n.unsigned_abs()) else {
        return Ok(false);
    };
    let tuning = ctx.tuning();
    let width = n as usize;
    let row_bytes = width * 2;
    let budget = ctx
        .scratch_stream_laid(ANCHOR_PRODUCTS)
        .map_or(UNFUSED_BYTES, |laid| laid.min(UNFUSED_BYTES));
    let run = (budget / row_bytes).clamp(1, m as usize);
    let products = ctx
        .scratch_stream(op, ANCHOR_PRODUCTS, run * row_bytes)?
        .addr() as u64;
    let zero = ctx
        .scratch_stream_zeroed(op, ANCHOR_ZERO_BIAS, row_bytes)?
        .addr() as u64;
    let bias = ins[bias_at].base();
    let (lt_handle, want) = with_device(|device| {
        device.configure(lt_workspace_bytes(&tuning));
        (device.lt.handle, device.lt.workspace_bytes)
    });
    if lt_handle.is_null() {
        return Ok(false);
    }
    let mut from = 0usize;
    while from < m as usize {
        let rows = run.min(m as usize - from);
        let rows_i = i32::try_from(rows).unwrap_or(i32::MAX);
        let call = Call {
            act: act + (from * k as usize * 2) as u64,
            w,
            y: products,
            m: rows_i,
            n,
            k,
        };
        let Some(plan) = with_device(|device| device.plan_for(call)) else {
            if from == 0 {
                return Ok(false);
            }
            return Err(refuse(
                op,
                format!("cuBLASLt planned no product at M={rows_i} N={n} K={k}"),
            ));
        };
        let (ws, ws_bytes) = lt_workspace(ctx, op, want);
        let landed = run_lt_epilogue(
            lt_handle,
            &plan,
            ctx.stream(),
            call,
            LtEpilogue::Bias,
            bias,
            ws,
            ws_bytes,
        )
        .map_err(|why| {
            refuse(
                op,
                format!("cuBLASLt's bias epilogue {why} at M={rows_i} N={n} K={k}"),
            )
        })?;
        if !landed {
            if from == 0 {
                return Ok(false);
            }
            return Err(refuse(
                op,
                format!("cuBLASLt's bias epilogue landed nothing at M={rows_i} N={n} K={k}"),
            ));
        }
        let run_ins: Vec<In> = ins
            .iter()
            .enumerate()
            .map(|(i, input)| {
                if i == bias_at {
                    In::column(zero)
                } else {
                    input.at_row(from)
                }
            })
            .collect();
        let run_outs: Vec<u64> = (0..outs.len())
            .zip(outs)
            .map(|(r, &out)| {
                // a cache's rows are its page's and slot's, not the run's
                if epi.paged(r).is_some() {
                    out
                } else {
                    out + (from * epi.window(r, n.unsigned_abs()).width as usize * 2) as u64
                }
            })
            .collect();
        // a paged result's live rows from the run's first
        let run_paging = paging.map(|p| Paging {
            valid: if p.valid == 0 {
                0
            } else {
                p.valid + from as u64
            },
            ..p
        });
        leg.fire(
            twin,
            ctx,
            products,
            &run_ins,
            &run_outs,
            run_paging,
            rows_i.unsigned_abs(),
            n.unsigned_abs(),
        )?;
        from += rows;
    }
    Ok(true)
}

/// A bias of zeros, one a column: the twin's, its products already biased.
const ANCHOR_ZERO_BIAS: &str = "linear.anchor_zero_bias";

/// `y = act . w^T` as `epi` reads its products: rounded to bf16, or its f32
/// sums.
#[allow(clippy::too_many_arguments)]
fn product(
    ctx: &Ctx,
    op: &'static str,
    epi: &Epilogue,
    act: u64,
    w: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), Error> {
    if epi.rounds() {
        act_x_wt(ctx, op, act, w, y, m, n, k)
    } else {
        act_x_wt_f32(ctx, op, act, w, y, m, n, k)
    }
}

/// The most scratch the unfused leg's products take at once.
const UNFUSED_BYTES: usize = 256 << 20;

/// The bytes a row of the unfused leg's products takes, where the row
/// skeleton carries the leg.
fn unfused_row_bytes(epi: &Epilogue, n: i32) -> Option<usize> {
    RowLeg::of(epi, n.unsigned_abs())?;
    Some(n as usize * epi.parts() as usize * epi.product_bytes())
}

/// The rows of `m` the unfused leg lands at once.
fn unfused_run(row_bytes: usize, m: i32) -> usize {
    (UNFUSED_BYTES / row_bytes).clamp(1, m as usize)
}

/// The bytes a row of the bias twin's products takes, where its leg
/// carries `epi`: cuBLASLt's product and bias, then the rest of `epi` on
/// the row skeleton over a zero bias.
fn biased_row_bytes(epi: &Epilogue, n: i32) -> Option<usize> {
    epi.twin()
        .filter(|(twin, _)| epi.parts() == 1 && RowLeg::of(twin, n.unsigned_abs()).is_some())
        .map(|_| n as usize * 2)
}

/// The rows of the unfused legs' slabs a walk of `m` rows of `epi` lays:
/// `m` where some row count a fire of it may launch at, up to `m`
/// ([`sizing::rows_upto`]), is past what the streamed skeletons serve and
/// cuBLASLt plans no product of it whole (`on_lt`'s plan, for an epilogue
/// cuBLASLt carries); else none.
///
/// [`sizing::rows_upto`]: crate::kernels_cuda::sizing::rows_upto
fn unfused_rows(ctx: &Ctx, epi: &Epilogue, outs: usize, m: i32, n: i32, k: i32) -> Option<i32> {
    let lt_shape = outs == 1 && epi.parts() == 1 && epi.lt().is_some();
    let workspace = lt_workspace_bytes(&ctx.tuning());
    let upto = u32::try_from(m).unwrap_or(0);
    crate::kernels_cuda::sizing::rows_upto(upto)
        .into_iter()
        .filter_map(|rows| i32::try_from(rows).ok())
        .any(|rows| {
            !streams(ctx, epi, rows, n, k)
                && !(lt_shape
                    && with_device(|device| {
                        device.configure(workspace);
                        device.plans(rows, n, k)
                    }))
        })
        .then_some(m)
}

/// Whether [`streamed`] serves `rows` of `epi` on a streamed skeleton
/// whatever routes a served load lays: a row count the routes choose for
/// may go to cuBLASLt.
fn streams(ctx: &Ctx, epi: &Epilogue, rows: i32, n: i32, k: i32) -> bool {
    let tuning = ctx.tuning();
    let skinny = Skeleton::Skinny.covers(epi, rows, n, k, &tuning);
    let sms = ctx.multiprocessors().unwrap_or(1).max(1);
    let wide = u32::try_from(n).unwrap_or(0) / 64 >= (sms / 2).max(1);
    if (12..=crate::kernels_cuda::linear::skeleton::ROWS_M as i32).contains(&rows) && skinny && wide
    {
        return true;
    }
    if u32::try_from(rows).is_ok_and(|r| r <= tuning.gemm_streamed_until())
        && [Skeleton::Gemv, Skeleton::Rows]
            .iter()
            .any(|s| s.covers(epi, rows, n, k, &tuning))
    {
        return true;
    }
    ctx.routes().is_none()
        && skinny
        && u32::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(epi.parts()))
            .is_some_and(|cols| {
                skinny_rows(&tuning, rows.unsigned_abs(), cols, k.unsigned_abs()).is_some()
            })
}

/// A size-only walk's ask of the unfused legs' slabs for `m` rows of `epi`:
/// the products of whichever leg carries it, and the bias twin's zero bias.
fn size_unfused_leg(
    ctx: &Ctx,
    op: &'static str,
    epi: &Epilogue,
    m: i32,
    n: i32,
) -> Result<(), Error> {
    let biased = biased_row_bytes(epi, n);
    let products = [unfused_row_bytes(epi, n), biased]
        .into_iter()
        .flatten()
        .map(|row_bytes| unfused_run(row_bytes, m) * row_bytes)
        .max();
    if let Some(bytes) = products {
        ctx.scratch_stream(op, ANCHOR_PRODUCTS, bytes)?;
    }
    if let Some(row_bytes) = biased {
        ctx.scratch_stream_zeroed(op, ANCHOR_ZERO_BIAS, row_bytes)?;
    }
    Ok(())
}

/// The plane an anchored region's unfused leg lands its products in.
const ANCHOR_PRODUCTS: &str = "linear.anchor_products";

fn gemm_ex(handle: cublasHandle_t, call: Call, algo: cublasGemmAlgo_t) -> cublasStatus_t {
    let alpha = 1.0f32;
    let beta = 0.0f32;
    if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        crate::kernels_cuda::sizing::counted();
        cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: `handle` is a live cuBLAS handle (a `Ctx`'s, or the arena's
        // borrowed one) and `alpha`/`beta` are host f32 locals, as the default
        // pointer mode and the 32F compute type take. `call` names an `m x k`
        // act, an `n x k` weight and an `m x n` y, all bf16: the caller's
        // tensors, or the arena's slabs allocated at those sizes.
        unsafe {
            cublasGemmEx(
                handle,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                call.n,
                call.m,
                call.k,
                std::ptr::from_ref(&alpha).cast(),
                dev(call.w),
                cudaDataType::CUDA_R_16BF,
                call.k,
                dev(call.act),
                cudaDataType::CUDA_R_16BF,
                call.k,
                std::ptr::from_ref(&beta).cast(),
                dev_mut(call.y),
                cudaDataType::CUDA_R_16BF,
                call.n,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                algo,
            )
        }
    }
}

/// `y = act . w^T` over bf16 operands landing f32, one cuBLAS call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn act_x_wt_f32(
    ctx: &Ctx,
    op: &'static str,
    act: u64,
    w: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), Error> {
    let handle: cublasHandle_t = ctx.cublas(op)?.cast::<cublasContext>();
    let call = Call { act, w, y, m, n, k };
    let status = gemm_ex_f32(handle, call);
    if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(crate::kernels_cuda::jit::refuse(
            op,
            format!("cuBLAS answered {status:?}"),
        ))
    }
}

/// `call`'s product landing f32 (`call.y` an `m x n` f32 plane) on
/// `handle`'s stream: an anchored region's products where it reads them as
/// they are summed.
fn gemm_ex_f32(handle: cublasHandle_t, call: Call) -> cublasStatus_t {
    let (alpha, beta) = (1.0f32, 0.0f32);
    if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        crate::kernels_cuda::sizing::counted();
        cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: `handle` is a live cuBLAS handle bound to the caller's stream;
        // the operands are device rows of the call's extents.
        unsafe {
            cublasGemmEx(
                handle,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                call.n,
                call.m,
                call.k,
                std::ptr::from_ref(&alpha).cast(),
                dev(call.w),
                cudaDataType::CUDA_R_16BF,
                call.k,
                dev(call.act),
                cudaDataType::CUDA_R_16BF,
                call.k,
                std::ptr::from_ref(&beta).cast(),
                dev_mut(call.y),
                cudaDataType::CUDA_R_32F,
                call.n,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
    }
}

const LT_WORKSPACE: &str = "linear.lt_workspace";

struct LtCtx {
    handle: lt::cublasLtHandle_t,
    workspace_bytes: usize,
}

// SAFETY: the cuBLASLt handle holds no stream or workspace (each matmul
// names its own) and is only created or read under the device's mutex;
// nothing in it is tied to the creating thread.
unsafe impl Send for LtCtx {}

impl LtCtx {
    fn ensure(&mut self) -> bool {
        if self.handle.is_null()
            // SAFETY: `self.handle` is null here, so this writes a fresh handle and leaks none.
            && unsafe { lt::cublasLtCreate(&raw mut self.handle) }
                != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
        {
            return false;
        }
        !self.handle.is_null()
    }
}

struct LtPlan {
    op_desc: lt::cublasLtMatmulDesc_t,
    a_desc: lt::cublasLtMatrixLayout_t,
    b_desc: lt::cublasLtMatrixLayout_t,
    c_desc: lt::cublasLtMatrixLayout_t,
    heuristics: Vec<lt::cublasLtMatmulHeuristicResult_t>,
}

// SAFETY: the descriptors are host objects cuBLASLt allocates with no
// thread affinity; a plan is built whole before it is shared and freed
// once, by whichever thread drops the last `Arc`.
unsafe impl Send for LtPlan {}

// SAFETY: after `build_lt_plan` returns nothing writes a plan's
// descriptors: `run_lt` and `cublasLtMatmulAlgoCheck` only read them,
// and `run_lt_epilogue` sets its epilogue on a descriptor of its own.
unsafe impl Sync for LtPlan {}

impl Drop for LtPlan {
    fn drop(&mut self) {
        // SAFETY: each handle is one `build_lt_plan` created for this plan alone;
        // null ones (a build that failed part way) are skipped, and each is
        // freed once.
        unsafe {
            if !self.c_desc.is_null() {
                let _ = lt::cublasLtMatrixLayoutDestroy(self.c_desc);
            }
            if !self.b_desc.is_null() {
                let _ = lt::cublasLtMatrixLayoutDestroy(self.b_desc);
            }
            if !self.a_desc.is_null() {
                let _ = lt::cublasLtMatrixLayoutDestroy(self.a_desc);
            }
            if !self.op_desc.is_null() {
                let _ = lt::cublasLtMatmulDescDestroy(self.op_desc);
            }
        }
    }
}

/// `m x n x k`'s plan: its descriptors and cuBLASLt's first heuristic
/// algorithm for it (cuBLASLt's own ranking, deterministic for the shape,
/// the workspace and the library), its K splits' partials summed in f32.
fn build_lt_plan(
    lt_handle: lt::cublasLtHandle_t,
    workspace_bytes: usize,
    m: i32,
    n: i32,
    k: i32,
) -> Option<LtPlan> {
    let ok = lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let mut plan = LtPlan {
        op_desc: std::ptr::null_mut(),
        a_desc: std::ptr::null_mut(),
        b_desc: std::ptr::null_mut(),
        c_desc: std::ptr::null_mut(),
        heuristics: Vec::new(),
    };
    // SAFETY: `plan.op_desc` is a local out-pointer.
    if unsafe {
        lt::cublasLtMatmulDescCreate(
            &raw mut plan.op_desc,
            lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt::cudaDataType::CUDA_R_32F,
        )
    } != ok
    {
        return None;
    }
    for (attribute, operation) in [
        (
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            cublasOperation_t::CUBLAS_OP_T,
        ),
        (
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            cublasOperation_t::CUBLAS_OP_N,
        ),
    ] {
        // SAFETY: `op_desc` was just created; `operation` is a local of the
        // attribute's type and size, which cuBLASLt copies.
        if unsafe {
            lt::cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                attribute,
                std::ptr::from_ref(&operation).cast(),
                std::mem::size_of::<cublasOperation_t>(),
            )
        } != ok
        {
            return None;
        }
    }
    for (desc, rows, cols, ld) in [
        (&raw mut plan.a_desc, k, n, k),
        (&raw mut plan.b_desc, k, m, k),
        (&raw mut plan.c_desc, n, m, n),
    ] {
        // SAFETY: `desc` points at a field of the local `plan`; the dims are plain integers.
        if unsafe {
            lt::cublasLtMatrixLayoutCreate(
                desc,
                lt::cudaDataType::CUDA_R_16BF,
                u64::try_from(rows).ok()?,
                u64::try_from(cols).ok()?,
                i64::from(ld),
            )
        } != ok
        {
            return None;
        }
    }
    plan.heuristics = vec![first_heuristic(
        lt_handle,
        workspace_bytes,
        plan.op_desc,
        &plan,
        (n, k),
    )?];
    Some(plan)
}

/// cuBLASLt's first heuristic algorithm for the product `op_desc` states
/// (the plain product, or one with its epilogue set) over `plan`'s layouts,
/// within `workspace_bytes`, a K split's partials summed in f32, of those
/// that sum in the tensor cores' order ([`tensor_order`]): its own ranking,
/// deterministic for the shape, the epilogue, the workspace and the
/// library. Its first of any order where it ranks none of that one among
/// its first [`ORDER_SEARCH`]; `None` where it offers none.
fn first_heuristic(
    lt_handle: lt::cublasLtHandle_t,
    workspace_bytes: usize,
    op_desc: lt::cublasLtMatmulDesc_t,
    plan: &LtPlan,
    (n, k): (i32, i32),
) -> Option<lt::cublasLtMatmulHeuristicResult_t> {
    let ranked = heuristics(lt_handle, workspace_bytes, op_desc, plan, ORDER_SEARCH)?;
    ranked
        .iter()
        .find(|h| tensor_order(&h.algo, n, k))
        .or_else(|| ranked.first())
        .copied()
}

/// How far down cuBLASLt's ranking a product looks for an algorithm that
/// sums in the tensor cores' order.
const ORDER_SEARCH: usize = 16;

/// The cuBLASLt algorithms (`CUBLASLT_ALGO_CONFIG_ID`) that may sum K in
/// the tensor cores' order, unsplit: each output's K steps in turn through
/// the `mma` tiles, as the skinny skeleton sums them, so a row lands the
/// same bits whatever the rows beside it and whatever tile serves it. On
/// sm89 these landed the skinny skeleton's bits over twenty products, 2 to
/// 8192 rows, where others sum in orders of their own (id 31 at every shape
/// it was ranked, id 30 at some, id 13 at one row, and any split of K); yet
/// id 5 lands other bits there at some products and not at others. Another
/// device or library may tile them otherwise too, so each is only taken as
/// the tensor cores' at a product once [`order_check`] has found it landing
/// those bits there on this device.
const TENSOR_ORDER_IDS: &[u32] = &[5, 6, 21];

/// The id of [`TENSOR_ORDER_IDS`] `algo` runs, K unsplit; `None` for any
/// other algorithm.
fn claimed_order(algo: &lt::cublasLtMatmulAlgo_t) -> Option<u32> {
    use lt::cublasLtMatmulAlgoConfigAttributes_t as A;
    algo_config(algo, A::CUBLASLT_ALGO_CONFIG_ID)
        .filter(|id| TENSOR_ORDER_IDS.contains(id))
        .filter(|_| {
            algo_config(algo, A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM).is_some_and(|split| split <= 1)
        })
}

/// The ids of [`TENSOR_ORDER_IDS`] each device's [`order_check`] found
/// summing in the tensor cores' order, by device, and for each product (its
/// columns and depth) those it ran there; a device or product unchecked
/// holds none.
fn ordered_ids() -> &'static Mutex<HashMap<i32, Ordered>> {
    static IDS: OnceLock<Mutex<HashMap<i32, Ordered>>> = OnceLock::new();
    IDS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// What [`order_check`] found on a device: by a product's columns and
/// depth, the ids of [`TENSOR_ORDER_IDS`] that landed the skinny
/// skeleton's bits there and nowhere missed them.
type Ordered = BTreeMap<(i32, i32), Vec<u32>>;

/// Whether `algo` sums K in the tensor cores' order for a product of `n`
/// columns and `k` deep, the order the skinny skeleton sums in: one of
/// [`TENSOR_ORDER_IDS`], K unsplit, that this device's [`order_check`]
/// ran at that product and kept. Before the check, and at a product it did
/// not run, none does.
fn tensor_order(algo: &lt::cublasLtMatmulAlgo_t, n: i32, k: i32) -> bool {
    claimed_order(algo).is_some_and(|id| {
        ordered_ids()
            .lock()
            .expect("lock poisoned")
            .get(&current_device())
            .and_then(|ordered| ordered.get(&(n, k)))
            .is_some_and(|ids| ids.contains(&id))
    })
}

/// The dense bf16 products a load's size-only walk fires (`streamed`), by
/// their rows, columns and depth, for [`order_check`]: the bodies' own,
/// at the rows the lattice fires them.
fn note_order_shape(m: i32, n: i32, k: i32) {
    if m > 0 && n > 0 && k > 0 && crate::kernels_cuda::sizing::active() {
        with_device(|device| {
            device.fired.insert((n, k, m));
        });
    }
}

/// The ids of [`TENSOR_ORDER_IDS`] that sum in the tensor cores' order, by
/// product, from what [`order_check`] saw (each run's product, id, and
/// whether its rows landed the skinny skeleton's bits). An id that missed
/// at any product is kept at none: its order is cuBLASLt's own, stated
/// nowhere. One that never did is kept at each product it ran at, and only
/// there.
fn kept_ids(seen: &[((i32, i32), u32, bool)]) -> Ordered {
    let missed: Vec<u32> = seen
        .iter()
        .filter(|&&(_, _, alike)| !alike)
        .map(|&(_, id, _)| id)
        .collect();
    let mut kept = Ordered::new();
    for &(product, id, _) in seen {
        let ids: &mut Vec<u32> = kept.entry(product).or_default();
        if !missed.contains(&id) && !ids.contains(&id) {
            ids.push(id);
            ids.sort_unstable();
        }
    }
    kept
}

/// The load's check of which cuBLASLt algorithms sum in the tensor cores'
/// order on this device, over the dense products its size-only walk fired
/// (`note_order_shape`), before any is armed: [`order_check_over`].
///
/// # Errors
///
/// As [`order_check_over`].
pub(crate) fn order_check(ctx: &Ctx) -> Result<OrderChecked, Error> {
    let fired: Vec<(i32, i32, i32)> =
        with_device(|device| std::mem::take(&mut device.fired).into_iter().collect());
    order_check_over(ctx, &fired)
}

/// What [`order_check`] found: the ids kept anywhere, the products checked
/// and the runs it made.
#[derive(Debug)]
pub(crate) struct OrderChecked {
    pub kept: Vec<u32>,
    pub products: usize,
    pub runs: usize,
}

/// Each of `fired` (columns, depth, rows): every algorithm of
/// [`TENSOR_ORDER_IDS`] cuBLASLt ranks for it, K unsplit, runs the product
/// over a drawn weight and activation, and its first and last rows are held
/// to the skinny skeleton's of that row alone. An id that lands them
/// everywhere it ran rivals the skinny skeleton at the products it ran at
/// ([`kept_ids`]); one that misses anywhere is opaque everywhere, so a time
/// never chooses between two orders on a device or library that tiles an
/// id otherwise. A product the skinny skeleton does not serve a row of, or
/// whose operands cannot be laid, is not checked: no id rivals it there.
/// The plans laid before it are dropped.
///
/// # Errors
///
/// A product the skinny skeleton does not run.
pub(crate) fn order_check_over(
    ctx: &Ctx,
    fired: &[(i32, i32, i32)],
) -> Result<OrderChecked, Error> {
    const OP: &str = "linear.order_check";
    let at = current_device();
    let tuning = ctx.tuning();
    let bound = with_device(|device| {
        device.configure(lt_workspace_bytes(&tuning));
        device
            .lt
            .ensure()
            .then_some((device.lt.handle, device.lt.workspace_bytes))
    });
    let mut by_product: BTreeMap<(i32, i32), Vec<i32>> = BTreeMap::new();
    for &(n, k, m) in fired {
        by_product.entry((n, k)).or_default().push(m);
    }
    let mut seen = Vec::new();
    let mut runs = 0;
    if let Some((handle, want)) = bound
        && let Ok(ws) = crate::device::Buffer::zeroed_apart(want.max(1))
    {
        for (&(n, k), rows) in &mut by_product {
            rows.sort_unstable();
            rows.dedup();
            let most = rows.last().copied().unwrap_or(1);
            if !Skeleton::Skinny.covers(Epilogue::store(), 1, n, k, &tuning) {
                continue;
            }
            let (nu, ku, mu) = (n as usize, k as usize, most as usize);
            let (Ok(act), Ok(w), Ok(y), Ok(alone)) = (
                order_drawn(mu * ku, 2.0),
                order_drawn(nu * ku, 0.05),
                crate::device::Buffer::zeroed_apart(mu * nu * 2),
                crate::device::Buffer::zeroed_apart(nu * 2),
            ) else {
                continue;
            };
            let fault = |what: &str, e: crate::error::Fault| refuse(OP, format!("{what}: {e}"));
            let row_bytes = |b: &crate::device::Buffer, row: usize| -> Result<Vec<u8>, Error> {
                crate::device::ctx::sync(ctx.stream()).map_err(|e| fault("the product", e))?;
                let mut held = vec![0u8; nu * 2];
                b.read((row * nu * 2) as u64, &mut held)
                    .map_err(|e| fault("the product", e))?;
                Ok(held)
            };
            for &m in rows.iter() {
                let Some(plan) = build_lt_plan(handle, want, m, n, k) else {
                    continue;
                };
                let ranked =
                    heuristics(handle, want, plan.op_desc, &plan, ORDER_SEARCH).unwrap_or_default();
                for heuristic in ranked {
                    let Some(id) = claimed_order(&heuristic.algo) else {
                        continue;
                    };
                    let call = Call {
                        act: act.ptr(),
                        w: w.ptr(),
                        y: y.ptr(),
                        m,
                        n,
                        k,
                    };
                    let status = run_lt(
                        handle,
                        &plan,
                        &heuristic.algo,
                        ctx.stream(),
                        call,
                        ws.ptr() as *mut c_void,
                        want,
                    );
                    if status != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                        clear_error();
                        continue;
                    }
                    runs += 1;
                    let mut alike = true;
                    for row in [0, m as usize - 1] {
                        let beside = row_bytes(&y, row)?;
                        let one = act.ptr() + (row * ku * 2) as u64;
                        Skeleton::Skinny.fire(
                            ctx,
                            Epilogue::store(),
                            w.ptr(),
                            one,
                            &[],
                            &[alone.ptr()],
                            None,
                            1,
                            n,
                            k,
                        )?;
                        alike &= row_bytes(&alone, 0)? == beside;
                    }
                    seen.push(((n, k), id, alike));
                }
            }
        }
    }
    let kept = kept_ids(&seen);
    let mut anywhere: Vec<u32> = kept.values().flatten().copied().collect();
    anywhere.sort_unstable();
    anywhere.dedup();
    let products = by_product.len();
    ordered_ids()
        .lock()
        .expect("lock poisoned")
        .insert(at, kept);
    // What was planned before chose its algorithms without the check.
    with_device(|device| {
        device.plans.clear();
        device.epilogues.clear();
        device.lt_picks.clear();
        device.tiles.clear();
        device.listed.clear();
    });
    Ok(OrderChecked {
        kept: anywhere,
        products,
        runs,
    })
}

/// `count` bf16 values a few `scale`s wide on the device, each its own
/// within a stretch far longer than any row: [`order_check`]'s operands,
/// drawn once a stretch and laid end to end.
fn order_drawn(count: usize, scale: f32) -> Result<crate::device::Buffer, crate::error::Fault> {
    const STRETCH: usize = 1_000_003;
    let mut buffer = crate::device::Buffer::zeroed_apart(count * 2)?;
    let drawn: Vec<u8> = (0..STRETCH.min(count))
        .flat_map(|at| {
            let unit = ((at.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0;
            ((((unit - 1.0) * scale).to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let mut from = 0;
    while from < count {
        let take = STRETCH.min(count - from);
        buffer.write((from * 2) as u64, &drawn[..take * 2])?;
        from += take;
    }
    Ok(buffer)
}

/// One of `algo`'s config words (each a u32 or an enum of one); `None`
/// where cuBLASLt answers none.
fn algo_config(
    algo: &lt::cublasLtMatmulAlgo_t,
    attribute: lt::cublasLtMatmulAlgoConfigAttributes_t,
) -> Option<u32> {
    let mut value: u32 = 0;
    let mut written: usize = 0;
    // SAFETY: `algo` is an algorithm cuBLASLt returned; `value` is a u32
    // local of the size passed and `written` a local.
    let asked = unsafe {
        lt::cublasLtMatmulAlgoConfigGetAttribute(
            std::ptr::from_ref(algo),
            attribute,
            std::ptr::from_mut(&mut value).cast(),
            std::mem::size_of::<u32>(),
            &raw mut written,
        )
    };
    if asked == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Some(value)
    } else {
        clear_error();
        None
    }
}

/// cuBLASLt's first `count` heuristic algorithms for the product, in its own
/// ranking (as [`first_heuristic`]).
fn heuristics(
    lt_handle: lt::cublasLtHandle_t,
    workspace_bytes: usize,
    op_desc: lt::cublasLtMatmulDesc_t,
    plan: &LtPlan,
    count: usize,
) -> Option<Vec<lt::cublasLtMatmulHeuristicResult_t>> {
    struct Pref(lt::cublasLtMatmulPreference_t);
    impl Drop for Pref {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a non-null preference this guard alone owns, freed once.
                let _ = unsafe { lt::cublasLtMatmulPreferenceDestroy(self.0) };
            }
        }
    }
    let ok = lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let mut pref = Pref(std::ptr::null_mut());
    // SAFETY: `pref.0` is a local out-pointer, freed by the guard.
    if unsafe { lt::cublasLtMatmulPreferenceCreate(&raw mut pref.0) } != ok {
        return None;
    }
    // SAFETY: `pref.0` was just created; `workspace_bytes` is a usize local of the size passed.
    if unsafe {
        lt::cublasLtMatmulPreferenceSetAttribute(
            pref.0,
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            std::ptr::from_ref(&workspace_bytes).cast(),
            std::mem::size_of::<usize>(),
        )
    } != ok
    {
        return None;
    }
    // A split's partials are summed in f32 or not split at all: the in-place
    // and output-type schemes add them in bf16, and over a cancelling K that
    // is off by several percent (sm89 offers them at a hundred rows).
    let reductions = lt::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32;
    // SAFETY: `pref.0` was just created; `reductions` is a u32 local of the size passed.
    if unsafe {
        lt::cublasLtMatmulPreferenceSetAttribute(
            pref.0,
            lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            std::ptr::from_ref(&reductions).cast(),
            std::mem::size_of::<u32>(),
        )
    } != ok
    {
        return None;
    }
    let mut heuristics: Vec<lt::cublasLtMatmulHeuristicResult_t> =
        // SAFETY: the heuristic result is a C struct of opaque algo words,
        // integers, a status whose zero is SUCCESS and a float; all-zero bytes are a
        // valid value.
        vec![unsafe { core::mem::zeroed() }; count.max(1)];
    let mut returned: i32 = 0;
    // SAFETY: `lt_handle` is the device's live handle, the descriptors and
    // `pref.0` were created above, and `heuristics` has room for the count
    // asked for; `returned` is a local out-pointer.
    if unsafe {
        lt::cublasLtMatmulAlgoGetHeuristic(
            lt_handle,
            op_desc,
            plan.a_desc,
            plan.b_desc,
            plan.c_desc,
            plan.c_desc,
            pref.0,
            i32::try_from(count.max(1)).unwrap_or(1),
            heuristics.as_mut_ptr(),
            &raw mut returned,
        )
    } != ok
        || returned <= 0
    {
        return None;
    }
    heuristics.truncate(usize::try_from(returned).unwrap_or(0));
    Some(heuristics)
}

/// `call` on `algo`, answering cuBLASLt's status: a refusal names it, since
/// each failure has its own cause (a capture the stream lost, a workspace
/// short of the algorithm's, an operand off the algorithm's alignment).
fn run_lt(
    lt_handle: lt::cublasLtHandle_t,
    plan: &LtPlan,
    algo: &lt::cublasLtMatmulAlgo_t,
    stream: *mut c_void,
    call: Call,
    ws: *mut c_void,
    ws_bytes: usize,
) -> lt::cublasStatus_t {
    let alpha = 1.0f32;
    let beta = 0.0f32;
    if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        crate::kernels_cuda::sizing::counted();
        lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: `lt_handle` is the device's live handle and `plan`'s
        // descriptors were built for `call`'s `m`, `n` and `k`; `algo` is one of
        // its heuristics; `alpha`/`beta` are host f32 locals. `ws` is a device slab
        // of `ws_bytes` (or null and 0) and `stream` live, as `act_x_wt`'s callers
        // hold. The operands are the caller's `call`, as for `gemm_ex`.
        unsafe {
            lt::cublasLtMatmul(
                lt_handle,
                plan.op_desc,
                std::ptr::from_ref(&alpha).cast(),
                dev(call.w),
                plan.a_desc,
                dev(call.act),
                plan.b_desc,
                std::ptr::from_ref(&beta).cast(),
                dev(call.y),
                plan.c_desc,
                dev_mut(call.y),
                plan.c_desc,
                std::ptr::from_ref(algo),
                ws,
                ws_bytes,
                stream.cast(),
            )
        }
    }
}

/// [`run_lt`] with cuBLASLt's own `epilogue` landing `y`: a bias (`bias`,
/// bf16, one a column of `y`, where the epilogue reads one) or a ReLU,
/// through a descriptor of its own for the call. False, landing nothing,
/// where no bias is given for a biased epilogue or cuBLASLt offers no
/// algorithm for it; the why where the chosen one fails.
#[allow(clippy::too_many_arguments)]
fn run_lt_epilogue(
    lt_handle: lt::cublasLtHandle_t,
    plan: &LtPlan,
    stream: *mut c_void,
    call: Call,
    epilogue: LtEpilogue,
    bias: u64,
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<bool, String> {
    if epilogue.biased() && bias == 0 {
        return Ok(false);
    }
    struct Desc(lt::cublasLtMatmulDesc_t);
    impl Drop for Desc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a non-null descriptor this guard alone owns, freed once.
                let _ = unsafe { lt::cublasLtMatmulDescDestroy(self.0) };
            }
        }
    }
    let ok = lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    let mut desc = Desc(std::ptr::null_mut());
    // SAFETY: `desc.0` is a local out-pointer, freed by the guard.
    if unsafe {
        lt::cublasLtMatmulDescCreate(
            &raw mut desc.0,
            lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt::cudaDataType::CUDA_R_32F,
        )
    } != ok
    {
        return Err("descriptor could not be created".into());
    }
    let set = |attribute: lt::cublasLtMatmulDescAttributes_t,
               value: *const c_void,
               // SAFETY: `desc.0` was just created; every caller below passes a
               // pointer to a local of exactly `bytes` bytes, of the attribute's type,
               // which cuBLASLt copies.
               bytes: usize| unsafe {
        lt::cublasLtMatmulDescSetAttribute(desc.0, attribute, value, bytes) == ok
    };
    let (ta, tb) = (
        cublasOperation_t::CUBLAS_OP_T,
        cublasOperation_t::CUBLAS_OP_N,
    );
    let epilogue = match epilogue {
        LtEpilogue::Bias => lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS,
        LtEpilogue::Relu => lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU,
        LtEpilogue::ReluBias => lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS,
    };
    let biased = bias != 0;
    let bias_ptr = dev(bias);
    let bias_type = lt::cudaDataType::CUDA_R_16BF;
    let size = std::mem::size_of::<cublasOperation_t>();
    if !(set(
        lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
        std::ptr::from_ref(&ta).cast(),
        size,
    ) && set(
        lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
        std::ptr::from_ref(&tb).cast(),
        size,
    ) && set(
        lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
        std::ptr::from_ref(&epilogue).cast(),
        std::mem::size_of::<lt::cublasLtEpilogue_t>(),
    ) && (!biased
        || set(
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
            std::ptr::from_ref(&bias_ptr).cast(),
            std::mem::size_of::<*const c_void>(),
        ) && set(
            lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            std::ptr::from_ref(&bias_type).cast(),
            std::mem::size_of::<lt::cudaDataType>(),
        )))
    {
        return Err("descriptor could not be set".into());
    }
    // cuBLASLt's first heuristic for the product with its epilogue, asked
    // once a shape and kept: the plain product's may not take it.
    let key = (
        call.m,
        call.n,
        call.k,
        epilogue_code(epilogue),
        biased,
        ws_bytes,
    );
    let Some(algo) = with_device(|device| {
        *device.epilogues.entry(key).or_insert_with(|| {
            first_heuristic(lt_handle, ws_bytes, desc.0, plan, (call.n, call.k)).map(|h| h.algo)
        })
    }) else {
        clear_error();
        return Ok(false);
    };
    let algo = &algo;
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let status = if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        crate::kernels_cuda::sizing::counted();
        lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: as in `run_lt`, with `desc.0` the descriptor just set up;
        // `bias`, where the epilogue reads one, is the caller's `n`-long bf16
        // bias, non-zero by the test above.
        unsafe {
            lt::cublasLtMatmul(
                lt_handle,
                desc.0,
                std::ptr::from_ref(&alpha).cast(),
                dev(call.w),
                plan.a_desc,
                dev(call.act),
                plan.b_desc,
                std::ptr::from_ref(&beta).cast(),
                dev(call.y),
                plan.c_desc,
                dev_mut(call.y),
                plan.c_desc,
                std::ptr::from_ref(algo),
                ws,
                ws_bytes,
                stream.cast(),
            )
        }
    };
    if status != ok {
        clear_error();
        return Err(format!("answered {status:?}"));
    }
    Ok(true)
}

/// A product with an epilogue: its `m`, `n` and `k`, its epilogue, whether it
/// reads a bias and the workspace it was asked within.
type EpilogueKey = (i32, i32, i32, u32, bool, usize);

struct Device {
    lt: LtCtx,
    plans: HashMap<(i32, i32, i32), Arc<LtPlan>>,
    /// cuBLASLt's first heuristic for a product with an epilogue, by its
    /// shape, its epilogue ([`epilogue_code`]), whether it reads a bias and
    /// the workspace it was asked within; `None` where it offers none.
    epilogues: HashMap<EpilogueKey, Option<lt::cublasLtMatmulAlgo_t>>,
    /// The cuBLASLt algorithm the routes picked for a plain product, by its
    /// shape (`streamed`): its plan runs it in place of the first.
    lt_picks: HashMap<(i32, i32, i32), lt::cublasLtMatmulHeuristicResult_t>,
    /// The canonical first-heuristic tile of a dense bf16 product (`tile`),
    /// independent of any route override in `lt_picks` so `skinny_rows` /
    /// candidate ordering never flips mid-boot when `lay_lt_pick` selects a
    /// non-first cuBLASLt algorithm.
    tiles: HashMap<(i32, i32, i32), Option<Tile>>,
    /// The candidates of a decode product, by shape (`candidates`).
    listed: HashMap<(u32, u32, u32, bool), Arc<Vec<Candidate>>>,
    /// Whether cuBLASLt plans a product of the shape (`plans`): a walk
    /// asks it of the row counts its fires may launch at.
    planned: HashMap<(i32, i32, i32), bool>,
    /// The dense products a batch-invariant load fired, by their columns
    /// and depth, with a weight of each ([`note_invariant`]).
    invariant: HashMap<(i32, i32), u64>,
    /// The dense products a size-only walk fired, by their columns, depth
    /// and rows, for [`order_check`] ([`note_order_shape`]).
    fired: BTreeSet<(i32, i32, i32)>,
}

/// An epilogue as the heuristic cache keys it.
fn epilogue_code(epilogue: lt::cublasLtEpilogue_t) -> u32 {
    epilogue as u32
}

fn with_device<R>(f: impl FnOnce(&mut Device) -> R) -> R {
    static DEVICES: OnceLock<Mutex<HashMap<i32, Arc<Mutex<Device>>>>> = OnceLock::new();
    let device = {
        let mut map = DEVICES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("lock poisoned");
        Arc::clone(map.entry(current_device()).or_insert_with(|| {
            Arc::new(Mutex::new(Device {
                lt: LtCtx {
                    handle: std::ptr::null_mut(),
                    workspace_bytes: 8 * 1024 * 1024,
                },
                plans: HashMap::new(),
                epilogues: HashMap::new(),
                lt_picks: HashMap::new(),
                tiles: HashMap::new(),
                listed: HashMap::new(),
                planned: HashMap::new(),
                invariant: HashMap::new(),
                fired: BTreeSet::new(),
            }))
        }))
    };
    let mut device = device.lock().expect("device lock poisoned");
    f(&mut device)
}

impl Device {
    /// Lay a load's workspace on this device (`kernel.gemm.workspace_mb`):
    /// plans chosen under another are dropped, since an algorithm may need
    /// more.
    fn configure(&mut self, workspace_bytes: usize) {
        if self.lt.workspace_bytes != workspace_bytes {
            self.lt.workspace_bytes = workspace_bytes;
            self.plans.clear();
            self.epilogues.clear();
            self.tiles.clear();
            self.listed.clear();
            self.planned.clear();
        }
    }

    /// Whether cuBLASLt plans a product of `m x n x k` ([`Device::plan_for`]),
    /// its plan not kept: a walk asks it of the row counts its fires may
    /// launch at.
    fn plans(&mut self, m: i32, n: i32, k: i32) -> bool {
        if self.plans.contains_key(&(m, n, k)) {
            return true;
        }
        if !self.lt.ensure() {
            return false;
        }
        let (handle, workspace) = (self.lt.handle, self.lt.workspace_bytes);
        *self
            .planned
            .entry((m, n, k))
            .or_insert_with(|| build_lt_plan(handle, workspace, m, n, k).is_some())
    }

    fn plan_for(&mut self, call: Call) -> Option<Arc<LtPlan>> {
        let (m, n, k) = (call.m, call.n, call.k);
        if !self.lt.ensure() {
            return None;
        }
        if let Some(plan) = self.plans.get(&(m, n, k)) {
            return Some(Arc::clone(plan));
        }
        let mut plan = build_lt_plan(self.lt.handle, self.lt.workspace_bytes, m, n, k)?;
        // The algorithm the routes picked for the shape, where they picked
        // one past the first.
        if let Some(&heuristic) = self.lt_picks.get(&(m, n, k)) {
            plan.heuristics = vec![heuristic];
        }
        let plan = Arc::new(plan);
        self.plans.insert((m, n, k), Arc::clone(&plan));
        Some(plan)
    }
}

/// Notes a dense bf16 product a batch-invariant load fires (`streamed`):
/// [`invariance_check`] runs each over its own weight before the load is
/// ready. A size-only walk's fires are not noted: they launch nothing.
fn note_invariant(w: u64, m: i32, n: i32, k: i32) {
    if m > 0 && n > 0 && k > 0 && w != 0 && !crate::kernels_cuda::sizing::active() {
        with_device(|device| {
            device.invariant.entry((n, k)).or_insert(w);
        });
    }
}

/// The row counts [`invariance_check`] fires each product at: each side of
/// the CUDA-core skeletons' and the skinny skeleton's bounds, and passes
/// cuBLASLt serves on wider tiles.
const INVARIANCE_ROWS: [i32; 12] = [2, 3, 8, 12, 16, 17, 31, 64, 65, 128, 300, 1024];

/// A batch-invariant load's check (`[engine] batch_invariant`): each dense
/// bf16 product its bodies fire ([`note_invariant`]), over its own weight,
/// lands its first and last rows' bits the same at every row count of
/// [`INVARIANCE_ROWS`] as alone. A kernel serving it (a cuBLASLt algorithm
/// [`tensor_order`] names on a device or library it was not measured on)
/// that sums in another order is refused by name: the load would not be
/// what it states.
///
/// # Errors
///
/// A product whose rows land other bits beside others than alone; a
/// buffer the check cannot lay, or a product that does not run. Else the
/// products checked.
pub(crate) fn invariance_check(ctx: &Ctx) -> Result<usize, Error> {
    const OP: &str = "linear.batch_invariant";
    let noted: Vec<((i32, i32), u64)> = with_device(|device| device.invariant.drain().collect());
    let most = INVARIANCE_ROWS.iter().copied().max().unwrap_or(1);
    let fault = |what: &str, e: crate::error::Fault| refuse(OP, format!("{what}: {e}"));
    let checked = noted.len();
    for ((n, k), w) in noted {
        let (nu, ku, mu) = (n as usize, k as usize, most as usize);
        let mut act = crate::device::Buffer::zeroed_apart(mu * ku * 2)
            .map_err(|e| fault("the activation", e))?;
        // A fixed draw, a few units wide: each row its own.
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((nu as u64) << 20 | ku as u64);
        let mut drawn = Vec::with_capacity(mu * ku * 2);
        for _ in 0..mu * ku {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            drawn.extend_from_slice(&(((unit * 4.0).to_bits() >> 16) as u16).to_le_bytes());
        }
        act.write(0, &drawn)
            .map_err(|e| fault("the activation", e))?;
        let y = crate::device::Buffer::zeroed_apart(mu * nu * 2)
            .map_err(|e| fault("the product", e))?;
        let alone =
            crate::device::Buffer::zeroed_apart(nu * 2).map_err(|e| fault("the product", e))?;
        let row_bytes = |b: &crate::device::Buffer, row: usize| -> Result<Vec<u8>, Error> {
            crate::device::ctx::sync(ctx.stream()).map_err(|e| fault("the product", e))?;
            let mut held = vec![0u8; nu * 2];
            b.read((row * nu * 2) as u64, &mut held)
                .map_err(|e| fault("the product", e))?;
            Ok(held)
        };
        for &m in &INVARIANCE_ROWS {
            act_x_wt(ctx, OP, act.ptr(), w, y.ptr(), m, n, k)?;
            let beside = [row_bytes(&y, 0)?, row_bytes(&y, m as usize - 1)?];
            for (at, row) in [0, m as usize - 1].into_iter().enumerate() {
                let one = act.ptr() + (row * ku * 2) as u64;
                act_x_wt(ctx, OP, one, w, alone.ptr(), 1, n, k)?;
                if row_bytes(&alone, 0)? != beside[at] {
                    return Err(refuse(
                        OP,
                        format!(
                            "a {n} x {k} product lands row {row} of {m} other than that row \
                             alone: its kernel at {m} rows sums in another order, and this \
                             load states every row's numbers its own (`[engine] \
                             batch_invariant`)"
                        ),
                    ));
                }
            }
        }
    }
    Ok(checked)
}

/// The rows of the tile a dense bf16 product of `m x n x k` (`act . w^T`)
/// runs on this device under `tuning`'s workspace: cuBLASLt's first
/// heuristic algorithm's ([`tile`]). `None` where cuBLASLt offers none, or
/// names a tile this does not know.
#[must_use]
pub fn tile_rows(
    tuning: &crate::kernels_cuda::tuning::Tuning,
    m: u32,
    n: u32,
    k: u32,
) -> Option<u32> {
    tile(tuning, m, n, k).map(|t| t.rows)
}

/// The tile cuBLASLt's first heuristic algorithm runs a dense bf16 product
/// on, and the waves it fills.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tile {
    /// The tile's rows of the product (cuBLASLt's tile is `n`-major: its
    /// `N` is the product's rows).
    pub rows: u32,
    /// The tile's columns of the product.
    pub cols: u32,
    /// The slices K is split into (1: none).
    pub split_k: u32,
    /// The waves its grid fills on this device, as cuBLASLt's heuristic
    /// states them for the algorithm at the shape (`wavesCount`: its tiles
    /// over the blocks the device holds at once of its kernel).
    pub waves: f32,
}

/// [`Tile`] of a dense bf16 product of `m x n x k` on this device under
/// `tuning`'s workspace. `None` where cuBLASLt offers no algorithm, or names
/// a tile this does not know.
#[must_use]
pub fn tile(tuning: &crate::kernels_cuda::tuning::Tuning, m: u32, n: u32, k: u32) -> Option<Tile> {
    let (mi, ni, ki) = (
        i32::try_from(m).ok()?,
        i32::try_from(n).ok()?,
        i32::try_from(k).ok()?,
    );
    with_device(|device| {
        device.configure(lt_workspace_bytes(tuning));
        if let Some(&cached) = device.tiles.get(&(mi, ni, ki)) {
            return cached;
        }
        // Query cuBLASLt's canonical first heuristic directly (bypassing
        // `device.plan_for` / `device.lt_picks`) so installing a route-picked
        // `Lt(1)` algorithm via `lay_lt_pick` never mutates `tile_rows` /
        // `skinny_rows` / candidate ordering on subsequent calls.
        let computed = if device.lt.ensure()
            && let Some(plan) =
                build_lt_plan(device.lt.handle, device.lt.workspace_bytes, mi, ni, ki)
            && let Some(first) = plan.heuristics.first()
        {
            tile_of_heuristic(first)
        } else {
            None
        };
        device.tiles.insert((mi, ni, ki), computed);
        computed
    })
}

fn tile_of_heuristic(first: &lt::cublasLtMatmulHeuristicResult_t) -> Option<Tile> {
    let config = |attribute| algo_config(&first.algo, attribute);
    let id = config(lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_TILE_ID)?;
    // `cublasLtMatmulTile_t` is `repr(u32)` over 0 to its END, every value
    // between a variant, so an id below END is one; its name spells the tile.
    if id >= lt::cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_END as u32 {
        return None;
    }
    // SAFETY: `id` is below END, and every value from 0 to END is a variant.
    let named: lt::cublasLtMatmulTile_t = unsafe { std::mem::transmute(id) };
    let name = format!("{named:?}");
    let (cols, rows) = name
        .strip_prefix("CUBLASLT_MATMUL_TILE_")?
        .split_once('x')?;
    let split_k =
        config(lt::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?;
    Some(Tile {
        rows: rows.parse().ok().filter(|&r| r > 0)?,
        cols: cols.parse().ok().filter(|&c| c > 0)?,
        split_k: split_k.max(1),
        waves: first.wavesCount,
    })
}

// ---------------------------------------------------------------------------
// A decode product's candidates (`crate::kernels_cuda::linear::routes`): the skinny
// skeleton and cuBLASLt's first algorithms, each under its code.

/// cuBLASLt's ranked algorithms a decode product's candidates hold.
const LT_CANDIDATES: usize = 2;

/// What a candidate runs.
#[derive(Clone, Copy)]
enum Serves {
    Skinny,
    /// A cuBLASLt algorithm, and whether it sums in the tensor cores' order
    /// at the product ([`tensor_order`]).
    Lt(lt::cublasLtMatmulHeuristicResult_t, bool),
}

impl Serves {
    /// The order it sums K in: the skinny skeleton's, the tensor cores';
    /// a cuBLASLt algorithm's the same where it is one of theirs
    /// ([`tensor_order`]), else cuBLASLt's own, stated nowhere.
    fn reduction(&self) -> crate::kernels_cuda::linear::routes::Reduction {
        use crate::kernels_cuda::linear::routes::Reduction;
        match self {
            Serves::Skinny => Reduction::Stated(TENSOR_CORES),
            Serves::Lt(_, true) => Reduction::Stated(TENSOR_CORES),
            Serves::Lt(_, false) => Reduction::Opaque,
        }
    }
}

/// The order the skinny skeleton and cuBLASLt's tensor-core algorithms sum
/// K in, as a candidate states it.
const TENSOR_CORES: &str = "tensor cores";

/// One kernel that can serve a decode product, under its code.
#[derive(Clone, Copy)]
struct Candidate {
    code: u32,
    serves: Serves,
}

// SAFETY: a heuristic result is plain data (an algorithm's opaque words, a
// status, sizes and a float); nothing in it points anywhere.
unsafe impl Send for Candidate {}
// SAFETY: as for `Send`: nothing in it is shared through a pointer.
unsafe impl Sync for Candidate {}

/// The device and driver every code folds in, besides the profile's own
/// device: an entry measured under another driver or arch is not this one's.
fn platform() -> &'static str {
    static PLATFORM: OnceLock<String> = OnceLock::new();
    PLATFORM.get_or_init(|| {
        let mut driver: i32 = 0;
        // SAFETY: a local out-parameter.
        let _ = unsafe { cudarc::runtime::sys::cudaDriverGetVersion(&raw mut driver) };
        // SAFETY: no arguments.
        let lt_version = unsafe { lt::cublasLtGetVersion() };
        format!(
            "{}|driver {driver}|cublaslt {lt_version}",
            crate::kernels_cuda::jit::cache::arch().unwrap_or("?")
        )
    })
}

/// The skinny skeleton's code: its unit's compile key, every source byte
/// and option the kernel is built from.
fn skinny_code() -> u32 {
    static CODE: OnceLock<u32> = OnceLock::new();
    *CODE.get_or_init(|| {
        let kernel = crate::kernels_cuda::linear::skinny::kernel(Epilogue::store());
        let fingerprint = kernel.root.as_ref().map_or_else(
            || format!("skinny {}", kernel.name),
            |root| {
                root.key(
                    kernel.name,
                    crate::kernels_cuda::jit::cache::arch().unwrap_or("?"),
                )
            },
        );
        crate::kernels_cuda::linear::routes::code(platform(), &fingerprint)
    })
}

/// The words that name a cuBLASLt algorithm's code: its id and the config
/// its kernel is built from.
fn algo_words(algo: &lt::cublasLtMatmulAlgo_t) -> String {
    use lt::cublasLtMatmulAlgoConfigAttributes_t as A;
    let mut words = Vec::new();
    for attribute in [
        A::CUBLASLT_ALGO_CONFIG_ID,
        A::CUBLASLT_ALGO_CONFIG_TILE_ID,
        A::CUBLASLT_ALGO_CONFIG_STAGES_ID,
        A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
        A::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
        A::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
        A::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
        A::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
    ] {
        words.push(algo_config(algo, attribute).map_or_else(|| "-".to_owned(), |v| v.to_string()));
    }
    words.join(".")
}

/// A plain dense product's candidates at `m x n x k`, the stated one first
/// (the skinny skeleton where `skinny_first`, the tile rule's choice, else
/// cuBLASLt's first algorithm), asked once a shape and kept.
fn candidates(
    tuning: &crate::kernels_cuda::tuning::Tuning,
    m: u32,
    n: u32,
    k: u32,
    skinny_first: bool,
) -> Arc<Vec<Candidate>> {
    with_device(|device| {
        if let Some(listed) = device.listed.get(&(m, n, k, skinny_first)) {
            return Arc::clone(listed);
        }
        device.configure(lt_workspace_bytes(tuning));
        let mut lts = Vec::new();
        if device.lt.ensure()
            && let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k))
            && let Some(plan) =
                build_lt_plan(device.lt.handle, device.lt.workspace_bytes, mi, ni, ki)
        {
            // cuBLASLt's first algorithms that sum in the tensor cores'
            // order, else its first of any.
            let ranked = heuristics(
                device.lt.handle,
                device.lt.workspace_bytes,
                plan.op_desc,
                &plan,
                ORDER_SEARCH,
            )
            .unwrap_or_default();
            lts = ranked
                .iter()
                .filter(|h| tensor_order(&h.algo, ni, ki))
                .take(LT_CANDIDATES)
                .copied()
                .collect();
            if lts.is_empty() {
                lts.extend(ranked.first().copied());
            }
        }
        let skinny = Candidate {
            code: skinny_code(),
            serves: Serves::Skinny,
        };
        let lt: Vec<Candidate> = lts
            .into_iter()
            .map(|heuristic| Candidate {
                code: crate::kernels_cuda::linear::routes::code(
                    platform(),
                    &format!("cublaslt {}", algo_words(&heuristic.algo)),
                ),
                serves: Serves::Lt(
                    heuristic,
                    i32::try_from(n).is_ok_and(|n| {
                        i32::try_from(k).is_ok_and(|k| tensor_order(&heuristic.algo, n, k))
                    }),
                ),
            })
            .collect();
        let mut listed = Vec::with_capacity(lt.len() + 1);
        if skinny_first || lt.is_empty() {
            listed.push(skinny);
            listed.extend(lt);
        } else {
            listed.push(lt[0]);
            listed.push(skinny);
            listed.extend(lt.into_iter().skip(1));
        }
        // cuBLASLt may rank one algorithm twice: one candidate, timed once.
        let mut held = std::collections::BTreeSet::new();
        listed.retain(|candidate| held.insert(candidate.code));
        let listed = Arc::new(listed);
        device
            .listed
            .insert((m, n, k, skinny_first), Arc::clone(&listed));
        listed
    })
}

/// The plain product of `m x n x k` runs on `heuristic` from here on (the
/// routes' pick): its plan is laid anew where it ran another.
fn lay_lt_pick(m: u32, n: u32, k: u32, heuristic: lt::cublasLtMatmulHeuristicResult_t) {
    let (Ok(m), Ok(n), Ok(k)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k)) else {
        return;
    };
    with_device(|device| {
        let same = device
            .lt_picks
            .get(&(m, n, k))
            .is_some_and(|held| algo_words(&held.algo) == algo_words(&heuristic.algo));
        if !same {
            device.lt_picks.insert((m, n, k), heuristic);
            device.plans.remove(&(m, n, k));
        }
    });
}

/// Drops any route-picked cuBLASLt override for `m x n x k` (e.g. when routes
/// select the skinny skeleton after probing cuBLASLt candidates) so unrelated
/// cuBLASLt callers never inherit a discarded probe heuristic.
fn clear_lt_pick(m: u32, n: u32, k: u32) {
    let (Ok(m), Ok(n), Ok(k)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k)) else {
        return;
    };
    with_device(|device| {
        if device.lt_picks.remove(&(m, n, k)).is_some() {
            device.plans.remove(&(m, n, k));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cuBLASLt's pick for a plain product sums in the tensor cores' order
    /// wherever it ranks one the order check kept there, and each row of it
    /// lands the skinny skeleton's bits, at the shapes and rows where
    /// cuBLASLt ranks an algorithm of another order among its first (id 31
    /// at 512 rows of a 7B model's down, 64 of its fused projection, 128 and
    /// 512 of others'). A product where it ranks none runs on its first.
    #[test]
    fn a_product_never_runs_on_a_cublaslt_algorithm_of_another_order() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let device = crate::device::Context::bind(0, None).expect("bind cuda device 0");
        let ctx = device.ctx();
        let tuning = ctx.tuning();
        let products = [
            (4096, 14_336, 512),
            (6144, 4096, 64),
            (2560, 4096, 128),
            (896, 4864, 512),
            (2560, 9728, 512),
            (4096, 1024, 512),
        ];
        let checked = order_check_over(ctx, &products).expect("the order check runs");
        assert!(
            !checked.kept.is_empty(),
            "the order check keeps an id of {TENSOR_ORDER_IDS:?} on this device"
        );
        let (handle, want) = with_device(|d| {
            d.configure((tuning.gemm_workspace_mb() as usize) << 20);
            assert!(d.lt.ensure(), "cuBLASLt binds");
            (d.lt.handle, d.lt.workspace_bytes)
        });
        let ws = crate::device::Buffer::zeroed_apart(want.max(1)).expect("workspace");
        let mut ordered = 0;
        for (n, k, m) in products {
            let (nu, ku, mu) = (n as usize, k as usize, m as usize);
            let fill = |count: usize, scale: f32| -> Vec<u8> {
                (0..count)
                    .flat_map(|at| {
                        let unit = ((at.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0;
                        ((((unit - 1.0) * scale).to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect()
            };
            let mut act = crate::device::Buffer::zeroed_apart(mu * ku * 2).expect("activation");
            act.write(0, &fill(mu * ku, 2.0)).expect("activation");
            let mut w = crate::device::Buffer::zeroed_apart(nu * ku * 2).expect("weight");
            w.write(0, &fill(nu * ku, 0.05)).expect("weight");
            let y = crate::device::Buffer::zeroed_apart(mu * nu * 2).expect("product");
            let row = |b: &crate::device::Buffer| -> Vec<u8> {
                device.synchronize().expect("sync");
                let mut held = vec![0u8; nu * 2];
                b.read(0, &mut held).expect("read");
                held
            };
            Skeleton::Skinny
                .fire(
                    ctx,
                    Epilogue::store(),
                    w.ptr(),
                    act.ptr(),
                    &[],
                    &[y.ptr()],
                    None,
                    1,
                    n,
                    k,
                )
                .expect("skinny");
            let alone = row(&y);
            let plan = build_lt_plan(handle, want, m, n, k).expect("cuBLASLt plans the product");
            let picked = plan
                .heuristics
                .first()
                .expect("cuBLASLt ranks an algorithm");
            let ranks_kept = heuristics(handle, want, plan.op_desc, &plan, ORDER_SEARCH)
                .unwrap_or_default()
                .iter()
                .any(|h| tensor_order(&h.algo, n, k));
            assert_eq!(
                tensor_order(&picked.algo, n, k),
                ranks_kept,
                "{n} x {k} at {m} rows picks {}",
                algo_words(&picked.algo)
            );
            if !ranks_kept {
                continue;
            }
            ordered += 1;
            let call = Call {
                act: act.ptr(),
                w: w.ptr(),
                y: y.ptr(),
                m,
                n,
                k,
            };
            let status = run_lt(
                handle,
                &plan,
                &picked.algo,
                ctx.stream(),
                call,
                ws.ptr() as *mut c_void,
                want,
            );
            assert_eq!(status, lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
            assert!(
                row(&y) == alone,
                "{n} x {k} at {m} rows on {} lands row 0 other than the skinny skeleton alone",
                algo_words(&picked.algo)
            );
        }
        assert!(ordered > 0, "some product runs on a kept algorithm");
    }

    /// An id the order check saw land other bits than the skinny
    /// skeleton's at any product is demoted to cuBLASLt's own order at
    /// every product; one that never missed rivals it only at the products
    /// it ran at.
    #[test]
    fn an_algorithm_that_misses_the_skinny_bits_once_is_demoted() {
        let (qkv, down) = ((2048, 1024), (1024, 3072));
        let kept = kept_ids(&[
            (qkv, 5, true),
            (qkv, 6, true),
            (down, 6, true),
            (down, 21, true),
        ]);
        assert_eq!(kept[&qkv], vec![5, 6], "an id is kept where it ran");
        assert_eq!(kept[&down], vec![6, 21], "and only there");
        let kept = kept_ids(&[
            (qkv, 5, true),
            (qkv, 6, true),
            (down, 5, false),
            (down, 6, true),
        ]);
        assert_eq!(
            kept[&qkv],
            vec![6],
            "a miss at one product demotes it at all"
        );
        assert_eq!(kept[&down], vec![6]);
        assert!(kept_ids(&[]).is_empty());
    }

    /// A batch-invariant load lands each row of a product the same bits
    /// alone as beside others, at every row count a pass may bring
    /// ([`invariance_check`]): on the CUDA-core skeletons a row alone would
    /// land other bits than among the tensor cores' tiles.
    #[test]
    fn a_batch_invariant_product_lands_a_row_alone_as_beside_others() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let mut device = crate::device::Context::bind(0, None).expect("bind cuda device 0");
        device.set_tuning(crate::kernels_cuda::tuning::Tuning {
            batch_invariant: true,
            ..crate::kernels_cuda::tuning::Tuning::DEFAULT
        });
        let ctx = device.ctx();
        // A small model's projections and head, and a 7B one's down.
        let shapes = [(2048, 1024), (1024, 3072), (151_936, 1024), (4096, 14_336)];
        let fired: Vec<(i32, i32, i32)> = shapes
            .iter()
            .flat_map(|&(n, k)| INVARIANCE_ROWS.map(|m| (n, k, m)))
            .collect();
        order_check_over(ctx, &fired).expect("the order check runs");
        let mut kept = Vec::new();
        for (n, k) in shapes {
            let (nu, ku) = (n as usize, k as usize);
            let mut w = crate::device::Buffer::zeroed_apart(nu * ku * 2).expect("weight");
            let drawn: Vec<u8> = (0..nu * ku)
                .flat_map(|at| {
                    let unit = ((at.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0;
                    (((unit * 0.05).to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            w.write(0, &drawn).expect("weight");
            let act = crate::device::Buffer::zeroed_apart(ku * 2).expect("activation");
            let y = crate::device::Buffer::zeroed_apart(nu * 2).expect("product");
            act_x_wt(ctx, "test", act.ptr(), w.ptr(), y.ptr(), 1, n, k).expect("product");
            kept.push(w);
        }
        let checked = invariance_check(ctx).expect("every row lands alike alone and beside others");
        assert_eq!(checked, shapes.len(), "every product fired is checked");
    }

    /// A walk lays the unfused leg's products where a fire of fewer rows
    /// than its own may fall to that leg, whatever leg the walk takes, and
    /// none where no fire of its composition reaches the leg.
    #[test]
    fn a_walk_lays_the_unfused_legs_products_where_a_fire_may_reach_them() {
        use crate::kernels_cuda::linear::skeleton::{
            Anchored, Contraction, Input, Layout, Pointwise, Quant,
        };
        use dtype::Dtype;
        use poem_loop::{Binary, Op, Region, Shape};
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let _dev = crate::device::Context::bind(0, None).expect("bind cuda device 0");
        // A product scaled by a column: cuBLASLt has no such epilogue.
        let scaled = Epilogue::interned(&Anchored {
            epilogue: Some(Pointwise {
                region: Region {
                    width: 8,
                    params: vec![Shape::Row, Shape::Row],
                    ops: vec![Op::Binary(Binary::Mul, 0, 1)],
                    results: vec![2],
                    rounds: vec![(2, Dtype::Bf16)],
                },
                inputs: vec![Input::Column],
            }),
            ..Anchored::plain(Contraction {
                n: 8,
                k: 8,
                layout: Layout::Dense,
                quant: Quant::Plain(Dtype::Bf16),
                acc: Some(Dtype::Bf16),
            })
        })
        .expect("a scale");
        assert!(scaled.lt().is_none(), "cuBLASLt lands no scale");
        // SAFETY: a size-only walk launches nothing on the stream.
        let ctx = unsafe { Ctx::on(core::ptr::null_mut()) };
        let laid = |m: i32, n: i32| {
            crate::kernels_cuda::sizing::begin();
            // Aligned stand-in addresses: a walk reads none of them.
            let at = 1 << 12;
            let served = anchored(
                &ctx,
                "test",
                scaled,
                at,
                at,
                &[In::column(at)],
                &[at],
                None,
                m,
                n,
                n,
            );
            let footprint = crate::kernels_cuda::sizing::end();
            assert!(served.expect("walked"), "{m} rows walk");
            footprint
                .slabs
                .iter()
                .find(|(name, _)| *name == ANCHOR_PRODUCTS)
                .map_or(0, |(_, bytes)| *bytes)
        };
        // One row: every fire of it streams, and none reaches the leg.
        assert_eq!(laid(1, 384), 0, "a gemv composition lays no products");
        // Fires launch at the load's buckets alone: a walk served streamed
        // whose fewer bucket rows are streamed too lays nothing.
        let at_buckets = |m: i32, n: i32, buckets: &[u32]| {
            crate::kernels_cuda::sizing::begin();
            crate::kernels_cuda::sizing::fire_rows(buckets.iter().copied());
            let at = 1 << 12;
            let served = anchored(
                &ctx,
                "test",
                scaled,
                at,
                at,
                &[In::column(at)],
                &[at],
                None,
                m,
                n,
                n,
            );
            let footprint = crate::kernels_cuda::sizing::end();
            assert!(served.expect("walked"), "{m} rows walk");
            footprint
                .slabs
                .iter()
                .any(|(name, _)| *name == ANCHOR_PRODUCTS)
        };
        for n in [384, 1024, 4096] {
            for m in 2..=64 {
                if streams(&ctx, scaled, 1, n, n) && streams(&ctx, scaled, m, n, n) {
                    let bm = u32::try_from(m).expect("rows");
                    assert!(
                        !at_buckets(m, n, &[1, bm]),
                        "{m} x {n} at buckets 1 and {m}"
                    );
                }
            }
        }
        // A walk served streamed over rows some fewer of which are not.
        for n in [384, 1024, 4096] {
            for m in 17..=64 {
                if streamed(&ctx, scaled, 0, m, n, n).is_some()
                    && (1..m).any(|rows| !streams(&ctx, scaled, rows, n, n))
                {
                    let row_bytes = unfused_row_bytes(scaled, n).expect("a row leg");
                    let got = laid(m, n);
                    assert!(
                        got >= row_bytes,
                        "{m} x {n}: {got} bytes laid, a row takes {row_bytes}"
                    );
                }
            }
        }
    }

    #[test]
    fn tile_and_skinny_rows_are_invariant_to_lt_pick() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let tuning = crate::kernels_cuda::tuning::Tuning::DEFAULT;
        let (m, n, k) = (32u32, 248_320u32, 1024u32);
        let before_tile = tile(&tuning, m, n, k);
        let before_skinny = skinny_rows(&tuning, m, n, k);
        let listed = candidates(&tuning, m, n, k, before_skinny.is_some());
        for cand in listed.iter() {
            if let Serves::Lt(heuristic, _) = cand.serves {
                lay_lt_pick(m, n, k, heuristic);
                assert_eq!(
                    tile(&tuning, m, n, k),
                    before_tile,
                    "lay_lt_pick must never mutate canonical first-heuristic tile"
                );
                assert_eq!(
                    skinny_rows(&tuning, m, n, k),
                    before_skinny,
                    "lay_lt_pick must never flip skinny_rows / candidate ordering"
                );
            }
        }
        clear_lt_pick(m, n, k);
        assert_eq!(tile(&tuning, m, n, k), before_tile);
        assert_eq!(skinny_rows(&tuning, m, n, k), before_skinny);
    }

    /// The table keeps one time a code, and a profile that states one twice
    /// for a bank is read without its product times: every load after it
    /// would measure them again.
    #[test]
    fn a_products_candidates_each_have_a_code_of_their_own() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let tuning = crate::kernels_cuda::tuning::Tuning::DEFAULT;
        let mut twice = Vec::new();
        for n in [256u32, 512, 1024, 2048, 4096, 8192] {
            for k in [1024u32, 2048, 2560, 4096] {
                for m in [1u32, 2, 4, 8, 16, 32, 64] {
                    let codes: Vec<u32> = candidates(&tuning, m, n, k, false)
                        .iter()
                        .map(|c| c.code)
                        .collect();
                    let own: std::collections::BTreeSet<u32> = codes.iter().copied().collect();
                    if own.len() < codes.len() {
                        twice.push((m, n, k));
                    }
                }
            }
        }
        assert!(
            twice.is_empty(),
            "m x n x k listing a code twice: {twice:?}"
        );
    }
}
