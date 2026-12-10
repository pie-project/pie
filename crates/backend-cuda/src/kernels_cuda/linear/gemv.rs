//! Host-only: fallback launcher and skeleton GEMV helpers for `kernels/cuda/linear/gemv.cu`
//! (grouped GEMV owned on CUDA by `kernels/cuda/linear/linear.poem` for `linear.matmul_grouped`).

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{ArgValue, Ctx, Fire, Kernel, Launch, aligned16, kernel, refuse};
use crate::kernels_cuda::linear::skeleton::{Epilogue, In, Paging};

const GEMV: &str = "linear/gemv.cu";

/// The gemv skeleton's kernel for `epi` over `m` rows and `n` columns, and
/// whether it splits each column's K over a block (`kernel.gemv.splitk_max_n`
/// columns at most) and its warps a block. `kernel.gemv.bf16`: Blackwell
/// profiles pick `narrow`.
pub(crate) fn gemv_kernel(
    epi: &Epilogue,
    m: i32,
    n: i32,
    tuning: &crate::kernels_cuda::tuning::Tuning,
) -> (&'static Kernel, bool, u32) {
    let narrow = tuning.gemv_narrow();
    if m == 1 {
        if n.unsigned_abs() <= tuning.gemv_splitk_max_n() {
            let (class, warps) = if narrow { ("4, 2", 4) } else { ("8, 1", 8) };
            (epi.kernel("gemv_splitk_skeleton", class), true, warps)
        } else {
            let class = if narrow { "4, 2" } else { "4, 4" };
            (epi.kernel("gemv_skeleton", class), false, 4)
        }
    } else if n.unsigned_abs() <= tuning.gemv_splitk_max_n() {
        let (warps, unroll) = if narrow { (4, 2) } else { (8, 1) };
        (
            epi.kernel(
                "gemv_multi_splitk_skeleton",
                &format!("{m}, {warps}, {unroll}"),
            ),
            true,
            warps,
        )
    } else {
        let unroll = if narrow || m > 4 { 2 } else { 4 };
        (
            epi.kernel("gemv_multi_skeleton", &format!("{m}, 4, {unroll}")),
            false,
            4,
        )
    }
}

/// `outs = epi(act . weight^T)` for `1..=GEMV_M` rows on the gemv skeleton:
/// a warp a column (each part's weight row streamed once across all `m`
/// activation rows), or a block a column split over K up to
/// `kernel.gemv.splitk_max_n` columns; `ins` the epilogue's inputs and `outs`
/// its results, each `m x n`.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    ctx: &Ctx,
    epi: &Epilogue,
    weight: u64,
    act: u64,
    ins: &[In],
    outs: &[u64],
    paging: Option<Paging>,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), Error> {
    const OP: &str = "linear.gemv";
    let most = crate::kernels_cuda::linear::skeleton::GEMV_M as i32;
    if !(1..=most).contains(&m) || n <= 0 || k <= 0 || k % 8 != 0 {
        return Err(refuse(
            OP,
            format!(
                "needs 1..={most} rows, n > 0 and k > 0 in whole eights, and was handed \
                 m={m}, n={n}, k={k}"
            ),
        ));
    }
    for (address, what) in [(weight, "the weight"), (act, "the activation")] {
        if address == 0 || !aligned16(address) {
            return Err(refuse(
                OP,
                format!(
                    "{what} is null or not 16-byte aligned, and the vectorised loads demand it"
                ),
            ));
        }
    }
    let planes = epi.planes(ins, outs, n.unsigned_abs(), paging)?;
    let tuning = ctx.tuning();
    let (kernel, split, warps) = gemv_kernel(epi, m, n, &tuning);
    let grid = if split {
        n.unsigned_abs()
    } else {
        n.unsigned_abs().div_ceil(warps)
    };
    ctx.fire(
        OP,
        Fire::at(kernel)
            .apply(Launch::grid([grid, 1, 1], [32, warps, 1]).programmatic(tuning.pdl())),
        &[
            ArgValue::Ptr(weight),
            ArgValue::Ptr(act),
            ArgValue::of_slice(&planes),
            epi.body_arg(),
            ArgValue::I32(n),
            ArgValue::I32(k),
        ],
    )
}

/// The warps a row of the few-rows kernel splits K over: the most (of
/// eight) that divide K's eight-element vectors and still give each of a
/// warp's 32 lanes one of its slice (a split past that leaves lanes idle);
/// one where none does.
fn rows_split(k: i32) -> i32 {
    let vectors = k / 8;
    [8, 4, 2, 1]
        .into_iter()
        .find(|s| vectors % s == 0 && vectors / s >= 32)
        .unwrap_or(1)
}

/// The threads a block of the few-rows kernel runs.
const ROWS_THREADS: u32 = 256;

/// The weight rows a block of the few-rows kernel takes: its eight warps in
/// groups of `split` over K, two weight rows a warp. A warp of four weight
/// rows (each activation load reused over twice the rows) is no candidate:
/// it runs the same flops over the same bytes in half the blocks, so under
/// the device's wave rule (`engine::roofline::Constants::wave_ns`) it never
/// costs less, and on the L40S it measured slower at every product of
/// eight decode rows of Qwen3-0.6B (qkv 14.8 against 13.0 us, gate | up
/// 21.4 / 19.2, o 9.0 / 8.1, down 12.7 / 11.9, the head 413 / 395).
fn rows_per_block(k: i32) -> u32 {
    (8 / rows_split(k)).unsigned_abs() * 2
}

/// The blocks a cluster of the few-rows kernel splits a row's K over besides:
/// four for a product of a few columns (a router's), whose few blocks alone
/// keep too few loads in flight; else, or below sm_90 (no clusters), 1.
pub(crate) fn rows_cluster(n: i32, k: i32) -> u32 {
    // Thread block clusters arrive with sm_90.
    if crate::kernels_cuda::jit::device::compute_capability_major().is_some_and(|major| major < 9) {
        return 1;
    }
    let split = rows_split(k);
    let blocks = n.unsigned_abs().div_ceil(rows_per_block(k));
    if blocks <= 32 && (k / 8) % (split * 4) == 0 {
        4
    } else {
        1
    }
}

/// The blocks the few-rows kernel's grid takes over `n` columns of K `k`
/// (each of its cluster's blocks besides).
pub(crate) fn rows_blocks(n: i32, k: i32) -> u32 {
    n.unsigned_abs().div_ceil(rows_per_block(k))
}

/// The few-rows skeleton's kernel for `epi` at `m x n x k`, its blocks and its
/// cluster.
pub(crate) fn rows_kernel(epi: &Epilogue, m: i32, n: i32, k: i32) -> (&'static Kernel, u32, u32) {
    let split = rows_split(k);
    let cl = rows_cluster(n, k);
    (
        epi.kernel("rows_skeleton", &format!("{m}, {split}, {cl}")),
        rows_blocks(n, k),
        cl,
    )
}

/// The blocks of the few-rows kernel's plain product at `m x n x k` one
/// multiprocessor of the current device holds at once, at its launch's
/// [`ROWS_THREADS`] and no dynamic shared memory: the driver's occupancy
/// calculator over the kernel's registers and shared memory
/// ([`Kernel::resident_blocks`]).
pub(crate) fn rows_resident_blocks(m: i32, n: i32, k: i32) -> Result<u32, Error> {
    rows_kernel(Epilogue::store(), m, n, k)
        .0
        .resident_blocks(ROWS_THREADS, 0)
}

/// `out[m][n] = act[m] . weight[n]` for a few rows: the few-rows skeleton with
/// the plain store filled in. The GEMM tuner's `Rows` tactic.
#[allow(clippy::too_many_arguments)]
pub fn gemm_rows_bf16(
    ctx: &Ctx,
    weight: u64,
    act: u64,
    out: u64,
    m: i32,
    n: i32,
    k: i32,
    pdl: bool,
) -> Result<(), Error> {
    gemm_rows(
        ctx,
        Epilogue::store(),
        weight,
        act,
        &[],
        &[out],
        None,
        m,
        n,
        k,
        pdl,
    )
}

/// `outs = epi(act . weight^T)` for a few rows (1..=16, a decode's) in one
/// launch, one dense bank: a block's eight warps stream weight rows, as many
/// warps a row as keep some 120 blocks busy (each a slice of K, summed in
/// slice order). Under `pdl` it launches as the previous kernel's
/// programmatic dependent, waiting on it in-kernel (sm_90 and later).
#[allow(clippy::too_many_arguments)]
pub fn gemm_rows(
    ctx: &Ctx,
    epi: &Epilogue,
    weight: u64,
    act: u64,
    ins: &[In],
    outs: &[u64],
    paging: Option<Paging>,
    m: i32,
    n: i32,
    k: i32,
    pdl: bool,
) -> Result<(), Error> {
    const OP: &str = "linear.gemm_rows";
    let most = crate::kernels_cuda::linear::skeleton::ROWS_M as i32;
    if !(1..=most).contains(&m) || n <= 0 || k <= 0 || k % 8 != 0 || epi.parts() != 1 {
        return Err(refuse(
            OP,
            format!(
                "needs 1..={most} rows, k in whole eights and one dense bank, and was handed \
                 m={m}, k={k}, {} part(s)",
                epi.parts()
            ),
        ));
    }
    if weight == 0 || act == 0 || !aligned16(weight) || !aligned16(act) {
        return Err(refuse(
            OP,
            "the weight and the activation are 16-byte aligned, and nothing is null",
        ));
    }
    let planes = epi.planes(ins, outs, n.unsigned_abs(), paging)?;
    let (kernel, blocks, cl) = rows_kernel(epi, m, n, k);
    ctx.fire(
        OP,
        Fire::at(kernel).apply(
            Launch::grid([blocks * cl, 1, 1], [ROWS_THREADS, 1, 1])
                .programmatic(pdl)
                .cluster(cl),
        ),
        &[
            ArgValue::Ptr(weight),
            ArgValue::Ptr(act),
            ArgValue::of_slice(&planes),
            epi.body_arg(),
            ArgValue::I32(n),
            ArgValue::I32(k),
        ],
    )
}

/// `out[m][n] = act[m] . weight[n]` for a product at most eight columns wide,
/// a block a row: the tactic `kernel.gemm.narrow_n` lets the GEMM tuner try.
#[allow(clippy::too_many_arguments)]
pub fn gemm_narrow_bf16(
    ctx: &Ctx,
    weight: u64,
    act: u64,
    out: u64,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), Error> {
    const OP: &str = "linear.gemm_narrow";
    if m <= 0 || !(1..=8).contains(&n) || k <= 0 || k % 8 != 0 {
        return Err(refuse(
            OP,
            format!("needs 1..=8 columns and k in whole eights, and was handed n={n}, k={k}"),
        ));
    }
    if weight == 0 || act == 0 || out == 0 || !aligned16(weight) || !aligned16(act) {
        return Err(refuse(
            OP,
            "the weight and the activation are 16-byte aligned, and nothing is null",
        ));
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            GEMV,
            &format!("::pie::linear::gemm_narrow_bf16_kernel<{n}>"),
        ))
        .apply(Launch::grid([m.unsigned_abs(), 1, 1], [256, 1, 1])),
        &[
            ArgValue::Ptr(weight),
            ArgValue::Ptr(act),
            ArgValue::Ptr(out),
            ArgValue::I32(k),
        ],
    )
}
