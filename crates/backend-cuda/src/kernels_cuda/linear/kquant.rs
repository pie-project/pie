//! Host-only: fallback launcher for `kernels/cuda/linear/kquant.cu`
//! (owned on CUDA by `kernels/cuda/linear/linear.poem` for `linear.matmul_kquant`),
//! and the launcher of its PTQ1_0 ternary decode-in-dot kernel.

use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const FILE: &str = "linear/kquant.cu";

const WARP: u32 = 32;

const SUPER: u32 = 256;

const Q2K_BYTES: u32 = 84;

const Q3K_BYTES: u32 = 110;

const Q4K_BYTES: u32 = 144;

const Q5K_BYTES: u32 = 176;

const Q6K_BYTES: u32 = 210;

/// Weights a PTQ1_0 block holds (28 bytes, its fp16 scale inline).
const PTQ1_0_BLOCK: u32 = 128;

const ROWS_PER_WARP: u32 = 4;
const BLOCK_LANES: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scheme {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

impl Scheme {
    const fn point(self) -> &'static str {
        match self {
            Self::Q2K => "matmul_q2k",
            Self::Q3K => "matmul_q3k",
            Self::Q4K => "matmul_q4k",
            Self::Q5K => "matmul_q5k",
            Self::Q6K => "matmul_q6k",
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
        }
    }
}

const FAMILY: [(u32, Scheme); 5] = [
    (Q2K_BYTES, Scheme::Q2K),
    (Q3K_BYTES, Scheme::Q3K),
    (Q4K_BYTES, Scheme::Q4K),
    (Q5K_BYTES, Scheme::Q5K),
    (Q6K_BYTES, Scheme::Q6K),
];

fn scheme(op: &'static str, k: u32, row_bytes: u32) -> Result<Scheme, Error> {
    let blocks = k / SUPER;
    for (width, scheme) in FAMILY {
        if row_bytes == blocks * width {
            return Ok(scheme);
        }
    }
    let mut ladder = String::new();
    for (at, (width, scheme)) in FAMILY.iter().enumerate() {
        if at > 0 {
            ladder.push_str(", ");
        }
        ladder.push_str(&format!("{} ({})", blocks * width, scheme.name()));
    }
    Err(refuse(
        op,
        format!(
            "a {row_bytes}-byte weight row is none of the five K-quant widths over a \
             {k}-wide contraction ({blocks} super-blocks): {ladder}"
        ),
    ))
}

pub fn matmul(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    kquant(ctx, "linear.matmul", act, w, y)
}

pub fn lm_head(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    kquant(ctx, "linear.matmul", act, w, y)
}

fn kquant(
    ctx: &Ctx,
    op: &'static str,
    act: Tensor,
    w: Tensor,
    y: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, act.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    if w.dtype == Dtype::Ptq1_0 {
        return ptq1_0(ctx, op, t, act, w, y);
    }
    debug_assert_eq!(w.dtype, Dtype::U8, "a stored K-quant plane binds as bytes");
    debug_assert_eq!(
        act.rows, y.rows,
        "the activation's rows are the rows the result lands"
    );
    let n = nonzero(op, "N, the columns this projection lands", y.width)?;
    let k = nonzero(op, "K, the contraction this projection walks", act.width)?;
    debug_assert_eq!(w.rows, n, "one weight row per column this projection lands");
    if !k.is_multiple_of(SUPER) {
        return Err(refuse(
            op,
            format!("K is {k}, not a whole number of {SUPER}-element K-quant super-blocks"),
        ));
    }
    let scheme = scheme(op, k, w.width)?;
    if y.rows == 0 {
        return Ok(());
    }
    let tile = (BLOCK_LANES / WARP) * ROWS_PER_WARP;
    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!(
                "::pie::linear::{}<{t}, ::pie::i32({ROWS_PER_WARP})>",
                scheme.point()
            ),
        ))
        .apply(Launch::grid(
            [y.rows, n.div_ceil(tile), 1],
            [BLOCK_LANES, 1, 1],
        )),
        &[
            act.arg(),
            w.arg(),
            y.arg(),
            stated(op, n)?.arg(),
            stated(op, k)?.arg(),
            ctx.stage(),
        ],
    )
}

/// A PTQ1_0 bank (`g128_t3_f16_n`) of `w.rows` rows, each `w.width / 128`
/// 28-byte ternary blocks, decoded in the dot as stored.
fn ptq1_0(
    ctx: &Ctx,
    op: &'static str,
    t: &str,
    act: Tensor,
    w: Tensor,
    y: &mut Tensor,
) -> Result<(), Error> {
    let n = nonzero(op, "N, the columns this projection lands", y.width)?;
    let k = nonzero(op, "K, the contraction this projection walks", act.width)?;
    debug_assert_eq!(w.rows, n, "one weight row per column this projection lands");
    if w.width != k || !k.is_multiple_of(PTQ1_0_BLOCK) {
        return Err(refuse(
            op,
            format!(
                "a PTQ1_0 bank {} wide under a {k}-wide contraction: its rows are whole \
                 {PTQ1_0_BLOCK}-weight blocks of the contraction",
                w.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    let tile = (BLOCK_LANES / WARP) * ROWS_PER_WARP;
    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::matmul_ptq1_0<{t}, ::pie::i32({ROWS_PER_WARP})>"),
        ))
        .apply(Launch::grid(
            [y.rows, n.div_ceil(tile), 1],
            [BLOCK_LANES, 1, 1],
        )),
        &[
            act.arg(),
            w.arg(),
            y.arg(),
            stated(op, n)?.arg(),
            stated(op, k)?.arg(),
            ctx.stage(),
        ],
    )
}

/// The decoded tile a prompt's PTQ1_0 product reads, as the affine arm keeps
/// its own.
const DECODED_WEIGHT: &str = "linear.quant.decoded_weight";

/// The f32 product a prompt's PTQ1_0 product lands before its halves fold.
const STACKED_PRODUCT: &str = "linear.quant.ptq1_0_stacked";

/// A PTQ1_0 product for a prompt's many rows: the bank decoded to two bf16
/// tiles stacked by row (each weight's leading bf16 and the rest of its
/// fp16 scale), one dense f32 product over both, and its halves summed, so a
/// prompt row weighs each element `trit * d` as a decode row does.
pub fn ptq1_0_via_dense(ctx: &Ctx, act: Tensor, w: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "linear.matmul";
    dtype_dispatch!(OP, act.dtype, { Bf16 => () });
    debug_assert_eq!(w.dtype, Dtype::Ptq1_0, "a ternary bank");
    let n = nonzero(OP, "N, the columns this projection lands", y.width)?;
    let k = nonzero(OP, "K, the contraction this projection walks", act.width)?;
    if w.rows != n || w.width != k || !k.is_multiple_of(PTQ1_0_BLOCK) {
        return Err(refuse(
            OP,
            format!(
                "a {}x{} PTQ1_0 bank under a {n}x{k} product: its rows are whole \
                 {PTQ1_0_BLOCK}-weight blocks of the contraction",
                w.rows, w.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    let bytes = (n as usize).saturating_mul(k as usize).saturating_mul(4);
    let tile = ctx.scratch_stream(OP, DECODED_WEIGHT, bytes)? as usize as u64;
    let blocks = u64::from(n) * u64::from(k / PTQ1_0_BLOCK);
    let blocks = u32::try_from(blocks).map_err(|_| {
        refuse(
            OP,
            format!("{blocks} ternary blocks do not fit a 32-bit grid"),
        )
    })?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::linear::decode_ptq1_0"))
            .apply(Launch::grid([blocks, 1, 1], [PTQ1_0_BLOCK, 1, 1])),
        &[w.arg(), crate::kernels_cuda::jit::ArgValue::Ptr(tile)],
    )?;
    let wide = (y.rows as usize)
        .saturating_mul(n as usize)
        .saturating_mul(8);
    let stacked = ctx.scratch_stream(OP, STACKED_PRODUCT, wide)? as usize as u64;
    let mut o = Tensor::new(stacked, y.rows, 2 * n, Dtype::F32);
    super::gemm::matmul_f32(ctx, act, Tensor::new(tile, 2 * n, k, Dtype::Bf16), &mut o)?;
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::linear::fold_ptq1_0"))
            .apply(Launch::grid([y.rows, 1, 1], [256, 1, 1])),
        &[o.arg(), y.arg(), stated(OP, n)?.arg(), ctx.stage()],
    )
}
