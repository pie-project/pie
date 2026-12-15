//! The ternary PTQ1_0 bank's kernels: the decode-in-dot matrix-vector kernel
//! (`linear/qmv_ptq1_0.metal`) for a row or two, and the tensor-op tiles
//! (`linear/qmm_ptq1_0.metal`) for a batch of decode rows and a prompt's many.

use crate::kernels_metal::Tuning;
use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::qmm::symbol;
use crate::kernels_metal::tensor::{Bank, Tensor};

use super::QMV_GROUP;

/// The PTQ1_0 ternary decode-in-dot kernel (`Dtype::Ptq1_0`, `g128_t3_f16_n`).
const PTQ1_0_FILE: &str = "linear/qmv_ptq1_0.metal";

/// The PTQ1_0 tensor-op tiles.
const PTQ1_0_QMM_FILE: &str = "linear/qmm_ptq1_0.metal";

/// Weights per PTQ1_0 block; the scale is INLINE per block (single plane).
const PTQ1_0_BLOCK: u32 = 128;

/// Output rows a qmv threadgroup lands (2 simdgroups of 4).
const QMV_ROWS: u32 = 8;

/// The most rows the matrix-vector kernel takes where the tensor ops stand.
const QMV_MAX_ROWS: u32 = 2;

/// The most rows the split-contraction tile takes: past them the 64-row
/// prompt tile shares each decoded block between more rows. (At 32 rows the
/// register-fed tile matches it on a 17408-row bank but trails it by a
/// quarter on a 5120-row one, whose 80 column tiles leave the device idle.)
const SPLIT_MAX_ROWS: u32 = 32;

/// The bank rows (output columns) one register-fed tile lands: it has no
/// column guard (one costs the tile two thirds of its rate on an M5 Max).
const NAX_COLUMNS: u32 = 64;

/// A PTQ1_0 kernel and its point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The matrix-vector kernel, its vectors sharing each decoded block
    /// `vecs` at a time (1, 2, 4 or 8).
    Qmv { vecs: u32 },
    /// The tensor-op tile of 32 bank rows, its contraction split between the
    /// threadgroup's 4 simdgroups: `m` activation rows a tile (16 or 32).
    Split { m: u32 },
    /// The tensor-op tile of 64 bank rows over the whole contraction: `m`
    /// activation rows a tile (32 or 64).
    Tile { m: u32 },
    /// The register-fed tensor-op tile (`ptq1_0_qmm_nax`): 64 activation rows
    /// by 64 bank rows, each half block decoded a step ahead of the multiply.
    Nax,
}

impl Kernel {
    /// The entrypoint this kernel fires.
    #[must_use]
    pub fn entry(self) -> &'static str {
        match self {
            Kernel::Qmv { vecs: 1 } => "ptq1_0_qmv_bfloat16",
            Kernel::Qmv { vecs } => symbol(&format!("ptq1_0_qmv_bfloat16_v{vecs}")),
            Kernel::Split { m } => symbol(&format!("ptq1_0_qmm_split_m{m}")),
            Kernel::Tile { m } => symbol(&format!("ptq1_0_qmm_mpp_m{m}")),
            Kernel::Nax => "ptq1_0_qmm_nax",
        }
    }
}

/// The kernel [`fire`] takes for `rows` rows of a bank of `columns` rows: one
/// or two vectors take the matrix-vector kernel; a batch of decode rows the
/// split tile and a prompt the register-fed tile (the whole-contraction tile
/// where the bank's rows are not whole 64-row tiles) where the GPU has tensor
/// ops, else the matrix-vector kernel eight vectors at a time.
#[must_use]
pub fn route(tuning: &Tuning, rows: u32, columns: u32) -> Kernel {
    if rows <= QMV_MAX_ROWS || !tuning.tensor_ops() {
        let vecs = match rows {
            0 | 1 => 1,
            2 => 2,
            3 | 4 => 4,
            _ => 8,
        };
        Kernel::Qmv { vecs }
    } else if rows <= SPLIT_MAX_ROWS {
        Kernel::Split {
            m: if rows <= 16 { 16 } else { 32 },
        }
    } else if columns.is_multiple_of(NAX_COLUMNS) {
        Kernel::Nax
    } else {
        Kernel::Tile { m: 64 }
    }
}

/// Serve a PTQ1_0 (ternary, `g128_t3_f16_n`) projection with the kernel
/// [`route`] picks. The bank is single-plane: `w.codes` carries the 28-byte
/// blocks with their inline fp16 scale, and `w.scales`/`w.biases` are unused
/// (the loader leaves them aliased at the codes plane and this path never
/// reads them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fire(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    act: Tensor,
    w: Bank,
    y: Tensor,
    rows: u32,
    columns: u32,
    contraction: u32,
) -> Result<(), Error> {
    fire_kernel(
        ctx,
        route(tuning, rows, columns),
        op,
        act,
        w,
        y,
        rows,
        columns,
        contraction,
    )
}

/// Serve a PTQ1_0 projection with `kernel`, whatever the route would pick
/// (a tensor-op tile on a GPU with tensor ops).
#[allow(clippy::too_many_arguments)]
pub fn fire_kernel(
    ctx: &Ctx<'_>,
    kernel: Kernel,
    op: &'static str,
    act: Tensor,
    w: Bank,
    y: Tensor,
    rows: u32,
    columns: u32,
    contraction: u32,
) -> Result<(), Error> {
    if !contraction.is_multiple_of(PTQ1_0_BLOCK) {
        return Err(refuse(
            op,
            format!(
                "the contraction is {contraction}, not a whole number of {PTQ1_0_BLOCK}-weight \
                 ternary blocks: a PTQ1_0 row is `ceil(K/{PTQ1_0_BLOCK}) * 28` bytes and the \
                 kernel reads one 28-byte block per {PTQ1_0_BLOCK} contracted weights"
            ),
        ));
    }
    let (m, n) = (stated(op, rows)?, stated(op, columns)?);
    let k = stated(op, contraction)?;
    let file = match kernel {
        Kernel::Qmv { .. } => PTQ1_0_FILE,
        Kernel::Split { .. } | Kernel::Tile { .. } | Kernel::Nax => PTQ1_0_QMM_FILE,
    };
    if kernel == Kernel::Nax && !columns.is_multiple_of(NAX_COLUMNS) {
        return Err(refuse(
            op,
            format!(
                "the register-fed ternary tile lands whole {NAX_COLUMNS}-column tiles; the bank \
                 has {columns} rows"
            ),
        ));
    }
    let fire = Fire::at(file, kernel.entry());
    match kernel {
        Kernel::Qmv { vecs } => {
            let grid = [32 * rows.div_ceil(vecs), 2 * columns.div_ceil(QMV_ROWS), 1];
            let mut args = vec![w.codes.arg(), act.arg(), y.arg_mut(), k.arg(), n.arg()];
            if vecs > 1 {
                args.push(m.arg());
            }
            ctx.fire(fire.apply(Grid::of(grid, QMV_GROUP)), &args)
        }
        Kernel::Split { m: tile_m } => ctx.fire(
            fire.apply(Grid::of(
                [128 * columns.div_ceil(32), rows.div_ceil(tile_m), 1],
                [128, 1, 1],
            )),
            &[
                w.codes.arg(),
                act.arg(),
                y.arg_mut(),
                m.arg(),
                n.arg(),
                k.arg(),
            ],
        ),
        Kernel::Nax => ctx.fire(
            fire.apply(Grid::of(
                [128 * (columns / NAX_COLUMNS), rows.div_ceil(64), 1],
                [128, 1, 1],
            )),
            &[
                w.codes.arg(),
                act.arg(),
                y.arg_mut(),
                m.arg(),
                n.arg(),
                k.arg(),
            ],
        ),
        Kernel::Tile { m: tile_m } => ctx.fire(
            fire.apply(Grid::of(
                [128 * columns.div_ceil(64), rows.div_ceil(tile_m), 1],
                [128, 1, 1],
            )),
            &[
                w.codes.arg(),
                act.arg(),
                y.arg_mut(),
                m.arg(),
                n.arg(),
                k.arg(),
            ],
        ),
    }
}
