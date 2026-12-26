use dtype::Dtype;

use crate::kernels_metal::Tuning;
use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::gemm::{BF16, Element, F16};
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "conv/conv3d.metal";

const MPP_FILE: &str = "conv/conv3d_mpp.metal";

const MMA_FILE: &str = "conv/conv3d_mma.metal";

const OP: &str = "conv.conv3d";

/// The voxels a threadgroup of the tensor-op form lands.
const MPP_ROWS: u32 = 64;

/// The voxels, and the channels, a threadgroup of the simdgroup-matrix form
/// lands.
const MMA_TILE: u32 = 32;

const THREADS: u32 = 128;

const SIMDS: u32 = THREADS / 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3d {
    pub k: [u32; 3],
    pub stride: [u32; 3],
    pub pad: [u32; 3],
    pub pad_back: [u32; 3],
    pub causal_t: bool,
    pub pad_mode: [poem_ir::PadMode; 3],
    pub dilation: [u32; 3],
    pub depthwise: bool,
}

impl Conv3d {
    #[must_use]
    pub const fn taps(&self) -> u32 {
        self.k[0] * self.k[1] * self.k[2]
    }
}

/// The channels a threadgroup of the tensor-op form lands, and those it
/// contracts at a time, for a convolution of `c_in` channels into `c_out`:
/// the widest of each that tiles them. `None` where the form does not take
/// it: a GPU without tensor ops, a depthwise convolution, channels no tile
/// divides.
#[must_use]
pub fn mpp_tile(tuning: &Tuning, c_in: u32, c_out: u32, depthwise: bool) -> Option<(u32, u32)> {
    if !tuning.tensor_ops() || depthwise || c_in == 0 || c_out == 0 {
        return None;
    }
    let tiles = |points: &[u32], of: u32| points.iter().copied().find(|&at| of.is_multiple_of(at));
    Some((
        tiles(&[128, 64, 32], c_out)?,
        tiles(&[64, 32, 16, 4], c_in)?,
    ))
}

/// Whether the simdgroup-matrix form, for a GPU without tensor ops, takes a
/// convolution of `c_in` channels into `c_out`: its matrices hold eight of
/// the one, and a simdgroup lands sixteen of the other.
#[must_use]
pub fn mma(tuning: &Tuning, c_in: u32, c_out: u32, depthwise: bool) -> bool {
    !tuning.tensor_ops() && !depthwise && c_in.is_multiple_of(8) && c_out.is_multiple_of(16)
}

fn mpp_fire(n: u32, k: u32, element: Element) -> Fire {
    let Element { suffix, name } = element;
    let symbol = crate::kernels_metal::linear::qmm::symbol;
    let entry = symbol(&format!("conv3d_mpp_m{MPP_ROWS}_n{n}_k{k}{suffix}"));
    let stamp = symbol(&format!(
        "PIE_CONV3D_MPP_POINT(\"{entry}\",{name},{MPP_ROWS},{n},{k})"
    ));
    Fire::at(MPP_FILE, entry).stamp(stamp)
}

/// `bases` (`[x, y]`): `x`'s and `y`'s row 0 in the grids' fire-wide rows.
#[allow(clippy::too_many_arguments)]
pub fn conv3d(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    x: Tensor,
    grid: Tensor,
    w: Tensor,
    bias: Option<Tensor>,
    cache: Option<Tensor>,
    conv: Conv3d,
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    // The tensor-op tile and the simdgroup matrices are bf16's.
    let plain = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv3d_bfloat16",
        F16 => "conv3d_float16",
    });
    let half = y.dtype == Dtype::F16;
    if let Some(t) = [x, w].into_iter().find(|t| t.dtype != y.dtype) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = super::clip_pair(OP, grid, o_grid)?;
    let c_in = x.width;
    let c_out = y.width;
    if c_in == 0 || c_out == 0 {
        return Err(refuse(
            OP,
            format!("a convolution from {c_in} channels into {c_out} computes nothing"),
        ));
    }
    let taps = conv.taps();
    if conv.depthwise && c_in != c_out {
        return Err(refuse(
            OP,
            format!(
                "a depthwise convolution keeps its channels, and this one maps {c_in} into {c_out}"
            ),
        ));
    }
    let per = if conv.depthwise { 1 } else { c_in };
    if w.rows != c_out || w.width != taps * per {
        return Err(refuse(
            OP,
            format!(
                "the weight is {} x {} and this convolution contracts {taps} tap(s) of \
                 {c_in} channel(s) into {c_out}",
                w.rows, w.width
            ),
        ));
    }
    if let Some(bias) = bias
        && (bias.dtype != Dtype::F32
            || u64::from(bias.rows) * u64::from(bias.width) < u64::from(c_out))
    {
        return Err(refuse(
            OP,
            format!(
                "the bias is {} x {} {:?}, and this convolution adds one f32 per \
                     output channel of {c_out}",
                bias.rows, bias.width, bias.dtype
            ),
        ));
    }
    if let Some(cache) = cache
        && (cache.dtype != Dtype::Bf16 || half || cache.width != c_in)
    {
        return Err(refuse(
            OP,
            format!(
                "the frame cache is {} x {} {:?}, and this convolution reads {c_in} \
                     bf16 channels a row",
                cache.rows, cache.width, cache.dtype
            ),
        ));
    }
    let rows_out = y.rows;
    if rows_out == 0 {
        return Ok(());
    }
    let tile = mpp_tile(tuning, c_in, c_out, conv.depthwise);
    let mma = mma(tuning, c_in, c_out, conv.depthwise) && !half;
    let (fire, channels, rows) = match tile {
        Some((n, k)) => (mpp_fire(n, k, if half { F16 } else { BF16 }), n, MPP_ROWS),
        None if mma => (Fire::at(MMA_FILE, "conv3d_mma"), MMA_TILE, MMA_TILE),
        None => (Fire::at(FILE, plain), SIMDS, 1),
    };
    let lanes = (c_out.div_ceil(channels))
        .checked_mul(THREADS)
        .ok_or_else(|| {
            refuse(
                OP,
                format!("the grid will not launch: {c_out} output channels"),
            )
        })?;
    let groups = rows_out.div_ceil(rows);
    ctx.fire(
        fire.apply(Grid::of([lanes, groups, 1], [THREADS, 1, 1])),
        &[
            x.arg(),
            grid.arg(),
            w.arg(),
            match bias {
                Some(bias) => bias.arg(),
                None => ctx.absent()?,
            },
            match cache {
                Some(cache) => cache.arg(),
                None => ctx.absent()?,
            },
            y.arg_mut(),
            o_grid.arg(),
            stated(OP, c_in)?.arg(),
            stated(OP, c_out)?.arg(),
            stated(OP, conv.k[0])?.arg(),
            stated(OP, conv.k[1])?.arg(),
            stated(OP, conv.k[2])?.arg(),
            stated(OP, conv.stride[0])?.arg(),
            stated(OP, conv.stride[1])?.arg(),
            stated(OP, conv.stride[2])?.arg(),
            stated(OP, conv.pad[0])?.arg(),
            stated(OP, conv.pad[1])?.arg(),
            stated(OP, conv.pad[2])?.arg(),
            i32::from(conv.causal_t).arg(),
            poem_ir::PadMode::replicating(conv.pad_mode)
                .cast_signed()
                .arg(),
            stated(OP, clips)?.arg(),
            stated(OP, rows_out)?.arg(),
            i32::from(cache.is_some()).arg(),
            u32::from(bias.is_some()).arg(),
            stated(OP, bases[0])?.arg(),
            stated(OP, bases[1])?.arg(),
            stated(OP, conv.dilation[0])?.arg(),
            stated(OP, conv.dilation[1])?.arg(),
            stated(OP, conv.dilation[2])?.arg(),
            i32::from(conv.depthwise).arg(),
            poem_ir::PadMode::reflecting(conv.pad_mode)
                .cast_signed()
                .arg(),
        ],
    )
}
