//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/posenc.cu`
//! (referenced on CUDA by `kernels/cuda/conv/conv.poem` and `kernels/cuda/linear/linear.poem`).

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel, nonzero, refuse, stated};
use crate::kernels_cuda::tensor::Tensor;
use crate::kernels_cuda::voxels::lane_pair;
use dtype::Dtype;

const POSENC: &str = "elemwise/posenc.cu";

const BLOCK: u32 = 256;

pub fn sinusoid(
    ctx: &Ctx,
    t: Tensor,
    dim: u32,
    max_period: f32,
    flip_sin_cos: bool,
    scale: f32,
    o: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.sinusoid";
    let rows = nonzero(OP, "rows", o.rows)?;
    nonzero(OP, "the embedding width", dim)?;
    for (what, plane) in [("timestep", t), ("embedding", *o)] {
        if plane.dtype != Dtype::F32 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} plane is {:?}, and this embedding is computed and \
                     published in f32",
                    plane.dtype
                ),
            ));
        }
    }
    if t.width != 1 || t.rows < rows {
        return Err(refuse(
            OP,
            format!(
                "the timestep stream is {} x {}, and this embedding reads one scalar for \
                 each of {rows} rows",
                t.rows, t.width
            ),
        ));
    }
    if o.width != dim {
        return Err(refuse(
            OP,
            format!(
                "the destination is {} wide and the embedding is {dim}",
                o.width
            ),
        ));
    }
    if max_period <= 0.0 || !max_period.is_finite() {
        return Err(refuse(
            OP,
            format!("the period is {max_period}, and its logarithm sets the ladder"),
        ));
    }
    ctx.fire(
        OP,
        Fire::at(kernel(POSENC, "::pie::elemwise::sinusoid")).apply(Launch::per_row(rows, BLOCK)),
        &[
            t.arg(),
            o.arg(),
            stated(OP, dim)?.arg(),
            max_period.arg(),
            i32::from(flip_sin_cos).arg(),
            scale.arg(),
            ctx.stage(),
        ],
    )
}

const OP: &str = "conv.grid";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridRule {
    Conv {
        k: [u32; 3],
        stride: [u32; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
    },
    Upsample {
        factor: [u32; 3],
        keep_first_frame: bool,
    },
    Shuffle {
        r: [u32; 3],
        trim_t: u32,
    },
    Unshuffle {
        r: [u32; 3],
    },
    AvgDown {
        factor: [u32; 3],
    },
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Geom {
    kind: i32,
    a: [i32; 3],
    b: [i32; 3],
    c: [i32; 3],
    d: [i32; 3],
    flag: i32,
    lanes: i32,
    first: i32,
}

fn triple(op: &'static str, v: [u32; 3]) -> Result<[i32; 3], Error> {
    Ok([stated(op, v[0])?, stated(op, v[1])?, stated(op, v[2])?])
}

pub fn derive_grid(
    ctx: &Ctx,
    grid: Tensor,
    rule: GridRule,
    o_grid: &mut Tensor,
    first: u32,
) -> Result<(), Error> {
    let lanes = lane_pair(OP, grid, *o_grid)?;
    let first = stated(OP, first)?;
    let geom = match rule {
        GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        } => Geom {
            kind: 0,
            a: triple(OP, k)?,
            b: triple(OP, stride)?,
            c: triple(OP, pad)?,
            d: triple(OP, pad_back)?,
            flag: i32::from(causal_t),
            lanes,
            first,
        },
        GridRule::Upsample {
            factor,
            keep_first_frame,
        } => Geom {
            kind: 1,
            a: triple(OP, factor)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: i32::from(keep_first_frame),
            lanes,
            first,
        },
        GridRule::Shuffle { r, trim_t } => Geom {
            kind: 2,
            a: triple(OP, r)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: stated(OP, trim_t)?,
            lanes,
            first,
        },
        GridRule::Unshuffle { r } => Geom {
            kind: 3,
            a: triple(OP, r)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: 0,
            lanes,
            first,
        },
        GridRule::AvgDown { factor } => Geom {
            kind: 4,
            a: triple(OP, factor)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: 0,
            lanes,
            first,
        },
    };
    ctx.fire(
        OP,
        Fire::at(kernel(POSENC, "::pie::elemwise::grid_rule"))
            .apply(Launch::grid([1, 1, 1], [32, 1, 1])),
        &[grid.arg(), o_grid.arg(), ArgValue::of(&geom)],
    )
}
