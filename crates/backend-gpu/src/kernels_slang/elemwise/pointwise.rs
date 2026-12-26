//! Elementwise kernels with no algorithm of their own (`elemwise.binary`,
//! `residual_add`, `add_bias`, `mul_scalar`, `scale`, `silu`, `silu_scaled`,
//! `tanh`, `sqrt`, `gelu`, `snake`, `cast`, `clamp`, `clamp_learned`,
//! `gate_sigmoid_mul`) from `kernels/elemwise/pointwise.slang`, a pair of
//! elements a lane. A whole-tensor kernel takes an odd count; an in-place one
//! binds its tensor once, writable, as WebGPU asks.

use std::cmp::Ordering;

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise, elementwise_rows, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Tensor;

const POINTWISE: &str = "elemwise/pointwise.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// The `x.rows * x.width` elements of `x`, and the grid that walks them a
/// pair a lane.
fn flat(op: &'static str, x: Tensor) -> Result<(u32, Grid), Error> {
    let [n, _, _] = elementwise(op, x.width, x.rows)?;
    Ok((n, crate::kernels_slang::encode::flat_grid(n.div_ceil(2))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Mul,
    Div,
    /// `x - y·floor(x / y)`: floored, as Python's `%`.
    Mod,
}

/// `z = x + y`.
pub fn add(ctx: &Ctx<'_>, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    binary(ctx, BinaryOp::Add, x, y, z)
}

/// `z = x op y`, the planes the same shape and element.
pub fn binary(ctx: &Ctx<'_>, op: BinaryOp, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    if x.dtype != z.dtype || y.dtype != z.dtype {
        return Err(refuse(
            OP,
            format!("{:?} {op:?} {:?} into {:?}", x.dtype, y.dtype, z.dtype),
        ));
    }
    let entry = match op {
        BinaryOp::Add => dtype_dispatch!(OP, z.dtype, {
            Bf16 => "elemwise_pointwise_add_bf16",
            F32 => "elemwise_pointwise_add_f32",
        }),
        BinaryOp::Mul => dtype_dispatch!(OP, z.dtype, {
            Bf16 => "elemwise_pointwise_mul_bf16",
            F32 => "elemwise_pointwise_mul_f32",
        }),
        BinaryOp::Div => dtype_dispatch!(OP, z.dtype, {
            Bf16 => "elemwise_pointwise_div_bf16",
            F32 => "elemwise_pointwise_div_f32",
        }),
        BinaryOp::Mod => dtype_dispatch!(OP, z.dtype, {
            Bf16 => "elemwise_pointwise_mod_bf16",
            F32 => "elemwise_pointwise_mod_f32",
        }),
    };
    let (n, grid) = flat(OP, z)?;
    // `x op x` binds `x` once: WebGPU refuses two writable bindings over one
    // range, and a WGSL kernel's are all writable.
    let same = x == y;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[
            x.arg(),
            if same { ctx.absent()? } else { y.arg() },
            z.arg_mut(),
            n.arg(),
            u32::from(same).arg(),
        ],
    )
}

/// `y += x`.
pub fn residual_add(ctx: &Ctx<'_>, x: Tensor, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.residual_add";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "elemwise_pointwise_residual_add_bf16",
        F32 => "elemwise_pointwise_residual_add_f32",
    });
    let (n, grid) = flat(OP, y)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg(), y.arg_mut(), n.arg()],
    )
}

/// `out[r, c] += bias[c]`; the bias rides the row's element, or is bf16
/// under f32 rows. `lead` is the halves of another window before `out`'s
/// first value in the word its binding starts at
/// ([`crate::run::Run::halves`]), which rows of odd width alone have.
pub fn add_bias(ctx: &Ctx<'_>, bias: Tensor, out: Tensor, lead: u32) -> Result<(), Error> {
    const OP: &str = "elemwise.add_bias";
    let entry = match (out.dtype, bias.dtype) {
        (Dtype::Bf16, Dtype::Bf16) => "elemwise_pointwise_add_bias_bf16",
        (Dtype::Bf16, Dtype::F32) => "elemwise_pointwise_add_bias_bf16_f32",
        (Dtype::F32, Dtype::F32) => "elemwise_pointwise_add_bias_f32",
        (Dtype::F32, Dtype::Bf16) => "elemwise_pointwise_add_bias_f32_bf16",
        (row, bank) => return Err(refuse(OP, format!("a {bank:?} bias on a {row:?} row"))),
    };
    let [width, rows, _] = elementwise_rows(OP, out.width, out.rows)?;
    // A bf16 row of odd width starts or ends mid-word: the rows land flat.
    if out.dtype == Dtype::Bf16 && !width.is_multiple_of(2) {
        let (n, _) = flat(OP, out)?;
        // (a word more where the rows start inside one, on every launch: a
        // recording serves rows that start either way)
        let grid = crate::kernels_slang::encode::flat_grid(n / 2 + 1);
        let entry = match bias.dtype {
            Dtype::F32 => "elemwise_pointwise_add_bias_halves_bf16_f32",
            _ => "elemwise_pointwise_add_bias_halves_bf16",
        };
        return ctx.fire(
            Fire::at(POINTWISE, entry).apply(grid),
            &[
                out.arg_mut(),
                bias.arg(),
                rows.arg(),
                width.arg(),
                lead.arg(),
            ],
        );
    }
    if lead != 0 {
        return Err(refuse(
            OP,
            format!("{lead} halves before rows of {width}, which start at a word"),
        ));
    }
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(Grid::of([width.div_ceil(2), rows, 1], [GROUP, 1, 1])),
        &[out.arg_mut(), bias.arg(), stated(OP, width)?.arg()],
    )
}

/// `x *= s`, `s` rounded as `x` holds it.
pub fn mul_scalar(ctx: &Ctx<'_>, s: f32, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_pointwise_scale_bf16",
        F32 => "elemwise_pointwise_scale_f32",
    });
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), s.arg(), n.arg()],
    )
}

/// `x *= s[0]`.
pub fn scale(ctx: &Ctx<'_>, s: Tensor, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "elemwise_pointwise_scale_read_bf16" });
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), s.arg(), n.arg()],
    )
}

/// `x = silu(x * s)`.
pub fn silu_scaled(ctx: &Ctx<'_>, s: f32, x: Tensor) -> Result<(), Error> {
    silu_at(ctx, "elemwise.unary", s, x)
}

/// `x = silu(x)`.
pub fn silu(ctx: &Ctx<'_>, x: Tensor) -> Result<(), Error> {
    silu_at(ctx, "elemwise.unary", 1.0, x)
}

fn silu_at(ctx: &Ctx<'_>, op: &'static str, s: f32, x: Tensor) -> Result<(), Error> {
    let entry = dtype_dispatch!(op, x.dtype, {
        Bf16 => "elemwise_pointwise_silu_scaled_bf16",
        F32 => "elemwise_pointwise_silu_scaled_f32",
    });
    let (n, grid) = flat(op, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), s.arg(), n.arg()],
    )
}

pub fn sqrt(ctx: &Ctx<'_>, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_pointwise_sqrt_bf16",
        F32 => "elemwise_pointwise_sqrt_f32",
    });
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), n.arg()],
    )
}

/// `x = tanh(x)`.
pub fn tanh(ctx: &Ctx<'_>, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_pointwise_tanh_bf16",
        F32 => "elemwise_pointwise_tanh_f32",
    });
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), n.arg()],
    )
}

/// `x = gelu(x)`, exact (erf) or with `tanh`'s approximation.
pub fn gelu(ctx: &Ctx<'_>, x: Tensor, tanh: bool) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = if tanh {
        dtype_dispatch!(OP, x.dtype, {
            Bf16 => "elemwise_pointwise_gelu_tanh_bf16",
            F32 => "elemwise_pointwise_gelu_tanh_f32",
        })
    } else {
        dtype_dispatch!(OP, x.dtype, {
            Bf16 => "elemwise_pointwise_gelu_bf16",
            F32 => "elemwise_pointwise_gelu_f32",
        })
    };
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), n.arg()],
    )
}

/// SnakeBeta over `x` in place, `alpha` and `beta` (f32 logs) a channel each.
pub fn snake(ctx: &Ctx<'_>, x: Tensor, alpha: Tensor, beta: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.snake";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_pointwise_snake_bf16",
        F32 => "elemwise_pointwise_snake_f32",
    });
    for p in [alpha, beta] {
        if p.dtype != Dtype::F32 || u64::from(p.rows) * u64::from(p.width) < u64::from(x.width) {
            return Err(refuse(
                OP,
                format!(
                    "a parameter of {} {:?} for {} channels",
                    p.rows * p.width,
                    p.dtype,
                    x.width
                ),
            ));
        }
    }
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), alpha.arg(), beta.arg(), n.arg(), x.width.arg()],
    )
}

/// f32 values rounded into bf16 ones. `lead` is the halves of another
/// window before `o`'s first value in the word its binding starts at
/// ([`crate::run::Run::halves`]): 0 lands `o` a pair a lane, 1 a word a
/// lane, the half before kept.
pub fn cast_f32_to_bf16(ctx: &Ctx<'_>, x: Tensor, o: Tensor, lead: u32) -> Result<(), Error> {
    const OP: &str = "elemwise.cast";
    if x.dtype != Dtype::F32 || o.dtype != Dtype::Bf16 {
        return Err(refuse(OP, format!("{:?} into {:?}", x.dtype, o.dtype)));
    }
    let (n, grid) = flat(OP, o)?;
    let pairs = Fire::at(POINTWISE, "elemwise_pointwise_cast_f32_to_bf16").apply(grid);
    let halves = Fire::at(POINTWISE, "elemwise_pointwise_cast_f32_to_bf16_halves")
        .apply(crate::kernels_slang::encode::flat_grid((n + 1).div_ceil(2)));
    if let Some(names) = ctx.naming() {
        return names.either(&[pairs, halves]);
    }
    match lead {
        0 => ctx.fire(pairs, &[x.arg(), o.arg_mut(), n.arg()]),
        1 => ctx.fire(halves, &[x.arg(), o.arg_mut(), n.arg(), lead.arg()]),
        _ => Err(refuse(
            OP,
            format!("{lead} halves before a bf16 window's first"),
        )),
    }
}

/// `x = min(max(x, lo), hi)`, the bounds rounded as `x` holds them.
pub fn clamp(ctx: &Ctx<'_>, lo: f32, hi: f32, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "elemwise_pointwise_clamp_bf16" });
    if !matches!(lo.partial_cmp(&hi), Some(Ordering::Less | Ordering::Equal)) {
        return Err(refuse(
            OP,
            format!(
                "the bounds {lo} and {hi} cross, and a clamp between them is the constant {hi}"
            ),
        ));
    }
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), lo.arg(), hi.arg(), n.arg()],
    )
}

/// `x` clamped between one-element bound tensors of its element.
pub fn clamp_learned(ctx: &Ctx<'_>, lo: Tensor, hi: Tensor, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "elemwise_pointwise_clamp_learned_bf16" });
    for (what, bound) in [("lower", lo), ("upper", hi)] {
        if bound.dtype != x.dtype {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is {:?} and the rows it clamps are {:?}; a learned bound \
                     rides the activation's element",
                    bound.dtype, x.dtype
                ),
            ));
        }
        if bound.rows.checked_mul(bound.width) != Some(1) {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is a {} x {} plane, and this clamp reads one scalar",
                    bound.rows, bound.width
                ),
            ));
        }
    }
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), lo.arg(), hi.arg(), n.arg()],
    )
}

/// `x *= sigmoid(gate)`, the gate a tensor of `x`'s shape.
pub fn sigmoid_mul(ctx: &Ctx<'_>, gate: Tensor, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.gate_sigmoid_mul";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "elemwise_pointwise_sigmoid_mul_bf16" });
    if (gate.rows, gate.width, gate.dtype) != (x.rows, x.width, x.dtype) {
        return Err(refuse(
            OP,
            format!(
                "a {} x {} {:?} gate on a {} x {} {:?} rectangle; the gate rides the \
                 rectangle it gates",
                gate.rows, gate.width, gate.dtype, x.rows, x.width, x.dtype
            ),
        ));
    }
    let (n, grid) = flat(OP, x)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[x.arg_mut(), gate.arg(), n.arg()],
    )
}

/// General 2D broadcast binary op across all 14 `BinaryOp`s and mixed f32/bf16
/// dtypes, and add, sub, mul, max and min of i32 rows.
/// `op`: `0=add, 1=sub, 2=mul, 3=div, 4=mod, 5=max, 6=min, 7=pow,
/// 8=gt, 9=ge, 10=eq, 11=ne, 12=lt, 13=le`.
#[allow(clippy::too_many_arguments)]
pub fn binary_broadcast(
    ctx: &Ctx<'_>,
    op: u32,
    x: Tensor,
    x_rows: u32,
    x_w: u32,
    x_is_weight: bool,
    y: Tensor,
    y_rows: u32,
    y_w: u32,
    y_is_weight: bool,
    z: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = match (x.dtype, y.dtype, z.dtype) {
        (Dtype::F32, Dtype::F32, Dtype::F32) => "elemwise_pointwise_binary_broadcast_f32_f32_f32",
        (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16) => {
            "elemwise_pointwise_binary_broadcast_bf16_bf16_bf16"
        }
        (Dtype::F32, Dtype::Bf16, Dtype::F32) => "elemwise_pointwise_binary_broadcast_f32_bf16_f32",
        (Dtype::Bf16, Dtype::F32, Dtype::F32) => "elemwise_pointwise_binary_broadcast_bf16_f32_f32",
        (Dtype::Bf16, Dtype::Bf16, Dtype::F32) => {
            "elemwise_pointwise_binary_broadcast_bf16_bf16_f32"
        }
        (Dtype::F32, Dtype::F32, Dtype::Bf16) => "elemwise_pointwise_binary_broadcast_f32_f32_bf16",
        (Dtype::F32, Dtype::Bf16, Dtype::Bf16) => {
            "elemwise_pointwise_binary_broadcast_f32_bf16_bf16"
        }
        (Dtype::Bf16, Dtype::F32, Dtype::Bf16) => {
            "elemwise_pointwise_binary_broadcast_bf16_f32_bf16"
        }
        // (whole numbers: add, sub, mul, max and min)
        (Dtype::I32, Dtype::I32, Dtype::I32) if matches!(op, 0..=2 | 5 | 6) => {
            "elemwise_pointwise_binary_broadcast_i32_i32_i32"
        }
        (xd, yd, zd) => return Err(refuse(OP, format!("{xd:?} op({op}) {yd:?} into {zd:?}"))),
    };
    let (n, grid) = flat(OP, z)?;
    let same = x == y && x_rows == y_rows && x_w == y_w && x_is_weight == y_is_weight;
    let flags = u32::from(x_is_weight) | (u32::from(y_is_weight) << 1) | (u32::from(same) << 2);
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[
            x.arg(),
            if same { ctx.absent()? } else { y.arg() },
            z.arg_mut(),
            n.arg(),
            z.width.arg(),
            x_rows.arg(),
            x_w.arg(),
            y_rows.arg(),
            y_w.arg(),
            op.arg(),
            flags.arg(),
        ],
    )
}

/// Complete 18-op unary kernel (`0=exp, 1=log, 2=recip, 3=sin, 4=cos, 5=sqrt,
/// 6=rsqrt, 7=tanh, 8=erf, 9=floor, 10=neg, 11=abs, 12=sign, 13=sigmoid,
/// 14=silu, 15=gelu, 16=gelu_tanh, 17=atan`), supporting both out-of-place and in-place.
pub fn unary_op(ctx: &Ctx<'_>, op: u32, x: Tensor, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    if x.dtype != y.dtype {
        return Err(refuse(OP, format!("{:?} into {:?}", x.dtype, y.dtype)));
    }
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "elemwise_pointwise_unary_op_bf16",
        F32 => "elemwise_pointwise_unary_op_f32",
    });
    let (n, grid) = flat(OP, y)?;
    let in_place = x.buf == y.buf;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[
            if in_place { ctx.absent()? } else { x.arg() },
            y.arg_mut(),
            n.arg(),
            op.arg(),
            u32::from(in_place).arg(),
        ],
    )
}

/// 2D broadcast select: `out = (cond != 0) ? a : b`, each of `a` and `b` f32
/// values or bf16 ones.
pub fn select_broadcast(
    ctx: &Ctx<'_>,
    cond: Tensor,
    a: Tensor,
    b: Tensor,
    out: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.select";
    let read = |t: Tensor| matches!(t.dtype, Dtype::F32 | Dtype::Bf16);
    if !read(a) || !read(b) {
        return Err(refuse(
            OP,
            format!(
                "cond {:?}, a {:?}, b {:?} into {:?}",
                cond.dtype, a.dtype, b.dtype, out.dtype
            ),
        ));
    }
    let entry = match (cond.dtype, out.dtype) {
        (Dtype::F32, Dtype::F32) => "elemwise_pointwise_select_f32_f32",
        (Dtype::F32, Dtype::Bf16) => "elemwise_pointwise_select_f32_bf16",
        (Dtype::Bf16, Dtype::F32) => "elemwise_pointwise_select_bf16_f32",
        (Dtype::Bf16, Dtype::Bf16) => "elemwise_pointwise_select_bf16_bf16",
        (cd, od) => return Err(refuse(OP, format!("cond {cd:?} into {od:?}"))),
    };
    let (n, grid) = flat(OP, out)?;
    let a_eq_cond = a == cond;
    let b_eq_cond = b == cond;
    let b_eq_a = !b_eq_cond && b == a;
    let flags = u32::from(a_eq_cond)
        | (u32::from(b_eq_cond) << 1)
        | (u32::from(b_eq_a) << 2)
        | (u32::from(a.dtype == Dtype::F32) << 3)
        | (u32::from(b.dtype == Dtype::F32) << 4);
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[
            cond.arg(),
            if a_eq_cond { ctx.absent()? } else { a.arg() },
            if b_eq_cond || b_eq_a {
                ctx.absent()?
            } else {
                b.arg()
            },
            out.arg_mut(),
            n.arg(),
            out.width.arg(),
            cond.rows.arg(),
            cond.width.arg(),
            a.rows.arg(),
            a.width.arg(),
            b.rows.arg(),
            b.width.arg(),
            flags.arg(),
        ],
    )
}

/// Axis reduction (`op`: `0=Sum, 1=Max, 2=Min`; `axis_kind`: `0=Row, 1=Head, 2=Stride`) -> f32.
pub fn reduce_axis(
    ctx: &Ctx<'_>,
    op: u32,
    axis_kind: u32,
    axis_param: u32,
    x: Tensor,
    out: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.reduce";
    if out.dtype != Dtype::F32 {
        return Err(refuse(OP, format!("reduce output {:?} != F32", out.dtype)));
    }
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_pointwise_reduce_bf16",
        F32 => "elemwise_pointwise_reduce_f32",
    });
    let [out_n, _, _] = elementwise(OP, out.width, out.rows)?;
    let grid_x = out_n.min(65_535);
    let grid_y = out_n.div_ceil(grid_x);
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(Grid::of([grid_x * GROUP, grid_y, 1], [GROUP, 1, 1])),
        &[
            x.arg(),
            out.arg_mut(),
            out_n.arg(),
            out.width.arg(),
            x.width.arg(),
            op.arg(),
            axis_kind.arg(),
            axis_param.arg(),
            grid_x.arg(),
        ],
    )
}

/// Constant scalar fill over `out` (`f32` or `bf16`).
pub fn fill(ctx: &Ctx<'_>, value: f32, out: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.fill";
    let entry = dtype_dispatch!(OP, out.dtype, {
        Bf16 => "elemwise_pointwise_fill_bf16",
        F32 => "elemwise_pointwise_fill_f32",
    });
    let (n, grid) = flat(OP, out)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[out.arg_mut(), value.arg(), n.arg()],
    )
}

/// Column index `0..width` as f32 across `[rows, width]`.
pub fn iota(ctx: &Ctx<'_>, out: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.iota";
    if out.dtype != Dtype::F32 {
        return Err(refuse(OP, format!("iota output {:?} != F32", out.dtype)));
    }
    let (n, grid) = flat(OP, out)?;
    ctx.fire(
        Fire::at(POINTWISE, "elemwise_pointwise_iota_f32").apply(grid),
        &[out.arg_mut(), n.arg(), out.width.arg()],
    )
}

/// Clamped in-row gather: `out[r, c] = x[r, clamp(uint(at[r, c]), 0, x.width - 1)]`.
pub fn peer_gather(ctx: &Ctx<'_>, x: Tensor, at: Tensor, out: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.peer";
    if x.dtype != out.dtype || at.dtype != Dtype::F32 {
        return Err(refuse(
            OP,
            format!("x {:?}, at {:?} into {:?}", x.dtype, at.dtype, out.dtype),
        ));
    }
    let entry = dtype_dispatch!(OP, out.dtype, {
        Bf16 => "elemwise_pointwise_peer_bf16",
        F32 => "elemwise_pointwise_peer_f32",
    });
    let (n, grid) = flat(OP, out)?;
    ctx.fire(
        Fire::at(POINTWISE, entry).apply(grid),
        &[
            x.arg(),
            at.arg(),
            out.arg_mut(),
            n.arg(),
            x.width.arg(),
            out.width.arg(),
        ],
    )
}

/// bf16 values widened to f32. `lead` is the halves of another window
/// before `x`'s first value in the word its binding starts at
/// ([`crate::run::Run::halves`]): 0 reads `x` a pair a lane, 1 a value a
/// lane.
pub fn cast_bf16_to_f32(ctx: &Ctx<'_>, x: Tensor, o: Tensor, lead: u32) -> Result<(), Error> {
    const OP: &str = "elemwise.cast";
    if x.dtype != Dtype::Bf16 || o.dtype != Dtype::F32 {
        return Err(refuse(OP, format!("{:?} into {:?}", x.dtype, o.dtype)));
    }
    let (n, grid) = flat(OP, o)?;
    let pairs = Fire::at(POINTWISE, "elemwise_pointwise_cast_bf16_to_f32").apply(grid);
    let halves = Fire::at(POINTWISE, "elemwise_pointwise_cast_bf16_to_f32_halves")
        .apply(crate::kernels_slang::encode::flat_grid(n));
    if let Some(names) = ctx.naming() {
        return names.either(&[pairs, halves]);
    }
    match lead {
        0 => ctx.fire(pairs, &[x.arg(), o.arg_mut(), n.arg()]),
        1 => ctx.fire(halves, &[x.arg(), o.arg_mut(), n.arg(), lead.arg()]),
        _ => Err(refuse(
            OP,
            format!("{lead} halves before a bf16 window's first"),
        )),
    }
}

/// i32 values converted to f32.
pub fn cast_i32_to_f32(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.cast";
    if x.dtype != Dtype::I32 || o.dtype != Dtype::F32 {
        return Err(refuse(OP, format!("{:?} into {:?}", x.dtype, o.dtype)));
    }
    let (n, grid) = flat(OP, o)?;
    ctx.fire(
        Fire::at(POINTWISE, "elemwise_pointwise_cast_i32_to_f32").apply(grid),
        &[x.arg(), o.arg_mut(), n.arg()],
    )
}

/// f32 values truncated to i32.
pub fn cast_f32_to_i32(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.cast";
    if x.dtype != Dtype::F32 || o.dtype != Dtype::I32 {
        return Err(refuse(OP, format!("{:?} into {:?}", x.dtype, o.dtype)));
    }
    let (n, grid) = flat(OP, o)?;
    ctx.fire(
        Fire::at(POINTWISE, "elemwise_pointwise_cast_f32_to_i32").apply(grid),
        &[x.arg(), o.arg_mut(), n.arg()],
    )
}
