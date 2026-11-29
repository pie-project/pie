use super::*;
use poem_ir::Turn;

pub use super::compat::elemwise::{
    ModulateForm, add_bias, copy, gated_residual_add, hadamard, hadamard_plain, hadamard_signed,
    hc_collapse, hc_expand, hc_fold, hc_gates, hc_project, hc_rmsnorm_f32, layernorm_no_scale,
    modulate, residual_add, rmsnorm, rmsnorm_no_scale, rmsnorm_per_head, rmsnorm_per_head_plus_one,
};
pub use poem_ir::ops::elemwise::Yarn;

pub use crate::rope::RopeScaling;

use crate::Recorder;

pub fn mul_scalar(s: f32, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            scale: Some(s),
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            act: poem_ir::ActFn::Identity,
        },
        &[x],
    );
    x_out
}

pub fn silu_scaled(s: f32, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            scale: Some(s),
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            act: poem_ir::ActFn::Silu,
        },
        &[x],
    );
    x_out
}

pub fn scale(s: &Weight, x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            s: Some(r.weight(s)),
            x: x.id(),
            x_out: x_out.id(),
            scale: None,
            act: poem_ir::ActFn::Identity,
        },
        &[x],
    );
    x_out
}

/// `q`'s heads, and `k`'s where given, turned by their `positions` as
/// `turn` says. `scaling`, if any, turns each pair at its own frequency (a
/// checkpoint's `rope_scaling`), for a turn that reads `theta`'s own: a whole
/// or partial turn, or an interleaved M-RoPE's.
pub fn rope(
    q: &Value,
    positions: &Value,
    head_dim: u32,
    theta: f32,
    turn: Turn,
    k: Option<&Value>,
    scaling: Option<RopeScaling>,
) -> (Value, Option<Value>) {
    let (pairs, span) = match turn {
        Turn::Full { .. } => (head_dim / 2, head_dim / 2),
        Turn::Partial { rotary_dim, span } => (rotary_dim / 2, span),
        Turn::Mrope {
            form, rotary_dim, ..
        } => {
            assert!(
                scaling.is_none() || form == MropeForm::Interleaved,
                "a {form:?} M-RoPE turns a still's grid, which no rope scaling stretches"
            );
            (rotary_dim / 2, rotary_dim / 2)
        }
        Turn::Last { .. } | Turn::Yarn { .. } => {
            assert!(
                scaling.is_none(),
                "a {turn:?} turn states its own frequencies; no rope scaling stretches them"
            );
            (0, 0)
        }
    };
    let freqs = scaling.map(|s| {
        s.freqs(theta, pairs, span)
            .unwrap_or_else(|why| panic!("{why}"))
    });
    let r = q.rec();
    let q_out = r.fresh(q.ty().clone());
    let k_out = k.map(|k| r.fresh(k.ty().clone()));
    let mut ins = vec![q];
    ins.extend(k);
    ins.push(positions);
    r.push(
        Elemwise::Rope {
            q: q.id(),
            k: k.map(Value::id),
            positions: positions.id(),
            head_dim,
            theta,
            turn,
            freqs,
            q_out: q_out.id(),
            k_out: k_out.as_ref().map(Value::id),
        },
        &ins,
    );
    (q_out, k_out)
}

pub fn sinusoid(t: &Value, dim: u32, max_period: f32, flip_sin_cos: bool, scale: f32) -> Value {
    let r = t.rec();
    assert_eq!(t.width(), 1, "a timestep is one scalar per row");
    assert_eq!(t.dtype(), Dtype::F32, "timesteps are fp32");
    assert!(
        dim > 0 && dim.is_multiple_of(2),
        "a sinusoid of {dim} has no equal halves"
    );
    let y = r.fresh(tensor(t.rows(), dim, Dtype::F32));
    r.push(
        Elemwise::Sinusoid {
            t: t.id(),
            dim,
            max_period,
            flip_sin_cos,
            scale,
            y: y.id(),
        },
        &[t],
    );
    y
}

pub fn relative_bucket_bias(
    r: &Recorder,
    embedding: &Weight,
    max_len: u32,
    num_buckets: u32,
    max_distance: f32,
    bidirectional: bool,
) -> Value {
    assert!(
        embedding.shape.len() == 2 && embedding.shape[0] == u64::from(num_buckets),
        "`{}` is {:?}; a bucket embedding is `[num_buckets = {num_buckets}, heads]`",
        embedding.name,
        embedding.shape
    );
    assert!(
        matches!(embedding.dtype, Dtype::Bf16 | Dtype::F32),
        "`{}` is {:?}; the table reads a bf16 or f32 embedding",
        embedding.name,
        embedding.dtype
    );
    let directional = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    let max_exact = directional / 2;
    assert!(max_exact > 0, "{num_buckets} buckets leave no exact band");
    assert!(
        max_distance > max_exact as f32,
        "max_distance {max_distance} is at or below max_exact {max_exact}"
    );
    assert!(max_len > 0, "a table over no positions has no width");
    let heads = embedding.shape[1];
    let y = r.fresh(Ty::Tensor {
        shape: vec![Dim::Const(heads), Dim::Const(2 * u64::from(max_len) - 1)],
        dtype: Dtype::F32,
    });
    r.push(
        Elemwise::RelativeBucketBias {
            embedding: r.weight(embedding),
            max_len,
            num_buckets,
            max_distance,
            bidirectional,
            y: y.id(),
        },
        &[],
    );
    y
}

pub fn silu(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Silu,
        },
        &[x],
    );
    x_out
}

pub fn gelu(x: &Value, tanh: bool) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Gelu { tanh },
        },
        &[x],
    );
    x_out
}

pub fn tanh(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Tanh,
        },
        &[x],
    );
    x_out
}

pub fn sqrt(x: &Value) -> Value {
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Act {
            x: x.id(),
            x_out: x_out.id(),
            s: None,
            scale: None,
            act: poem_ir::ActFn::Sqrt,
        },
        &[x],
    );
    x_out
}

fn broadcast_ty(x: &Value, y: &Value, op: poem_ir::BinaryOp) -> Ty {
    if let Some(mut ty) = voxel_meet(x, y) {
        if op.is_cmp()
            && let Ty::Tensor { dtype, .. } = &mut ty
        {
            *dtype = Dtype::F32;
        }
        return ty;
    }
    let (
        Ty::Tensor {
            shape: sx,
            dtype: dx,
        },
        Ty::Tensor {
            shape: sy,
            dtype: dy,
        },
    ) = (x.ty(), y.ty())
    else {
        panic!("a {op:?}'s operands must be tensors");
    };
    let dtype = if op.is_cmp() || *dx == Dtype::F32 || *dy == Dtype::F32 {
        Dtype::F32
    } else {
        assert_eq!(dx, dy, "a {op:?}'s non-f32 operands share a dtype");
        *dx
    };
    let shape = match (sx.as_slice(), sy.as_slice()) {
        // Exact match
        (a, b) if a == b => a.to_vec(),
        // [rows, W] with [rows, G] (G == 1 or W % G == 0)
        ([rx, Dim::Const(wx)], [ry, Dim::Const(wy)]) if rx == ry => {
            if *wx == *wy || *wy == 1 || (*wy > 0 && wx % wy == 0) {
                vec![*rx, Dim::Const(*wx)]
            } else if *wx == 1 || (*wx > 0 && wy % wx == 0) {
                vec![*rx, Dim::Const(*wy)]
            } else {
                panic!("cannot broadcast widths {wx} and {wy} for {op:?}");
            }
        }
        // MoE routed rows `[TokensTimes(k), W]` scaled by route weights `[Tokens, k]`.
        ([Dim::TokensTimes(k), Dim::Const(wx)], [Dim::Tokens, Dim::Const(k2)])
            if *k2 == u64::from(*k) =>
        {
            vec![Dim::TokensTimes(*k), Dim::Const(*wx)]
        }
        // MTP readout-rowed / token-rowed residual add: keeps the first operand's rows (y).
        ([rx @ (Dim::Tokens | Dim::Readouts), Dim::Const(wx)], [Dim::Tokens | Dim::Readouts, Dim::Const(wy)])
            if wx == wy =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [rows] (also [Readouts, W] with [Tokens] positions)
        ([rx, Dim::Const(wx)], [ry]) | ([ry], [rx, Dim::Const(wx)])
            if rx == ry || matches!((rx, ry), (Dim::Readouts, Dim::Tokens)) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [W] or [1] weight row (also [rows, 1] with [W] -> [rows, W])
        ([rx, Dim::Const(1)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(1)]) => {
            vec![*rx, Dim::Const(*wy)]
        }
        ([rx, Dim::Const(wx)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || (*wy > 0 && wx % wy == 0) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [1, W] or [1, 1] or [G, D] (G * D == W) weight row
        ([rx, Dim::Const(wx)], [Dim::Const(1), Dim::Const(wy)])
        | ([Dim::Const(1), Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || (*wy > 0 && wx % wy == 0) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        ([rx, Dim::Const(wx)], [Dim::Const(g), Dim::Const(d)])
        | ([Dim::Const(g), Dim::Const(d)], [rx, Dim::Const(wx)])
            if g.checked_mul(*d) == Some(*wx) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows] with [1] weight scalar
        ([rx], [Dim::Const(1)]) | ([Dim::Const(1)], [rx]) => vec![*rx],
        _ => panic!(
            "cannot broadcast shapes {:?} and {:?} for {op:?}",
            x.ty(),
            y.ty()
        ),
    };
    Ty::Tensor { shape, dtype }
}

fn binary(x: &Value, y: &Value, op: poem_ir::BinaryOp) -> Value {
    let r = x.rec();
    let z = r.fresh(broadcast_ty(x, y, op));
    r.push(
        Elemwise::Binary {
            x: x.id(),
            y: y.id(),
            z: z.id(),
            op,
        },
        &[x, y],
    );
    z
}

/// Two voxel operands over one grid hold the same rows, so the tighter of
/// their two row bounds holds for both.
fn voxel_meet(x: &Value, y: &Value) -> Option<Ty> {
    let (Ty::Tensor { shape: a, dtype }, Ty::Tensor { shape: b, .. }) = (x.ty(), y.ty()) else {
        return None;
    };
    let ((an, ad), (bn, bd)) = (a.first()?.voxel_scale()?, b.first()?.voxel_scale()?);
    if a[1..] != b[1..] || x.dtype() != y.dtype() {
        return None;
    }
    let rows = if u64::from(an) * u64::from(bd) <= u64::from(bn) * u64::from(ad) {
        a[0]
    } else {
        b[0]
    };
    let mut shape = a.clone();
    shape[0] = rows;
    Some(Ty::Tensor {
        shape,
        dtype: *dtype,
    })
}

pub fn mul(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Mul)
}

pub fn add(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Add)
}

pub fn div(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Div)
}

/// `x - y·floor(x / y)`, element by element: floored, as Python's `%`.
pub fn mod_(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Mod)
}

pub fn sub(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Sub)
}

pub fn max(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Max)
}

pub fn min(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Min)
}

pub fn pow(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Pow)
}

pub fn gt(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Gt)
}

pub fn ge(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Ge)
}

pub fn eq(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Eq)
}

pub fn ne(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Ne)
}

pub fn lt(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Lt)
}

pub fn le(x: &Value, y: &Value) -> Value {
    binary(x, y, poem_ir::BinaryOp::Le)
}

/// Lift a declared weight into a broadcastable [`Value`] (no IR node emitted).
pub fn weight_val(like: &Value, w: &Weight) -> Value {
    like.rec().weight_value(w)
}

/// Out-of-place elementwise unary operation.
pub fn unary(x: &Value, op: poem_ir::UnaryOp) -> Value {
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Elemwise::Unary {
            x: x.id(),
            op,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn exp(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Exp)
}

pub fn log(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Log)
}

pub fn recip(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Recip)
}

pub fn sin(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sin)
}

pub fn cos(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Cos)
}

pub fn rsqrt(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Rsqrt)
}

pub fn erf(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Erf)
}

pub fn floor(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Floor)
}

pub fn neg(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Neg)
}

pub fn abs(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Abs)
}

pub fn sign(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sign)
}

pub fn sigmoid(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sigmoid)
}

pub fn unary_silu(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Silu)
}

pub fn unary_gelu(x: &Value, tanh: bool) -> Value {
    unary(x, poem_ir::UnaryOp::Gelu { tanh })
}

pub fn unary_sqrt(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sqrt)
}

pub fn fill_any(like: &Value) -> Value {
    fill(like, f32::from_bits(crate::pattern::Attr::ANY_F32))
}

/// `cond != 0 ? when_true : when_false`, element by element (supports broadcasting).
pub fn select(cond: &Value, when_true: &Value, when_false: &Value) -> Value {
    let r = when_true.rec();
    let ab_ty = broadcast_ty(when_true, when_false, poem_ir::BinaryOp::Add);
    let out_ty = match (&ab_ty, cond.ty()) {
        (
            Ty::Tensor {
                shape: sab,
                dtype,
            },
            Ty::Tensor { shape: sc, .. },
        ) => {
            let shape = match (sab.as_slice(), sc.as_slice()) {
                ([ra, Dim::Const(wa)], [rc, Dim::Const(wc)])
                    if ra == rc && *wa == 1 && *wc > 1 =>
                {
                    vec![*ra, Dim::Const(*wc)]
                }
                _ => sab.clone(),
            };
            Ty::Tensor {
                shape,
                dtype: *dtype,
            }
        }
        _ => ab_ty,
    };
    let y = r.fresh(out_ty);
    r.push(
        Elemwise::Select {
            cond: cond.id(),
            a: when_true.id(),
            b: when_false.id(),
            y: y.id(),
        },
        &[cond, when_true, when_false],
    );
    y
}

/// Constant scalar `value` as `[rows(like), 1]` f32 (broadcasts across any width).
pub fn fill(like: &Value, value: f32) -> Value {
    fill_width(like, 1, value)
}

/// Constant scalar `value` as `[rows(like), width]` f32.
pub fn fill_width(like: &Value, width: u32, value: f32) -> Value {
    let r = like.rec();
    let y = r.fresh(tensor(like.rows(), u64::from(width), Dtype::F32));
    r.push(
        Elemwise::Fill {
            like: like.id(),
            width,
            value,
            y: y.id(),
        },
        &[like],
    );
    y
}

/// Convert `x` to `dtype` (a real copy when `dtype == x.dtype()`).
pub fn cast(x: &Value, dtype: Dtype) -> Value {
    let r = x.rec();
    let ty = match x.ty() {
        Ty::Tensor { shape, .. } => Ty::Tensor {
            shape: shape.clone(),
            dtype,
        },
        other => panic!("cast expects a tensor, got {other:?}"),
    };
    let y = r.fresh(ty);
    r.push(
        Elemwise::Cast {
            x: x.id(),
            y: y.id(),
        },
        &[x],
    );
    y
}

/// Reduce `x` along `axis` in f32.
pub fn reduce(x: &Value, op: poem_ir::ReduceOp, axis: poem_ir::ReduceAxis) -> Value {
    let r = x.rec();
    let out_width = match axis {
        poem_ir::ReduceAxis::Row => 1,
        poem_ir::ReduceAxis::Head(d) => {
            if r.is_pattern() && !x.width().is_multiple_of(u64::from(d.max(1))) {
                1
            } else {
                assert!(
                    d > 0 && x.width().is_multiple_of(u64::from(d)),
                    "reduce Head({d}) does not divide width {}",
                    x.width()
                );
                x.width() / u64::from(d)
            }
        }
        poem_ir::ReduceAxis::Stride(s) => {
            if r.is_pattern() && !x.width().is_multiple_of(u64::from(s.max(1))) {
                1
            } else {
                assert!(
                    s > 0 && x.width().is_multiple_of(u64::from(s)),
                    "reduce Stride({s}) does not divide width {}",
                    x.width()
                );
                u64::from(s)
            }
        }
    };
    let y = r.fresh(tensor(x.rows(), out_width, Dtype::F32));
    r.push(
        Elemwise::Reduce {
            x: x.id(),
            op,
            axis,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn reduce_sum(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Sum, axis)
}

pub fn reduce_max(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Max, axis)
}

pub fn reduce_min(x: &Value, axis: poem_ir::ReduceAxis) -> Value {
    reduce(x, poem_ir::ReduceOp::Min, axis)
}

pub fn reduce_sum_row(x: &Value) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_max_row(x: &Value) -> Value {
    reduce_max(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_min_row(x: &Value) -> Value {
    reduce_min(x, poem_ir::ReduceAxis::Row)
}

pub fn reduce_sum_head(x: &Value, head_dim: u32) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Head(head_dim))
}

pub fn reduce_max_head(x: &Value, head_dim: u32) -> Value {
    reduce_max(x, poem_ir::ReduceAxis::Head(head_dim))
}

pub fn reduce_sum_stride(x: &Value, stride: u32) -> Value {
    reduce_sum(x, poem_ir::ReduceAxis::Stride(stride))
}

/// Column index `0..width` as f32 (`[rows(like), width]`).
pub fn iota(like: &Value, width: u32) -> Value {
    let r = like.rec();
    let y = r.fresh(tensor(like.rows(), u64::from(width), Dtype::F32));
    r.push(
        Elemwise::Iota {
            like: like.id(),
            width,
            y: y.id(),
        },
        &[like],
    );
    y
}

/// In-row gather: `y[r, c] = x[r, u32(at[r, c])]`.
pub fn peer(x: &Value, at: &Value) -> Value {
    let r = x.rec();
    assert_eq!(x.rows(), at.rows(), "peer rows match");
    let y = r.fresh(tensor(x.rows(), at.width(), x.dtype()));
    r.push(
        Elemwise::Peer {
            x: x.id(),
            at: at.id(),
            y: y.id(),
        },
        &[x, at],
    );
    y
}

/// Floor atom: unpack `bits`-wide packed lanes (`1`, `2`, `4`, or `8`) from
/// each `U8`/`U32` word of `x` into `F32` lanes (sign-extended when `signed`).
pub fn bit_unpack(x: &Value, bits: u32, signed: bool) -> Value {
    assert!(
        matches!(bits, 1 | 2 | 4 | 8),
        "`elemwise.bit_unpack` supports 1, 2, 4, or 8 bits, got {bits}"
    );
    let word_bits: u64 = match x.dtype() {
        Dtype::U8 => 8,
        Dtype::U32 => 32,
        other => panic!("`elemwise.bit_unpack` expects U8 or U32 packed words, got {other:?}"),
    };
    let lanes = word_bits / u64::from(bits);
    let r = x.rec();
    let y = r.fresh(tensor(x.rows(), x.width() * lanes, Dtype::F32));
    r.push(
        Elemwise::BitUnpack {
            x: x.id(),
            bits: bits as u8,
            signed,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn rope_axes(
    x: &Value,
    positions: &Value,
    dims: [u32; 4],
    thetas: [f32; 4],
    form: RopeForm,
    rotary_dim: u32,
    head_dim: u32,
) -> Value {
    let r = x.rec();
    let axes = dims.iter().take_while(|d| **d > 0).count();
    assert!(axes > 0, "a rope turns at least one axis");
    assert!(
        dims[axes..].iter().all(|d| *d == 0),
        "the axes of {dims:?} are stated first, the zeros last"
    );
    assert_eq!(
        positions.width(),
        axes as u64,
        "{axes} axes of dims want {axes} position columns, not {}",
        positions.width()
    );
    assert_eq!(
        positions.rows(),
        x.rows(),
        "positions are over the rows they turn"
    );
    assert_eq!(positions.dtype(), Dtype::F32, "axis positions are fp32");
    assert!(
        rotary_dim <= head_dim
            && rotary_dim.is_multiple_of(2)
            && dims.iter().all(|d| d.is_multiple_of(2)),
        "rotary_dim {rotary_dim} within head_dim {head_dim}, every axis an even count"
    );
    assert!(
        x.width().is_multiple_of(u64::from(head_dim)),
        "x is {} wide, not a whole number of {head_dim}-wide heads",
        x.width()
    );
    if form == RopeForm::SplitLadder {
        assert_eq!(
            rotary_dim, head_dim,
            "the ladder pairs (i, i + head_dim/2), so it turns the whole head"
        );
        let span: u64 = dims.iter().map(|d| u64::from(*d)).sum();
        assert!(
            span <= x.width() && (x.width() - span).is_multiple_of(2),
            "the ladder's {span} channels leave no whole pad in a {}-wide row",
            x.width()
        );
        assert!(
            dims[..axes].iter().all(|d| *d == dims[0]),
            "one ladder hands its axes out round-robin, so {dims:?} must be flat"
        );
    } else {
        assert_eq!(
            dims.iter().sum::<u32>(),
            rotary_dim,
            "the axes of {dims:?} do not sum to rotary_dim {rotary_dim}"
        );
    }
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Elemwise::RopeAxes {
            x: x.id(),
            positions: positions.id(),
            dims,
            thetas,
            form,
            rotary_dim,
            head_dim,
            x_out: x_out.id(),
        },
        &[x, positions],
    );
    x_out
}
