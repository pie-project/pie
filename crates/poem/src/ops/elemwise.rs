use super::*;
use poem_ir::Turn;

#[cfg(any(test, feature = "test-support"))]
pub use super::compat::elemwise::{
    ModulateForm, copy, gated_residual_add, hc_collapse, hc_expand, hc_fold, hc_gates, hc_project,
    hc_rmsnorm_f32, layernorm_no_scale, modulate, residual_add, rmsnorm, rmsnorm_no_scale,
    rmsnorm_per_head, rmsnorm_per_head_plus_one, sinusoid,
};
pub use poem_ir::ops::elemwise::Yarn;

pub use crate::rope::RopeScaling;

use crate::Recorder;

fn binary_as(x: &Value, y: &Value, op: poem_ir::BinaryOp, dtype: Dtype) -> Value {
    let r = x.rec();
    let mut ty = broadcast_ty(x, y, op);
    if let Ty::Tensor { dtype: dt, .. } = &mut ty {
        *dt = dtype;
    }
    let z = r.fresh(ty);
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

pub fn mul_scalar(s: f32, x: &Value) -> Value {
    let k = fill(x, s);
    binary_as(x, &k, poem_ir::BinaryOp::Mul, x.dtype())
}

pub fn silu_scaled(s: f32, x: &Value) -> Value {
    let k = fill(x, s);
    let scaled = binary_as(x, &k, poem_ir::BinaryOp::Mul, x.dtype());
    unary(&scaled, poem_ir::UnaryOp::Silu)
}

pub fn scale(s: &Weight, x: &Value) -> Value {
    let sw = x.rec().weight_value(s);
    binary_as(x, &sw, poem_ir::BinaryOp::Mul, x.dtype())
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
            form,
            rotary_dim,
            sections,
        } => {
            assert!(
                form != MropeForm::Blocked || 2 * sections.iter().sum::<u32>() == rotary_dim,
                "a blocked turn's sections {sections:?} tile the pairs of its {rotary_dim} columns"
            );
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
    unary(x, poem_ir::UnaryOp::Silu)
}

pub fn gelu(x: &Value, tanh: bool) -> Value {
    unary(x, poem_ir::UnaryOp::Gelu { tanh })
}

pub fn tanh(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Tanh)
}

pub fn sqrt(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Sqrt)
}

/// Why a row `n` wide and one `w` wide do not meet, and the word that says
/// how they would.
fn apart(n: &u64, w: &u64, op: poem_ir::BinaryOp, word: &str) -> String {
    let said = if *n > 0 && w.is_multiple_of(*n) {
        format!(": say how it is read, `{word}({})`", w / n)
    } else {
        String::new()
    };
    format!("cannot broadcast widths {n} and {w} for {op:?}{said}")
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
    // A number beside a tensor retypes nothing: `x - 1.0` lands at `x`'s
    // dtype, computing with the number unrounded, as torch's scalar operand
    // in its f32 opmath.
    let r = x.rec();
    let dtype = if op.is_cmp() {
        Dtype::F32
    } else if r.is_number(y.id()) && !r.is_number(x.id()) {
        *dx
    } else if r.is_number(x.id()) && !r.is_number(y.id()) {
        *dy
    } else if *dx == Dtype::F32 || *dy == Dtype::F32 {
        Dtype::F32
    } else {
        assert_eq!(dx, dy, "a {op:?}'s non-f32 operands share a dtype");
        *dx
    };
    // (a fusion pattern's widths stand for any, and are read as its ops are)
    let loose = r.is_pattern();
    let divides = |n: &u64, w: &u64| *n > 0 && w.is_multiple_of(*n);
    let shape = match (sx.as_slice(), sy.as_slice()) {
        // Exact match
        (a, b) if a == b => a.to_vec(),
        // [rows, W] with [rows, W] or [rows, 1]
        ([rx, Dim::Const(wx)], [ry, Dim::Const(wy)]) if rx == ry => {
            if *wx == *wy || *wy == 1 || (loose && divides(wy, wx)) {
                vec![*rx, Dim::Const(*wx)]
            } else if *wx == 1 || (loose && divides(wx, wy)) {
                vec![*rx, Dim::Const(*wy)]
            } else {
                panic!("{}", apart(wx.min(wy), wx.max(wy), op, "spread"));
            }
        }
        // MoE routed rows `[TokensTimes(k), W]` scaled by route weights `[Tokens, k]`.
        ([Dim::TokensTimes(k), Dim::Const(wx)], [Dim::Tokens, Dim::Const(k2)])
            if *k2 == u64::from(*k) =>
        {
            vec![Dim::TokensTimes(*k), Dim::Const(*wx)]
        }
        // Token rows beside the rows read out, where they are the same rows:
        // the first operand's are kept.
        (
            [rx @ (Dim::Tokens | Dim::Readouts), Dim::Const(wx)],
            [Dim::Tokens | Dim::Readouts, Dim::Const(wy)],
        ) if wx == wy && super::rows::read_whole(x, y) => {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [rows]
        ([rx, Dim::Const(wx)], [ry]) | ([ry], [rx, Dim::Const(wx)])
            if rx == ry
                || (matches!((rx, ry), (Dim::Readouts, Dim::Tokens))
                    && super::rows::read_whole(x, y)) =>
        {
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [W] or [1] weight row (also [rows, 1] with [W] -> [rows, W])
        ([rx, Dim::Const(1)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(1)]) => {
            vec![*rx, Dim::Const(*wy)]
        }
        ([rx, Dim::Const(wx)], [Dim::Const(wy)]) | ([Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || divides(wy, wx) =>
        {
            assert!(
                *wy == *wx || *wy == 1 || loose,
                "{}",
                apart(wy, wx, op, "tiled")
            );
            vec![*rx, Dim::Const(*wx)]
        }
        // [rows, W] with [1, W] or [1, 1] or [G, D] (G * D == W) weight row
        ([rx, Dim::Const(wx)], [Dim::Const(1), Dim::Const(wy)])
        | ([Dim::Const(1), Dim::Const(wy)], [rx, Dim::Const(wx)])
            if *wy == *wx || *wy == 1 || divides(wy, wx) =>
        {
            assert!(
                *wy == *wx || *wy == 1 || loose,
                "{}",
                apart(wy, wx, op, "tiled")
            );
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

/// Refuses a row read wider than it is (`spread`, `tiled`) but beside one of
/// `operands` that is as wide: what lands is as wide as the widest of them is
/// computed, not as one is said to be read.
fn read_beside(operands: &[&Value]) {
    // (a token's one number, `[rows]`, is one column)
    let columns = |v: &Value| match v.ty() {
        Ty::Tensor { shape, .. } if matches!(shape.last(), Some(Dim::Const(_))) => v.width(),
        _ => 1,
    };
    for wide in operands.iter().filter(|v| v.widened_from().is_some()) {
        let as_it_is = |v: &&Value| v.widened_from().is_none() && columns(v) == columns(wide);
        assert!(
            operands.iter().copied().any(|v| as_it_is(&v)),
            "a row read as {} columns, by `spread` or `tiled`, lies beside none of {}: {:?}",
            columns(wide),
            columns(wide),
            operands.iter().map(|v| columns(v)).collect::<Vec<_>>()
        );
    }
}

fn binary(x: &Value, y: &Value, op: poem_ir::BinaryOp) -> Value {
    let (x, y) = &super::rows::beside(x, y);
    read_beside(&[x, y]);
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

/// Elementwise multiplication of `[rows, dim]` activation `x` by a 1D `[dim]`
/// per-request adapter bank (`Def::Bank`), lowered as `Gather::Rows` indexed
/// by the trace's implicit `RuntimeInput::AdapterRoutes` followed by `Mul`.
pub fn adapter_scale(x: &Value, bank: &AdapterWeight) -> Value {
    // (a page an expert holds its one row)
    let (width, paged) = match bank.shape[..] {
        [width] => (width, false),
        [_, 1, width] => (width, true),
        _ => panic!(
            "`{}` is {:?}; `ops.elemwise.mul` reads a 1D `[dim]` adapter scale bank",
            bank.name, bank.shape,
        ),
    };
    assert_eq!(
        width,
        x.width(),
        "`{}` scales {width}-wide rows and the input is {}-wide",
        bank.name,
        x.width(),
    );
    let r = x.rec();
    let (routes, rows) = if paged {
        let (pages, top_k) = super::linear::pages_of(bank);
        let rows = super::linear::routed_rows(pages.rows(), top_k);
        (pages, rows)
    } else {
        (r.adapter_routes_for(x), x.rows())
    };
    let gathered = r.fresh(tensor(rows, width, bank.dtype));
    r.push(
        Gather::Rows {
            x: r.adapter_bank(bank),
            rows: routes.id(),
            y: gathered.id(),
        },
        &[&routes],
    );
    let scale = if bank.dtype == x.dtype() {
        gathered
    } else {
        cast(&gathered, x.dtype())
    };
    binary(x, &scale, poem_ir::BinaryOp::Mul)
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

pub fn atan(x: &Value) -> Value {
    unary(x, poem_ir::UnaryOp::Atan)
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
    let (when_true, when_false) = &super::rows::beside(when_true, when_false);
    let (cond, when_true) = &super::rows::beside(cond, when_true);
    let (cond, when_false) = &super::rows::beside(cond, when_false);
    read_beside(&[cond, when_true, when_false]);
    let ab_ty = broadcast_ty(when_true, when_false, poem_ir::BinaryOp::Add);
    // (the condition is read beside them as an operand is)
    broadcast_ty(when_true, cond, poem_ir::BinaryOp::Gt);
    broadcast_ty(when_false, cond, poem_ir::BinaryOp::Gt);
    let out_ty = match (&ab_ty, cond.ty()) {
        (Ty::Tensor { shape: sab, dtype }, Ty::Tensor { shape: sc, .. }) => {
            let shape = match (sab.as_slice(), sc.as_slice()) {
                ([ra, Dim::Const(wa)], [rc, Dim::Const(wc)]) if ra == rc && *wa == 1 && *wc > 1 => {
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

/// A number beside `like` in an arithmetic op: [`fill`]'s `[rows(like), 1]`
/// column, except beside a one-dim constant row (a channel's weight, `[C]`),
/// where it keeps that row's shape. Beside `[C]` a `[C, 1]` column would
/// make `w + 1e-9` a column of `C` rows, read by a `[rows, C]` plane row
/// for row, past its `C` values, not channel for channel.
pub(crate) fn scalar_beside(like: &Value, value: f32) -> Value {
    let Ty::Tensor { shape, .. } = like.ty() else {
        panic!("a number goes beside a tensor");
    };
    let [Dim::Const(_)] = shape.as_slice() else {
        let y = fill(like, value);
        like.rec().mark_number(y.id());
        return y;
    };
    let r = like.rec();
    let y = r.fresh(Ty::Tensor {
        shape: shape.clone(),
        dtype: Dtype::F32,
    });
    r.push(
        Elemwise::Fill {
            like: like.id(),
            width: 1,
            value,
            y: y.id(),
        },
        &[like],
    );
    r.mark_number(y.id());
    y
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
    assert!(
        x.rows() == at.rows()
            || matches!((x.rows(), at.rows()), (Dim::Tokens, Dim::Readouts))
            || matches!((x.rows(), at.rows()), (Dim::Readouts, Dim::Tokens))
                && super::rows::read_whole(x, at),
        "peer rows match: {:?} vs {:?}",
        x.rows(),
        at.rows(),
    );
    let y = r.fresh(tensor(at.rows(), at.width(), x.dtype()));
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
    if form == RopeForm::InterleavedTiled {
        assert!(
            dims[..axes].iter().all(|d| *d >= 2 && d.is_multiple_of(2)),
            "an interleaved_tiled rope tiles each axis's angles over an even block of at least \
             2 channels, not {dims:?}"
        );
    }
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

pub fn add_bias(bias: &Weight, out: &Value) -> Value {
    let xf = cast(out, Dtype::F32);
    let b = weight_val(&xf, bias);
    let sum = add(&xf, &b);
    cast(&sum, out.dtype())
}

pub fn hadamard(x: &Value, block: u32, signs: Option<&Value>) -> Value {
    assert!(
        block.is_power_of_two() && (64..=1024).contains(&block),
        "a Hadamard block of {block} is not a power of two in [64, 1024]"
    );
    let w = u32::try_from(x.width()).expect("row width fits u32");
    assert!(
        w.is_multiple_of(block),
        "row width {w} is not a multiple of Hadamard block {block}"
    );
    let mut cur = cast(x, Dtype::F32);
    if let Some(s) = signs {
        assert_eq!(
            s.dtype(),
            x.dtype(),
            "the sign diagonal is {:?} and the activation is {:?}",
            s.dtype(),
            x.dtype()
        );
        let sw = u32::try_from(s.width()).expect("sign width fits u32");
        assert!(
            sw.is_multiple_of(block) && w.is_multiple_of(sw),
            "sign width {sw} must be a multiple of block {block} dividing row width {w}"
        );
        cur = mul(&cur, s);
    }
    // Spelled op for op as `models/lib/elemwise.poem`'s `hadamard`, the
    // trace the backends' `fused.hadamard` cover is written against: each
    // scalar a fill of its own beside the value it meets. A spelling that
    // shares them lowers to the ~13 elementwise launches a butterfly stage
    // is, every turn, instead of the one FWHT kernel.
    let cols = iota(x, w);
    let stages = block.trailing_zeros();
    for stage in 0..stages {
        let half = (1u32 << stage) as f32;
        let in_stride = mod_(&cols, &fill(&cols, 2.0 * half));
        let upper = ge(&in_stride, &fill(&in_stride, half));
        let below = sub(&cols, &fill(&cols, half));
        let above = add(&cols, &fill(&cols, half));
        let pv = peer(&cur, &select(&upper, &below, &above));
        cur = select(&upper, &sub(&pv, &cur), &add(&cur, &pv));
    }
    let inv = fill(&cur, 1.0 / (block as f32).sqrt());
    cast(&mul(&cur, &inv), x.dtype())
}

pub fn hadamard_plain(x: &Value, block: u32) -> Value {
    hadamard(x, block, None)
}

pub fn hadamard_signed(x: &Value, block: u32, signs: &Weight) -> Value {
    let sv = weight_val(x, signs);
    hadamard(x, block, Some(&sv))
}

/// `S·H·x`: the plain blockwise Hadamard (the one FWHT kernel every backend
/// covers), then the sign diagonal, which is as wide as the row.
pub fn hadamard_signed_after(x: &Value, block: u32, signs: &Weight) -> Value {
    let turned = hadamard(x, block, None);
    let sv = weight_val(&turned, signs);
    assert_eq!(
        sv.dtype(),
        turned.dtype(),
        "the sign diagonal is {:?} and the activation is {:?}",
        sv.dtype(),
        turned.dtype()
    );
    assert_eq!(
        sv.width(),
        turned.width(),
        "signs after a Hadamard multiply the whole row, one a column"
    );
    mul(&turned, &sv)
}
