#![allow(clippy::too_many_arguments)]

use dtype::Dtype;

use crate::lower::stablehlo::check::expect;
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Elem, Fold, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand};

fn nonzero(op: &'static str, what: &str, v: u32) -> Result<u32, Error> {
    if v == 0 {
        return Err(refuse(op, format!("`{what}` is zero")));
    }
    Ok(v)
}

/// `x / rms(x)` over each `axis`-wide run of an f32 `[rows, width]`; the mean
/// square is taken in f32, as the GPU kernels take it.
pub(crate) fn inv_rms_rows(
    f: &mut Func,
    op: &'static str,
    x: Val,
    axis: u32,
    eps: f32,
) -> Result<Val, Error> {
    let dims = f.dims(x).to_vec();
    let (rows, width) = (dims[0], dims[1]);
    let axis = i64::from(nonzero(op, "the normed axis", axis)?);
    if width % axis != 0 {
        return Err(refuse(
            op,
            format!("the {width}-wide row is not a whole number of {axis}-wide normed axes"),
        ));
    }
    let heads = width / axis;
    if tall(rows, heads, axis) {
        return Ok(inv_rms_tall(f, x, rows, heads, axis, eps)?);
    }
    let x3 = f.reshape(x, &[rows, heads, axis])?;
    let sq = f.mul(x3, x3)?;
    let sum = f.reduce(sq, &[2], Fold::Sum)?;
    rows_by_sums(f, x3, sum, eps)
}

/// The rows from which a per-head norm stays `[rows, width]`: a fire this
/// tall lays a `[rows, heads, axis]` f32 view of its rows out apart from
/// them, a copy there and one back a norm (v5e gemma-4-31B's 1792-row
/// fires: 0.36 ms each beside its 0.1 ms of arithmetic).
const TALL_ROWS: i64 = 1024;

/// Whether a per-head norm takes the tall form: 32 heads of 256 and wider
/// (gemma-4-31B's `q`). Fewer or narrower heads lay out cheaply enough that
/// the MXU's full-precision sums cost more (v5e gemma-4-E2B c256, 8 heads:
/// 7.44k -> 7.09k tok/s; Qwen3-0.6B's 128-wide heads: prompts 1% slower).
fn tall(rows: i64, heads: i64, axis: i64) -> bool {
    heads >= 32 && rows >= TALL_ROWS && axis >= 256
}

/// [`inv_rms_rows`] for a tall fire: each head's sum of squares through
/// the MXU against a 0/1 map of lanes to heads (`[width, heads]`, full
/// f32), so the rows never leave their layout; the inverse roots, a few a
/// row, broadcast back over the heads' lanes.
fn inv_rms_tall(
    f: &mut Func,
    x: Val,
    rows: i64,
    heads: i64,
    axis: i64,
    eps: f32,
) -> crate::lower::stablehlo::hlo::Built<Val> {
    let width = heads * axis;
    let lane = f.iota(Elem::I32, &[width, heads], 0);
    let head = f.iota(Elem::I32, &[width, heads], 1);
    let ax = f.const_i(Elem::I32, axis, &[width, heads]);
    let of = f.div(lane, ax)?;
    let mine = f.compare(crate::lower::stablehlo::hlo::Cmp::Eq, of, head)?;
    let one = f.const_f(Elem::F32, 1.0, &[width, heads]);
    let zero = f.const_f(Elem::F32, 0.0, &[width, heads]);
    let map = f.select(mine, one, zero)?;
    let sq = f.mul(x, x)?;
    let sum = f.dot_general(sq, map, &[], &[], &[1], &[0], Elem::F32)?;
    let mean = f.scale(sum, 1.0 / axis as f64)?;
    let mean = f.offset(mean, f64::from(eps))?;
    let inv = f.rsqrt(mean);
    let inv = f.broadcast(inv, &[rows, heads, axis], &[0, 1])?;
    let inv = f.reshape(inv, &[rows, width])?;
    f.mul(x, inv)
}

/// Rows a per-head norm kernel takes a step (`heads_kernel`).
pub(super) const KERNEL_ROWS: i64 = 256;

/// The least rows a fire's per-head norm takes the kernel from: a prompt's
/// fire; a batch's mixed fires (a few hundred rows) keep XLA's norm (v5e
/// gemma-4-31B c32: 1.98k -> 1.95k tok/s through the kernel).
pub(super) const KERNEL_FROM: i64 = 640;

/// The narrowest rows the kernel takes (8 heads of 256), or 8 heads of any
/// width (128-wide ones from 1024): narrower ones cost XLA little (v6e
/// gemma-4-26B-A4B's 8 kv heads of 256 through the kernel: pf256-512 42.6k
/// -> 45.0k tok/s; v5e Qwen3.5-0.8B c256 equal).
pub(super) const KERNEL_WIDTH: i64 = 2048;

/// `x`'s bf16 `[rows, width]` rows normed per `axis`-wide head by one Mosaic
/// kernel, a block of rows a step and each head in place, times `gain` (an
/// f32 `[axis]` row, none for a scale of one): the mean square and the
/// products in f32, the rows read and written once in bf16. XLA lays a
/// `[rows, heads, axis]` f32 view of them out and back (v5e gemma-4-31B's
/// 1792-row fires: q, k and v ~0.9 ms a sliding layer of copies, broadcasts
/// and sums; Qwen3-0.6B's 16 q and 8 k heads of 128, pf256-512: v6e 236k ->
/// 272k tok/s, v5e 106k -> 113k). `None` where it does not apply: heads
/// narrower than 128, rows narrower than `KERNEL_WIDTH` and 8 heads, fires
/// under `KERNEL_FROM` rows.
fn heads_kernel(
    f: &mut Func,
    x: Val,
    axis: i64,
    eps: f32,
    gain: Option<Val>,
) -> Result<Option<Val>, Error> {
    use crate::lower::stablehlo::mosaic::{Body, Grid, Kernel, Operand as Block, Sem, Window};
    let dims = f.dims(x).to_vec();
    let (rows, width) = (dims[0], dims[1]);
    if f.elem(x) != Elem::Bf16
        || rows < KERNEL_FROM
        || axis < 128
        || axis % 128 != 0
        || width % axis != 0
        || (width < KERNEL_WIDTH && width / axis < 8)
    {
        return Ok(None);
    }
    let heads = width / axis;
    // Two buffers of the rows in and out: 8 bytes a cell of a block; whole
    // blocks only (`rope::whole_rows`).
    let most = if width > 8192 {
        KERNEL_ROWS / 2
    } else {
        KERNEL_ROWS
    };
    let Some(r) = super::rope::whole_rows(rows, most) else {
        return Ok(None);
    };
    let nb = rows / r;
    let rowed = |w: i64| Block {
        array: vec![rows, w],
        elem: Elem::Bf16,
        block: vec![r, w],
        window: Window::Blocked,
        index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![g.ids[0], b.i32(0)])),
    };
    let mut ins = vec![rowed(width)];
    let mut operands = vec![x];
    if let Some(g) = gain {
        ins.push(Block {
            array: vec![1, axis],
            elem: Elem::F32,
            block: vec![1, axis],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, _: &Grid| {
                let z = b.i32(0);
                Ok(vec![z, z])
            }),
        });
        operands.push(f.reshape(g, &[1, axis])?);
    }
    let gained = gain.is_some();
    let k = Kernel {
        name: "norm_heads".into(),
        grid: vec![nb],
        semantics: vec![Sem::Parallel],
        prefetch: vec![],
        ins,
        outs: vec![rowed(width)],
        vmem_limit: Some(u64::try_from(8 * r * width + 16 * r * axis + (4 << 20)).unwrap_or(0)),
        scratch: vec![],
    };
    let c = k
        .build(|b, blk| {
            let i0 = b.index(0);
            let g = if gained {
                let g = b.vload_all(blk.ins[1])?;
                Some(b.broadcast(g, &[r, axis])?)
            } else {
                None
            };
            let inv_n = b.splat_f(&[r, 1], Elem::F32, 1.0 / axis as f64)?;
            let eps = b.splat_f(&[r, 1], Elem::F32, f64::from(eps))?;
            for h in 0..heads {
                let col = b.index(h * axis);
                let xh = b.vload(blk.ins[0], &[i0, col], &[r, axis])?;
                let xh = b.convert_f(xh, Elem::F32)?;
                let sq = b.mulf(xh, xh)?;
                let s = b.sum_lanes(sq)?;
                let m = b.mulf(s, inv_n)?;
                let m = b.addf(m, eps)?;
                let inv = b.rsqrt(m)?;
                let inv = b.broadcast(inv, &[r, axis])?;
                let mut y = b.mulf(xh, inv)?;
                if let Some(g) = g {
                    y = b.mulf(y, g)?;
                }
                let y = b.convert_f(y, Elem::Bf16)?;
                b.vstore(y, blk.outs[0], &[i0, col])?;
            }
            Ok(())
        })
        .map_err(Error::from)?;
    Ok(Some(c.call(f, &operands).map_err(Error::from)?[0]))
}

/// The least rows a gated norm takes its kernel from: a v6e Qwen3.5-0.8B
/// c256 through it from 640 rows lost 2.3%, and v5e Qwen3.8-27B mini8's
/// 2816-row prompt fires gain (pf32-512 23.9k -> 24.4k tok/s).
const GATED_FROM: i64 = 2304;

/// [`gated_rms`] by one Mosaic kernel: `x`'s `[rows, width]` rows (f32 or
/// bf16) normed per `axis`-wide head, times `gain` and the gate of `z`'s
/// bf16 rows, landed bf16, a block of rows a step. XLA lays an f32 `[rows,
/// heads, axis]` view of the rows out for the sums and back (v5e
/// Qwen3.8-27B's GDN output, 48 heads of 128, 2816-row fires: ~0.6 ms a
/// layer). `None` where it does not apply: from `GATED_FROM` rows in whole
/// blocks.
fn gated_kernel(
    f: &mut Func,
    x: Val,
    z: Val,
    gain: Option<Val>,
    axis: i64,
    eps: f32,
    sigmoid: bool,
) -> Result<Option<Val>, Error> {
    use crate::lower::stablehlo::mosaic::{Body, Grid, Kernel, Operand as Block, Sem, Window};
    let dims = f.dims(x).to_vec();
    let (rows, width) = (dims[0], dims[1]);
    let xe = f.elem(x);
    if !matches!(xe, Elem::F32 | Elem::Bf16)
        || f.elem(z) != Elem::Bf16
        || f.dims(z) != dims.as_slice()
        || rows < GATED_FROM
        || axis < 128
        || axis % 128 != 0
        || width % axis != 0
    {
        return Ok(None);
    }
    let heads = width / axis;
    // Two buffers of the rows in (x, z) and out: 16 bytes a cell of a block
    // for f32 rows; whole blocks only (`rope::whole_rows`).
    let most = if width > 4096 {
        KERNEL_ROWS / 2
    } else {
        KERNEL_ROWS
    };
    let Some(r) = super::rope::whole_rows(rows, most) else {
        return Ok(None);
    };
    let nb = rows / r;
    let rowed = |w: i64, elem: Elem| Block {
        array: vec![rows, w],
        elem,
        block: vec![r, w],
        window: Window::Blocked,
        index: Box::new(|b: &mut Body, g: &Grid| Ok(vec![g.ids[0], b.i32(0)])),
    };
    let mut ins = vec![rowed(width, xe), rowed(width, Elem::Bf16)];
    let mut operands = vec![x, z];
    if let Some(g) = gain {
        ins.push(Block {
            array: vec![1, axis],
            elem: Elem::F32,
            block: vec![1, axis],
            window: Window::Blocked,
            index: Box::new(|b: &mut Body, _: &Grid| {
                let z = b.i32(0);
                Ok(vec![z, z])
            }),
        });
        let g = f.convert(g, Elem::F32);
        operands.push(f.reshape(g, &[1, axis])?);
    }
    let gained = gain.is_some();
    let xb = i64::from(xe.bits()) / 8;
    let k = Kernel {
        name: "norm_gated".into(),
        grid: vec![nb],
        semantics: vec![Sem::Parallel],
        prefetch: vec![],
        ins,
        outs: vec![rowed(width, Elem::Bf16)],
        vmem_limit: Some(
            u64::try_from(2 * r * width * (xb + 4) + 32 * r * axis + (4 << 20)).unwrap_or(0),
        ),
        scratch: vec![],
    };
    let c = k
        .build(|b, blk| {
            let i0 = b.index(0);
            let g = if gained {
                let g = b.vload_all(blk.ins[2])?;
                Some(b.broadcast(g, &[r, axis])?)
            } else {
                None
            };
            let inv_n = b.splat_f(&[r, 1], Elem::F32, 1.0 / axis as f64)?;
            let eps = b.splat_f(&[r, 1], Elem::F32, f64::from(eps))?;
            let one = b.splat_f(&[r, axis], Elem::F32, 1.0)?;
            let zero = b.splat_f(&[r, axis], Elem::F32, 0.0)?;
            for h in 0..heads {
                let col = b.index(h * axis);
                let xh = b.vload(blk.ins[0], &[i0, col], &[r, axis])?;
                let xh = if xe == Elem::F32 {
                    xh
                } else {
                    b.convert_f(xh, Elem::F32)?
                };
                let sq = b.mulf(xh, xh)?;
                let s = b.sum_lanes(sq)?;
                let m = b.mulf(s, inv_n)?;
                let m = b.addf(m, eps)?;
                let inv = b.rsqrt(m)?;
                let inv = b.broadcast(inv, &[r, axis])?;
                let mut y = b.mulf(xh, inv)?;
                if let Some(g) = g {
                    y = b.mulf(y, g)?;
                }
                // σ(z) = 1 / (1 + e^-z); the gate is σ(z) or z·σ(z).
                let zh = b.vload(blk.ins[1], &[i0, col], &[r, axis])?;
                let zh = b.convert_f(zh, Elem::F32)?;
                let nz = b.subf(zero, zh)?;
                let e = b.exp(nz)?;
                let d = b.addf(one, e)?;
                let s = b.divf(one, d)?;
                let gate = if sigmoid { s } else { b.mulf(zh, s)? };
                let y = b.mulf(y, gate)?;
                let y = b.convert_f(y, Elem::Bf16)?;
                b.vstore(y, blk.outs[0], &[i0, col])?;
            }
            Ok(())
        })
        .map_err(Error::from)?;
    Ok(Some(c.call(f, &operands).map_err(Error::from)?[0]))
}

/// `x3 / rms` for `[rows, heads, axis]` under each head's f32 sum of squares
/// (`sum`, `[rows, heads]`), back as `[rows, width]`.
fn rows_by_sums(f: &mut Func, x3: Val, sum: Val, eps: f32) -> Result<Val, Error> {
    let (rows, heads, axis) = (f.dims(x3)[0], f.dims(x3)[1], f.dims(x3)[2]);
    let mean = f.scale(sum, 1.0 / axis as f64)?;
    let mean = f.offset(mean, f64::from(eps))?;
    let inv = f.rsqrt(mean);
    let inv = f.broadcast(inv, &[rows, heads, axis], &[0, 1])?;
    let y = f.mul(x3, inv)?;
    Ok(f.reshape(y, &[rows, heads * axis])?)
}

/// [`rmsnorm_no_scale`] with the heads' sums of squares from the projection
/// that made `x`: `sums` is `[rows, heads * 128]` f32, a head's 128 lane-wise
/// partial sums (`linear::quant::matmul_sums`), so the rows are read once.
pub fn rmsnorm_no_scale_from_sums(
    f: &mut Func,
    x: Operand,
    sums: Val,
    head_dim: u32,
    eps: f32,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm";
    expect(OP, x, &[Dtype::Bf16])?;
    let (rows, width) = (i64::from(x.rows), i64::from(x.width));
    let axis = i64::from(nonzero(OP, "the normed axis", head_dim)?);
    if width % axis != 0 || f.dims(sums) != [rows, width / axis * 128] {
        return Err(refuse(
            OP,
            format!(
                "{:?} head sums for a {width}-wide row of {axis}-wide heads",
                f.dims(sums)
            ),
        ));
    }
    let heads = width / axis;
    let s3 = f.reshape(sums, &[rows, heads, 128])?;
    let sum = f.reduce(s3, &[2], Fold::Sum)?;
    let xv = x.f32(f);
    let x3 = f.reshape(xv, &[rows, heads, axis])?;
    rows_by_sums(f, x3, sum, eps)
}

/// A `[axis]` gain row broadcast over `[rows, width]` (`width / axis` heads
/// share it), optionally `1 + w`.
fn gain(f: &mut Func, weight: Val, rows: i64, width: i64, plus_one: bool) -> Result<Val, Error> {
    let w = f.convert(weight, Elem::F32);
    let n = f.ty(w).elements();
    let w = f.reshape(w, &[n])?;
    let w = if plus_one { f.offset(w, 1.0)? } else { w };
    let heads = width / n;
    if tall(rows, heads, n) {
        // The row of gains laid once, then over the rows (see `TALL_ROWS`).
        let w = f.broadcast(w, &[heads, n], &[1])?;
        let w = f.reshape(w, &[width])?;
        return Ok(f.broadcast(w, &[rows, width], &[1])?);
    }
    let w = f.broadcast(w, &[rows, heads, n], &[2])?;
    Ok(f.reshape(w, &[rows, width])?)
}

fn rms_row(
    f: &mut Func,
    op: &'static str,
    x: Operand,
    weight: Operand,
    eps: f32,
    axis: u32,
    plus_one: bool,
) -> Result<Val, Error> {
    expect(op, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    if u64::from(weight.rows) * u64::from(weight.width) != u64::from(axis) {
        return Err(refuse(
            op,
            format!(
                "the weight is {}x{}, and it gains a {axis}-wide axis",
                weight.rows, weight.width
            ),
        ));
    }
    if axis < x.width {
        let w = f.convert(weight.val, Elem::F32);
        let w = f.reshape(w, &[i64::from(axis)])?;
        let w = if plus_one { f.offset(w, 1.0)? } else { w };
        if let Some(y) = heads_kernel(f, x.val, i64::from(axis), eps, Some(w))? {
            return Ok(y);
        }
    }
    let xv = x.f32(f);
    let n = inv_rms_rows(f, op, xv, axis, eps)?;
    let g = gain(
        f,
        weight.val,
        i64::from(x.rows),
        i64::from(x.width),
        plus_one,
    )?;
    Ok(f.mul(n, g)?)
}

pub fn rmsnorm(f: &mut Func, x: Operand, weight: Operand, eps: f32) -> Result<Val, Error> {
    rms_row(f, "elemwise.rmsnorm", x, weight, eps, x.width, false)
}

pub fn rmsnorm_per_head(
    f: &mut Func,
    x: Operand,
    weight: Operand,
    head_dim: u32,
    eps: f32,
) -> Result<Val, Error> {
    rms_row(f, "elemwise.rmsnorm", x, weight, eps, head_dim, false)
}

pub fn rmsnorm_plus_one(f: &mut Func, x: Operand, weight: Operand, eps: f32) -> Result<Val, Error> {
    rms_row(f, "elemwise.rmsnorm", x, weight, eps, x.width, true)
}

pub fn rmsnorm_per_head_plus_one(
    f: &mut Func,
    x: Operand,
    weight: Operand,
    head_dim: u32,
    eps: f32,
) -> Result<Val, Error> {
    rms_row(f, "elemwise.rmsnorm", x, weight, eps, head_dim, true)
}

/// Norms each `group`-wide run on its own, and gains the whole row by a
/// row-wide bank, `w` or `1 + w` (group `g` reads its own slice of it).
pub fn rmsnorm_grouped(
    f: &mut Func,
    x: Operand,
    weight: Operand,
    group: u32,
    eps: f32,
    plus_one: bool,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let bank = weight.width * weight.rows.max(1);
    if bank != x.width {
        return Err(refuse(
            OP,
            format!(
                "the weight bank is {bank} wide and the row it gains is {}",
                x.width
            ),
        ));
    }
    let xv = x.f32(f);
    let n = inv_rms_rows(f, OP, xv, group, eps)?;
    let g = gain(
        f,
        weight.val,
        i64::from(x.rows),
        i64::from(x.width),
        plus_one,
    )?;
    Ok(f.mul(n, g)?)
}

pub fn rmsnorm_no_scale(f: &mut Func, x: Operand, head_dim: u32, eps: f32) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    if let Some(y) = heads_kernel(f, x.val, i64::from(head_dim), eps, None)? {
        return Ok(y);
    }
    let xv = x.f32(f);
    inv_rms_rows(f, OP, xv, head_dim, eps)
}

/// `rms(x) * w * gate(z)` per `vd`-wide head of an f32 accumulator, with a
/// `vd`-wide f32 weight (none: a scale of one); `gate` is `z·σ(z)` or `σ(z)`.
fn gated_rms(
    f: &mut Func,
    op: &'static str,
    x: Operand,
    gate: Operand,
    weight: Option<Operand>,
    vd: u32,
    eps: f32,
    sigmoid: bool,
    y: Landing,
    kernel: bool,
) -> Result<Val, Error> {
    expect(op, gate, &[Dtype::Bf16])?;
    if gate.rows != x.rows || gate.width != x.width || y.rows != x.rows || y.width != x.width {
        return Err(refuse(
            op,
            "the gate and the landing ride the normed rectangle",
        ));
    }
    let per_head = weight.is_none_or(|w| u64::from(w.rows) * u64::from(w.width) == u64::from(vd));
    if kernel && y.dtype == Dtype::Bf16 && per_head {
        let shape = [i64::from(x.rows), i64::from(x.width)];
        let xv = f.reshape(x.val, &shape)?;
        let zv = f.reshape(gate.val, &shape)?;
        let w = weight.map(|w| w.val);
        if let Some(out) = gated_kernel(f, xv, zv, w, i64::from(vd), eps, sigmoid)? {
            return Ok(out);
        }
    }
    let xv = x.f32(f);
    let n = inv_rms_rows(f, op, xv, vd, eps)?;
    let n = match weight {
        Some(weight) => {
            let g = gain(f, weight.val, i64::from(x.rows), i64::from(x.width), false)?;
            f.mul(n, g)?
        }
        None => n,
    };
    let z = gate.f32(f);
    let s = f.sigmoid(z);
    let gate = if sigmoid { s } else { f.mul(z, s)? };
    Ok(f.mul(n, gate)?)
}

pub fn rmsnorm_gated(
    f: &mut Func,
    x: Operand,
    gate: Operand,
    weight: Operand,
    head_dim: u32,
    eps: f32,
    sigmoid_gate: bool,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm_gated";
    let vd = nonzero(OP, "the stated value-head width", head_dim)?;
    gated_rms(f, OP, x, gate, Some(weight), vd, eps, sigmoid_gate, y, true)
}

/// [`rmsnorm_gated`] with no learned scale (Muse Spark's).
pub fn rmsnorm_gated_unscaled(
    f: &mut Func,
    x: Operand,
    gate: Operand,
    head_dim: u32,
    eps: f32,
    sigmoid_gate: bool,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm_gated";
    let vd = nonzero(OP, "the stated value-head width", head_dim)?;
    gated_rms(f, OP, x, gate, None, vd, eps, sigmoid_gate, y, false)
}

pub fn rmsnorm_gated_by(
    f: &mut Func,
    x: Operand,
    gate: Operand,
    weight: Operand,
    heads: u32,
    eps: f32,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.rmsnorm_gated_by";
    nonzero(OP, "the stated head count", heads)?;
    if x.width == 0 || !x.width.is_multiple_of(heads) {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide normed row does not divide by the stated head count {heads}",
                x.width
            ),
        ));
    }
    gated_rms(
        f,
        OP,
        x,
        gate,
        Some(weight),
        x.width / heads,
        eps,
        true,
        y,
        false,
    )
}

/// Muse Spark's post-norm and residual gate (`elemwise.norm_gate`): `u = x *
/// scale` rounded (`x` with no scale), `n = rmsnorm(u)` unscaled and rounded,
/// and with a residual `y = alpha * res + beta * n` (`w = gate / temperature`
/// a column, `beta = sigmoid(w)`, `alpha = sqrt(max(sigmoid(-w) * (1 + beta),
/// 1e-3))`), else `y = n`. With `next` (its weight, eps, plus-one), also the
/// next sublayer's input norm over the rounded `y`. Returns `(y, z)`.
pub fn norm_gate(
    f: &mut Func,
    x: Operand,
    scale: Option<Operand>,
    res: Option<(Operand, Operand)>,
    eps: f32,
    temperature: f32,
    next: Option<(Operand, f32, bool)>,
    y: Landing,
) -> Result<(Val, Option<Val>), Error> {
    const OP: &str = "elemwise.norm_gate";
    let elem = crate::lower::stablehlo::check::elem_of(OP, x.dtype)?;
    if y.rows != x.rows || y.width != x.width {
        return Err(refuse(OP, "the gate lands the rectangle it norms"));
    }
    let round = |f: &mut Func, v: Val| {
        let v = f.convert(v, elem);
        f.convert(v, Elem::F32)
    };
    let (rows, width) = (x.rows, x.width);
    let mut u = x.f32(f);
    if let Some(scale) = scale {
        let s = row_of(f, scale, rows, width)?;
        let us = f.mul(u, s)?;
        u = round(f, us);
    }
    let n = inv_rms_rows(f, OP, u, width, eps)?;
    let n = round(f, n);
    let out = match res {
        None => n,
        Some((res, gate)) => {
            let g = row_of(f, gate, rows, width)?;
            let w = f.scale(g, 1.0 / f64::from(temperature))?;
            let beta = f.sigmoid(w);
            let nw = f.scale(w, -1.0)?;
            let sn = f.sigmoid(nw);
            let one_b = f.offset(beta, 1.0)?;
            let a2 = f.mul(sn, one_b)?;
            let floor = f.const_f(Elem::F32, 1e-3, &[i64::from(rows), i64::from(width)]);
            let a2 = f.max(a2, floor)?;
            let alpha = f.sqrt(a2);
            let r = res.f32(f);
            let ar = f.mul(alpha, r)?;
            let bn = f.mul(beta, n)?;
            f.add(ar, bn)?
        }
    };
    let z = match next {
        None => None,
        Some((weight, next_eps, plus_one)) => {
            let o = round(f, out);
            let zn = inv_rms_rows(f, OP, o, width, next_eps)?;
            let g = gain(f, weight.val, i64::from(rows), i64::from(width), plus_one)?;
            Some(f.mul(zn, g)?)
        }
    };
    Ok((out, z))
}

/// `y + x`, the new `y`.
pub fn residual_add(f: &mut Func, x: Operand, y: Operand) -> Result<Val, Error> {
    const OP: &str = "elemwise.residual_add";
    expect(OP, y, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let a = x.f32(f);
    let b = y.f32(f);
    Ok(f.add(a, b)?)
}

/// A `[width]` row broadcast down `[rows, width]`, in f32.
pub(crate) fn row_of(f: &mut Func, t: Operand, rows: u32, width: u32) -> Result<Val, Error> {
    let v = t.f32(f);
    let v = f.reshape(v, &[i64::from(width)])?;
    Ok(f.broadcast(v, &[i64::from(rows), i64::from(width)], &[1])?)
}

/// `out + bias` per column, the new `out`.
pub fn add_bias(f: &mut Func, bias: Operand, out: Operand) -> Result<Val, Error> {
    const OP: &str = "elemwise.add_bias";
    expect(OP, out, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    if bias.elements() != u64::from(out.width) {
        return Err(refuse(OP, "the bias is not one value per column"));
    }
    let b = row_of(f, bias, out.rows, out.width)?;
    let o = out.f32(f);
    Ok(f.add(o, b)?)
}

pub fn layernorm(
    f: &mut Func,
    x: Operand,
    weight: Operand,
    bias: Operand,
    eps: f32,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.layernorm";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let xv = x.f32(f);
    let n = centered(f, xv, eps)?;
    let w = row_of(f, weight, x.rows, x.width)?;
    let b = row_of(f, bias, x.rows, x.width)?;
    let out = f.mul(n, w)?;
    Ok(f.add(out, b)?)
}

/// `(x - mean) / sqrt(var + eps)` per row of an f32 `[rows, width]`.
pub(crate) fn centered(f: &mut Func, x: Val, eps: f32) -> Result<Val, Error> {
    let dims = f.dims(x).to_vec();
    let n = dims[1] as f64;
    let sum = f.reduce(x, &[1], Fold::Sum)?;
    let mean = f.scale(sum, 1.0 / n)?;
    let mean = f.broadcast(mean, &dims, &[0])?;
    let c = f.sub(x, mean)?;
    let sq = f.mul(c, c)?;
    let var = f.reduce(sq, &[1], Fold::Sum)?;
    let var = f.scale(var, 1.0 / n)?;
    let var = f.offset(var, f64::from(eps))?;
    let inv = f.rsqrt(var);
    let inv = f.broadcast(inv, &dims, &[0])?;
    Ok(f.mul(c, inv)?)
}

/// `(out - bias) * scale` per column, the new `out`.
pub fn standardize(
    f: &mut Func,
    bias: Operand,
    scale: Operand,
    out: Operand,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.standardize";
    expect(OP, out, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    for (what, plane) in [("bias", bias), ("scale", scale)] {
        if plane.elements() != u64::from(out.width) {
            return Err(refuse(
                OP,
                format!(
                    "the {what} plane is not one scalar per column of a {}-wide row",
                    out.width
                ),
            ));
        }
    }
    let b = row_of(f, bias, out.rows, out.width)?;
    let s = row_of(f, scale, out.rows, out.width)?;
    let o = out.f32(f);
    let o = f.sub(o, b)?;
    Ok(f.mul(o, s)?)
}

/// `x * s`, `s` rounded to `x`'s element first, as the stated scalar lands
/// (kernels-cuda `elemwise::mul_scalar<T>`: bf16, f16, f32); the new `x`.
pub fn mul_scalar(f: &mut Func, s: f32, x: Operand) -> Result<Val, Error> {
    const OP: &str = "elemwise.binary";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let s = match x.dtype {
        Dtype::Bf16 => f32::from_bits(u32::from(crate::lower::stablehlo::hlo::bf16_bits(s)) << 16),
        Dtype::F16 => f16_value(crate::lower::stablehlo::hlo::f16_bits(s)),
        _ => s,
    };
    let v = x.f32(f);
    Ok(f.scale(v, f64::from(s))?)
}

/// `silu(x * s)`, the new `x`.
pub fn silu_scaled(f: &mut Func, s: f32, x: Operand) -> Result<Val, Error> {
    const OP: &str = "elemwise.binary";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let v = x.f32(f);
    let v = f.scale(v, f64::from(s))?;
    Ok(f.silu(v)?)
}

/// `x * s[0]`, a device scalar; the new `x`.
pub fn scale(f: &mut Func, s: Operand, x: Operand) -> Result<Val, Error> {
    const OP: &str = "elemwise.binary";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    let sv = s.f32(f);
    let n = f.ty(sv).elements();
    let sv = f.reshape(sv, &[n])?;
    let sv = f.slice(sv, &[0], &[1], &[1])?;
    let sv = f.reshape(sv, &[])?;
    let sv = f.splat(sv, &[i64::from(x.rows), i64::from(x.width)])?;
    let v = x.f32(f);
    Ok(f.mul(v, sv)?)
}

/// `(x - mean) / sqrt(var + eps)` per row, no gain or bias. Reference:
/// kernels-metal / kernels-cuda `layernorm_no_scale` (wgpu refuses it).
pub fn layernorm_no_scale(f: &mut Func, x: Operand, eps: f32, y: Landing) -> Result<Val, Error> {
    const OP: &str = "elemwise.layernorm";
    expect(OP, x, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    if x.rows != y.rows || x.width != y.width {
        return Err(refuse(OP, "the normed row lands the rectangle it reads"));
    }
    let xv = x.f32(f);
    centered(f, xv, eps)
}

/// The first element of `s`, an f32 scalar.
pub(crate) fn scalar_of(f: &mut Func, s: Operand) -> Result<Val, Error> {
    let sv = s.f32(f);
    let n = f.ty(sv).elements();
    let sv = f.reshape(sv, &[n])?;
    let sv = f.slice(sv, &[0], &[1], &[1])?;
    Ok(f.reshape(sv, &[])?)
}

pub const MAX_BLEND_BLOCKS: usize = 32;

/// Attn over depth: each candidate (every block, then the prefix) is
/// rms-normed, gained by `weight` and dotted with `proj` into a logit; the
/// softmax over candidates weights their sum. `blocks` are separate
/// `[rows, hidden]` operands (the wgpu engine hands one stacked plane
/// instead). Reference: kernels-slang `elemwise/norm.slang`.
pub fn res_blend(
    f: &mut Func,
    prefix: Operand,
    blocks: &[Operand],
    weight: Operand,
    eps: f32,
    proj: Operand,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "elemwise.res_blend";
    expect(OP, y, &[Dtype::Bf16])?;
    if blocks.len() > MAX_BLEND_BLOCKS {
        return Err(refuse(
            OP,
            format!(
                "{} candidate blocks exceed the bound of {MAX_BLEND_BLOCKS}",
                blocks.len()
            ),
        ));
    }
    let same = |p: Operand| p.rows == y.rows && p.width == y.width;
    if !same(prefix) || !blocks.iter().all(|b| same(*b)) {
        return Err(refuse(
            OP,
            "every candidate is a [rows, hidden] plane like the blend",
        ));
    }
    for (what, p) in [("norm weight", weight), ("projection", proj)] {
        if p.elements() != u64::from(y.width) {
            return Err(refuse(
                OP,
                format!("the {what} is not one value per column"),
            ));
        }
    }
    let (rows, hidden) = (i64::from(y.rows), i64::from(y.width));
    let c = blocks.len() as i64 + 1;
    let mut cands = Vec::with_capacity(c as usize);
    for b in blocks.iter().chain(std::iter::once(&prefix)) {
        let v = b.f32(f);
        cands.push(f.reshape(v, &[rows, 1, hidden])?);
    }
    let all = f.concat(&cands, 1)?;
    let sq = f.mul(all, all)?;
    let ss = f.reduce(sq, &[2], Fold::Sum)?;
    let ms = f.scale(ss, 1.0 / hidden as f64)?;
    let ms = f.offset(ms, f64::from(eps))?;
    let inv = f.rsqrt(ms);
    let inv = f.broadcast(inv, &[rows, c, hidden], &[0, 1])?;
    let n = f.mul(all, inv)?;
    let nw = weight.f32(f);
    let nw = f.reshape(nw, &[hidden])?;
    let nw = f.broadcast(nw, &[rows, c, hidden], &[2])?;
    let pw = proj.f32(f);
    let pw = f.reshape(pw, &[hidden])?;
    let pw = f.broadcast(pw, &[rows, c, hidden], &[2])?;
    let d = f.mul(n, nw)?;
    let d = f.mul(d, pw)?;
    let logits = f.reduce(d, &[2], Fold::Sum)?;
    let p = f.softmax(logits, 1)?;
    let p = f.broadcast(p, &[rows, c, hidden], &[0, 1])?;
    let blend = f.mul(all, p)?;
    Ok(f.reduce(blend, &[1], Fold::Sum)?)
}

/// The value of f16 bits.
fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        0x1F if man == 0.0 => sign * f32::INFINITY,
        0x1F => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}
