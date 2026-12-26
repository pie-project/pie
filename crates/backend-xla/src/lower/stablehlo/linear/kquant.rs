//! GGUF K-quant projections (Q2_K and Q3_K, dtypes `U2g16k`, `I3g16k`):
//! a stored weight row is `k / 256`
//! super-blocks of the GGUF block bytes, one row per output column.
//!
//! The byte plane is transposed once to `[block_bytes, blocks, n]`, so every
//! block field is a slice of the leading axis and every sub-block split or
//! broadcast touches only leading axes while `n` stays on the TPU's lanes
//! (with the bytes on the minor axis, each field relayouts: ~15× a dense
//! matmul, measured). The fields decode with shift/and over whole planes,
//! exactly as kernels-slang `linear/kquant.slang` reads them, to a `[256,
//! blocks, n]` weight rounded to bf16 and contracted in one `dot_general`
//! against the activation viewed `[m, blocks, 256]`.
//!
//! Plane layout the engine binds: `w` is `rows = n`, `width = row_bytes =
//! (k / 256) · block_bytes`, dtype `U8` (or the K-quant dtype itself, read
//! as `U8`), the GGUF bytes of each row back to back.

use dtype::Dtype;

use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Elem, Func, Val};
use crate::lower::stablehlo::linear::gemm::{extent, head_rows};
use crate::lower::stablehlo::tensor::{Landing, Operand, Stored};

const SUPER: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Q2K,
    Q3K,
}

impl Scheme {
    const fn name(self) -> &'static str {
        match self {
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
        }
    }

    #[must_use]
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::Q2K => 84,
            Self::Q3K => 110,
        }
    }

    const fn of_dtype(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::U2g16k => Some(Self::Q2K),
            Dtype::I3g16k => Some(Self::Q3K),
            _ => None,
        }
    }
}

const FAMILY: [Scheme; 2] = [Scheme::Q2K, Scheme::Q3K];

/// The scheme whose rows over a `k`-wide contraction are `row_bytes` long.
pub fn scheme(op: &'static str, k: u32, row_bytes: u32) -> Result<Scheme, Error> {
    let blocks = k / SUPER;
    for scheme in FAMILY {
        if row_bytes == blocks * scheme.block_bytes() {
            return Ok(scheme);
        }
    }
    let ladder: Vec<String> = FAMILY
        .iter()
        .map(|s| format!("{} ({})", blocks * s.block_bytes(), s.name()))
        .collect();
    Err(refuse(
        op,
        format!(
            "a {row_bytes}-byte weight row is neither K-quant width over a \
             {k}-wide contraction ({blocks} super-blocks): {}",
            ladder.join(", ")
        ),
    ))
}

/// A K-quant plane as it is read: its bytes. The engine reads this view.
pub fn view<T: Stored>(w: T) -> T {
    w.with_dtype(Dtype::U8)
}

/// `y = act · wᵀ` for a K-quant weight read as [`view`] says (the width names
/// the scheme). Nothing when `y` has no rows.
pub fn matmul(f: &mut Func, act: Operand, w: Operand, y: Landing) -> Result<Option<Val>, Error> {
    act_x_wt(f, "linear.matmul", act, w, y)
}

pub fn lm_head(f: &mut Func, act: Operand, w: Operand, y: Landing) -> Result<Option<Val>, Error> {
    act_x_wt(f, "linear.matmul", act, w, y)
}

fn act_x_wt(
    f: &mut Func,
    op: &'static str,
    act: Operand,
    w: Operand,
    y: Landing,
) -> Result<Option<Val>, Error> {
    let (m, n, k) = extent(op, act, y)?;
    if !k.is_multiple_of(SUPER) {
        return Err(refuse(
            op,
            format!("K is {k}, not a whole number of {SUPER}-element K-quant super-blocks"),
        ));
    }
    if w.rows != n {
        return Err(refuse(
            op,
            format!(
                "the weight has {} rows and this projection lands {n} columns; a stored \
                 K-quant plane is one row per column",
                w.rows
            ),
        ));
    }
    let scheme = scheme(op, k, w.width)?;
    match (w.dtype, Scheme::of_dtype(w.dtype)) {
        (Dtype::U8, _) => {}
        (_, Some(s)) if s == scheme => {}
        (other, _) => return Err(Error::DtypeUnsupported { op, dtype: other }),
    }
    let w = w.with_dtype(Dtype::U8);
    if m == 0 {
        return Ok(None);
    }
    let wv = dequant(f, w, scheme, k)?;
    let x = act.val;
    let x = head_rows(f, x, m)?;
    let b = i64::from(k / SUPER);
    let x = f.reshape(x, &[i64::from(m), b, i64::from(SUPER)])?;
    let (x, wv) = if f.elem(x) == Elem::Bf16 {
        (x, f.convert(wv, Elem::Bf16))
    } else {
        (f.convert(x, Elem::F32), wv)
    };
    let out = f.dot_general(x, wv, &[], &[], &[1, 2], &[1, 0], Elem::F32)?;
    Ok(Some(out))
}

/// Block field helpers over a u32 `[block_bytes, blocks, n]` byte plane.
struct Blocks {
    v: Val,
    b: i64,
    n: i64,
}

impl Blocks {
    /// Bytes `[lo, hi)` of every block, `[hi − lo, blocks, n]`, split as
    /// `[dims.., blocks, n]`.
    fn field(&self, f: &mut Func, lo: i64, hi: i64, dims: &[i64]) -> Result<Val, Error> {
        let v = f.slice_axis(self.v, 0, lo, hi)?;
        let mut shape = dims.to_vec();
        shape.extend_from_slice(&[self.b, self.n]);
        Ok(f.reshape(v, &shape)?)
    }

    /// The little-endian f16 at byte `at` of every block, f32 `[blocks, n]`.
    fn f16(&self, f: &mut Func, at: i64) -> Result<Val, Error> {
        let lo = self.field(f, at, at + 1, &[])?;
        let hi = self.field(f, at + 1, at + 2, &[])?;
        let hi = shl(f, hi, 8)?;
        let h = f.or(lo, hi)?;
        let h = f.convert(h, Elem::U16);
        let h = f.bitcast(h, Elem::F16)?;
        Ok(f.convert(h, Elem::F32))
    }
}

fn shl(f: &mut Func, v: Val, s: i64) -> Result<Val, Error> {
    let c = f.like_i(v, s);
    Ok(f.shl(v, c)?)
}

fn shr(f: &mut Func, v: Val, s: i64) -> Result<Val, Error> {
    let c = f.like_i(v, s);
    Ok(f.shr(v, c)?)
}

fn and(f: &mut Func, v: Val, m: i64) -> Result<Val, Error> {
    let c = f.like_i(v, m);
    Ok(f.and(v, c)?)
}

/// `v >> Σ step · iota(axis)` for a u32 `v`, over the `(axis, step)` pairs.
fn shr_by(f: &mut Func, v: Val, shifts: &[(i64, i64)]) -> Result<Val, Error> {
    let dims = f.dims(v).to_vec();
    let mut sh: Option<Val> = None;
    for &(axis, step) in shifts {
        let at = f.iota(Elem::U32, &dims, axis);
        let at = if step == 1 {
            at
        } else {
            let s = f.like_i(at, step);
            f.mul(at, s)?
        };
        sh = Some(match sh {
            Some(prev) => f.add(prev, at)?,
            None => at,
        });
    }
    match sh {
        Some(sh) => Ok(f.shr(v, sh)?),
        None => Ok(v),
    }
}

/// `[s, blocks, n]` per-sub-block factors spread over `[s, t, blocks, n]`.
fn spread(f: &mut Func, v: Val, t: i64) -> Result<Val, Error> {
    let d = f.dims(v).to_vec();
    Ok(f.broadcast(v, &[d[0], t, d[1], d[2]], &[0, 2, 3])?)
}

/// `[blocks, n]` per-block factors spread over `[s, blocks, n]`.
fn per_block(f: &mut Func, v: Val, s: i64) -> Result<Val, Error> {
    let d = f.dims(v).to_vec();
    Ok(f.broadcast(v, &[s, d[0], d[1]], &[1, 2])?)
}

fn f32_of(f: &mut Func, v: Val) -> Val {
    f.convert(v, Elem::F32)
}

/// Q2_K / Q3_K's 64 bytes of 2-bit codes at `at`, u32 `[16, 16, blocks,
/// n]`: sub-block `8h + 2s + j`, element `l` is bits `2s` of byte
/// `32h + 16j + l`.
fn crumbs(f: &mut Func, blk: &Blocks, at: i64) -> Result<Val, Error> {
    let (b, n) = (blk.b, blk.n);
    let qs = blk.field(f, at, at + 64, &[2, 2, 16])?;
    let qs = f.broadcast(qs, &[2, 4, 2, 16, b, n], &[0, 2, 3, 4, 5])?;
    let q = shr_by(f, qs, &[(1, 2)])?;
    let q = and(f, q, 3)?;
    Ok(f.reshape(q, &[16, 16, b, n])?)
}

/// A K-quant plane `U8 [n, blocks · block_bytes]` as affine parts: codes
/// `q` f32 `[S, T, blocks, n]` (sub-block, element; non-negative integers
/// below 64) and per-sub-block `scale`, `bias` f32 `[S, blocks, n]`, with
/// `w = scale · q + bias` exactly the shader's weight:
///
/// - Q2_K `d·(sc & 15) · q − dmin·(sc >> 4)`: the bias is the min term.
/// - Q3_K `d·(sc − 32) · (q − borrow)`: the code is shifted non-negative
///   (`q + 4·bit`) and the bias is `−4 · scale`.
fn parts(f: &mut Func, w: Operand, scheme: Scheme, k: u32) -> Result<(Val, Val, Val), Error> {
    let n = i64::from(w.rows);
    let b = i64::from(k / SUPER);
    let bb = i64::from(scheme.block_bytes());
    let raw = w.val;
    let raw = f.reshape(raw, &[n, b, bb])?;
    let raw = f.transpose(raw, &[2, 1, 0])?;
    let v = f.convert(raw, Elem::U32);
    let blk = Blocks { v, b, n };
    Ok(match scheme {
        Scheme::Q2K => {
            let sc = blk.field(f, 0, 16, &[16])?;
            let q = crumbs(f, &blk, 16)?;
            let d = blk.f16(f, 80)?;
            let dmin = blk.f16(f, 82)?;
            let lo = and(f, sc, 15)?;
            let lo = f32_of(f, lo);
            let hi = shr(f, sc, 4)?;
            let hi = f32_of(f, hi);
            let d = per_block(f, d, 16)?;
            let dmin = per_block(f, dmin, 16)?;
            let scale = f.mul(d, lo)?;
            let min = f.mul(dmin, hi)?;
            let bias = f.neg(min);
            (f32_of(f, q), scale, bias)
        }
        Scheme::Q3K => {
            let q = crumbs(f, &blk, 32)?;
            let q = f.reshape(q, &[2, 4, 2, 16, b, n])?;
            // The high-bit mask: bit `4h + s` of byte `16j + l`; a clear bit
            // borrows 4, so `q − borrow + 4 = q + 4 · bit`.
            let hm = blk.field(f, 0, 32, &[2, 16])?;
            let hm = f.broadcast(hm, &[2, 4, 2, 16, b, n], &[2, 3, 4, 5])?;
            let bit = shr_by(f, hm, &[(0, 4), (1, 1)])?;
            let bit = and(f, bit, 1)?;
            let bit = shl(f, bit, 2)?;
            let q = f.add(q, bit)?;
            let q = f.reshape(q, &[16, 16, b, n])?;
            // Scales: group `g` of four takes the low (g < 2) or high nibble
            // of bytes `4 · (g & 1) + j`, its top two bits from byte `8 + j`
            // at bit `2g`.
            let s0 = blk.field(f, 96, 100, &[1, 4])?;
            let s1 = blk.field(f, 100, 104, &[1, 4])?;
            let s2 = blk.field(f, 104, 108, &[4])?;
            let g0 = and(f, s0, 15)?;
            let g1 = and(f, s1, 15)?;
            let g2 = shr(f, s0, 4)?;
            let g3 = shr(f, s1, 4)?;
            let low = f.concat(&[g0, g1, g2, g3], 0)?;
            let top = f.broadcast(s2, &[4, 4, b, n], &[1, 2, 3])?;
            let top = shr_by(f, top, &[(0, 2)])?;
            let top = and(f, top, 3)?;
            let top = shl(f, top, 4)?;
            let sc = f.or(low, top)?;
            let sc = f32_of(f, sc);
            let sc = f.offset(sc, -32.0)?;
            let sc = f.reshape(sc, &[16, b, n])?;
            let d = blk.f16(f, 108)?;
            let d = per_block(f, d, 16)?;
            let scale = f.mul(d, sc)?;
            let bias = f.scale(scale, -4.0)?;
            (f32_of(f, q), scale, bias)
        }
    })
}

/// A K-quant plane decoded to f32 `[256, blocks, n]` (element-in-block,
/// block, column).
fn dequant(f: &mut Func, w: Operand, scheme: Scheme, k: u32) -> Result<Val, Error> {
    let (q, scale, bias) = parts(f, w, scheme, k)?;
    let t = f.dims(q)[1];
    let scale = spread(f, scale, t)?;
    let bias = spread(f, bias, t)?;
    let v = f.mul(q, scale)?;
    let v = f.add(v, bias)?;
    let b = f.dims(q)[2];
    Ok(f.reshape(v, &[i64::from(SUPER), b, i64::from(w.rows)])?)
}

/// The sub-block a K-quant scheme's scales cover: the `group` of its
/// [`to_affine`] bank.
#[must_use]
pub const fn affine_group(scheme: Scheme) -> u32 {
    match scheme {
        Scheme::Q2K | Scheme::Q3K => 16,
    }
}

/// Repacks a K-quant weight (`w` as [`matmul`] reads it) into an 8-bit
/// affine bank the [`quant`](super::quant) entries serve exactly: `codes`
/// `U8 [n, k]` (one code per byte, row-major), `scales` and `biases` `F32
/// [n, k / affine_group(scheme)]`, `w = scale · code + bias` per sub-block.
/// A load-time transform: the in-graph K-quant decode costs 4–17× a dense
/// matmul per call on v6e, the repacked bank ~1.6–2.6× (measured).
/// Serve it as `Bank { codes, scales, biases: Some(biases), group:
/// affine_group(scheme), bits: 8 }`. `w` is read as its bytes; returns the
/// scheme and the `(codes, scales, biases)` planes.
pub fn to_affine(
    f: &mut Func,
    w: Operand,
    k: u32,
    codes: Landing,
    scales: Landing,
    biases: Landing,
) -> Result<(Scheme, [Val; 3]), Error> {
    const OP: &str = "linear.kquant_to_affine";
    if k == 0 || !k.is_multiple_of(SUPER) {
        return Err(refuse(
            OP,
            format!("K is {k}, not a whole number of {SUPER}-element K-quant super-blocks"),
        ));
    }
    let scheme = scheme(OP, k, w.width)?;
    match (w.dtype, Scheme::of_dtype(w.dtype)) {
        (Dtype::U8, _) => {}
        (_, Some(s)) if s == scheme => {}
        (other, _) => {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: other,
            });
        }
    }
    let n = w.rows;
    let group = affine_group(scheme);
    crate::lower::stablehlo::check::expect(OP, codes, &[Dtype::U8])?;
    crate::lower::stablehlo::check::expect(OP, scales, &[Dtype::F32])?;
    crate::lower::stablehlo::check::expect(OP, biases, &[Dtype::F32])?;
    crate::lower::stablehlo::check::shaped(OP, "code", codes, n, k)?;
    crate::lower::stablehlo::check::shaped(OP, "scale", scales, n, k / group)?;
    crate::lower::stablehlo::check::shaped(OP, "bias", biases, n, k / group)?;
    let w = w.with_dtype(Dtype::U8);
    let (q, scale, bias) = parts(f, w, scheme, k)?;
    // [S, T, B, n] → [n, B, S, T]; [S, B, n] → [n, B, S].
    let q = f.transpose(q, &[3, 2, 0, 1])?;
    let q = f.convert(q, Elem::U8);
    let scale = f.transpose(scale, &[2, 1, 0])?;
    let bias = f.transpose(bias, &[2, 1, 0])?;
    Ok((scheme, [q, scale, bias]))
}
