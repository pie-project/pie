use dtype::Dtype;

use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise, elementwise_rows, nonzero, refuse, stated,
};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "elemwise/pointwise.metal";

const GROUP: [u32; 3] = [256, 1, 1];

fn binary(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    x: Tensor,
    y: Tensor,
    z: Tensor,
) -> Result<(), Error> {
    debug_assert!(
        x.rows == z.rows && x.width == z.width && y.rows == z.rows && y.width == z.width,
        "`{op}` walks one rectangle"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(op, z.width, z.rows)?, GROUP)),
        &[x.arg(), y.arg(), z.arg_mut()],
    )
}

pub fn add(ctx: &Ctx<'_>, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, z.dtype, {
        Bf16 => "binary_add_bfloat16",
        F32 => "binary_add_float32",
    });
    binary(ctx, OP, entry, x, y, z)
}

pub fn mul(ctx: &Ctx<'_>, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, z.dtype, {
        Bf16 => "binary_mul_bfloat16",
        F32 => "binary_mul_float32",
    });
    binary(ctx, OP, entry, x, y, z)
}

pub fn div(ctx: &Ctx<'_>, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, z.dtype, {
        Bf16 => "binary_div_bfloat16",
        F32 => "binary_div_float32",
    });
    binary(ctx, OP, entry, x, y, z)
}

/// `x - y·floor(x / y)`: floored, as Python's `%`.
pub fn modulo(ctx: &Ctx<'_>, x: Tensor, y: Tensor, z: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, z.dtype, {
        Bf16 => "binary_mod_bfloat16",
        F32 => "binary_mod_float32",
    });
    binary(ctx, OP, entry, x, y, z)
}

fn activation(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    x: Tensor,
    o: Tensor,
) -> Result<(), Error> {
    debug_assert!(
        x.rows == o.rows && x.width == o.width,
        "`{op}` writes the rectangle it reads"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(op, o.width, o.rows)?, GROUP)),
        &[x.arg(), o.arg_mut()],
    )
}

pub fn silu(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_silu_bfloat16",
        F32 => "act_silu_float32",
    });
    activation(ctx, OP, entry, x, o)
}

pub fn tanh(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_tanh_bfloat16",
        F32 => "act_tanh_float32",
    });
    activation(ctx, OP, entry, x, o)
}

pub fn sqrt(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_sqrt_bfloat16",
        F32 => "act_sqrt_float32",
    });
    activation(ctx, OP, entry, x, o)
}

pub fn abs(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_abs_bfloat16",
        F32 => "act_abs_float32",
    });
    activation(ctx, OP, entry, x, o)
}

pub fn gelu_tanh(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_gelu_tanh_bfloat16",
        F32 => "act_gelu_tanh_float32",
    });
    activation(ctx, OP, entry, x, o)
}

/// GELU through erf.
pub fn gelu(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.unary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "act_gelu_bfloat16",
        F32 => "act_gelu_float32",
    });
    activation(ctx, OP, entry, x, o)
}

/// SnakeBeta over `x` in place, `alpha` and `beta` (f32 logs) a channel each.
pub fn snake(ctx: &Ctx<'_>, x: Tensor, alpha: Tensor, beta: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.snake";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "act_snake_bfloat16",
        F32 => "act_snake_float32",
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
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(OP, x.width, x.rows)?, GROUP)),
        &[x.arg_mut(), alpha.arg(), beta.arg(), x.width.arg()],
    )
}

/// The entrypoint and threads-per-block for a butterfly FWHT of a given block
/// size and element type. Blocks up to 256 ride one simdgroup (32 threads);
/// 512 and 1024 ride a 256-thread threadgroup.
fn fwht_point(
    op: &'static str,
    block: u32,
    dtype: dtype::Dtype,
) -> Result<(&'static str, u32), Error> {
    Ok(match (block, dtype) {
        (64, dtype::Dtype::Bf16) => ("fwht_simd_bfloat16_n_64", 32),
        (64, dtype::Dtype::F32) => ("fwht_simd_float32_n_64", 32),
        (128, dtype::Dtype::Bf16) => ("fwht_simd_bfloat16_n_128", 32),
        (128, dtype::Dtype::F32) => ("fwht_simd_float32_n_128", 32),
        (256, dtype::Dtype::Bf16) => ("fwht_simd_bfloat16_n_256", 32),
        (256, dtype::Dtype::F32) => ("fwht_simd_float32_n_256", 32),
        (512, dtype::Dtype::Bf16) => ("fwht_tg_bfloat16_n_512", 256),
        (512, dtype::Dtype::F32) => ("fwht_tg_float32_n_512", 256),
        (1024, dtype::Dtype::Bf16) => ("fwht_tg_bfloat16_n_1024", 256),
        (1024, dtype::Dtype::F32) => ("fwht_tg_float32_n_1024", 256),
        (64 | 128 | 256 | 512 | 1024, other) => {
            return Err(Error::DtypeUnsupported { op, dtype: other });
        }
        (other, _) => {
            return Err(refuse(
                op,
                format!(
                    "block {other} is not a supported Hadamard size; the butterfly turns \
                     64, 128, 256, 512 and 1024-vectors"
                ),
            ));
        }
    })
}

/// A blockwise butterfly FWHT over the last dim, in place. The row width must
/// be a multiple of `block`; each contiguous `block`-vector is turned by the
/// normalized Sylvester Hadamard matrix. When `signs` is `Some`, its ±1 entries
/// multiply the activation on load, before the butterfly (the Randomized
/// Hadamard `H·S`); the sign vector repeats block-wise if wider than `block`.
pub fn hadamard(ctx: &Ctx<'_>, x: Tensor, block: u32, signs: Option<Tensor>) -> Result<(), Error> {
    const OP: &str = "elemwise.hadamard";
    let (entry, threads) = fwht_point(OP, block, x.dtype)?;
    if !x.width.is_multiple_of(block) {
        return Err(refuse(
            OP,
            format!(
                "the row width {} is not a multiple of {block}; the block Hadamard turns \
                 contiguous {block}-vectors",
                x.width
            ),
        ));
    }
    if let Some(s) = signs {
        if s.dtype != x.dtype {
            return Err(refuse(
                OP,
                format!(
                    "the sign diagonal is {:?} and the activation is {:?}; the signs ride the \
                     activation's element",
                    s.dtype, x.dtype
                ),
            ));
        }
        let signs_width = u64::from(s.rows) * u64::from(s.width);
        if !signs_width.is_multiple_of(u64::from(block)) {
            return Err(refuse(
                OP,
                format!(
                    "the sign diagonal holds {signs_width} entries, which is not a multiple of \
                     {block}; it repeats block-wise"
                ),
            ));
        }
    }
    let total = u64::from(nonzero(OP, "width", x.width)?) * u64::from(nonzero(OP, "rows", x.rows)?);
    let nblocks = u32::try_from(total / u64::from(block))
        .map_err(|_| refuse(OP, format!("{total} elements will not launch")))?;
    let lanes = nblocks
        .checked_mul(threads)
        .ok_or_else(|| refuse(OP, format!("{nblocks} blocks will not launch")))?;
    let signs_width = signs.map_or(0, |s| s.rows * s.width);
    let signs_arg = match signs {
        Some(s) => s.arg(),
        None => ctx.absent()?,
    };
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of([lanes, 1, 1], [threads, 1, 1])),
        &[x.arg_mut(), signs_arg, signs_width.arg()],
    )
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn clamp(ctx: &Ctx<'_>, lo: f32, hi: f32, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "clamp_bounds_bfloat16",
        F32 => "clamp_bounds_float32",
    });
    if !(lo <= hi) {
        return Err(refuse(
            OP,
            format!("the bound is [{lo}, {hi}], which admits no value"),
        ));
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(OP, x.width, x.rows)?, GROUP)),
        &[x.arg_mut(), lo.arg(), hi.arg()],
    )
}

pub fn clamp_learned(ctx: &Ctx<'_>, lo: Tensor, hi: Tensor, x: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "clamp_learned_bfloat16",
        F32 => "clamp_learned_float32",
    });
    for (what, bound) in [("lower", lo), ("upper", hi)] {
        if bound.dtype != x.dtype {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is {:?} and the rows it clamps are {:?}; a learned \
                     bound rides the activation's element",
                    bound.dtype, x.dtype
                ),
            ));
        }
        if u64::from(bound.rows) * u64::from(bound.width) != 1 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is a {} x {} plane, and this clamp reads one scalar",
                    bound.rows, bound.width
                ),
            ));
        }
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(OP, x.width, x.rows)?, GROUP)),
        &[x.arg_mut(), lo.arg(), hi.arg()],
    )
}

pub fn cast_f32_to_bf16(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.cast_f32_to_bf16";
    if x.dtype != dtype::Dtype::F32 || o.dtype != dtype::Dtype::Bf16 {
        return Err(refuse(
            OP,
            format!(
                "this cast reads f32 into bf16, and was handed {:?} into {:?}",
                x.dtype, o.dtype
            ),
        ));
    }
    activation(ctx, OP, "cast_f32_to_bf16", x, o)
}

pub fn relative_bucket_bias(
    ctx: &Ctx<'_>,
    embedding: Tensor,
    max_len: u32,
    num_buckets: u32,
    max_distance: f32,
    bidirectional: bool,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.relative_bucket_bias";
    let entry = dtype_dispatch!(OP, embedding.dtype, {
        Bf16 => "relative_bucket_bias_bfloat16",
        F32 => "relative_bucket_bias_float32",
    });
    let heads = nonzero(OP, "heads", y.rows)?;
    nonzero(OP, "max_len", max_len)?;
    let span = 2 * max_len - 1;
    if y.dtype != dtype::Dtype::F32 || y.width != span {
        return Err(refuse(
            OP,
            format!(
                "the table is {} x {} {:?}; this entry writes one f32 row of {span} \
                 (2 x {max_len} - 1) per head",
                y.rows, y.width, y.dtype
            ),
        ));
    }
    if embedding.rows < num_buckets || embedding.width < heads {
        return Err(refuse(
            OP,
            format!(
                "the bucket embedding is {} x {}, and the table reads {num_buckets} \
                 bucket(s) of {heads} head(s)",
                embedding.rows, embedding.width
            ),
        ));
    }
    let directional = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    let max_exact = directional / 2;
    if max_exact == 0 {
        return Err(refuse(
            OP,
            format!("{num_buckets} bucket(s) leave no exact band; the function needs at least 4"),
        ));
    }
    let ratio = f64::from(max_distance) / f64::from(max_exact);
    if ratio.is_nan() || ratio <= 1.0 || !ratio.is_finite() {
        return Err(refuse(
            OP,
            format!(
                "max_distance {max_distance} is at or below max_exact {max_exact}; the \
                 large band's logarithm has no answer"
            ),
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    let log_ratio = ratio.ln() as f32;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of([span, heads, 1], [256.min(span), 1, 1])),
        &[
            embedding.arg(),
            y.arg_mut(),
            heads.arg(),
            span.arg(),
            max_len.arg(),
            embedding.width.arg(),
            num_buckets.arg(),
            u32::from(bidirectional).arg(),
            log_ratio.arg(),
        ],
    )
}

pub fn residual_add(ctx: &Ctx<'_>, x: Tensor, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.residual_add";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "residual_add_bfloat16",
        F32 => "residual_add_float32",
    });
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(OP, y.width, y.rows)?, [256, 1, 1])),
        &[x.arg(), y.arg(), y.arg_mut()],
    )
}

pub fn add_bias(ctx: &Ctx<'_>, bias: Tensor, out: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.add_bias";
    let entry = match (out.dtype, bias.dtype) {
        (Dtype::Bf16, Dtype::Bf16) => "add_bias_bfloat16",
        (Dtype::F32, Dtype::F32) => "add_bias_float32",
        (Dtype::F32, Dtype::Bf16) => "add_bias_float32_bf16",
        (row, bank) => {
            return Err(refuse(
                OP,
                format!("no point adds a {bank:?} bias to a {row:?} row"),
            ));
        }
    };
    let lanes = elementwise_rows(OP, out.width, out.rows)?;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[out.arg_mut(), bias.arg(), stated(OP, out.width)?.arg()],
    )
}

pub fn cast_bf16_to_f32(ctx: &Ctx<'_>, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.cast";
    if x.dtype != Dtype::Bf16 || o.dtype != Dtype::F32 {
        return Err(refuse(
            OP,
            format!(
                "cast_bf16_to_f32 expects Bf16 -> F32, got {:?} -> {:?}",
                x.dtype, o.dtype
            ),
        ));
    }
    activation(ctx, OP, "cast_bf16_to_f32", x, o)
}

pub fn fill(ctx: &Ctx<'_>, value: f32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.fill";
    if y.dtype != Dtype::F32 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: y.dtype,
        });
    }
    ctx.fire(
        Fire::at(FILE, "fill_float32").apply(Grid::of(elementwise(OP, y.width, y.rows)?, GROUP)),
        &[y.arg_mut(), value.arg()],
    )
}

pub fn mul_scalar_row(ctx: &Ctx<'_>, x: Tensor, s: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "binary_mul_row_scalar_bfloat16",
        F32 => "binary_mul_row_scalar_float32",
    });
    let lanes = elementwise_rows(OP, o.width, o.rows)?;
    let s_stride: u32 = if s.rows > 1 { 1 } else { 0 };
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, [lanes[0].min(256), 1, 1])),
        &[
            x.arg(),
            s.arg(),
            o.arg_mut(),
            stated(OP, o.width)?.arg(),
            s_stride.arg(),
        ],
    )
}

pub fn scale_out(ctx: &Ctx<'_>, s: Tensor, x: Tensor, o: Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.binary";
    let entry = dtype_dispatch!(OP, o.dtype, {
        Bf16 => "layer_scalar_mul_bfloat16",
        F32 => "layer_scalar_mul_float32",
    });
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(elementwise(OP, o.width, o.rows)?, [256, 1, 1])),
        &[x.arg(), s.arg(), o.arg_mut()],
    )
}
