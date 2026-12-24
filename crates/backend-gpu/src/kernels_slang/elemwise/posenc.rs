//! Positional encodings: f32 sinusoidal timestep embeddings
//! (`elemwise.sinusoid`, `kernels/elemwise/posenc.slang`) and T5's bucketed
//! relative bias (`elemwise.relative_bucket_bias`, `bucket.slang`).

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, elementwise_rows, nonzero, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Tensor;

const POSENC: &str = "elemwise/posenc.slang";
const BUCKET: &str = "elemwise/bucket.slang";

/// The workgroup width the instantiation is built at.
const GROUP: u32 = 256;

/// `y[r] = [sin(t[r] f) | cos(t[r] f)]` over `dim / 2` frequencies.
pub fn sinusoid(
    ctx: &Ctx<'_>,
    t: Tensor,
    dim: u32,
    max_period: f32,
    flip_sin_cos: bool,
    scale: f32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.sinusoid";
    if t.dtype != Dtype::F32 || y.dtype != Dtype::F32 {
        return Err(refuse(
            OP,
            format!(
                "the timesteps are {:?} and the embedding {:?}; both are f32",
                t.dtype, y.dtype
            ),
        ));
    }
    let rows = nonzero(OP, "rows", y.rows)?;
    if dim < 2 || y.width != dim || t.rows < rows {
        return Err(refuse(
            OP,
            format!(
                "a {dim}-wide embedding into a {}-wide plane from {} timesteps for {rows} rows",
                y.width, t.rows
            ),
        ));
    }
    ctx.fire(
        Fire::at(POSENC, "elemwise_posenc_sinusoid_f32").apply(Grid::of(
            elementwise_rows(OP, dim / 2, rows)?,
            [GROUP, 1, 1],
        )),
        &[
            t.arg(),
            y.arg_mut(),
            dim.arg(),
            max_period.arg(),
            u32::from(flip_sin_cos).arg(),
            scale.arg(),
        ],
    )
}

/// Each head's f32 row over the distances `-(max_len - 1) ..= max_len - 1`,
/// of `embedding` (`[num_buckets, heads]`).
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
    let entry = match embedding.dtype {
        Dtype::Bf16 => "elemwise_bucket_bias_bf16",
        Dtype::F32 => "elemwise_bucket_bias_f32",
        dtype => return Err(Error::DtypeUnsupported { op: OP, dtype }),
    };
    let heads = nonzero(OP, "heads", embedding.width)?;
    let span = 2 * nonzero(OP, "the table's reach", max_len)? - 1;
    let exact = num_buckets / if bidirectional { 4 } else { 2 };
    let ratio = f64::from(max_distance) / f64::from(exact);
    if embedding.rows != num_buckets
        || (y.dtype, y.rows, y.width) != (Dtype::F32, heads, span)
        || !ratio.is_finite()
        || ratio <= 1.0
    {
        return Err(refuse(
            OP,
            format!(
                "{num_buckets} buckets out to {max_distance} of {embedding:?} into {y:?}, not \
                 {heads} f32 rows of {span}"
            ),
        ));
    }
    ctx.fire(
        Fire::at(BUCKET, entry).apply(Grid::of(elementwise_rows(OP, span, heads)?, [GROUP, 1, 1])),
        &[
            embedding.arg(),
            y.arg_mut(),
            heads.arg(),
            max_len.arg(),
            num_buckets.arg(),
            u32::from(bidirectional).arg(),
            (ratio.ln() as f32).arg(),
        ],
    )
}
