use dtype::Dtype;

use crate::kernels_metal::encode::{
    Arg, ArgValue, Ctx, Fire, Grid, nonzero, refuse, stated, unstamped,
};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::gemm::{BF16, Element, F16};
use crate::kernels_metal::tensor::Tensor;
use crate::kernels_metal::tuning::Tuning;

const FILE: &str = "attn/ragged.metal";

/// The tensor-op forms' file: this attention's and the voxels' (`voxel`).
pub(super) const NAX_FILE: &str = "attn/ragged_mpp.metal";

/// The rows a simdgroup of the tensor-op form owns.
pub(super) const NAX_ROWS: u32 = 16;

const OP: &str = "attn.ragged";

const MMA_THREADS: u32 = 128;

const MMA_TILE: u32 = 32;

const SCALAR_THREADS: u32 = 128;

#[derive(Clone, Copy, Debug)]
pub enum RaggedMask {
    Segments,
    /// `table[head, kv - q]`, times `gate[q row, head]` where one is stated.
    RelativeBias {
        table: Tensor,
        max_len: u32,
        gate: Option<Tensor>,
    },
    /// Segment `s`'s pair `(q, k)` is kept where bit `q * kv_len + k` of `bits` (u8) from
    /// byte `indptr[s]` (i32) is set.
    Custom {
        bits: Tensor,
        indptr: Tensor,
    },
}

/// The name and the code (`attn/ragged_span.h`) of a lane's own mask.
const CUSTOM: (&str, u32) = ("custom", 2);

impl RaggedMask {
    /// Its name in an entry, and its code in `attn/ragged_span.h`.
    const fn point(&self) -> (&'static str, u32) {
        match self {
            Self::Segments => ("none", 0),
            Self::RelativeBias { gate: None, .. } => ("bias", 1),
            Self::RelativeBias { gate: Some(_), .. } => ("gated", 4),
            Self::Custom { .. } => CUSTOM,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The tensor ops, as many simdgroups a head ([`nax_split`]).
    Nax(u32),
    /// [`Arm::Nax`] over f16 rows.
    NaxF16(u32),
    Tiled,
    Scalar,
    /// The tiled form `attn.dense` takes, over f16 rows: it keeps its scores
    /// and sums in f32, where [`Arm::Tiled`]'s are half, and reads no mask.
    TiledF16,
    /// The scalar form over f16 rows, a mask's.
    ScalarF16,
}

impl Arm {
    /// The element of the rows it reads and lands.
    const fn element(self) -> Dtype {
        match self {
            Arm::Nax(_) | Arm::Tiled | Arm::Scalar => Dtype::Bf16,
            Arm::NaxF16(_) | Arm::TiledF16 | Arm::ScalarF16 => Dtype::F16,
        }
    }
}

/// The simdgroups that share a `head_dim`-wide head on the tensor-op form,
/// so each one's share of the output stays in its registers. `None` where the
/// form does not take it: a GPU without tensor ops, a width past four shares
/// or of no whole vectors of four a share.
#[must_use]
pub fn nax_split(tuning: &Tuning, head_dim: u32) -> Option<u32> {
    if !tuning.tensor_ops() || head_dim == 0 {
        return None;
    }
    [1, 2, 4]
        .into_iter()
        .find(|split| head_dim <= split * 160 && head_dim.is_multiple_of(split * 4))
}

fn stamp(arm: Arm, head_dim: u32) -> Result<&'static str, Error> {
    match arm {
        Arm::Nax(_) | Arm::NaxF16(_) => Ok(""),
        Arm::Tiled => match head_dim {
            64 => Ok("64"),
            128 => Ok("128"),
            other => Err(unstamped(
                OP,
                format!(
                    "no tiled point is stamped at head width {other}; the tile is stamped at \
                     64 and 128, and a width the matrix unit cannot tile takes the scalar arm"
                ),
            )),
        },
        Arm::TiledF16 | Arm::ScalarF16 if head_dim <= 64 => Ok("64"),
        Arm::TiledF16 | Arm::ScalarF16 => Err(Error::DtypeUnsupported {
            op: OP,
            dtype: Dtype::F16,
        }),
        Arm::Scalar => match head_dim {
            0..=32 => Ok("32"),
            33..=64 => Ok("64"),
            65..=128 => Ok("128"),
            129..=256 => Ok("256"),
            other => Err(unstamped(
                OP,
                format!(
                    "no point is stamped at head width {other}; the scalar arm walks any \
                     width up to 256, at the smallest of 32, 64, 128 and 256 that holds it"
                ),
            )),
        },
    }
}

struct Shape {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    segments: u32,
}

#[allow(clippy::too_many_arguments)]
fn shape(
    element: Dtype,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    head_dim: u32,
    kv_heads: u32,
    o: Tensor,
) -> Result<Shape, Error> {
    let head_dim = nonzero(OP, "the head width", head_dim)?;
    let rows = nonzero(OP, "query rows", q.rows)?;
    let kv_heads = nonzero(OP, "kv heads", kv_heads)?;
    for (what, t) in [("query", q), ("key", k), ("value", v), ("answer", o)] {
        if t.dtype != element {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: t.dtype,
            });
        }
        if t.width % head_dim != 0 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} rectangle is {} wide, which is not a whole number of \
                     {head_dim}-wide heads",
                    t.width
                ),
            ));
        }
    }
    if k.width != kv_heads * head_dim || v.width != k.width || k.rows != v.rows {
        return Err(refuse(
            OP,
            format!(
                "the key rectangle is {} x {} and the value {} x {}; both are \
                 {kv_heads} x {head_dim}",
                k.rows, k.width, v.rows, v.width
            ),
        ));
    }
    // (the answer may be carved past the rows this launch lands)
    if o.rows < rows || o.width != q.width {
        return Err(refuse(
            OP,
            format!(
                "the answer is {} x {} and the query {rows} x {}",
                o.rows, o.width, q.width
            ),
        ));
    }
    let q_heads = q.width / head_dim;
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(refuse(
            OP,
            format!("{q_heads} query heads do not group over {kv_heads} kv heads"),
        ));
    }
    for (what, t) in [("query", q_indptr), ("key", kv_indptr)] {
        if t.dtype != Dtype::I32 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} CSR is {:?}, and a segment table is i32",
                    t.dtype
                ),
            ));
        }
    }
    let entries = (q_indptr.rows * q_indptr.width).min(kv_indptr.rows * kv_indptr.width);
    let segments = entries
        .checked_sub(1)
        .filter(|s| *s > 0)
        .ok_or_else(|| refuse(OP, format!("a CSR of {entries} entries names no segment")))?;
    Ok(Shape {
        rows,
        q_heads,
        kv_heads,
        segments,
    })
}

fn mask_args(
    ctx: &Ctx<'_>,
    mask: &RaggedMask,
    rows: u32,
    q_heads: u32,
    segments: u32,
) -> Result<[ArgValue; 4], Error> {
    match mask {
        RaggedMask::Segments => Ok([ctx.absent()?, 0i32.arg(), ctx.absent()?, ctx.absent()?]),
        RaggedMask::Custom { bits, indptr } => {
            if bits.dtype != Dtype::U8
                || indptr.dtype != Dtype::I32
                || u64::from(indptr.rows) * u64::from(indptr.width) < u64::from(segments) + 1
            {
                return Err(refuse(
                    OP,
                    format!(
                        "a custom mask is u8 bits and an i32 byte offset a segment; this one \
                         is {:?} bits and {} {:?} offsets for {segments} segments",
                        bits.dtype,
                        u64::from(indptr.rows) * u64::from(indptr.width),
                        indptr.dtype
                    ),
                ));
            }
            Ok([ctx.absent()?, 0i32.arg(), bits.arg(), indptr.arg()])
        }
        RaggedMask::RelativeBias {
            table,
            max_len,
            gate,
        } => {
            let max_len = nonzero(OP, "the bias table's reach", *max_len)?;
            let span = 2 * max_len - 1;
            if table.dtype != Dtype::F32 {
                return Err(refuse(
                    OP,
                    format!(
                        "the bias table is {:?}, and a logit bias is f32",
                        table.dtype
                    ),
                ));
            }
            if u64::from(table.rows) * u64::from(table.width) < u64::from(q_heads) * u64::from(span)
            {
                return Err(refuse(
                    OP,
                    format!(
                        "the bias table is {} x {}, and this launch reads {span} \
                         (2 x {max_len} - 1) columns for each of {q_heads} query heads",
                        table.rows, table.width
                    ),
                ));
            }
            let stated = i32::try_from(max_len)
                .map_err(|_| refuse(OP, format!("a reach of {max_len} does not fit an int")))?;
            // The gate rides where a custom mask's bits would.
            let gate = match gate {
                None => ctx.absent()?,
                Some(gate) => {
                    if gate.dtype != Dtype::F32 || gate.rows < rows || gate.width != q_heads {
                        return Err(refuse(
                            OP,
                            format!(
                                "the bias' gate is {} x {} {:?}, and this launch reads one f32 \
                                 row of {q_heads} heads for each of {rows} query rows",
                                gate.rows, gate.width, gate.dtype
                            ),
                        ));
                    }
                    gate.arg()
                }
            };
            Ok([table.arg(), stated.arg(), gate, ctx.absent()?])
        }
    }
}

fn arm(tuning: &Tuning, head_dim: u32) -> Arm {
    if let Some(split) = nax_split(tuning, head_dim) {
        Arm::Nax(split)
    } else if stamp(Arm::Tiled, head_dim).is_ok() {
        Arm::Tiled
    } else {
        Arm::Scalar
    }
}

fn kernel(arm: Arm, head_dim: u32, (suffix, code): (&str, u32)) -> Result<Fire, Error> {
    let width = stamp(arm, head_dim)?;
    Ok(match arm {
        Arm::Nax(split) | Arm::NaxF16(split) => {
            let symbol = crate::kernels_metal::linear::qmm::symbol;
            let element = if arm.element() == Dtype::F16 {
                F16
            } else {
                BF16
            };
            let Element { suffix: of, name } = element;
            let entry = symbol(&format!("ragged_nax_d{head_dim}_{suffix}{of}"));
            Fire::at(NAX_FILE, entry).stamp(symbol(&format!(
                "PIE_RAGGED_NAX_POINT(\"{entry}\",{name},{head_dim},{split},{code})"
            )))
        }
        Arm::Tiled => Fire::at(
            FILE,
            leaked(format!("ragged_mma_bfloat16_d_{width}_{suffix}")),
        ),
        Arm::Scalar => Fire::at(
            FILE,
            leaked(format!("ragged_scalar_bfloat16_d_{width}_{suffix}")),
        ),
        Arm::TiledF16 => Fire::at(FILE, "ragged_mma_float16_d_64_dense"),
        Arm::ScalarF16 => Fire::at(
            FILE,
            leaked(format!("ragged_scalar_float16_d_{width}_{suffix}")),
        ),
    })
}

/// The kernel [`forward`] takes at `head_dim` where a lane states its mask.
///
/// # Errors
///
/// A head width no kernel is stamped at.
pub fn masked_kernel(tuning: &Tuning, head_dim: u32) -> Result<Fire, Error> {
    kernel(arm(tuning, head_dim), head_dim, CUSTOM)
}

#[allow(clippy::too_many_arguments)]
pub fn forward(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    mask: &RaggedMask,
    o: Tensor,
) -> Result<(), Error> {
    fire(
        ctx,
        match (q.dtype, nax_split(tuning, head_dim), mask) {
            (Dtype::F16, Some(split), _) => Arm::NaxF16(split),
            (Dtype::F16, None, RaggedMask::Segments) => Arm::TiledF16,
            (Dtype::F16, None, _) => Arm::ScalarF16,
            _ => arm(tuning, head_dim),
        },
        q,
        k,
        v,
        q_indptr,
        kv_indptr,
        head_dim,
        kv_heads,
        sm_scale,
        mask,
        o,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fire(
    ctx: &Ctx<'_>,
    arm: Arm,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    mask: &RaggedMask,
    o: Tensor,
) -> Result<(), Error> {
    let s = shape(
        arm.element(),
        q,
        k,
        v,
        q_indptr,
        kv_indptr,
        head_dim,
        kv_heads,
        o,
    )?;
    let kernel = kernel(arm, head_dim, mask.point())?;
    let m = mask_args(ctx, mask, s.rows, s.q_heads, s.segments)?;
    let segments = i32::try_from(s.segments)
        .map_err(|_| refuse(OP, format!("{} segments do not fit an int", s.segments)))?;
    let kv_heads = i32::try_from(s.kv_heads).expect("a checked head count");

    match arm {
        Arm::Nax(split) | Arm::NaxF16(split) => {
            // A threadgroup's four simdgroups: one head's rows, or the shares
            // of as many heads as they hold.
            let (heads, tiles) = if split == 1 {
                (1, 4)
            } else {
                let heads = (1..=4 / split)
                    .rev()
                    .find(|n| s.q_heads.is_multiple_of(*n))
                    .unwrap_or(1);
                (heads, 1)
            };
            let threads = 32 * split * heads * tiles;
            let across = (s.q_heads / heads).checked_mul(threads).ok_or_else(|| {
                refuse(
                    OP,
                    format!("the grid will not launch: {} query heads", s.q_heads),
                )
            })?;
            let rows = i32::try_from(s.rows).expect("a checked row count");
            ctx.fire(
                kernel.apply(Grid::of(
                    [across, s.rows.div_ceil(NAX_ROWS * tiles), 1],
                    [threads, 1, 1],
                )),
                &[
                    q.arg(),
                    k.arg(),
                    v.arg(),
                    o.arg_mut(),
                    q_indptr.arg(),
                    kv_indptr.arg(),
                    segments.arg(),
                    kv_heads.arg(),
                    sm_scale.arg(),
                    m[0],
                    m[1],
                    rows.arg(),
                    m[2],
                    m[3],
                ],
            )
        }
        Arm::Tiled | Arm::TiledF16 => {
            // The dense tile reads its heads' width where a bias's reach is.
            let reach = match arm {
                Arm::TiledF16 => stated(OP, head_dim)?.arg(),
                _ => m[1],
            };
            let lanes = s.q_heads.checked_mul(MMA_THREADS).ok_or_else(|| {
                refuse(
                    OP,
                    format!("the grid will not launch: {} query heads", s.q_heads),
                )
            })?;
            let rows = i32::try_from(s.rows).expect("a checked row count");
            ctx.fire(
                kernel.apply(Grid::of(
                    [lanes, s.rows.div_ceil(MMA_TILE).max(1), 1],
                    [MMA_THREADS, 1, 1],
                )),
                &[
                    q.arg(),
                    k.arg(),
                    v.arg(),
                    o.arg_mut(),
                    q_indptr.arg(),
                    kv_indptr.arg(),
                    segments.arg(),
                    kv_heads.arg(),
                    sm_scale.arg(),
                    m[0],
                    reach,
                    rows.arg(),
                    m[2],
                    m[3],
                    // (the ragged binds its rows whole: its indptrs count from 0)
                    0i32.arg(),
                ],
            )
        }
        Arm::Scalar | Arm::ScalarF16 => {
            let lanes = s.q_heads.checked_mul(SCALAR_THREADS).ok_or_else(|| {
                refuse(
                    OP,
                    format!("the grid will not launch: {} query heads", s.q_heads),
                )
            })?;
            let q_heads = i32::try_from(s.q_heads).expect("a checked head count");
            let head_dim = i32::try_from(head_dim).expect("a checked head width");
            ctx.fire(
                kernel.apply(Grid::of([lanes, s.rows, 1], [SCALAR_THREADS, 1, 1])),
                &[
                    q.arg(),
                    k.arg(),
                    v.arg(),
                    o.arg_mut(),
                    q_indptr.arg(),
                    kv_indptr.arg(),
                    segments.arg(),
                    q_heads.arg(),
                    kv_heads.arg(),
                    head_dim.arg(),
                    sm_scale.arg(),
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                ],
            )
        }
    }
}

fn leaked(name: String) -> &'static str {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut set = NAMES
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .expect("the entry-name table");
    if let Some(found) = set.get(name.as_str()) {
        return found;
    }
    let leaked: &'static str = Box::leak(name.into_boxed_str());
    set.insert(leaked);
    leaked
}
