//! Dense attention over segments (`attn.dense`, `attn.ragged`) from
//! `kernels/attn/dense.slang` and, at the common bf16 head widths,
//! `kernels/attn/dense_tiled.slang`.

use dtype::Dtype;

use crate::kernels_slang::conv::row_grid;
use crate::kernels_slang::encode::{
    Arg, ArgValue, Ctx, Fire, Grid, Target, Tier, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::Tensor;

const DENSE: &str = "attn/dense.slang";
const DENSE_TILED: &str = "attn/dense_tiled.slang";
const DENSE_BLOCK: &str = "attn/dense_block.slang";

/// The workgroup width of the scalar kernel: four strips of 32.
const THREADS: u32 = 128;

/// The tiled kernel's workgroup, and the query rows it answers.
const TILED_THREADS: u32 = 128;
const TILED_ROWS: u32 = 32;

/// The head-width bounds the scalar kernel is stamped at.
const STAMPS: [u32; 3] = [64, 128, 256];

fn stamp_for(op: &'static str, head_dim: u32) -> Result<usize, Error> {
    STAMPS
        .iter()
        .position(|stamp| head_dim <= *stamp)
        .ok_or_else(|| {
            refuse(
                op,
                format!(
                    "the {head_dim}-wide head is wider than the {}-wide accumulator this kernel \
                     is stamped for",
                    STAMPS[STAMPS.len() - 1]
                ),
            )
        })
}

fn heads(op: &'static str, what: &str, width: u32, head_dim: u32) -> Result<u32, Error> {
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!("the {width}-wide {what} row does not divide by the head width {head_dim}"),
        ));
    }
    Ok(width / head_dim)
}

/// Each patch row of `window` attends every row of its image, the images
/// split by the `bounds` of the i32 boundaries `segments`, which count the
/// window's first row at `seg_base`.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional(
    ctx: &Ctx<'_>,
    tier: Tier,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    segments: Tensor,
    bounds: RowSpan,
    seg_base: u32,
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "attn.dense";
    debug_assert_eq!(k.dtype, q.dtype, "`{OP}` reads q, k and v in one element");
    debug_assert_eq!(v.dtype, q.dtype, "`{OP}` reads q, k and v in one element");
    nonzero(OP, "the head width this attention states", head_dim)?;
    super::pairs(OP, head_dim)?;
    if q.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: q.dtype,
        });
    }
    let num_q_heads = heads(OP, "query", q.width, head_dim)?;
    let num_kv_heads = heads(OP, "key", k.width, head_dim)?;
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(refuse(
            OP,
            format!("{num_q_heads} query heads do not group over {num_kv_heads} kv heads"),
        ));
    }
    if segments.dtype != Dtype::I32 {
        return Err(refuse(
            OP,
            format!(
                "the patch window's segment list is {:?}, and this attention walks an i32 \
                 boundary vector",
                segments.dtype
            ),
        ));
    }
    let images = bounds.rows.saturating_sub(1);
    if images == 0 {
        return Err(refuse(
            OP,
            "the patch window's segment list spells no images",
        ));
    }
    let rows = nonzero(OP, "the patch rows this attention answers", window.rows)?;
    let args = |keys: &[ArgValue]| -> Result<Vec<ArgValue>, Error> {
        let mut args = vec![q.arg(), k.arg(), v.arg(), o.arg_mut(), segments.arg()];
        args.extend_from_slice(keys);
        args.extend([
            stated(OP, images)?.arg(),
            stated(OP, num_q_heads)?.arg(),
            stated(OP, num_kv_heads)?.arg(),
            stated(OP, head_dim)?.arg(),
            sm_scale.arg(),
            u32::from(!keys.is_empty()).arg(),
            stated(OP, seg_base)?.arg(),
            window.row0.arg(),
            window.rows.arg(),
            bounds.row0.arg(),
        ]);
        Ok(args)
    };
    let fire = block(ctx.target(), tier, head_dim, images, rows, rows)
        .map(|fire| fire.apply(tiled_grid(num_q_heads, rows)))
        .or_else(|| {
            Some(tiled_fire(
                tiled(head_dim)?,
                tier,
                head_dim,
                num_q_heads,
                rows,
            ))
        });
    if let Some(fire) = fire {
        return ctx.fire(fire, &args(&[ctx.absent()?])?);
    }
    let entry = [
        "attn_dense_bf16_d_64",
        "attn_dense_bf16_d_128",
        "attn_dense_bf16_d_256",
    ][stamp_for(OP, head_dim)?];
    ctx.fire(
        Fire::at(DENSE, entry).apply(row_grid(num_q_heads * THREADS, rows, THREADS).0),
        &args(&[])?,
    )
}

/// The block kernel (WGSL, folding by subgroups of 32) over `rows` in
/// `segments`, against `keys`, at a head width it is stamped for, where a
/// segment holds the rows and keys in the mean from which it is ahead of the
/// tiled one: it answers a workgroup's segments one after another.
/// `kernels/wgpu/attn/attn.poem` states the same.
fn block(
    target: Target,
    tier: Tier,
    head_dim: u32,
    segments: u32,
    rows: u32,
    keys: u32,
) -> Option<Fire> {
    let (entry, least) = match head_dim {
        64 => ("attn_dense_block_bf16_d_64", 32),
        128 => ("attn_dense_block_bf16_d_128", 12),
        _ => return None,
    };
    let folds = target == Target::Wgsl && tier == Tier::Subgroup;
    let held = rows.min(keys) >= segments.saturating_mul(least);
    (folds && held).then(|| Fire::at(DENSE_BLOCK, entry).tier(tier))
}

/// The tiled kernel at a head width it is stamped for.
fn tiled(head_dim: u32) -> Option<&'static str> {
    Some(match head_dim {
        64 => "attn_dense_tiled_ragged_bf16_d_64",
        72 => "attn_dense_tiled_ragged_bf16_d_72",
        80 => "attn_dense_tiled_ragged_bf16_d_80",
        96 => "attn_dense_tiled_ragged_bf16_d_96",
        128 => "attn_dense_tiled_ragged_bf16_d_128",
        _ => return None,
    })
}

/// The head widths the tiled kernel is stamped for in cooperative matrices.
const MATRIX_HEADS: [u32; 2] = [64, 128];

/// The workgroup memory its cooperative matrices take at the widest, bytes: a device of
/// less runs it without them.
pub const MATRIX_SHARED: u32 = 41_120;

/// `entry` over `rows` rows: in cooperative matrices where `tier` is theirs
/// and the head is one they are stamped for.
fn tiled_fire(entry: &'static str, tier: Tier, head_dim: u32, q_heads: u32, rows: u32) -> Fire {
    let fire = Fire::at(DENSE_TILED, entry);
    if tier == Tier::Bf16Matrix && MATRIX_HEADS.contains(&head_dim) {
        return fire.tier(tier).apply(Grid::of(
            [q_heads * 32, rows.div_ceil(TILED_ROWS) * 4, 1],
            [32, 4, 1],
        ));
    }
    fire.apply(tiled_grid(q_heads, rows))
}

fn tiled_grid(q_heads: u32, rows: u32) -> Grid {
    Grid::of(
        [q_heads * TILED_THREADS, rows.div_ceil(TILED_ROWS), 1],
        [TILED_THREADS, 1, 1],
    )
}

/// Segment `s`'s pair `(q, k)` is kept where bit `q * kv_len + k` of `bits` (u8, bound
/// whole words) from byte `indptr[s]` (i32) is set.
#[derive(Clone, Copy, Debug)]
pub struct CustomMask {
    pub bits: Tensor,
    pub indptr: Tensor,
}

/// What a scaled score adds: `table[head, kv - q]` (f32, `[q_heads, 2 *
/// max_len - 1]`, each within its segment), times `gate[q row, head]` where
/// one is stated.
#[derive(Clone, Copy, Debug)]
pub struct Bias {
    pub table: Tensor,
    pub max_len: u32,
    pub gate: Option<Tensor>,
}

/// What a ragged attention reads besides its segments.
#[derive(Clone, Copy, Debug)]
pub enum RaggedMask {
    Segments,
    Custom(CustomMask),
    Biased(Bias),
}

#[allow(clippy::too_many_arguments)]
pub fn ragged(
    ctx: &Ctx<'_>,
    tier: Tier,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_indptr: Tensor,
    kv_indptr: Tensor,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    mask: RaggedMask,
    o: Tensor,
) -> Result<(), Error> {
    const OP: &str = "attn.ragged";
    nonzero(OP, "the head width", head_dim)?;
    super::pairs(OP, head_dim)?;
    let q_heads = heads(OP, "query", q.width, head_dim)?;
    let kv_heads = nonzero(OP, "kv heads", kv_heads)?;
    if k.width != kv_heads * head_dim || v.width != k.width || !q_heads.is_multiple_of(kv_heads) {
        return Err(refuse(
            OP,
            format!(
                "{q_heads} query heads over a {}-wide key of {kv_heads} x {head_dim}",
                k.width
            ),
        ));
    }
    for (what, t) in [("query", q_indptr), ("key", kv_indptr)] {
        if t.dtype != Dtype::I32 {
            return Err(refuse(
                OP,
                format!("the {what} CSR is {:?}, not i32", t.dtype),
            ));
        }
    }
    let entries = (q_indptr.rows * q_indptr.width).min(kv_indptr.rows * kv_indptr.width);
    let segments = entries
        .checked_sub(1)
        .filter(|s| *s > 0)
        .ok_or_else(|| refuse(OP, format!("a CSR of {entries} entries names no segment")))?;
    if let RaggedMask::Custom(mask) = mask
        && (mask.bits.dtype != Dtype::U8
            || mask.indptr.dtype != Dtype::I32
            || mask.indptr.rows * mask.indptr.width < segments + 1)
    {
        return Err(refuse(
            OP,
            format!(
                "a custom mask is u8 bits and an i32 byte offset a segment; this one is {:?} \
                 bits and {} {:?} offsets for {segments} segments",
                mask.bits.dtype,
                mask.indptr.rows * mask.indptr.width,
                mask.indptr.dtype
            ),
        ));
    }
    let rows = nonzero(OP, "query rows", q.rows)?;
    if let RaggedMask::Biased(bias) = mask {
        let span = 2 * nonzero(OP, "the bias table's reach", bias.max_len)? - 1;
        let each =
            |t: Tensor, rows, width| t.dtype == Dtype::F32 && t.rows >= rows && t.width == width;
        if !each(bias.table, q_heads, span) || bias.gate.is_some_and(|g| !each(g, rows, q_heads)) {
            return Err(refuse(
                OP,
                format!(
                    "a relative bias is {q_heads} f32 rows of {span}, and its gate {rows} of \
                     {q_heads}; these are {:?} and {:?}",
                    bias.table, bias.gate
                ),
            ));
        }
    }
    let custom = matches!(mask, RaggedMask::Custom(_));
    let biased = matches!(mask, RaggedMask::Biased(_));
    let tile = match (q.dtype, mask) {
        (Dtype::Bf16, RaggedMask::Segments) => tiled(head_dim),
        (Dtype::Bf16, RaggedMask::Custom(_)) => match head_dim {
            64 => Some("attn_dense_tiled_ragged_custom_bf16_d_64"),
            128 => Some("attn_dense_tiled_ragged_custom_bf16_d_128"),
            _ => None,
        },
        _ => None,
    };
    let whole = matches!((q.dtype, mask), (Dtype::Bf16, RaggedMask::Segments));
    let blocks = (whole.then(|| block(ctx.target(), tier, head_dim, segments, rows, k.rows)))
        .flatten()
        .map(|fire| fire.apply(tiled_grid(q_heads, rows)));
    let fire = match (tile, q.dtype) {
        _ if blocks.is_some() => blocks.expect("just asked"),
        (Some(entry), _) => tiled_fire(entry, tier, head_dim, q_heads, rows),
        (None, dtype) => {
            let at = stamp_for(OP, head_dim)?;
            let entry = match (dtype, custom) {
                (Dtype::Bf16, _) if biased => [
                    "attn_dense_ragged_biased_bf16_d_64",
                    "attn_dense_ragged_biased_bf16_d_128",
                    "attn_dense_ragged_biased_bf16_d_256",
                ][at],
                (Dtype::F32, _) if biased => [
                    "attn_dense_ragged_biased_f32_d_64",
                    "attn_dense_ragged_biased_f32_d_128",
                    "attn_dense_ragged_biased_f32_d_256",
                ][at],
                (Dtype::Bf16, false) => [
                    "attn_dense_ragged_bf16_d_64",
                    "attn_dense_ragged_bf16_d_128",
                    "attn_dense_ragged_bf16_d_256",
                ][at],
                (Dtype::Bf16, true) => [
                    "attn_dense_ragged_custom_bf16_d_64",
                    "attn_dense_ragged_custom_bf16_d_128",
                    "attn_dense_ragged_custom_bf16_d_256",
                ][at],
                (Dtype::F32, false) => [
                    "attn_dense_ragged_f32_d_64",
                    "attn_dense_ragged_f32_d_128",
                    "attn_dense_ragged_f32_d_256",
                ][at],
                (Dtype::F32, true) => [
                    "attn_dense_ragged_custom_f32_d_64",
                    "attn_dense_ragged_custom_f32_d_128",
                    "attn_dense_ragged_custom_f32_d_256",
                ][at],
                (other, _) => {
                    return Err(Error::DtypeUnsupported {
                        op: OP,
                        dtype: other,
                    });
                }
            };
            Fire::at(DENSE, entry).apply(row_grid(q_heads * THREADS, rows, THREADS).0)
        }
    };
    // One CSR for both (self-attention) binds once: WebGPU refuses two
    // writable bindings over one range, and a WGSL kernel's are all writable.
    let self_kv = q_indptr == kv_indptr;
    let mut args = vec![
        q.arg(),
        k.arg(),
        v.arg(),
        o.arg_mut(),
        q_indptr.arg(),
        if self_kv {
            ctx.absent()?
        } else {
            kv_indptr.arg()
        },
    ];
    match mask {
        RaggedMask::Segments => {}
        RaggedMask::Custom(mask) => args.extend([mask.bits.arg(), mask.indptr.arg()]),
        RaggedMask::Biased(bias) => args.extend([
            bias.table.arg(),
            bias.gate.map_or_else(|| ctx.absent(), |g| Ok(g.arg()))?,
        ]),
    }
    args.extend([
        stated(OP, segments)?.arg(),
        stated(OP, q_heads)?.arg(),
        stated(OP, kv_heads)?.arg(),
        stated(OP, head_dim)?.arg(),
        sm_scale.arg(),
        u32::from(self_kv).arg(),
        // (the query CSR counts `q`'s rows: the ragged binds them whole)
        0u32.arg(),
        0u32.arg(),
        rows.arg(),
        0u32.arg(),
    ]);
    if let RaggedMask::Biased(bias) = mask {
        args.push(stated(OP, bias.max_len)?.arg());
        args.push(u32::from(bias.gate.is_some()).arg());
    }
    ctx.fire(fire, &args)
}
