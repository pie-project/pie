//! A packed query, key and value row cut into rows of padded heads
//! (`gather.split_qkv_padded`), from `kernels/gather/qkv_padded.slang`.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Placed;

const GROUP: u32 = 128;

/// `packed` holds `heads[0]` query heads, then `heads[1]` key and as many
/// value heads, queries and keys `widths[0]` wide and values `widths[1]`;
/// each of `[q, k, v]` lands its heads `head_dim` wide.
pub fn split_qkv_padded(
    ctx: &Ctx<'_>,
    packed: Placed,
    heads: [u32; 2],
    widths: [u32; 2],
    head_dim: u32,
    [q, k, v]: [Placed; 3],
) -> Result<(), Error> {
    const OP: &str = "gather.split_qkv_padded";
    if let Some(t) = [packed, q, k, v].iter().find(|t| t.dtype != Dtype::Bf16) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let ([q_heads, kv_heads], [qk, vw]) = (heads, widths);
    let rows = nonzero(OP, "rows", packed.rows)?;
    if [qk, vw, head_dim]
        .iter()
        .any(|w| *w == 0 || !w.is_multiple_of(2))
        || qk.max(vw) > head_dim
        || packed.width != (q_heads + kv_heads) * qk + kv_heads * vw
        || q.width != q_heads * head_dim
        || [k, v].iter().any(|t| t.width != kv_heads * head_dim)
    {
        return Err(refuse(
            OP,
            format!(
                "{q_heads} query and {kv_heads} kv heads, {qk} and {vw} wide in heads of \
                 {head_dim}, do not cut a {}-wide row into {}, {} and {}: each width is even and \
                 no wider than a head",
                packed.width, q.width, k.width, v.width
            ),
        ));
    }
    let words = q_heads.max(kv_heads) * head_dim / 2;
    ctx.fire(
        Fire::at("gather/qkv_padded.slang", "gather_qkv_padded_bf16")
            .apply(Grid::of([words, rows, 1], [GROUP, 1, 1])),
        &[
            packed.arg(),
            q.arg_mut(),
            k.arg_mut(),
            v.arg_mut(),
            stated(OP, q_heads)?.arg(),
            stated(OP, kv_heads)?.arg(),
            stated(OP, qk)?.arg(),
            stated(OP, vw)?.arg(),
            stated(OP, head_dim)?.arg(),
            stated(OP, rows)?.arg(),
            packed.at.arg(),
            q.at.arg(),
            k.at.arg(),
            v.at.arg(),
        ],
    )
}
