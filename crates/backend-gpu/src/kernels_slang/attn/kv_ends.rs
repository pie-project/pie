//! `attn.kv_ends` from `kernels/attn/kv_ends.slang`: each row's lane's last
//! key position.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, flat_grid, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::Tensor;

/// `ends`, over the window's rows (`span`): the keys the row's lane holds
/// once the fire's rows land, less one; -1 for a row of no lane or a lane of
/// no key. `kv_len` counts them, an entry a lane of the fire, which
/// `request_of_token` names.
pub fn kv_ends(
    ctx: &Ctx<'_>,
    request_of_token: Tensor,
    kv_len: Tensor,
    ends: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "attn.kv_ends";
    if [request_of_token, kv_len, ends]
        .iter()
        .any(|t| t.dtype != Dtype::I32 || t.width != 1)
    {
        return Err(refuse(OP, "the rows' lanes, their keys and ends are i32"));
    }
    let rows = span.rows(OP, &[request_of_token, ends])?;
    ctx.fire(
        Fire::at("attn/kv_ends.slang", "attn_kv_ends").apply(flat_grid(rows)),
        &[
            request_of_token.arg(),
            kv_len.arg(),
            ends.arg_mut(),
            span.row0.arg(),
            rows.arg(),
        ],
    )
}
