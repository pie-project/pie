//! `ssm.dyn_conv` from `kernels/ssm/dyn_conv.slang`: a causal conv whose taps
//! are each row's own, added to a base kernel's.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, flat_grid, nonzero, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::{Csr, RowSpan};
use crate::kernels_slang::tensor::Tensor;

const DYN_CONV: &str = "ssm/dyn_conv.slang";

/// The window's rows (`span`) of `x` convolved into `y`, each over the `taps`
/// rows of its lane that end at it: a channel's tap is `base`'s (`[2 * taps,
/// channels]`) and the row's own of its run of `group` channels (`coeff`,
/// `[rows, 2 * taps * channels / group]`), of the two sides' the one `side`
/// names.
#[allow(clippy::too_many_arguments)]
pub fn dyn_conv(
    ctx: &Ctx<'_>,
    x: Tensor,
    csr: Csr,
    coeff: Tensor,
    base: Tensor,
    side: u32,
    taps: u32,
    group: u32,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.dyn_conv";
    let channels = nonzero(OP, "channels", x.width)?;
    let taps = nonzero(OP, "taps", taps)?;
    if side > 1 {
        return Err(refuse(OP, format!("side {side} is stated, of two")));
    }
    if !channels.is_multiple_of(nonzero(OP, "the group", group)?) {
        return Err(refuse(
            OP,
            format!("{channels} channels are no whole number of groups of {group}"),
        ));
    }
    for (what, t, rows, width) in [
        ("rows", x, x.rows, channels),
        ("rows it lands", y, y.rows, channels),
        (
            "taps a row",
            coeff,
            coeff.rows,
            2 * taps * (channels / group),
        ),
        ("base taps", base, 2 * taps, channels),
    ] {
        if [t.rows, t.width] != [rows, width] || t.dtype != Dtype::Bf16 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} are [{}, {}] {}, not [{rows}, {width}] bf16",
                    t.rows, t.width, t.dtype
                ),
            ));
        }
    }
    let rows = span.rows(OP, &[x, coeff, y])?;
    let lanes = csr.lanes(OP)?;
    let values = rows
        .checked_mul(channels)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| refuse(OP, format!("{rows} rows of {channels} will not launch")))?;
    ctx.fire(
        // (a window that starts mid-word takes a word more)
        Fire::at(DYN_CONV, "ssm_dyn_conv_bf16").apply(flat_grid(values.div_ceil(2))),
        &[
            x.arg(),
            csr.table.arg(),
            coeff.arg(),
            base.arg(),
            y.arg_mut(),
            channels.arg(),
            side.arg(),
            taps.arg(),
            group.arg(),
            span.row0.arg(),
            rows.arg(),
            csr.at.arg(),
            lanes.arg(),
        ],
    )
}
