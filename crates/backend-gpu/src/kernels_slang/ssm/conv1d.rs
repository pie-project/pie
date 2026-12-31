//! The causal depthwise conv with its rolling history (`ssm.causal_conv1d`,
//! its chunked and committed forms), from `kernels/ssm/conv1d.slang`.

use dtype::Dtype;

use super::{Carry, CarryPlane, Committed, Csr, RowSpan, StatePool, rows};
use crate::kernels_slang::encode::{
    Arg, ArgValue, Ctx, Fire, Grid, dtype_dispatch, instantiated, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Tensor;

const CONV1D: &str = "ssm/conv1d.slang";
const CONV1D_CARRIED: &str = "ssm/conv1d_carried.slang";

const GROUP: u32 = 128;

/// The longest history a lane keeps.
const HIST_MAX: u32 = 64;

/// The conv's stated shape, checked: its channel pairs (a lane's) and taps.
struct Shape {
    channels: i32,
    pairs: u32,
    taps: i32,
    dilation: i32,
}

impl Shape {
    fn of(
        op: &'static str,
        x: Tensor,
        weight: Tensor,
        state: &StatePool,
        conv_width: u32,
        dilation: u32,
        y: Tensor,
    ) -> Result<Self, Error> {
        let channels = nonzero(op, "the conv's channel count", x.width)?;
        if state.piece_atoms < channels && !state.piece_atoms.is_multiple_of(2) {
            return Err(refuse(
                op,
                format!(
                    "the history is cut {} channels a piece, which splits the channel pair a \
                     lane lands",
                    state.piece_atoms
                ),
            ));
        }
        nonzero(op, "the conv width this statement states", conv_width)?;
        nonzero(op, "the dilation this statement states", dilation)?;
        let hist = (conv_width - 1)
            .checked_mul(dilation)
            .and_then(|span| span.checked_add(1))
            .filter(|&hist| hist <= HIST_MAX)
            .ok_or_else(|| {
                refuse(
                    op,
                    format!(
                        "a width of {conv_width} at dilation {dilation} keeps more than the \
                         {HIST_MAX} rows a conv lane holds"
                    ),
                )
            })?;
        debug_assert_eq!(
            u64::from(state.bank.width),
            u64::from(hist) * u64::from(channels),
            "a slot holds `(width - 1) * dilation + 1` rows of channels"
        );
        debug_assert!(
            u64::from(weight.rows) * u64::from(weight.width)
                >= u64::from(channels) * u64::from(conv_width),
            "the weight is `[channels, conv_width]`"
        );
        debug_assert!(
            y.rows == x.rows && y.width == x.width,
            "the conv lands the row it convolves"
        );
        Ok(Self {
            channels: stated(op, channels)?,
            pairs: channels.div_ceil(2),
            taps: stated(op, conv_width)?,
            dilation: stated(op, dilation)?,
        })
    }

    /// `entry`'s twin for an odd channel count, whose rows share words.
    fn entry(&self, op: &'static str, entry: &'static str) -> Result<&'static str, Error> {
        if self.channels % 2 == 0 {
            return Ok(entry);
        }
        let file = match entry.contains("_carried") {
            true => "_conv1d_carried",
            false => "_conv1d",
        };
        instantiated(op, entry.replacen(file, &format!("{file}_odd"), 1))
    }

    fn grid(&self, rows: u32) -> Grid {
        Grid::of([self.pairs, rows, 1], [GROUP, 1, 1])
    }
}

/// The entry of a conv's `epilogue`: the SiLU conv's, or a short conv's with
/// its input added back or alone.
fn landing(
    epilogue: poem_ir::ConvOut,
    silu: &'static str,
    added: &'static str,
    alone: &'static str,
) -> &'static str {
    match epilogue {
        poem_ir::ConvOut::Silu => silu,
        poem_ir::ConvOut::Residual => added,
        poem_ir::ConvOut::Plain => alone,
    }
}

/// A conv's bias a channel, added before its SiLU, as its kernels take it:
/// its binding; none where the conv has none.
fn biased(
    op: &'static str,
    bias: Option<Tensor>,
    own: Option<Tensor>,
    x: Tensor,
    epilogue: poem_ir::ConvOut,
) -> Result<Vec<ArgValue>, Error> {
    let Some(bias) = bias else {
        return Ok(Vec::new());
    };
    let held = u64::from(bias.rows) * u64::from(bias.width);
    if bias.dtype != Dtype::Bf16
        || held != u64::from(x.width)
        || own.is_some()
        || epilogue != poem_ir::ConvOut::Silu
    {
        return Err(refuse(
            op,
            format!(
                "a bias is a SiLU conv's of the weight's taps alone, bf16, a value for each of \
                 {} channels; this one is {held} {} of a {epilogue:?} conv",
                x.width, bias.dtype
            ),
        ));
    }
    Ok(vec![bias.arg()])
}

/// Each row's own taps of a short conv (`[rows, groups * conv_width]`, bf16)
/// as its kernels take them: their binding and their group count; none where
/// the conv has the weight's alone.
fn own_taps(
    op: &'static str,
    own: Option<Tensor>,
    x: Tensor,
    conv_width: u32,
    epilogue: poem_ir::ConvOut,
) -> Result<[Vec<ArgValue>; 2], Error> {
    let Some(own) = own else {
        return Ok([Vec::new(), Vec::new()]);
    };
    let groups = own.width / conv_width.max(1);
    if own.dtype != Dtype::Bf16
        || groups == 0
        || !own.width.is_multiple_of(conv_width)
        || !x.width.is_multiple_of(groups)
        || epilogue == poem_ir::ConvOut::Silu
    {
        return Err(refuse(
            op,
            format!(
                "a row's own taps are a short conv's, bf16, a run of {conv_width} for each of \
                 an equal split of {} channels; these are {:?} and {} wide, a {epilogue:?} conv's",
                x.width, own.dtype, own.width
            ),
        ));
    }
    Ok([vec![own.arg()], vec![stated(op, groups)?.arg()]])
}

/// One decode step a row: each row convolved over its slot's history, which
/// then rolls by the row; `own`, where a row has taps of its own
/// ([`own_taps`]).
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    own: Option<Tensor>,
    state: &StatePool,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => match own {
            None if bias.is_some() => "ssm_conv1d_biased_bf16",
            None => landing(epilogue, "ssm_conv1d_bf16", "ssm_conv1d_short_add_bf16", "ssm_conv1d_short_bf16"),
            Some(_) => landing(epilogue, "", "ssm_conv1d_short_add_own_bf16", "ssm_conv1d_short_own_bf16"),
        }
    });
    let bias = biased(OP, bias, own, x, epilogue)?;
    let [own, groups] = own_taps(OP, own, x, conv_width, epilogue)?;
    let shape = Shape::of(OP, x, weight, state, conv_width, dilation, y)?;
    let launched = span.rows(OP, &[x, y, state.slots])?;
    ctx.fire(
        Fire::at(CONV1D, shape.entry(OP, entry)?).apply(shape.grid(launched)),
        &[
            &[x.arg(), weight.arg(), state.slots.arg(), y.arg_mut()][..],
            &own,
            &bias,
            &state.piece_args(true),
            &[
                shape.channels.arg(),
                shape.taps.arg(),
                shape.dilation.arg(),
                span.row0.arg(),
            ],
            &groups,
        ]
        .concat(),
    )
}

/// Each request's rows of the query CSR, convolved in order over its slot,
/// which then holds the request's last rows.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_chunked(
    ctx: &Ctx<'_>,
    x: Tensor,
    csr: Csr,
    weight: Tensor,
    bias: Option<Tensor>,
    own: Option<Tensor>,
    state: &StatePool,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: Tensor,
    row0: u32,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_chunked";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => match own {
            None if bias.is_some() => "ssm_conv1d_biased_chunked_bf16",
            None => landing(
                epilogue,
                "ssm_conv1d_chunked_bf16",
                "ssm_conv1d_short_add_chunked_bf16",
                "ssm_conv1d_short_chunked_bf16",
            ),
            Some(_) => landing(
                epilogue,
                "",
                "ssm_conv1d_short_add_own_chunked_bf16",
                "ssm_conv1d_short_own_chunked_bf16",
            ),
        }
    });
    let bias = biased(OP, bias, own, x, epilogue)?;
    let [own, groups] = own_taps(OP, own, x, conv_width, epilogue)?;
    let shape = Shape::of(OP, x, weight, state, conv_width, dilation, y)?;
    rows(OP, x)?;
    ctx.fire(
        Fire::at(CONV1D, state.entry(OP, shape.entry(OP, entry)?)?)
            .apply(shape.grid(csr.lanes(OP)?)),
        &[
            &[
                x.arg(),
                csr.table.arg(),
                weight.arg(),
                state.slots.arg(),
                y.arg_mut(),
            ][..],
            &own,
            &state.snap_table(),
            &bias,
            &state.piece_args(true),
            &[
                shape.channels.arg(),
                shape.taps.arg(),
                shape.dilation.arg(),
                row0.arg(),
            ],
            &[csr.at.arg()],
            &state.snap_lane0(OP)?,
            &groups,
        ]
        .concat(),
    )
}

/// A speculative window's rows (the replayed ones first), each request's
/// slot kept as of its committed row.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_committed(
    ctx: &Ctx<'_>,
    x: Tensor,
    csr: Csr,
    committed: &Committed,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &StatePool,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_committed";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => match bias {
            Some(_) => "ssm_conv1d_biased_committed_bf16",
            None => landing(epilogue, "ssm_conv1d_committed_bf16", "ssm_conv1d_short_add_committed_bf16", "ssm_conv1d_short_committed_bf16"),
        }
    });
    let bias = biased(OP, bias, None, x, epilogue)?;
    let shape = Shape::of(OP, x, weight, state, conv_width, dilation, y)?;
    nonzero(OP, "extended rows", x.rows)?;
    ctx.fire(
        Fire::at(CONV1D, state.entry(OP, shape.entry(OP, entry)?)?)
            .apply(shape.grid(csr.lanes(OP)?)),
        &[
            &[
                x.arg(),
                csr.table.arg(),
                committed.replay.arg(),
                committed.commit.arg(),
                committed.slots.arg(),
                weight.arg(),
                y.arg_mut(),
            ][..],
            &state.snap_table(),
            &bias,
            &state.piece_args(true),
            &[
                stated(OP, committed.lane0)?.arg(),
                shape.channels.arg(),
                shape.taps.arg(),
                shape.dilation.arg(),
                0u32.arg(),
            ],
            &[csr.at.arg()],
            &state.snap_lane0(OP)?,
        ]
        .concat(),
    )
}

/// One decode step a lane over its buffered rows then its own
/// (`kernels/ssm/conv1d_carried.slang`): the own row's window from the
/// committed history and the lane's last buffered rows' inputs, read where
/// they lie in its rs buffer pages (plane `x_plane`); the history kept as
/// of the lane's commit; the own row's input landed in its buffer.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_carried(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &StatePool,
    carry: &Carry,
    x_plane: CarryPlane,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_carried";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => match bias {
            Some(_) => "ssm_conv1d_carried_biased_bf16",
            None => landing(epilogue, "ssm_conv1d_carried_bf16", "ssm_conv1d_carried_short_add_bf16", "ssm_conv1d_carried_short_bf16"),
        }
    });
    biased(OP, bias, None, x, epilogue)?;
    conv1d_carried_as(
        entry, ctx, x, weight, bias, state, carry, x_plane, conv_width, dilation, y, span,
    )
}

/// A beam group's fold (`BEAM-PAGE-LISTS.md` §11.3): each of `carry`'s
/// `folds` lanes from its `lane0` is a group's set, its carried rows the
/// ones every live beam shares, folded into its history ahead of the step
/// that reads it; no own row, no input read, no output written. `x` and `y`
/// are the step's, bound as it binds them.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_carried_fold(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    state: &StatePool,
    carry: &Carry,
    x_plane: CarryPlane,
    conv_width: u32,
    dilation: u32,
    y: Tensor,
    folds: u32,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_carried_fold";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "ssm_conv1d_carried_fold_bf16" });
    conv1d_carried_as(
        entry,
        ctx,
        x,
        weight,
        None,
        state,
        carry,
        x_plane,
        conv_width,
        dilation,
        y,
        RowSpan {
            row0: 0,
            rows: folds,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn conv1d_carried_as(
    entry: &'static str,
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &StatePool,
    carry: &Carry,
    x_plane: CarryPlane,
    conv_width: u32,
    dilation: u32,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_carried";
    let shape = Shape::of(OP, x, weight, state, conv_width, dilation, y)?;
    let bias: Vec<ArgValue> = bias.iter().map(|bias| bias.arg()).collect();
    let launched = span.rows(OP, &[x, y])?;
    let plane = match shape.channels % 2 {
        0 => x_plane.args(OP)?,
        _ => [x_plane.at.arg(), x_plane.halves.arg()],
    };
    ctx.fire(
        Fire::at(CONV1D_CARRIED, shape.entry(OP, entry)?).apply(shape.grid(launched)),
        &[
            &[
                x.arg(),
                weight.arg(),
                carry.slots.arg(),
                carry.table.arg(),
                y.arg_mut(),
            ][..],
            &bias,
            &state.piece_args(true),
            &[
                stated(OP, carry.lane0)?.arg(),
                shape.channels.arg(),
                shape.taps.arg(),
                shape.dilation.arg(),
                span.row0.arg(),
            ],
            &carry.page_args(OP)?,
            &plane,
        ]
        .concat(),
    )
}
