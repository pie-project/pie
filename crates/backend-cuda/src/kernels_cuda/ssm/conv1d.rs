//! Host-only: fallback launcher and RS-carried/fold helpers for `kernels/cuda/ssm/conv1d.cu`
//! (owned on CUDA by `kernels/cuda/ssm/ssm.poem`).

use super::*;
use crate::kernels_cuda::jit::kernel;

const CONV1D: &str = "ssm/conv1d.cu";

const CONV_VEC: u32 = 8;

const CONV_K_MAX: u32 = 8;

const CONV_BLOCK: u32 = 64;

fn conv_extents(
    op: &'static str,
    x: Tensor,
    y: &Tensor,
    conv_width: u32,
) -> Result<(u32, i32, i32), Error> {
    let channels = nonzero(op, "the conv's channel count", x.width)?;
    debug_assert!(
        y.rows == x.rows && y.width == x.width,
        "the conv lands the row it convolves"
    );
    Ok((
        channels,
        stated(op, channels)?,
        stated(
            op,
            nonzero(op, "the conv width this statement states", conv_width)?,
        )?,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvOut {
    Silu,
    Residual,
    /// The conv alone, its input not added back (`poem_ir::ConvOut::Plain`).
    Plain,
}

impl From<poem_ir::ConvOut> for ConvOut {
    fn from(epilogue: poem_ir::ConvOut) -> Self {
        match epilogue {
            poem_ir::ConvOut::Silu => Self::Silu,
            poem_ir::ConvOut::Residual => Self::Residual,
            poem_ir::ConvOut::Plain => Self::Plain,
        }
    }
}

impl ConvOut {
    /// A short conv's epilogue: its input added back, or the conv alone.
    const fn short(adds_input: bool) -> Self {
        if adds_input {
            Self::Residual
        } else {
            Self::Plain
        }
    }
}

impl ConvOut {
    /// The kernels' template arguments over rows of `elem`.
    fn args(self, elem: &str) -> String {
        match self {
            ConvOut::Silu => format!("<{elem}>"),
            ConvOut::Residual => format!("<{elem}, false, true>"),
            ConvOut::Plain => format!("<{elem}, false, false>"),
        }
    }
}

/// The element a conv's rows, taps and window are read at.
pub(super) fn element(op: &'static str, dtype: Dtype) -> Result<&'static str, Error> {
    Ok(dtype_dispatch!(op, dtype, { Bf16 => "::pie::bf16", F32 => "float" }))
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d";
    conv1d_update(
        ctx,
        OP,
        x,
        weight,
        bias,
        state,
        conv_width,
        dilation,
        y,
        ConvOut::Silu,
    )
}

pub fn short_conv(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    state: &RecurrentPool,
    conv_width: u32,
    adds_input: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.short_conv";
    conv1d_update(
        ctx,
        OP,
        x,
        weight,
        None,
        state,
        conv_width,
        1,
        y,
        ConvOut::short(adds_input),
    )
}

/// Each row's own taps of a short conv (`[rows, groups * taps]`, the rows'
/// dtype) and their group count.
fn own_taps(op: &'static str, coeff: Tensor, x: Tensor, conv_width: u32) -> Result<i32, Error> {
    let groups = coeff.width / conv_width.max(1);
    if coeff.dtype != x.dtype
        || groups == 0
        || !coeff.width.is_multiple_of(conv_width)
        || !x.width.is_multiple_of(groups)
        || conv_width > CONV_K_MAX
    {
        return Err(refuse(
            op,
            format!(
                "a row's own taps are the rows' dtype, a run of {conv_width} for each of an \
                 equal split of {} channels; these are {:?} and {} wide",
                x.width, coeff.dtype, coeff.width
            ),
        ));
    }
    stated(op, groups)
}

/// [`short_conv`] with each row's own taps added to the weight's (Inkling 2's
/// dynamic conv): a row a lane.
#[allow(clippy::too_many_arguments)]
pub fn short_conv_own(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    coeff: Tensor,
    state: &RecurrentPool,
    conv_width: u32,
    adds_input: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.short_conv";
    let elem = element(OP, x.dtype)?;
    let (channels, c, k) = conv_extents(OP, x, y, conv_width)?;
    let groups = own_taps(OP, coeff, x, conv_width)?;
    let n = nonzero(OP, "rows", x.rows)?;
    seated(OP, state, "conv1d_update", true, false, false)?;
    let rows = state.rows(OP, state.conv_slab, state.conv_stride, channels)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            CONV1D,
            &format!("::pie::ssm::short_conv_own_update<{elem}, {adds_input}>"),
        ))
        .apply(Launch::grid(
            [channels.div_ceil(BLOCK), n, 1],
            [BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            weight.arg(),
            coeff.arg(),
            groups.arg(),
            rows.arg(),
            y.arg(),
            stated(OP, n)?.arg(),
            c.arg(),
            k.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            ctx.stage(),
        ],
    )
}

/// [`short_conv_chunked`] with each row's own taps, its rows in tiles as
/// `conv1d_chunked_row_tile`'s and its state committed as theirs.
#[allow(clippy::too_many_arguments)]
pub fn short_conv_own_chunked(
    ctx: &Ctx,
    x: RaggedTensor,
    weight: Tensor,
    coeff: Tensor,
    state: &RecurrentPool,
    conv_width: u32,
    adds_input: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.short_conv_chunked";
    const TILE_BLOCK: u32 = 128;
    const CONV_TT: u32 = 32;
    let elem = element(OP, x.data.dtype)?;
    let (channels, c, k) = conv_extents(OP, x.data, y, conv_width)?;
    let groups = own_taps(OP, coeff, x.data, conv_width)?;
    let lanes = requests(OP, x)?;
    seated(OP, state, "conv1d_chunked", true, true, true)?;
    let rows = state.rows(OP, state.conv_slab, state.conv_stride, channels)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            CONV1D,
            &format!("::pie::ssm::short_conv_own_row_tile<{elem}, {adds_input}>"),
        ))
        .apply(Launch::grid(
            [
                channels.div_ceil(TILE_BLOCK),
                x.data.rows.div_ceil(CONV_TT).max(1),
                1,
            ],
            [TILE_BLOCK, 1, 1],
        )),
        &[
            x.data.arg(),
            weight.arg(),
            coeff.arg(),
            groups.arg(),
            y.arg(),
            rows.arg(),
            x.indptr.arg(),
            c.arg(),
            k.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            ctx.stage(),
            stated(OP, lanes)?.arg(),
        ],
    )?;
    if !state.write_state {
        return Ok(());
    }
    let [snap, snap_rows, snap_slots] = state.snapshots.args();
    ctx.fire(
        OP,
        Fire::at(kernel(
            CONV1D,
            &format!("::pie::ssm::conv1d_state_commit<{elem}>"),
        ))
        .apply(Launch::grid(
            [channels.div_ceil(TILE_BLOCK), lanes, 1],
            [TILE_BLOCK, 1, 1],
        )),
        &[
            x.data.arg(),
            rows.arg(),
            x.indptr.arg(),
            c.arg(),
            k.arg(),
            stated(OP, 1)?.arg(),
            state.write_state_mask.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            snap,
            snap_rows,
            snap_slots,
            ctx.stage(),
            stated(OP, lanes)?.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn conv1d_update(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    y: &mut Tensor,
    out: ConvOut,
) -> Result<(), Error> {
    let elem = element(op, x.dtype)?;
    let (channels, c, k) = conv_extents(op, x, y, conv_width)?;
    let dil = stated(op, nonzero(op, "the conv's dilation", dilation)?)?;
    let n = nonzero(op, "rows", x.rows)?;
    seated(op, state, "conv1d_update", true, false, false)?;
    let rows = state.rows(op, state.conv_slab, state.conv_stride, channels)?;
    // (eight 2-byte elements a 16-byte load)
    let vectors = x.dtype == Dtype::Bf16
        && channels % CONV_VEC == 0
        && conv_width <= CONV_K_MAX
        && dilation == 1
        && rows.keeps(i64::from(CONV_VEC))
        && rows.atoms().is_multiple_of(CONV_VEC)
        && aligned16(x.ptr)
        && aligned16(y.ptr)
        && aligned16(weight.ptr)
        && bias.is_none_or(|b| aligned16(b.ptr))
        && aligned16(state.conv_slab.ptr);
    let mut args = vec![
        x.arg(),
        weight.arg(),
        bias.map_or(ArgValue::ABSENT, |b| b.arg()),
        rows.arg(),
        y.arg(),
        stated(op, n)?.arg(),
        c.arg(),
        k.arg(),
    ];
    let (entrypoint, launch) = if vectors {
        (
            format!("::pie::ssm::conv1d_update_vec8{}", out.args(elem)),
            Launch::grid(
                [(channels / CONV_VEC).div_ceil(CONV_BLOCK), n, 1],
                [CONV_BLOCK, 1, 1],
            )
            .programmatic(ctx.tuning().pdl()),
        )
    } else {
        args.push(dil.arg());
        (
            format!("::pie::ssm::conv1d_update{}", out.args(elem)),
            Launch::grid([channels.div_ceil(BLOCK), n, 1], [BLOCK, 1, 1]),
        )
    };
    args.extend([
        state.write_state.arg(),
        state.write_state_mask.arg(),
        ctx.stage(),
    ]);
    ctx.fire(
        op,
        Fire::at(kernel(CONV1D, &entrypoint)).apply(launch),
        &args,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_chunked(
    ctx: &Ctx,
    x: RaggedTensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d_chunked";
    conv1d_chunked(
        ctx,
        OP,
        x,
        weight,
        bias,
        state,
        conv_width,
        dilation,
        y,
        epilogue.into(),
    )
}

pub fn short_conv_chunked(
    ctx: &Ctx,
    x: RaggedTensor,
    weight: Tensor,
    state: &RecurrentPool,
    conv_width: u32,
    adds_input: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "ssm.short_conv_chunked";
    conv1d_chunked(
        ctx,
        OP,
        x,
        weight,
        None,
        state,
        conv_width,
        1,
        y,
        ConvOut::short(adds_input),
    )
}

#[allow(clippy::too_many_arguments)]
fn conv1d_chunked(
    ctx: &Ctx,
    op: &'static str,
    x: RaggedTensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    y: &mut Tensor,
    out: ConvOut,
) -> Result<(), Error> {
    const CHANNEL_TILE_FROM: u32 = 8;

    const TILE_BLOCK: u32 = 128;
    const CONV_TT: u32 = 32;

    const PER_CHANNEL_BLOCK: u32 = 64;

    let elem = element(op, x.data.dtype)?;
    let (channels, c, k) = conv_extents(op, x.data, y, conv_width)?;
    let dil = stated(op, nonzero(op, "the conv's dilation", dilation)?)?;
    let lanes = requests(op, x)?;
    seated(op, state, "conv1d_chunked", true, true, true)?;
    let rows = state.rows(op, state.conv_slab, state.conv_stride, channels)?;
    let reach = (conv_width.saturating_sub(1)).saturating_mul(dilation);
    let row_tiled = reach <= CONV_TT;
    let vec8 = x.data.dtype == Dtype::Bf16
        && conv_width == 4
        && dilation == 1
        && channels.is_multiple_of(8)
        && rows.keeps(8)
        && rows.atoms().is_multiple_of(8)
        && [x.data.ptr, y.ptr, weight.ptr, state.conv_slab.ptr]
            .iter()
            .all(|&at| aligned16(at));
    let (entrypoint, launch) = if vec8 && ctx.tuning().ssm_conv_vec4() {
        (
            format!("::pie::ssm::conv1d_chunked_row_tile_vec4{}", out.args(elem)),
            Launch::grid(
                [
                    (channels / 4).div_ceil(TILE_BLOCK),
                    x.data.rows.div_ceil(CONV_TT).max(1),
                    1,
                ],
                [TILE_BLOCK, 1, 1],
            ),
        )
    } else if vec8 {
        (
            format!("::pie::ssm::conv1d_chunked_row_tile_vec8{}", out.args(elem)),
            Launch::grid(
                [
                    (channels / 8).div_ceil(TILE_BLOCK),
                    x.data.rows.div_ceil(CONV_TT).max(1),
                    1,
                ],
                [TILE_BLOCK, 1, 1],
            ),
        )
    } else if row_tiled {
        (
            format!("::pie::ssm::conv1d_chunked_row_tile{}", out.args(elem)),
            Launch::grid(
                [
                    channels.div_ceil(TILE_BLOCK),
                    x.data.rows.div_ceil(CONV_TT).max(1),
                    1,
                ],
                [TILE_BLOCK, 1, 1],
            ),
        )
    } else if lanes >= CHANNEL_TILE_FROM {
        (
            format!("::pie::ssm::conv1d_chunked_channel_tile{}", out.args(elem)),
            Launch::grid(
                [channels.div_ceil(TILE_BLOCK), lanes, 1],
                [TILE_BLOCK, 1, 1],
            ),
        )
    } else {
        (
            format!("::pie::ssm::conv1d_chunked{}", out.args(elem)),
            Launch::grid([channels, lanes, 1], [PER_CHANNEL_BLOCK, 1, 1]),
        )
    };
    ctx.fire(
        op,
        Fire::at(kernel(CONV1D, &entrypoint)).apply(launch),
        &[
            x.data.arg(),
            weight.arg(),
            bias.map_or(ArgValue::ABSENT, |b| b.arg()),
            y.arg(),
            rows.arg(),
            x.indptr.arg(),
            c.arg(),
            k.arg(),
            dil.arg(),
            state.write_state.arg(),
            state.write_state_mask.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            ctx.stage(),
            stated(op, lanes)?.arg(),
        ],
    )?;
    if !row_tiled || !state.write_state {
        if state.snapshots.count > 0 && !row_tiled {
            return Err(refuse(
                op,
                format!(
                    "this fire lands state snapshots and a conv reaching {reach} rows folds its \
                     window inline, with no seat for them"
                ),
            ));
        }
        return Ok(());
    }
    let [snap, snap_rows, snap_slots] = state.snapshots.args();
    ctx.fire(
        op,
        Fire::at(kernel(
            CONV1D,
            &format!("::pie::ssm::conv1d_state_commit<{elem}>"),
        ))
        .apply(Launch::grid(
            [channels.div_ceil(TILE_BLOCK), lanes, 1],
            [TILE_BLOCK, 1, 1],
        )),
        &[
            x.data.arg(),
            rows.arg(),
            x.indptr.arg(),
            c.arg(),
            k.arg(),
            dil.arg(),
            state.write_state_mask.arg(),
            state.commit_len.arg(),
            state.begin_at.arg(),
            snap,
            snap_rows,
            snap_slots,
            ctx.stage(),
            stated(op, lanes)?.arg(),
        ],
    )
}

/// The causal conv's decode step over each lane's carried rows then its own
/// ([`Carry`]): `conv1d_update`'s sums a row, the own row's window from the
/// committed cells and at most `conv_width - 1` carried rows, the window
/// stored at the lane's commit length; the own row's input lands in the
/// lane's buffer (plane 0), and its output's channels `keys` (offset,
/// count: the channels its recurrence reads its buffered rows by) in plane
/// 1.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_carried(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    epilogue: poem_ir::ConvOut,
    y: &mut Tensor,
    carry: &Carry,
    keys: Option<(u32, u32)>,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d";
    conv1d_carried(
        ctx,
        OP,
        x,
        weight,
        bias,
        state,
        conv_width,
        dilation,
        y,
        epilogue.into(),
        carry,
        keys,
    )
}

#[allow(clippy::too_many_arguments)]
fn conv1d_carried(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    weight: Tensor,
    bias: Option<Tensor>,
    state: &RecurrentPool,
    conv_width: u32,
    dilation: u32,
    y: &mut Tensor,
    out: ConvOut,
    carry: &Carry,
    keys: Option<(u32, u32)>,
) -> Result<(), Error> {
    let elem = element(op, x.dtype)?;
    let (channels, c, k) = conv_extents(op, x, y, conv_width)?;
    let dil = stated(op, nonzero(op, "the conv's dilation", dilation)?)?;
    let n = nonzero(op, "rows", x.rows)?;
    if conv_width > CONV_K_MAX {
        return Err(refuse(
            op,
            format!("a {conv_width}-tap conv, past the {CONV_K_MAX} taps the step sums"),
        ));
    }
    seated(op, state, "conv1d_carried", true, false, false)?;
    let rows = state.rows(op, state.conv_slab, state.conv_stride, channels)?;
    // (eight 2-byte elements a 16-byte load)
    let vectors = x.dtype == Dtype::Bf16
        && channels % CONV_VEC == 0
        && dilation == 1
        && conv_width == 4
        && rows.keeps(i64::from(CONV_VEC))
        && rows.atoms().is_multiple_of(CONV_VEC)
        && aligned16(x.ptr)
        && aligned16(y.ptr)
        && aligned16(weight.ptr)
        && bias.is_none_or(|b| aligned16(b.ptr))
        && aligned16(state.conv_slab.ptr)
        && carry.plane_off.iter().all(|off| off.is_multiple_of(16))
        && carry
            .plane_stride
            .iter()
            .all(|stride| stride.is_multiple_of(16))
        && keys.is_none_or(|(off, len)| off % CONV_VEC == 0 && len % CONV_VEC == 0);
    let mut args = vec![
        x.arg(),
        weight.arg(),
        bias.map_or(ArgValue::ABSENT, |b| b.arg()),
        rows.arg(),
        y.arg(),
        stated(op, n)?.arg(),
        c.arg(),
        k.arg(),
    ];
    let (entrypoint, launch) = if vectors {
        (
            format!("::pie::ssm::conv1d_carried_vec8{}", out.args(elem)),
            Launch::grid(
                [(channels / CONV_VEC).div_ceil(CONV_BLOCK), n, 1],
                [CONV_BLOCK, 1, 1],
            )
            .programmatic(ctx.tuning().pdl()),
        )
    } else {
        args.push(dil.arg());
        (
            format!("::pie::ssm::conv1d_carried{}", out.args(elem)),
            Launch::grid([channels.div_ceil(BLOCK), n, 1], [BLOCK, 1, 1]),
        )
    };
    args.extend([
        state.write_state.arg(),
        state.write_state_mask.arg(),
        carry.arg(),
        stated(op, keys.map_or(0, |(off, _)| off))?.arg(),
        stated(op, keys.map_or(0, |(_, len)| len))?.arg(),
        ctx.stage(),
    ]);
    ctx.fire(
        op,
        Fire::at(kernel(CONV1D, &entrypoint)).apply(launch),
        &args,
    )
}

/// Folds each beam group's fold rows (plane 0 of
/// `carry`: the rows' conv inputs, through the group's representative lane's
/// pages) into its conv window: the window stored as it stands after them.
/// The groups that fold lead `folds` (`groups` entries at most, the first of
/// no rows ending them); a block folds each in turn, so a fire none of whose
/// groups folds costs one read a block.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_fold(
    ctx: &Ctx,
    state: &RecurrentPool,
    channels: u32,
    conv_width: u32,
    dilation: u32,
    carry: &Carry,
    folds: Tensor,
    groups: u32,
) -> Result<(), Error> {
    const OP: &str = "ssm.causal_conv1d group fold";
    const BLOCK: u32 = 256;
    if groups == 0 {
        return Ok(());
    }
    let span = conv_width
        .checked_sub(1)
        .and_then(|k| k.checked_mul(dilation))
        .and_then(|cells| cells.checked_add(1))
        .unwrap_or(u32::MAX);
    let channels = nonzero(OP, "the conv's channel count", channels)?;
    let rows = state.rows(OP, state.conv_slab, state.conv_stride, channels)?;
    ctx.fire(
        OP,
        Fire::at(fold_kernel(element(OP, state.conv_slab.dtype)?)).apply(Launch::grid(
            [channels.div_ceil(BLOCK), 1, 1],
            [BLOCK, 1, 1],
        )),
        &[
            rows.arg(),
            stated(OP, channels)?.arg(),
            stated(OP, span)?.arg(),
            carry.arg(),
            folds.arg(),
            stated(OP, groups)?.arg(),
        ],
    )
}

/// The conv window's group fold kernel ([`conv1d_fold`]).
pub(super) fn fold_kernel(elem: &str) -> &'static crate::kernels_cuda::jit::Kernel {
    kernel(CONV1D, &format!("::pie::ssm::conv1d_fold<{elem}>"))
}
