//! The frames a clip's convolution keeps between fires (`conv.cache_store`,
//! `conv.conv3d` with a cache), from `kernels/conv/cache.slang` and
//! `kernels/prim/frames.slang`.

use dtype::Dtype;

use super::clips_of;
use crate::kernels_slang::encode::{Arg, ArgValue, Ctx, Fire, flat_grid, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::StatePool;
use crate::kernels_slang::tensor::{Placed, SEGMENTS};

const CACHE: &str = "conv/cache.slang";

/// The records a window's clips keep their frames in: the fire's slot table
/// whole, a row a clip, and the window's first of them.
#[derive(Clone, Copy, Debug)]
pub struct Kept {
    pub state: StatePool,
    pub first: u32,
}

/// The voxels of `channels` a record of `kept` holds, where they lie as the
/// kernels read them.
fn held(op: &'static str, kept: &Kept, clips: u32, channels: u32) -> Result<i32, Error> {
    let state = &kept.state;
    let channels = nonzero(op, "the channel count", channels)?;
    if state.bank.dtype != Dtype::Bf16 || !state.bank.width.is_multiple_of(channels) {
        return Err(refuse(
            op,
            format!(
                "a clip's record is {} {:?} and its voxels {channels} bf16",
                state.bank.width, state.bank.dtype
            ),
        ));
    }
    let held = state.bank.width / channels;
    if state.piece_atoms < held && !(state.piece_atoms * channels).is_multiple_of(2) {
        return Err(refuse(
            op,
            format!(
                "a record is cut {} voxels of {channels} a piece, which splits a word",
                state.piece_atoms
            ),
        ));
    }
    if state.slots.dtype != Dtype::I32
        || u64::from(state.slots.rows) * u64::from(state.slots.width)
            < (u64::from(kept.first) + u64::from(clips)) * u64::from(state.pieces)
    {
        return Err(refuse(
            op,
            format!(
                "the slot table is {} x {} {:?}, and {clips} clip(s) from {} name {} piece(s) each",
                state.slots.rows, state.slots.width, state.slots.dtype, kept.first, state.pieces
            ),
        ));
    }
    stated(op, held)
}

/// The buffers a kernel that reads the kept frames takes after its own, and
/// the scalars after its own.
pub(super) fn kept_args(
    op: &'static str,
    kept: &Kept,
    clips: u32,
    channels: u32,
) -> Result<(Vec<ArgValue>, Vec<ArgValue>), Error> {
    let held = held(op, kept, clips, channels)?;
    let state = &kept.state;
    let mut buffers = vec![state.slots.arg()];
    let mut scalars = state.piece_args(false);
    buffers.extend(scalars.drain(..SEGMENTS));
    scalars.extend([held.arg(), kept.first.arg()]);
    Ok((buffers, scalars))
}

/// The last `frames` frames of each clip of `x` kept in its record.
/// `x_base`: the row of the grid's fire-wide rows the window's first is.
pub fn cache_store(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    frames: u32,
    kept: &Kept,
    x_base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.cache_store";
    let (x, grid): (Placed, Placed) = (x.into(), grid.into());
    let state = &kept.state;
    if x.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: x.dtype,
        });
    }
    let clips = clips_of(OP, grid.of)?;
    let held = held(OP, kept, clips, x.width)?;
    nonzero(OP, "the frames kept", frames)?;
    if x.rows == 0 {
        return Ok(());
    }
    // A lane a word of a clip's frame, no more than the clips' own voxels
    // hold.
    let lanes = (u64::from(x.rows) * u64::from(x.width)).div_ceil(2) + u64::from(clips);
    let lanes = u32::try_from(lanes).map_err(|_| {
        refuse(
            OP,
            format!("the grid will not launch: {} rows of {}", x.rows, x.width),
        )
    })?;
    ctx.fire(
        Fire::at(CACHE, "conv_cache_store_bf16").apply(flat_grid(lanes)),
        &[
            &[x.arg(), grid.arg(), state.slots.arg()][..],
            &state.piece_args(true),
            &[
                held.arg(),
                kept.first.arg(),
                stated(OP, x.width)?.arg(),
                stated(OP, frames)?.arg(),
                stated(OP, clips)?.arg(),
                stated(OP, x_base)?.arg(),
                x.at.arg(),
                grid.at.arg(),
            ],
        ]
        .concat(),
    )
}
