//! Mamba-2's selective scan (`ssm.mamba2`) from `kernels/ssm/mamba2.slang`:
//! a workgroup a head walking its state, then the landed rows' group norm.

use dtype::Dtype;

use super::{Committed, Csr, RowSpan, StatePool};
use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Tensor;

const MAMBA2: &str = "ssm/mamba2.slang";

/// The state's columns, the one width the kernels hold.
const STATE_DIM: u32 = 128;

/// The norm pass's workgroup width.
const NORM_GROUP: u32 = 128;

/// A layer's per-head weights (`a_log`, `dt_bias` and `d`, f32), and its
/// group norm's bf16 weight and epsilon.
#[derive(Clone, Copy, Debug)]
pub struct Mamba2 {
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub d: Tensor,
    pub norm: Tensor,
    pub eps: f32,
    pub heads: u32,
    pub groups: u32,
}

/// The rows a scan reads: the convolved `x | B | C`, the step sizes and the
/// gate.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub xbc: Tensor,
    pub dt: Tensor,
    pub z: Tensor,
}

impl Mamba2 {
    /// The width of a head: 64 or 80 over a 128-wide state, all others
    /// refused.
    fn head_dim(
        &self,
        op: &'static str,
        rows: Rows,
        state_dim: u32,
        y: Tensor,
    ) -> Result<u32, Error> {
        let Rows { xbc, dt, z } = rows;
        let head_dim = z.width.checked_div(self.heads).unwrap_or(0);
        let inner = self.heads * head_dim;
        if state_dim != STATE_DIM
            || !matches!(head_dim, 64 | 80)
            || self.groups == 0
            || !self.heads.is_multiple_of(self.groups)
            || xbc.width != inner + 2 * self.groups * state_dim
            || dt.width != self.heads
            || z.width != inner
            || y.width != inner
        {
            return Err(refuse(
                op,
                format!(
                    "Mamba-2 runs 64- or 80-wide heads over a {STATE_DIM}-wide state in whole \
                     groups; this fire states {} heads in {} groups of a {state_dim}-wide state, \
                     a {}-wide xbc, {}-wide dt, a {}-wide z and a {}-wide output",
                    self.heads, self.groups, xbc.width, dt.width, z.width, y.width
                ),
            ));
        }
        if let Some(t) = [xbc, dt, z, y, self.norm]
            .iter()
            .find(|t| t.dtype != Dtype::Bf16)
        {
            return Err(refuse(
                op,
                format!(
                    "Mamba-2 reads and lands bf16, and a plane of it is {:?}",
                    t.dtype
                ),
            ));
        }
        Ok(head_dim)
    }

    /// The landed rows' group norm, in place.
    fn normed(
        &self,
        ctx: &Ctx<'_>,
        op: &'static str,
        y: Tensor,
        span: RowSpan,
    ) -> Result<(), Error> {
        let rows = span.rows(op, &[y])?;
        ctx.fire(
            Fire::at(MAMBA2, "ssm_mamba2_norm_bf16").apply(Grid::of(
                [NORM_GROUP, self.groups, rows],
                [NORM_GROUP, 1, 1],
            )),
            &[
                y.arg_mut(),
                self.norm.arg(),
                stated(op, y.width)?.arg(),
                stated(op, self.groups)?.arg(),
                self.eps.arg(),
                span.row0.arg(),
            ],
        )
    }
}

/// Lands a window's rows of a layer: a step a row, or (`csr`) each
/// request's rows in order over its slot, with the snapshots its state
/// states.
#[allow(clippy::too_many_arguments)]
pub fn mamba2(
    ctx: &Ctx<'_>,
    rows: Rows,
    csr: Option<Csr>,
    m: Mamba2,
    state: &StatePool,
    state_dim: u32,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.mamba2";
    let head_dim = m.head_dim(OP, rows, state_dim, y)?;
    let launched = span.rows(OP, &[rows.xbc, rows.dt, rows.z, y])?;
    let entry = match (head_dim, csr.is_some()) {
        (64, false) => "ssm_mamba2_p64_bf16",
        (_, false) => "ssm_mamba2_p80_bf16",
        (64, true) => "ssm_mamba2_p64_chunked_bf16",
        (_, true) => "ssm_mamba2_p80_chunked_bf16",
    };
    let (entry, walked) = match csr {
        Some(csr) => (state.entry(OP, entry)?, csr.lanes(OP)?),
        None => (entry, nonzero(OP, "rows", launched)?),
    };
    let chunked = csr.map(|csr| (csr.table.arg(), csr.at.arg()));
    let (snaps, lane0) = match csr {
        Some(_) => (state.snap_table(), state.snap_lane0(OP)?),
        None => (Vec::new(), Vec::new()),
    };
    ctx.fire(
        Fire::at(MAMBA2, entry).apply(Grid::of(
            [2 * head_dim, m.heads, walked],
            [2 * head_dim, 1, 1],
        )),
        &[
            &[
                rows.xbc.arg(),
                rows.dt.arg(),
                rows.z.arg(),
                m.a_log.arg(),
                m.dt_bias.arg(),
                m.d.arg(),
                state.slots.arg(),
                y.arg_mut(),
            ][..],
            &chunked.iter().map(|&(table, _)| table).collect::<Vec<_>>(),
            &snaps,
            &state.piece_args(true),
            &[
                stated(OP, m.heads)?.arg(),
                stated(OP, m.groups)?.arg(),
                span.row0.arg(),
            ],
            &chunked.iter().map(|&(_, at)| at).collect::<Vec<_>>(),
            &lane0,
        ]
        .concat(),
    )?;
    m.normed(ctx, OP, y, span)
}

/// A speculative window's rows, each lane's replayed ones first: `xbc` and
/// `dt` its extended rows, `z` and `y` the fire's own (`span`), each slot
/// kept as of its committed row.
#[allow(clippy::too_many_arguments)]
pub fn mamba2_committed(
    ctx: &Ctx<'_>,
    rows: Rows,
    csr: Csr,
    committed: &Committed,
    m: Mamba2,
    state: &StatePool,
    state_dim: u32,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "ssm.mamba2_committed";
    let head_dim = m.head_dim(OP, rows, state_dim, y)?;
    span.rows(OP, &[rows.z, y])?;
    let entry = match head_dim {
        64 => "ssm_mamba2_p64_committed_bf16",
        _ => "ssm_mamba2_p80_committed_bf16",
    };
    ctx.fire(
        Fire::at(MAMBA2, state.entry(OP, entry)?).apply(Grid::of(
            [2 * head_dim, m.heads, csr.lanes(OP)?],
            [2 * head_dim, 1, 1],
        )),
        &[
            &[
                rows.xbc.arg(),
                rows.dt.arg(),
                rows.z.arg(),
                m.a_log.arg(),
                m.dt_bias.arg(),
                m.d.arg(),
                committed.slots.arg(),
                y.arg_mut(),
                csr.table.arg(),
                committed.replay.arg(),
                committed.commit.arg(),
            ][..],
            &state.snap_table(),
            &state.piece_args(true),
            &[
                stated(OP, m.heads)?.arg(),
                stated(OP, m.groups)?.arg(),
                span.row0.arg(),
                csr.at.arg(),
                stated(OP, committed.lane0)?.arg(),
            ],
            &state.snap_lane0(OP)?,
        ]
        .concat(),
    )?;
    m.normed(ctx, OP, y, span)
}
