use crate::kernels_metal::runtime::blit;
use crate::kernels_metal::ssm;
use crate::kernels_metal::ssm::Committed;
use crate::kernels_metal::{Error, Tensor};
use poem_ir::{Operation, Ssm, ValueId};

use crate::rs::{Convolved, Seat};
use crate::run::Run;

/// Lane `r`'s first extended row and its carried rows among them
/// (`Seat::ext_replay`: a compact decode lane takes none), as the kernels
/// lay them.
fn extended_origin(indptr: &[i32], ext_replay: &[u32], lane0: u32, r: usize) -> (u32, u32) {
    let mut begin = indptr[r].max(0) as u32;
    for j in 0..r {
        begin += ext_replay.get(lane0 as usize + j).copied().unwrap_or(0);
    }
    let replay = ext_replay.get(lane0 as usize + r).copied().unwrap_or(0);
    (begin, replay)
}

/// A launch's share of a window's lanes, as a kernel reading the seat's
/// work area takes them ([`Run::work_groups`]): the window's CSR from its
/// first lane, that lane among the window's, and the extended rows the
/// window's lanes before it lay (an extended plane is bound past them).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorkGroup {
    pub indptr: Tensor,
    pub first: u32,
    pub ext_rows: u32,
}

impl WorkGroup {
    /// The window's committed tables, from the group's first lane.
    pub(crate) fn committed(&self, committed: Committed) -> Committed {
        Committed {
            lane0: committed.lane0 + self.first,
            ..committed
        }
    }

    /// The window's snapshot rows, from the group's first lane.
    pub(crate) fn snapshots(&self, snapshots: Option<ssm::Snapshots>) -> Option<ssm::Snapshots> {
        snapshots.map(|snapshots| ssm::Snapshots {
            lane0: snapshots.lane0 + self.first,
            ..snapshots
        })
    }
}

impl Run<'_> {
    /// The window's lanes in the launches a kernel reading the seat's work
    /// area (`reads`) runs them in: groups of the lanes the area holds
    /// (`rs::Layout::with_work_lanes`), each indexing the area from its own
    /// first lane. One launch of every lane where the kernel does not read
    /// the area or the area holds them all.
    pub(crate) fn work_groups(&self, seat: &Seat, reads: bool) -> Result<Vec<WorkGroup>, Error> {
        const OP: &str = "rs.work_groups";
        let indptr = self.qo_indptr()?;
        let lanes = indptr.rows.saturating_sub(1);
        let held = seat.work_rows().max(1);
        if !reads || lanes <= held {
            return Ok(vec![WorkGroup {
                indptr,
                first: 0,
                ext_rows: 0,
            }]);
        }
        let lane0 = self.window()?.span.lane_offset as usize;
        let mut groups = Vec::with_capacity(lanes.div_ceil(held) as usize);
        let mut ext_rows = 0u32;
        let mut first = 0u32;
        while first < lanes {
            let count = held.min(lanes - first);
            let view = self
                .handles()
                .cut(indptr.buf, u64::from(first) * 4, u64::from(count + 1) * 4)
                .map_err(|fault| Self::kernel(fault, OP))?;
            groups.push(WorkGroup {
                indptr: Tensor::new(view, count + 1, 1, poem_ir::Dtype::I32),
                first,
                ext_rows,
            });
            let replays = seat
                .ext_replay
                .get(lane0 + first as usize..lane0 + (first + count) as usize)
                .ok_or_else(|| Error::Backend {
                    op: OP,
                    detail: format!(
                        "lanes {first}..{} of the window past lane {lane0} carry no extended \
                         rows in the seat's {} lanes",
                        first + count,
                        seat.ext_replay.len()
                    ),
                })?;
            ext_rows += replays.iter().sum::<u32>();
            first += count;
        }
        Ok(groups)
    }

    /// `ext`, an extended plane, bound from its row `rows`.
    pub(crate) fn rows_on(&self, ext: Tensor, rows: u32) -> Result<Tensor, Error> {
        const OP: &str = "rs.rows_on";
        if rows == 0 {
            return Ok(ext);
        }
        let row_bytes = u64::from(ext.width)
            * poem_compiler::arena::elem_bytes(ext.dtype).ok_or_else(|| Error::Backend {
                op: OP,
                detail: format!("{:?} has no element size", ext.dtype),
            })?;
        let left = ext.rows.checked_sub(rows).ok_or_else(|| Error::Backend {
            op: OP,
            detail: format!(
                "an extended plane of {} rows has none past row {rows}",
                ext.rows
            ),
        })?;
        let view = self
            .handles()
            .cut(
                ext.buf,
                u64::from(rows) * row_bytes,
                u64::from(left) * row_bytes,
            )
            .map_err(|fault| Self::kernel(fault, OP))?;
        Ok(Tensor::new(view, left, ext.width, ext.dtype))
    }

    fn kernel(fault: crate::error::Fault, op: &'static str) -> Error {
        Error::Backend {
            op,
            detail: fault.to_string(),
        }
    }

    /// The committed scan's tables for the state `state`: its band's lane
    /// table of record piece ids.
    pub(crate) fn rs_committed(
        &self,
        seat: &Seat,
        state: poem_ir::ValueId,
    ) -> crate::run::Ran<Committed> {
        self.rs_tables(seat, self.lane_slots(state).unwrap_or(seat.slots))
    }

    /// The fire's per-lane tables for this window, `slots` its lanes'
    /// record pieces.
    fn rs_tables(&self, seat: &Seat, slots: Tensor) -> crate::run::Ran<Committed> {
        Ok(Committed {
            replay: seat.replay,
            commit: seat.commit,
            slots,
            lane0: self.window()?.span.lane_offset,
            ext_replay: seat.ext_replay_table,
        })
    }

    /// Queues one copy of `bytes` from `src` to `dst` on `copies`.
    fn rs_copy(
        &self,
        op: &'static str,
        copies: &mut Vec<(Tensor, Tensor, u64)>,
        src: (u32, u64),
        dst: (u32, u64),
        bytes: u64,
    ) -> Result<(), Error> {
        if bytes == 0 {
            return Ok(());
        }
        let src = self
            .handles()
            .cut(src.0, src.1, bytes)
            .map_err(|fault| Self::kernel(fault, op))?;
        let dst = self
            .handles()
            .cut(dst.0, dst.1, bytes)
            .map_err(|fault| Self::kernel(fault, op))?;
        copies.push((
            Tensor::new(src, 1, 1, poem_ir::Dtype::U32),
            Tensor::new(dst, 1, 1, poem_ir::Dtype::U32),
            bytes,
        ));
        Ok(())
    }

    /// Lands the copies one recurrent op queued of rows of `row_bytes`, four
    /// to a launch. They are
    /// disjoint — each lane's rows, its buffer pages, and the extended plane
    /// it lands them in are its own — so a launch runs them side by side
    /// where one launch a copy paid the device's launch cost per row run.
    fn rs_flush(
        &self,
        op: &'static str,
        copies: &[(Tensor, Tensor, u64)],
        row_bytes: u64,
    ) -> Result<(), Error> {
        let unit = blit::Unit::of(op, row_bytes)?;
        for chunk in copies.chunks(4) {
            blit::copy_rows_batch(self.ctx(), unit, chunk)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rs_move(
        &self,
        op: &'static str,
        copies: &mut Vec<(Tensor, Tensor, u64)>,
        seat: &Seat,
        plane: usize,
        run: &engine::rs::Run,
        rect: Tensor,
        row0: u32,
        into_slab: bool,
    ) -> Result<(), Error> {
        let row_bytes = seat.layout.planes[plane].row_bytes;
        let mut done = 0u32;
        while done < run.count {
            let (buffer, at, room) = seat
                .locate(run, plane, run.from + done)
                .map_err(|fault| Self::kernel(fault, op))?;
            let take = room.min(run.count - done);
            let bytes = u64::from(take) * row_bytes;
            let rows_at = u64::from(row0 + done) * row_bytes;
            if into_slab {
                self.rs_copy(op, copies, (rect.buf, rows_at), (buffer, at), bytes)?;
            } else {
                self.rs_copy(op, copies, (buffer, at), (rect.buf, rows_at), bytes)?;
            }
            done += take;
        }
        Ok(())
    }

    pub(crate) fn rs_extend(
        &self,
        op: &'static str,
        seat: &Seat,
        value: ValueId,
    ) -> Result<Tensor, Error> {
        self.rs_extend_into(op, seat, value, None)
    }

    /// [`Self::rs_extend`] of the plane `value` is buffered in for state
    /// cache `state`, where several states buffer it.
    pub(crate) fn rs_extend_into(
        &self,
        op: &'static str,
        seat: &Seat,
        value: ValueId,
        state: Option<u32>,
    ) -> Result<Tensor, Error> {
        let plane = seat.layout.plane_of(value.0, state).ok_or_else(|| Error::Backend {
            op,
            detail: format!(
                "value {} is no recurrence input this load buffers (the layout read {} plane(s))",
                value.0,
                seat.layout.planes.len()
            ),
        })?;
        let ext = seat.plane(plane);
        let own = self.tensor(value)?;
        let row_bytes = seat.layout.planes[plane].row_bytes;
        let indptr = self.qo_indptr_host()?;
        let lane0 = self.window()?.span.lane_offset;
        // Through the fire's page table where it has one: a beam's pages are
        // resolved there, on the device, and the host's staged ones are not
        // its own.
        if let Some(paged) = seat.paged_plane(self.handles(), plane) {
            let rows = (0..indptr.len().saturating_sub(1))
                .map(|r| {
                    (indptr[r + 1] - indptr[r]).max(0) as u32
                        + extended_origin(indptr, &seat.ext_replay, lane0, r).1
                })
                .max()
                .unwrap_or(0);
            blit::extend_paged(
                self.ctx(),
                own,
                ext,
                paged,
                self.qo_indptr()?,
                &self.rs_tables(seat, seat.slots)?,
                rows,
            )?;
            return Ok(ext);
        }
        let mut copies = Vec::new();
        for r in 0..indptr.len().saturating_sub(1) {
            let rows = (indptr[r + 1] - indptr[r]).max(0) as u32;
            let (begin, replay) = extended_origin(indptr, &seat.ext_replay, lane0, r);
            let Some(plan) = seat.lanes.get(lane0 as usize + r) else {
                continue;
            };
            // Every run the lane replays, one after another: a lane sharing
            // its set replays the slots its mask admits (its ancestry), which
            // its siblings' slots interleave, so not one run from its first.
            // A lane that takes no extended carried rows reads them from its
            // buffer: none are gathered.
            let mut at = begin;
            for run in plan.gathers.iter().filter(|_| replay == plan.replay) {
                self.rs_move(op, &mut copies, seat, plane, run, ext, at, false)?;
                at += run.count;
            }
            let own_at = u64::from(indptr[r].max(0) as u32) * row_bytes;
            self.rs_copy(
                op,
                &mut copies,
                (own.buf, own_at),
                (ext.buf, u64::from(begin + replay) * row_bytes),
                u64::from(rows) * row_bytes,
            )?;
            if let Some(run) = &plan.scatter {
                self.rs_move(
                    op,
                    &mut copies,
                    seat,
                    plane,
                    run,
                    own,
                    indptr[r].max(0) as u32,
                    true,
                )?;
            }
        }
        self.rs_flush(op, &copies, row_bytes)?;
        Ok(ext)
    }

    /// Copies each lane's own rows of `own` (laid by the fire's rows) into
    /// its buffer pages of plane `plane`: what [`Self::rs_extend`] scatters,
    /// for a plane an op lands rather than reads (a gated-delta row's
    /// corrected keys and `u`, where the fire stages no page table).
    pub(crate) fn rs_scatter(
        &self,
        op: &'static str,
        seat: &Seat,
        plane: usize,
        own: Tensor,
    ) -> Result<(), Error> {
        let indptr = self.qo_indptr_host()?;
        let lane0 = self.window()?.span.lane_offset;
        if let Some(paged) = seat.paged_plane(self.handles(), plane) {
            let rows = indptr
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).max(0) as u32)
                .max()
                .unwrap_or(0);
            return blit::scatter_paged(
                self.ctx(),
                own,
                paged,
                self.qo_indptr()?,
                &self.rs_tables(seat, seat.slots)?,
                rows,
            );
        }
        let row_bytes = seat.layout.planes[plane].row_bytes;
        let mut copies = Vec::new();
        #[allow(
            clippy::needless_range_loop,
            reason = "the index addresses more than one table"
        )]
        for r in 0..indptr.len().saturating_sub(1) {
            let Some(plan) = seat.lanes.get(lane0 as usize + r) else {
                continue;
            };
            if let Some(run) = &plan.scatter {
                self.rs_move(
                    op,
                    &mut copies,
                    seat,
                    plane,
                    run,
                    own,
                    indptr[r].max(0) as u32,
                    true,
                )?;
            }
        }
        self.rs_flush(op, &copies, row_bytes)
    }

    pub(crate) fn rs_out(
        &self,
        op: &'static str,
        seat: &Seat,
        value: ValueId,
    ) -> Result<Tensor, Error> {
        let region = *seat
            .layout
            .out_of
            .get(&value.0)
            .ok_or_else(|| Error::Backend {
                op,
                detail: format!(
                    "value {} is no recurrence output this load extends",
                    value.0
                ),
            })?;
        let ext = seat.region(region);
        seat.ext.borrow_mut().insert(value.0, ext);
        Ok(ext)
    }

    pub(crate) fn rs_ext_of(
        &self,
        op: &'static str,
        seat: &Seat,
        value: ValueId,
    ) -> Result<Tensor, Error> {
        seat.ext
            .borrow()
            .get(&value.0)
            .copied()
            .ok_or_else(|| Error::Backend {
                op,
                detail: format!(
                    "value {} was not landed extended by an earlier recurrent op of this window",
                    value.0
                ),
            })
    }

    pub(crate) fn rs_land(
        &self,
        op: &'static str,
        seat: &Seat,
        ext: Tensor,
        dest: ValueId,
    ) -> Result<(), Error> {
        let target = self.tensor(dest)?;
        if crate::diag::on().rs_trace {
            eprintln!(
                "rs_land {op}: ext buf {} rows {} width {} {:?} -> target buf {} rows {} width {} {:?}; window {:?}",
                ext.buf,
                ext.rows,
                ext.width,
                ext.dtype,
                target.buf,
                target.rows,
                target.width,
                target.dtype,
                self.qo_indptr_host()
            );
        }
        let row_bytes = u64::from(ext.width)
            * poem_compiler::arena::elem_bytes(ext.dtype).ok_or_else(|| Error::Backend {
                op,
                detail: format!("{:?} has no element size", ext.dtype),
            })?;
        let indptr = self.qo_indptr_host()?;
        let lane0 = self.window()?.span.lane_offset;
        let mut copies = Vec::new();
        for r in 0..indptr.len().saturating_sub(1) {
            let rows = (indptr[r + 1] - indptr[r]).max(0) as u32;
            let (begin, replay) = extended_origin(indptr, &seat.ext_replay, lane0, r);
            self.rs_copy(
                op,
                &mut copies,
                (ext.buf, u64::from(begin + replay) * row_bytes),
                (target.buf, u64::from(indptr[r].max(0) as u32) * row_bytes),
                u64::from(rows) * row_bytes,
            )?;
        }
        self.rs_flush(op, &copies, row_bytes)
    }

    /// Whether `gates` is read by one node alone, a gated-delta scan.
    pub(crate) fn read_only_by_scan(&self, gates: ValueId) -> bool {
        matches!(
            self.sole_reader(gates).map(|node| &node.op),
            Some(Operation::Ssm(Ssm::GatedDelta { gates: read, .. })) if *read == gates
        )
    }

    /// Runs the gate prep over the extended `[b | a]` rows, landing the
    /// window's own gates in `gates`.
    pub(crate) fn rs_prep(
        &self,
        seat: &Seat,
        (ba, dt_bias, a_log): (ValueId, Tensor, Tensor),
        gates: ValueId,
    ) -> Result<(), Error> {
        const OP: &str = "ssm.gdn_gates";
        let ext_ba = self.rs_extend(OP, seat, ba)?;
        let ext_gates = self.rs_out(OP, seat, gates)?;
        ssm::gdn_prep(self.ctx(), ext_ba, dt_bias, a_log, ext_gates)?;
        self.rs_land(OP, seat, ext_gates, gates)
    }

    /// Runs the window's conv into the extended plane, landing the window's
    /// own rows in `y`, and returns the extended plane.
    pub(crate) fn rs_convolve(
        &self,
        seat: &Seat,
        conv: &Convolved,
        y: ValueId,
    ) -> Result<Tensor, Error> {
        const OP: &str = "ssm.causal_conv1d_committed";
        let ext_y = self.rs_out(OP, seat, y)?;
        // The verify conv lands the window's own rows itself, and through the
        // page table reads and lands the buffer's too.
        let paged = seat.paged(self.handles(), conv.x);
        let fits = ssm::causal_conv1d_verify_fits(ext_y.width, conv.conv_width, conv.dilation);
        // The beam groups' conv folds first: each
        // group's window moves on by the rows its beams share before any of
        // its lanes reads it.
        if let Some(folds) = seat.folds {
            let Some(paged) = paged.filter(|_| fits) else {
                return Err(Error::Backend {
                    op: OP,
                    detail: "a beam group folds its shared rows before the step, and the conv \
                          reads its rows through no page table: a group fold reads them there"
                        .to_string(),
                });
            };
            ssm::causal_conv1d_group_fold(
                self.ctx(),
                folds,
                self.window_lanes()?,
                self.rs_committed(seat, conv.state)?.slots,
                paged,
                &self.recurrent(conv.state)?,
                ext_y.width,
                conv.conv_width,
                conv.dilation,
            )?;
        }
        if fits {
            let source = match paged {
                Some(_) => self.tensor(conv.x)?,
                None => self.rs_extend(OP, seat, conv.x)?,
            };
            ssm::causal_conv1d_verify(
                self.ctx(),
                source,
                paged,
                self.qo_indptr()?,
                &self.rs_committed(seat, conv.state)?,
                conv.weight,
                conv.bias,
                &self.recurrent(conv.state)?,
                conv.conv_width,
                conv.dilation,
                conv.epilogue,
                ext_y,
                self.tensor(y)?,
                self.rs_snapshots(conv.state)?,
                // The carried scan (a decode window over the corrected
                // planes, through a page table) reads its own row alone.
                paged.is_some()
                    && seat.layout.in_of.get(&y.0).is_some_and(|&plane| {
                        seat.layout.planes[plane].role == crate::rs::Role::Keys
                    })
                    && self.rs_snapshots(conv.state)?.is_none()
                    && self.carried_window(seat)?,
            )?;
            return Ok(ext_y);
        }
        let ext_x = self.rs_extend(OP, seat, conv.x)?;
        ssm::causal_conv1d_committed_landing(
            self.ctx(),
            ext_x,
            self.qo_indptr()?,
            &self.rs_committed(seat, conv.state)?,
            conv.weight,
            conv.bias,
            &self.recurrent(conv.state)?,
            conv.conv_width,
            conv.dilation,
            conv.epilogue,
            ext_y,
            self.rs_snapshots(conv.state)?,
        )?;
        self.rs_land(OP, seat, ext_y, y)?;
        Ok(ext_y)
    }
}
