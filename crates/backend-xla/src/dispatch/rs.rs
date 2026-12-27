//! The device half of the recurrent-state verbs: a buffered lane's
//! recurrence runs over its extended rows (replayed buffer rows, then its
//! own), its own rows are stashed into the buffer, and the outputs of its own
//! rows land back where the plan reads them. Every move is a gather or a
//! scatter over the index maps staged for the window (`rs::WindowMap`).

use crate::handle::Committed;
use crate::handle::Tensor;
use crate::lower::stablehlo::Error;
use poem_ir::ValueId;

use crate::rs::{Seat, WindowInputs};
use crate::run::Run;
use crate::trace::{Root, Source};

/// Buffer rows `q · tokens + token` (grain index `q`) as rows of a plane
/// whose blocks `map` places: `(q · stride + offset) · tokens + token`. A
/// dropped row (`rs::DROP`) stays out of range.
fn plane_rows(
    cx: &mut crate::emit::Cx<'_>,
    rows: crate::lower::stablehlo::hlo::Val,
    map: crate::store::Map,
    tokens: i64,
) -> Result<crate::lower::stablehlo::hlo::Val, Error> {
    if map.stride == 1 && map.offset == 0 {
        return Ok(rows);
    }
    let t = cx.like_i(rows, tokens);
    let q = cx.div(rows, t)?;
    let token = cx.rem(rows, t)?;
    let stride = cx.like_i(rows, map.stride);
    let offset = cx.like_i(rows, map.offset);
    let block = cx.mul(q, stride)?;
    let block = cx.add(block, offset)?;
    let row = cx.mul(block, t)?;
    let row = cx.add(row, token)?;
    let drop = cx.like_i(rows, i64::from(crate::rs::DROP));
    let dropped = cx.compare(crate::lower::stablehlo::hlo::Cmp::Eq, rows, drop)?;
    Ok(cx.select(dropped, rows, row)?)
}

/// `own`'s rows behind the rows `map` replays off `buffer` (its blocks where
/// `at` places them, `tokens` rows a slot), landed in `ext`; `own`'s rows are
/// stashed into the buffer. The buffer's rows may lie wider than `own`'s.
fn extend(
    ctx: &dyn crate::emit::Emit,
    map: &WindowInputs,
    (buffer, at): (Tensor, crate::store::Map),
    tokens: i64,
    own: Tensor,
    ext: Tensor,
) -> Result<(), Error> {
    ctx.emit(&mut |cx| {
        let buf = cx.read(buffer)?;
        let mine = cx.read(own)?;
        let n = i64::from(map.rows_ext.max(1));
        let flat = |cx: &mut crate::emit::Cx<'_>, t: Tensor, len: i64| {
            let v = cx.read(t)?;
            let all = cx.ty(v).elements();
            let v = cx.reshape(v, &[all])?;
            Ok::<_, Error>(cx.slice_axis(v, 0, 0, len)?)
        };
        let from_buffer = flat(cx, map.from_buffer, n)?;
        let buffer_row = flat(cx, map.buffer_row, n)?;
        let buffer_row = plane_rows(cx, buffer_row, at, tokens)?;
        let own_row = flat(cx, map.own_row, n)?;
        // The buffer's rows may lie wider than the plane's
        // (`crate::store::layout::rs_pitch`): its content their front.
        let pitch = cx.dims(buf)[1];
        let replayed = cx.take_rows(buf, buffer_row)?;
        let replayed = cx.slice_axis(replayed, 1, 0, i64::from(ext.width))?;
        let owned = cx.take_rows(mine, own_row)?;
        let zero = cx.like_i(from_buffer, 0);
        let pick = cx.compare(crate::lower::stablehlo::hlo::Cmp::Ne, from_buffer, zero)?;
        let width = cx.dims(replayed)[1];
        let pick = cx.broadcast(pick, &[n, width], &[0])?;
        let rows = cx.select(pick, replayed, owned)?;
        cx.write(ext, rows)?;
        let rows_own = i64::from(own.rows);
        let stash = flat(cx, map.stash, rows_own)?;
        let stash = plane_rows(cx, stash, at, tokens)?;
        let wide = pitch - i64::from(ext.width);
        let mine = if wide == 0 {
            mine
        } else {
            let elem = cx.elem(mine);
            let zero = cx.const_f(elem, 0.0, &[]);
            cx.pad(mine, zero, &[0, 0], &[0, wide], &[0, 0])?
        };
        let next = cx.put_rows(buf, stash, mine, crate::lower::stablehlo::hlo::Combine::Set)?;
        cx.write(buffer, next)
    })
}

impl Run<'_> {
    fn rs_window(&self, op: &'static str, seat: &Seat) -> Result<WindowInputs, Error> {
        let span = self.window().span;
        seat.maps
            .get(&(span.lane_offset, span.lanes, span.row_offset, span.rows))
            .copied()
            .ok_or_else(|| Error::Backend {
                op,
                detail: "the walk runs the recurrence over a window the fire staged no map for"
                    .to_string(),
            })
    }

    fn rs_temp(&self, rows: u32, width: u32, dtype: poem_ir::Dtype) -> Tensor {
        self.handles().root(Root {
            source: Source::Temp,
            dtype,
            rows: rows.max(1),
            width,
        })
    }

    /// The rollback tables of a recurrence over `state`'s row: each lane's
    /// slot of the record piece that row lies in.
    pub(crate) fn rs_committed(&self, seat: &Seat, state: ValueId) -> Committed {
        let record = self.record_of(state);
        Committed {
            replay: seat.replay,
            commit: seat.commit,
            slots: seat.slots[record],
            lane0: self.window().span.lane_offset,
        }
    }

    /// `value`'s rows extended by each lane's replayed buffer rows; the
    /// lane's own rows are stashed into the buffer on the way.
    pub(crate) fn rs_extend(
        &self,
        op: &'static str,
        seat: &Seat,
        value: ValueId,
    ) -> Result<Tensor, Error> {
        let plane = *seat
            .layout
            .in_of
            .get(&value.0)
            .ok_or_else(|| Error::Backend {
                op,
                detail: format!("value {} is no recurrence input this load buffers", value.0),
            })?;
        let map = self.rs_window(op, seat)?;
        let spec = seat.layout.planes[plane];
        let ext = self.rs_temp(map.rows_ext, spec.width, spec.dtype);
        let own = self.tensor(value);
        let (buffer, at) = seat.buffers[plane];
        let tokens = i64::from(seat.page_tokens.max(1));
        extend(self.ctx(), &map, (buffer, at), tokens, own, ext)?;
        Ok(ext)
    }

    /// The extended plane an op of this window lands `value` into.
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
        let map = self.rs_window(op, seat)?;
        let spec = seat.layout.regions[region];
        let ext = self.rs_temp(map.rows_ext, spec.width, spec.dtype);
        seat.ext.borrow_mut().insert(value.0, ext);
        Ok(ext)
    }

    /// The extended plane an earlier op of this window landed `value` into.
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

    /// The own rows of an extended output, landed where the plan reads
    /// `dest`.
    pub(crate) fn rs_land(
        &self,
        op: &'static str,
        seat: &Seat,
        ext: Tensor,
        dest: ValueId,
    ) -> Result<(), Error> {
        let map = self.rs_window(op, seat)?;
        let target = self.tensor(dest);
        self.ctx().emit(&mut |cx| {
            let v = cx.read(ext)?;
            let land = cx.read(map.land)?;
            let all = cx.ty(land).elements();
            let land = cx.reshape(land, &[all])?;
            let land = cx.slice_axis(land, 0, 0, i64::from(target.rows))?;
            let rows = cx.take_rows(v, land)?;
            cx.write(target, rows)
        })
    }
}

#[cfg(test)]
mod tests {
    use engine::fire::{FoldLen, Lineage, RsVerb};
    use engine::rs::LanePlan;
    use poem::{ForwardHybrid, Input, Platform, StateRows, Weight, fact};
    use poem_ir::{ConvOut, Dtype};

    use super::*;
    use crate::bench::{Bench, round_bf16};
    use crate::lower::stablehlo::{lanes, ssm, tensor::RaggedTensor};
    use crate::store::Map;

    const TAPS: usize = 4;
    const PAGE: usize = 16;
    /// Each lane's prompt, then the steps after it.
    const PROMPTS: [usize; 2] = [20, 7];
    const STEPS: usize = 14;
    /// The rows a lane leaves unfolded: what its next fire replays.
    const LAG: usize = 3;

    fn value(i: usize) -> f32 {
        round_bf16(((i * 37) % 101) as f32 / 50.0 - 1.0)
    }

    /// Two lanes of a causal convolution, a prompt then single steps, each
    /// fire replaying the rows its lanes hold back: the rows it answers. The
    /// buffer's rows lie `pitch` wide, a slot of the state `slot` elements,
    /// neither's padding ever a value to read. Each fire's reading holds its
    /// rows back in the plane `planes` names it, by turns. `None` without a
    /// device.
    fn replayed(
        epilogue: ConvOut,
        width: usize,
        pitch: usize,
        slot: usize,
        planes: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        let rows = |lane: usize| PROMPTS[lane] + STEPS;
        let x = |lane: usize, row: usize, c: usize| value((lane * 1000 + row) * width + c);
        let w: Vec<f32> = (0..width * TAPS).map(|i| value(i + 5000)).collect();
        // Each lane's buffer slots, out of order; a slot is every other
        // block of the plane, from the second.
        let pages = [vec![4u32, 1, 5], vec![0, 3, 2]];
        let at = Map {
            stride: 2,
            offset: 1,
        };
        let kept = planes.iter().max().map_or(0, |last| last + 1);
        let mut buffers = vec![vec![64.0f32; 12 * PAGE * pitch]; kept];
        let mut state = vec![64.0f32; 3 * slot];
        let seats = [2usize, 0];
        for seat in seats {
            state[seat * slot..seat * slot + TAPS * width].fill(0.0);
        }
        let mut out = vec![Vec::new(), Vec::new()];
        let (mut have, mut folded) = ([0usize; 2], [0usize; 2]);
        for fire in 0..=STEPS {
            let buffer = &mut buffers[planes[fire % planes.len()]];
            let own = [0, 1].map(|lane| if fire == 0 { PROMPTS[lane] } else { 1 });
            let plans: Vec<LanePlan> = [0, 1]
                .map(|lane| {
                    let end = have[lane] + own[lane];
                    let verb = RsVerb::Buffer {
                        pages: pages[lane].clone(),
                        base: 0,
                        folded: folded[lane] as u32,
                        fold: FoldLen::Host((end - LAG - folded[lane]) as u32),
                        lineage: Lineage::Set,
                    };
                    LanePlan::of(&verb, own[lane] as u32, have[lane] as u32, None, None).unwrap()
                })
                .into();
            let indptr = [0, own[0] as i32, (own[0] + own[1]) as i32];
            let map = crate::rs::WindowMap::of(&plans, &indptr, 0, PAGE as u32, Some(32)).unwrap();
            let fed: Vec<f32> = (0..2)
                .flat_map(|lane| (0..own[lane]).map(move |row| (lane, row)))
                .flat_map(|(lane, row)| (0..width).map(move |c| (lane, row, c)))
                .map(|(lane, row, c)| x(lane, have[lane] + row, c))
                .collect();

            let mut b = Bench::new();
            let (wide, total) = (width as u32, (own[0] + own[1]) as u32);
            let ints = |b: &mut Bench, v: &[i32]| b.i32(v.len() as u32, 1, v);
            let staged = WindowInputs {
                rows_ext: map.rows_ext,
                from_buffer: ints(&mut b, &map.from_buffer),
                buffer_row: ints(&mut b, &map.buffer_row),
                own_row: ints(&mut b, &map.own_row),
                stash: ints(&mut b, &map.stash),
                land: ints(&mut b, &map.land),
            };
            let own_t = b.bf16(total, wide, &fed);
            let buffer_t = b.bf16((12 * PAGE) as u32, pitch as u32, buffer);
            let ext = b.zeros(Dtype::Bf16, map.rows_ext, wide);
            let y = b.zeros(Dtype::Bf16, map.rows_ext, wide);
            let state_t = b.bf16(3, slot as u32, &state);
            let w_t = b.bf16(wide, TAPS as u32, &w);
            let indptr_t = ints(&mut b, &indptr);
            let replay = ints(&mut b, &[0, 1].map(|lane| plans[lane].replay as i32));
            let commit = ints(&mut b, &[0, 1].map(|lane| plans[lane].commit as i32));
            let slots = ints(&mut b, &seats.map(|seat| seat as i32));
            let ran = b
                .run(|ctx| {
                    extend(ctx, &staged, (buffer_t, at), PAGE as i64, own_t, ext)?;
                    crate::lower::lower(ctx, |l| {
                        let seat = lanes::Committed {
                            replay: l.read(replay)?,
                            commit: l.read(commit)?,
                            slots: l.read(slots)?,
                            lane0: 0,
                        };
                        let (x, indptr) = (l.read(ext)?, l.read(indptr_t)?);
                        let (w, bank) = (l.read(w_t)?, l.read(state_t)?);
                        let (taps, to) = (TAPS as u32, y.landing());
                        let (rows, next) = ssm::causal_conv1d_committed(
                            l.f(),
                            x,
                            indptr,
                            seat,
                            w,
                            None,
                            bank,
                            taps,
                            1,
                            epilogue,
                            to,
                        )?;
                        l.land(y, rows)?;
                        l.land(state_t, next)
                    })
                })
                .unwrap();
            if !ran {
                return None;
            }
            (*buffer, state) = (b.read_f32(buffer_t), b.read_f32(state_t));
            let y = b.read_f32(y);
            for lane in 0..2 {
                for row in indptr[lane]..indptr[lane + 1] {
                    let from = map.land[row as usize] as usize * width;
                    out[lane].extend(&y[from..from + width]);
                }
                have[lane] += own[lane];
                folded[lane] = have[lane] - LAG;
            }
        }
        assert_eq!(have, [rows(0), rows(1)]);
        // The slot of neither lane holds what it held.
        assert!(state[slot..2 * slot].iter().all(|v| *v == 64.0));
        Some(out)
    }

    /// Buffered rows laid wider than they are, and a state's block padded
    /// past its stride, answer bit for bit what they do laid as they are, and
    /// what the lanes' whole rows do in one fire that buffers nothing: under
    /// a SiLU, with the input added back, and plain.
    #[test]
    fn padded_rows_and_states_replay_what_they_hold() {
        for epilogue in [ConvOut::Silu, ConvOut::Residual, ConvOut::Plain] {
            for width in [16usize, 8] {
                if !replays_as_whole(epilogue, width) {
                    return;
                }
            }
        }
    }

    /// One state, stepped by two readings, each over rows of its own.
    struct Readings;

    impl ForwardHybrid for Readings {
        fn states(&self) -> StateRows {
            let mut states = StateRows::new();
            states.state("taps", [TAPS as u64, 16], Dtype::Bf16);
            states
        }

        fn forward(&self, inputs: Input) {
            let readings = ["one", "other"];
            inputs.recorder().declare_switch("reading", &readings);
            let table = Weight::sym("embed", [16, 16], Dtype::Bf16);
            let w = Weight::sym("w", [16, TAPS as u64], Dtype::Bf16);
            for name in readings {
                let arm = inputs.on(fact::switch_is("reading", name));
                let x = poem::ops::gather::embed(&arm.tokens(), &table, 16);
                let y = poem::ops::ssm::causal_conv1d(&x, &w, None, arm.state("taps"), TAPS as u32);
                poem::output(name, &y, None);
            }
        }
    }

    /// The rows a fire of one reading leaves unfolded are the rows the next
    /// replays, of whichever reading: fires that take the two by turns answer
    /// what one reading alone does.
    #[test]
    fn a_state_two_readings_step_replays_its_rows_in_either() {
        let trace = poem::trace_hybrid("two readings", &Readings, Platform::Xla);
        let layout = crate::rs::Layout::read(&trace).unwrap().unwrap();
        let planes: Vec<usize> = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                poem_ir::Operation::Ssm(poem_ir::Ssm::CausalConv1d { x, .. }) => {
                    Some(layout.in_of[&x.0])
                }
                _ => None,
            })
            .collect();
        assert_eq!(planes.len(), 2, "a convolution a reading");
        let fired = |planes: &[usize]| replayed(ConvOut::Silu, 16, 16, TAPS * 16, planes);
        let Some(alone) = fired(&planes[..1]) else {
            return;
        };
        assert_eq!(fired(&planes).unwrap(), alone);
        assert_eq!(fired(&[planes[1], planes[0]]).unwrap(), alone);
    }

    /// `false` without a device.
    fn replays_as_whole(epilogue: ConvOut, width: usize) -> bool {
        let stride = TAPS * width;
        let Some(plain) = replayed(epilogue, width, width, stride, &[0]) else {
            return false;
        };
        // (each padding on its own under the SiLU alone)
        let padded = [
            (width + 8, stride + 32),
            (width + 8, stride),
            (width, stride + 32),
        ];
        let cases = if epilogue == ConvOut::Silu { 3 } else { 1 };
        for &(pitch, slot) in &padded[..cases] {
            let got = replayed(epilogue, width, pitch, slot, &[0]).unwrap();
            assert_eq!(got, plain, "{epilogue:?} {pitch} {slot}");
        }
        let rows = PROMPTS.map(|prompt| prompt + STEPS);
        let total = rows[0] + rows[1];
        let whole: Vec<f32> = (0..2)
            .flat_map(|lane| (0..rows[lane] * width).map(move |i| (lane, i)))
            .map(|(lane, i)| value(lane * 1000 * width + i))
            .collect();
        let w: Vec<f32> = (0..width * TAPS).map(|i| value(i + 5000)).collect();
        let mut b = Bench::new();
        let x = b.bf16(total as u32, width as u32, &whole);
        let indptr = b.i32(3, 1, &[0, rows[0] as i32, total as i32]);
        let seats: Vec<i32> = (0..total).map(|row| i32::from(row >= rows[0])).collect();
        let seats = b.i32(total as u32, 1, &seats);
        let w = b.bf16(width as u32, TAPS as u32, &w);
        let bank = b.zeros(Dtype::Bf16, 2, stride as u32);
        let y = b.zeros(Dtype::Bf16, total as u32, width as u32);
        b.run(|ctx| {
            crate::lower::lower(ctx, |l| {
                let x = RaggedTensor {
                    data: l.read(x)?,
                    indptr: l.read(indptr)?,
                };
                let (w, held, seats) = (l.read(w)?, l.read(bank)?, l.read(seats)?);
                let (taps, to) = (TAPS as u32, y.landing());
                let adds = epilogue == ConvOut::Residual;
                let (rows, next) = if epilogue == ConvOut::Silu {
                    ssm::causal_conv1d_chunked(l.f(), x, w, None, held, seats, taps, 1, to)?
                } else {
                    ssm::short_conv_chunked(l.f(), x, w, None, held, seats, taps, adds, to)?
                };
                l.land(y, rows)?;
                l.land(bank, next)
            })
        })
        .unwrap();
        assert_eq!(b.read_f32(y), plain.concat(), "{epilogue:?} {width}");
        true
    }
}
