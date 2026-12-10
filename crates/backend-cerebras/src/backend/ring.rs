//! A program's ring of seats: Pie's lanes over the sequences it holds at once. A launch passes
//! every seat; a seat can't go back, so a lane whose rows leave what its seat ran restarts it from
//! position 0, its history forced.

use std::collections::HashMap;

use engine::program::InstanceId;

use super::kv::Cached;
use crate::wafer;

/// The most laps a launch runs past its rows.
const MAX_RING_LAPS: usize = 32;

/// The laps a launch seating a lane runs past its rows: its first token straight back.
const JOIN_LAPS: usize = 1;

/// The most laps a launch runs on while a seat's lane waits on a draw that ran once (a prompt's
/// last): its next draw's want comes once the launch is back, and its seat runs nothing till then.
const ONCE_LAPS: usize = 2;

/// A lane's rows in a fire: every token to its last row, and the positions whose logits are read
/// (none: the argmax after the last).
pub(super) struct Want {
    pub(super) slot: u32,
    pub(super) instance: Option<InstanceId>,
    pub(super) fed: Vec<u32>,
    pub(super) logits: Vec<usize>,
    /// The most rows the lane runs past `fed` ([`engine::fire::Lane::rows_left`]; none: not
    /// known).
    pub(super) left: Option<usize>,
    /// Its rows' draw where the wafer draws it other than by the argmax.
    pub(super) sample: Option<wafer::Draw>,
}

/// What a lane's want was answered with.
#[derive(Default)]
pub(super) struct Got {
    pub(super) argmax: Option<u32>,
    pub(super) logits: Vec<Vec<f32>>,
}

#[derive(Default)]
struct Lane {
    /// The tokens run and the argmax after each, as the host was told.
    known: Cached,
    instance: Option<InstanceId>,
    /// The fire it last asked rows in.
    fired: u64,
    /// The rows it last asked.
    asked: usize,
    /// The positions past which it runs no row, as it last said (none: not known).
    end: Option<usize>,
    /// The draw its known rows were drawn by (none: the argmax).
    sample: Option<wafer::Draw>,
}

/// One seat's passes of the launch out: its lane, the position and token they start from, the
/// tokens forced after, and the rows it streams ahead of the laps.
struct Run {
    slot: u32,
    pos: usize,
    first: u32,
    force: Vec<u32>,
    stream: usize,
}

#[derive(Clone, Copy, Default)]
struct Seat {
    lane: Option<u32>,
    /// The wafer holds the lane's known rows here (no other sequence ran since).
    holds: bool,
    /// The lane and the row its last run landed at: a run on from there finds the seat's draw
    /// state as that run left it.
    end: Option<(u32, usize)>,
}

/// The seats' shared KV pool: its positions, and each seat's window in it (first position,
/// positions); `sent` once the wafer was told them.
struct Pool {
    size: usize,
    wins: Vec<(usize, usize)>,
    sent: bool,
}

/// A seat's window when it has no lane: no positions (the wafer writes none of its KV).
const IDLE: (usize, usize) = (0, 0);

/// The pool's free stretches (from, to) past the windows of the seats `of` takes.
fn gaps(wins: &[(usize, usize)], size: usize, of: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut taken: Vec<(usize, usize)> = (0..wins.len())
        .filter(|&k| of(k))
        .map(|k| wins[k])
        .collect();
    taken.sort_unstable();
    let (mut gaps, mut at) = (Vec::new(), 0);
    for &(b, n) in &taken {
        gaps.push((at, b));
        at = at.max(b + n);
    }
    gaps.push((at, size));
    gaps
}

/// Each seat's window: (first position, positions).
type Windows = Vec<(usize, usize)>;

/// Seat `j`'s window grown to at least `floor` positions (as much of `want` as fits), from `at`
/// or the widest free stretch, the `movable` seats in its way moved: the windows, the rows the
/// moved seats held, and the stretch it grows in.
#[allow(clippy::too_many_arguments)]
fn make_room(
    wins: &[(usize, usize)],
    j: usize,
    movable: &dyn Fn(usize) -> bool,
    held: &dyn Fn(usize) -> usize,
    at: Option<usize>,
    (floor, want, least): (usize, usize, usize),
    size: usize,
) -> Option<(Windows, usize, usize)> {
    let m = wins.len();
    let open = gaps(wins, size, |k| k != j && !movable(k));
    let (a, b) = match at {
        Some(base) => open
            .iter()
            .find(|&&(a, b)| a <= base && base < b)
            .map(|&(_, b)| (base, b))?,
        None => open
            .iter()
            .copied()
            .filter(|&(a, b)| a < b)
            .max_by_key(|&(a, b)| b - a)?,
    };
    let fit = |n: usize| {
        let mut placed = wins.to_vec();
        placed[j] = (a, n);
        let (mut cost, mut done) = (0, vec![false; m]);
        for k in (0..m).filter(|&k| k != j && movable(k)) {
            let fixed = |o: usize| o != k && (!movable(o) || o == j || done[o]);
            let (c, mut l) = placed[k];
            let over = (0..m)
                .filter(|&o| fixed(o))
                .any(|o| c < placed[o].0 + placed[o].1 && placed[o].0 < c + l);
            if over {
                if held(k) == 0 {
                    l = l.min(least);
                }
                let room = gaps(&placed, size, fixed);
                let &(s, _) = room.iter().find(|&&(s, e)| s + l <= e)?;
                placed[k] = (s, l);
                cost += held(k);
            }
            done[k] = true;
        }
        Some((placed, cost, b - a))
    };
    let n = want.min(b - a);
    // (n, then shorter in sixteenths down to floor)
    (0..=16)
        .rev()
        .filter(|_| n >= floor)
        .map(|k| floor + (n - floor) * k / 16)
        .find_map(fit)
}

pub(super) struct Ring {
    positions: usize,
    pool: Option<Pool>,
    /// The laps a launch may run, and those past a lane's rows it runs at most.
    most: usize,
    ahead: usize,
    seats: Vec<Seat>,
    lanes: HashMap<u32, Lane>,
    fires: u64,
    out: Option<Vec<Option<Run>>>,
    /// The want whose logits the launch out reads (an index into the rows' wants).
    reading: Option<usize>,
    /// The seat whose row the launch out ends on, its logits read.
    reader: Option<usize>,
    /// Whether a seat may go back to a row it ran ([`Ring::rewinding`]).
    rewinds: bool,
}

impl Ring {
    /// `pool`: the seats' shared KV pool, (positions, rows); every seat starts with no window.
    pub(super) fn new(
        seats: usize,
        positions: usize,
        cap: usize,
        ahead: usize,
        pool: Option<(usize, usize)>,
    ) -> Ring {
        let most = (cap / seats).max(1);
        let pool = pool.map(|(size, rows)| Pool {
            size: size / rows * rows,
            wins: vec![IDLE; seats],
            sent: false,
        });
        let positions = pool.as_ref().map_or(positions, |p| positions.min(p.size));
        Ring {
            positions,
            pool,
            most,
            ahead: ahead.clamp(1, most),
            seats: vec![Seat::default(); seats],
            lanes: HashMap::new(),
            fires: 0,
            out: None,
            reading: None,
            reader: None,
            rewinds: false,
        }
    }

    /// Lets a seat go back to a row it ran: a model of no recurrent state (its attention reads
    /// no entry past the row, the ones it ran written over as it runs them again).
    pub(super) fn rewinding(mut self, rewinds: bool) -> Ring {
        self.rewinds = rewinds;
        self
    }

    /// The positions a sequence may reach on a seat.
    pub(super) fn positions(&self) -> usize {
        self.positions
    }

    pub(super) fn seats(&self) -> u32 {
        u32::try_from(self.seats.len()).unwrap_or(u32::MAX)
    }

    /// Pie's pages on a shared pool: (a page's positions, pages), `page` positions a page.
    pub(super) fn pool_pages(&self, page: u32) -> Option<(u32, u32)> {
        let p = self.pool.as_ref()?;
        Some((page, u32::try_from(p.size).ok()? / page.max(1)))
    }

    /// The positions seat `j` may run: its window's, else a seat's.
    fn room(&self, j: usize) -> usize {
        self.pool
            .as_ref()
            .map_or(self.positions, |p| p.wins[j].1.min(self.positions))
    }

    /// The pool's windows for `needs` (a lane, the positions its seat runs to, whether it must):
    /// a window too small grows in place, else moves to a free stretch, else (`must`) every
    /// window is laid out again; a moved window's seat starts again from position 0.
    fn place(&mut self, needs: &[(u32, usize, bool)]) -> Result<(), String> {
        let Some(pool) = self.pool.as_ref() else {
            return Ok(());
        };
        let size = pool.size;
        let m = self.seats.len();
        let cap = self.positions.min(size);
        let even = size / m;
        let least = self.most.max(even).min(cap);
        let mut wins = pool.wins.clone();
        let idle = |k: usize, wins: &Windows| {
            let s = self.seats[k];
            let asks = s.lane.is_some_and(|l| needs.iter().any(|w| w.0 == l));
            wins[k].1 == 0
                || (!asks
                    && s.lane
                        .filter(|_| s.holds)
                        .is_none_or(|l| self.lane(l).is_empty()))
        };
        for k in 0..m {
            if idle(k, &wins) {
                wins[k] = IDLE;
            }
        }
        for &(slot, need, must) in needs {
            let Some(j) = self.seat_of(slot) else {
                continue;
            };
            if wins[j].1 >= need {
                continue;
            }
            if need > cap {
                return Err(format!(
                    "slot {slot} holds {need} positions, a seat at most {cap}"
                ));
            }
            let floor = need.min(cap);
            let want = (2 * need).max(least).min(cap);
            let held = |k: usize| {
                let s = self.seats[k];
                s.lane.filter(|_| s.holds).map_or(0, |l| self.lane(l).len())
            };
            let mine = held(j);
            let free = |k: usize| held(k) == 0;
            let cheap = |k: usize| held(k) < mine;
            // the fewest rows run again: grown in place, else moved
            let tries: [(&dyn Fn(usize) -> bool, bool); 3] =
                [(&free, true), (&cheap, true), (&free, false)];
            let best = tries
                .into_iter()
                .filter_map(|(movable, here)| {
                    let at = here.then_some(wins[j].0);
                    let (placed, cost, room) =
                        make_room(&wins, j, movable, &held, at, (floor, want, least), size)?;
                    let again = if here { 0 } else { mine } + if room < cap { room } else { 0 };
                    Some(((cost + again, std::cmp::Reverse(room)), placed))
                })
                .min_by_key(|t| t.0);
            if let Some((_, placed)) = best {
                wins = placed;
                continue;
            }
            if !must {
                continue;
            }
            // every window again from the start, the asking seat last
            let held = |k: usize, (idle, low): (bool, bool)| {
                let n = match self.seats[k].lane {
                    _ if k == j => floor,
                    Some(l) => needs
                        .iter()
                        .find(|w| w.0 == l && w.2)
                        .map_or(if idle { self.lane(l).len() } else { 0 }, |w| w.1),
                    None => 0,
                };
                let low = if low { least } else { 1 };
                if n == 0 { 0 } else { n.max(low).min(cap) }
            };
            let fits = |t| (0..m).map(|k| held(k, t)).sum::<usize>() <= size;
            let idle = [(true, true), (false, true), (true, false)]
                .into_iter()
                .find(|&t| fits(t))
                .unwrap_or((false, false));
            let mut at = 0;
            for k in (0..m).filter(|&k| k != j).chain([j]) {
                let n = held(k, idle);
                wins[k] = (at, n);
                at += n;
            }
            if at > size {
                return Err(format!(
                    "the seats' windows take {at} positions of a pool of {size}"
                ));
            }
            wins[j].1 += want.saturating_sub(wins[j].1).min(size - at);
        }
        for k in 0..m {
            if idle(k, &wins) {
                wins[k] = IDLE;
            }
        }
        let pool = self.pool.as_mut().expect("a pool");
        for (k, (w, was)) in wins.iter().zip(&pool.wins).enumerate() {
            if w.0 != was.0 || w.1 < was.1 {
                self.seats[k].holds = false;
            }
            pool.sent &= w == was;
        }
        pool.wins = wins;
        Ok(())
    }

    fn lane(&self, slot: u32) -> &[u32] {
        self.lanes.get(&slot).map_or(&[], |l| &l.known.tokens)
    }

    /// Whether a lane of `instance` is on the ring.
    pub(super) fn holds(&self, instance: InstanceId) -> bool {
        self.lanes.values().any(|l| l.instance == Some(instance))
    }

    /// Whether a seat holds no lane.
    pub(super) fn free(&self) -> bool {
        self.seats.iter().any(|s| s.lane.is_none())
    }

    fn seat_of(&self, slot: u32) -> Option<usize> {
        self.seats.iter().position(|s| s.lane == Some(slot))
    }

    /// The argmax after `fed`, where the ring ran it for lane `slot`.
    fn known(&self, slot: u32, fed: &[u32]) -> Option<u32> {
        let l = self.lanes.get(&slot)?;
        if fed.is_empty() || !l.known.tokens.starts_with(fed) {
            return None;
        }
        l.known.argmax[fed.len() - 1]
    }

    /// Where lane `slot`'s seat runs `fed` from: the end of what it ran, else position 0.
    fn from(&self, slot: u32, fed: &[u32]) -> usize {
        let ran = self.lane(slot);
        let holds = self.seat_of(slot).is_some_and(|j| self.seats[j].holds);
        if holds && ran.len() < fed.len() && fed.starts_with(ran) {
            ran.len()
        } else {
            0
        }
    }

    /// The laps a launch runs past its rows: [`MAX_RING_LAPS`] (its lanes' frames end sooner,
    /// but the next comes straight after; where a lane's rows end, `last_laps` stops it).
    fn bound(&self) -> usize {
        MAX_RING_LAPS.min(self.ahead)
    }

    /// The laps past which no seat's lane runs a row, from where the next launch starts each
    /// (`wants` its rows); none where a seat's lane states no last row.
    fn last_laps(&self, wants: &[(u32, &[u32], bool)]) -> Option<usize> {
        self.seats
            .iter()
            .filter_map(|s| s.lane.map(|slot| (slot, s.holds)))
            .map(|(slot, holds)| {
                let from = match wants.iter().find(|w| w.0 == slot) {
                    Some(w) => self.from(slot, w.1),
                    None if holds => self.lane(slot).len(),
                    // (a seat that doesn't hold its lane runs it on no further)
                    None => return Some(0),
                };
                let end = self.lanes.get(&slot)?.end?;
                Some(end.saturating_sub(from))
            })
            .try_fold(0, |most, left| left.map(|l| most.max(l)))
    }

    /// Seats the lanes `slots`: each unseated one takes the seat whose lane fired longest ago.
    fn seat(&mut self, slots: &[u32]) {
        for &slot in slots {
            if self.seat_of(slot).is_some() {
                continue;
            }
            let fired = |s: &Seat| {
                s.lane
                    .map_or(0, |l| self.lanes.get(&l).map_or(0, |l| l.fired))
            };
            let free = (0..self.seats.len())
                .filter(|&j| self.seats[j].lane.is_none_or(|l| !slots.contains(&l)))
                .min_by_key(|&j| fired(&self.seats[j]));
            if let Some(j) = free {
                self.seats[j] = Seat {
                    lane: Some(slot),
                    holds: false,
                    end: None,
                };
            }
        }
    }

    /// The next launch, running `wants`' rows and every other seat on: to the first want that
    /// reads logits where one launch reaches it, else past the rows.
    fn launch(&mut self, wants: &[(u32, &[u32], bool)]) -> Result<wafer::Launch, String> {
        let m = self.seats.len();
        let wants = &wants[..wants.len().min(m)];
        let slots: Vec<u32> = wants.iter().map(|w| w.0).collect();
        let joins = slots.iter().any(|&s| self.seat_of(s).is_none());
        self.seat(&slots);
        let laps = if joins { JOIN_LAPS } else { self.bound() };
        let mut needs: Vec<(u32, usize, bool)> =
            wants.iter().map(|w| (w.0, w.1.len(), true)).collect();
        for s in &self.seats {
            if let (Some(slot), true) = (s.lane, s.holds)
                && !slots.contains(&slot)
            {
                // (no further than past the rows it asked, nor past its last row)
                let on = self.lane(slot).len() + laps;
                let asked = self.lanes.get(&slot).map_or(0, |l| l.asked);
                let end = self.lanes.get(&slot).and_then(|l| l.end);
                if on <= self.positions
                    && on <= asked + self.ahead + laps
                    && end.is_none_or(|e| self.lane(slot).len() < e)
                {
                    needs.push((slot, on, false));
                }
            }
        }
        self.place(&needs)?;
        let from = |s: &Ring, slot| {
            wants
                .iter()
                .find(|w| w.0 == slot)
                .map(|w| (w.1, s.from(slot, w.1)))
        };
        // each want's rows but its last streamed ahead of the laps, leaving the launch a lap
        let mut stream = vec![0usize; m];
        let mut budget = (self.most * m).saturating_sub(m);
        for w in wants {
            if let Some(j) = self.seat_of(w.0) {
                let from = self.from(w.0, w.1);
                stream[j] = (w.1.len() - from).saturating_sub(1).min(budget);
                stream[j] = stream[j].min(self.room(j).saturating_sub(from + 1));
                budget -= stream[j];
            }
        }
        let streamed = |s: &Ring, slot| s.seat_of(slot).map_or(0, |j| stream[j]);
        let sum: usize = stream.iter().sum();
        let need = wants
            .iter()
            .map(|w| w.1.len() - self.from(w.0, w.1) - streamed(self, w.0))
            .max();
        let room = wants
            .iter()
            .filter_map(|w| {
                let j = self.seat_of(w.0)?;
                Some(self.room(j) - self.from(w.0, w.1) - stream[j])
            })
            .min();
        // (the launch ends on the first want's last row read)
        let read = wants
            .iter()
            .filter(|w| w.2)
            .filter_map(|w| {
                let j = self.seat_of(w.0)?;
                let laps = w.1.len() - self.from(w.0, w.1) - stream[j];
                Some(((laps - 1) * m + j, (j, laps)))
            })
            .min()
            .map(|r| r.1);
        self.reader = read.map(|r| r.0);
        let mut passes = 0;
        let mut reads = false;
        if let Some((j, laps)) = read {
            let most = (self.most - sum.div_ceil(m)).min(room.unwrap_or(self.positions));
            reads = laps <= most;
            passes = sum
                + if reads {
                    (laps - 1) * m + j + 1
                } else {
                    most * m
                };
        }
        if passes == 0 {
            let mut laps = laps.max(need.unwrap_or(0)).min(self.ahead);
            laps = laps.min(room.unwrap_or(laps));
            // (no further than the seats' lanes' last rows, where each states its own)
            if let Some(most) = self.last_laps(wants) {
                laps = laps.min(most.max(need.unwrap_or(0)));
            }
            // (a seat's lane drawn by a draw that runs once: back soon for its next want)
            let once = self.seats.iter().any(|s| {
                s.lane.and_then(|slot| self.lanes.get(&slot)).is_some_and(
                    |l| matches!(&l.sample, Some(wafer::Draw::Vm(vm)) if vm.placed.once),
                )
            });
            if once {
                laps = laps.min(ONCE_LAPS.max(need.unwrap_or(0)));
            }
            for (j, s) in self.seats.iter().enumerate() {
                if let (Some(slot), true) = (s.lane, s.holds)
                    && !slots.contains(&slot)
                {
                    // (a launch running on alone stops where a window is full)
                    match self.room(j).saturating_sub(self.lane(slot).len()) {
                        0 if wants.is_empty() && self.lane(slot).len() < self.positions => laps = 0,
                        0 => {}
                        left => laps = laps.min(left),
                    }
                }
            }
            passes = sum + laps.min(self.most - sum.div_ceil(m)) * m;
        }
        let mut launch = wafer::Launch {
            first: vec![0; m],
            pos: vec![0; m],
            force: vec![Vec::new(); m],
            passes,
            logits: reads,
            windows: None,
            stream: stream.clone(),
            draw: vec![None; m],
        };
        // (none to run on: nothing out)
        if passes == 0 && wants.is_empty() {
            return Ok(launch);
        }
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let laps = stream[j] + (passes - sum + m - 1 - j) / m;
            let seat = self.seats[j];
            let run = seat.lane.filter(|_| laps > 0).and_then(|slot| {
                if let Some((fed, pos)) = from(self, slot) {
                    let end = fed.len().min(pos + laps);
                    return Some(Run {
                        slot,
                        pos,
                        first: fed[pos],
                        force: fed[pos + 1..end].to_vec(),
                        stream: stream[j],
                    });
                }
                let k = &self.lanes.get(&slot)?.known;
                let on = seat.holds && k.tokens.len() + laps <= self.room(j);
                on.then_some(Run {
                    slot,
                    pos: k.tokens.len(),
                    first: k.argmax.last().copied().flatten()?,
                    force: Vec::new(),
                    stream: 0,
                })
            });
            self.seats[j].holds = if laps > 0 { run.is_some() } else { seat.holds };
            if let Some(run) = &run {
                launch.draw[j] = self.lanes.get(&run.slot).and_then(|l| l.sample.clone());
                if let Some(wafer::Draw::Vm(vm)) = &mut launch.draw[j] {
                    vm.fresh = seat.end != Some((run.slot, run.pos));
                }
                launch.first[j] = run.first;
                launch.pos[j] = run.pos;
                launch.force[j].clone_from(&run.force);
                self.lanes
                    .entry(run.slot)
                    .or_default()
                    .known
                    .truncate(run.pos);
            }
            // (a seat running no lane's rows has no window)
            if let Some(p) = self.pool.as_mut().filter(|_| laps > 0 && run.is_none()) {
                p.sent &= p.wins[j] == IDLE;
                p.wins[j] = IDLE;
            }
            out.push(run);
        }
        launch.windows = self.pool.as_mut().filter(|p| !p.sent).map(|p| {
            p.sent = true;
            p.wins.clone()
        });
        self.out = Some(out);
        Ok(launch)
    }

    /// The launch out landed with `winners`, every pass's argmax.
    fn land(&mut self, winners: &[u32]) {
        let m = self.seats.len();
        let out = self.out.take().unwrap_or_default();
        let stream: Vec<usize> = out
            .iter()
            .map(|r| r.as_ref().map_or(0, |r| r.stream))
            .collect();
        let order = crate::artifact::seat_rows(m, &stream, winners.len());
        for (j, run) in out.into_iter().enumerate() {
            let Some(run) = run.filter(|r| self.seats[j].lane == Some(r.slot)) else {
                continue;
            };
            let Some(lane) = self.lanes.get_mut(&run.slot) else {
                continue;
            };
            let rows = order.iter().zip(winners).filter(|((s, _), _)| *s == j);
            // (a lane cut back while the launch ran: its rows are not the lane's, the seat ends
            // past them)
            if lane.known.tokens.len() != run.pos {
                self.seats[j].end = Some((run.slot, run.pos + rows.count()));
                continue;
            }
            let mut token = run.first;
            for (lap, (_, &best)) in rows.enumerate() {
                lane.known.tokens.push(token);
                lane.known.argmax.push(Some(best));
                token = run.force.get(lap).copied().unwrap_or(best);
            }
            self.seats[j].end = Some((run.slot, lane.known.tokens.len()));
        }
    }

    /// The launch out failed: what the seats hold is not known.
    fn lost(&mut self) {
        self.out = None;
        self.reading = None;
        self.lanes.clear();
        self.seats.fill(Seat::default());
        if let Some(p) = self.pool.as_mut() {
            p.sent = false;
        }
    }

    /// The lanes `instance` fired last are done: their seats are free.
    pub(super) fn close(&mut self, instance: InstanceId) {
        let done = |l: &Lane| l.instance == Some(instance);
        // (a freed seat's window shrinks to an even share)
        let m = self.seats.len();
        let keep = self
            .pool
            .as_ref()
            .map(|p| (p.size / m).min(self.positions).max(self.most));
        for (j, s) in self.seats.iter_mut().enumerate() {
            if s.lane.is_some_and(|l| self.lanes.get(&l).is_some_and(done)) {
                *s = Seat::default();
                if let (Some(p), Some(keep)) = (self.pool.as_mut(), keep)
                    && p.wins[j].1 > keep
                {
                    p.wins[j].1 = keep;
                    p.sent = false;
                }
            }
        }
        self.lanes.retain(|_, l| !done(l));
    }

    /// Whether a seat's lane among `wants` is within a launch of its last row run.
    fn runs_low(&self, wants: &[Want]) -> bool {
        wants.iter().any(|w| {
            let ran = self.lane(w.slot).len();
            let seat = self.seat_of(w.slot);
            let holds = seat.is_some_and(|j| self.seats[j].holds);
            holds && seat.is_some_and(|j| ran < self.room(j)) && ran <= w.fed.len() + self.ahead
        })
    }

    /// Runs a fire's `wants` on `dev`: each one's answer.
    #[cfg(test)]
    pub(super) fn rows(
        &mut self,
        dev: &mut dyn Dev,
        wants: &[Want],
        ahead: bool,
    ) -> Result<Vec<Got>, String> {
        let mut got = self.begin(wants)?;
        self.run(dev, wants, &mut got, true)?;
        self.end(dev, wants, ahead)?;
        Ok(got)
    }

    /// A fire's `wants` taken on: each one's answer, none yet.
    pub(super) fn begin(&mut self, wants: &[Want]) -> Result<Vec<Got>, String> {
        self.fires += 1;
        for w in wants {
            if w.fed.len() > self.positions {
                return Err(format!(
                    "slot {} fires position {} and a seat of the wafer program holds {}",
                    w.slot,
                    w.fed.len() - 1,
                    self.positions
                ));
            }
            let lane = self.lanes.entry(w.slot).or_default();
            lane.fired = self.fires;
            lane.asked = w.fed.len();
            lane.end = w.left.map(|left| w.fed.len() + left);
            // (a draw that runs once draws no row past the want's: the ring runs none)
            if let Some(wafer::Draw::Vm(vm)) = &w.sample
                && vm.placed.once
            {
                lane.end = Some(lane.end.map_or(w.fed.len(), |e| e.min(w.fed.len())));
            }
            lane.instance = w.instance.or(lane.instance);
            // (rows drawn by another draw than the want's are not its: a seat that ran its row
            // can't go back, so it starts again from 0)
            // (a Gumbel draw at the same scale is the same draw whatever its key: rows drawn
            // under another key are as good a sample, each row's noise its own)
            let same = match (&lane.sample, &w.sample) {
                (Some(wafer::Draw::Gumbel(a)), Some(wafer::Draw::Gumbel(b))) => a.scale == b.scale,
                (a, b) => a == b,
            };
            if lane.sample != w.sample {
                lane.sample = w.sample.clone();
                if !same && lane.known.tokens.len() >= w.fed.len() {
                    // (the rows the want feeds hold, but its last: the draw changed reads
                    // from there; a seat that can't go back runs them all again from 0)
                    let keep = if self.rewinds {
                        lane.known
                            .tokens
                            .iter()
                            .zip(&w.fed)
                            .take_while(|(a, b)| a == b)
                            .count()
                            .min(w.fed.len().saturating_sub(1))
                    } else {
                        0
                    };
                    lane.known.truncate(keep);
                }
            }
        }
        Ok(wants.iter().map(|_| Got::default()).collect())
    }

    /// Runs `wants` on, their answers into `got`: whether every one is answered, else (`wait`
    /// false) a launch of theirs is out, to run on once it lands.
    pub(super) fn run(
        &mut self,
        dev: &mut dyn Dev,
        wants: &[Want],
        got: &mut [Got],
        wait: bool,
    ) -> Result<bool, String> {
        if self.reading.is_none() {
            self.take(dev, false)?;
        }
        loop {
            if self.out.is_some() && self.reading.is_some() {
                if !self.landed(dev, got, wait)? {
                    return Ok(false);
                }
                continue;
            }
            // each lane's rows still to run, up to the next whose logits are read
            let mut open: Vec<usize> = Vec::new();
            let mut rows: Vec<(u32, &[u32], bool)> = Vec::new();
            for (i, w) in wants.iter().enumerate() {
                if let Some(&at) = w.logits.get(got[i].logits.len()) {
                    open.push(i);
                    rows.push((w.slot, &w.fed[..=at], true));
                } else if !w.logits.is_empty() || got[i].argmax.is_some() {
                } else if let Some(token) = self.known(w.slot, &w.fed) {
                    got[i].argmax = Some(token);
                } else {
                    open.push(i);
                    rows.push((w.slot, &w.fed, false));
                }
            }
            if rows.is_empty() {
                return Ok(true);
            }
            if self.out.is_some() {
                if !self.landed(dev, got, wait)? {
                    return Ok(false);
                }
                continue;
            }
            rows.truncate(self.seats.len());
            let launch = self.launch(&rows)?;
            // the want its logits are for: the seat's the launch ends on
            let reader = rows
                .iter()
                .zip(&open)
                .filter(|(r, _)| launch.logits && r.2)
                .find(|(r, _)| self.seat_of(r.0).is_some() && self.seat_of(r.0) == self.reader);
            dev.post(launch)?;
            self.reading = Some(reader.map_or(usize::MAX, |(_, &i)| i));
        }
    }

    /// Whether the launch out landed (waiting for it where `wait`), its logits into the want
    /// that reads them.
    fn landed(&mut self, dev: &mut dyn Dev, got: &mut [Got], wait: bool) -> Result<bool, String> {
        let logits = self.take(dev, wait)?;
        if self.out.is_some() {
            return Ok(false);
        }
        if let (Some(i), Some(logits)) = (self.reading.take(), logits)
            && let Some(g) = got.get_mut(i)
        {
            g.logits.push(logits);
        }
        Ok(true)
    }

    /// A fire's rows answered: the wafer runs on past them where `ahead` and no lane samples.
    pub(super) fn end(
        &mut self,
        dev: &mut dyn Dev,
        wants: &[Want],
        ahead: bool,
    ) -> Result<(), String> {
        let samples = wants.iter().any(|w| !w.logits.is_empty());
        if ahead && !samples && self.out.is_none() && self.runs_low(wants) {
            let launch = self.launch(&[])?;
            if launch.passes > 0 {
                dev.post(launch)?;
            }
        }
        Ok(())
    }

    /// The launch out landed (waiting for it, or only if it has): its logits where it read them.
    fn take(&mut self, dev: &mut dyn Dev, wait: bool) -> Result<Option<Vec<f32>>, String> {
        if self.out.is_none() {
            return Ok(None);
        }
        match dev.take(wait) {
            None => Ok(None),
            Some(Ok((winners, logits))) => {
                self.land(&winners);
                Ok(logits.into_iter().next())
            }
            Some(Err(e)) => {
                self.lost();
                Err(e)
            }
        }
    }
}

/// What runs a ring's launches, one out at a time.
pub(super) trait Dev {
    fn post(&mut self, launch: wafer::Launch) -> Result<(), String>;
    /// The launch's answer: waiting for it, or `None` if it has not landed.
    fn take(&mut self, wait: bool) -> Option<wafer::Answer>;
}

impl Dev for wafer::Wafer {
    fn post(&mut self, launch: wafer::Launch) -> Result<(), String> {
        self.post_ring(launch)
    }

    fn take(&mut self, wait: bool) -> Option<wafer::Answer> {
        self.take_answer(wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tokens' argmax: every token and its place counts.
    fn next(tokens: &[u32]) -> u32 {
        tokens.iter().fold(7u32, |h, &t| {
            h.wrapping_mul(31).wrapping_add(t).rotate_left(5)
        }) % 1000
    }

    /// A ring of sequences that can't go back: a launch starts each at its end or at 0.
    struct Fake {
        seats: Vec<Vec<u32>>,
        positions: usize,
        cap: usize,
        out: Option<wafer::Answer>,
        /// Polls before a posted launch lands.
        slow: usize,
        waits: usize,
        /// The shared pool (positions, rows) and each seat's window; a seat whose cells went
        /// (its window moved or cut short) until it starts again from 0.
        pool: Option<(usize, usize)>,
        wins: Vec<(usize, usize)>,
        lost: Vec<bool>,
        /// Whether a seat may go back to a row it ran, and the times one did (and one restarted).
        rewinds: bool,
        back: usize,
        zero: usize,
    }

    impl Fake {
        fn new(m: usize, positions: usize, cap: usize, slow: usize) -> Fake {
            Fake {
                seats: vec![Vec::new(); m],
                positions,
                cap,
                out: None,
                slow,
                waits: 0,
                pool: None,
                wins: Vec::new(),
                lost: vec![false; m],
                rewinds: false,
                back: 0,
                zero: 0,
            }
        }
    }

    impl Dev for Fake {
        fn post(&mut self, l: wafer::Launch) -> Result<(), String> {
            assert!(self.out.is_none() && l.passes > 0 && l.passes <= self.cap);
            self.waits = 0;
            if let (Some((size, _)), Some(w)) = (self.pool, &l.windows) {
                assert_eq!(w.len(), self.seats.len());
                for (j, &(b, n)) in w.iter().enumerate() {
                    assert!(b + n <= size, "window {j} {w:?}");
                    for (k, &(c, o)) in w.iter().enumerate().skip(j + 1) {
                        assert!(b + n <= c || c + o <= b, "windows {j} and {k} {w:?}");
                    }
                    if let Some(&(a, was)) = self.wins.get(j) {
                        self.lost[j] |= a != b || n < was;
                    }
                }
                self.wins.clone_from(w);
            }
            let m = self.seats.len();
            let mut winners = Vec::new();
            let order = crate::artifact::seat_rows(m, &l.stream, l.passes);
            for (s, &(j, lap)) in order.iter().enumerate() {
                let p = l.pos[j] + lap;
                assert!(p < self.positions, "seat {j} past its positions");
                // (a seat of no window writes no cells: its winners are no token's)
                let idle = self.pool.is_some() && self.wins[j].1 == 0;
                if idle {
                    self.lost[j] = true;
                    winners.push(1_000_000);
                    continue;
                }
                if self.pool.is_some() {
                    assert!(
                        p < self.wins[j].1,
                        "seat {j} past its window: p {p} wins {:?} pos {:?} passes {}",
                        self.wins,
                        l.pos,
                        l.passes
                    );
                }
                if p == 0 {
                    self.zero += usize::from(!self.seats[j].is_empty());
                    self.seats[j].clear();
                    self.lost[j] = false;
                }
                if self.rewinds && p > 0 && p < self.seats[j].len() {
                    self.back += 1;
                    self.seats[j].truncate(p);
                }
                assert!(!self.lost[j], "seat {j} ran on over cells it lost");
                assert_eq!(self.seats[j].len(), p, "seat {j} rolled back");
                let token = if lap == 0 {
                    l.first[j]
                } else if let Some(&t) = l.force[j].get(lap - 1) {
                    t
                } else {
                    // (the token loop: the argmax of the pass a lap before, the seat's row before)
                    assert!(
                        s >= m && order[s - m] == (j, lap - 1),
                        "seat {j} row {lap} off the loop"
                    );
                    winners[s - m]
                };
                self.seats[j].push(token);
                // (a sampled seat's winner also its key's and its row's counter's)
                let drawn = l
                    .draw
                    .get(j)
                    .and_then(Option::as_ref)
                    .and_then(wafer::Draw::gumbel)
                    .map_or(0, |d| d.key.wrapping_add(d.c0.wrapping_add(p as u32)));
                winners.push(next(&self.seats[j]).wrapping_add(drawn) % 1000);
            }
            let logits = l.logits.then(|| vec![winners[l.passes - 1] as f32]);
            self.out = Some(Ok((winners, logits.into_iter().collect())));
            Ok(())
        }

        fn take(&mut self, wait: bool) -> Option<wafer::Answer> {
            self.waits += 1;
            if wait || self.waits > self.slow {
                self.out.take()
            } else {
                None
            }
        }
    }

    fn want(slot: u32, fed: &[u32], logits: &[usize]) -> Want {
        Want {
            slot,
            instance: Some(InstanceId(u64::from(slot))),
            fed: fed.to_vec(),
            logits: logits.to_vec(),
            left: None,
            sample: None,
        }
    }

    /// A sampled lane's every row is drawn by its sample at its own counter (`c0 +` the row), from
    /// the cache or a launch, however far the ring ran ahead; rows drawn by another draw (the
    /// argmax, another scale) are drawn again, and by another key at the same scale kept (the
    /// row its old key's or its new one's).
    #[test]
    fn a_sampled_lanes_rows_are_drawn_by_its_sample() {
        let drawn = |fed: &[u32], key: Option<u32>| {
            let row = (fed.len() - 1) as u32;
            key.map_or(next(fed), |k| (next(fed) + k + 100 + row) % 1000)
        };
        // (key, scale, the key before at the same scale)
        let draws = [
            (None, 1.0, None),
            (None, 1.0, None),
            (Some(3), 1.0, None),
            (Some(3), 1.0, None),
            (Some(3), 1.0, None),
            (Some(3), 1.0, None),
            (Some(9), 2.0, None),
            (Some(9), 2.0, None),
            (None, 1.0, None),
            (Some(9), 2.0, None),
            (Some(4), 2.0, Some(9)),
            (Some(4), 2.0, Some(9)),
        ];
        for rewinds in [false, true] {
            let mut dev = Fake::new(1, 64, 32, 0);
            dev.rewinds = rewinds;
            let mut ring = Ring::new(1, 64, 32, 8, None).rewinding(rewinds);
            let mut fed = vec![5u32, 6, 7];
            for (i, (key, scale, before)) in draws.into_iter().enumerate() {
                let mut w = want(1, &fed, &[]);
                w.sample = key.map(|key| {
                    wafer::Draw::Gumbel(wafer::Sample {
                        scale,
                        key,
                        c0: 100,
                    })
                });
                let got = ring.rows(&mut dev, &[w], true).unwrap();
                let t = got[0].argmax.expect("an argmax");
                let ok = t == drawn(&fed, key) || before.is_some_and(|b| t == drawn(&fed, Some(b)));
                assert!(ok, "fire {i}: {t}");
                fed.push(t);
            }
            // (a draw changed: a seat that may go back does, from the want's last row, else from 0)
            if rewinds {
                assert!(
                    dev.back > 0 && dev.zero == 0,
                    "back {} zero {}",
                    dev.back,
                    dev.zero
                );
            } else {
                assert!(
                    dev.back == 0 && dev.zero > 0,
                    "back {} zero {}",
                    dev.back,
                    dev.zero
                );
            }
        }
    }

    /// Every lane's rows are its own tokens' whatever the others do: they join and leave at any
    /// time, fire at their own pace, sample, share slots in turn, are more than the seats, and
    /// state rows left or not, right or wrong.
    #[test]
    fn a_lanes_rows_are_its_own_tokens_whoever_rides_beside_it() {
        for m in [1usize, 2, 5, 7] {
            for seed in 0..40u32 {
                let mut x = seed * 7919 + 1;
                let mut rng = |n: u32| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x % n
                };
                let mut positions = 60 + rng(80) as usize;
                // half on a shared pool of whole rows, a row or more
                let pool = (m > 1 && seed % 2 == 1).then(|| {
                    let rows = 8 + rng(24) as usize;
                    ((1 + rng(3 * m as u32) as usize) * rows, rows)
                });
                // (a third of them may go back to a row they ran)
                let rewinds = seed % 3 == 0;
                let mut ring = Ring::new(m, positions, 256, [32, 8, 1][rng(3) as usize], pool)
                    .rewinding(rewinds);
                positions = ring.positions();
                // (Pie's lanes hold no more of the pool than its pages)
                let pages = ring.pool_pages(16).map(|(s, p)| (s as usize, p as usize));
                let held = |n: usize| pages.map_or(n, |(s, _)| n.div_ceil(s));
                let room = pages.map_or(usize::MAX, |(_, p)| p);
                let mut dev = Fake::new(m, positions, 256, rng(3) as usize);
                dev.pool = pool;
                dev.rewinds = rewinds;
                // slot -> its tokens, whether it samples, how often it fires
                let mut lanes: HashMap<u32, (Vec<u32>, bool, u32)> = HashMap::new();
                for _ in 0..400 {
                    let slot = rng(m as u32 + 2);
                    let mut joins = false;
                    lanes.entry(slot).or_insert_with(|| {
                        joins = true;
                        let prompt = (0..1 + rng(50)).map(|_| rng(1000)).collect();
                        (prompt, rng(5) == 0, 1 + rng(6))
                    });
                    if !joins && rng(40) == 0 {
                        // cancelled, told to the engine or not
                        lanes.remove(&slot);
                        if rng(2) == 0 {
                            ring.close(InstanceId(u64::from(slot)));
                        }
                    }
                    lanes.retain(|_, l| l.0.len() <= positions);
                    while lanes.values().map(|l| held(l.0.len() + 1)).sum::<usize>() > room {
                        let s = *lanes.iter().max_by_key(|l| (l.1.0.len(), *l.0)).unwrap().0;
                        lanes.remove(&s);
                        ring.close(InstanceId(u64::from(s)));
                    }
                    let mut firing: Vec<u32> = lanes.keys().copied().collect();
                    firing.sort_unstable();
                    firing.retain(|s| rng(lanes[s].2) == 0);
                    let mut wants: Vec<Want> = firing
                        .iter()
                        .map(|s| {
                            let (fed, samples, _) = &lanes[s];
                            let last = fed.len() - 1;
                            let all: &[usize] = if last > 2 && fed.len() % 9 == 0 {
                                &[1, last]
                            } else {
                                &[last]
                            };
                            want(*s, fed, if *samples { all } else { &[] })
                        })
                        .collect();
                    // (a lane's rows left, right or not, run its rows as its own)
                    for w in &mut wants {
                        w.left = [None, Some(0), Some(rng(40) as usize)][rng(3) as usize];
                    }
                    let got = ring.rows(&mut dev, &wants, true).unwrap();
                    for (w, g) in wants.iter().zip(got) {
                        let best = next(&w.fed);
                        let token = if w.logits.is_empty() {
                            assert_eq!(g.argmax, Some(best), "M {m} seed {seed} slot {}", w.slot);
                            best
                        } else {
                            let rows: Vec<f32> = w
                                .logits
                                .iter()
                                .map(|&p| next(&w.fed[..=p]) as f32)
                                .collect();
                            let read: Vec<f32> = g.logits.iter().flatten().copied().collect();
                            assert_eq!(read, rows, "M {m} seed {seed} slot {}", w.slot);
                            if rng(3) == 0 { rng(1000) } else { best }
                        };
                        lanes.get_mut(&w.slot).unwrap().0.push(token);
                    }
                }
            }
        }
    }
}
