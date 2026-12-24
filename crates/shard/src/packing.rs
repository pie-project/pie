//! Runs of adjacent chunks laid into the pool's stretches: whether they fit
//! at all, and the moves of placed runs that make room for more.
//!
//! A stretch is chunks no run crosses the ends of: a part of the pool, cut
//! where a chunk stays put. Loose chunks fill what runs leave wherever it
//! lies, so only the runs are laid here.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// States a search looks at before it gives up: past what the few runs of a
/// pool take, and some 2 ms of the lane's thread, which every fire waits on.
const STATES: usize = 1 << 11;
/// What a chunk of the need still unlaid weighs against a chunk moved: a
/// search by the chunks moved alone looks at every cheap state first.
const UNLAID: u32 = 10;

/// `(start, len)` in physical chunks.
pub type Run = (u32, u32);

/// How placed runs move, each whole and onto chunks no run holds, so that
/// the need's runs stand at `windows`, in the order they were asked.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Moves {
    /// `(from, to, len)`.
    pub moves: Vec<(u32, u32, u32)>,
    pub windows: Vec<Run>,
}

/// Why runs were not laid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unlaid {
    Never,
    GaveUp,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Packed {
    Moves(Moves),
    /// No arrangement of the runs holds them all.
    Never,
    /// An arrangement may hold them, and no moves found lead there.
    NotReached,
}

/// The place of each of `runs` (lengths) in `room` (lengths): the longest
/// first, each into every place of another length left, what failed once not
/// tried again.
fn lay(room: &[u32], runs: &[u32]) -> Result<Vec<usize>, Unlaid> {
    fn place(
        left: &mut [u32],
        runs: &[(u32, usize)],
        at: usize,
        places: &mut [usize],
        failed: &mut HashSet<(usize, Vec<u32>)>,
    ) -> bool {
        let Some(&(len, index)) = runs.get(at) else {
            return true;
        };
        let mut key: Vec<u32> = left
            .iter()
            .copied()
            .filter(|&l| l >= runs[runs.len() - 1].0)
            .collect();
        key.sort_unstable();
        if failed.len() >= STATES || failed.contains(&(at, key.clone())) {
            return false;
        }
        let mut order: Vec<usize> = (0..left.len()).filter(|&i| left[i] >= len).collect();
        order.sort_by_key(|&i| (left[i], i));
        order.dedup_by_key(|i| left[*i]);
        for i in order {
            left[i] -= len;
            places[index] = i;
            if place(left, runs, at + 1, places, failed) {
                return true;
            }
            left[i] += len;
        }
        failed.insert((at, key));
        false
    }
    let mut longest: Vec<(u32, usize)> = runs.iter().copied().zip(0..).collect();
    longest.sort_unstable_by_key(|&(len, index)| (Reverse(len), index));
    let mut places = vec![0; runs.len()];
    let mut failed = HashSet::new();
    if place(&mut room.to_vec(), &longest, 0, &mut places, &mut failed) {
        Ok(places)
    } else if failed.len() >= STATES {
        Err(Unlaid::GaveUp)
    } else {
        Err(Unlaid::Never)
    }
}

/// The windows of `runs` (lengths) in the free `stretches`, or `None` where
/// none were found.
pub fn windows(stretches: &[Run], runs: &[u32]) -> Option<Vec<Run>> {
    let room: Vec<u32> = stretches.iter().map(|&(_, len)| len).collect();
    let mut taken = vec![0; stretches.len()];
    let places = lay(&room, runs).ok()?;
    let window = |(&at, &len): (&usize, &u32)| {
        let start = stretches[at].0 + taken[at];
        taken[at] += len;
        (start, len)
    };
    Some(places.iter().zip(runs).map(window).collect())
}

/// What `placed` leaves of `stretches`.
fn gaps(stretches: &[Run], placed: &[Run]) -> Vec<Run> {
    let mut out = Vec::new();
    for &(start, len) in stretches {
        let mut from = start;
        for &(at, run) in placed
            .iter()
            .filter(|&&(at, _)| (start..start + len).contains(&at))
        {
            if at > from {
                out.push((from, at - from));
            }
            from = at + run;
        }
        if start + len > from {
            out.push((from, start + len - from));
        }
    }
    out
}

/// The chunks of `need` that find no place at first sight in what `placed`
/// leaves, the longest runs first, each in the least room that holds it.
fn unlaid(stretches: &[Run], placed: &[Run], need: &[u32]) -> u32 {
    let mut room: Vec<u32> = gaps(stretches, placed)
        .iter()
        .map(|&(_, len)| len)
        .collect();
    let mut runs = need.to_vec();
    runs.sort_unstable_by_key(|&len| Reverse(len));
    let mut left = 0;
    for len in runs {
        match room.iter_mut().filter(|room| **room >= len).min() {
            Some(room) => *room -= len,
            None => left += len - room.iter().copied().max().unwrap_or(0),
        }
    }
    left
}

/// The fewest chunks of the runs `need` (lengths) that no arrangement of
/// `stretches` holds beside the runs `placed` there: 0 where one holds them
/// all.
pub fn left_out(stretches: &[Run], placed: &[Run], need: &[u32]) -> u32 {
    let whole: Vec<u32> = stretches.iter().map(|&(_, len)| len).collect();
    // Every choice of runs to leave out, alike ones once.
    let mut choices: HashSet<Vec<u32>> = HashSet::from([Vec::new()]);
    for &run in need {
        if choices.len() >= STATES {
            break;
        }
        let more: Vec<Vec<u32>> = choices
            .iter()
            .map(|out| {
                let mut out = out.clone();
                out.push(run);
                out.sort_unstable();
                out
            })
            .collect();
        choices.extend(more);
    }
    let mut choices: Vec<(u32, Vec<u32>)> = choices
        .into_iter()
        .map(|out| (out.iter().sum(), out))
        .collect();
    choices.sort_unstable();
    choices
        .into_iter()
        .find(|(_, out)| {
            let mut runs: Vec<u32> = placed.iter().map(|&(_, len)| len).collect();
            let mut out = out.clone();
            runs.extend(need.iter().filter(|run| {
                let gone = out.iter().position(|left| left == *run);
                gone.map(|at| out.swap_remove(at)).is_none()
            }));
            lay(&whole, &runs).is_ok()
        })
        .map_or_else(|| need.iter().sum(), |(chunks, _)| chunks)
}

/// Room for runs of `need` (lengths) in `stretches` beside the runs `placed`
/// there, few chunks moved. `free` chunks stand free in all,
/// which a run is moved onto (the loose ones among them move out of its way).
pub fn make_room(stretches: &[Run], placed: &[Run], need: &[u32], free: u32) -> Packed {
    let mut start: Vec<Run> = placed.to_vec();
    start.sort_unstable();
    let all: Vec<u32> = placed
        .iter()
        .map(|&(_, len)| len)
        .chain(need.iter().copied())
        .collect();
    let whole: Vec<u32> = stretches.iter().map(|&(_, len)| len).collect();
    match lay(&whole, &all) {
        Ok(_) => {}
        Err(Unlaid::Never) => return Packed::Never,
        Err(Unlaid::GaveUp) => return Packed::NotReached,
    }
    type Before = Option<(Vec<Run>, (u32, u32, u32))>;
    let mut came: HashMap<Vec<Run>, (u32, Before)> = HashMap::from([(start.clone(), (0, None))]);
    let mut next = BinaryHeap::from([Reverse((0u32, 0u32, start))]);
    while let Some(Reverse((_, cost, state))) = next.pop() {
        if came[&state].0 < cost {
            continue;
        }
        let gaps = gaps(stretches, &state);
        if let Some(windows) = windows(&gaps, need) {
            let mut moves = Vec::new();
            let mut at = state;
            while let Some((_, Some((before, moved)))) = came.remove(&at) {
                moves.push(moved);
                at = before;
            }
            moves.reverse();
            return Packed::Moves(Moves { moves, windows });
        }
        if came.len() >= STATES {
            return Packed::NotReached;
        }
        for (index, &(from, len)) in state.iter().enumerate() {
            if len > free {
                continue;
            }
            for &(gap, room) in gaps.iter().filter(|&&(_, room)| room >= len) {
                for to in [gap, gap + room - len] {
                    let mut then = state.clone();
                    then[index].0 = to;
                    then.sort_unstable();
                    let cost = cost + len;
                    if came.get(&then).is_none_or(|&(old, _)| cost < old) {
                        came.insert(then.clone(), (cost, Some((state.clone(), (from, to, len)))));
                        let ahead = cost + UNLAID * unlaid(stretches, &then, need);
                        next.push(Reverse((ahead, cost, then)));
                    }
                }
            }
        }
    }
    Packed::NotReached
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `runs` fit `room`, by trying every place.
    fn fit(room: &mut [u32], runs: &[u32]) -> bool {
        let Some((&len, rest)) = runs.split_first() else {
            return true;
        };
        (0..room.len()).any(|i| {
            room[i] >= len && {
                room[i] -= len;
                let fits = fit(room, rest);
                room[i] += len;
                fits
            }
        })
    }

    /// Over random pools of parts: refused exactly where trying every
    /// arrangement finds none, and every move goes whole onto chunks no run
    /// holds, inside a stretch, to windows that hold the need.
    #[test]
    fn a_need_is_refused_only_where_no_arrangement_holds_it() {
        let mut seed = 7u64;
        let mut draw = |n: u32| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            u32::try_from((seed >> 33) % u64::from(n)).unwrap()
        };
        let (mut never, mut moved) = (0, 0);
        for _ in 0..4000 {
            let part = 12 + draw(10);
            let stretches: Vec<Run> = (0..1 + draw(3)).map(|i| (i * part, part)).collect();
            let lengths = [2 + draw(3), 5 + draw(4)];
            let mut placed: Vec<Run> = Vec::new();
            for _ in 0..draw(6) {
                let len = lengths[draw(2) as usize];
                let at = draw(part * stretches.len() as u32);
                let clear = at % part + len <= part
                    && placed.iter().all(|&(s, l)| at + len <= s || s + l <= at);
                if clear {
                    placed.push((at, len));
                }
            }
            let need: Vec<u32> = (0..1 + draw(3))
                .map(|_| lengths[draw(2) as usize])
                .collect();
            let used: u32 = placed.iter().map(|r| r.1).sum();
            let free = part * stretches.len() as u32 - used;
            let mut whole = vec![part; stretches.len()];
            let runs: Vec<u32> = placed
                .iter()
                .map(|r| r.1)
                .chain(need.iter().copied())
                .collect();
            let fits = fit(&mut whole, &runs);
            assert_eq!(left_out(&stretches, &placed, &need) == 0, fits);
            match make_room(&stretches, &placed, &need, free) {
                Packed::Never => {
                    assert!(!fits, "{stretches:?} {placed:?} {need:?}");
                    never += 1;
                }
                Packed::NotReached => {}
                Packed::Moves(Moves { moves, windows }) => {
                    let mut at = placed.clone();
                    let clear = |at: &[Run], (to, len): Run| {
                        to % part + len <= part
                            && (to + len) <= part * stretches.len() as u32
                            && at.iter().all(|&(s, l)| to + len <= s || s + l <= to)
                    };
                    for &(from, to, len) in &moves {
                        assert!(clear(&at, (to, len)));
                        *at.iter_mut().find(|r| **r == (from, len)).unwrap() = (to, len);
                    }
                    for (&window, &len) in windows.iter().zip(&need) {
                        assert_eq!(window.1, len);
                        assert!(clear(&at, window));
                        at.push(window);
                    }
                    moved += usize::from(!moves.is_empty());
                }
            }
        }
        assert!(never > 100 && moved > 100);
    }

    /// Forty-five chunks free in parts of 34 and 77, which hold ten runs of
    /// eleven, six of them placed: four more fit once they lie well, a fifth is
    /// left out, and so is one no part is long enough for.
    #[test]
    fn what_no_arrangement_holds_is_left_out() {
        let parts = [(0, 34), (43, 77)];
        let placed = [(22, 11), (43, 11), (57, 11), (71, 11), (85, 11), (99, 11)];
        assert_eq!(left_out(&parts, &placed, &[11; 4]), 0);
        assert_eq!(left_out(&parts, &placed, &[11; 5]), 11);
        assert_eq!(left_out(&parts, &placed, &[35]), 0);
        assert_eq!(left_out(&parts, &placed, &[11, 35]), 11);
        assert_eq!(left_out(&parts, &placed, &[78, 11]), 78);
    }
}
