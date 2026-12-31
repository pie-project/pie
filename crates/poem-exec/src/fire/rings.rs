//! A windowed lane's page table and the rows copied around its fire, worked
//! out once for the engines that read a window's rows by one page table. A
//! lane's rows lie on three kinds of page, all of one shape:
//!
//! - its record's ring pages, page `n` on the `n mod R`-th: the rows below its
//!   buffer, all folded;
//! - its window buffer's slots, from the page its buffer starts on;
//! - past the buffer, the rows the fire folds itself, which take no slot: the
//!   ring pages again where that overwrites no row still read, else own pages,
//!   the fire's alone, the first filled with the folded rows of its page.
//!
//! A page wholly behind the window of the fire's first row reads the null
//! page. After the fire the fold copies the rows a later window still reads
//! onto their ring pages.
//!
//! Pages are named by their place in the lane's own lists; their numbers and
//! addresses are the engine's.

/// A page by its place among its kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Page {
    /// A page of no lane's.
    Null,
    /// The record's ring pages'.
    Ring(u32),
    /// The window buffer's slots'.
    Slot(u32),
    /// Those the lane takes of the fire's own.
    Own(u32),
}

/// Rows of one page copied onto the same rows of another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub to: Page,
    pub from: Page,
    /// The first of them in the page.
    pub first: u32,
    pub rows: u32,
}

/// The load's windowed layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// The rows a page holds.
    pub page: u32,
    /// The rows the widest window reads.
    pub rows: u32,
    /// Whether some attention reads every row of a page its table names: a
    /// ring page then never stands at two places of one table.
    pub whole_pages: bool,
}

/// One windowed lane of a fire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lane<'a> {
    /// Its ring's pages, and its buffer's slots.
    pub ring: u32,
    pub slots: u32,
    /// The row the buffer's first slot holds.
    pub base: u32,
    /// The rows before the fire, and the fire's.
    pub have: u32,
    pub rows: u32,
    /// The rows the fire folds: `[folded, folded + fold)`.
    pub folded: u32,
    pub fold: u32,
    /// Whether no other lane of the fire names its record.
    pub alone: bool,
    /// The fire's rows after each of which it lands a snapshot of the ring.
    pub snapshots: &'a [u32],
}

/// A lane's table and the copies around its fire.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Composed {
    /// Its pages of the rows `[0, have + rows)`.
    pub table: Vec<Page>,
    /// Before the fire: folded rows onto the slots and own pages that hold
    /// others of their page.
    pub fills: Vec<Run>,
    /// After the forward and before the fold: each snapshot's rows, `to` a
    /// ring page of the snapshot's record.
    pub snapshots: Vec<Vec<Run>>,
    /// After them, the fold.
    pub folds: Vec<Run>,
    /// The own pages it takes.
    pub own: u32,
}

/// The table and copies of `lane`.
///
/// # Errors
///
/// A lane that leaves a row unfolded no slot holds, or whose buffer does not
/// start on a page at or below its fold.
pub fn compose(lane: &Lane<'_>, window: Window) -> Result<Composed, String> {
    let page = window.page.max(1);
    let end = lane.have + lane.rows;
    let to = (lane.folded + lane.fold).min(end);
    if lane.ring == 0 {
        return Err("a windowed lane whose record holds no ring".into());
    }
    if lane.folded > lane.have {
        return Err(format!(
            "a lane of {} rows folded to {}",
            lane.have, lane.folded
        ));
    }
    // A lane with no slot reads every row below its fire from its ring.
    let base = match lane.slots {
        0 => lane.folded / page * page,
        _ => lane.base,
    };
    if !base.is_multiple_of(page) || base > lane.folded + lane.fold {
        return Err(format!(
            "a window buffer from row {base} under a fold of [{}, {}) on pages of {page}",
            lane.folded,
            lane.folded + lane.fold
        ));
    }
    let pages = end.div_ceil(page).max(1);
    let first_read = (lane.have + 1).saturating_sub(window.rows);
    let first = first_read / page;
    let slots = base / page..base / page + lane.slots;
    let slot = |n: u32| slots.contains(&n).then(|| Page::Slot(n - slots.start));
    let ring = |n: u32| Page::Ring(n % lane.ring);
    if lane.folded < lane.have && (base > lane.folded || slots.end * page < lane.have) {
        return Err(format!(
            "rows [{}, {}) are unfolded, and the lane's window buffer holds [{base}, {})",
            lane.folded,
            lane.have,
            slots.end * page
        ));
    }
    for unheld in [
        lane.have..base.min(end),
        (slots.end * page).max(lane.have)..end,
    ] {
        if !unheld.is_empty() && to < unheld.end {
            return Err(format!(
                "rows [{}, {}) lie in no slot of the lane's window buffer, and its fire folds \
                 only to {to}",
                unheld.start, unheld.end
            ));
        }
    }
    // A snapshot reads the ring as the fire found it.
    let fits = match window.whole_pages {
        true => pages - first <= lane.ring,
        false => end - first_read <= lane.ring * page,
    };
    let direct = lane.alone && lane.snapshots.is_empty() && fits;
    let mut out = Composed::default();
    // Where each page's rows lie as the fire ends.
    let mut lies = Vec::with_capacity(pages as usize);
    for n in 0..pages {
        let held = (n + 1) * page <= lane.have;
        let at = match slot(n) {
            Some(slot) => {
                // An earlier fire may have folded rows of the slot's page that
                // no slot held then.
                let from = (n * page).max(first_read);
                let below = lane.folded.min((n + 1) * page);
                if from < below {
                    out.fills.push(Run {
                        to: slot,
                        from: ring(n),
                        first: from % page,
                        rows: below - from,
                    });
                }
                slot
            }
            None if held || direct => ring(n),
            None => {
                let own = Page::Own(out.own);
                out.own += 1;
                if n * page < lane.have {
                    out.fills.push(Run {
                        to: own,
                        from: ring(n),
                        first: 0,
                        rows: lane.have - n * page,
                    });
                }
                own
            }
        };
        lies.push(at);
        out.table.push(if n < first { Page::Null } else { at });
    }
    let runs = |rows: std::ops::Range<u32>| {
        let mut row = rows.start;
        std::iter::from_fn(move || {
            (row < rows.end).then(|| {
                let (n, first) = (row / page, row % page);
                let stop = ((n + 1) * page).min(rows.end);
                let run = Run {
                    to: ring(n),
                    from: lies[n as usize],
                    first,
                    rows: stop - row,
                };
                row = stop;
                run
            })
        })
    };
    for &row in lane.snapshots {
        let past = (lane.have + row).min(end);
        let kept = past.saturating_sub(lane.ring * page)..past;
        out.snapshots.push(runs.clone()(kept).collect());
    }
    // The rows no later window reads are dropped, not folded: a fold is never
    // taken back (a rewind cuts what is buffered alone, and a hit on a prefix
    // starts from a snapshot of its own), so the next row lies at the fold or
    // past it.
    let folds = lane.folded.max(to.saturating_sub(window.rows))..to;
    out.folds = runs(folds).filter(|run| run.to != run.from).collect();
    Ok(out)
}

/// Holds the lanes of a fire, each with the record its ring is, to one ring:
/// no lane writes a ring page as it runs that another lane of its record
/// reads, and no two land rows on one ring page unless they fold alike.
///
/// # Errors
///
/// The first two lanes that do.
pub fn check(lanes: &[(u64, Composed, u32)], window: Window) -> Result<(), String> {
    let landed = |made: &Composed| -> Vec<(Page, u32, u32)> {
        (made.folds.iter())
            .map(|run| (run.to, run.first, run.rows))
            .collect()
    };
    for (at, (record, one, have)) in lanes.iter().enumerate() {
        let written = |page: &Page| {
            let from = have / window.page.max(1);
            matches!(page, Page::Ring(_)) && one.table[from as usize..].contains(page)
        };
        for (by, (its, other, _)) in lanes.iter().enumerate() {
            if by == at || its != record {
                continue;
            }
            if let Some(page) = other.table.iter().find(|page| written(page)) {
                return Err(format!(
                    "lane {at} writes {page:?} of the record lane {by} reads"
                ));
            }
            let folds = !one.folds.is_empty() && !other.folds.is_empty();
            if by > at && folds && landed(one) != landed(other) {
                return Err(format!(
                    "lanes {at} and {by} fold one record apart: {:?} and {:?}",
                    one.folds, other.folds
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Page::{Null, Own, Ring, Slot};
    use super::*;

    const WINDOW: Window = Window {
        page: 16,
        rows: 20,
        whole_pages: true,
    };

    fn lane(have: u32, rows: u32) -> Lane<'static> {
        Lane {
            ring: 3,
            slots: 0,
            base: 0,
            have,
            rows,
            folded: have,
            fold: rows,
            alone: true,
            snapshots: &[],
        }
    }

    fn run(to: Page, from: Page, first: u32, rows: u32) -> Run {
        Run {
            to,
            from,
            first,
            rows,
        }
    }

    /// Fires a lane's rows one after another as its tables and copies say,
    /// each page a list of the rows it holds, and reads back every window.
    #[test]
    fn a_window_reads_its_rows_wherever_a_fire_finds_them() {
        for (whole_pages, alone) in [(true, true), (false, true), (true, false), (false, false)] {
            for lag in [0u32, 1, 5, 17, 40] {
                for step in 1..70u32 {
                    let window = Window {
                        whole_pages,
                        ..WINDOW
                    };
                    let mut ring = vec![vec![None; 16]; 3];
                    let mut slots = vec![vec![None; 16]; 64];
                    let (mut have, mut folded) = (0u32, 0u32);
                    for fire in 0..9 {
                        let rows = [step, 1, 1 + step / 3][fire % 3];
                        let end = have + rows;
                        let after = folded.max(end.saturating_sub(lag));
                        let base = after.min(if have > folded { folded } else { after }) / 16 * 16;
                        let held = match end > after || have > folded {
                            true => end.div_ceil(16) - base / 16,
                            false => 0,
                        };
                        let stated = Lane {
                            slots: held,
                            base,
                            folded,
                            fold: after - folded,
                            alone,
                            ..lane(have, rows)
                        };
                        let made = compose(&stated, window).expect("a table");
                        // An engine may make a fire's copies all at once.
                        for runs in [&made.fills, &made.folds] {
                            let onto = |at: usize| runs[..at].iter().any(|r| r.to == runs[at].to);
                            assert!(!(0..runs.len()).any(onto), "two onto one page: {runs:?}");
                        }
                        let mut own = vec![vec![None; 16]; made.own as usize];
                        let first = (base / 16) as usize;
                        let copy = |runs: &[Run],
                                    ring: &mut Vec<Vec<_>>,
                                    slots: &mut Vec<Vec<_>>,
                                    own: &mut Vec<Vec<_>>| {
                            for run in runs {
                                let held = match run.from {
                                    Ring(at) => &ring[at as usize],
                                    Slot(at) => &slots[first + at as usize],
                                    Own(at) => &own[at as usize],
                                    Null => panic!("rows of no page"),
                                };
                                let of = run.first as usize..(run.first + run.rows) as usize;
                                let moved = held[of.clone()].to_vec();
                                let to = match run.to {
                                    Ring(at) => &mut ring[at as usize],
                                    Slot(at) => &mut slots[first + at as usize],
                                    Own(at) => &mut own[at as usize],
                                    Null => panic!("rows onto no page"),
                                };
                                to[of].clone_from_slice(&moved);
                            }
                        };
                        copy(&made.fills, &mut ring, &mut slots, &mut own);
                        for row in have..end {
                            let (page, at) = ((row / 16) as usize, (row % 16) as usize);
                            match made.table[page] {
                                Ring(page) => ring[page as usize][at] = Some(row),
                                Slot(page) => slots[first + page as usize][at] = Some(row),
                                Own(page) => own[page as usize][at] = Some(row),
                                Null => panic!("row {row} is written nowhere"),
                            }
                        }
                        for row in (have + 1).saturating_sub(WINDOW.rows)..end {
                            let (page, at) = ((row / 16) as usize, (row % 16) as usize);
                            let read = match made.table[page] {
                                Ring(page) => ring[page as usize][at],
                                Slot(page) => slots[first + page as usize][at],
                                Own(page) => own[page as usize][at],
                                Null => None,
                            };
                            assert_eq!(read, Some(row), "lag {lag} step {step} fire {fire}");
                        }
                        copy(&made.folds, &mut ring, &mut slots, &mut own);
                        (have, folded) = (end, after);
                    }
                }
            }
        }
    }

    #[test]
    fn a_long_prefill_takes_own_pages_and_folds_what_a_window_reads_next() {
        let made = compose(&lane(8, 100), WINDOW).expect("a table");
        assert_eq!(made.own, 7);
        assert_eq!(made.fills, [run(Own(0), Ring(0), 0, 8)]);
        // The rows [88, 108) of the fifth page and the sixth.
        assert_eq!(
            made.folds,
            [run(Ring(2), Own(5), 8, 8), run(Ring(0), Own(6), 0, 12)]
        );
    }

    #[test]
    fn a_decode_writes_its_row_into_the_ring_and_copies_nothing() {
        let made = compose(&lane(40, 1), WINDOW).expect("a table");
        assert_eq!(made.table, [Null, Ring(1), Ring(2)]);
        assert_eq!(made.own, 0);
        assert!(made.fills.is_empty() && made.folds.is_empty());
    }

    #[test]
    fn a_lagged_lane_of_a_shared_ring_reads_its_slots_and_folds_from_them() {
        let stated = Lane {
            slots: 2,
            base: 32,
            folded: 36,
            fold: 4,
            alone: false,
            ..lane(50, 2)
        };
        let made = compose(&stated, WINDOW).expect("a table");
        assert_eq!(made.table, [Null, Ring(1), Slot(0), Slot(1)]);
        assert_eq!(made.own, 0);
        assert_eq!(made.folds, [run(Ring(2), Slot(0), 4, 4)]);
    }

    #[test]
    fn a_page_behind_the_window_reads_the_null_page() {
        let stated = Lane {
            slots: 7,
            folded: 0,
            fold: 0,
            ..lane(100, 1)
        };
        let made = compose(&stated, WINDOW).expect("a table");
        assert_eq!(made.table, [Null, Null, Null, Null, Null, Slot(5), Slot(6)]);
    }

    #[test]
    fn a_snapshot_lands_the_rows_before_its_row_from_where_they_lie() {
        let stated = Lane {
            snapshots: &[5],
            ..lane(40, 20)
        };
        let made = compose(&stated, WINDOW).expect("a table");
        assert_eq!(
            made.snapshots[0],
            [
                run(Ring(0), Ring(0), 0, 16),
                run(Ring(1), Ring(1), 0, 16),
                run(Ring(2), Own(0), 0, 13)
            ]
        );
    }

    #[test]
    fn a_row_no_slot_holds_is_folded_or_refused() {
        let unfolded = Lane {
            fold: 4,
            ..lane(40, 20)
        };
        assert!(compose(&unfolded, WINDOW).is_err());
        let off = Lane {
            slots: 2,
            base: 5,
            ..lane(40, 1)
        };
        assert!(compose(&off, WINDOW).is_err());
        let unheld = Lane {
            folded: 30,
            fold: 11,
            ..lane(40, 1)
        };
        assert!(compose(&unheld, WINDOW).is_err());
    }

    /// Two fires fold by counts the device makes, the second staged before
    /// the first's is told, and a third once both are: each window reads its
    /// rows where the rings' own row is folded from.
    #[test]
    fn a_fold_not_yet_told_is_folded_past() {
        use engine::fire::FoldLen;
        use engine::rs::WindowSpan;

        let mut ring = vec![vec![None; 16]; 3];
        let mut slots = vec![vec![None; 16]; 3];
        let mut held = None;
        for (have, rows, folded, count) in
            [(0u32, 40u32, 0u32, 30u32), (40, 4, 0, 10), (44, 4, 40, 0)]
        {
            let end = have + rows;
            let span = WindowSpan::of(FoldLen::Device, folded, have, rows, Some(count), held)
                .expect("a counted fold");
            held = span.left;
            let first = folded / 16;
            let stated = Lane {
                slots: end.div_ceil(16) - first,
                base: first * 16,
                folded: span.folded,
                fold: span.fold,
                ..lane(have, rows)
            };
            let made = compose(&stated, WINDOW).expect("a table");
            let at = |page: Page| match page {
                Ring(at) => (true, at as usize),
                Slot(at) => (false, (first + at) as usize),
                other => panic!("rows of {other:?}"),
            };
            let copy = |runs: &[Run], ring: &mut Vec<Vec<_>>, slots: &mut Vec<Vec<_>>| {
                for run in runs {
                    let of = run.first as usize..(run.first + run.rows) as usize;
                    let ((rung, from), (onto, to)) = (at(run.from), at(run.to));
                    let moved = if rung { &ring[from] } else { &slots[from] }[of.clone()].to_vec();
                    let to = if onto { &mut ring[to] } else { &mut slots[to] };
                    to[of].clone_from_slice(&moved);
                }
            };
            copy(&made.fills, &mut ring, &mut slots);
            for row in have..end {
                let (rung, page) = at(made.table[(row / 16) as usize]);
                let page = if rung {
                    &mut ring[page]
                } else {
                    &mut slots[page]
                };
                page[(row % 16) as usize] = Some(row);
            }
            for row in (have + 1).saturating_sub(WINDOW.rows)..end {
                let (rung, page) = at(made.table[(row / 16) as usize]);
                let page = if rung { &ring[page] } else { &slots[page] };
                assert_eq!(page[(row % 16) as usize], Some(row), "a fire from {have}");
            }
            copy(&made.folds, &mut ring, &mut slots);
        }
    }

    /// Two lanes of one record: one that writes the ring the other reads, and
    /// two that fold it to different rows, are told.
    #[test]
    fn a_ring_is_written_once() {
        let slots = |rows, fold| Lane {
            slots: 4,
            base: 32,
            folded: 40,
            fold,
            alone: false,
            ..lane(50, rows)
        };
        let made = |lane: &Lane<'_>| compose(lane, WINDOW).expect("a table");
        let one = || made(&slots(1, 4));
        assert_eq!(check(&[(7, one(), 50), (7, one(), 50)], WINDOW), Ok(()));
        let further = || made(&slots(1, 6));
        assert!(check(&[(7, one(), 50), (7, further(), 50)], WINDOW).is_err());
        assert_eq!(check(&[(7, one(), 50), (8, further(), 50)], WINDOW), Ok(()));
        let direct = || made(&lane(50, 1));
        assert!(check(&[(7, direct(), 50), (7, direct(), 50)], WINDOW).is_err());
    }
}
