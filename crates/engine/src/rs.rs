use crate::error::{Error, Result};
use crate::fire::{FoldLen, Masking, RsVerb, buffered_reads};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub pages: Vec<u32>,
    pub from: u32,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct LanePlan {
    pub replay: u32,
    pub commit: u32,
    /// The slots a buffering lane's fold froze this fire, after the clamp
    /// to the fire's end: its state holds the slots below `folded + froze`.
    pub froze: u32,
    pub gather: Option<Run>,
    pub gathers: Vec<Run>,
    pub scatter: Option<Run>,
}

impl LanePlan {
    pub fn of(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device_fold: Option<u32>,
    ) -> Result<LanePlan> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok(LanePlan {
                commit: rows,
                ..LanePlan::default()
            });
        };
        if first < *folded || *folded < *base {
            return Err(Error::Invalid(format!(
                "its rows land at slot {first}, and its state holds slots below {folded} \
                 with its buffer from slot {base}; a lane writes past what its state holds, \
                 into its buffer"
            )));
        }
        let reads = buffered_reads(mask, *folded, first, *lineage)?;
        let replay: u32 = reads
            .iter()
            .map(|r| u32::try_from(r.len()).unwrap_or(0))
            .sum();
        let fold = counted(*fold, device_fold)?;
        let to = folded.saturating_add(fold).min(first + rows);
        let below: u32 = reads
            .iter()
            .map(|span| span.end.min(to).saturating_sub(span.start))
            .sum();
        let commit = below + to.saturating_sub(first).min(rows);
        let at = first - base;
        let gathers: Vec<Run> = reads
            .into_iter()
            .filter(|span| !span.is_empty())
            .map(|span| Run {
                pages: pages.clone(),
                from: span.start - base,
                count: span.end - span.start,
            })
            .collect();
        Ok(LanePlan {
            replay,
            commit,
            froze: to - folded,
            gather: gathers.first().cloned(),
            gathers,
            scatter: (rows > 0).then(|| Run {
                pages: pages.clone(),
                from: at,
                count: rows,
            }),
        })
    }
}

/// The slots a fold freezes, `device` the count its program's port holds.
fn counted(fold: FoldLen, device: Option<u32>) -> Result<u32> {
    match fold {
        FoldLen::Host(n) => Ok(n),
        FoldLen::Device => device.ok_or_else(|| {
            Error::Invalid(
                "it states a device-resident fold length, and the program attached to it \
                 resolved no `fold` port this fire"
                    .into(),
            )
        }),
    }
}

/// The row a record stands at as a fire finds it: the further of the frozen
/// length its lane states and `held`, the slot the record's last fold left it
/// at. The runtime states a lower bound where the device counted that fold
/// and its fire has not settled.
#[must_use]
pub fn stands_at(folded: u32, held: Option<u32>) -> u32 {
    held.map_or(folded, |held| held.max(folded))
}

/// `mask`, whose columns start at the stated `folded`, over a record that
/// stands at `from`: the columns between are committed slots now. `None`
/// where they are the same.
#[must_use]
pub fn shifted(mask: Option<&Masking>, folded: u32, from: u32) -> Option<Masking> {
    mask.filter(|_| from > folded)
        .map(|mask| after(mask, u64::from(from - folded)))
}

/// What a fire that folds `froze` slots past `from` leaves the record's own
/// position at: kept while the device counts its folds, and for as long as it
/// stands past what its lane states.
fn leaves(fold: FoldLen, folded: u32, from: u32, froze: u32) -> Option<u32> {
    (fold == FoldLen::Device || from > folded).then_some(from + froze)
}

/// The positions a fire's lanes leave their records at, a record once: the
/// furthest any lane of a group sharing it folded. Kept once every lane is
/// staged: each reads its record as the fire found it.
#[must_use]
pub fn merged<K: PartialEq>(
    left: impl IntoIterator<Item = (K, Option<u32>)>,
) -> Vec<(K, Option<u32>)> {
    let mut out: Vec<(K, Option<u32>)> = Vec::new();
    for (record, at) in left {
        match out.iter_mut().find(|(seen, _)| *seen == record) {
            Some((_, furthest)) => *furthest = (*furthest).max(at),
            None => out.push((record, at)),
        }
    }
    out
}

/// How far one fire folds a lane's windowed layers: `[folded, folded +
/// fold)`, from the row their rings stand at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSpan {
    pub folded: u32,
    pub fold: u32,
    /// As [`LaneFold::left`].
    pub left: Option<u32>,
}

impl WindowSpan {
    /// The span of a lane of `have` rows that states `folded` and `fold` and
    /// brings `rows`; `device` and `held` as [`LaneFold::of`] takes them.
    pub fn of(
        fold: FoldLen,
        folded: u32,
        have: u32,
        rows: u32,
        device: Option<u32>,
        held: Option<u32>,
    ) -> Result<WindowSpan> {
        let from = stands_at(folded, held);
        if from > have {
            return Err(Error::Invalid(format!(
                "its rings are folded to row {from}, and it holds {have}"
            )));
        }
        let froze = counted(fold, device)?.min(have + rows - from);
        Ok(WindowSpan {
            folded: from,
            fold: froze,
            left: leaves(fold, folded, from, froze),
        })
    }
}

/// One lane's fold of one fire, on a record that may stand past what its
/// verb states: the fire that froze further may not have settled when the
/// next one is staged.
#[derive(Clone, Debug)]
pub struct LaneFold {
    pub plan: LanePlan,
    /// The slot the fold leaves the record at, where the record keeps its
    /// own position past this fire; `None` where the stated length is the
    /// record's.
    pub left: Option<u32>,
}

impl LaneFold {
    /// The lane's fold: it replays from the further of the frozen length
    /// its verb states and `held`, the slot the record's last fold left it
    /// at. The record keeps its own position while the device counts its
    /// fold, and for as long as it stands past what the verb states.
    pub fn of(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device: Option<u32>,
        held: Option<u32>,
    ) -> Result<LaneFold> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok(LaneFold {
                plan: LanePlan::of(verb, rows, first, mask, device)?,
                left: None,
            });
        };
        let from = stands_at(*folded, held);
        let shifted = shifted(mask, *folded, from);
        let mask = shifted.as_ref().or(mask);
        let plan = LanePlan::of(
            &RsVerb::Buffer {
                pages: pages.clone(),
                base: *base,
                folded: from,
                fold: *fold,
                lineage: *lineage,
            },
            rows,
            first,
            mask,
            device,
        )?;
        let left = leaves(*fold, *folded, from, plan.froze);
        Ok(LaneFold { plan, left })
    }

    /// The fold of a lane of a beam group, whose lanes share their set's
    /// state: what its first lane states is folded once for them all, before
    /// any reads the state, up to the slot kept in `to`; each lane replays
    /// the rows past it and folds none itself. The slots that fold freezes
    /// are told with the lane that states them.
    pub fn grouped(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device: Option<u32>,
        held: Option<u32>,
        to: &mut Option<u32>,
    ) -> Result<(LaneFold, Option<std::ops::Range<u32>>)> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok((LaneFold::of(verb, rows, first, mask, device, held)?, None));
        };
        let from = stands_at(*folded, held);
        let (until, folds) = match *to {
            Some(until) => (until, None),
            None => {
                let count = counted(*fold, device)?;
                let until = from.saturating_add(count).min(first).max(from);
                *to = Some(until);
                (until, (until > from).then_some(from..until))
            }
        };
        let past = RsVerb::Buffer {
            pages: pages.clone(),
            base: *base,
            folded: *folded,
            fold: FoldLen::Host(0),
            lineage: *lineage,
        };
        let mut lane = LaneFold::of(&past, rows, first, mask, None, Some(until))?;
        // The record holds the rows below the group's fold now.
        lane.left = (until > from || held.is_some()).then_some(until);
        Ok((lane, folds))
    }

    /// The lane's report on a fire whose fold length is the device's: the
    /// slots its fold froze, and no rows (an engine that places none).
    #[must_use]
    pub fn report(&self, reports: u64) -> Option<crate::KvWrites> {
        (reports != 0).then(|| crate::KvWrites {
            tag: reports,
            fold: Some(self.plan.froze),
            ..crate::KvWrites::default()
        })
    }
}

/// `masking` without its first `columns` columns.
fn after(masking: &Masking, columns: u64) -> Masking {
    match masking {
        Masking::Extent(mask) => Masking::Extent(mask.after(columns)),
        Masking::Rows(masks) => Masking::Rows(masks.iter().map(|m| m.after(columns)).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::Lineage;

    /// Three beams over a set folded to 4 whose first states a fold of 5:
    /// slots 4..9 are folded once, and each lane replays those past them.
    #[test]
    fn a_group_folds_once_and_each_lane_replays_past_it() {
        let verb = RsVerb::Buffer {
            pages: vec![0, 1],
            base: 0,
            folded: 4,
            fold: FoldLen::Host(5),
            lineage: Lineage::Set,
        };
        let mut to = None;
        let folds: Vec<_> = (0..3)
            .map(|_| {
                let (lane, folds) =
                    LaneFold::grouped(&verb, 1, 12, None, None, None, &mut to).expect("a fold");
                assert_eq!((lane.plan.replay, lane.plan.commit), (3, 0));
                assert_eq!(lane.plan.gathers[0].from, 9);
                assert_eq!(lane.left, Some(9));
                folds
            })
            .collect();
        assert_eq!(folds, [Some(4..9), None, None]);
        // The record stands at 7, past the 4 stated: five slots from there.
        let (lane, folds) =
            LaneFold::grouped(&verb, 1, 12, None, None, Some(7), &mut None).expect("a fold");
        assert_eq!((folds, lane.left), (Some(7..12), Some(12)));
    }

    /// A device-counted fold is counted from where the last one left the
    /// record, never past the lane's end; lanes of one record leave it at the
    /// furthest, and a stated length that has caught up takes it back.
    #[test]
    fn a_window_folds_from_where_its_record_stands() {
        let span =
            |fold, folded, held| WindowSpan::of(fold, folded, 40, 4, Some(10), held).unwrap();
        let of = |folded, fold, left| WindowSpan { folded, fold, left };
        assert_eq!(span(FoldLen::Device, 0, Some(30)), of(30, 10, Some(40)));
        assert_eq!(span(FoldLen::Host(50), 0, Some(30)), of(30, 14, Some(44)));
        assert_eq!(span(FoldLen::Host(4), 40, Some(40)), of(40, 4, None));
        assert!(WindowSpan::of(FoldLen::Device, 0, 40, 4, None, None).is_err());
        let left = [(3, Some(40)), (5, None), (3, None)];
        assert_eq!(merged(left), [(3, Some(40)), (5, None)]);
    }
}
